#include "openhex_ep/htp/htp_executor.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

#include "onnxruntime_c_api.h"

namespace openhex {
namespace {
constexpr size_t kTensorAlign = 256;

size_t AlignUp(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

bool CheckStatus(const OrtApi* api, OrtStatus* st, const char* what) {
  if (!st) return true;
  std::fprintf(stderr, "[openhex][htp] %s failed: %s\n", what, api->GetErrorMessage(st));
  api->ReleaseStatus(st);
  return false;
}
}  // namespace

void FuseActivationEpilogues(HtpGraphPlan& plan) {
  std::unordered_map<std::string, size_t> out_idx;
  for (size_t i = 0; i < plan.nodes.size(); ++i) out_idx[plan.nodes[i].out_name] = i;
  std::unordered_map<std::string, int> consumers;
  for (const auto& n : plan.nodes) {
    for (const auto& pname : n.ptr_names) {
      if (pname.empty() || pname == n.out_name) continue;
      auto eit = plan.epilogue_producer.find(pname);
      if (eit != plan.epilogue_producer.end() && eit->second == n.out_name) continue;
      consumers[pname]++;
    }
  }
  std::unordered_set<std::string> graph_outs(plan.output_names.begin(), plan.output_names.end());
  std::vector<bool> remove(plan.nodes.size(), false);
  for (size_t i = 0; i < plan.nodes.size(); ++i) {
    const auto& node = plan.nodes[i];
    if (node.op_type != "Relu" && node.op_type != "Clip") continue;
    const std::string in_name = node.ptr_names[0];
    if (in_name.empty()) continue;
    auto pit = out_idx.find(in_name);
    size_t prod_idx = plan.nodes.size();
    if (pit != out_idx.end()) {
      prod_idx = pit->second;
    } else {
      auto eit = plan.epilogue_producer.find(in_name);
      if (eit != plan.epilogue_producer.end()) {
        auto oit = out_idx.find(eit->second);
        if (oit != out_idx.end()) prod_idx = oit->second;
      }
    }
    if (prod_idx >= plan.nodes.size() || prod_idx == i) continue;
    HtpNodePlan& prod = plan.nodes[prod_idx];
    if (prod.desc.attrs[10] == 1) continue;
    bool ok = false;
    switch (prod.desc.op) {
      case OPENHEX_HTP_OP_CONV2D_HMX_F16:
      case OPENHEX_HTP_OP_CONV2D_F32:
      case OPENHEX_HTP_OP_GEMM_HMX_F16:
      case OPENHEX_HTP_OP_BATCHNORM_F32:
      case OPENHEX_HTP_OP_ADD_F32:
      case OPENHEX_HTP_OP_SUB_F32:
      case OPENHEX_HTP_OP_MUL_F32:
      case OPENHEX_HTP_OP_DIV_F32:
        ok = true;
        break;
      default:
        break;
    }
    if (!ok) continue;
    if (consumers[in_name] != 1) continue;
    if (graph_outs.count(prod.out_name)) continue;
    if (plan.tensor_alias.count(node.out_name)) continue;
    float lo = 0.0f, hi = FLT_MAX;
    if (node.op_type == "Clip") {
      lo = node.desc.fattr[0];
      hi = node.desc.fattr[1];
    }
    prod.desc.attrs[10] = 1;
    prod.desc.fattr[2] = lo;
    prod.desc.fattr[3] = hi;
    plan.tensor_alias[node.out_name] = in_name;
    remove[i] = true;
  }
  std::vector<HtpNodePlan> kept;
  kept.reserve(plan.nodes.size());
  for (size_t i = 0; i < plan.nodes.size(); ++i) {
    if (!remove[i]) kept.push_back(std::move(plan.nodes[i]));
  }
  plan.nodes = std::move(kept);
}

bool HtpExecState::Init(HtpSession& session, const HtpGraphPlan& plan) {
  if (initialized) return ok;
  initialized = true;
  ok = false;
  if (!session.is_open()) return false;

  // Layout the plan in its own block of the shared arena.
  std::unordered_map<std::string, size_t> rel;
  size_t end = 0;
  for (const auto& kv : plan.tensors) {
    const auto& t = kv.second;
    if (!t.is_float && t.raw_bytes == 0) continue;
    if (plan.tensor_alias.count(kv.first)) continue;
    end = AlignUp(end, t.raw_bytes ? size_t{2048} : kTensorAlign);
    rel[kv.first] = end;
    const size_t sz = t.raw_bytes ? t.raw_bytes
                                  : (t.init_data.size() ? t.init_data.size()
                                                        : t.numel * sizeof(float));
    end += sz;
  }
  end = AlignUp(end, kTensorAlign);
  const size_t rel_chain = end;
  const size_t chain_bytes = plan.nodes.size() * sizeof(openhex_htp_desc_t);
  end += chain_bytes;
  end = AlignUp(end + 64, kTensorAlign);
  size_t block_base = 0;
  if (!session.Reserve(end, &block_base)) {
    std::fprintf(stderr, "[openhex][htp] arena reserve %zu bytes failed\n", end);
    return false;
  }
  for (const auto& kv : rel) offsets[kv.first] = block_base + kv.second;
  for (const auto& kv : plan.tensor_alias) {
    std::string target = kv.second;
    for (int hop = 0; hop < 8; ++hop) {
      auto ait = plan.tensor_alias.find(target);
      if (ait == plan.tensor_alias.end()) break;
      target = ait->second;
    }
    auto tit = offsets.find(target);
    if (tit != offsets.end()) offsets[kv.first] = tit->second;
  }
  chain_offset = block_base + rel_chain;
  chain_capacity = chain_bytes;
  char* base = static_cast<char*>(session.arena().host);
  for (const auto& kv : plan.tensors) {
    const auto& t = kv.second;
    if (!t.is_initializer || t.init_data.empty()) continue;
    auto it = offsets.find(kv.first);
    if (it == offsets.end()) continue;
    std::memcpy(base + it->second, t.init_data.data(), t.init_data.size());
  }
  if (!session.SyncFull()) {
    std::fprintf(stderr, "[openhex][htp] initial cache sync failed\n");
    return false;
  }
  // Pack tensor weights once (HMX tile layout) on the DSP.
  for (const auto& pp : plan.prepack_nodes) {
    openhex_htp_desc_t desc = pp.desc;
    for (size_t i = 0; i < 8; ++i) {
      desc.ptr_bytes[i] = pp.ptr_bytes[i];
      desc.ptr_flags[i] = pp.ptr_flags[i];
      if (pp.ptr_names[i].empty()) {
        desc.ptr[i] = 0;
        continue;
      }
      auto oit = offsets.find(pp.ptr_names[i]);
      if (oit == offsets.end()) {
        std::fprintf(stderr, "[openhex][htp] prepack missing tensor %s\n", pp.ptr_names[i].c_str());
        return false;
      }
      desc.ptr[i] = session.dsp_base() + oit->second;
    }
    if (!session.Execute(&desc)) {
      std::fprintf(stderr, "[openhex][htp] prepack op=%u failed\n", desc.op);
      return false;
    }
  }
  ok = true;
  return true;
}

bool ExecuteHtpPlan(const HtpGraphPlan& plan, HtpExecState& state, HtpSession& session,
                    const OrtApi* api, OrtKernelContext* context) {
  if (!state.initialized) {
    if (!state.Init(session, plan)) return false;
  }
  if (!state.ok) return false;
  char* base = static_cast<char*>(session.arena().host);

  for (const auto& in : plan.runtime_inputs) {
    const OrtValue* value = nullptr;
    if (!CheckStatus(api, api->KernelContext_GetInput(context, static_cast<size_t>(in.second), &value),
                     "KernelContext_GetInput"))
      return false;
    if (!value) return false;
    void* src = nullptr;
    if (!CheckStatus(api, api->GetTensorMutableData(const_cast<OrtValue*>(value), &src), "GetTensorMutableData"))
      return false;
    auto tit = plan.tensors.find(in.first);
    if (tit == plan.tensors.end()) return false;
    auto oit = state.offsets.find(in.first);
    if (oit == state.offsets.end()) return false;
    std::memcpy(base + oit->second, src, tit->second.numel * sizeof(float));
  }

  const bool profile = std::getenv("OPENHEX_HTP_PROFILE") != nullptr;
  std::vector<openhex_htp_desc_t> chain;
  if (!profile && !plan.nodes.empty()) chain.reserve(plan.nodes.size());
  for (const auto& node : plan.nodes) {
    openhex_htp_desc_t desc = node.desc;
    for (size_t i = 0; i < 8; ++i) {
      desc.ptr_bytes[i] = node.ptr_bytes[i];
      desc.ptr_flags[i] = node.ptr_flags[i];
      if (node.ptr_names[i].empty()) {
        desc.ptr[i] = 0;
        continue;
      }
      auto oit = state.offsets.find(node.ptr_names[i]);
      if (oit == state.offsets.end()) {
        std::fprintf(stderr, "[openhex][htp] missing offset for tensor %s (node %s op %s)\n",
                     node.ptr_names[i].c_str(), node.name.c_str(), node.op_type.c_str());
        return false;
      }
      desc.ptr[i] = session.dsp_base() + oit->second;
    }
    if (profile) {
      const auto t0 = std::chrono::steady_clock::now();
      if (!session.Execute(&desc)) {
        std::fprintf(stderr, "[openhex][htp] node %s (%s) failed\n", node.name.c_str(), node.op_type.c_str());
        return false;
      }
      const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                          std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "[openhex][prof] %-44s %-18s %lld us\n",
                   node.name.c_str(), node.op_type.c_str(), (long long) us);
    } else {
      chain.push_back(desc);
    }
  }
  if (!profile && !chain.empty()) {
    const size_t chain_bytes = chain.size() * sizeof(openhex_htp_desc_t);
    if (chain_bytes > state.chain_capacity) {
      std::fprintf(stderr, "[openhex][htp] chain capacity %zu < %zu\n", state.chain_capacity, chain_bytes);
      return false;
    }
    std::memcpy(base + state.chain_offset, chain.data(), chain_bytes);
    openhex_htp_desc_t meta;
    std::memset(&meta, 0, sizeof(meta));
    meta.op = OPENHEX_HTP_OP_EXEC_CHAIN;
    meta.ndim = OPENHEX_HTP_MAX_DIMS;
    meta.attrs[0] = static_cast<int64_t>(chain.size());
    meta.ptr[0] = session.dsp_base() + state.chain_offset;
    if (!session.Execute(&meta)) {
      std::fprintf(stderr, "[openhex][htp] exec chain failed (%zu nodes)\n", chain.size());
      return false;
    }
  }

  for (size_t i = 0; i < plan.output_names.size(); ++i) {
    const auto& name = plan.output_names[i];
    auto oit = state.offsets.find(name);
    if (oit == state.offsets.end()) {
      std::fprintf(stderr, "[openhex][htp] missing output tensor %s\n", name.c_str());
      return false;
    }
    const auto& shape = plan.output_shapes[i];
    OrtValue* out = nullptr;
    if (!CheckStatus(api, api->KernelContext_GetOutput(context, i, shape.data(), shape.size(), &out),
                     "KernelContext_GetOutput"))
      return false;
    void* dst = nullptr;
    if (!CheckStatus(api, api->GetTensorMutableData(out, &dst), "GetTensorMutableData(output)")) return false;
    auto tit = plan.tensors.find(name);
    std::memcpy(dst, base + oit->second, tit->second.numel * sizeof(float));
  }
  return true;
}

}  // namespace openhex
