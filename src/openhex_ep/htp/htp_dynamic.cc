// Runtime plan construction and execution for graphs with dynamic shapes.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

#include "onnxruntime_c_api.h"
#include "openhex_ep/htp/htp_executor.h"

namespace openhex {
namespace {

using Shape4 = std::array<int64_t, OPENHEX_HTP_MAX_DIMS>;

bool MakeShape4(const std::vector<int64_t>& dims, Shape4& out) {
  if (dims.size() > OPENHEX_HTP_MAX_DIMS) return false;
  out.fill(1);
  size_t off = OPENHEX_HTP_MAX_DIMS - dims.size();
  size_t numel = 1;
  for (size_t i = 0; i < dims.size(); ++i) {
    int64_t d = dims[i];
    if (d <= 0) return false;
    if (d > 0 && numel > static_cast<size_t>(INT64_MAX / d)) return false;
    numel *= static_cast<size_t>(d);
    out[off + i] = d;
  }
  return true;
}

size_t Numel(const std::vector<int64_t>& dims) {
  size_t n = 1;
  for (int64_t d : dims) n *= static_cast<size_t>(d);
  return n;
}

void SetDims(int64_t* dst, const Shape4& src) {
  for (int i = 0; i < OPENHEX_HTP_MAX_DIMS; ++i) dst[i] = src[i];
}

bool BroadcastShape(const std::vector<int64_t>& a, const std::vector<int64_t>& b,
                    std::vector<int64_t>& out) {
  size_t r = std::max(a.size(), b.size());
  if (r > OPENHEX_HTP_MAX_DIMS) return false;
  out.assign(r, 1);
  for (size_t i = 0; i < r; ++i) {
    int64_t da = i + a.size() >= r ? a[i + a.size() - r] : 1;
    int64_t db = i + b.size() >= r ? b[i + b.size() - r] : 1;
    if (da == db) {
      out[i] = da;
    } else if (da == 1) {
      out[i] = db;
    } else if (db == 1) {
      out[i] = da;
    } else {
      return false;
    }
  }
  return true;
}

int DynConvPrec() {
  const char* e = std::getenv("OPENHEX_HTP_CONV_PRECISION");
  if (!e || !*e) return 1;
  if (std::strcmp(e, "fp32") == 0) return 0;
  if (std::strcmp(e, "w8a8") == 0) return 2;
  if (std::strcmp(e, "w4a8") == 0 || std::strcmp(e, "w4") == 0) return 3;
  if (std::strcmp(e, "hybrid") == 0) return 4;
  return 1;
}

bool DynHmxDisabled(const std::string& name) {
  if (std::getenv("OPENHEX_HTP_NO_HMX") || std::getenv("OPENHEX_HTP_NO_HMX_CONV")) return true;
  const char* only = std::getenv("OPENHEX_HTP_HMX_ONLY");
  if (only && *only) {
    std::string list(only), tok;
    bool match = false;
    size_t pos = 0;
    while (pos <= list.size()) {
      size_t comma = list.find(',', pos);
      if (comma == std::string::npos) comma = list.size();
      tok = list.substr(pos, comma - pos);
      if (!tok.empty()) {
        if (tok[0] == '=') { if (name == tok.substr(1)) { match = true; break; } }
        else if (name.find(tok) != std::string::npos) { match = true; break; }
      }
      pos = comma + 1;
    }
    if (!match) return true;
  }
  const char* skip = std::getenv("OPENHEX_HTP_HMX_SKIP");
  if (skip && *skip) {
    std::string list(skip), tok;
    size_t pos = 0;
    while (pos <= list.size()) {
      size_t comma = list.find(',', pos);
      if (comma == std::string::npos) comma = list.size();
      tok = list.substr(pos, comma - pos);
      if (!tok.empty()) {
        if (tok[0] == '=') { if (name == tok.substr(1)) return true; }
        else if (name.find(tok) != std::string::npos) return true;
      }
      pos = comma + 1;
    }
  }
  return false;
}

}  // namespace

bool BuildPlanFromTemplate(const HtpGraphTemplate& tpl,
                           const std::unordered_map<std::string, std::vector<int64_t>>& input_shapes,
                           HtpGraphPlan& plan) {
  plan = HtpGraphPlan{};

  // Initializers and runtime inputs.
  for (const auto& kv : tpl.tensors) {
    const auto& tt = kv.second;
    HtpTensorPlan tp;
    if (tt.is_initializer) {
      tp.orig_shape = tt.init_shape;
      if (!MakeShape4(tp.orig_shape, tp.shape4)) return false;
      tp.numel = Numel(tp.orig_shape);
      tp.is_float = tt.is_float;
      tp.is_int64 = tt.is_int64;
      tp.is_initializer = true;
      tp.init_data = tt.init_data;
    } else {
      auto it = input_shapes.find(kv.first);
      if (it == input_shapes.end()) continue;  // intermediate, filled when produced
      tp.orig_shape = it->second;
      if (!MakeShape4(tp.orig_shape, tp.shape4)) return false;
      tp.numel = Numel(tp.orig_shape);
      tp.is_float = tt.is_float;
      tp.is_int64 = tt.is_int64;
    }
    plan.tensors.emplace(kv.first, std::move(tp));
  }

  auto get_shape = [&](const std::string& name) -> const std::vector<int64_t>* {
    auto it = plan.tensors.find(name);
    if (it == plan.tensors.end()) return nullptr;
    if (it->second.orig_shape.empty() && !it->second.is_initializer) return nullptr;
    return &it->second.orig_shape;
  };

  for (const auto& tn : tpl.nodes) {
    openhex_htp_desc_t desc = tn.desc;
    std::vector<int64_t> out_shape;
    bool conv_hmx = false;
    std::string conv_packed;
    bool conv_w4 = false;
    uint64_t conv_wt_bytes = 0;
    uint64_t conv_w_bytes = 0;
    int64_t conv_hmx_m = 0, conv_hmx_k = 0;

    switch (desc.op) {
      case OPENHEX_HTP_OP_COPY_F32:
      case OPENHEX_HTP_OP_RELU_F32:
      case OPENHEX_HTP_OP_SIGMOID_F32:
      case OPENHEX_HTP_OP_TANH_F32:
      case OPENHEX_HTP_OP_CLIP_F32: {
        const auto* s = get_shape(tn.ptr_names[0]);
        if (!s) return false;
        out_shape = *s;
        Shape4 s4;
        if (!MakeShape4(out_shape, s4)) return false;
        SetDims(desc.idims, s4);
        SetDims(desc.odims, s4);
        break;
      }
      case OPENHEX_HTP_OP_SOFTMAX_F32: {
        const auto* s = get_shape(tn.ptr_names[0]);
        if (!s) return false;
        out_shape = *s;
        int64_t rank = static_cast<int64_t>(s->size());
        int64_t axis = desc.attrs[0];
        if (axis < 0) axis += rank;
        if (rank <= 0 || axis < 0 || axis >= rank) return false;
        desc.attrs[0] = axis + (OPENHEX_HTP_MAX_DIMS - rank);
        Shape4 s4;
        if (!MakeShape4(out_shape, s4)) return false;
        SetDims(desc.idims, s4);
        SetDims(desc.odims, s4);
        break;
      }
      case OPENHEX_HTP_OP_ADD_F32:
      case OPENHEX_HTP_OP_SUB_F32:
      case OPENHEX_HTP_OP_MUL_F32:
      case OPENHEX_HTP_OP_DIV_F32: {
        const auto* a = get_shape(tn.ptr_names[0]);
        const auto* b = get_shape(tn.ptr_names[1]);
        if (!a || !b) return false;
        if (!BroadcastShape(*a, *b, out_shape)) return false;
        Shape4 a4, b4, o4;
        if (!MakeShape4(*a, a4) || !MakeShape4(*b, b4) || !MakeShape4(out_shape, o4)) return false;
        SetDims(desc.idims, a4);
        SetDims(desc.kdims, b4);
        SetDims(desc.odims, o4);
        break;
      }
      case OPENHEX_HTP_OP_CONV2D_F32: {
        const auto* x = get_shape(tn.ptr_names[0]);
        const auto* w = get_shape(tn.ptr_names[1]);
        if (!x || !w || x->size() != 4 || w->size() != 4) return false;
        int64_t N = (*x)[0], Cin = (*x)[1], H = (*x)[2], W = (*x)[3];
        int64_t Cout = (*w)[0], CinG = (*w)[1], KH = (*w)[2], KW = (*w)[3];
        int64_t groups = desc.attrs[0];
        int64_t sh = desc.attrs[1], sw = desc.attrs[2];
        int64_t dh = desc.attrs[7], dw = desc.attrs[8];
        if (groups <= 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0) return false;
        if (CinG * groups != Cin || Cout % groups != 0) return false;
        int64_t OH = 0, OW = 0;
        int64_t auto_pad = desc.attrs[11];
        if (auto_pad == 1 || auto_pad == 2) {
          OH = (H + sh - 1) / sh;
          OW = (W + sw - 1) / sw;
          int64_t th = std::max<int64_t>(0, (OH - 1) * sh + (KH - 1) * dh + 1 - H);
          int64_t tw = std::max<int64_t>(0, (OW - 1) * sw + (KW - 1) * dw + 1 - W);
          if (auto_pad == 1) {
            desc.attrs[3] = th / 2;
            desc.attrs[5] = th - desc.attrs[3];
            desc.attrs[4] = tw / 2;
            desc.attrs[6] = tw - desc.attrs[4];
          } else {
            desc.attrs[5] = th / 2;
            desc.attrs[3] = th - desc.attrs[5];
            desc.attrs[6] = tw / 2;
            desc.attrs[4] = tw - desc.attrs[6];
          }
        } else {
          int64_t pt = desc.attrs[3], pl = desc.attrs[4], pb = desc.attrs[5], pr = desc.attrs[6];
          int64_t nh = H + pt + pb - dh * (KH - 1) - 1;
          int64_t nw = W + pl + pr - dw * (KW - 1) - 1;
          if (nh < 0 || nw < 0) return false;
          OH = nh / sh + 1;
          OW = nw / sw + 1;
        }
        out_shape = {N, Cout, OH, OW};
        Shape4 x4, w4, o4;
        if (!MakeShape4(*x, x4) || !MakeShape4(*w, w4) || !MakeShape4(out_shape, o4)) return false;
        SetDims(desc.idims, x4);
        SetDims(desc.kdims, w4);
        SetDims(desc.odims, o4);
        // Dynamic-shape graphs (e.g. SSD) can still use HMX conv when the
        // concrete runtime shapes are known at plan-build time.
        if (!DynHmxDisabled(tn.name) && N == 1 && groups == 1 && CinG == Cin &&
            dh == 1 && dw == 1 && (sw == 1 || sw == 2) && OH > 0 && OW > 0) {
          auto wit = plan.tensors.find(tn.ptr_names[1]);
          bool ok = wit != plan.tensors.end() && wit->second.is_initializer &&
                    wit->second.is_float && wit->second.orig_shape.size() == 4;
          if (ok && !tn.ptr_names[2].empty()) {
            auto bit = plan.tensors.find(tn.ptr_names[2]);
            ok = bit != plan.tensors.end() && bit->second.is_initializer &&
                 bit->second.is_float &&
                 bit->second.numel == static_cast<size_t>(Cout);
          }
          int64_t K = CinG * KH * KW;
          if (ok && K > 0 && K <= 8192 && out_shape.size() == 4) {
            const int prec = DynConvPrec();
            bool fits = false;
            uint64_t wt = 0;
            if (prec >= 2) {
              const uint64_t n_kt = static_cast<uint64_t>((K + 31) / 32);
              const uint64_t n_groups = (n_kt + 63u) / 64u;
              const uint64_t n_rt64 = static_cast<uint64_t>((Cout + 63) / 64);
              const uint64_t mc_pad = n_rt64 * 64u;
              const uint64_t tiles_bytes = n_rt64 * n_kt * 2048u;
              const uint64_t scales_bytes = n_groups * mc_pad * sizeof(float);
              uint64_t vtcm = tiles_bytes + scales_bytes;
              const bool is1x1 = (KH == 1 && KW == 1 && sh == 1 && sw == 1 &&
                                  desc.attrs[3] == 0 && desc.attrs[4] == 0);
              const uint64_t ncol = is1x1 ? 2u : 1u;
              vtcm += n_kt * 32u * ncol * 32u * 4u + n_kt * ncol * 1024u;
              vtcm += ncol * n_groups * (128u + 512u);
              vtcm += n_groups * n_rt64 * ncol * 4096u;
              if (!is1x1) {
                const uint64_t owpad = (static_cast<uint64_t>(OW) + 31u) & ~31u;
                int64_t need = 64 + W;
                int64_t need2 = 64 + static_cast<int64_t>((owpad - 1u) * sw) - desc.attrs[4] +
                                (KW - 1) + (sw == 2 ? 64 : 32) + 1;
                if (need2 > need) need = need2;
                if (need < 0) need = 0;
                const uint64_t row_stride = (static_cast<uint64_t>(need) + 31u) & ~63u;
                vtcm += static_cast<uint64_t>(Cin * KH) * row_stride * sizeof(float);
              }
              bool want_w8 = true;
              if (prec == 4) {
                const int64_t S_ = OH * OW;
                if (KH == 1 && KW == 1) {
                  want_w8 = (K >= 256) && (K >= 2 * Cout);
                } else {
                  want_w8 = (K >= 1024) && (Cin >= 32) && (S_ <= 256);
                }
              }
              if (vtcm <= 7u * 1024u * 1024u && want_w8) {
                fits = true;
                wt = (prec == 3 ? n_rt64 * n_kt * 1024u : tiles_bytes) + scales_bytes;
                conv_hmx = true;
                conv_w4 = (prec == 3);
                conv_wt_bytes = wt;
                conv_w_bytes = wit->second.numel * sizeof(float);
                conv_hmx_m = Cout;
                conv_hmx_k = K;
                conv_packed = tn.name + (conv_w4 ? "__w4_conv_w" : "__w8_conv_w");
                while (plan.tensors.count(conv_packed)) conv_packed += "_";
                HtpTensorPlan pt;
                pt.raw_bytes = static_cast<size_t>(wt);
                pt.shape4 = {1, 1, 1, 1};
                plan.tensors.emplace(conv_packed, std::move(pt));
                desc.op = conv_w4 ? OPENHEX_HTP_OP_W4A8_CONV : OPENHEX_HTP_OP_W8A8_CONV;
              }
            }
            if (!fits) {
              const uint64_t n_rt = static_cast<uint64_t>((Cout + 31) / 32);
              const uint64_t n_kt = static_cast<uint64_t>((K + 31) / 32);
              uint64_t wt_f16 = n_rt * n_kt * 2048u;
              if (KH == 1 && KW == 1 && sh == 1 && sw == 1 && desc.attrs[3] == 0 &&
                  desc.attrs[4] == 0) {
                uint64_t per = (n_kt + n_rt) * 2048u;
                fits = wt_f16 + 2048u + per <= 7u * 1024u * 1024u;
              } else {
                uint64_t rows = static_cast<uint64_t>(Cin) * static_cast<uint64_t>(KH);
                uint64_t need = 64u + static_cast<uint64_t>(W);
                uint64_t need2 = 64u +
                    static_cast<uint64_t>((OW - 1) * sw + (KW - 1) -
                                          desc.attrs[4] + (sw == 2 ? 64 : 32) + 1);
                if (need2 > need) need = need2;
                uint64_t row_stride = (need + 31u) & ~31u;
                uint64_t scratch = (rows * row_stride * 4u + 2047u) & ~2047u;
                uint64_t ncol = static_cast<uint64_t>((OW + 31) / 32);
                uint64_t b = ncol * n_kt * 2048u;
                uint64_t o = n_rt * ncol * 2048u;
                fits = 2048u + wt_f16 + scratch + b + o <= 7u * 1024u * 1024u;
              }
              if (fits) {
                conv_hmx = true;
                conv_w4 = false;
                conv_wt_bytes = wt_f16;
                conv_w_bytes = wit->second.numel * sizeof(float);
                conv_hmx_m = Cout;
                conv_hmx_k = K;
                conv_packed = tn.name + "__hmx_conv_a";
                while (plan.tensors.count(conv_packed)) conv_packed += "_";
                HtpTensorPlan pt;
                pt.raw_bytes = static_cast<size_t>(wt_f16);
                pt.shape4 = {1, 1, 1, 1};
                plan.tensors.emplace(conv_packed, std::move(pt));
                desc.op = OPENHEX_HTP_OP_CONV2D_HMX_F16;
              }
            }
          }
        }
        break;
      }
      case OPENHEX_HTP_OP_MAXPOOL_F32:
      case OPENHEX_HTP_OP_AVGPOOL_F32: {
        const auto* x = get_shape(tn.ptr_names[0]);
        if (!x || x->size() != 4) return false;
        int64_t N = (*x)[0], C = (*x)[1], H = (*x)[2], W = (*x)[3];
        int64_t KH = desc.attrs[0], KW = desc.attrs[1];
        int64_t sh = desc.attrs[2], sw = desc.attrs[3];
        int64_t pt = desc.attrs[4], pl = desc.attrs[5], pb = desc.attrs[6], pr = desc.attrs[7];
        if (KH <= 0 || KW <= 0 || sh <= 0 || sw <= 0) return false;
        int64_t nh = H + pt + pb - KH;
        int64_t nw = W + pl + pr - KW;
        if (nh < 0 || nw < 0) return false;
        out_shape = {N, C, nh / sh + 1, nw / sw + 1};
        Shape4 x4, o4;
        if (!MakeShape4(*x, x4) || !MakeShape4(out_shape, o4)) return false;
        SetDims(desc.idims, x4);
        SetDims(desc.odims, o4);
        break;
      }
      case OPENHEX_HTP_OP_GLOBAL_AVGPOOL_F32: {
        const auto* x = get_shape(tn.ptr_names[0]);
        if (!x || x->size() != 4) return false;
        out_shape = {(*x)[0], (*x)[1], 1, 1};
        Shape4 x4, o4;
        if (!MakeShape4(*x, x4) || !MakeShape4(out_shape, o4)) return false;
        SetDims(desc.idims, x4);
        SetDims(desc.odims, o4);
        break;
      }
      case OPENHEX_HTP_OP_MATMUL_F32: {
        const auto* a = get_shape(tn.ptr_names[0]);
        const auto* b = get_shape(tn.ptr_names[1]);
        if (!a || !b || a->size() != 2 || b->size() != 2) return false;
        if ((*a)[1] != (*b)[0]) return false;
        out_shape = {(*a)[0], (*b)[1]};
        Shape4 a4, b4, o4;
        if (!MakeShape4(*a, a4) || !MakeShape4(*b, b4) || !MakeShape4(out_shape, o4)) return false;
        SetDims(desc.idims, a4);
        SetDims(desc.kdims, b4);
        SetDims(desc.odims, o4);
        break;
      }
      case OPENHEX_HTP_OP_GEMM_F32: {
        const auto* a = get_shape(tn.ptr_names[0]);
        const auto* b = get_shape(tn.ptr_names[1]);
        if (!a || !b || a->size() != 2 || b->size() != 2) return false;
        int64_t M = (*a)[0], K = (*a)[1];
        int64_t N = 0;
        int transB = static_cast<int>(desc.attrs[0]);
        if (transB) {
          if ((*b)[1] != K) return false;
          N = (*b)[0];
        } else {
          if ((*b)[0] != K) return false;
          N = (*b)[1];
        }
        if (!tn.ptr_names[2].empty()) {
          const auto* c = get_shape(tn.ptr_names[2]);
          if (!c || Numel(*c) != static_cast<size_t>(N)) return false;
        }
        out_shape = {M, N};
        Shape4 a4, b4, o4;
        if (!MakeShape4(*a, a4) || !MakeShape4(*b, b4) || !MakeShape4(out_shape, o4)) return false;
        SetDims(desc.idims, a4);
        SetDims(desc.kdims, b4);
        SetDims(desc.odims, o4);
        if (desc.fattr[0] == 0.0f) desc.fattr[0] = 1.0f;
        break;
      }
      case OPENHEX_HTP_OP_BATCHNORM_F32: {
        const auto* x = get_shape(tn.ptr_names[0]);
        if (!x || x->size() != 4) return false;
        out_shape = *x;
        Shape4 x4;
        if (!MakeShape4(*x, x4)) return false;
        SetDims(desc.idims, x4);
        SetDims(desc.odims, x4);
        break;
      }
      case OPENHEX_HTP_OP_CONCAT_F32: {
        const auto* a = get_shape(tn.ptr_names[0]);
        const auto* b = get_shape(tn.ptr_names[1]);
        if (!a || !b || a->size() != 4 || b->size() != 4 || a->size() != b->size()) return false;
        int64_t axis = desc.attrs[0];
        if (axis < 0 || axis >= 4) return false;
        out_shape = *a;
        for (int64_t i = 0; i < 4; ++i) {
          if (i == axis) continue;
          if ((*a)[i] != (*b)[i]) return false;
        }
        out_shape[axis] += (*b)[axis];
        Shape4 a4, b4, o4;
        if (!MakeShape4(*a, a4) || !MakeShape4(*b, b4) || !MakeShape4(out_shape, o4)) return false;
        SetDims(desc.idims, a4);
        SetDims(desc.kdims, b4);
        SetDims(desc.odims, o4);
        break;
      }
      default:
        return false;
    }

    HtpTensorPlan out_tp;
    out_tp.orig_shape = out_shape;
    if (!MakeShape4(out_tp.orig_shape, out_tp.shape4)) return false;
    out_tp.numel = Numel(out_tp.orig_shape);
    out_tp.is_float = true;
    auto existing = plan.tensors.find(tn.out_name);
    if (existing != plan.tensors.end()) {
      if (existing->second.is_initializer) return false;
      existing->second = std::move(out_tp);
    } else {
      plan.tensors.emplace(tn.out_name, std::move(out_tp));
    }

    HtpNodePlan np;
    np.op_type = tn.op_type;
    np.name = tn.name;
    np.out_name = tn.out_name;
    np.desc = desc;
    np.ptr_names = tn.ptr_names;
    if (conv_hmx) {
      np.ptr_names[1] = conv_packed;
      HtpPrepackPlan pp;
      std::memset(&pp.desc, 0, sizeof(pp.desc));
      if (np.desc.op == OPENHEX_HTP_OP_W8A8_CONV) {
        pp.desc.op = OPENHEX_HTP_OP_W8A8_PACK_CONV_W;
      } else if (np.desc.op == OPENHEX_HTP_OP_W4A8_CONV) {
        pp.desc.op = OPENHEX_HTP_OP_W4A8_PACK_CONV_W;
      } else {
        pp.desc.op = OPENHEX_HTP_OP_HMX_PACK_ACT_F32;
      }
      pp.desc.ndim = OPENHEX_HTP_MAX_DIMS;
      pp.desc.attrs[0] = conv_hmx_m;
      pp.desc.attrs[1] = conv_hmx_k;
      pp.ptr_names[0] = tn.ptr_names[1];
      pp.ptr_bytes[0] = conv_w_bytes;
      pp.ptr_flags[0] = OPENHEX_HTP_PTR_WEIGHT;
      pp.ptr_names[1] = conv_packed;
      pp.ptr_bytes[1] = conv_wt_bytes;
      pp.ptr_flags[1] = OPENHEX_HTP_PTR_OUT;
      plan.prepack_nodes.push_back(std::move(pp));
    }
    plan.nodes.push_back(std::move(np));
  }

  plan.runtime_inputs = tpl.runtime_inputs;
  plan.output_names = tpl.output_names;
  for (const auto& name : plan.output_names) {
    auto it = plan.tensors.find(name);
    if (it == plan.tensors.end() || !it->second.is_float) return false;
    plan.output_shapes.push_back(it->second.orig_shape);
  }

  FuseActivationEpilogues(plan);

  std::unordered_set<std::string> runtime_set;
  for (const auto& ri : plan.runtime_inputs) runtime_set.insert(ri.first);
  for (auto& np : plan.nodes) {
    for (size_t slot = 0; slot < np.ptr_names.size(); ++slot) {
      const auto& pname = np.ptr_names[slot];
      if (pname.empty()) continue;
      auto tit = plan.tensors.find(pname);
      if (tit == plan.tensors.end()) return false;
      np.ptr_bytes[slot] = tit->second.raw_bytes ? tit->second.raw_bytes
                                                 : tit->second.numel * sizeof(float);
      uint64_t flags = 0;
      if (pname == np.out_name) {
        flags |= OPENHEX_HTP_PTR_OUT;
      } else if (tit->second.is_initializer) {
        flags |= OPENHEX_HTP_PTR_WEIGHT;
      } else if (runtime_set.count(pname)) {
        flags |= OPENHEX_HTP_PTR_HOST_IN;
      }
      np.ptr_flags[slot] = flags;
    }
  }
  return true;
}

bool HtpDynamicState::Run(HtpSession& session, const OrtApi* api, OrtKernelContext* context) {
  if (!initialized) {
    initialized = true;
    ok = false;
    if (!tpl) return false;
    std::unordered_map<std::string, std::vector<int64_t>> shapes;
    for (const auto& ri : tpl->runtime_inputs) {
      const OrtValue* value = nullptr;
      OrtStatus* st = api->KernelContext_GetInput(context, static_cast<size_t>(ri.second), &value);
      if (st) {
        std::fprintf(stderr, "[openhex][htp] dynamic GetInput %s failed: %s\n",
                     ri.first.c_str(), api->GetErrorMessage(st));
        api->ReleaseStatus(st);
        return false;
      }
      if (!value) return false;
      OrtTensorTypeAndShapeInfo* info = nullptr;
      st = api->GetTensorTypeAndShape(value, &info);
      if (st) {
        std::fprintf(stderr, "[openhex][htp] GetTensorTypeAndShape %s failed: %s\n",
                     ri.first.c_str(), api->GetErrorMessage(st));
        api->ReleaseStatus(st);
        return false;
      }
      size_t rank = 0;
      st = api->GetDimensionsCount(info, &rank);
      if (st) {
        api->ReleaseStatus(st);
        api->ReleaseTensorTypeAndShapeInfo(info);
        return false;
      }
      std::vector<int64_t> dims(rank);
      if (rank > 0) {
        st = api->GetDimensions(info, dims.data(), rank);
        if (st) {
          api->ReleaseStatus(st);
          api->ReleaseTensorTypeAndShapeInfo(info);
          return false;
        }
      }
      api->ReleaseTensorTypeAndShapeInfo(info);
      shapes[ri.first] = std::move(dims);
    }
    if (!BuildPlanFromTemplate(*tpl, shapes, plan)) {
      std::fprintf(stderr, "[openhex][htp] dynamic plan build failed\n");
      return false;
    }
    if (!state.Init(session, plan)) return false;
    ok = true;
  }
  if (!ok) return false;
  return ExecuteHtpPlan(plan, state, session, api, context);
}

}  // namespace openhex
