#include "openhex_ep/htp/ort_htp_plan.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/graph/graph.h"
#include "core/graph/graph_viewer.h"
#include "core/graph/node_arg.h"
#include "onnx/onnx_pb.h"

namespace openhex {
namespace {

using NodeArg = onnxruntime::NodeArg;
using Node = onnxruntime::Node;
using GraphViewer = onnxruntime::GraphViewer;
using ONNX_NAMESPACE::AttributeProto;
using ONNX_NAMESPACE::TensorProto;

using Shape4 = std::array<int64_t, OPENHEX_HTP_MAX_DIMS>;

bool HmxDisabled() {
  static const bool disabled = std::getenv("OPENHEX_HTP_NO_HMX") != nullptr;
  return disabled;
}

bool HmxConvDisabled() {
  static const bool disabled = std::getenv("OPENHEX_HTP_NO_HMX_CONV") != nullptr;
  return disabled;
}

bool HmxGemmDisabled() {
  static const bool disabled = std::getenv("OPENHEX_HTP_NO_HMX_GEMM") != nullptr;
  return disabled;
}

bool NameInEnvList(const char* env_name, const std::string& name) {
  const char* v = std::getenv(env_name);
  if (!v || !*v) return false;
  std::string list(v);
  size_t pos = 0;
  while (pos <= list.size()) {
    size_t comma = list.find(',', pos);
    if (comma == std::string::npos) comma = list.size();
    std::string tok = list.substr(pos, comma - pos);
    if (!tok.empty()) {
      if (tok[0] == '=') {
        if (name == tok.substr(1)) return true;
      } else if (name.find(tok) != std::string::npos) {
        return true;
      }
    }
    pos = comma + 1;
  }
  return false;
}

bool HmxConvSkipped(const std::string& name) {
  if (NameInEnvList("OPENHEX_HTP_HMX_SKIP", name)) return true;
  const char* only = std::getenv("OPENHEX_HTP_HMX_ONLY");
  if (only && *only && !NameInEnvList("OPENHEX_HTP_HMX_ONLY", name)) return true;
  return false;
}

bool IsSupportedFloatOp(const std::string& op) {
  static const char* kOps[] = {
      "Reshape", "Flatten", "Squeeze", "Unsqueeze", "Dropout", "Identity",
      "Conv", "Add", "Sub", "Mul", "Div", "Relu", "Clip", "Sigmoid", "Tanh",
      "Softmax", "MaxPool", "AveragePool", "GlobalAveragePool", "MatMul", "Gemm",
      "BatchNormalization", "Concat", "Transpose"};
  for (const char* s : kOps) {
    if (op == s) return true;
  }
  return false;
}

bool GetShapeInfo(const NodeArg* arg, std::vector<int64_t>& dims, int& elem_type) {
  if (!arg || !arg->Exists()) return false;
  const auto* tp = arg->TypeAsProto();
  if (!tp || !tp->has_tensor_type()) return false;
  elem_type = tp->tensor_type().elem_type();
  const auto* shape = arg->Shape();
  if (!shape) return false;
  dims.clear();
  for (const auto& d : shape->dim()) {
    if (!d.has_dim_value() || d.dim_value() <= 0) return false;
    dims.push_back(d.dim_value());
  }
  return true;
}

bool IsFloatRank(const NodeArg* arg, int lo, int hi) {
  std::vector<int64_t> dims;
  int et = 0;
  if (!GetShapeInfo(arg, dims, et)) return false;
  if (et != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) return false;
  return static_cast<int>(dims.size()) >= lo && static_cast<int>(dims.size()) <= hi;
}

bool IsInt64(const NodeArg* arg) {
  if (!arg || !arg->Exists()) return false;
  const auto* tp = arg->TypeAsProto();
  return tp && tp->has_tensor_type() &&
         tp->tensor_type().elem_type() == ONNX_NAMESPACE::TensorProto_DataType_INT64;
}

bool PoolAttrsSupported(const Node& node, bool is_avg) {
  auto it = node.GetAttributes().find("kernel_shape");
  if (it == node.GetAttributes().end() || it->second.ints_size() != 2) return false;
  it = node.GetAttributes().find("strides");
  if (it != node.GetAttributes().end() && it->second.ints_size() != 2) return false;
  it = node.GetAttributes().find("pads");
  if (it != node.GetAttributes().end() && it->second.ints_size() != 4) return false;
  it = node.GetAttributes().find("ceil_mode");
  if (it != node.GetAttributes().end() && it->second.i() != 0) return false;
  it = node.GetAttributes().find("auto_pad");
  if (it != node.GetAttributes().end() && !it->second.s().empty() &&
      it->second.s() != "NOTSET") return false;
  if (is_avg) {
    it = node.GetAttributes().find("count_include_pad");
    if (it != node.GetAttributes().end() && it->second.i() != 0) return false;
  }
  return true;
}

Shape4 Pad4(const std::vector<int64_t>& dims) {
  Shape4 out{1, 1, 1, 1};
  if (dims.size() > OPENHEX_HTP_MAX_DIMS) return out;
  size_t off = OPENHEX_HTP_MAX_DIMS - dims.size();
  for (size_t i = 0; i < dims.size(); ++i) out[off + i] = dims[i];
  return out;
}

void SetDims(int64_t* dst, const Shape4& src) {
  for (int i = 0; i < OPENHEX_HTP_MAX_DIMS; ++i) dst[i] = src[i];
}

bool LoadInitializer(const TensorProto& tp, int elem_type, HtpTensorPlan& t) {
  t.orig_shape.assign(tp.dims().begin(), tp.dims().end());
  t.shape4 = Pad4(t.orig_shape);
  t.numel = 1;
  for (int64_t d : t.orig_shape) t.numel *= static_cast<size_t>(d);
  if (t.orig_shape.empty()) t.numel = 1;
  t.is_float = (elem_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  t.is_int64 = (elem_type == ONNX_NAMESPACE::TensorProto_DataType_INT64);
  if (t.is_float) {
    t.init_data.resize(t.numel * sizeof(float));
    if (tp.raw_data().size() == t.numel * sizeof(float)) {
      std::memcpy(t.init_data.data(), tp.raw_data().data(), t.init_data.size());
    } else if (static_cast<size_t>(tp.float_data_size()) == t.numel) {
      for (size_t i = 0; i < t.numel; ++i) {
        float v = tp.float_data(static_cast<int>(i));
        std::memcpy(t.init_data.data() + i * sizeof(float), &v, sizeof(float));
      }
    } else {
      return false;
    }
  } else if (t.is_int64) {
    t.init_data.resize(t.numel * sizeof(int64_t));
    if (tp.raw_data().size() == t.numel * sizeof(int64_t)) {
      std::memcpy(t.init_data.data(), tp.raw_data().data(), t.init_data.size());
    } else if (static_cast<size_t>(tp.int64_data_size()) == t.numel) {
      for (size_t i = 0; i < t.numel; ++i) {
        int64_t v = tp.int64_data(static_cast<int>(i));
        std::memcpy(t.init_data.data() + i * sizeof(int64_t), &v, sizeof(int64_t));
      }
    } else {
      return false;
    }
  } else if (elem_type == ONNX_NAMESPACE::TensorProto_DataType_UINT8 ||
             elem_type == ONNX_NAMESPACE::TensorProto_DataType_INT8 ||
             elem_type == ONNX_NAMESPACE::TensorProto_DataType_INT32) {
    const size_t eb = (elem_type == ONNX_NAMESPACE::TensorProto_DataType_INT32) ? 4u : 1u;
    t.raw_bytes = t.numel * eb;
    t.init_data.resize(t.raw_bytes);
    if (tp.raw_data().size() == t.raw_bytes) {
      std::memcpy(t.init_data.data(), tp.raw_data().data(), t.raw_bytes);
    } else if (elem_type == ONNX_NAMESPACE::TensorProto_DataType_INT32 &&
               static_cast<size_t>(tp.int32_data_size()) == t.numel) {
      for (size_t i = 0; i < t.numel; ++i) {
        int32_t v = tp.int32_data(static_cast<int>(i));
        std::memcpy(t.init_data.data() + i * 4u, &v, 4u);
      }
    } else if (static_cast<size_t>(tp.int32_data_size()) == t.numel) {
      for (size_t i = 0; i < t.numel; ++i) {
        int8_t v = static_cast<int8_t>(tp.int32_data(static_cast<int>(i)));
        std::memcpy(t.init_data.data() + i, &v, 1u);
      }
    } else {
      t.init_data.clear();
    }
  } else {
    return false;
  }
  return true;
}

HtpTensorPlan* EnsureTensor(HtpGraphPlan& plan, const GraphViewer& graph, const std::string& name) {
  auto it = plan.tensors.find(name);
  if (it != plan.tensors.end()) return &it->second;
  HtpTensorPlan t;
  const TensorProto* init = graph.GetConstantInitializer(name, true);
  if (init) {
    int et = init->data_type();
    if (!LoadInitializer(*init, et, t)) return nullptr;
    t.is_initializer = true;
  } else {
    const NodeArg* arg = graph.GetNodeArg(name);
    int et = 0;
    if (!GetShapeInfo(arg, t.orig_shape, et)) return nullptr;
    t.shape4 = Pad4(t.orig_shape);
    t.numel = 1;
    for (int64_t d : t.orig_shape) t.numel *= static_cast<size_t>(d);
    if (t.orig_shape.empty()) t.numel = 1;
    t.is_float = (et == ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    t.is_int64 = (et == ONNX_NAMESPACE::TensorProto_DataType_INT64);
    if (et == ONNX_NAMESPACE::TensorProto_DataType_UINT8 ||
        et == ONNX_NAMESPACE::TensorProto_DataType_INT8) {
      t.raw_bytes = t.numel;
    } else if (et == ONNX_NAMESPACE::TensorProto_DataType_INT32) {
      t.raw_bytes = t.numel * 4u;
    }
  }
  auto res = plan.tensors.emplace(name, std::move(t));
  return &res.first->second;
}

const AttributeProto* FindAttr(const Node& node, const char* name) {
  const auto& attrs = node.GetAttributes();
  auto it = attrs.find(name);
  return it == attrs.end() ? nullptr : &it->second;
}

int64_t AttrInt(const Node& node, const char* name, int64_t def) {
  const auto* a = FindAttr(node, name);
  return a ? static_cast<int64_t>(a->i()) : def;
}

float AttrFloat(const Node& node, const char* name, float def) {
  const auto* a = FindAttr(node, name);
  return a ? a->f() : def;
}

std::vector<int64_t> AttrInts(const Node& node, const char* name, const std::vector<int64_t>& def) {
  const auto* a = FindAttr(node, name);
  if (!a) return def;
  return std::vector<int64_t>(a->ints().begin(), a->ints().end());
}

std::string AttrString(const Node& node, const char* name, const std::string& def) {
  const auto* a = FindAttr(node, name);
  return a ? a->s() : def;
}

bool GetScalarFloatInitializer(HtpGraphPlan& plan, const GraphViewer& graph, const std::string& name,
                               float* out) {
  auto it = plan.tensors.find(name);
  HtpTensorPlan* t = nullptr;
  if (it != plan.tensors.end()) t = &it->second;
  else t = EnsureTensor(plan, graph, name);
  if (!t || !t->is_float || t->numel != 1 || t->init_data.size() < sizeof(float)) return false;
  std::memcpy(out, t->init_data.data(), sizeof(float));
  return true;
}

bool ReadTensorFloats(const TensorProto& tp, std::vector<float>& out) {
  size_t n = 1;
  for (int i = 0; i < tp.dims_size(); ++i) n *= static_cast<size_t>(tp.dims(i));
  if (tp.dims_size() == 0) n = 1;
  out.resize(n);
  if (tp.raw_data().size() == n * sizeof(float)) {
    std::memcpy(out.data(), tp.raw_data().data(), n * sizeof(float));
    return true;
  }
  if (static_cast<size_t>(tp.float_data_size()) == n) {
    for (size_t i = 0; i < n; ++i) out[i] = tp.float_data(static_cast<int>(i));
    return true;
  }
  return false;
}

bool ReadTensorInts(const TensorProto& tp, std::vector<int64_t>& out) {
  size_t n = 1;
  for (int i = 0; i < tp.dims_size(); ++i) n *= static_cast<size_t>(tp.dims(i));
  if (tp.dims_size() == 0) n = 1;
  out.resize(n);
  const int et = tp.data_type();
  if (et == ONNX_NAMESPACE::TensorProto_DataType_INT32) {
    if (tp.raw_data().size() == n * sizeof(int32_t)) {
      const int32_t* p = reinterpret_cast<const int32_t*>(tp.raw_data().data());
      for (size_t i = 0; i < n; ++i) out[i] = p[i];
      return true;
    }
    if (static_cast<size_t>(tp.int32_data_size()) == n) {
      for (size_t i = 0; i < n; ++i) out[i] = tp.int32_data(static_cast<int>(i));
      return true;
    }
  } else if (et == ONNX_NAMESPACE::TensorProto_DataType_INT8 ||
             et == ONNX_NAMESPACE::TensorProto_DataType_UINT8) {
    if (tp.raw_data().size() == n) {
      const uint8_t* p = reinterpret_cast<const uint8_t*>(tp.raw_data().data());
      for (size_t i = 0; i < n; ++i) {
        out[i] = (et == ONNX_NAMESPACE::TensorProto_DataType_INT8)
                     ? static_cast<int64_t>(static_cast<int8_t>(p[i]))
                     : static_cast<int64_t>(p[i]);
      }
      return true;
    }
    if (static_cast<size_t>(tp.int32_data_size()) == n) {
      for (size_t i = 0; i < n; ++i) out[i] = tp.int32_data(static_cast<int>(i));
      return true;
    }
  } else if (et == ONNX_NAMESPACE::TensorProto_DataType_INT64) {
    if (tp.raw_data().size() == n * sizeof(int64_t)) {
      std::memcpy(out.data(), tp.raw_data().data(), n * sizeof(int64_t));
      return true;
    }
    if (static_cast<size_t>(tp.int64_data_size()) == n) {
      for (size_t i = 0; i < n; ++i) out[i] = tp.int64_data(static_cast<int>(i));
      return true;
    }
  }
  return false;
}

bool ReadScalarFloatGraph(const GraphViewer& graph, const std::string& name, float* out) {
  const TensorProto* tp = graph.GetConstantInitializer(name, true);
  if (!tp) return false;
  std::vector<float> vals;
  if (!ReadTensorFloats(*tp, vals) || vals.size() != 1) return false;
  *out = vals[0];
  return true;
}

bool ReadScalarIntGraph(const GraphViewer& graph, const std::string& name, int64_t* out,
                        int* elem_type) {
  const TensorProto* tp = graph.GetConstantInitializer(name, true);
  if (!tp) return false;
  std::vector<int64_t> vals;
  if (!ReadTensorInts(*tp, vals) || vals.size() != 1) return false;
  *out = vals[0];
  if (elem_type) *elem_type = tp->data_type();
  return true;
}

bool FoldDequantizeConstant(const GraphViewer& graph, const Node& node, const TensorProto& xinit,
                            const std::vector<int64_t>& out_shape,
                            HtpGraphPlan& plan, const std::string& out_name) {
  std::vector<int64_t> qvals;
  if (!ReadTensorInts(xinit, qvals)) return false;
  const auto& ins = node.InputDefs();
  if (ins.size() < 2 || !ins[1] || !ins[1]->Exists()) return false;
  const TensorProto* st = graph.GetConstantInitializer(ins[1]->Name(), true);
  if (!st) return false;
  std::vector<float> scales;
  if (!ReadTensorFloats(*st, scales) || scales.empty()) return false;
  std::vector<int64_t> zps(1, 0);
  if (ins.size() > 2 && ins[2] && ins[2]->Exists()) {
    const TensorProto* zt = graph.GetConstantInitializer(ins[2]->Name(), true);
    if (!zt || !ReadTensorInts(*zt, zps) || zps.empty()) return false;
  }
  size_t numel = 1;
  for (int64_t d : out_shape) numel *= static_cast<size_t>(d);
  if (out_shape.empty()) numel = 1;
  if (qvals.size() != numel) return false;
  std::vector<float> out(numel);
  if (scales.size() == 1) {
    const int64_t zp = zps[0];
    const float sc = scales[0];
    for (size_t i = 0; i < numel; ++i) out[i] = static_cast<float>(qvals[i] - zp) * sc;
  } else {
    int64_t rank = static_cast<int64_t>(out_shape.size());
    int64_t axis = AttrInt(node, "axis", 1);
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) return false;
    const int64_t axis_dim = out_shape[static_cast<size_t>(axis)];
    if (static_cast<int64_t>(scales.size()) != axis_dim) return false;
    if (zps.size() != 1 && static_cast<int64_t>(zps.size()) != axis_dim) return false;
    int64_t inner = 1;
    for (int64_t d = axis + 1; d < rank; ++d) inner *= out_shape[static_cast<size_t>(d)];
    const int64_t outer = static_cast<int64_t>(numel / (axis_dim * inner));
    for (int64_t o = 0; o < outer; ++o) {
      for (int64_t c = 0; c < axis_dim; ++c) {
        const float sc = scales[static_cast<size_t>(c)];
        const int64_t zp = (zps.size() == 1) ? zps[0] : zps[static_cast<size_t>(c)];
        const size_t base = static_cast<size_t>((o * axis_dim + c) * inner);
        for (int64_t i = 0; i < inner; ++i) {
          out[base + static_cast<size_t>(i)] =
              static_cast<float>(qvals[base + static_cast<size_t>(i)] - zp) * sc;
        }
      }
    }
  }
  HtpTensorPlan ft;
  ft.orig_shape = out_shape;
  ft.shape4 = Pad4(out_shape);
  ft.numel = numel;
  ft.is_float = true;
  ft.is_initializer = true;
  ft.init_data.resize(numel * sizeof(float));
  std::memcpy(ft.init_data.data(), out.data(), numel * sizeof(float));
  plan.tensors[out_name] = std::move(ft);
  return true;
}

std::string AddFloatInitializer(HtpGraphPlan& plan, const std::string& base,
                                const std::vector<float>& vals,
                                const std::vector<int64_t>& shape) {
  std::string name = base;
  while (plan.tensors.count(name)) name += "_";
  HtpTensorPlan t;
  t.orig_shape = shape;
  t.shape4 = Pad4(shape);
  t.numel = vals.size();
  t.is_float = true;
  t.is_initializer = true;
  t.init_data.resize(vals.size() * sizeof(float));
  if (!vals.empty()) {
    std::memcpy(t.init_data.data(), vals.data(), vals.size() * sizeof(float));
  }
  plan.tensors.emplace(name, std::move(t));
  return name;
}

}  // namespace

bool IsOrtHtpNodeSupported(const Node& node) {
  const auto& op = node.OpType();
  if (!IsSupportedFloatOp(op) && op != "QuantizeLinear" && op != "DequantizeLinear") return false;
  if (!node.Domain().empty() && node.Domain() != "ai.onnx") return false;

  // Every supported kernel produces exactly one output.
  int real_outputs = 0;
  for (const auto* out : node.OutputDefs()) {
    if (out && out->Exists()) ++real_outputs;
  }
  if (real_outputs != 1 || node.OutputDefs().empty()) return false;
  if (op == "QuantizeLinear" || op == "DequantizeLinear") {
    const auto& ins = node.InputDefs();
    if (ins.size() < 2 || !ins[0] || !ins[0]->Exists()) return false;
    std::vector<int64_t> odims;
    int oet = 0;
    if (!GetShapeInfo(node.OutputDefs()[0], odims, oet) ||
        odims.size() > OPENHEX_HTP_MAX_DIMS) {
      return false;
    }
    if (op == "QuantizeLinear") {
      if (!IsFloatRank(ins[0], 0, OPENHEX_HTP_MAX_DIMS)) return false;
      if (oet != ONNX_NAMESPACE::TensorProto_DataType_UINT8 &&
          oet != ONNX_NAMESPACE::TensorProto_DataType_INT8) {
        return false;
      }
    } else {
      const auto* tp = ins[0]->TypeAsProto();
      if (!tp || !tp->has_tensor_type()) return false;
      const int iet = tp->tensor_type().elem_type();
      if (iet != ONNX_NAMESPACE::TensorProto_DataType_UINT8 &&
          iet != ONNX_NAMESPACE::TensorProto_DataType_INT8 &&
          iet != ONNX_NAMESPACE::TensorProto_DataType_INT32) {
        return false;
      }
      if (oet != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) return false;
      if (!IsFloatRank(node.OutputDefs()[0], 0, OPENHEX_HTP_MAX_DIMS)) return false;
    }
    return true;
  }
  if (!IsFloatRank(node.OutputDefs()[0], 0, OPENHEX_HTP_MAX_DIMS)) return false;

  const auto& ins = node.InputDefs();
  auto in = [&](size_t i) -> const NodeArg* {
    return i < ins.size() ? ins[i] : nullptr;
  };

  if (op == "Reshape" || op == "Flatten" || op == "Squeeze" || op == "Unsqueeze") {
    if (!IsFloatRank(in(0), 0, OPENHEX_HTP_MAX_DIMS)) return false;
    if (op == "Reshape" && !IsInt64(in(1))) return false;
    return true;
  }
  if (op == "Dropout" || op == "Identity") {
    return IsFloatRank(in(0), 0, OPENHEX_HTP_MAX_DIMS);
  }
  if (op == "Relu" || op == "Sigmoid" || op == "Tanh" || op == "Softmax") {
    return IsFloatRank(in(0), 0, OPENHEX_HTP_MAX_DIMS);
  }
  if (op == "Clip") {
    if (!IsFloatRank(in(0), 0, OPENHEX_HTP_MAX_DIMS)) return false;
    if (in(1) && in(1)->Exists() && !IsFloatRank(in(1), 0, OPENHEX_HTP_MAX_DIMS)) return false;
    if (in(2) && in(2)->Exists() && !IsFloatRank(in(2), 0, OPENHEX_HTP_MAX_DIMS)) return false;
    return true;
  }
  if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
    return IsFloatRank(in(0), 0, OPENHEX_HTP_MAX_DIMS) &&
           IsFloatRank(in(1), 0, OPENHEX_HTP_MAX_DIMS);
  }
  if (op == "Conv") {
    if (ins.size() < 2 || ins.size() > 3) return false;
    if (!IsFloatRank(in(0), 4, 4) || !IsFloatRank(in(1), 4, 4)) return false;
    if (in(2) && in(2)->Exists() && !IsFloatRank(in(2), 1, 4)) return false;
    auto it = node.GetAttributes().find("auto_pad");
    if (it != node.GetAttributes().end() && !it->second.s().empty() &&
        it->second.s() != "NOTSET" && it->second.s() != "SAME_UPPER" &&
        it->second.s() != "SAME_LOWER") {
      return false;
    }
    return true;
  }
  if (op == "MaxPool" || op == "AveragePool") {
    return ins.size() >= 1 && IsFloatRank(in(0), 4, 4) &&
           PoolAttrsSupported(node, op == "AveragePool");
  }
  if (op == "GlobalAveragePool") {
    return IsFloatRank(in(0), 4, 4) && node.OutputDefs().size() >= 1;
  }
  if (op == "MatMul") {
    return ins.size() == 2 && IsFloatRank(in(0), 2, 2) && IsFloatRank(in(1), 2, 2) &&
           IsFloatRank(node.OutputDefs()[0], 2, 2);
  }
  if (op == "Gemm") {
    if (ins.size() < 2 || ins.size() > 3) return false;
    if (!IsFloatRank(in(0), 2, 2) || !IsFloatRank(in(1), 2, 2)) return false;
    if (in(2) && in(2)->Exists() && !IsFloatRank(in(2), 1, 2)) return false;
    if (AttrInt(node, "transA", 0) != 0) return false;
    return true;
  }
  if (op == "BatchNormalization") {
    if (ins.size() < 5) return false;
    if (!IsFloatRank(in(0), 4, 4)) return false;
    for (size_t i = 1; i < 5; ++i) {
      if (!IsFloatRank(in(i), 1, 1)) return false;
    }
    return true;
  }
  if (op == "Concat") {
    if (ins.size() != 2) return false;
    if (!IsFloatRank(in(0), 4, 4) || !IsFloatRank(in(1), 4, 4)) return false;
    int64_t axis = AttrInt(node, "axis", 0);
    return axis >= 0 && axis < 4;
  }
  if (op == "Transpose") {
    if (ins.size() != 1 || !IsFloatRank(in(0), 4, 4) ||
        !IsFloatRank(node.OutputDefs()[0], 4, 4)) {
      return false;
    }
    auto perm = AttrInts(node, "perm", {});
    if (perm.size() != 4) return false;
    int mask = 0;
    for (int64_t p : perm) {
      if (p < 0 || p > 3) return false;
      mask |= 1 << p;
    }
    return mask == 0xF;
  }
  return false;
}

std::shared_ptr<HtpGraphPlan> BuildOrtHtpPlan(const GraphViewer& graph, const Node& fused_node) {
  auto plan = std::make_shared<HtpGraphPlan>();

  // Compute live nodes: only nodes reachable backwards from graph outputs belong
  // in the execution plan. Official QDQ graphs may contain dangling Q/DQ nodes
  // (e.g. MNIST derived QDQ has two dead DequantizeLinear nodes); pruning them
  // avoids both dead execution and inflated consumer counts that block Q/DQ fusion.
  std::unordered_set<std::string> live_graph_outs;
  for (const NodeArg* a : graph.GetOutputs()) {
    if (a && a->Exists()) live_graph_outs.insert(a->Name());
  }
  std::unordered_map<std::string, const Node*> node_by_output;
  for (auto idx : graph.GetNodesInTopologicalOrder()) {
    const Node* n = graph.GetNode(idx);
    if (!n) continue;
    for (const NodeArg* o : n->OutputDefs()) {
      if (o && o->Exists()) node_by_output[o->Name()] = n;
    }
  }
  std::unordered_set<const Node*> live_nodes;
  {
    std::vector<const Node*> stack;
    for (const auto& on : live_graph_outs) {
      auto it = node_by_output.find(on);
      if (it != node_by_output.end()) stack.push_back(it->second);
    }
    while (!stack.empty()) {
      const Node* n = stack.back();
      stack.pop_back();
      if (!n || !live_nodes.insert(n).second) continue;
      for (const NodeArg* in : n->InputDefs()) {
        if (!in || !in->Exists()) continue;
        auto it = node_by_output.find(in->Name());
        if (it != node_by_output.end()) stack.push_back(it->second);
      }
    }
  }
  auto live_consumers = [&](const std::string& name) {
    std::vector<const Node*> out;
    for (const Node* c : graph.GetConsumerNodes(name)) {
      if (c && live_nodes.count(c)) out.push_back(c);
    }
    return out;
  };

  // Fold producer -> BatchNormalization (Conv, binary, pool) into a per-output-
  // channel affine epilogue on the producer. BN itself is dropped and the
  // producer writes directly to the BN output tensor. For Conv the BN bias is
  // folded into ptr[2] (row bias); for other producers ptr[4]=scale, ptr[5]=shift.
  struct BnFoldInfo {
    std::string scale_name;
    std::string shift_name;
    std::string bn_out_name;
    bool dual = false;
  };
  std::unordered_map<const Node*, BnFoldInfo> producer_bn;
  std::unordered_set<const Node*> folded_bn_nodes;
  {
    std::unordered_set<std::string> graph_outs;
    for (const NodeArg* a : graph.GetOutputs()) {
      if (a && a->Exists()) graph_outs.insert(a->Name());
    }
    auto load_vec = [&](const std::string& name, int64_t Cout, std::vector<float>& out) -> bool {
      const TensorProto* tp = graph.GetConstantInitializer(name, true);
      if (!tp || tp->data_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) return false;
      if (tp->dims_size() != 1 || tp->dims(0) != Cout) return false;
      const size_t n = static_cast<size_t>(Cout);
      out.assign(n, 0.0f);
      if (tp->raw_data().size() == n * sizeof(float)) {
        std::memcpy(out.data(), tp->raw_data().data(), n * sizeof(float));
        return true;
      }
      if (static_cast<size_t>(tp->float_data_size()) == n) {
        for (size_t i = 0; i < n; ++i) out[i] = tp->float_data(static_cast<int>(i));
        return true;
      }
      return false;
    };
    for (auto idx : graph.GetNodesInTopologicalOrder()) {
      const Node* cnode = graph.GetNode(idx);
      if (!cnode || !live_nodes.count(cnode)) continue;
      const std::string op = cnode->OpType();
      const bool is_conv = (op == "Conv");
      const bool is_bin = (op == "Add" || op == "Sub" || op == "Mul" || op == "Div");
      const bool is_pool = (op == "MaxPool" || op == "AveragePool");
      if (!is_conv && !is_bin && !is_pool) continue;
      if (cnode->OutputDefs().size() != 1 || !cnode->OutputDefs()[0] ||
          !cnode->OutputDefs()[0]->Exists()) {
        continue;
      }
      const std::string cname = cnode->OutputDefs()[0]->Name();
      if (graph_outs.count(cname)) continue;
      std::vector<int64_t> out_dims;
      int out_et = 0;
      if (!GetShapeInfo(cnode->OutputDefs()[0], out_dims, out_et) || out_dims.size() != 4) {
        continue;
      }
      const auto& cins = cnode->InputDefs();
      int64_t Cout = 0;
      if (is_conv) {
        if (cins.size() < 2 || !cins[0] || !cins[0]->Exists() || !cins[1] ||
            !cins[1]->Exists()) {
          continue;
        }
        const TensorProto* wp = graph.GetConstantInitializer(cins[1]->Name(), true);
        if (!wp || wp->data_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
            wp->dims_size() != 4) {
          continue;
        }
        std::vector<int64_t> in_dims;
        int in_et = 0;
        if (!GetShapeInfo(cins[0], in_dims, in_et) || in_dims.size() != 4) continue;
        Cout = wp->dims(0);
      } else if (is_bin) {
        if (cins.size() != 2 || !cins[0] || !cins[0]->Exists() || !cins[1] ||
            !cins[1]->Exists()) {
          continue;
        }
        std::vector<int64_t> ad, bd;
        int aet = 0, bet = 0;
        if (!GetShapeInfo(cins[0], ad, aet) || !GetShapeInfo(cins[1], bd, bet)) continue;
        if (ad.size() != 4 || ad != out_dims || bd != out_dims) continue;
        Cout = out_dims[1];
      } else {
        if (cins.size() < 1 || !cins[0] || !cins[0]->Exists()) continue;
        std::vector<int64_t> id;
        int iet = 0;
        if (!GetShapeInfo(cins[0], id, iet) || id.size() != 4) continue;
        Cout = out_dims[1];
      }
      if (Cout <= 0) continue;
      auto cons = live_consumers(cname);
      const Node* bn = nullptr;
      bool dual = false;
      if (is_bin && cons.size() == 2) {
        for (const Node* c : cons) {
          if (c && c->OpType() == "BatchNormalization") {
            if (bn) { bn = nullptr; break; }
            bn = c;
          }
        }
        if (bn) dual = true;
      } else if (cons.size() == 1) {
        bn = cons[0];
        if (bn && bn->OpType() != "BatchNormalization") bn = nullptr;
      }
      if (!bn) { continue; }
      const auto& bins = bn->InputDefs();
      if (bins.size() < 5) continue;
      if (bn->OutputDefs().size() != 1 || !bn->OutputDefs()[0] ||
          !bn->OutputDefs()[0]->Exists()) {
        continue;
      }
      if (!bins[0] || bins[0]->Name() != cname) continue;
      std::vector<float> gamma, beta, mean, var, bias(static_cast<size_t>(Cout), 0.0f);
      bool ok = load_vec(bins[1]->Name(), Cout, gamma) &&
                load_vec(bins[2]->Name(), Cout, beta) &&
                load_vec(bins[3]->Name(), Cout, mean) &&
                load_vec(bins[4]->Name(), Cout, var);
      if (!ok) continue;
      if (is_conv && cins.size() > 2 && cins[2] && cins[2]->Exists()) {
        if (!load_vec(cins[2]->Name(), Cout, bias)) continue;
      }
      const float eps = AttrFloat(*bn, "epsilon", 1e-5f);
      std::vector<float> scale(static_cast<size_t>(Cout));
      std::vector<float> shift(static_cast<size_t>(Cout));
      for (int64_t c = 0; c < Cout; ++c) {
        const size_t i = static_cast<size_t>(c);
        const float sc = gamma[i] / std::sqrt(var[i] + eps);
        scale[i] = sc;
        shift[i] = (bias[i] - mean[i]) * sc + beta[i];
      }
      auto add_const_vec = [&](const std::string& base, const std::vector<float>& vals) {
        std::string nm = base;
        while (plan->tensors.count(nm)) nm += "_";
        HtpTensorPlan tp;
        tp.orig_shape = {Cout};
        tp.shape4 = {1, 1, 1, Cout};
        tp.numel = static_cast<size_t>(Cout);
        tp.is_float = true;
        tp.is_initializer = true;
        tp.init_data.resize(tp.numel * sizeof(float));
        std::memcpy(tp.init_data.data(), vals.data(), tp.numel * sizeof(float));
        plan->tensors.emplace(nm, std::move(tp));
        return nm;
      };
      BnFoldInfo info;
      info.dual = dual;
      info.scale_name = add_const_vec(cnode->Name() + "__bn_scale", scale);
      info.shift_name = add_const_vec(cnode->Name() + "__bn_shift", shift);
      info.bn_out_name = bn->OutputDefs()[0]->Name();
      producer_bn.emplace(cnode, std::move(info));
      folded_bn_nodes.insert(bn);
    }
  }
  // Detect fixed-scale QDQ Conv patterns (official ONNX Model Zoo QDQ models):
  //   DQ(x_q) -> Conv(w_dq, b_dq) -> Q(y_q) -> DQ(...)
  // The fused kernel consumes uint8 q_x directly, uses prepacked int8 weights and
  // writes requantized uint8 q_y directly (skipping the Q/DQ float boundary).
  struct QdqConvInfo {
    std::string x_q_name;
    std::string w_init_name;
    std::string out_q_name;
    std::vector<int64_t> x_shape;
    std::vector<int64_t> w_shape;
    std::vector<float> w_scale;
    std::vector<float> bias_base_scaled;
    std::vector<float> bias_coef;
    uint32_t Cout = 0;
    uint32_t K = 0;
    float x_scale = 0.0f;
    int x_zp = 0;
    float y_scale = 0.0f;
    int y_zp = 0;
    uint32_t max_row_tiles = 1;
    bool add_fused = false;
    bool add_mode1 = false;
    bool add_relu = false;
    bool add_has_tail = false;
    std::string add_short_name;
    std::string add_tail_name;
    std::vector<float> add_params;
    std::vector<int64_t> add_shape;
  };
  std::unordered_map<const Node*, QdqConvInfo> qdq_convs;
  struct QdqDwInfo {
    std::string x_q_name;
    std::string w_init_name;
    std::string out_q_name;
    std::vector<int64_t> x_shape;
    std::vector<int64_t> w_shape;
    std::vector<float> scale_mul;
    std::vector<float> bias_scaled;
    uint32_t Cout = 0;
    uint32_t K = 0;
    int x_zp = 0;
  };
  std::unordered_map<const Node*, QdqDwInfo> qdq_dws;
  struct QdqU8OpInfo {
    int op_code = 0;
    std::string x_q_name;
    std::string b_q_name;
    std::string out_q_name;
    std::vector<int64_t> x_shape;
    std::vector<int64_t> b_shape;
    int64_t attrs[8] = {0};
    float fattr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool has_b = false;
  };
  std::unordered_map<const Node*, QdqU8OpInfo> qdq_u8ops;
  struct QdqAddStage {
    const Node* add = nullptr;
    const Node* relu = nullptr;
    const Node* q = nullptr;
    const Node* prev_add = nullptr;
    const Node* next_add = nullptr;
    bool relu_flag = false;
    bool valid = false;
    bool has_next = false;
    std::vector<int64_t> shape;
    std::string out_q_name;
    std::string eff_name;
    std::vector<std::string> branch_q_names;
    float out_scale = 1.0f;
    float out_zp = 0.0f;
    float branch_scale[2] = {0.0f, 0.0f};
    float branch_zp[2] = {0.0f, 0.0f};
  };
  std::unordered_map<const Node*, QdqAddStage> qdq_add_ops;
  std::unordered_set<const Node*> qdq_skip_nodes;
  // Fixed-scale INT8 QDQ conv execution is experimental/opt-in until the
  // decode/packing path is faster than the functional float-QDQ path.
  const bool enable_qdq_int8 = (std::getenv("OPENHEX_QDQ_INT8") != nullptr);
  std::unordered_set<std::string> q_blocked;
  size_t max_add_tail_bytes = 0;
  if (enable_qdq_int8) {
    std::unordered_map<std::string, const Node*> prod;
    std::unordered_set<std::string> graph_outs;
    for (const NodeArg* a : graph.GetOutputs()) {
      if (a && a->Exists()) graph_outs.insert(a->Name());
    }
    for (auto idx : graph.GetNodesInTopologicalOrder()) {
      const Node* n = graph.GetNode(idx);
      if (!n || !live_nodes.count(n)) continue;
      for (const NodeArg* o : n->OutputDefs()) {
        if (o && o->Exists()) prod[o->Name()] = n;
      }
    }
    auto read_init_floats = [&](const std::string& name, std::vector<float>& out) -> bool {
      const TensorProto* tp = graph.GetConstantInitializer(name, true);
      return tp && ReadTensorFloats(*tp, out);
    };
    auto read_init_ints = [&](const std::string& name, std::vector<int64_t>& out) -> bool {
      const TensorProto* tp = graph.GetConstantInitializer(name, true);
      return tp && ReadTensorInts(*tp, out);
    };
    auto arg_name = [](const NodeArg* a) -> std::string {
      return (a && a->Exists()) ? a->Name() : "";
    };

    for (auto idx : graph.GetNodesInTopologicalOrder()) {
      const Node* conv = graph.GetNode(idx);
      if (!conv || conv->OpType() != "Conv") continue;
      const auto& ins = conv->InputDefs();
      if (ins.size() < 2 || ins.size() > 3 || !ins[0] || !ins[0]->Exists() ||
          !ins[1] || !ins[1]->Exists()) {
        continue;
      }
      if (conv->OutputDefs().size() != 1 || !conv->OutputDefs()[0] ||
          !conv->OutputDefs()[0]->Exists()) {
        continue;
      }
      const std::string conv_out = conv->OutputDefs()[0]->Name();
      if (graph_outs.count(conv_out)) continue;
      std::vector<int64_t> out_dims;
      int out_et = 0;
      if (!GetShapeInfo(conv->OutputDefs()[0], out_dims, out_et) ||
          out_et != ONNX_NAMESPACE::TensorProto_DataType_FLOAT || out_dims.size() != 4) {
        continue;
      }
      // Conv attributes: only group=1, dilation=1, stride 1/2.
      if (AttrInt(*conv, "group", 1) != 1) continue;
      auto strides = AttrInts(*conv, "strides", {1, 1});
      auto dilations = AttrInts(*conv, "dilations", {1, 1});
      auto pads = AttrInts(*conv, "pads", {0, 0, 0, 0});
      if (strides.size() < 2 || dilations.size() < 2 || pads.size() != 4) continue;
      const int64_t sh = strides[0], sw = strides[1];
      if (sh <= 0 || sw <= 0 || (sw != 1 && sw != 2) ||
          dilations[0] != 1 || dilations[1] != 1) {
        continue;
      }
      // Input activation DQ.
      auto pit = prod.find(ins[0]->Name());
      if (pit == prod.end() || !pit->second || pit->second->OpType() != "DequantizeLinear") {
        continue;
      }
      const Node* xdq = pit->second;
      if (xdq->InputDefs().size() < 2 || !xdq->InputDefs()[0] ||
          !xdq->InputDefs()[0]->Exists()) {
        continue;
      }
      const std::string x_q_name = xdq->InputDefs()[0]->Name();
      const NodeArg* xq_arg = graph.GetNodeArg(x_q_name);
      std::vector<int64_t> x_dims;
      int x_q_et = 0;
      if (!GetShapeInfo(xq_arg, x_dims, x_q_et)) continue;
      {
        const auto* tp = xq_arg ? xq_arg->TypeAsProto() : nullptr;
        if (!tp || !tp->has_tensor_type()) continue;
        x_q_et = tp->tensor_type().elem_type();
      }
      if (x_q_et != ONNX_NAMESPACE::TensorProto_DataType_UINT8 ||
          x_dims.size() != 4 || x_dims[0] != 1) {
        continue;
      }
      float x_scale = 0.0f;
      int64_t x_zp = 0;
      if (!ReadScalarFloatGraph(graph, arg_name(xdq->InputDefs()[1]), &x_scale)) continue;
      if (xdq->InputDefs().size() > 2 && xdq->InputDefs()[2] &&
          xdq->InputDefs()[2]->Exists()) {
        if (!ReadScalarIntGraph(graph, arg_name(xdq->InputDefs()[2]), &x_zp, nullptr)) continue;
      }
      // Weight DQ: constant int8 initializer (zp must be 0), scale scalar or per-Cout.
      auto wit = prod.find(ins[1]->Name());
      if (wit == prod.end() || !wit->second || wit->second->OpType() != "DequantizeLinear") {
        continue;
      }
      const Node* wdq = wit->second;
      if (wdq->InputDefs().size() < 2 || !wdq->InputDefs()[0] ||
          !wdq->InputDefs()[0]->Exists()) {
        continue;
      }
      const std::string w_init_name = wdq->InputDefs()[0]->Name();
      const TensorProto* wtp = graph.GetConstantInitializer(w_init_name, true);
      if (!wtp || wtp->data_type() != ONNX_NAMESPACE::TensorProto_DataType_INT8 ||
          wtp->dims_size() != 4) {
        continue;
      }
      std::vector<int64_t> w_shape(wtp->dims().begin(), wtp->dims().end());
      const int64_t Cin = x_dims[1];
      const int64_t Cout = w_shape[0];
      const int64_t KH = w_shape[2], KW = w_shape[3];
      if (w_shape[1] != Cin || Cout <= 0 || KH <= 0 || KW <= 0 || Cout != out_dims[1] ||
          out_dims[0] != 1) {
        continue;
      }
      const int64_t K64 = Cin * KH * KW;
      if (K64 <= 0 || K64 > 8192) continue;
      const uint32_t K = static_cast<uint32_t>(K64);
      std::vector<float> w_scales_in;
      std::vector<int64_t> w_zps_in;
      if (!read_init_floats(arg_name(wdq->InputDefs()[1]), w_scales_in) || w_scales_in.empty()) {
        continue;
      }
      if (wdq->InputDefs().size() > 2 && wdq->InputDefs()[2] &&
          wdq->InputDefs()[2]->Exists()) {
        if (!read_init_ints(arg_name(wdq->InputDefs()[2]), w_zps_in)) continue;
      } else {
        w_zps_in.assign(1, 0);
      }
      if (w_zps_in.empty() || (w_zps_in.size() != 1 && w_zps_in.size() != static_cast<size_t>(Cout))) {
        continue;
      }
      bool w_zp_zero = true;
      for (int64_t z : w_zps_in) {
        if (z != 0) { w_zp_zero = false; break; }
      }
      if (!w_zp_zero) continue;
      if (w_scales_in.size() != 1 && w_scales_in.size() != static_cast<size_t>(Cout)) continue;
      std::vector<float> w_scale(static_cast<size_t>(Cout));
      for (int64_t c = 0; c < Cout; ++c) {
        w_scale[static_cast<size_t>(c)] =
            (w_scales_in.size() == 1) ? w_scales_in[0] : w_scales_in[static_cast<size_t>(c)];
      }
      // Bias (optional): DQ(int32 constant) or float initializer.
      std::vector<float> bias_real(static_cast<size_t>(Cout), 0.0f);
      const Node* bdq = nullptr;
      if (ins.size() > 2 && ins[2] && ins[2]->Exists()) {
        const std::string bname = ins[2]->Name();
        auto bit = prod.find(bname);
        if (bit != prod.end() && bit->second && bit->second->OpType() == "DequantizeLinear") {
          bdq = bit->second;
          if (bdq->InputDefs().size() < 2 || !bdq->InputDefs()[0] ||
              !bdq->InputDefs()[0]->Exists()) {
            continue;
          }
          const TensorProto* bqtp =
              graph.GetConstantInitializer(bdq->InputDefs()[0]->Name(), true);
          if (!bqtp || bqtp->data_type() != ONNX_NAMESPACE::TensorProto_DataType_INT32) {
            bdq = nullptr;
          } else {
            std::vector<int64_t> bq;
            std::vector<float> bs;
            std::vector<int64_t> bz;
            if (!ReadTensorInts(*bqtp, bq) || bq.size() != static_cast<size_t>(Cout)) {
              bdq = nullptr;
            } else if (!read_init_floats(arg_name(bdq->InputDefs()[1]), bs) || bs.empty() ||
                       (bs.size() != 1 && bs.size() != static_cast<size_t>(Cout))) {
              bdq = nullptr;
            } else if (!read_init_ints(arg_name(bdq->InputDefs()[2]), bz) || bz.empty() ||
                       (bz.size() != 1 && bz.size() != static_cast<size_t>(Cout))) {
              bdq = nullptr;
            } else {
              for (int64_t c = 0; c < Cout; ++c) {
                const float sc = (bs.size() == 1) ? bs[0] : bs[static_cast<size_t>(c)];
                const int64_t z = (bz.size() == 1) ? bz[0] : bz[static_cast<size_t>(c)];
                bias_real[static_cast<size_t>(c)] =
                    static_cast<float>(bq[static_cast<size_t>(c)] - z) * sc;
              }
            }
          }
        } else {
          const TensorProto* btp = graph.GetConstantInitializer(bname, true);
          std::vector<float> bf;
          if (!btp || !ReadTensorFloats(*btp, bf) || bf.size() != static_cast<size_t>(Cout)) {
            continue;
          }
          bias_real = bf;
        }
        if (bdq == nullptr && !graph.GetConstantInitializer(bname, true)) continue;
      }
      // Output QuantizeLinear (single consumer of Conv output).
      auto cons = live_consumers(conv_out);
      if (cons.size() != 1 || !cons[0] || cons[0]->OpType() != "QuantizeLinear") continue;
      const Node* out_q = cons[0];
      if (out_q->OutputDefs().size() != 1 || !out_q->OutputDefs()[0] ||
          !out_q->OutputDefs()[0]->Exists()) {
        continue;
      }
      const std::string out_q_name = out_q->OutputDefs()[0]->Name();
      if (graph_outs.count(out_q_name)) continue;
      const auto* oqtp = out_q->OutputDefs()[0]->TypeAsProto();
      if (!oqtp || !oqtp->has_tensor_type() ||
          oqtp->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_UINT8) {
        continue;
      }
      float y_scale = 0.0f;
      int64_t y_zp = 0;
      if (!ReadScalarFloatGraph(graph, arg_name(out_q->InputDefs()[1]), &y_scale)) continue;
      if (out_q->InputDefs().size() > 2 && out_q->InputDefs()[2] &&
          out_q->InputDefs()[2]->Exists()) {
        if (!ReadScalarIntGraph(graph, arg_name(out_q->InputDefs()[2]), &y_zp, nullptr)) continue;
      }
      // Direct orientation: hardware computes sum (q_x - 128) * q_w.
      // Desired sum (q_x - zp_x)*q_w adds (128-zp_x)*sum(q_w).  Fold this
      // offset and the output requant into per-channel scaled bias:
      //   bias_scaled[c] = eff_bias_real[c] / y_scale + y_zp.
      std::vector<int64_t> w_ints;
      if (!ReadTensorInts(*wtp, w_ints) || w_ints.size() != static_cast<size_t>(Cout) * K) {
        continue;
      }
      const uint32_t n_col_real = static_cast<uint32_t>((Cout + 31) / 32);
      const uint32_t n_col_tiles = n_col_real;
      std::vector<float> bias_base_scaled(static_cast<size_t>(n_col_tiles) * 32u, 0.0f);
      std::vector<float> bias_coef(static_cast<size_t>(n_col_tiles) * 32u, 0.0f);
      const float inv_y = (y_scale != 0.0f) ? (1.0f / y_scale) : 0.0f;
      for (int64_t c = 0; c < Cout; ++c) {
        int64_t sum_w = 0;
        const int64_t* row = w_ints.data() + static_cast<size_t>(c) * K;
        for (uint32_t k = 0; k < K; ++k) sum_w += row[k];
        bias_base_scaled[static_cast<size_t>(c)] =
            bias_real[static_cast<size_t>(c)] * inv_y + static_cast<float>(y_zp);
        bias_coef[static_cast<size_t>(c)] =
            x_scale * w_scale[static_cast<size_t>(c)] *
            static_cast<float>(sum_w) * inv_y;
      }
      // VTCM budget check matching op_conv2d_qdq().
      const bool pads_zero = (AttrString(*conv, "auto_pad", "NOTSET") == "NOTSET" &&
                              pads[0] == 0 && pads[1] == 0 && pads[2] == 0 && pads[3] == 0);
      const bool is_1x1 = (KH == 1 && KW == 1 && sh == 1 && sw == 1 && pads_zero);
      const uint32_t n_kt = (K + 31u) / 32u;
      const uint32_t n_groups = (n_kt + 63u) / 64u;
      const size_t tiles_bytes = static_cast<size_t>(n_col_tiles) * n_kt * 1024u;
      const size_t tab_bytes = static_cast<size_t>(n_col_tiles) * n_groups * 32u * sizeof(int32_t);
      const size_t off_l1 = (tiles_bytes + 127u) & ~size_t{127u};
      const size_t off_sum = (off_l1 + tab_bytes + 127u) & ~size_t{127u};
      const size_t off_wscale = (off_sum + tab_bytes + 127u) & ~size_t{127u};
      const size_t packed_bytes =
          off_wscale + static_cast<size_t>(n_col_tiles) * 32u * sizeof(float);
      const size_t packed_al = (packed_bytes + 2047u) & ~size_t{2047u};
      size_t rows_bytes = 0;
      if (!is_1x1) {
        const uint32_t W = static_cast<uint32_t>(x_dims[3]);
        const uint32_t OW = static_cast<uint32_t>(out_dims[3]);
        const uint32_t KW_u = static_cast<uint32_t>(KW);
        uint32_t need = 64u + W;
        uint32_t need2 = 64u + (OW - 1u) * static_cast<uint32_t>(sw) + (KW_u - 1u) + 1u + 384u;
        if (need2 > need) need = need2;
        const uint32_t row_stride = (need + 127u) & ~127u;
        rows_bytes = static_cast<size_t>(Cin) * static_cast<size_t>(KH) * row_stride;
      }
      const size_t rows_al = (rows_bytes + 2047u) & ~size_t{2047u};
      const size_t scales_rt_bytes = static_cast<size_t>(n_col_tiles) * n_groups * 32u * sizeof(float);
      const size_t bias_rt_bytes = static_cast<size_t>(n_col_tiles) * n_groups * 512u;
      const size_t biasdyn_bytes = static_cast<size_t>(n_col_tiles) * 32u * sizeof(float);
      const size_t off_rtscales = (rows_al + 2304u + 127u) & ~size_t{127u};
      const size_t off_rtbias = (off_rtscales + scales_rt_bytes + 255u) & ~size_t{255u};
      const size_t off_biasdyn = (off_rtbias + bias_rt_bytes + 127u) & ~size_t{127u};
      const size_t off_act = (off_biasdyn + biasdyn_bytes + 2047u) & ~size_t{2047u};
      uint32_t max_row_tiles = 0;
      const uint32_t row_cands[6] = {32u, 16u, 8u, 4u, 2u, 1u};
      const uint32_t S_conv = static_cast<uint32_t>(out_dims[2] * out_dims[3]);
      const uint32_t n_rt_total = (S_conv + 63u) / 64u;
      for (uint32_t L : row_cands) {
        if (L > n_rt_total) continue;
        const size_t out_off = (off_act + static_cast<size_t>(L) * n_kt * 2048u + 2047u) & ~size_t{2047u};
        const size_t scratch_only = out_off +
            static_cast<size_t>(L) * n_groups * n_col_tiles * 2u * 2048u;
        if (packed_al + scratch_only <= 7u * 1024u * 1024u) {
          max_row_tiles = L;
          break;
        }
      }
      if (!max_row_tiles && n_rt_total == 0u) max_row_tiles = 1u;
      if (!max_row_tiles) continue;

      QdqConvInfo info;
      info.x_q_name = x_q_name;
      info.w_init_name = w_init_name;
      info.out_q_name = out_q_name;
      info.x_shape = x_dims;
      info.w_shape = w_shape;
      info.w_scale = std::move(w_scale);
      info.bias_base_scaled = std::move(bias_base_scaled);
      info.bias_coef = std::move(bias_coef);
      info.Cout = static_cast<uint32_t>(Cout);
      info.K = K;
      info.x_scale = x_scale;
      info.x_zp = static_cast<int>(x_zp);
      info.y_scale = y_scale;
      info.y_zp = static_cast<int>(y_zp);
      info.max_row_tiles = max_row_tiles;
      qdq_convs[conv] = std::move(info);

      qdq_skip_nodes.insert(out_q);
      if (live_consumers(xdq->OutputDefs()[0]->Name()).size() == 1) {
        qdq_skip_nodes.insert(xdq);
      }
      if (wdq->OutputDefs().size() == 1 &&
          live_consumers(wdq->OutputDefs()[0]->Name()).size() == 1) {
        qdq_skip_nodes.insert(wdq);
      }
      if (bdq && bdq->OutputDefs().size() == 1 &&
          live_consumers(bdq->OutputDefs()[0]->Name()).size() == 1) {
        qdq_skip_nodes.insert(bdq);
      }
    }

    // Detect fixed-scale QDQ MatMul patterns for 1-row classifier GEMMs:
    //   DQ(q_A uint8) -> MatMul(DQ(int8 B[K,N])) -> Q(q_y uint8).
    for (auto idx : graph.GetNodesInTopologicalOrder()) {
      const Node* mm = graph.GetNode(idx);
      if (!mm || mm->OpType() != "MatMul") continue;
      const auto& ins = mm->InputDefs();
      const auto& outs = mm->OutputDefs();
      if (ins.size() != 2 || outs.size() != 1 || !outs[0] || !outs[0]->Exists()) continue;
      if (!ins[0] || !ins[1] || !ins[0]->Exists() || !ins[1]->Exists()) continue;
      const std::string mm_out = outs[0]->Name();
      if (graph_outs.count(mm_out)) continue;
      auto aip = prod.find(ins[0]->Name());
      if (aip == prod.end() || !aip->second || aip->second->OpType() != "DequantizeLinear") continue;
      const Node* xdq = aip->second;
      if (xdq->InputDefs().size() < 2 || !xdq->InputDefs()[0] || !xdq->InputDefs()[0]->Exists()) continue;
      const std::string x_q_name = xdq->InputDefs()[0]->Name();
      const NodeArg* xq_arg = graph.GetNodeArg(x_q_name);
      std::vector<int64_t> x_dims;
      int x_q_et = 0;
      if (!GetShapeInfo(xq_arg, x_dims, x_q_et)) continue;
      {
        const auto* tp = xq_arg ? xq_arg->TypeAsProto() : nullptr;
        if (!tp || !tp->has_tensor_type()) continue;
        x_q_et = tp->tensor_type().elem_type();
      }
      if (x_q_et != ONNX_NAMESPACE::TensorProto_DataType_UINT8 || x_dims.size() != 2 ||
          x_dims[0] != 1 || x_dims[1] <= 0) continue;
      const int64_t K = x_dims[1];
      float x_scale = 0.0f;
      int64_t x_zp = 0;
      if (!ReadScalarFloatGraph(graph, arg_name(xdq->InputDefs()[1]), &x_scale)) continue;
      if (xdq->InputDefs().size() > 2 && xdq->InputDefs()[2] && xdq->InputDefs()[2]->Exists()) {
        if (!ReadScalarIntGraph(graph, arg_name(xdq->InputDefs()[2]), &x_zp, nullptr)) continue;
      }
      auto bip = prod.find(ins[1]->Name());
      if (bip == prod.end() || !bip->second || bip->second->OpType() != "DequantizeLinear") continue;
      const Node* wdq = bip->second;
      if (wdq->InputDefs().size() < 2 || !wdq->InputDefs()[0] || !wdq->InputDefs()[0]->Exists()) continue;
      const std::string w_init_name = wdq->InputDefs()[0]->Name();
      const TensorProto* wtp = graph.GetConstantInitializer(w_init_name, true);
      if (!wtp || wtp->data_type() != ONNX_NAMESPACE::TensorProto_DataType_INT8 ||
          wtp->dims_size() != 2) continue;
      const int64_t wk = wtp->dims(0), N = wtp->dims(1);
      if (wk != K || N <= 0) continue;
      std::vector<float> w_scales_in;
      if (!read_init_floats(arg_name(wdq->InputDefs()[1]), w_scales_in) || w_scales_in.empty()) continue;
      if (w_scales_in.size() != 1 && w_scales_in.size() != static_cast<size_t>(N)) continue;
      std::vector<int64_t> w_zps_in;
      if (wdq->InputDefs().size() > 2 && wdq->InputDefs()[2] && wdq->InputDefs()[2]->Exists()) {
        if (!read_init_ints(arg_name(wdq->InputDefs()[2]), w_zps_in)) continue;
      } else {
        w_zps_in.assign(1, 0);
      }
      if (w_zps_in.empty() || (w_zps_in.size() != 1 && w_zps_in.size() != static_cast<size_t>(N))) continue;
      bool wz_ok = true;
      for (int64_t z : w_zps_in) if (z != 0) { wz_ok = false; break; }
      if (!wz_ok) continue;
      auto cons = live_consumers(mm_out);
      if (cons.size() != 1 || !cons[0] || cons[0]->OpType() != "QuantizeLinear") continue;
      const Node* out_q = cons[0];
      if (out_q->OutputDefs().size() != 1 || !out_q->OutputDefs()[0] || !out_q->OutputDefs()[0]->Exists()) continue;
      const std::string out_q_name = out_q->OutputDefs()[0]->Name();
      if (graph_outs.count(out_q_name)) continue;
      const auto* oqtp = out_q->OutputDefs()[0]->TypeAsProto();
      if (!oqtp || !oqtp->has_tensor_type() ||
          oqtp->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_UINT8) continue;
      float y_scale = 0.0f;
      int64_t y_zp = 0;
      if (!ReadScalarFloatGraph(graph, arg_name(out_q->InputDefs()[1]), &y_scale)) continue;
      if (out_q->InputDefs().size() > 2 && out_q->InputDefs()[2] && out_q->InputDefs()[2]->Exists()) {
        if (!ReadScalarIntGraph(graph, arg_name(out_q->InputDefs()[2]), &y_zp, nullptr)) continue;
      }
      std::vector<int64_t> w_ints;
      if (!ReadTensorInts(*wtp, w_ints) || w_ints.size() != static_cast<size_t>(K) * N) continue;
      const uint32_t n_col_real = static_cast<uint32_t>((N + 31) / 32);
      const uint32_t n_col_tiles = n_col_real;
      std::vector<float> bias_base_scaled(static_cast<size_t>(n_col_tiles) * 32u, 0.0f);
      std::vector<float> bias_coef(static_cast<size_t>(n_col_tiles) * 32u, 0.0f);
      const float inv_y = (y_scale != 0.0f) ? (1.0f / y_scale) : 0.0f;
      for (int64_t n = 0; n < N; ++n) {
        int64_t sum_w = 0;
        for (int64_t k = 0; k < K; ++k) sum_w += w_ints[static_cast<size_t>(k) * N + n];
        const float wsc = (w_scales_in.size() == 1) ? w_scales_in[0]
                                                    : w_scales_in[static_cast<size_t>(n)];
        bias_base_scaled[static_cast<size_t>(n)] = static_cast<float>(y_zp);
        bias_coef[static_cast<size_t>(n)] =
            x_scale * wsc * static_cast<float>(sum_w) * inv_y;
      }
      QdqConvInfo info;
      info.x_q_name = x_q_name;
      info.w_init_name = w_init_name;
      info.out_q_name = out_q_name;
      info.x_shape = {1, K, 1, 1};
      info.w_shape = {N, K, 1, 1};
      info.w_scale.resize(static_cast<size_t>(N));
      for (int64_t n = 0; n < N; ++n)
        info.w_scale[static_cast<size_t>(n)] = (w_scales_in.size() == 1) ? w_scales_in[0]
                                                                 : w_scales_in[static_cast<size_t>(n)];
      info.bias_base_scaled = std::move(bias_base_scaled);
      info.bias_coef = std::move(bias_coef);
      info.Cout = static_cast<uint32_t>(N);
      info.K = static_cast<uint32_t>(K);
      info.x_scale = x_scale;
      info.x_zp = static_cast<int>(x_zp);
      info.y_scale = y_scale;
      info.y_zp = static_cast<int>(y_zp);
      info.max_row_tiles = 1;
      qdq_convs[mm] = std::move(info);
      qdq_skip_nodes.insert(out_q);
      if (live_consumers(xdq->OutputDefs()[0]->Name()).size() == 1) qdq_skip_nodes.insert(xdq);
      if (wdq->OutputDefs().size() == 1 &&
          live_consumers(wdq->OutputDefs()[0]->Name()).size() == 1) qdq_skip_nodes.insert(wdq);
    }

    // Detect fixed-scale QDQ depthwise Conv patterns (group == Cin == Cout).
    for (auto idx : graph.GetNodesInTopologicalOrder()) {
      const Node* conv = graph.GetNode(idx);
      if (!conv || conv->OpType() != "Conv") continue;
      const int64_t group = AttrInt(*conv, "group", 1);
      if (group <= 1) continue;
      const auto& ins = conv->InputDefs();
      if (ins.size() < 2 || ins.size() > 3 || !ins[0] || !ins[0]->Exists() ||
          !ins[1] || !ins[1]->Exists()) continue;
      if (conv->OutputDefs().size() != 1 || !conv->OutputDefs()[0] ||
          !conv->OutputDefs()[0]->Exists()) continue;
      const std::string conv_out = conv->OutputDefs()[0]->Name();
      if (graph_outs.count(conv_out)) continue;
      std::vector<int64_t> out_dims;
      int out_et = 0;
      if (!GetShapeInfo(conv->OutputDefs()[0], out_dims, out_et) ||
          out_et != ONNX_NAMESPACE::TensorProto_DataType_FLOAT || out_dims.size() != 4) continue;
      auto strides = AttrInts(*conv, "strides", {1, 1});
      auto dilations = AttrInts(*conv, "dilations", {1, 1});
      auto pads = AttrInts(*conv, "pads", {0, 0, 0, 0});
      if (strides.size() < 2 || dilations.size() < 2 || pads.size() != 4) continue;
      const int64_t sh = strides[0], sw = strides[1];
      if ((sh != 1 && sh != 2) || (sw != 1 && sw != 2) ||
          dilations[0] != 1 || dilations[1] != 1) continue;
      auto pit = prod.find(ins[0]->Name());
      if (pit == prod.end() || !pit->second || pit->second->OpType() != "DequantizeLinear") continue;
      const Node* xdq = pit->second;
      if (xdq->InputDefs().size() < 2 || !xdq->InputDefs()[0] || !xdq->InputDefs()[0]->Exists()) continue;
      const std::string x_q_name = xdq->InputDefs()[0]->Name();
      const NodeArg* xq_arg = graph.GetNodeArg(x_q_name);
      std::vector<int64_t> x_dims;
      int x_q_et = 0;
      if (!GetShapeInfo(xq_arg, x_dims, x_q_et)) continue;
      {
        const auto* tp = xq_arg ? xq_arg->TypeAsProto() : nullptr;
        if (!tp || !tp->has_tensor_type()) continue;
        x_q_et = tp->tensor_type().elem_type();
      }
      if (x_q_et != ONNX_NAMESPACE::TensorProto_DataType_UINT8 ||
          x_dims.size() != 4 || x_dims[0] != 1) continue;
      const int64_t Cin = x_dims[1];
      float x_scale = 0.0f;
      int64_t x_zp = 0;
      if (!ReadScalarFloatGraph(graph, arg_name(xdq->InputDefs()[1]), &x_scale)) continue;
      if (xdq->InputDefs().size() > 2 && xdq->InputDefs()[2] && xdq->InputDefs()[2]->Exists()) {
        if (!ReadScalarIntGraph(graph, arg_name(xdq->InputDefs()[2]), &x_zp, nullptr)) continue;
      }
      auto wit = prod.find(ins[1]->Name());
      if (wit == prod.end() || !wit->second || wit->second->OpType() != "DequantizeLinear") continue;
      const Node* wdq = wit->second;
      if (wdq->InputDefs().size() < 2 || !wdq->InputDefs()[0] || !wdq->InputDefs()[0]->Exists()) continue;
      const std::string w_init_name = wdq->InputDefs()[0]->Name();
      const TensorProto* wtp = graph.GetConstantInitializer(w_init_name, true);
      if (!wtp || wtp->data_type() != ONNX_NAMESPACE::TensorProto_DataType_INT8 ||
          wtp->dims_size() != 4) continue;
      std::vector<int64_t> w_shape(wtp->dims().begin(), wtp->dims().end());
      const int64_t Cout = w_shape[0], KH = w_shape[2], KW = w_shape[3];
      if (w_shape[1] != 1 || Cout != Cin || group != Cin || Cout != out_dims[1] ||
          KH <= 0 || KW <= 0 || KH * KW > 64 || out_dims[0] != 1) continue;
      std::vector<float> w_scales_in;
      std::vector<int64_t> w_zps_in;
      if (!read_init_floats(arg_name(wdq->InputDefs()[1]), w_scales_in) || w_scales_in.empty()) continue;
      if (wdq->InputDefs().size() > 2 && wdq->InputDefs()[2] && wdq->InputDefs()[2]->Exists()) {
        if (!read_init_ints(arg_name(wdq->InputDefs()[2]), w_zps_in)) continue;
      } else {
        w_zps_in.assign(1, 0);
      }
      if (w_zps_in.empty() || (w_zps_in.size() != 1 && w_zps_in.size() != static_cast<size_t>(Cout))) continue;
      bool wz_ok = true;
      for (int64_t z : w_zps_in) if (z != 0) { wz_ok = false; break; }
      if (!wz_ok) continue;
      if (w_scales_in.size() != 1 && w_scales_in.size() != static_cast<size_t>(Cout)) continue;
      std::vector<float> w_scale(static_cast<size_t>(Cout));
      for (int64_t c = 0; c < Cout; ++c)
        w_scale[c] = (w_scales_in.size() == 1) ? w_scales_in[0] : w_scales_in[c];
      std::vector<float> bias_real(static_cast<size_t>(Cout), 0.0f);
      const Node* bdq = nullptr;
      if (ins.size() > 2 && ins[2] && ins[2]->Exists()) {
        const std::string bname = ins[2]->Name();
        auto bit = prod.find(bname);
        if (bit != prod.end() && bit->second && bit->second->OpType() == "DequantizeLinear") {
          bdq = bit->second;
          if (bdq->InputDefs().size() < 2 || !bdq->InputDefs()[0] || !bdq->InputDefs()[0]->Exists()) continue;
          const TensorProto* bqtp = graph.GetConstantInitializer(bdq->InputDefs()[0]->Name(), true);
          if (!bqtp || bqtp->data_type() != ONNX_NAMESPACE::TensorProto_DataType_INT32) {
            bdq = nullptr;
          } else {
            std::vector<int64_t> bq;
            std::vector<float> bs;
            std::vector<int64_t> bz;
            if (!ReadTensorInts(*bqtp, bq) || bq.size() != static_cast<size_t>(Cout)) bdq = nullptr;
            else if (!read_init_floats(arg_name(bdq->InputDefs()[1]), bs) || bs.empty() ||
                     (bs.size() != 1 && bs.size() != static_cast<size_t>(Cout))) bdq = nullptr;
            else if (!read_init_ints(arg_name(bdq->InputDefs()[2]), bz) || bz.empty() ||
                     (bz.size() != 1 && bz.size() != static_cast<size_t>(Cout))) bdq = nullptr;
            else {
              for (int64_t c = 0; c < Cout; ++c) {
                const float sc = (bs.size() == 1) ? bs[0] : bs[c];
                const int64_t z = (bz.size() == 1) ? bz[0] : bz[c];
                bias_real[c] = static_cast<float>(bq[c] - z) * sc;
              }
            }
          }
        } else {
          const TensorProto* btp = graph.GetConstantInitializer(bname, true);
          std::vector<float> bf;
          if (!btp || !ReadTensorFloats(*btp, bf) || bf.size() != static_cast<size_t>(Cout)) continue;
          bias_real = bf;
        }
        if (bdq == nullptr && !graph.GetConstantInitializer(bname, true)) continue;
      }
      auto cons = live_consumers(conv_out);
      if (cons.size() != 1 || !cons[0] || cons[0]->OpType() != "QuantizeLinear") continue;
      const Node* out_q = cons[0];
      if (out_q->OutputDefs().size() != 1 || !out_q->OutputDefs()[0] || !out_q->OutputDefs()[0]->Exists()) continue;
      const std::string out_q_name = out_q->OutputDefs()[0]->Name();
      if (graph_outs.count(out_q_name)) continue;
      const auto* oqtp = out_q->OutputDefs()[0]->TypeAsProto();
      if (!oqtp || !oqtp->has_tensor_type() ||
          oqtp->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_UINT8) continue;
      float y_scale = 0.0f;
      int64_t y_zp = 0;
      if (!ReadScalarFloatGraph(graph, arg_name(out_q->InputDefs()[1]), &y_scale)) continue;
      if (out_q->InputDefs().size() > 2 && out_q->InputDefs()[2] && out_q->InputDefs()[2]->Exists()) {
        if (!ReadScalarIntGraph(graph, arg_name(out_q->InputDefs()[2]), &y_zp, nullptr)) continue;
      }
      std::vector<int64_t> w_ints;
      const size_t Kdw = static_cast<size_t>(KH * KW);
      if (!ReadTensorInts(*wtp, w_ints) || w_ints.size() != static_cast<size_t>(Cout) * Kdw) continue;
      const float inv_y = (y_scale != 0.0f) ? (1.0f / y_scale) : 0.0f;
      QdqDwInfo info;
      info.scale_mul.resize(static_cast<size_t>(Cout));
      info.bias_scaled.resize(static_cast<size_t>(Cout));
      for (int64_t c = 0; c < Cout; ++c) {
        int64_t sum_w = 0;
        for (size_t k = 0; k < Kdw; ++k) sum_w += w_ints[static_cast<size_t>(c) * Kdw + k];
        info.scale_mul[c] = x_scale * w_scale[c] * inv_y;
        const float eff = bias_real[c] - static_cast<float>(x_zp) * x_scale *
                                              w_scale[c] * static_cast<float>(sum_w);
        info.bias_scaled[c] = eff * inv_y + static_cast<float>(y_zp);
      }
      info.x_q_name = x_q_name;
      info.w_init_name = w_init_name;
      info.out_q_name = out_q_name;
      info.x_shape = x_dims;
      info.w_shape = w_shape;
      info.Cout = static_cast<uint32_t>(Cout);
      info.K = static_cast<uint32_t>(KH * KW);
      info.x_zp = static_cast<int>(x_zp);
      qdq_dws[conv] = std::move(info);
      qdq_skip_nodes.insert(out_q);
      if (live_consumers(xdq->OutputDefs()[0]->Name()).size() == 1) qdq_skip_nodes.insert(xdq);
      if (wdq->OutputDefs().size() == 1 &&
          live_consumers(wdq->OutputDefs()[0]->Name()).size() == 1) qdq_skip_nodes.insert(wdq);
      if (bdq && bdq->OutputDefs().size() == 1 &&
          live_consumers(bdq->OutputDefs()[0]->Name()).size() == 1) qdq_skip_nodes.insert(bdq);
    }

    // Detect DQ -> op -> Q uint8-io patterns (MaxPool, Concat, GAP, layout copy).
    auto dq_scalar = [&](const Node* dq, float* sc, int64_t* zp) -> bool {
      if (!dq || dq->OpType() != "DequantizeLinear" || dq->InputDefs().size() < 2 ||
          !dq->InputDefs()[0] || !dq->InputDefs()[0]->Exists()) return false;
      if (!ReadScalarFloatGraph(graph, arg_name(dq->InputDefs()[1]), sc)) return false;
      *zp = 0;
      if (dq->InputDefs().size() > 2 && dq->InputDefs()[2] && dq->InputDefs()[2]->Exists()) {
        if (!ReadScalarIntGraph(graph, arg_name(dq->InputDefs()[2]), zp, nullptr)) return false;
      }
      return true;
    };
    for (auto idx : graph.GetNodesInTopologicalOrder()) {
      const Node* node = graph.GetNode(idx);
      if (!node) continue;
      const auto& op = node->OpType();
      const bool is_mp = (op == "MaxPool");
      const bool is_cat = (op == "Concat");
      const bool is_gap = (op == "GlobalAveragePool");
      const bool is_copy = (op == "Flatten" || op == "Reshape" || op == "Squeeze");
      const bool is_transpose = (op == "Transpose");
      if (!is_mp && !is_cat && !is_gap && !is_copy && !is_transpose) continue;
      const auto& ins = node->InputDefs();
      const auto& outs = node->OutputDefs();
      if (ins.empty() || outs.size() != 1 || !outs[0] || !outs[0]->Exists()) continue;
      if (is_cat && ins.size() != 2) continue;
      if (!ins[0] || !ins[0]->Exists()) continue;
      auto p0 = prod.find(ins[0]->Name());
      if (p0 == prod.end() || !p0->second || p0->second->OpType() != "DequantizeLinear") continue;
      const Node* xdq = p0->second;
      if (xdq->InputDefs().empty() || !xdq->InputDefs()[0] || !xdq->InputDefs()[0]->Exists()) continue;
      const std::string xq_name = xdq->InputDefs()[0]->Name();
      const NodeArg* xq_arg = graph.GetNodeArg(xq_name);
      std::vector<int64_t> x_shape;
      int x_et = 0;
      if (!GetShapeInfo(xq_arg, x_shape, x_et)) continue;
      {
        const auto* tp = xq_arg ? xq_arg->TypeAsProto() : nullptr;
        if (!tp || !tp->has_tensor_type()) continue;
        x_et = tp->tensor_type().elem_type();
      }
      if (x_et != ONNX_NAMESPACE::TensorProto_DataType_UINT8) continue;
      float xs = 0.0f; int64_t xzp = 0;
      if (!dq_scalar(xdq, &xs, &xzp)) continue;
      const std::string out_name = outs[0]->Name();
      auto ocons = live_consumers(out_name);
      if (ocons.size() != 1 || !ocons[0] || ocons[0]->OpType() != "QuantizeLinear") continue;
      const Node* oq = ocons[0];
      if (oq->OutputDefs().size() != 1 || !oq->OutputDefs()[0] || !oq->OutputDefs()[0]->Exists()) continue;
      const std::string oq_name = oq->OutputDefs()[0]->Name();
      if (graph_outs.count(oq_name)) continue;
      const auto* oqtp = oq->OutputDefs()[0]->TypeAsProto();
      if (!oqtp || !oqtp->has_tensor_type() ||
          oqtp->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_UINT8) continue;
      float ys = 0.0f; int64_t yzp = 0;
      if (!ReadScalarFloatGraph(graph, arg_name(oq->InputDefs()[1]), &ys)) continue;
      if (oq->InputDefs().size() > 2 && oq->InputDefs()[2] && oq->InputDefs()[2]->Exists()) {
        if (!ReadScalarIntGraph(graph, arg_name(oq->InputDefs()[2]), &yzp, nullptr)) continue;
      }
      std::vector<int64_t> out_shape;
      int out_et = 0;
      if (!GetShapeInfo(outs[0], out_shape, out_et)) continue;
      QdqU8OpInfo info;
      info.x_q_name = xq_name;
      info.out_q_name = oq_name;
      info.x_shape = x_shape;
      bool ok = false;
      if (is_mp) {
        if (xs != ys || xzp != yzp) continue;
        auto ks = AttrInts(*node, "kernel_shape", {});
        auto strides = AttrInts(*node, "strides", {1, 1});
        auto pads = AttrInts(*node, "pads", {0, 0, 0, 0});
        if (ks.size() != 2 || strides.size() < 2 || pads.size() != 4) continue;
        if (AttrInt(*node, "ceil_mode", 0) != 0) continue;
        const std::string ap = AttrString(*node, "auto_pad", "NOTSET");
        if (ap != "NOTSET") continue;
        if (x_shape.size() != 4 || out_shape.size() != 4) continue;
        info.op_code = OPENHEX_HTP_OP_QDQ_MAXPOOL_U8;
        info.attrs[0] = ks[0]; info.attrs[1] = ks[1];
        info.attrs[2] = strides[0]; info.attrs[3] = strides[1];
        info.attrs[4] = pads[0]; info.attrs[5] = pads[1];
        info.attrs[6] = pads[2]; info.attrs[7] = pads[3];
        ok = true;
      } else if (is_cat) {
        if (!ins[1] || !ins[1]->Exists() || x_shape.size() != 4) continue;
        auto p1 = prod.find(ins[1]->Name());
        if (p1 == prod.end() || !p1->second || p1->second->OpType() != "DequantizeLinear") continue;
        const Node* bdq = p1->second;
        if (bdq->InputDefs().empty() || !bdq->InputDefs()[0] || !bdq->InputDefs()[0]->Exists()) continue;
        const std::string bq_name = bdq->InputDefs()[0]->Name();
        const NodeArg* bq_arg = graph.GetNodeArg(bq_name);
        std::vector<int64_t> b_shape;
        int b_et = 0;
        if (!GetShapeInfo(bq_arg, b_shape, b_et)) continue;
        {
          const auto* tp = bq_arg ? bq_arg->TypeAsProto() : nullptr;
          if (!tp || !tp->has_tensor_type()) continue;
          b_et = tp->tensor_type().elem_type();
        }
        if (b_et != ONNX_NAMESPACE::TensorProto_DataType_UINT8 || b_shape.size() != 4) continue;
        float bs = 0.0f; int64_t bzp = 0;
        if (!dq_scalar(bdq, &bs, &bzp)) continue;
        const int axis_raw = static_cast<int>(AttrInt(*node, "axis", 0));
        const int axis = (axis_raw < 0) ? (axis_raw + 4) : axis_raw;
        if (axis < 0 || axis > 3) continue;
        const float ra = xs / ys;
        const float rb = bs / ys;
        info.op_code = OPENHEX_HTP_OP_QDQ_CONCAT_U8;
        info.b_q_name = bq_name;
        info.b_shape = b_shape;
        info.has_b = true;
        info.attrs[0] = axis;
        info.fattr[0] = ra;
        info.fattr[1] = static_cast<float>(yzp) - static_cast<float>(xzp) * ra;
        info.fattr[2] = rb;
        info.fattr[3] = static_cast<float>(yzp) - static_cast<float>(bzp) * rb;
        qdq_skip_nodes.insert(oq);
        if (live_consumers(xdq->OutputDefs()[0]->Name()).size() == 1) qdq_skip_nodes.insert(xdq);
        if (live_consumers(bdq->OutputDefs()[0]->Name()).size() == 1) qdq_skip_nodes.insert(bdq);
        qdq_u8ops[node] = std::move(info);
        continue;
      } else if (is_gap) {
        if (x_shape.size() != 4) continue;
        const float inv_hw = 1.0f / static_cast<float>(x_shape[2] * x_shape[3]);
        const float r = xs * inv_hw / ys;
        info.op_code = OPENHEX_HTP_OP_QDQ_POOL_GLOBAL_U8;
        info.fattr[0] = r;
        info.fattr[1] = static_cast<float>(yzp) - static_cast<float>(xzp) * r;
        ok = true;
      } else if (is_copy) {
        int64_t nx = 1, no = 1;
        for (int64_t d : x_shape) nx *= d;
        for (int64_t d : out_shape) no *= d;
        if (nx != no) continue;
        const float r = xs / ys;
        info.op_code = OPENHEX_HTP_OP_QDQ_COPY_U8;
        info.fattr[0] = r;
        info.fattr[1] = static_cast<float>(yzp) - static_cast<float>(xzp) * r;
        ok = true;
      } else if (is_transpose) {
        if (x_shape.size() != 4 || out_shape.size() != 4) continue;
        auto perm = AttrInts(*node, "perm", {0, 1, 2, 3});
        if (perm.size() != 4) continue;
        int64_t nx = 1, no = 1;
        for (int64_t d : x_shape) nx *= d;
        for (int64_t d : out_shape) no *= d;
        if (nx != no) continue;
        const float r = xs / ys;
        const float off = static_cast<float>(yzp) - static_cast<float>(xzp) * r;
        if (r != 1.0f || off != 0.0f) continue;
        info.op_code = OPENHEX_HTP_OP_QDQ_TRANSPOSE_U8;
        for (int k = 0; k < 4; ++k) info.attrs[k] = perm[k];
        info.fattr[0] = 1.0f;
        info.fattr[1] = 0.0f;
        ok = true;
      }
      if (!ok) continue;
      qdq_u8ops[node] = std::move(info);
      qdq_skip_nodes.insert(oq);
      if (live_consumers(xdq->OutputDefs()[0]->Name()).size() == 1) qdq_skip_nodes.insert(xdq);
    }

    // Detect DQ -> Add (+Relu) -> Q residual chains.  Each Add stage becomes
    // one fused op; intermediate stages pass a float accumulator to the next.
    {
      std::unordered_map<std::string, const Node*> eff_to_add;
      for (auto idx : graph.GetNodesInTopologicalOrder()) {
        const Node* add = graph.GetNode(idx);
        if (!add || add->OpType() != "Add") continue;
        const auto& ins = add->InputDefs();
        const auto& outs = add->OutputDefs();
        if (ins.size() != 2 || outs.size() != 1 || !outs[0] || !outs[0]->Exists()) continue;
        if (!ins[0] || !ins[1] || !ins[0]->Exists() || !ins[1]->Exists()) continue;
        std::vector<int64_t> shape;
        int et = 0;
        if (!GetShapeInfo(outs[0], shape, et) || et != ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
            shape.size() != 4) continue;
        QdqAddStage st;
        st.add = add;
        st.shape = shape;
        const std::string add_out = outs[0]->Name();
        auto ac = live_consumers(add_out);
        const Node* relu = nullptr;
        bool ok = true;
        int relu_cnt = 0, other_cnt = 0;
        for (const Node* c : ac) {
          if (!c) { ok = false; break; }
          if (c->OpType() == "Relu") { relu = c; relu_cnt++; }
          else other_cnt++;
        }
        if (!ok || relu_cnt > 1) continue;
        if (relu_cnt == 1 && other_cnt != 0) continue;
        if (relu_cnt == 0) relu = nullptr;
        std::string eff_name = add_out;
        if (relu) {
          if (relu->OutputDefs().size() != 1 || !relu->OutputDefs()[0] || !relu->OutputDefs()[0]->Exists()) continue;
          std::vector<int64_t> rshape;
          int ret = 0;
          if (!GetShapeInfo(relu->OutputDefs()[0], rshape, ret) ||
              ret != ONNX_NAMESPACE::TensorProto_DataType_FLOAT || rshape != shape) continue;
          st.relu = relu;
          st.relu_flag = true;
          eff_name = relu->OutputDefs()[0]->Name();
        }
        st.eff_name = eff_name;
        auto ec = live_consumers(eff_name);
        std::vector<const Node*> qs;
        std::vector<const Node*> nexts;
        for (const Node* c : ec) {
          if (!c) { ok = false; break; }
          if (c->OpType() == "QuantizeLinear") qs.push_back(c);
          else if (c->OpType() == "Add") nexts.push_back(c);
          else { ok = false; break; }
        }
        if (!ok || qs.size() != 1 || nexts.size() > 1) continue;
        const Node* q = qs[0];
        if (q->OutputDefs().size() != 1 || !q->OutputDefs()[0] || !q->OutputDefs()[0]->Exists()) continue;
        const std::string oq_name = q->OutputDefs()[0]->Name();
        if (graph_outs.count(oq_name)) continue;
        const auto* oqtp = q->OutputDefs()[0]->TypeAsProto();
        if (!oqtp || !oqtp->has_tensor_type() ||
            oqtp->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_UINT8) continue;
        float ys = 0.0f; int64_t yzp = 0;
        if (q->InputDefs().size() < 2 || !ReadScalarFloatGraph(graph, arg_name(q->InputDefs()[1]), &ys)) continue;
        if (q->InputDefs().size() > 2 && q->InputDefs()[2] && q->InputDefs()[2]->Exists()) {
          if (!ReadScalarIntGraph(graph, arg_name(q->InputDefs()[2]), &yzp, nullptr)) continue;
        }
        st.q = q;
        st.out_q_name = oq_name;
        st.out_scale = ys;
        st.out_zp = static_cast<float>(yzp);
        st.next_add = nexts.empty() ? nullptr : nexts[0];
        qdq_add_ops[add] = std::move(st);
        eff_to_add[eff_name] = add;
      }
      for (auto& kv : qdq_add_ops) {
        const Node* add = kv.first;
        QdqAddStage& st = kv.second;
        const auto& ins = add->InputDefs();
        bool in_dq[2] = {false, false};
        const Node* in_prev[2] = {nullptr, nullptr};
        std::string in_dq_prod[2];
        float bsc[2] = {0.0f, 0.0f};
        int64_t bzp[2] = {0, 0};
        bool ok = true;
        for (int k = 0; k < 2; ++k) {
          const std::string iname = ins[k]->Name();
          auto pit = prod.find(iname);
          if (pit == prod.end() || !pit->second) { ok = false; break; }
          const Node* pn = pit->second;
          if (pn->OpType() == "DequantizeLinear") {
            const NodeArg* qa = graph.GetNodeArg(pn->InputDefs()[0]->Name());
            std::vector<int64_t> qshape; int qet = 0;
            if (!qa || !GetShapeInfo(qa, qshape, qet)) { ok = false; break; }
            {
              const auto* tp = qa->TypeAsProto();
              if (!tp || !tp->has_tensor_type()) { ok = false; break; }
              qet = tp->tensor_type().elem_type();
            }
            if (qet != ONNX_NAMESPACE::TensorProto_DataType_UINT8 || qshape != st.shape) { ok = false; break; }
            if (!dq_scalar(pn, &bsc[k], &bzp[k])) { ok = false; break; }
            in_dq[k] = true;
            in_dq_prod[k] = pn->InputDefs()[0]->Name();
          } else {
            auto eit = eff_to_add.find(iname);
            if (eit == eff_to_add.end()) { ok = false; break; }
            in_prev[k] = eit->second;
          }
        }
        if (!ok) { st.valid = false; continue; }
        if (in_dq[0] && in_dq[1]) {
          st.valid = true;
          st.prev_add = nullptr;
          st.branch_scale[0] = bsc[0]; st.branch_zp[0] = bzp[0];
          st.branch_scale[1] = bsc[1]; st.branch_zp[1] = bzp[1];
        } else if (in_dq[0] != in_dq[1]) {
          const int dk = in_dq[0] ? 0 : 1;
          const int pk = 1 - dk;
          st.valid = true;
          st.prev_add = in_prev[pk];
          st.branch_scale[0] = bsc[dk]; st.branch_zp[0] = bzp[dk];
        } else {
          st.valid = false;
        }
      }
      // Need q tensor names for branch inputs; store in separate side map.
      std::unordered_map<const Node*, std::vector<std::string>> add_branch_q;
      std::unordered_map<const Node*, const Node*> add_branch_dq;
      for (auto& kv : qdq_add_ops) {
        QdqAddStage& st = kv.second;
        if (!st.valid) continue;
        const auto& ins = kv.first->InputDefs();
        std::vector<std::string> qnames;
        for (int k = 0; k < 2; ++k) {
          auto pit = prod.find(ins[k]->Name());
          if (pit != prod.end() && pit->second && pit->second->OpType() == "DequantizeLinear") {
            const std::string qn = pit->second->InputDefs()[0]->Name();
            std::vector<int64_t> qsh; int qet = 0;
            if (GetShapeInfo(graph.GetNodeArg(qn), qsh, qet)) {
              const auto* tp = graph.GetNodeArg(qn)->TypeAsProto();
              if (tp && tp->has_tensor_type() && tp->tensor_type().elem_type() == ONNX_NAMESPACE::TensorProto_DataType_UINT8 &&
                  qsh == st.shape) {
                qnames.push_back(qn);
              }
            }
          }
        }
        add_branch_q[kv.first] = qnames;
      }
      // Validate prev/next consistency and branch count.
      bool changed = true;
      while (changed) {
        changed = false;
        for (auto& kv : qdq_add_ops) {
          QdqAddStage& st = kv.second;
          if (!st.valid) continue;
          const int nb = static_cast<int>(add_branch_q[kv.first].size());
          if ((st.prev_add == nullptr && nb != 2) || (st.prev_add != nullptr && nb != 1)) {
            st.valid = false; changed = true; continue;
          }
          if (st.prev_add) {
            auto pit = qdq_add_ops.find(st.prev_add);
            if (pit == qdq_add_ops.end() || !pit->second.valid || pit->second.next_add != kv.first) {
              st.valid = false; changed = true; continue;
            }
          }
          if (st.next_add) {
            auto nit = qdq_add_ops.find(st.next_add);
            if (nit == qdq_add_ops.end() || !nit->second.valid || nit->second.prev_add != kv.first) {
              st.valid = false; changed = true; continue;
            }
          }
        }
      }
      for (auto& kv : qdq_add_ops) {
        QdqAddStage& st = kv.second;
        if (!st.valid) continue;
        st.branch_q_names = add_branch_q[kv.first];
        st.has_next = (st.next_add != nullptr);
        qdq_skip_nodes.insert(st.add);
        if (st.relu) qdq_skip_nodes.insert(st.relu);
        qdq_skip_nodes.insert(st.q);
        const auto& ins = st.add->InputDefs();
        for (int k = 0; k < 2; ++k) {
          auto pit = prod.find(ins[k]->Name());
          if (pit != prod.end() && pit->second && pit->second->OpType() == "DequantizeLinear" &&
              live_consumers(pit->second->OutputDefs()[0]->Name()).size() == 1) {
            qdq_skip_nodes.insert(pit->second);
          }
        }
      }
    }
  }

  if (enable_qdq_int8) {
    for (const auto& kv : qdq_add_ops) {
      const QdqAddStage& st = kv.second;
      if (!st.valid || st.shape.size() != 4) continue;
      if (st.shape[1] <= 0 || st.shape[2] <= 0 || st.shape[3] <= 0) continue;
      const uint64_t nrt = (static_cast<uint64_t>(st.shape[2]) *
                            static_cast<uint64_t>(st.shape[3]) + 63u) / 64u;
      const uint64_t ncb = (static_cast<uint64_t>(st.shape[1]) + 31u) / 32u;
      const uint64_t bytes = nrt * ncb * 2048u * 2u;
      if (bytes > max_add_tail_bytes)
        max_add_tail_bytes = static_cast<size_t>(bytes);
    }
  }

  // Fuse residual Add (+Relu) chains into their Conv QDQ producer decode.
  if (enable_qdq_int8) {
    std::unordered_map<std::string, const Node*> prod;
    for (auto oi : graph.GetNodesInTopologicalOrder()) {
      const Node* n = graph.GetNode(oi);
      if (!n) continue;
      for (const NodeArg* o : n->OutputDefs())
        if (o && o->Exists()) prod[o->Name()] = n;
    }
    std::unordered_map<std::string, const Node*> conv_by_q;
    for (const auto& kv : qdq_convs) conv_by_q[kv.second.out_q_name] = kv.first;
    std::unordered_map<const Node*, int> topo_pos;
    {
      int tp = 0;
      for (auto oi : graph.GetNodesInTopologicalOrder()) {
        const Node* n = graph.GetNode(oi);
        if (n) topo_pos[n] = tp++;
      }
    }
    auto is_blocked_producer = [&](const std::string& qn) -> bool {
      auto pit = prod.find(qn);
      if (pit == prod.end() || !pit->second) return false;
      const Node* pn = pit->second;
      if (pn->OpType() == "QuantizeLinear") {
        if (pn->InputDefs().empty() || !pn->InputDefs()[0]) return false;
        auto pit2 = prod.find(pn->InputDefs()[0]->Name());
        if (pit2 == prod.end() || !pit2->second) return false;
        const Node* pp = pit2->second;
        return qdq_convs.count(pp) != 0 || qdq_dws.count(pp) != 0 ||
               qdq_u8ops.count(pp) != 0;
      }
      return qdq_convs.count(pn) != 0 || qdq_dws.count(pn) != 0 ||
             qdq_u8ops.count(pn) != 0;
    };
    std::vector<const Node*> add_order;
    for (const auto& kv : qdq_add_ops)
      if (kv.second.valid) add_order.push_back(kv.first);
    std::sort(add_order.begin(), add_order.end(),
              [&](const Node* a, const Node* b) {
                return topo_pos[a] < topo_pos[b];
              });
    struct PendingAdd {
      const Node* conv = nullptr;
      const Node* prev_add = nullptr;
      const Node* next_add = nullptr;
      bool mode1 = false;
      bool relu = false;
      bool has_tail = false;
      std::string short_name;
      std::string tail_name;
      std::string out_q_name;
      std::vector<float> params;
      std::vector<int64_t> shape;
    };
    std::unordered_map<const Node*, PendingAdd> pend;
    std::unordered_map<const Node*, const Node*> cand_conv;
    for (const Node* add : add_order) {
      auto it_add = qdq_add_ops.find(add);
      if (it_add == qdq_add_ops.end()) continue;
      QdqAddStage& st = it_add->second;
      if (!st.valid) continue;
      const bool mode1 = (st.prev_add != nullptr);
      const Node* conv_node = nullptr;
      int cbranch = -1;
      const int conv_pos_limit = topo_pos[add];
      for (size_t bi = 0; bi < st.branch_q_names.size(); ++bi) {
        auto qit = conv_by_q.find(st.branch_q_names[bi]);
        if (qit == conv_by_q.end()) continue;
        const Node* cand = qit->second;
        if (!cand || cand->OpType() != "Conv") continue;
        const QdqConvInfo& ci0 = qdq_convs[cand];
        if (ci0.add_fused) continue;
        auto qcons = live_consumers(ci0.out_q_name);
        if (qcons.size() != 1 || !qcons[0] || qcons[0]->OpType() != "DequantizeLinear") continue;
        const Node* bdq = qcons[0];
        if (bdq->OutputDefs().empty() || !bdq->OutputDefs()[0]) continue;
        auto dcons = live_consumers(bdq->OutputDefs()[0]->Name());
        if (dcons.size() != 1 || dcons[0] != add) continue;
        const int cpos = topo_pos[cand];
        if (cpos > conv_pos_limit) continue;
        if (!mode1) {
          if (st.branch_q_names.size() != 2) continue;
          const int oi_try = 1 - static_cast<int>(bi);
          const std::string& oq = st.branch_q_names[static_cast<size_t>(oi_try)];
          if (!is_blocked_producer(oq)) continue;
          auto pit = prod.find(oq);
          if (pit == prod.end() || !pit->second) continue;
          if (topo_pos[pit->second] >= cpos) continue;
          conv_node = cand;
          cbranch = static_cast<int>(bi);
          break;
        } else {
          if (st.branch_q_names.size() != 1 || bi != 0) continue;
          auto cpit = cand_conv.find(st.prev_add);
          if (cpit == cand_conv.end() || !cpit->second) continue;
          if (topo_pos[cpit->second] >= cpos) continue;
          conv_node = cand;
          cbranch = 0;
          break;
        }
      }
      if (!conv_node || cbranch < 0) continue;
      cand_conv[add] = conv_node;
      PendingAdd pa;
      pa.conv = conv_node;
      pa.prev_add = st.prev_add;
      pa.next_add = st.next_add;
      pa.mode1 = mode1;
      pa.relu = st.relu_flag;
      pa.has_tail = (st.next_add != nullptr);
      pa.out_q_name = st.out_q_name;
      pa.shape = st.shape;
      const float inv_y = (st.out_scale != 0.0f) ? (1.0f / st.out_scale) : 0.0f;
      if (!mode1) {
        const int oi = 1 - cbranch;
        pa.params.push_back(st.branch_scale[cbranch]);
        pa.params.push_back(-st.branch_zp[cbranch] * st.branch_scale[cbranch]);
        pa.params.push_back(st.branch_scale[oi]);
        pa.params.push_back(-st.branch_zp[oi] * st.branch_scale[oi]);
        pa.params.push_back(inv_y);
        pa.params.push_back(st.out_zp);
        pa.short_name = st.branch_q_names[static_cast<size_t>(oi)];
      } else {
        pa.params.push_back(st.branch_scale[0]);
        pa.params.push_back(-st.branch_zp[0] * st.branch_scale[0]);
        pa.params.push_back(inv_y);
        pa.params.push_back(st.out_zp);
        float ratio = 1.0f;
        if (st.prev_add && st.out_scale != 0.0f) {
          auto pit = qdq_add_ops.find(st.prev_add);
          if (pit != qdq_add_ops.end() && pit->second.out_scale != 0.0f)
            ratio = pit->second.out_scale / st.out_scale;
        }
        pa.params.push_back(ratio);
        pa.short_name = st.prev_add->Name() + "__add_tail";
      }
      if (pa.has_tail) pa.tail_name = add->Name() + "__add_tail";
      pend[add] = std::move(pa);
    }
    // Chain closure: fused adds must form whole chains.
    bool changed = true;
    while (changed) {
      changed = false;
      for (auto it = pend.begin(); it != pend.end();) {
        const Node* add = it->first;
        const QdqAddStage& st = qdq_add_ops[add];
        bool drop = false;
        if (st.prev_add && !pend.count(st.prev_add)) drop = true;
        if (st.next_add && !pend.count(st.next_add)) drop = true;
        if (drop) { it = pend.erase(it); changed = true; }
        else ++it;
      }
    }
    // Non-overlap: a VTCM tail producer/consumer pair must not have another
    // tail-writing fused add between them in execution order.
    bool conflict = true;
    while (conflict) {
      conflict = false;
      for (const auto& kv : pend) {
        const PendingAdd& p = kv.second;
        if (!p.has_tail) continue;
        const int P = topo_pos[p.conv];
        auto nit = pend.find(p.next_add);
        if (nit == pend.end()) continue;
        const int C = topo_pos[nit->second.conv];
        for (const auto& kv2 : pend) {
          if (kv2.first == kv.first || !kv2.second.has_tail) continue;
          const int P2 = topo_pos[kv2.second.conv];
          if (P < P2 && P2 < C) { conflict = true; break; }
        }
        if (conflict) break;
      }
      if (conflict) {
        // Drop every pending add that has a tail (conservative fallback).
        for (auto it = pend.begin(); it != pend.end();) {
          if (it->second.has_tail) it = pend.erase(it);
          else ++it;
        }
        bool ch = true;
        while (ch) {
          ch = false;
          for (auto it = pend.begin(); it != pend.end();) {
            const QdqAddStage& st = qdq_add_ops[it->first];
            bool drop = (st.prev_add && !pend.count(st.prev_add)) ||
                        (st.next_add && !pend.count(st.next_add));
            if (drop) { it = pend.erase(it); ch = true; }
            else ++it;
          }
        }
        conflict = false;
      }
    }
    std::vector<const Node*> fused_adds;
    // Reserve VTCM tail space only for residual Add chains that actually pass
    // an int16 accumulator tail from one fused Add stage to the next.
    max_add_tail_bytes = 0;
    for (const auto& kv : pend) {
      const PendingAdd& pa = kv.second;
      if (!pa.has_tail || pa.shape.size() != 4) continue;
      if (pa.shape[1] <= 0 || pa.shape[2] <= 0 || pa.shape[3] <= 0) continue;
      const uint64_t nrt = (static_cast<uint64_t>(pa.shape[2]) *
                            static_cast<uint64_t>(pa.shape[3]) + 63u) / 64u;
      const uint64_t ncb = (static_cast<uint64_t>(pa.shape[1]) + 31u) / 32u;
      const uint64_t bytes = nrt * ncb * 2048u * 2u;
      if (bytes > max_add_tail_bytes) max_add_tail_bytes = static_cast<size_t>(bytes);
    }
    for (const auto& kv : pend) {
      const Node* add = kv.first;
      const PendingAdd& pa = kv.second;
      QdqAddStage& st = qdq_add_ops[add];
      QdqConvInfo& ci = qdq_convs[pa.conv];
      ci.add_fused = true;
      ci.add_shape = pa.shape;
      ci.add_relu = pa.relu;
      ci.add_mode1 = pa.mode1;
      ci.add_params = pa.params;
      ci.add_short_name = pa.short_name;
      if (pa.has_tail) {
        ci.add_has_tail = true;
        ci.add_tail_name = pa.tail_name;
      }
      ci.out_q_name = pa.out_q_name;
      qdq_skip_nodes.insert(add);
      if (st.relu) qdq_skip_nodes.insert(st.relu);
      qdq_skip_nodes.insert(st.q);
      fused_adds.push_back(add);
    }
    for (const Node* a : fused_adds) qdq_add_ops.erase(a);
  }

  // Mark QDQ uint8 tensors stored in the HMX tile-major blocked layout.
  {
    for (const auto& kv : qdq_convs) q_blocked.insert(kv.second.out_q_name);
    for (const auto& kv : qdq_dws) q_blocked.insert(kv.second.out_q_name);
    for (const auto& kv : qdq_add_ops)
      if (kv.second.valid) q_blocked.insert(kv.second.out_q_name);
    for (const auto& kv : qdq_u8ops) {
      if (kv.second.op_code == OPENHEX_HTP_OP_QDQ_MAXPOOL_U8 ||
          kv.second.op_code == OPENHEX_HTP_OP_QDQ_CONCAT_U8) {
        q_blocked.insert(kv.second.out_q_name);
      }
    }
  }

  // Fuse single-consumer QuantizeLinear -> DequantizeLinear pairs with identical
  // scalar scale/zero_point into one pass (avoids the intermediate uint8 buffer).
  std::unordered_map<const Node*, const Node*> q_fuse_dq;
  std::unordered_set<const Node*> skip_fused_dq;
  {
    std::unordered_set<std::string> graph_outs;
    for (const NodeArg* a : graph.GetOutputs()) {
      if (a && a->Exists()) graph_outs.insert(a->Name());
    }
    auto arg_name = [](const NodeArg* a) -> std::string {
      return (a && a->Exists()) ? a->Name() : "";
    };
    for (auto idx : graph.GetNodesInTopologicalOrder()) {
      const Node* q = graph.GetNode(idx);
      if (!q || q->OpType() != "QuantizeLinear") continue;
      if (q->InputDefs().size() < 2 || q->OutputDefs().size() != 1 ||
          !q->OutputDefs()[0] || !q->OutputDefs()[0]->Exists()) {
        continue;
      }
      const std::string qout = q->OutputDefs()[0]->Name();
      if (graph_outs.count(qout)) continue;
      const auto consumers = live_consumers(qout);
      if (consumers.size() != 1) continue;
      const Node* dq = consumers.front();
      if (!dq || dq->OpType() != "DequantizeLinear" || dq->OutputDefs().size() != 1 ||
          !dq->OutputDefs()[0] || !dq->OutputDefs()[0]->Exists() ||
          dq->InputDefs().size() < 2 || !dq->InputDefs()[0] ||
          !dq->InputDefs()[0]->Exists() || dq->InputDefs()[0]->Name() != qout) {
        continue;
      }
      if (qdq_skip_nodes.count(q) || qdq_skip_nodes.count(dq)) continue;
      const std::string qs = arg_name(q->InputDefs()[1]);
      const std::string ds = arg_name(dq->InputDefs()[1]);
      const std::string qz = q->InputDefs().size() > 2 ? arg_name(q->InputDefs()[2]) : "";
      const std::string dz = dq->InputDefs().size() > 2 ? arg_name(dq->InputDefs()[2]) : "";
      if (qs.empty() || qs != ds || qz != dz) continue;
      q_fuse_dq[q] = dq;
      skip_fused_dq.insert(dq);
    }
  }
  for (auto idx : graph.GetNodesInTopologicalOrder()) {
    const Node* node = graph.GetNode(idx);
    if (!node || !live_nodes.count(node)) continue;
    if (folded_bn_nodes.count(node)) continue;
    auto addit = qdq_add_ops.find(node);
    if (addit != qdq_add_ops.end()) {
      const QdqAddStage& st = addit->second;
      const std::string oq = st.out_q_name;
      if (!EnsureTensor(*plan, graph, oq)) return nullptr;
      for (const auto& bqn : st.branch_q_names) {
        if (!EnsureTensor(*plan, graph, bqn)) return nullptr;
      }
      HtpNodePlan np;
      np.op_type = "Add_QDQ";
      np.name = node->Name();
      np.out_name = oq;
      openhex_htp_desc_t& d = np.desc;
      std::memset(&d, 0, sizeof(d));
      d.ndim = OPENHEX_HTP_MAX_DIMS;
      d.op = OPENHEX_HTP_OP_QDQ_ADD_CHAIN;
      SetDims(d.idims, Pad4(st.shape));
      SetDims(d.odims, Pad4(st.shape));
      const bool mode = (st.prev_add != nullptr);
      d.attrs[0] = mode ? 1 : 0;
      d.attrs[1] = 1;
      d.attrs[2] = st.relu_flag ? 1 : 0;
      std::vector<float> params;
      for (size_t bi = 0; bi < st.branch_q_names.size(); ++bi) {
        params.push_back(st.branch_scale[bi]);
        params.push_back(-st.branch_zp[bi] * st.branch_scale[bi]);
      }
      const float inv_y = (st.out_scale != 0.0f) ? (1.0f / st.out_scale) : 0.0f;
      params.push_back(inv_y);
      params.push_back(st.out_zp);
      if (mode) {
        float ratio = 1.0f;
        if (st.prev_add && st.out_scale != 0.0f) {
          auto pit = qdq_add_ops.find(st.prev_add);
          if (pit != qdq_add_ops.end() && pit->second.out_scale != 0.0f) {
            ratio = pit->second.out_scale / st.out_scale;
          }
        }
        params.push_back(ratio);
      }
      const std::string params_name = AddFloatInitializer(
          *plan, node->Name() + "__add_params", params,
          {static_cast<int64_t>(params.size())});
      if (mode) {
        const std::string ptail = st.prev_add->Name() + "__add_tail";
        if (!plan->tensors.count(ptail)) return nullptr;
        np.ptr_names[0] = ptail;
        np.ptr_names[1] = st.branch_q_names[0];
      } else {
        np.ptr_names[0] = st.branch_q_names[0];
        np.ptr_names[1] = st.branch_q_names[1];
      }
      np.ptr_names[3] = oq;
      np.ptr_names[7] = params_name;
      if (st.has_next) {
        const std::string tname = node->Name() + "__add_tail";
        if (!plan->tensors.count(tname)) {
          HtpTensorPlan tf;
          tf.orig_shape = st.shape;
          tf.shape4 = Pad4(st.shape);
          tf.numel = 1;
          for (int64_t dd : st.shape) tf.numel *= static_cast<size_t>(dd);
          if (st.shape.size() == 4) {
            const uint64_t C = static_cast<uint64_t>(st.shape[1]);
            const uint64_t S = static_cast<uint64_t>(st.shape[2] * st.shape[3]);
            const uint64_t nrt = (S + 63u) / 64u;
            const uint64_t ncb = (C + 31u) / 32u;
            tf.raw_bytes = static_cast<size_t>(nrt * ncb * 2048u * sizeof(float));
          }
          tf.is_float = true;
          plan->tensors.emplace(tname, std::move(tf));
        }
        np.ptr_names[5] = tname;
      }
      plan->nodes.push_back(std::move(np));
      continue;
    }
    if (qdq_skip_nodes.count(node)) continue;
    if (skip_fused_dq.count(node)) continue;
    const auto& op = node->OpType();
    const bool is_qdq = (op == "QuantizeLinear" || op == "DequantizeLinear");
    if (!IsSupportedFloatOp(op) && !is_qdq) {
      std::fprintf(stderr, "[openhex][htp] plan: unsupported node %s (%s)\n",
                   node->Name().c_str(), node->OpType().c_str());
      return nullptr;
    }
    if (node->OutputDefs().empty()) return nullptr;
    std::vector<int64_t> out_orig;
    int out_et = 0;
    if (!GetShapeInfo(node->OutputDefs()[0], out_orig, out_et)) {
      std::fprintf(stderr, "[openhex][htp] plan: non-static output for %s\n", node->Name().c_str());
      return nullptr;
    }
    const bool q_out = (op == "QuantizeLinear" &&
                        (out_et == ONNX_NAMESPACE::TensorProto_DataType_UINT8 ||
                         out_et == ONNX_NAMESPACE::TensorProto_DataType_INT8));
    if (out_et != ONNX_NAMESPACE::TensorProto_DataType_FLOAT && !q_out) {
      std::fprintf(stderr, "[openhex][htp] plan: non-float/static output for %s\n", node->Name().c_str());
      return nullptr;
    }
    const auto& ins = node->InputDefs();
    const auto& outs = node->OutputDefs();
    auto input_name = [&](size_t i) -> std::string {
      if (i >= ins.size() || !ins[i] || !ins[i]->Exists()) return "";
      return ins[i]->Name();
    };
    auto ensure_input = [&](size_t i) -> HtpTensorPlan* {
      std::string n = input_name(i);
      if (n.empty()) return nullptr;
      return EnsureTensor(*plan, graph, n);
    };
    const int q_out_et = out_et;
    std::string out_name = outs[0]->Name();
    const Node* fused_dq = nullptr;
    auto fqit = q_fuse_dq.find(node);
    if (fqit != q_fuse_dq.end()) fused_dq = fqit->second;
    if (op == "DequantizeLinear") {
      const TensorProto* xinit = graph.GetConstantInitializer(input_name(0), true);
      if (xinit) {
        if (out_et != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) return nullptr;
        if (!FoldDequantizeConstant(graph, *node, *xinit, out_orig, *plan, out_name)) return nullptr;
        continue;
      }
    }
    if (fused_dq) {
      const NodeArg* dqo = fused_dq->OutputDefs()[0];
      std::vector<int64_t> dq_orig;
      int dq_et = 0;
      if (!GetShapeInfo(dqo, dq_orig, dq_et) ||
          dq_et != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) {
        return nullptr;
      }
      out_name = dqo->Name();
      out_orig = dq_orig;
    }
    auto qc_it = qdq_convs.find(node);
    if (qc_it != qdq_convs.end()) {
      const QdqConvInfo& info = qc_it->second;
      const bool is_matmul = (node->OpType() == "MatMul");
      out_name = info.out_q_name;
      if (!EnsureTensor(*plan, graph, out_name)) return nullptr;
      if (is_matmul) {
        auto& qt = plan->tensors[out_name];
        qt.orig_shape = {1, static_cast<int64_t>(info.Cout), 1, 1};
        qt.shape4 = {1, static_cast<int64_t>(info.Cout), 1, 1};
        qt.numel = info.Cout;
        qt.is_float = false;
        qt.raw_bytes = info.Cout;
      }
      if (!EnsureTensor(*plan, graph, info.x_q_name)) return nullptr;
      if (!EnsureTensor(*plan, graph, info.w_init_name)) return nullptr;
      const uint32_t n_col_real = (info.Cout + 31u) / 32u;
      const uint32_t n_col_tiles = n_col_real;
      const std::vector<int64_t> scale_shape = {static_cast<int64_t>(n_col_tiles) * 32};
      const float pad_scale =
          (info.Cout > 0 && info.w_scale[0] > 0.0f) ? info.w_scale[0] : 0.01f;
      std::vector<float> w_scale_pad(static_cast<size_t>(n_col_tiles) * 32u, pad_scale);
      for (uint32_t c = 0; c < info.Cout; ++c)
        if (info.w_scale[c] > 0.0f) w_scale_pad[c] = info.w_scale[c];
      const std::string scale_name =
          AddFloatInitializer(*plan, node->Name() + "__qdq_wscale", w_scale_pad, scale_shape);
      const std::string bias_name =
          AddFloatInitializer(*plan, node->Name() + "__qdq_bias_base",
                              info.bias_base_scaled, scale_shape);
      const std::string coef_name =
          AddFloatInitializer(*plan, node->Name() + "__qdq_bias_coef",
                              info.bias_coef, scale_shape);
      const bool input_blocked = q_blocked.count(info.x_q_name) != 0;
      const int64_t Cin_i = info.w_shape.size() > 1 ? info.w_shape[1] : 0;
      const int64_t KH_i = info.w_shape.size() > 2 ? info.w_shape[2] : 1;
      const int64_t KW_i = info.w_shape.size() > 3 ? info.w_shape[3] : 1;
      const bool tap_major = input_blocked;
      const uint32_t n_kt = tap_major
          ? static_cast<uint32_t>(KH_i * KW_i * ((Cin_i + 31) / 32))
          : (info.K + 31u) / 32u;
      const uint32_t n_groups = (n_kt + 63u) / 64u;
      const size_t tiles_bytes = static_cast<size_t>(n_col_tiles) * n_kt * 1024u;
      const size_t tab_bytes = static_cast<size_t>(n_col_tiles) * n_groups * 32u * sizeof(int32_t);
      const size_t off_l1 = (tiles_bytes + 127u) & ~size_t{127u};
      const size_t off_sum = (off_l1 + tab_bytes + 127u) & ~size_t{127u};
      const size_t off_wscale = (off_sum + tab_bytes + 127u) & ~size_t{127u};
      const size_t packed_bytes =
          off_wscale + static_cast<size_t>(n_col_tiles) * 32u * sizeof(float);
      std::string packed = node->Name() + "__qdq_wpack";
      while (plan->tensors.count(packed)) packed += "_";
      {
        HtpTensorPlan pt;
        pt.raw_bytes = packed_bytes;
        pt.shape4 = {1, 1, 1, 1};
        plan->tensors.emplace(packed, std::move(pt));
      }
      std::string add_params_name;
      if (info.add_fused) {
        if (!info.add_mode1) {
          if (!EnsureTensor(*plan, graph, info.add_short_name)) return nullptr;
        } else if (!plan->tensors.count(info.add_short_name)) {
          // Previous Add/Conv plan should have created the tail tensor.
          // If it is the very first op it cannot happen (prev exists).
          return nullptr;
        }
        add_params_name = AddFloatInitializer(
            *plan, node->Name() + "__qdq_add_params", info.add_params,
            {static_cast<int64_t>(info.add_params.size())});
        if (info.add_has_tail && !plan->tensors.count(info.add_tail_name)) {
          HtpTensorPlan tf;
          tf.orig_shape = info.add_shape;
          tf.shape4 = Pad4(info.add_shape);
          tf.numel = 1;
          for (int64_t dd : info.add_shape) tf.numel *= static_cast<size_t>(dd);
          if (info.add_shape.size() == 4) {
            const uint64_t C_a = static_cast<uint64_t>(info.add_shape[1]);
            const uint64_t S_a = static_cast<uint64_t>(info.add_shape[2] * info.add_shape[3]);
            const uint64_t nrt_a = (S_a + 63u) / 64u;
            const uint64_t ncb_a = (C_a + 31u) / 32u;
            tf.raw_bytes = static_cast<size_t>(nrt_a * ncb_a * 2048u * sizeof(float));
          }
          tf.is_float = true;
          plan->tensors.emplace(info.add_tail_name, std::move(tf));
        }
      }

      HtpNodePlan np;
      np.op_type = "Conv_QDQ";
      np.name = node->Name();
      np.out_name = out_name;
      openhex_htp_desc_t& d = np.desc;
      std::memset(&d, 0, sizeof(d));
      d.ndim = OPENHEX_HTP_MAX_DIMS;
      d.op = OPENHEX_HTP_OP_QDQ_CONV;
      SetDims(d.idims, Pad4(info.x_shape));
      SetDims(d.kdims, Pad4(info.w_shape));
      SetDims(d.odims, Pad4(out_orig));
      if (is_matmul) {
        Shape4 mo{1, static_cast<int64_t>(info.Cout), 1, 1};
        SetDims(d.odims, mo);
      }
      d.attrs[0] = AttrInt(*node, "group", 1);
      auto strides = AttrInts(*node, "strides", {1, 1});
      auto dilations = AttrInts(*node, "dilations", {1, 1});
      auto pads = AttrInts(*node, "pads", {0, 0, 0, 0});
      if (strides.size() < 2 || dilations.size() < 2 || pads.size() != 4) return nullptr;
      d.attrs[1] = strides[0];
      d.attrs[2] = strides[1];
      d.attrs[7] = dilations[0];
      d.attrs[8] = dilations[1];
      d.attrs[3] = pads[0];
      d.attrs[4] = pads[1];
      d.attrs[5] = pads[2];
      d.attrs[6] = pads[3];
      const std::string auto_pad = AttrString(*node, "auto_pad", "NOTSET");
      if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") {
        const int64_t H = info.x_shape[2], W = info.x_shape[3];
        const int64_t KH = info.w_shape[2], KW = info.w_shape[3];
        const int64_t OH = out_orig[2], OW = out_orig[3];
        const int64_t total_h =
            std::max<int64_t>(0, (OH - 1) * d.attrs[1] + (KH - 1) * d.attrs[7] + 1 - H);
        const int64_t total_w =
            std::max<int64_t>(0, (OW - 1) * d.attrs[2] + (KW - 1) * d.attrs[8] + 1 - W);
        if (auto_pad == "SAME_UPPER") {
          d.attrs[3] = total_h / 2;
          d.attrs[5] = total_h - d.attrs[3];
          d.attrs[4] = total_w / 2;
          d.attrs[6] = total_w - d.attrs[4];
        } else {
          d.attrs[5] = total_h / 2;
          d.attrs[3] = total_h - d.attrs[5];
          d.attrs[6] = total_w / 2;
          d.attrs[4] = total_w - d.attrs[6];
        }
      }
      d.attrs[9] = info.max_row_tiles;
      d.attrs[10] = info.x_zp;
      d.attrs[11] = (input_blocked ? 1 : 0) | (tap_major ? 2 : 0);
      if (info.add_fused) {
        d.attrs[11] |= 4;
        if (info.add_mode1) d.attrs[11] |= 8;
        if (info.add_relu) d.attrs[11] |= 16;
        if (info.add_has_tail) d.attrs[11] |= 32;
      }
      d.fattr[0] = info.x_scale;
      d.fattr[1] = info.y_scale;
      np.ptr_names[0] = info.x_q_name;
      np.ptr_names[1] = packed;
      np.ptr_names[2] = bias_name;
      np.ptr_names[3] = out_name;
      np.ptr_names[4] = coef_name;
      if (info.add_fused) {
        np.ptr_names[5] = info.add_short_name;
        np.ptr_names[6] = add_params_name;
        if (info.add_has_tail) np.ptr_names[7] = info.add_tail_name;
      }
      d.fattr[0] = info.x_scale / info.y_scale;

      HtpPrepackPlan pp;
      std::memset(&pp.desc, 0, sizeof(pp.desc));
      pp.desc.op = OPENHEX_HTP_OP_QDQ_PACK_CONV_W;
      pp.desc.ndim = OPENHEX_HTP_MAX_DIMS;
      pp.desc.attrs[0] = info.Cout;
      pp.desc.attrs[1] = info.K;
      pp.desc.attrs[2] = Cin_i;
      pp.desc.attrs[3] = KH_i;
      pp.desc.attrs[4] = KW_i;
      pp.desc.attrs[5] = tap_major ? 1 : 0;
      pp.desc.attrs[6] = is_matmul ? 1 : 0;
      pp.desc.attrs[7] = static_cast<int64_t>(max_add_tail_bytes);
      pp.ptr_names[0] = info.w_init_name;
      pp.ptr_bytes[0] = static_cast<uint64_t>(info.Cout) * info.K;
      pp.ptr_flags[0] = OPENHEX_HTP_PTR_WEIGHT;
      pp.ptr_names[1] = packed;
      pp.ptr_bytes[1] = packed_bytes;
      pp.ptr_flags[1] = OPENHEX_HTP_PTR_OUT;
      pp.ptr_names[2] = scale_name;
      pp.ptr_bytes[2] = static_cast<uint64_t>(n_col_tiles) * 32u * sizeof(float);
      pp.ptr_flags[2] = OPENHEX_HTP_PTR_WEIGHT;
      plan->prepack_nodes.push_back(std::move(pp));
      plan->nodes.push_back(std::move(np));
      continue;
    }
    auto dwit = qdq_dws.find(node);
    if (dwit != qdq_dws.end()) {
      const QdqDwInfo& info = dwit->second;
      out_name = info.out_q_name;
      if (!EnsureTensor(*plan, graph, out_name)) return nullptr;
      if (!EnsureTensor(*plan, graph, info.x_q_name)) return nullptr;
      if (!EnsureTensor(*plan, graph, info.w_init_name)) return nullptr;
      const std::vector<int64_t> vec_shape = {static_cast<int64_t>(info.Cout)};
      const std::string smul_name =
          AddFloatInitializer(*plan, node->Name() + "__qdq_dw_smul", info.scale_mul, vec_shape);
      const std::string bias_name =
          AddFloatInitializer(*plan, node->Name() + "__qdq_dw_bias", info.bias_scaled, vec_shape);
      HtpNodePlan np;
      np.op_type = "Conv_DW_QDQ";
      np.name = node->Name();
      np.out_name = out_name;
      openhex_htp_desc_t& d = np.desc;
      std::memset(&d, 0, sizeof(d));
      d.ndim = OPENHEX_HTP_MAX_DIMS;
      d.op = OPENHEX_HTP_OP_QDQ_DEPTHWISE_CONV;
      SetDims(d.idims, Pad4(info.x_shape));
      SetDims(d.kdims, Pad4(info.w_shape));
      SetDims(d.odims, Pad4(out_orig));
      d.attrs[0] = static_cast<int64_t>(info.Cout);
      auto strides = AttrInts(*node, "strides", {1, 1});
      auto dilations = AttrInts(*node, "dilations", {1, 1});
      auto pads = AttrInts(*node, "pads", {0, 0, 0, 0});
      if (strides.size() < 2 || dilations.size() < 2 || pads.size() != 4) return nullptr;
      d.attrs[1] = strides[0];
      d.attrs[2] = strides[1];
      d.attrs[7] = dilations[0];
      d.attrs[8] = dilations[1];
      d.attrs[3] = pads[0];
      d.attrs[4] = pads[1];
      d.attrs[5] = pads[2];
      d.attrs[6] = pads[3];
      const std::string auto_pad = AttrString(*node, "auto_pad", "NOTSET");
      if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") {
        const int64_t H = info.x_shape[2], W = info.x_shape[3];
        const int64_t KH = info.w_shape[2], KW = info.w_shape[3];
        const int64_t OH = out_orig[2], OW = out_orig[3];
        const int64_t total_h = std::max<int64_t>(0, (OH - 1) * d.attrs[1] + (KH - 1) * d.attrs[7] + 1 - H);
        const int64_t total_w = std::max<int64_t>(0, (OW - 1) * d.attrs[2] + (KW - 1) * d.attrs[8] + 1 - W);
        if (auto_pad == "SAME_UPPER") {
          d.attrs[3] = total_h / 2; d.attrs[5] = total_h - d.attrs[3];
          d.attrs[4] = total_w / 2; d.attrs[6] = total_w - d.attrs[4];
        } else {
          d.attrs[5] = total_h / 2; d.attrs[3] = total_h - d.attrs[5];
          d.attrs[6] = total_w / 2; d.attrs[4] = total_w - d.attrs[6];
        }
      }
      d.attrs[10] = info.x_zp;
      np.ptr_names[0] = info.x_q_name;
      np.ptr_names[1] = info.w_init_name;
      np.ptr_names[2] = smul_name;
      np.ptr_names[3] = bias_name;
      np.ptr_names[4] = out_name;
      plan->nodes.push_back(std::move(np));
      continue;
    }
    auto u8it = qdq_u8ops.find(node);
    if (u8it != qdq_u8ops.end()) {
      const QdqU8OpInfo& info = u8it->second;
      out_name = info.out_q_name;
      if (!EnsureTensor(*plan, graph, out_name)) return nullptr;
      if (!EnsureTensor(*plan, graph, info.x_q_name)) return nullptr;
      if (info.has_b && !EnsureTensor(*plan, graph, info.b_q_name)) return nullptr;
      HtpNodePlan np;
      np.op_type = node->OpType() + "_QDQ";
      np.name = node->Name();
      np.out_name = out_name;
      openhex_htp_desc_t& d = np.desc;
      std::memset(&d, 0, sizeof(d));
      d.ndim = OPENHEX_HTP_MAX_DIMS;
      d.op = info.op_code;
      SetDims(d.idims, Pad4(info.x_shape));
      if (info.has_b) SetDims(d.kdims, Pad4(info.b_shape));
      SetDims(d.odims, Pad4(out_orig));
      for (int a = 0; a < 8; ++a) d.attrs[a] = info.attrs[a];
      for (int a = 0; a < 4; ++a) d.fattr[a] = info.fattr[a];
      if (info.op_code == OPENHEX_HTP_OP_QDQ_COPY_U8) {
        d.attrs[0] = q_blocked.count(info.x_q_name) ? 1 : 0;
      }
      np.ptr_names[0] = info.x_q_name;
      if (info.op_code == OPENHEX_HTP_OP_QDQ_CONCAT_U8) {
        np.ptr_names[1] = info.b_q_name;
        np.ptr_names[2] = out_name;
      } else {
        np.ptr_names[1] = out_name;
      }
      plan->nodes.push_back(std::move(np));
      continue;
    }
    if (!EnsureTensor(*plan, graph, out_name)) return nullptr;

    HtpNodePlan np;
    np.op_type = op;
    np.name = node->Name();
    np.out_name = out_name;
    openhex_htp_desc_t& d = np.desc;
    std::memset(&d, 0, sizeof(d));
    d.ndim = OPENHEX_HTP_MAX_DIMS;
    SetDims(d.odims, Pad4(out_orig));

    auto ptr = [&](int slot, const std::string& name) { np.ptr_names[slot] = name; };
    auto add_packed = [&](const std::string& base, size_t bytes) -> std::string {
      std::string nm = base;
      while (plan->tensors.count(nm)) nm += "_";
      HtpTensorPlan pt;
      pt.raw_bytes = bytes;
      pt.shape4 = {1, 1, 1, 1};
      plan->tensors.emplace(nm, pt);
      return nm;
    };
    HtpTensorPlan* in0 = ensure_input(0);

    bool bn_fold = false;
    std::string bn_shift_name;
    auto bnit = producer_bn.find(node);
    if (bnit != producer_bn.end()) {
      bn_fold = true;
      bn_shift_name = bnit->second.shift_name;
      const std::string& bn_out = bnit->second.bn_out_name;
      if (!EnsureTensor(*plan, graph, bn_out)) return nullptr;
      if (bnit->second.dual) {
        // Keep the raw producer output for the other consumer and write the
        // BN (+ fused clamp) result to a second output tensor.
        d.attrs[9] = 2;
        ptr(4, bnit->second.scale_name);
        ptr(5, bn_shift_name);
        ptr(6, bn_out);
        plan->epilogue_producer[bn_out] = out_name;
      } else {
        if (out_name != bn_out) {
          plan->tensors.erase(out_name);
          out_name = bn_out;
          np.out_name = out_name;
        }
        d.attrs[9] = 1;
        ptr(4, bnit->second.scale_name);
        if (op != "Conv") ptr(5, bn_shift_name);
      }
    }

    if (op == "QuantizeLinear") {
      float scale = 0.0f;
      int64_t zp = 0;
      int zpdtype = 0;
      if (!ReadScalarFloatGraph(graph, input_name(1), &scale)) return nullptr;
      if (ins.size() > 2 && ins[2] && ins[2]->Exists()) {
        if (!ReadScalarIntGraph(graph, input_name(2), &zp, &zpdtype)) return nullptr;
      }
      d.op = fused_dq ? OPENHEX_HTP_OP_QDQ_F32 : OPENHEX_HTP_OP_QUANTIZE_LINEAR;
      SetDims(d.idims, in0->shape4);
      d.attrs[0] = (q_out_et == ONNX_NAMESPACE::TensorProto_DataType_INT8) ? 1 : 0;
      d.attrs[1] = zp;
      d.fattr[0] = scale;
      ptr(0, input_name(0));
      ptr(1, out_name);
    } else if (op == "DequantizeLinear") {
      float scale = 0.0f;
      int64_t zp = 0;
      int zpdtype = 0;
      if (!ReadScalarFloatGraph(graph, input_name(1), &scale)) return nullptr;
      if (ins.size() > 2 && ins[2] && ins[2]->Exists()) {
        if (!ReadScalarIntGraph(graph, input_name(2), &zp, &zpdtype)) return nullptr;
      }
      int iet = 0;
      std::vector<int64_t> idims;
      if (!GetShapeInfo(ins[0], idims, iet)) return nullptr;
      d.op = OPENHEX_HTP_OP_DEQUANTIZE_LINEAR;
      SetDims(d.idims, in0->shape4);
      d.attrs[0] = (iet == ONNX_NAMESPACE::TensorProto_DataType_INT8) ? 1 : 0;
      d.attrs[1] = zp;
      d.attrs[2] = q_blocked.count(input_name(0)) ? 1 : 0;
      d.fattr[0] = scale;
      ptr(0, input_name(0));
      ptr(1, out_name);
    } else if (op == "Reshape" || op == "Flatten" || op == "Squeeze" || op == "Unsqueeze" ||
        op == "Dropout" || op == "Identity") {
      if (!in0 || !in0->is_float) return nullptr;
      d.op = OPENHEX_HTP_OP_COPY_F32;
      SetDims(d.idims, in0->shape4);
      ptr(0, input_name(0));
      ptr(1, out_name);
    } else if (op == "Relu") {
      d.op = OPENHEX_HTP_OP_RELU_F32;
      SetDims(d.idims, in0->shape4);
      ptr(0, input_name(0));
      ptr(1, out_name);
    } else if (op == "Sigmoid") {
      d.op = OPENHEX_HTP_OP_SIGMOID_F32;
      SetDims(d.idims, in0->shape4);
      ptr(0, input_name(0));
      ptr(1, out_name);
    } else if (op == "Tanh") {
      d.op = OPENHEX_HTP_OP_TANH_F32;
      SetDims(d.idims, in0->shape4);
      ptr(0, input_name(0));
      ptr(1, out_name);
    } else if (op == "Softmax") {
      d.op = OPENHEX_HTP_OP_SOFTMAX_F32;
      SetDims(d.idims, in0->shape4);
      // Normalize axis to the left-padded 4D layout (e.g. -1 -> 3).
      int64_t rank = static_cast<int64_t>(in0->orig_shape.size());
      int64_t axis = AttrInt(*node, "axis", -1);
      if (axis < 0) axis += rank;
      if (rank <= 0 || axis < 0 || axis >= rank) return nullptr;
      d.attrs[0] = axis + (OPENHEX_HTP_MAX_DIMS - rank);
      ptr(0, input_name(0));
      ptr(1, out_name);
    } else if (op == "Clip") {
      d.op = OPENHEX_HTP_OP_CLIP_F32;
      SetDims(d.idims, in0->shape4);
      float lo = -std::numeric_limits<float>::max();
      float hi = std::numeric_limits<float>::max();
      const auto* amin = FindAttr(*node, "min");
      const auto* amax = FindAttr(*node, "max");
      if (amin) lo = amin->f();
      if (amax) hi = amax->f();
      if (ins.size() > 1 && ins[1] && ins[1]->Exists()) {
        float v = 0.0f;
        if (!GetScalarFloatInitializer(*plan, graph, ins[1]->Name(), &v)) return nullptr;
        lo = v;
      }
      if (ins.size() > 2 && ins[2] && ins[2]->Exists()) {
        float v = 0.0f;
        if (!GetScalarFloatInitializer(*plan, graph, ins[2]->Name(), &v)) return nullptr;
        hi = v;
      }
      d.fattr[0] = lo;
      d.fattr[1] = hi;
      ptr(0, input_name(0));
      ptr(1, out_name);
    } else if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
      HtpTensorPlan* in1 = ensure_input(1);
      if (!in0 || !in1 || !in0->is_float || !in1->is_float) return nullptr;
      d.op = (op == "Add")   ? OPENHEX_HTP_OP_ADD_F32
             : (op == "Sub") ? OPENHEX_HTP_OP_SUB_F32
             : (op == "Mul") ? OPENHEX_HTP_OP_MUL_F32
                             : OPENHEX_HTP_OP_DIV_F32;
      SetDims(d.idims, in0->shape4);
      SetDims(d.kdims, in1->shape4);
      ptr(0, input_name(0));
      ptr(1, input_name(1));
      ptr(2, out_name);
    } else if (op == "Conv") {
      HtpTensorPlan* w = ensure_input(1);
      if (!in0 || !w || !in0->is_float || !w->is_float) return nullptr;
      SetDims(d.idims, in0->shape4);
      SetDims(d.kdims, w->shape4);
      d.attrs[0] = AttrInt(*node, "group", 1);
      auto strides = AttrInts(*node, "strides", {1, 1});
      auto dilations = AttrInts(*node, "dilations", {1, 1});
      if (strides.size() < 2 || dilations.size() < 2) return nullptr;
      d.attrs[1] = strides[0];
      d.attrs[2] = strides[1];
      d.attrs[7] = dilations[0];
      d.attrs[8] = dilations[1];
      auto pads = AttrInts(*node, "pads", {0, 0, 0, 0});
      if (pads.size() == 4) {
        d.attrs[3] = pads[0];
        d.attrs[4] = pads[1];
        d.attrs[5] = pads[2];
        d.attrs[6] = pads[3];
      }
      std::string auto_pad = AttrString(*node, "auto_pad", "NOTSET");
      if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") {
        int64_t H = in0->shape4[2], W = in0->shape4[3];
        int64_t KH = w->shape4[2], KW = w->shape4[3];
        int64_t OH = d.odims[2], OW = d.odims[3];
        int64_t total_h = std::max<int64_t>(0, (OH - 1) * d.attrs[1] + (KH - 1) * d.attrs[7] + 1 - H);
        int64_t total_w = std::max<int64_t>(0, (OW - 1) * d.attrs[2] + (KW - 1) * d.attrs[8] + 1 - W);
        if (auto_pad == "SAME_UPPER") {
          d.attrs[3] = total_h / 2;
          d.attrs[5] = total_h - d.attrs[3];
          d.attrs[4] = total_w / 2;
          d.attrs[6] = total_w - d.attrs[4];
        } else {
          d.attrs[5] = total_h / 2;
          d.attrs[3] = total_h - d.attrs[5];
          d.attrs[6] = total_w / 2;
          d.attrs[4] = total_w - d.attrs[6];
        }
      }
      HtpTensorPlan* conv_bias = nullptr;
      if (ins.size() > 2 && ins[2] && ins[2]->Exists()) {
        conv_bias = EnsureTensor(*plan, graph, ins[2]->Name());
        if (!conv_bias) return nullptr;
      }
      bool hmx = false;
      int64_t Cout = 0, K = 0;
      if (!HmxDisabled() && !HmxConvDisabled() && !HmxConvSkipped(node->Name()) &&
          w->is_initializer && w->orig_shape.size() == 4 &&
          in0->orig_shape.size() == 4 && out_orig.size() == 4 && d.attrs[0] == 1) {
        Cout = w->orig_shape[0];
        int64_t cin = in0->orig_shape[1];
        int64_t kh = w->orig_shape[2], kw = w->orig_shape[3];
        K = cin * kh * kw;
        bool base_ok = (in0->orig_shape[0] == 1 && out_orig[0] == 1 && out_orig[1] == Cout &&
                        w->orig_shape[1] == cin && Cout > 0 && K > 0 && K <= 8192 &&
                        d.attrs[7] == 1 && d.attrs[8] == 1 &&
                        (d.attrs[1] > 0) && (d.attrs[2] == 1 || d.attrs[2] == 2));
        if (base_ok && conv_bias) {
          base_ok = conv_bias->is_initializer && conv_bias->is_float &&
                    conv_bias->numel == static_cast<size_t>(Cout);
        }
        if (base_ok) {
          hmx = true;
          size_t wt_bytes = static_cast<size_t>((Cout + 31) / 32) * ((K + 31) / 32) * 2048;
          size_t per_tile = static_cast<size_t>(((K + 31) / 32) + ((Cout + 31) / 32)) * 2048;
          if (wt_bytes + 2048 + per_tile > 7u * 1024u * 1024u) hmx = false;
        }
      }
      if (hmx) {
        d.op = OPENHEX_HTP_OP_CONV2D_HMX_F16;
        const size_t wt_bytes = static_cast<size_t>((Cout + 31) / 32) * ((K + 31) / 32) * 2048;
        std::string packed = add_packed(node->Name() + "__hmx_conv_a", wt_bytes);
        ptr(0, input_name(0));
        ptr(1, packed);
        if (bn_fold) ptr(2, bn_shift_name);
        else if (conv_bias) ptr(2, input_name(2));
        ptr(3, out_name);
        HtpPrepackPlan pp;
        std::memset(&pp.desc, 0, sizeof(pp.desc));
        pp.desc.op = OPENHEX_HTP_OP_HMX_PACK_ACT_F32;
        pp.desc.ndim = OPENHEX_HTP_MAX_DIMS;
        pp.desc.attrs[0] = Cout;
        pp.desc.attrs[1] = K;
        pp.ptr_names[0] = input_name(1);
        pp.ptr_bytes[0] = static_cast<uint64_t>(w->numel) * sizeof(float);
        pp.ptr_flags[0] = OPENHEX_HTP_PTR_WEIGHT;
        pp.ptr_names[1] = packed;
        pp.ptr_bytes[1] = wt_bytes;
        pp.ptr_flags[1] = OPENHEX_HTP_PTR_OUT;
        plan->prepack_nodes.push_back(pp);
      } else {
        d.op = OPENHEX_HTP_OP_CONV2D_F32;
        ptr(0, input_name(0));
        ptr(1, input_name(1));
        if (bn_fold) ptr(2, bn_shift_name);
        else if (conv_bias) ptr(2, input_name(2));
        ptr(3, out_name);
      }
    } else if (op == "MaxPool" || op == "AveragePool") {
      d.op = (op == "MaxPool") ? OPENHEX_HTP_OP_MAXPOOL_F32 : OPENHEX_HTP_OP_AVGPOOL_F32;
      SetDims(d.idims, in0->shape4);
      auto ks = AttrInts(*node, "kernel_shape", {});
      auto strides = AttrInts(*node, "strides", {1, 1});
      auto pads = AttrInts(*node, "pads", {0, 0, 0, 0});
      if (ks.size() != 2 || strides.size() < 2 || pads.size() != 4) return nullptr;
      d.attrs[0] = ks[0];
      d.attrs[1] = ks[1];
      d.attrs[2] = strides[0];
      d.attrs[3] = strides[1];
      d.attrs[4] = pads[0];
      d.attrs[5] = pads[1];
      d.attrs[6] = pads[2];
      d.attrs[7] = pads[3];
      ptr(0, input_name(0));
      ptr(1, out_name);
    } else if (op == "GlobalAveragePool") {
      d.op = OPENHEX_HTP_OP_GLOBAL_AVGPOOL_F32;
      SetDims(d.idims, in0->shape4);
      ptr(0, input_name(0));
      ptr(1, out_name);
    } else if (op == "MatMul") {
      HtpTensorPlan* b = ensure_input(1);
      if (!in0 || !b || !in0->is_float || !b->is_float) return nullptr;
      bool hmx = false;
      int64_t M = 0, N = 0, K = 0;
      if (!HmxDisabled() && !HmxGemmDisabled() &&
          b->is_initializer && b->orig_shape.size() == 2 && in0->orig_shape.size() == 2 &&
          out_orig.size() == 2) {
        M = in0->orig_shape[0];
        K = in0->orig_shape[1];
        N = b->orig_shape[1];
        hmx = (b->orig_shape[0] == K && M > 0 && N > 0 && K > 0 &&
               out_orig[0] == M && out_orig[1] == N);
        if (hmx) {
          size_t wt_bytes = static_cast<size_t>((N + 31) / 32) * ((K + 31) / 32) * 2048;
          size_t per_row_tile =
              static_cast<size_t>(((K + 31) / 32) + ((N + 31) / 32)) * 2048;
          if (wt_bytes + 2048 + per_row_tile > 7u * 1024 * 1024) hmx = false;
        }
      }
      if (hmx) {
        d.op = OPENHEX_HTP_OP_GEMM_HMX_F16;
        d.attrs[0] = M;
        d.attrs[1] = N;
        d.attrs[2] = K;
        const size_t wt_bytes = static_cast<size_t>((N + 31) / 32) * ((K + 31) / 32) * 2048;
        std::string packed = add_packed(node->Name() + "__hmx_mm_w", wt_bytes);
        ptr(0, input_name(0));
        ptr(1, packed);
        ptr(3, out_name);
        HtpPrepackPlan pp;
        std::memset(&pp.desc, 0, sizeof(pp.desc));
        pp.desc.op = OPENHEX_HTP_OP_HMX_PACK_W_F16;
        pp.desc.ndim = OPENHEX_HTP_MAX_DIMS;
        pp.desc.attrs[0] = N;
        pp.desc.attrs[1] = K;
        pp.desc.attrs[2] = 1;
        pp.ptr_names[0] = input_name(1);
        pp.ptr_bytes[0] = static_cast<uint64_t>(b->numel) * sizeof(float);
        pp.ptr_flags[0] = OPENHEX_HTP_PTR_WEIGHT;
        pp.ptr_names[1] = packed;
        pp.ptr_bytes[1] = wt_bytes;
        pp.ptr_flags[1] = OPENHEX_HTP_PTR_OUT;
        plan->prepack_nodes.push_back(pp);
      } else {
        d.op = OPENHEX_HTP_OP_MATMUL_F32;
        SetDims(d.idims, in0->shape4);
        SetDims(d.kdims, b->shape4);
        d.fattr[0] = 1.0f;
        ptr(0, input_name(0));
        ptr(1, input_name(1));
        ptr(2, out_name);
      }
    } else if (op == "Gemm") {
      HtpTensorPlan* b = ensure_input(1);
      if (!in0 || !b || !in0->is_float || !b->is_float) return nullptr;
      int64_t transB = AttrInt(*node, "transB", 0);
      int64_t transA = AttrInt(*node, "transA", 0);
      float alpha = AttrFloat(*node, "alpha", 1.0f);
      float beta = AttrFloat(*node, "beta", 1.0f);
      HtpTensorPlan* gemm_bias = nullptr;
      if (ins.size() > 2 && ins[2] && ins[2]->Exists()) {
        gemm_bias = EnsureTensor(*plan, graph, ins[2]->Name());
        if (!gemm_bias) return nullptr;
      }
      bool hmx = false;
      int64_t M = 0, N = 0, K = 0;
      if (!HmxDisabled() && !HmxGemmDisabled() && transA == 0 && transB == 1 && alpha == 1.0f && beta == 1.0f &&
          b->is_initializer && b->orig_shape.size() == 2 && in0->orig_shape.size() == 2 &&
          out_orig.size() == 2) {
        M = in0->orig_shape[0];
        K = in0->orig_shape[1];
        N = b->orig_shape[0];
        hmx = (b->orig_shape[1] == K && M > 0 && N > 0 && K > 0 &&
               out_orig[0] == M && out_orig[1] == N);
        if (hmx && gemm_bias) {
          hmx = gemm_bias->is_initializer && gemm_bias->is_float &&
                gemm_bias->numel == static_cast<size_t>(N);
        }
        if (hmx) {
          size_t wt_bytes = static_cast<size_t>((N + 31) / 32) * ((K + 31) / 32) * 2048;
          size_t per_row_tile =
              static_cast<size_t>(((K + 31) / 32) + ((N + 31) / 32)) * 2048;
          if (wt_bytes + 2048 + per_row_tile > 7u * 1024 * 1024) hmx = false;
        }
      }
      if (hmx) {
        d.op = OPENHEX_HTP_OP_GEMM_HMX_F16;
        d.attrs[0] = M;
        d.attrs[1] = N;
        d.attrs[2] = K;
        const size_t wt_bytes = static_cast<size_t>((N + 31) / 32) * ((K + 31) / 32) * 2048;
        std::string packed = add_packed(node->Name() + "__hmx_gemm_w", wt_bytes);
        ptr(0, input_name(0));
        ptr(1, packed);
        if (gemm_bias) ptr(2, input_name(2));
        ptr(3, out_name);
        HtpPrepackPlan pp;
        std::memset(&pp.desc, 0, sizeof(pp.desc));
        pp.desc.op = OPENHEX_HTP_OP_HMX_PACK_W_F16;
        pp.desc.ndim = OPENHEX_HTP_MAX_DIMS;
        pp.desc.attrs[0] = N;
        pp.desc.attrs[1] = K;
        pp.ptr_names[0] = input_name(1);
        pp.ptr_bytes[0] = static_cast<uint64_t>(b->numel) * sizeof(float);
        pp.ptr_flags[0] = OPENHEX_HTP_PTR_WEIGHT;
        pp.ptr_names[1] = packed;
        pp.ptr_bytes[1] = wt_bytes;
        pp.ptr_flags[1] = OPENHEX_HTP_PTR_OUT;
        plan->prepack_nodes.push_back(pp);
      } else {
        d.op = OPENHEX_HTP_OP_GEMM_F32;
        SetDims(d.idims, in0->shape4);
        SetDims(d.kdims, b->shape4);
        d.attrs[0] = transB;
        d.fattr[0] = alpha;
        d.fattr[1] = beta;
        ptr(0, input_name(0));
        ptr(1, input_name(1));
        if (gemm_bias) ptr(2, input_name(2));
        ptr(3, out_name);
      }
    } else if (op == "BatchNormalization") {
      if (ins.size() < 5) return nullptr;
      for (size_t k = 0; k < 5; ++k) {
        if (!EnsureTensor(*plan, graph, input_name(k))) return nullptr;
      }
      d.op = OPENHEX_HTP_OP_BATCHNORM_F32;
      SetDims(d.idims, in0->shape4);
      d.fattr[0] = AttrFloat(*node, "epsilon", 1e-5f);
      ptr(0, input_name(0));
      ptr(1, input_name(1));
      ptr(2, input_name(2));
      ptr(3, input_name(3));
      ptr(4, input_name(4));
      ptr(5, out_name);
    } else if (op == "Transpose") {
      if (!in0 || !in0->is_float) return nullptr;
      d.op = OPENHEX_HTP_OP_TRANSPOSE_F32;
      SetDims(d.idims, in0->shape4);
      auto perm = AttrInts(*node, "perm", {});
      if (perm.size() != 4) return nullptr;
      for (int k = 0; k < 4; ++k) d.attrs[k] = perm[k];
      ptr(0, input_name(0));
      ptr(1, out_name);
    } else if (op == "Concat") {
      if (ins.size() != 2) return nullptr;
      HtpTensorPlan* in1 = ensure_input(1);
      if (!in0 || !in1 || !in0->is_float || !in1->is_float) return nullptr;
      d.op = OPENHEX_HTP_OP_CONCAT_F32;
      d.attrs[0] = AttrInt(*node, "axis", 0);
      SetDims(d.idims, in0->shape4);
      SetDims(d.kdims, in1->shape4);
      ptr(0, input_name(0));
      ptr(1, input_name(1));
      ptr(2, out_name);
    } else {
      return nullptr;
    }
    plan->nodes.push_back(std::move(np));
  }

  // Fused node runtime inputs (only float tensors; int64 shape inputs are evaluated on CPU).
  const auto& fused_inputs = fused_node.InputDefs();
  for (size_t i = 0; i < fused_inputs.size(); ++i) {
    const NodeArg* arg = fused_inputs[i];
    if (!arg || !arg->Exists()) continue;
    auto it = plan->tensors.find(arg->Name());
    if (it == plan->tensors.end()) continue;
    if (!it->second.is_float || it->second.is_initializer) continue;
    plan->runtime_inputs.emplace_back(arg->Name(), static_cast<int>(i));
  }
  const auto& fused_outputs = fused_node.OutputDefs();
  for (const NodeArg* arg : fused_outputs) {
    if (!arg || !arg->Exists()) return nullptr;
    auto t = EnsureTensor(*plan, graph, arg->Name());
    if (!t || !t->is_float) return nullptr;
    plan->output_names.push_back(arg->Name());
    plan->output_shapes.push_back(t->orig_shape);
  }

  for (auto& kv : plan->tensors) {
    if (!q_blocked.count(kv.first)) continue;
    auto& t = kv.second;
    if (t.is_float || t.is_initializer || t.orig_shape.size() != 4) continue;
    const int64_t C = t.orig_shape[1], H = t.orig_shape[2], W = t.orig_shape[3];
    if (C <= 0 || H <= 0 || W <= 0) continue;
    const uint64_t nrt = (static_cast<uint64_t>(H) * W + 63u) / 64u;
    const uint64_t ncb = (static_cast<uint64_t>(C) + 31u) / 32u;
    t.raw_bytes = static_cast<size_t>(nrt * ncb * 2048u);
  }

  FuseActivationEpilogues(*plan);

  // Compute per-pointer byte sizes and cache-maintenance hints.
  std::unordered_set<std::string> graph_output_set(plan->output_names.begin(),
                                                   plan->output_names.end());
  for (auto& np : plan->nodes) {
    for (size_t slot = 0; slot < np.ptr_names.size(); ++slot) {
      const auto& pname = np.ptr_names[slot];
      if (pname.empty()) continue;
      auto tit = plan->tensors.find(pname);
      if (tit == plan->tensors.end()) return nullptr;
      np.ptr_bytes[slot] = tit->second.raw_bytes ? tit->second.raw_bytes
                                                   : tit->second.numel * sizeof(float);
      uint64_t flags = 0;
      if (graph_output_set.count(pname)) {
        flags |= OPENHEX_HTP_PTR_OUT;
      } else if (tit->second.is_initializer) {
        flags |= OPENHEX_HTP_PTR_WEIGHT;
      } else {
        for (const auto& ri : plan->runtime_inputs) {
          if (ri.first == pname) {
            flags |= OPENHEX_HTP_PTR_HOST_IN;
            break;
          }
        }
      }
      np.ptr_flags[slot] = flags;
    }
  }
  return plan;
}


namespace {

bool IsDynamicOp(const std::string& op) {
  static const char* kOps[] = {
      "Conv", "Clip", "Add", "Sub", "Mul", "Div", "Relu", "Sigmoid", "Tanh",
      "Softmax", "MaxPool", "AveragePool", "GlobalAveragePool", "MatMul", "Gemm",
      "BatchNormalization", "Concat"};
  for (const char* s : kOps) {
    if (op == s) return true;
  }
  return false;
}

bool GetElemType(const NodeArg* arg, int* et) {
  if (!arg || !arg->Exists()) return false;
  const auto* tp = arg->TypeAsProto();
  if (!tp || !tp->has_tensor_type()) return false;
  *et = tp->tensor_type().elem_type();
  return true;
}

int RankIfKnown(const NodeArg* arg) {
  if (!arg || !arg->Exists()) return -1;
  const auto* shape = arg->Shape();
  return shape ? shape->dim_size() : -1;
}

bool GetScalarFloatFromGraph(const GraphViewer& graph, const std::string& name, float* out) {
  const TensorProto* tp = graph.GetConstantInitializer(name, true);
  if (!tp || tp->data_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) return false;
  size_t n = 1;
  for (int i = 0; i < tp->dims_size(); ++i) n *= static_cast<size_t>(tp->dims(i));
  if (n != 1) return false;
  if (tp->raw_data().size() == sizeof(float)) {
    std::memcpy(out, tp->raw_data().data(), sizeof(float));
    return true;
  }
  if (tp->float_data_size() == 1) {
    *out = tp->float_data(0);
    return true;
  }
  return false;
}

}  // namespace

bool IsOrtHtpNodeSupportedDynamic(const GraphViewer& graph, const Node& node) {
  const auto& op = node.OpType();
  if (!IsDynamicOp(op)) return false;
  if (!node.Domain().empty() && node.Domain() != "ai.onnx") return false;

  int real_outputs = 0;
  for (const auto* out : node.OutputDefs()) {
    if (out && out->Exists()) ++real_outputs;
  }
  if (real_outputs != 1 || node.OutputDefs().empty()) return false;
  int out_et = 0;
  if (!GetElemType(node.OutputDefs()[0], &out_et) ||
      out_et != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) {
    return false;
  }
  int out_rank = RankIfKnown(node.OutputDefs()[0]);

  const auto& ins = node.InputDefs();
  auto in = [&](size_t i) -> const NodeArg* { return i < ins.size() ? ins[i] : nullptr; };
  auto float_rank = [&](size_t i, int lo, int hi) -> bool {
    const NodeArg* a = in(i);
    if (!a || !a->Exists()) return false;
    int et = 0;
    if (!GetElemType(a, &et) || et != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) return false;
    int r = RankIfKnown(a);
    if (r >= 0 && (r < lo || r > hi)) return false;
    return true;
  };

  if (op == "Clip") {
    if (!float_rank(0, 0, 4) || (out_rank >= 0 && out_rank > 4)) return false;
    for (size_t i = 1; i <= 2; ++i) {
      if (in(i) && in(i)->Exists()) {
        float v = 0.0f;
        if (!GetScalarFloatFromGraph(graph, in(i)->Name(), &v)) return false;
      }
    }
    return true;
  }
  if (op == "Relu" || op == "Sigmoid" || op == "Tanh" || op == "Softmax") {
    return float_rank(0, 0, 4) && (out_rank < 0 || out_rank <= 4);
  }
  if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
    return float_rank(0, 0, 4) && float_rank(1, 0, 4) &&
           (out_rank < 0 || out_rank <= 4);
  }
  if (op == "Conv") {
    if (ins.size() < 2 || ins.size() > 3) return false;
    if (!float_rank(0, 4, 4) || !float_rank(1, 4, 4)) return false;
    if (in(2) && in(2)->Exists() && !float_rank(2, 1, 4)) return false;
    if (out_rank >= 0 && out_rank != 4) return false;
    auto it = node.GetAttributes().find("auto_pad");
    if (it != node.GetAttributes().end() && !it->second.s().empty() &&
        it->second.s() != "NOTSET" && it->second.s() != "SAME_UPPER" &&
        it->second.s() != "SAME_LOWER") {
      return false;
    }
    return true;
  }
  if (op == "MaxPool" || op == "AveragePool") {
    return ins.size() >= 1 && float_rank(0, 4, 4) &&
           (out_rank < 0 || out_rank == 4) && PoolAttrsSupported(node, op == "AveragePool");
  }
  if (op == "GlobalAveragePool") {
    return float_rank(0, 4, 4) && (out_rank < 0 || out_rank == 4);
  }
  if (op == "MatMul") {
    return ins.size() == 2 && float_rank(0, 2, 2) && float_rank(1, 2, 2) &&
           (out_rank < 0 || out_rank == 2);
  }
  if (op == "Gemm") {
    if (ins.size() < 2 || ins.size() > 3) return false;
    if (!float_rank(0, 2, 2) || !float_rank(1, 2, 2)) return false;
    if (in(2) && in(2)->Exists() && !float_rank(2, 1, 2)) return false;
    if (out_rank >= 0 && out_rank != 2) return false;
    if (AttrInt(node, "transA", 0) != 0) return false;
    return true;
  }
  if (op == "BatchNormalization") {
    if (ins.size() < 5) return false;
    if (!float_rank(0, 4, 4)) return false;
    if (out_rank >= 0 && out_rank != 4) return false;
    for (size_t i = 1; i < 5; ++i) {
      if (!float_rank(i, 1, 1)) return false;
    }
    return true;
  }
  if (op == "Concat") {
    if (ins.size() != 2) return false;
    if (!float_rank(0, 4, 4) || !float_rank(1, 4, 4)) return false;
    if (out_rank >= 0 && out_rank != 4) return false;
    int64_t axis = AttrInt(node, "axis", 0);
    return axis >= 0 && axis < 4;
  }
  return false;
}

std::shared_ptr<HtpGraphTemplate> BuildOrtHtpTemplate(const GraphViewer& graph,
                                                       const Node& fused_node) {
  auto tpl = std::make_shared<HtpGraphTemplate>();

  auto ensure_tensor = [&](const std::string& name) -> bool {
    auto it = tpl->tensors.find(name);
    if (it != tpl->tensors.end()) return true;
    HtpTemplateTensor tt;
    if (const TensorProto* init = graph.GetConstantInitializer(name, true)) {
      HtpTensorPlan tmp;
      if (!LoadInitializer(*init, init->data_type(), tmp)) return false;
      tt.is_initializer = true;
      tt.elem_type = init->data_type();
      tt.is_float = tmp.is_float;
      tt.is_int64 = tmp.is_int64;
      tt.init_shape = tmp.orig_shape;
      tt.init_data = std::move(tmp.init_data);
    } else {
      const NodeArg* arg = graph.GetNodeArg(name);
      int et = 0;
      if (!GetElemType(arg, &et)) return false;
      tt.elem_type = et;
      tt.is_float = (et == ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
      tt.is_int64 = (et == ONNX_NAMESPACE::TensorProto_DataType_INT64);
    }
    tpl->tensors.emplace(name, std::move(tt));
    return true;
  };

  for (auto idx : graph.GetNodesInTopologicalOrder()) {
    const Node* node = graph.GetNode(idx);
    if (!node) continue;
    if (!IsOrtHtpNodeSupportedDynamic(graph, *node)) {
      std::fprintf(stderr, "[openhex][htp] template: unsupported dynamic node %s (%s)\n",
                   node->Name().c_str(), node->OpType().c_str());
      return nullptr;
    }
    const auto& op = node->OpType();
    const auto& ins = node->InputDefs();
    const auto& outs = node->OutputDefs();
    auto input_name = [&](size_t i) -> std::string {
      if (i >= ins.size() || !ins[i] || !ins[i]->Exists()) return "";
      return ins[i]->Name();
    };
    std::string out_name = outs[0]->Name();
    if (!ensure_tensor(out_name)) return nullptr;

    HtpTemplateNode tn;
    tn.op_type = op;
    tn.name = node->Name();
    tn.out_name = out_name;
    openhex_htp_desc_t& d = tn.desc;
    std::memset(&d, 0, sizeof(d));
    d.ndim = OPENHEX_HTP_MAX_DIMS;

    auto set_ptr = [&](int slot, const std::string& name) -> bool {
      if (name.empty()) return true;
      if (!ensure_tensor(name)) return false;
      tn.ptr_names[slot] = name;
      return true;
    };

    if (op == "Relu" || op == "Sigmoid" || op == "Tanh") {
      d.op = (op == "Relu") ? OPENHEX_HTP_OP_RELU_F32
             : (op == "Sigmoid") ? OPENHEX_HTP_OP_SIGMOID_F32
                                 : OPENHEX_HTP_OP_TANH_F32;
      if (!set_ptr(0, input_name(0)) || !set_ptr(1, out_name)) return nullptr;
    } else if (op == "Softmax") {
      d.op = OPENHEX_HTP_OP_SOFTMAX_F32;
      d.attrs[0] = AttrInt(*node, "axis", -1);  // normalized at runtime once rank is known
      if (!set_ptr(0, input_name(0)) || !set_ptr(1, out_name)) return nullptr;
    } else if (op == "Clip") {
      d.op = OPENHEX_HTP_OP_CLIP_F32;
      float lo = -std::numeric_limits<float>::max();
      float hi = std::numeric_limits<float>::max();
      if (const auto* amin = FindAttr(*node, "min")) lo = amin->f();
      if (const auto* amax = FindAttr(*node, "max")) hi = amax->f();
      if (ins.size() > 1 && ins[1] && ins[1]->Exists()) {
        if (!GetScalarFloatFromGraph(graph, ins[1]->Name(), &lo)) return nullptr;
      }
      if (ins.size() > 2 && ins[2] && ins[2]->Exists()) {
        if (!GetScalarFloatFromGraph(graph, ins[2]->Name(), &hi)) return nullptr;
      }
      d.fattr[0] = lo;
      d.fattr[1] = hi;
      if (!set_ptr(0, input_name(0)) || !set_ptr(1, out_name)) return nullptr;
    } else if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
      d.op = (op == "Add") ? OPENHEX_HTP_OP_ADD_F32
             : (op == "Sub") ? OPENHEX_HTP_OP_SUB_F32
             : (op == "Mul") ? OPENHEX_HTP_OP_MUL_F32
                             : OPENHEX_HTP_OP_DIV_F32;
      if (!set_ptr(0, input_name(0)) || !set_ptr(1, input_name(1)) || !set_ptr(2, out_name))
        return nullptr;
    } else if (op == "Conv") {
      d.op = OPENHEX_HTP_OP_CONV2D_F32;
      d.attrs[0] = AttrInt(*node, "group", 1);
      auto strides = AttrInts(*node, "strides", {1, 1});
      auto dilations = AttrInts(*node, "dilations", {1, 1});
      if (strides.size() < 2 || dilations.size() < 2) return nullptr;
      d.attrs[1] = strides[0];
      d.attrs[2] = strides[1];
      d.attrs[7] = dilations[0];
      d.attrs[8] = dilations[1];
      auto pads = AttrInts(*node, "pads", {0, 0, 0, 0});
      if (pads.size() == 4) {
        d.attrs[3] = pads[0];
        d.attrs[4] = pads[1];
        d.attrs[5] = pads[2];
        d.attrs[6] = pads[3];
      }
      std::string auto_pad = AttrString(*node, "auto_pad", "NOTSET");
      if (auto_pad == "SAME_UPPER") d.attrs[11] = 1;
      else if (auto_pad == "SAME_LOWER") d.attrs[11] = 2;
      if (!set_ptr(0, input_name(0)) || !set_ptr(1, input_name(1))) return nullptr;
      if (ins.size() > 2 && ins[2] && ins[2]->Exists()) {
        if (!set_ptr(2, input_name(2))) return nullptr;
      }
      if (!set_ptr(3, out_name)) return nullptr;
    } else if (op == "MaxPool" || op == "AveragePool") {
      d.op = (op == "MaxPool") ? OPENHEX_HTP_OP_MAXPOOL_F32 : OPENHEX_HTP_OP_AVGPOOL_F32;
      auto ks = AttrInts(*node, "kernel_shape", {});
      auto strides = AttrInts(*node, "strides", {1, 1});
      auto pads = AttrInts(*node, "pads", {0, 0, 0, 0});
      if (ks.size() != 2 || strides.size() < 2 || pads.size() != 4) return nullptr;
      d.attrs[0] = ks[0];
      d.attrs[1] = ks[1];
      d.attrs[2] = strides[0];
      d.attrs[3] = strides[1];
      d.attrs[4] = pads[0];
      d.attrs[5] = pads[1];
      d.attrs[6] = pads[2];
      d.attrs[7] = pads[3];
      if (!set_ptr(0, input_name(0)) || !set_ptr(1, out_name)) return nullptr;
    } else if (op == "GlobalAveragePool") {
      d.op = OPENHEX_HTP_OP_GLOBAL_AVGPOOL_F32;
      if (!set_ptr(0, input_name(0)) || !set_ptr(1, out_name)) return nullptr;
    } else if (op == "MatMul") {
      d.op = OPENHEX_HTP_OP_MATMUL_F32;
      d.fattr[0] = 1.0f;
      if (!set_ptr(0, input_name(0)) || !set_ptr(1, input_name(1)) || !set_ptr(2, out_name))
        return nullptr;
    } else if (op == "Gemm") {
      d.op = OPENHEX_HTP_OP_GEMM_F32;
      d.attrs[0] = AttrInt(*node, "transB", 0);
      d.fattr[0] = AttrFloat(*node, "alpha", 1.0f);
      d.fattr[1] = AttrFloat(*node, "beta", 1.0f);
      if (!set_ptr(0, input_name(0)) || !set_ptr(1, input_name(1))) return nullptr;
      if (ins.size() > 2 && ins[2] && ins[2]->Exists()) {
        if (!set_ptr(2, input_name(2))) return nullptr;
      }
      if (!set_ptr(3, out_name)) return nullptr;
    } else if (op == "BatchNormalization") {
      if (ins.size() < 5) return nullptr;
      d.op = OPENHEX_HTP_OP_BATCHNORM_F32;
      d.fattr[0] = AttrFloat(*node, "epsilon", 1e-5f);
      for (size_t k = 0; k < 5; ++k) {
        if (!set_ptr(static_cast<int>(k), input_name(k))) return nullptr;
      }
      if (!set_ptr(5, out_name)) return nullptr;
    } else if (op == "Concat") {
      if (ins.size() != 2) return nullptr;
      d.op = OPENHEX_HTP_OP_CONCAT_F32;
      d.attrs[0] = AttrInt(*node, "axis", 0);
      if (!set_ptr(0, input_name(0)) || !set_ptr(1, input_name(1)) || !set_ptr(2, out_name))
        return nullptr;
    } else {
      return nullptr;
    }
    tpl->nodes.push_back(std::move(tn));
  }

  const auto& fused_inputs = fused_node.InputDefs();
  for (size_t i = 0; i < fused_inputs.size(); ++i) {
    const NodeArg* arg = fused_inputs[i];
    if (!arg || !arg->Exists()) continue;
    auto it = tpl->tensors.find(arg->Name());
    if (it == tpl->tensors.end()) continue;
    if (!it->second.is_float || it->second.is_initializer) continue;
    tpl->runtime_inputs.emplace_back(arg->Name(), static_cast<int>(i));
  }
  for (const NodeArg* arg : fused_node.OutputDefs()) {
    if (!arg || !arg->Exists()) return nullptr;
    int et = 0;
    if (!GetElemType(arg, &et) || et != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) return nullptr;
    if (!ensure_tensor(arg->Name())) return nullptr;
    tpl->output_names.push_back(arg->Name());
  }
  return tpl;
}

}  // namespace openhex
