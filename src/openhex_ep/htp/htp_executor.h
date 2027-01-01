#pragma once
#include <array>
#include <cstddef>
#include <memory>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "openhex_ep/htp/htp_driver.h"
#include "openhex_htp_common.h"

struct OrtApi;
struct OrtKernelContext;

namespace openhex {

struct HtpTensorPlan {
  std::vector<int64_t> orig_shape;  // original rank (e.g. [N,C,H,W] / [M,K])
  std::array<int64_t, OPENHEX_HTP_MAX_DIMS> shape4{};  // left-padded to 4 dims
  bool is_float = false;
  bool is_int64 = false;
  bool is_initializer = false;
  std::vector<uint8_t> init_data;    // float32 raw bytes for float initializers
  size_t numel = 0;
  size_t raw_bytes = 0;  // non-zero for packed fp16 HMX tile tensors (not fp32)
};

struct HtpNodePlan {
  std::string op_type;
  std::string name;
  std::string out_name;
  openhex_htp_desc_t desc{};
  std::array<std::string, 8> ptr_names{};  // tensor name for each desc.ptr slot
  std::array<uint64_t, 8> ptr_bytes{};
  std::array<uint64_t, 8> ptr_flags{};
};

// One-time weight prepack (runs on DSP during HtpExecState::Init).
struct HtpPrepackPlan {
  openhex_htp_desc_t desc{};
  std::array<std::string, 8> ptr_names{};
  std::array<uint64_t, 8> ptr_bytes{};
  std::array<uint64_t, 8> ptr_flags{};
};

struct HtpGraphPlan {
  std::vector<HtpPrepackPlan> prepack_nodes;
  std::vector<HtpNodePlan> nodes;
  std::unordered_map<std::string, std::string> tensor_alias;  // fused epilogue output -> producer output
  std::unordered_map<std::string, std::string> epilogue_producer;  // dual-output epilogue tensor -> producer out_name
  std::unordered_map<std::string, HtpTensorPlan> tensors;
  std::vector<std::pair<std::string, int>> runtime_inputs;  // tensor name, fused-node input index
  std::vector<std::string> output_names;
  std::vector<std::vector<int64_t>> output_shapes;
};

struct HtpExecStatSpan {
  int index = 0;  // fused-node input/output index
  size_t offset = 0;  // arena-relative byte offset
  size_t bytes = 0;
};

struct HtpExecState {
  bool initialized = false;
  bool ok = false;
  size_t arena_size = 0;
  std::unordered_map<std::string, size_t> offsets;  // name -> byte offset in arena (after desc page)
  size_t chain_offset = 0;  // arena offset reserved for batched EXEC_CHAIN descriptors
  size_t chain_capacity = 0;

  // Prebuilt execution chain.  ptr[] stores arena-relative offsets; they are
  // rebased when the shared arena is remapped (dsp_base changes).
  std::vector<openhex_htp_desc_t> chain_tpl;
  openhex_htp_desc_t chain_meta{};
  uint64_t chain_dsp_base = 0;
  bool has_chain = false;
  std::vector<HtpExecStatSpan> input_spans;
  std::vector<HtpExecStatSpan> output_spans;

  bool Init(HtpSession& session, const HtpGraphPlan& plan);
};

// Fuse Clip/Relu into a producer Conv/Gemm/BN/binary epilogue (sets attrs[10],
// fattr[2]=lo, fattr[3]=hi and aliases the Clip output tensor).
void FuseActivationEpilogues(HtpGraphPlan& plan);

// Runtime execution using ORT C API (same C ABI used inside ORT v1.20.1).
bool ExecuteHtpPlan(const HtpGraphPlan& plan, HtpExecState& state, HtpSession& session,
                    const OrtApi* api, OrtKernelContext* context);

// Shape-independent plan template for graphs with dynamic (symbolic) shapes.
struct HtpTemplateTensor {
  bool is_initializer = false;
  bool is_float = false;
  bool is_int64 = false;
  int elem_type = 0;
  std::vector<int64_t> init_shape;
  std::vector<uint8_t> init_data;
};

struct HtpTemplateNode {
  std::string op_type;
  std::string name;
  std::string out_name;
  openhex_htp_desc_t desc{};
  std::array<std::string, 8> ptr_names{};
};

struct HtpGraphTemplate {
  std::vector<HtpTemplateNode> nodes;  // topological order
  std::unordered_map<std::string, HtpTemplateTensor> tensors;
  std::vector<std::pair<std::string, int>> runtime_inputs;  // tensor name, fused-node input index
  std::vector<std::string> output_names;
};

// Build a concrete HtpGraphPlan from a template using actual runtime input shapes.
bool BuildPlanFromTemplate(const HtpGraphTemplate& tpl,
                           const std::unordered_map<std::string, std::vector<int64_t>>& input_shapes,
                           HtpGraphPlan& plan);

struct HtpDynamicState {
  std::shared_ptr<HtpGraphTemplate> tpl;
  bool initialized = false;
  bool ok = false;
  HtpGraphPlan plan;
  HtpExecState state;

  bool Run(HtpSession& session, const OrtApi* api, OrtKernelContext* context);
};

}  // namespace openhex
