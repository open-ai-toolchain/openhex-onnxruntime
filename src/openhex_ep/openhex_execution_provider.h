#pragma once
#include <memory>
#include <string>
#include <vector>

#include "openhex_ep/graph/plan_builder.h"
#include "openhex_ep/htp/htp_driver.h"
#include "openhex_ep/openhex_session_options.h"
#include "openhex_ep/runtime/hexagon_buffer.h"
#include "openhex_ep/runtime/hexagon_device.h"
#include "openhex_ep/runtime/hexagon_queue.h"
#include "openhex_ep/runtime/profiler.h"

#if defined(OPENHEX_WITH_ORT_INTERNAL)
#include "core/framework/execution_provider.h"
#endif

namespace openhex {

// Core OpenHex runtime context (independent of ORT internal headers).
class OpenHexContext {
 public:
  explicit OpenHexContext(const SessionOptions& options = {});
  ~OpenHexContext() = default;

  bool Initialize();
  std::vector<ExecutionPlan> Compile(const std::vector<std::string>& node_names,
                                     const std::vector<std::string>& op_types,
                                     const std::vector<std::string>& domains);
  bool Execute(const std::vector<ExecutionPlan>& plans, Profiler* profiler = nullptr);
  const SessionOptions& Options() const { return options_; }
  HexagonDevice& Device() { return device_; }
  HtpSession& Htp() { return htp_; }
  bool HtpReady() const { return htp_ready_; }
  Profiler& GetProfiler() { return profiler_; }

 private:
  SessionOptions options_;
  HexagonDevice device_;
  HexagonQueue queue_;
  HtpSession htp_;
  bool htp_ready_ = false;
  Profiler profiler_;
  bool initialized_ = false;
};

#if defined(OPENHEX_WITH_ORT_INTERNAL)
// ORT v1.20.1 IExecutionProvider implementation.
// Built into the complete OpenHex ONNX Runtime package (no QNN dependency).
class OpenHexExecutionProvider : public onnxruntime::IExecutionProvider {
 public:
  explicit OpenHexExecutionProvider(const SessionOptions& options = {});

  std::vector<std::unique_ptr<onnxruntime::ComputeCapability>> GetCapability(
      const onnxruntime::GraphViewer& graph_viewer,
      const IKernelLookup& kernel_lookup) const override;

  onnxruntime::common::Status Compile(
      const std::vector<FusedNodeAndGraph>& fused_nodes_and_graphs,
      std::vector<onnxruntime::NodeComputeInfo>& node_compute_funcs) override;

 private:
  OpenHexContext ctx_;
};
#endif

}  // namespace openhex
