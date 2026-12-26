#include "openhex_ep/openhex_execution_provider.h"
#include <stdexcept>

#include "openhex_ep/graph/capability.h"
#include "openhex_ep/graph/partitioner.h"
#include "openhex_ep/kernels/kernel_registry.h"
#include "openhex_ep/utils/logging.h"

#if defined(OPENHEX_WITH_ORT_INTERNAL)
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <unordered_set>

#include "core/framework/compute_capability.h"
#include "core/framework/node_index_info.h"
#include "core/graph/constants.h"
#include "core/graph/graph_viewer.h"
#include "core/providers/partitioning_utils.h"
#include "openhex_ep/htp/htp_executor.h"
#include "openhex_ep/htp/ort_htp_plan.h"
#endif

namespace openhex {

OpenHexContext::OpenHexContext(const SessionOptions& options)
    : options_(options), queue_(device_) {}

bool OpenHexContext::Initialize() {
  if (initialized_) return true;
  bool device_ok = device_.Initialize(options_.perf_profile);
  htp_ready_ = htp_.Open();
  initialized_ = true;
  OPENHEX_LOG_INFO("OpenHexContext initialized (priority=" + options_.priority +
                   ", perf_profile=" + options_.perf_profile +
                   ", htp_ready=" + (htp_ready_ ? "true" : "false") + ")");
  return device_ok;
}

std::vector<ExecutionPlan> OpenHexContext::Compile(
    const std::vector<std::string>& node_names,
    const std::vector<std::string>& op_types,
    const std::vector<std::string>& domains) {
  auto subgraphs = BuildSubgraphPlans(node_names, op_types, domains);
  std::vector<ExecutionPlan> plans;
  plans.reserve(subgraphs.size());
  for (const auto& subgraph : subgraphs) plans.push_back(BuildExecutionPlan(subgraph));
  return plans;
}

bool OpenHexContext::Execute(const std::vector<ExecutionPlan>& plans, Profiler* profiler) {
  if (!initialized_ && !Initialize()) return false;
  (void)plans;
  (void)profiler;
  return htp_ready_;
}

#if defined(OPENHEX_WITH_ORT_INTERNAL)

OpenHexExecutionProvider::OpenHexExecutionProvider(const SessionOptions& options)
    : onnxruntime::IExecutionProvider(onnxruntime::kOpenHexExecutionProvider), ctx_(options) {
  ctx_.Initialize();
}

std::vector<std::unique_ptr<onnxruntime::ComputeCapability>>
OpenHexExecutionProvider::GetCapability(const onnxruntime::GraphViewer& graph_viewer,
                                        const IKernelLookup& /*kernel_lookup*/) const {
  if (!ctx_.HtpReady() || graph_viewer.IsSubgraph()) return {};

  const bool trace = std::getenv("OPENHEX_HTP_TRACE") != nullptr;
  std::unordered_set<const onnxruntime::Node*> supported_nodes;
  for (const auto& node : graph_viewer.Nodes()) {
    bool stat = IsOrtHtpNodeSupported(node);
    bool dyn = !stat && IsOrtHtpNodeSupportedDynamic(graph_viewer, node);
    if (stat || dyn) {
      supported_nodes.insert(&node);
      if (trace) std::fprintf(stderr, "[openhex][cap] claim%s %s (%s)\n", dyn ? "-dyn" : "",
                             node.Name().c_str(), node.OpType().c_str());
    } else if (trace) {
      std::fprintf(stderr, "[openhex][cap] skip  %s (%s)\n", node.Name().c_str(), node.OpType().c_str());
    }
  }
  if (supported_nodes.empty()) return {};

  auto counter = std::make_shared<int>(0);
  auto generate_name = [counter]() { return "OpenHex_" + std::to_string((*counter)++); };
  auto partitions = onnxruntime::utils::CreateSupportedPartitions(
      graph_viewer, supported_nodes, {}, generate_name, "OpenHex",
      onnxruntime::kOpenHexExecutionProvider, nullptr, false);
  if (trace) {
    for (const auto& p : partitions) {
      std::fprintf(stderr, "[openhex][cap] partition nodes=%zu\n", p->sub_graph->nodes.size());
    }
  }
  return partitions;
}

onnxruntime::common::Status OpenHexExecutionProvider::Compile(
    const std::vector<FusedNodeAndGraph>& fused_nodes_and_graphs,
    std::vector<onnxruntime::NodeComputeInfo>& node_compute_funcs) {
  for (const auto& entry : fused_nodes_and_graphs) {
    const auto& graph = entry.filtered_graph.get();
    const auto& fused_node = entry.fused_node.get();
    bool all_static = true;
    for (const auto& node : graph.Nodes()) {
      if (!IsOrtHtpNodeSupported(node)) {
        all_static = false;
        break;
      }
    }
    HtpSession* htp = &ctx_.Htp();
    if (all_static) {
      auto plan = BuildOrtHtpPlan(graph, fused_node);
      if (!plan) {
        return onnxruntime::common::Status(
            onnxruntime::common::ONNXRUNTIME, onnxruntime::common::FAIL,
            "OpenHex: failed to build HTP plan for fused node " + fused_node.Name());
      }
      auto state = std::make_shared<HtpExecState>();
      node_compute_funcs.push_back(onnxruntime::NodeComputeInfo{
          [](onnxruntime::ComputeContext*, onnxruntime::FunctionState* state) -> int {
            if (state) *state = nullptr;
            return 0;
          },
          [plan, state, htp](onnxruntime::FunctionState, const OrtApi* api,
                             OrtKernelContext* context) -> onnxruntime::common::Status {
            if (!ExecuteHtpPlan(*plan, *state, *htp, api, context)) {
              return onnxruntime::common::Status(
                  onnxruntime::common::ONNXRUNTIME, onnxruntime::common::FAIL,
                  "OpenHex: HTP execution failed");
            }
            return onnxruntime::common::Status::OK();
          },
          [](onnxruntime::FunctionState) {}});
    } else {
      auto tpl = BuildOrtHtpTemplate(graph, fused_node);
      if (!tpl) {
        return onnxruntime::common::Status(
            onnxruntime::common::ONNXRUNTIME, onnxruntime::common::FAIL,
            "OpenHex: failed to build dynamic HTP template for fused node " + fused_node.Name());
      }
      auto dyn = std::make_shared<HtpDynamicState>();
      dyn->tpl = tpl;
      node_compute_funcs.push_back(onnxruntime::NodeComputeInfo{
          [](onnxruntime::ComputeContext*, onnxruntime::FunctionState* state) -> int {
            if (state) *state = nullptr;
            return 0;
          },
          [dyn, htp](onnxruntime::FunctionState, const OrtApi* api,
                     OrtKernelContext* context) -> onnxruntime::common::Status {
            if (!dyn->Run(*htp, api, context)) {
              return onnxruntime::common::Status(
                  onnxruntime::common::ONNXRUNTIME, onnxruntime::common::FAIL,
                  "OpenHex: dynamic HTP execution failed");
            }
            return onnxruntime::common::Status::OK();
          },
          [](onnxruntime::FunctionState) {}});
    }
  }
  return onnxruntime::common::Status::OK();
}
#endif

}  // namespace openhex
