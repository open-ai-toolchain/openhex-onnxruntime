#include "openhex_ep/openhex_execution_provider.h"
#include <stdexcept>

#include "openhex_ep/graph/capability.h"
#include "openhex_ep/graph/partitioner.h"
#include "openhex_ep/kernels/kernel_registry.h"
#include "openhex_ep/utils/logging.h"

#if defined(OPENHEX_WITH_ORT_INTERNAL)
#include "onnxruntime/core/graph/constants.h"
#include "onnxruntime/core/graph/graph_viewer.h"
#include "onnxruntime/core/framework/compute_capability.h"
#include "onnxruntime/core/framework/node_index_info.h"
#endif

namespace openhex {

OpenHexContext::OpenHexContext(const SessionOptions& options)
    : options_(options), queue_(device_) {}

bool OpenHexContext::Initialize() {
  if (initialized_) return true;
  initialized_ = device_.Initialize(options_.perf_profile);
  OPENHEX_LOG_INFO("OpenHexContext initialized (priority=" + options_.priority +
                   ", perf_profile=" + options_.perf_profile + ")");
  return initialized_;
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
  Profiler local;
  Profiler* p = profiler ? profiler : &local;
  for (const auto& plan : plans) {
    for (int i = 0; i < static_cast<int>(plan.subgraph.op_types.size()); ++i) {
      auto fn = KernelRegistry::Instance().Get(plan.subgraph.op_types[i]);
      if (!fn) return false;
      p->BeginPhase("h2d");
      p->EndPhase("h2d");
      if (!queue_.Submit(i, p)) return false;
      if (!queue_.Wait(p)) return false;
      p->BeginPhase("d2h");
      p->EndPhase("d2h");
    }
  }
  return true;
}

#if defined(OPENHEX_WITH_ORT_INTERNAL)
namespace {
std::string TrimDomain(const std::string& domain) { return domain.empty() ? "ai.onnx" : domain; }
}  // namespace

OpenHexExecutionProvider::OpenHexExecutionProvider(const SessionOptions& options)
    : onnxruntime::IExecutionProvider(onnxruntime::kOpenHexExecutionProvider), ctx_(options) {}

std::vector<std::unique_ptr<onnxruntime::ComputeCapability>>
OpenHexExecutionProvider::GetCapability(const onnxruntime::GraphViewer& graph_viewer,
                                        const IKernelLookup& /*kernel_lookup*/) const {
  std::vector<std::string> names, ops, domains;
  for (const auto& node : graph_viewer.Nodes()) {
    names.push_back(node.Name());
    ops.push_back(node.OpType());
    domains.push_back(TrimDomain(node.Domain()));
  }
  auto subgraphs = BuildSubgraphPlans(names, ops, domains);

  // Map node names back to ORT node indices for capability reporting.
  std::unordered_map<std::string, std::size_t> name_to_idx;
  for (std::size_t i = 0; i < names.size(); ++i) name_to_idx[names[i]] = i;

  std::vector<std::unique_ptr<onnxruntime::ComputeCapability>> result;
  for (const auto& subgraph : subgraphs) {
    auto cap = std::make_unique<onnxruntime::ComputeCapability>();
    cap->sub_graph = std::make_unique<onnxruntime::IndexedSubGraph>();
    for (const auto& name : subgraph.node_names) {
      auto it = name_to_idx.find(name);
      if (it != name_to_idx.end()) cap->sub_graph->nodes.push_back(it->second);
    }
    cap->sub_graph->SetMetaDef(std::make_unique<onnxruntime::IndexedSubGraph::MetaDef>());
    result.push_back(std::move(cap));
  }
  return result;
}

onnxruntime::common::Status OpenHexExecutionProvider::Compile(
    const std::vector<FusedNodeAndGraph>& fused_nodes_and_graphs,
    std::vector<onnxruntime::NodeComputeInfo>& node_compute_funcs) {
  for (const auto& entry : fused_nodes_and_graphs) {
    const auto& fused_node = entry.fused_node.get();
    const auto& graph = entry.filtered_graph.get();

    std::vector<std::string> names, ops, domains;
    for (const auto& node : graph.Nodes()) {
      names.push_back(node.Name());
      ops.push_back(node.OpType());
      domains.push_back(TrimDomain(node.Domain()));
    }
    auto plans = ctx_.Compile(names, ops, domains);

    // v0.1 stub compute function: real HTP kernel dispatch is implemented in T-010.
    auto state = std::make_shared<std::vector<ExecutionPlan>>(std::move(plans));
    node_compute_funcs.push_back(onnxruntime::NodeComputeInfo{
        nullptr,
        [state](onnxruntime::FunctionState, const OrtApi*, OrtKernelContext*) -> onnxruntime::common::Status {
          OPENHEX_LOG_INFO("OpenHex fused node executed (" + std::to_string(state->size()) +
                           " subgraphs; HTP kernel dispatch pending T-010)");
          return onnxruntime::common::Status::OK();
        },
        nullptr});
  }
  return onnxruntime::common::Status::OK();
}
#endif

}  // namespace openhex
