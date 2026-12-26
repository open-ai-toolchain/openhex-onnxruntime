#include "openhex_ep/graph/plan_builder.h"

namespace openhex {

ExecutionPlan BuildExecutionPlan(const SubgraphPlan& subgraph) {
  ExecutionPlan plan;
  plan.subgraph = subgraph;
  // TODO(T-011): static memory planning / workspace reuse and layout propagation.
  plan.workspace_bytes = subgraph.node_names.size() * 1024ULL * 1024ULL;
  plan.description = "stub plan for " + std::to_string(subgraph.node_names.size()) + " nodes";
  return plan;
}

}  // namespace openhex
