#pragma once
#include <cstddef>
#include <string>
#include "openhex_ep/graph/partitioner.h"

namespace openhex {

struct ExecutionPlan {
  SubgraphPlan subgraph;
  std::size_t workspace_bytes = 0;
  std::string layout = "NHWC";
  std::string description;
};

ExecutionPlan BuildExecutionPlan(const SubgraphPlan& subgraph);

}  // namespace openhex
