#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace openhex {

struct SubgraphPlan {
  int index = 0;
  std::vector<std::string> node_names;
  std::vector<std::string> op_types;
  std::vector<std::size_t> input_ids;
  std::vector<std::size_t> output_ids;
  // Reserved for v0.2 cooperative preemption: slice boundary flags.
  bool slice_boundary = true;
};

// Groups consecutive supported nodes into fusable subgraphs; unsupported nodes stay on CPU.
std::vector<SubgraphPlan> BuildSubgraphPlans(
    const std::vector<std::string>& node_names,
    const std::vector<std::string>& op_types,
    const std::vector<std::string>& domains);

}  // namespace openhex
