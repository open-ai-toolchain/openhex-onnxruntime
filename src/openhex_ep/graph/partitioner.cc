#include "openhex_ep/graph/partitioner.h"
#include "openhex_ep/graph/capability.h"

namespace openhex {

std::vector<SubgraphPlan> BuildSubgraphPlans(
    const std::vector<std::string>& node_names,
    const std::vector<std::string>& op_types,
    const std::vector<std::string>& domains) {
  std::vector<SubgraphPlan> plans;
  SubgraphPlan current;
  for (std::size_t i = 0; i < op_types.size(); ++i) {
    const std::string& domain = i < domains.size() ? domains[i] : "";
    if (IsOpSupported(op_types[i], domain)) {
      if (current.node_names.empty()) current.index = static_cast<int>(plans.size());
      current.node_names.push_back(i < node_names.size() ? node_names[i] : op_types[i]);
      current.op_types.push_back(op_types[i]);
    } else if (!current.node_names.empty()) {
      plans.push_back(current);
      current = SubgraphPlan{};
    }
  }
  if (!current.node_names.empty()) plans.push_back(current);
  return plans;
}

}  // namespace openhex
