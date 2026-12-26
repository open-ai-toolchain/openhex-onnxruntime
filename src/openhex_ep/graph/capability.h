#pragma once
#include <string>
#include <vector>

namespace openhex {

// Capability query for a node type. v0.1 claims P0 ops only; everything else falls back to CPU.
bool IsOpSupported(const std::string& op_type, const std::string& domain);
std::vector<std::string> SupportedDomains();

}  // namespace openhex
