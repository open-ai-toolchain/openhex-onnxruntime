#pragma once
#include <memory>
#include <string>
#include <unordered_map>

namespace openhex {

// Parse provider options such as priority=high;perf_profile=sustained_high.
std::unordered_map<std::string, std::string> ParseProviderOptions(const std::string& options);

}  // namespace openhex
