#include "openhex_ep/openhex_ep_factory.h"
#include <string>
#include "openhex_ep/openhex_execution_provider.h"

namespace openhex {

std::unordered_map<std::string, std::string> ParseProviderOptions(const std::string& options) {
  std::unordered_map<std::string, std::string> result;
  std::size_t start = 0;
  while (start < options.size()) {
    auto sep = options.find(';', start);
    std::string item = options.substr(start, sep == std::string::npos ? sep : sep - start);
    auto eq = item.find('=');
    if (eq != std::string::npos) {
      std::string key = item.substr(0, eq);
      std::string val = item.substr(eq + 1);
      if (!key.empty()) result[key] = val;
    }
    if (sep == std::string::npos) break;
    start = sep + 1;
  }
  return result;
}

}  // namespace openhex
