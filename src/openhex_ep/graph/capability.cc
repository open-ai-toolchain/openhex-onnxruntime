#include "openhex_ep/graph/capability.h"
#include "openhex_ep/kernels/kernel_registry.h"

namespace openhex {

bool IsOpSupported(const std::string& op_type, const std::string& domain) {
  if (!domain.empty() && domain != "ai.onnx") return false;
  return KernelRegistry::Instance().Supports(op_type);
}

std::vector<std::string> SupportedDomains() { return {"ai.onnx"}; }

}  // namespace openhex
