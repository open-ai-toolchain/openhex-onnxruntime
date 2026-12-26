#pragma once
#include <memory>
#include <string>
#include <unordered_map>

namespace openhex {

// Parse provider options such as priority=high;perf_profile=sustained_high.
std::unordered_map<std::string, std::string> ParseProviderOptions(const std::string& options);

}  // namespace openhex

#if defined(OPENHEX_WITH_ORT_INTERNAL)
#include "onnxruntime/core/framework/execution_provider.h"
namespace onnxruntime {
class OpenHexProviderFactory : public IExecutionProviderFactory {
 public:
  explicit OpenHexProviderFactory(const ProviderOptions& provider_options);
  std::unique_ptr<IExecutionProvider> CreateProvider() override;

 private:
  ProviderOptions provider_options_;
};
}  // namespace onnxruntime
#endif
