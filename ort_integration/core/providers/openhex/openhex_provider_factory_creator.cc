// OpenHex ONNX Runtime — direct Hexagon NPU EP factory creator.
// No QNN dependency.

#include "core/providers/openhex/openhex_provider_factory_creator.h"

#include <string>

#include "core/session/abi_session_options_impl.h"
#include "core/providers/openhex/openhex_ep/openhex_execution_provider.h"

namespace onnxruntime {
namespace {

openhex::SessionOptions ParseOpenHexOptions(const ProviderOptions& provider_options_map) {
  openhex::SessionOptions options;
  auto it = provider_options_map.find("priority");
  if (it != provider_options_map.end()) options.priority = it->second;
  it = provider_options_map.find("perf_profile");
  if (it != provider_options_map.end()) options.perf_profile = it->second;
  it = provider_options_map.find("max_slice_ms");
  if (it != provider_options_map.end()) {
    try {
      options.max_slice_ms = std::stoi(it->second);
    } catch (...) {
      options.max_slice_ms = 0;
    }
  }
  it = provider_options_map.find("arbiter_endpoint");
  if (it != provider_options_map.end()) options.arbiter_endpoint = it->second;
  return options;
}

struct OpenHexProviderFactory : IExecutionProviderFactory {
  explicit OpenHexProviderFactory(const ProviderOptions& provider_options_map,
                                  const SessionOptions* /*session_options*/)
      : provider_options_map_(provider_options_map) {}

  std::unique_ptr<IExecutionProvider> CreateProvider() override {
    return std::make_unique<openhex::OpenHexExecutionProvider>(ParseOpenHexOptions(provider_options_map_));
  }

 private:
  ProviderOptions provider_options_map_;
};

}  // namespace

std::shared_ptr<IExecutionProviderFactory> OpenHexProviderFactoryCreator::Create(
    const ProviderOptions& provider_options_map,
    const SessionOptions* session_options) {
  return std::make_shared<OpenHexProviderFactory>(provider_options_map, session_options);
}

}  // namespace onnxruntime
