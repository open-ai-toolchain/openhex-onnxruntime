#include <cassert>
#include <iostream>
#include "openhex_ep/graph/capability.h"
#include "openhex_ep/openhex_ep_factory.h"

int main() {
  using namespace openhex;
  assert(IsOpSupported("Conv", "ai.onnx"));
  assert(!IsOpSupported("SomeCustomOp", "ai.onnx"));
  assert(!IsOpSupported("Add", "com.microsoft"));
  auto opts = ParseProviderOptions("priority=high;perf_profile=sustained_high");
  assert(opts["priority"] == "high");
  assert(opts["perf_profile"] == "sustained_high");
  std::cout << "test_ep_load OK\n";
  return 0;
}
