#include "openhex_ep/kernels/kernel_registry.h"
#include <algorithm>
#include <mutex>

namespace openhex {

namespace {
// Stub kernel body; replaced with HTP kernel dispatch per op in T-010.
int StubKernel(int /*op_id*/) { return 0; }
}  // namespace

KernelRegistry& KernelRegistry::Instance() {
  static KernelRegistry registry;
  return registry;
}

KernelRegistry::KernelRegistry() {
  // v0.1 P0 op set required by the 5 locked models.
  static const char* kOps[] = {
      "Identity", "Add", "Mul", "Sub", "Div", "MatMul", "Gemm", "Conv",
      "MaxPool", "AveragePool", "GlobalAveragePool", "Relu", "Relu6",
      "Sigmoid", "Tanh", "Softmax", "Reshape", "Transpose", "Concat",
      "Resize", "Flatten", "Squeeze", "Unsqueeze", "Constant", "Cast",
      "Shape", "Gather", "Slice", "Pad", "BatchNormalization", "Split",
      "QuantizeLinear", "DequantizeLinear"};
  for (const char* op : kOps) kernels_[op] = &StubKernel;
}

void KernelRegistry::Register(const std::string& op_type, KernelFn fn) {
  kernels_[op_type] = fn;
}

bool KernelRegistry::Supports(const std::string& op_type) const {
  return kernels_.count(op_type) > 0;
}

KernelFn KernelRegistry::Get(const std::string& op_type) const {
  auto it = kernels_.find(op_type);
  return it == kernels_.end() ? nullptr : it->second;
}

std::vector<std::string> KernelRegistry::SupportedOps() const {
  std::vector<std::string> ops;
  ops.reserve(kernels_.size());
  for (const auto& kv : kernels_) ops.push_back(kv.first);
  std::sort(ops.begin(), ops.end());
  return ops;
}

void RegisterCoreKernels() {
  // Ensure singleton is constructed; ops are registered in the constructor.
  (void)KernelRegistry::Instance();
}

}  // namespace openhex
