#pragma once
#include <string>
#include <unordered_map>
#include <vector>

namespace openhex {

using KernelFn = int (*)(int op_id);

class KernelRegistry {
 public:
  static KernelRegistry& Instance();
  void Register(const std::string& op_type, KernelFn fn);
  bool Supports(const std::string& op_type) const;
  KernelFn Get(const std::string& op_type) const;
  std::vector<std::string> SupportedOps() const;

 private:
  KernelRegistry();
  std::unordered_map<std::string, KernelFn> kernels_;
};

void RegisterCoreKernels();

}  // namespace openhex
