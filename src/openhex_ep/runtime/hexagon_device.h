#pragma once
#include <string>

namespace openhex {

// Owns device discovery + HTP context init/teardown (direct Hexagon SDK, no QNN).
class HexagonDevice {
 public:
  HexagonDevice() = default;
  ~HexagonDevice();

  HexagonDevice(const HexagonDevice&) = delete;
  HexagonDevice& operator=(const HexagonDevice&) = delete;

  bool Initialize(const std::string& perf_profile = "balanced");
  void Release();
  bool IsInitialized() const { return initialized_; }
  const std::string& DeviceInfo() const { return device_info_; }

 private:
  bool initialized_ = false;
  std::string device_info_ = "uninitialized (stub)";
};

}  // namespace openhex
