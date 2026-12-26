#include "openhex_ep/runtime/hexagon_device.h"
#include <chrono>
#include "openhex_ep/runtime/profiler.h"
#include "openhex_ep/utils/logging.h"

namespace openhex {

HexagonDevice::~HexagonDevice() { Release(); }

bool HexagonDevice::Initialize(const std::string& perf_profile) {
  if (initialized_) return true;
  Profiler prof;
  prof.BeginPhase("init");

  // TODO(M1/T-007): discover HTP device (e.g. HTP0), create FastRPC/HTP context,
  // vote for perf profile, and align init parameters with ggml-hexagon/htp.
  device_info_ = "HTP stub (perf_profile=" + perf_profile + ")";
  OPENHEX_LOG_INFO("HexagonDevice::Initialize: " + device_info_);

  prof.EndPhase("init");
  OPENHEX_LOG_INFO("HexagonDevice init took " + std::to_string(prof.LastPhaseMs("init")) + " ms");
  initialized_ = true;
  return initialized_;
}

void HexagonDevice::Release() {
  if (!initialized_) return;
  // TODO(M1/T-007): release HTP context and FastRPC handles.
  initialized_ = false;
  device_info_ = "released (stub)";
}

}  // namespace openhex
