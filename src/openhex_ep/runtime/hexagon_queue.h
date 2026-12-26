#pragma once
#include <cstdint>
#include <memory>
#include "openhex_ep/runtime/hexagon_device.h"
#include "openhex_ep/runtime/profiler.h"

namespace openhex {

// Submit/wait queue with reserved slice/cancel points for future cooperative preemption.
class HexagonQueue {
 public:
  explicit HexagonQueue(HexagonDevice& device);
  ~HexagonQueue() = default;

  bool Submit(int op_id, Profiler* profiler = nullptr);
  bool Wait(Profiler* profiler = nullptr);

 private:
  HexagonDevice& device_;
};

}  // namespace openhex
