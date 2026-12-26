#include "openhex_ep/runtime/hexagon_queue.h"
#include "openhex_ep/utils/logging.h"

namespace openhex {

HexagonQueue::HexagonQueue(HexagonDevice& device) : device_(device) {}

bool HexagonQueue::Submit(int op_id, Profiler* profiler) {
  // Future preemption check point (v0.2+):
  // #ifdef OPENHEX_ENABLE_ARBITER_HOOKS
  //   Arbiter::Get().MaybeYield(device_.Priority());
  // #endif
  if (profiler) {
    profiler->BeginPhase("compute");
    profiler->EndPhase("compute");
  }
  OPENHEX_LOG_INFO("HexagonQueue::Submit op_id=" + std::to_string(op_id) + " (stub)");
  return device_.IsInitialized();
}

bool HexagonQueue::Wait(Profiler* profiler) {
  (void)profiler;
  return device_.IsInitialized();
}

}  // namespace openhex
