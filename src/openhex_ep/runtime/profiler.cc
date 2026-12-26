#include "openhex_ep/runtime/profiler.h"
#include <algorithm>

namespace openhex {

void Profiler::BeginPhase(const std::string& name) {
  open_.emplace_back(name, Clock::now());
}

void Profiler::EndPhase(const std::string& name) {
  for (auto it = open_.rbegin(); it != open_.rend(); ++it) {
    if (it->first == name) {
      double ms = std::chrono::duration<double, std::milli>(Clock::now() - it->second).count();
      phases_.push_back({name, ms});
      open_.erase(std::prev(it.base()));
      return;
    }
  }
}

double Profiler::LastPhaseMs(const std::string& name) const {
  for (auto it = phases_.rbegin(); it != phases_.rend(); ++it) {
    if (it->name == name) return it->ms;
  }
  return 0.0;
}

}  // namespace openhex
