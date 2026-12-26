#pragma once
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace openhex {

struct PhaseTiming {
  std::string name;
  double ms;
};

class Profiler {
 public:
  using Clock = std::chrono::steady_clock;
  void BeginPhase(const std::string& name);
  void EndPhase(const std::string& name);
  double LastPhaseMs(const std::string& name) const;
  const std::vector<PhaseTiming>& Phases() const { return phases_; }
  void Clear() { phases_.clear(); }

 private:
  std::vector<PhaseTiming> phases_;
  std::vector<std::pair<std::string, Clock::time_point>> open_;
};

}  // namespace openhex
