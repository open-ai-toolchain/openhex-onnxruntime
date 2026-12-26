#pragma once
#include <cstdint>
#include <string>

namespace openhex {

// v0.1: parsed and logged only. Arbitration/preemption is a v0.2 design item.
struct SessionOptions {
  std::string priority = "normal";       // "high" | "normal" | "low"
  std::string perf_profile = "balanced"; // "sustained_high" | "balanced" | "low_power"
  int max_slice_ms = 0;                  // 0 = no slicing in v0.1
  std::string arbiter_endpoint;          // empty = disabled
};

}  // namespace openhex
