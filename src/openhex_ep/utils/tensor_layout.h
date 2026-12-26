#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace openhex {

enum class Layout { kNCHW, kNHWC, kLinear };

// Returns the physical layout chosen for a tensor of the given shape.
Layout ChooseLayout(const std::vector<int64_t>& shape);
std::string LayoutName(Layout layout);
std::vector<int64_t> ToNCHW(const std::vector<int64_t>& shape, Layout from);
std::vector<int64_t> ToNHWC(const std::vector<int64_t>& shape, Layout from);

}  // namespace openhex
