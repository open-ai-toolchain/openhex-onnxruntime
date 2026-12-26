#include "openhex_ep/utils/tensor_layout.h"

namespace openhex {

Layout ChooseLayout(const std::vector<int64_t>& shape) {
  // v0.1: 4D activation tensors prefer NHWC for HTP kernels; everything else linear.
  return shape.size() == 4 ? Layout::kNHWC : Layout::kLinear;
}

std::string LayoutName(Layout layout) {
  switch (layout) {
    case Layout::kNCHW:   return "NCHW";
    case Layout::kNHWC:   return "NHWC";
    case Layout::kLinear: return "Linear";
  }
  return "Unknown";
}

std::vector<int64_t> ToNCHW(const std::vector<int64_t>& shape, Layout from) {
  if (shape.size() != 4 || from == Layout::kNCHW) return shape;
  return {shape[0], shape[3], shape[1], shape[2]};
}

std::vector<int64_t> ToNHWC(const std::vector<int64_t>& shape, Layout from) {
  if (shape.size() != 4 || from == Layout::kNHWC) return shape;
  return {shape[0], shape[2], shape[3], shape[1]};
}

}  // namespace openhex
