#include "openhex_ep/runtime/hexagon_buffer.h"
#include <cstdlib>
#include <stdexcept>

namespace openhex {

HexagonBuffer::HexagonBuffer(size_t bytes) : size_(bytes) {
  if (bytes == 0) return;
  // Aligned allocation (C++17); FastRPC rpcmem / HTP shared memory replaces this in bring-up.
  data_ = static_cast<uint8_t*>(std::aligned_alloc(kAlignment,
      ((bytes + kAlignment - 1) / kAlignment) * kAlignment));
  if (!data_) throw std::bad_alloc();
}

HexagonBuffer::~HexagonBuffer() { std::free(data_); }

}  // namespace openhex
