#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace openhex {

// DMA-aligned host/HTP buffer wrapper. Real HTP mapping is filled in once SDK is present.
class HexagonBuffer {
 public:
  static constexpr size_t kAlignment = 128;
  explicit HexagonBuffer(size_t bytes);
  ~HexagonBuffer();

  HexagonBuffer(const HexagonBuffer&) = delete;
  HexagonBuffer& operator=(const HexagonBuffer&) = delete;

  uint8_t* Data() { return data_; }
  const uint8_t* Data() const { return data_; }
  size_t Size() const { return size_; }

 private:
  uint8_t* data_ = nullptr;
  size_t size_ = 0;
};

}  // namespace openhex
