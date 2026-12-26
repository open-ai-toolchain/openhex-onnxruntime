#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "openhex_htp_common.h"

namespace openhex {

struct HtpBuffer {
  void* host = nullptr;
  uint32_t fd = 0;
  uint64_t dsp_va = 0;
  size_t size = 0;
};

// Host side of OpenHex's direct FastRPC/HTP runtime (no QNN dependency).
class HtpSession {
 public:
  HtpSession() = default;
  ~HtpSession() { Close(); }

  bool Open(const std::string& lib_dir_hint = "");
  void Close();
  bool is_open() const { return open_; }
  uint64_t dsp_base() const { return dsp_base_; }
  const HtpBuffer& arena() const { return arena_; }

  // Reserve a sub-region of the single shared arena. The arena may grow and
  // move in host memory; callers use dsp_base() + offset at execution time.
  bool Reserve(size_t bytes, size_t* offset);
  void FreeArena();
  bool Execute(openhex_htp_desc_t* desc);
  bool SyncFull();

 private:
  bool AllocArena(size_t size);
  bool open_ = false;
  int domain_id_ = 3;
  uint64_t handle_ = 0;
  HtpBuffer arena_;
  size_t arena_used_ = 0;
  uint64_t dsp_base_ = 0;
};

}  // namespace openhex
