// Direct FastRPC/HTP host driver for OpenHex (Android arm64, Hexagon SDK 6.7.0.0).
#include "openhex_ep/htp/htp_driver.h"

#if defined(OPENHEX_ENABLE_HTP) && defined(__ANDROID__)

#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <HAP_mem.h>
#include <remote.h>
#include <rpcmem.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "openhex_htp.h"

namespace openhex {

static constexpr const char* kHtpLibName = "libopenhex-htp-v73.so";
static constexpr const char* kHtpUri =
    "file:///libopenhex-htp-v73.so?openhex_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0";
static constexpr size_t kDescReserveBytes = 4096;

static bool SetDspSearchPath(int domain_id, const std::string& dir) {
  if (dir.empty()) return false;
  fastrpc_manage_dsp_lib_path p;
  std::memset(&p, 0, sizeof(p));
  p.effec_domain_id = domain_id;
  p.type = FASTRPC_SET_PATH;
  p.path = const_cast<char*>(dir.c_str());
  p.pathlen = static_cast<uint32_t>(dir.size() + 1);
  int err = remote_session_control(FASTRPC_MANAGE_DSP_LIBRARY_PATH, (void*)&p, sizeof(p));
  if (err != AEE_SUCCESS && domain_id != -1) {
    p.effec_domain_id = -1;
    err = remote_session_control(FASTRPC_MANAGE_DSP_LIBRARY_PATH, (void*)&p, sizeof(p));
  }
  return err == AEE_SUCCESS;
}

bool HtpSession::Open(const std::string& lib_dir_hint) {
  if (open_) return true;

  const char* dom_name = "cdsp";
  struct remote_rpc_effective_domain_id eff;
  std::memset(&eff, 0, sizeof(eff));
  eff.domain_name = const_cast<char*>(dom_name);
  eff.domain_name_len = static_cast<int>(std::strlen(dom_name));
  int se = remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, (void*)&eff, sizeof(eff));
  if (se == AEE_SUCCESS) domain_id_ = static_cast<int>(eff.effective_domain_id);
  if (domain_id_ <= 0) domain_id_ = 3;

  struct remote_rpc_control_unsigned_module u;
  std::memset(&u, 0, sizeof(u));
  u.domain = domain_id_;
  u.enable = 1;
  se = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void*)&u, sizeof(u));
  if (se != AEE_SUCCESS) {
    std::fprintf(stderr, "[openhex][htp] enable unsigned PD failed: 0x%x\n", se);
    return false;
  }

  std::vector<std::string> dirs;
  if (!lib_dir_hint.empty()) dirs.push_back(lib_dir_hint);
  if (const char* env = std::getenv("OPENHEX_HTP_LIB_DIR")) {
    if (*env) dirs.push_back(env);
  }
  dirs.push_back("/data/local/tmp/openhex/ort-openhex/htp");
  dirs.push_back("/data/local/tmp/openhex/htp");
  for (const auto& d : dirs) {
    if (SetDspSearchPath(domain_id_, d)) break;
  }

  int err = openhex_htp_open(kHtpUri, &handle_);
  if (err != AEE_SUCCESS) {
    std::fprintf(stderr, "[openhex][htp] open %s failed: 0x%x\n", kHtpUri, err);
    handle_ = 0;
    return false;
  }
  err = openhex_htp_start(handle_);
  if (err != AEE_SUCCESS) {
    std::fprintf(stderr, "[openhex][htp] start failed: 0x%x\n", err);
    openhex_htp_close(handle_);
    handle_ = 0;
    return false;
  }
  open_ = true;
  std::fprintf(stderr, "[openhex][htp] session opened (domain=%d, lib=%s)\n", domain_id_, kHtpLibName);
  return true;
}

void HtpSession::Close() {
  FreeArena();
  if (open_ && handle_) {
    openhex_htp_close(handle_);
  }
  handle_ = 0;
  open_ = false;
}

bool HtpSession::AllocArena(size_t size) {
  if (!open_ || size == 0) return false;
  void* host = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, static_cast<int>(size));
  if (!host) {
    std::fprintf(stderr, "[openhex][htp] rpcmem_alloc(%zu) failed\n", size);
    return false;
  }
  int fd = rpcmem_to_fd(host);
  if (fd < 0) {
    std::fprintf(stderr, "[openhex][htp] rpcmem_to_fd failed\n");
    rpcmem_free(host);
    return false;
  }
  int ferr = fastrpc_mmap(domain_id_, fd, host, 0, size, FASTRPC_MAP_FD_DELAYED);
  if (ferr != AEE_SUCCESS) {
    std::fprintf(stderr, "[openhex][htp] fastrpc_mmap failed: 0x%x\n", ferr);
    rpcmem_free(host);
    return false;
  }
  uint64 dsp_va = 0;
  int err = openhex_htp_mmap(handle_, static_cast<uint32_t>(fd), static_cast<uint64_t>(size), &dsp_va);
  if (err != AEE_SUCCESS || dsp_va == 0) {
    std::fprintf(stderr, "[openhex][htp] dsp mmap failed: 0x%x\n", err);
    fastrpc_munmap(domain_id_, fd, host, size);
    rpcmem_free(host);
    return false;
  }
  if (arena_.host && arena_used_ > 0) {
    std::memcpy(host, arena_.host, arena_used_);
  }
  HtpBuffer next;
  next.host = host;
  next.fd = static_cast<uint32_t>(fd);
  next.dsp_va = dsp_va;
  next.size = size;
  arena_ = next;
  dsp_base_ = dsp_va;
  return true;
}

void HtpSession::FreeArena() {
  if (!arena_.host) return;
  if (open_) {
    openhex_htp_munmap(handle_, arena_.dsp_va, arena_.size);
  }
  fastrpc_munmap(domain_id_, static_cast<int>(arena_.fd), arena_.host, arena_.size);
  rpcmem_free(arena_.host);
  arena_ = HtpBuffer{};
  arena_used_ = 0;
  dsp_base_ = 0;
}

bool HtpSession::Reserve(size_t bytes, size_t* offset) {
  if (!open_ || !offset) return false;
  if (arena_used_ < kDescReserveBytes) arena_used_ = kDescReserveBytes;
  size_t start = (arena_used_ + 255) & ~static_cast<size_t>(255);
  size_t required = start + bytes;
  if (required > arena_.size) {
    size_t cap = arena_.size ? arena_.size : (1u << 20);
    while (cap < required) cap *= 2;
    cap = (cap + 4095) & ~static_cast<size_t>(4095);
    if (!AllocArena(cap)) return false;
  }
  *offset = start;
  arena_used_ = required;
  return true;
}

bool HtpSession::SyncFull() {
  openhex_htp_desc_t d;
  std::memset(&d, 0, sizeof(d));
  d.op = OPENHEX_HTP_OP_CACHE_SYNC_FULL;
  return Execute(&d);
}

bool HtpSession::Execute(openhex_htp_desc_t* desc) {
  if (!open_ || !arena_.host || !desc) return false;
  std::memcpy(arena_.host, desc, sizeof(*desc));
  int err = openhex_htp_execute(handle_, arena_.dsp_va);
  if (err != AEE_SUCCESS) {
    std::fprintf(stderr, "[openhex][htp] execute op=%u failed: 0x%x\n", desc->op, err);
    return false;
  }
  return true;
}

}  // namespace openhex

#else

namespace openhex {

bool HtpSession::Open(const std::string&) { return false; }
void HtpSession::Close() {}
bool HtpSession::Reserve(size_t, size_t*) { return false; }
void HtpSession::FreeArena() {}
bool HtpSession::Execute(openhex_htp_desc_t*) { return false; }
bool HtpSession::SyncFull() { return false; }

}  // namespace openhex

#endif
