// OpenHex direct HTP FastRPC skeleton: scalar float32 ONNX kernels (no QNN dependency).
#include <AEEStdErr.h>
#include <HAP_compute_res.h>
#include <HAP_farf.h>
#include <HAP_mem.h>
#include <HAP_power.h>
#include <math.h>
#include <qurt_memory.h>
#include <remote.h>
#include <stdint.h>
#include <string.h>

#include "openhex_htp.h"
#include "openhex_htp_common.h"

// Reused HVX/HMX intrinsics from llama.cpp (ggml-hexagon/htp), MIT license.
#include "hvx-utils.h"
#include "hmx_f16_core.h"
#include "hmx_qdq_core.h"

// Single shared arena mapped on the DSP. The DSP maps it write-back cached for
// fast tensor/weight access; explicit cache maintenance at RPC boundaries keeps
// it coherent with the host's uncached rpcmem writes/reads.
static void *g_arena_va = NULL;
static size_t g_arena_size = 0;
static int g_need_full_sync = 0;
static int tail_r_from_inv(float inv, uint32_t *out);
static void tail_r_put(uint64_t key, uint32_t r);
static int tail_r_get(uint64_t key, uint32_t *r);
static uint8_t __attribute__((aligned(128))) g_qdq_nchw_tmp[900u * 1024u];
static inline const uint8_t *qdq_blk_pix_ptr(const uint8_t *base, uint32_t ncb,
                                              uint32_t cb, uint32_t p);
static inline void qdq_blk_store_pix4(uint8_t *base, uint32_t ncb, uint32_t cb,
                                      uint32_t p, uint32_t nvalid, HVX_Vector v);

static void arena_cache_sync(void) {
  if (!g_arena_va || !g_arena_size) return;
  qurt_mem_cache_clean((qurt_addr_t)g_arena_va, (qurt_size_t)g_arena_size,
                       QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
}

static inline void cache_invalidate(uint64_t va, uint64_t bytes) {
  if (!va || !bytes) return;
  qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)va, (qurt_size_t)bytes,
                       QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
}

static inline void cache_flush(uint64_t va, uint64_t bytes) {
  if (!va || !bytes) return;
  qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)va, (qurt_size_t)bytes,
                       QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
}


static inline void hvx_copy_bytes(void *dst, const void *src, size_t bytes) {
  uint8_t *d = (uint8_t *) dst;
  const uint8_t *s = (const uint8_t *) src;
  size_t i = 0;
  if ((((uintptr_t) d | (uintptr_t) s) & 127u) == 0) {
    for (; i + 128u <= bytes; i += 128u) {
      *((HVX_Vector *) (d + i)) = *((const HVX_Vector *) (s + i));
    }
  } else {
    for (; i + 128u <= bytes; i += 128u) {
      hvx_vmemu(d + i) = hvx_vmemu(s + i);
    }
  }
  if (i < bytes) memcpy(d + i, s + i, bytes - i);
}

typedef struct {
  uint8_t *dst;
  const uint8_t *src;
  size_t bytes;
} QdqCopyCtx;

static void qdq_copy_par_worker(unsigned int nth, unsigned int wi, void *data) {
  QdqCopyCtx *c = (QdqCopyCtx *) data;
  const size_t chunk = (c->bytes / nth) & ~(size_t) 127u;
  const size_t start = (wi == nth - 1u) ? (size_t) wi * chunk : (size_t) wi * chunk;
  const size_t end = (wi == nth - 1u) ? c->bytes : start + chunk;
  if (end > start) hvx_copy_bytes(c->dst + start, c->src + start, end - start);
  asm volatile("syncht" ::: "memory");
}

static inline void copy_bytes_to_vtcm(void *dst, const void *src, size_t bytes) {
  if (bytes >= 65536u) {
    QdqCopyCtx c;
    c.dst = (uint8_t *) dst;
    c.src = (const uint8_t *) src;
    c.bytes = bytes;
    openhex_parallel_run(qdq_copy_par_worker, &c, 4u);
    asm volatile("syncht" ::: "memory");
  } else {
    hvx_copy_bytes(dst, src, bytes);
  }
}

// ---- VTCM + HMX (for HMX kernels) ----
static uint8_t *g_vtcm_base = NULL;
static uint8_t *g_tail_vtcm = NULL;
static unsigned int g_vtcm_size = 0;
static unsigned int g_crm_ctx = 0;
static int g_hmx_locked = 0;

// Persistent VTCM weight-tile cache for repeated inferences. Weights are
// allocated downward from the top of VTCM in 2KB-aligned blocks; ops that hit
// the cache use all remaining VTCM below the cache for scratch. If a miss
// cannot be cached safely, the whole cache is dropped so the op can use the
// full VTCM for scratch (safe fallback for large models).
#define WCACHE_MAX_ENTRIES 128
#define WCACHE_BUDGET (6u * 1024u * 1024u)
struct WCacheEntry { uint64_t key; uint32_t off; uint32_t bytes; };
static struct WCacheEntry g_wcache[WCACHE_MAX_ENTRIES];
static int g_wcache_n = 0;
static size_t g_wcache_used = 0;

static void wcache_clear(void) { g_wcache_n = 0; g_wcache_used = 0; }
static void wcache_evict_to(size_t max_used) {
  while (g_wcache_n > 0 && g_wcache_used > max_used) {
    --g_wcache_n;
    const size_t b = (g_wcache[g_wcache_n].bytes + 2047u) & ~(size_t)2047u;
    g_wcache_used = (g_wcache_used > b) ? (g_wcache_used - b) : 0;
  }
}
static size_t wcache_used_bytes(void) { return g_wcache_used; }

static uint8_t *wcache_acquire(uint64_t key, size_t bytes, size_t min_scratch) {
  if (!g_vtcm_base || bytes == 0) return NULL;
  const size_t need = (bytes + 2047u) & ~(size_t) 2047u;
  for (int i = 0; i < g_wcache_n; ++i) {
    if (g_wcache[i].key == key && g_wcache[i].bytes == (uint32_t) bytes) {
      if (min_scratch + g_wcache_used <= g_vtcm_size) {
        return g_vtcm_base + g_wcache[i].off;
      }
      return NULL;
    }
  }
  const size_t new_used = g_wcache_used + need;
  const size_t scratch_guard = 3200u * 1024u;
  const size_t cap = (g_vtcm_size > scratch_guard)
                         ? (g_vtcm_size - scratch_guard)
                         : (g_vtcm_size / 2u);
  const size_t budget = (cap < WCACHE_BUDGET) ? cap : WCACHE_BUDGET;
  if (new_used <= budget && min_scratch + new_used <= g_vtcm_size &&
      g_wcache_n < WCACHE_MAX_ENTRIES) {
    const uint32_t off = (uint32_t) (g_vtcm_size - new_used);
    copy_bytes_to_vtcm(g_vtcm_base + off, (const void *) (uintptr_t) key, bytes);
    asm volatile("syncht" ::: "memory");
    g_wcache[g_wcache_n].key = key;
    g_wcache[g_wcache_n].off = off;
    g_wcache[g_wcache_n].bytes = (uint32_t) bytes;
    g_wcache_n++;
    g_wcache_used = new_used;
    return g_vtcm_base + off;
  }
  return NULL;
}


static void openhex_dw_meta_reset(void);

static int openhex_vtcm_init(void) {
  if (g_vtcm_base) return 0;
  unsigned int total = 8 * 1024 * 1024;
  unsigned int avail = 0;
  compute_res_vtcm_page_t tl, al;
  if (HAP_compute_res_query_VTCM(0, &total, &tl, &avail, &al) != 0 || avail == 0) return -1;
  compute_res_attr_t attr;
  HAP_compute_res_attr_init(&attr);
  HAP_compute_res_attr_set_serialize(&attr, 0);
  // Non-cached acquire maps VTCM into this PD immediately (cached mode would
  // require HAP_compute_res_acquire_cached() before any access).
  HAP_compute_res_attr_set_cache_mode(&attr, 0);
  HAP_compute_res_attr_set_vtcm_param_v2(&attr, avail, avail, avail);
  HAP_compute_res_attr_set_hmx_param(&attr, 1);
  g_crm_ctx = HAP_compute_res_acquire(&attr, 1000000);
  if (!g_crm_ctx) return -1;
  void *vp = NULL;
  unsigned int vs = 0;
  if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vp, &vs) != 0 || vs < 4096) {
    HAP_compute_res_release(g_crm_ctx);
    g_crm_ctx = 0;
    return -1;
  }
  g_vtcm_base = (uint8_t *) vp;
  g_vtcm_size = vs;
  return 0;
}

// Returns 0 on success and sets *use_lock2 to 1 (legacy lock2) or 2 (lock3).
static int openhex_hmx_lock(compute_res_hmx_mutex_t *m, int *use_lock2) {
  if (!g_crm_ctx) return -1;
  memset(m, 0, sizeof(*m));
  if (g_hmx_locked) {
    *use_lock2 = 0;
    return 0;
  }
  // v73 (SM8550) does not support autonomous preemption: lock3 returns
  // HAP_COMPUTE_RES_NOT_SUPPORTED; use the context-based lock2 instead.
  if (HAP_compute_res_hmx_lock2(g_crm_ctx, HAP_COMPUTE_RES_HMX_NON_SHARED) == 0) {
    *use_lock2 = 1;
    return 0;
  }
  if (HAP_compute_res_hmx_lock3(g_crm_ctx, HAP_COMPUTE_RES_HMX_NON_SHARED, m, 1000000) == 0) {
    if (m->lock && m->mutex) m->lock(m->mutex);
    *use_lock2 = 2;
    return 0;
  }
  return -1;
}

static void openhex_hmx_unlock(compute_res_hmx_mutex_t *m, int use_lock2) {
  if (use_lock2 == 1) {
    HAP_compute_res_hmx_unlock2(g_crm_ctx, HAP_COMPUTE_RES_HMX_NON_SHARED);
    return;
  }
  if (use_lock2 == 2) {
    if (m->unlock && m->mutex) m->unlock(m->mutex);
    HAP_compute_res_hmx_unlock3(g_crm_ctx, HAP_COMPUTE_RES_HMX_NON_SHARED, m);
  }
}

AEEResult openhex_htp_open(const char *uri, remote_handle64 *handle) {
  (void)uri;
  if (!handle) return AEE_EBADPARM;
  *handle = 0;
  return AEE_SUCCESS;
}

AEEResult openhex_htp_close(remote_handle64 handle) {
  (void)handle;
  return AEE_SUCCESS;
}

static int g_power_ctx = 0;

// Power on HVX + HMX and put this FastRPC PD in the compute client class
// (same sequence as llama.cpp ggml-hexagon main.c; required before HMX runs).
static int openhex_power_init(void) {
  HAP_power_request_t req;
  memset(&req, 0, sizeof(req));
  req.type = HAP_power_set_apptype;
  req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
  if (HAP_power_set((void *) &g_power_ctx, &req) != AEE_SUCCESS) return -1;

  // Pin bus/core to the max voltage corner and disable DCVS while the
  // session is active (same idea as llama.cpp's BURST power profile). Without
  // this the COMPUTE_CLIENT_CLASS default lets the HTP clock drop, making even
  // scalar FP32 nodes ~2-4x slower than the v0.1 (no apptype) baseline.
  memset(&req, 0, sizeof(req));
  req.type = HAP_power_set_DCVS_v3;
  req.dcvs_v3.set_dcvs_enable = TRUE;
  req.dcvs_v3.dcvs_enable = FALSE;
  req.dcvs_v3.set_bus_params = TRUE;
  req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
  req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
  req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
  req.dcvs_v3.set_core_params = TRUE;
  req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
  req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
  req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
  req.dcvs_v3.set_sleep_disable = TRUE;
  req.dcvs_v3.sleep_disable = TRUE;
  HAP_power_set((void *) &g_power_ctx, &req);

  memset(&req, 0, sizeof(req));
  req.type = HAP_power_set_HVX;
  req.hvx.power_up = TRUE;
  if (HAP_power_set((void *) &g_power_ctx, &req) != AEE_SUCCESS) return -2;

  memset(&req, 0, sizeof(req));
  req.type = HAP_power_set_HMX;
  req.hmx.power_up = TRUE;
  if (HAP_power_set((void *) &g_power_ctx, &req) != AEE_SUCCESS) return -3;
  return 0;
}

AEEResult openhex_htp_start(remote_handle64 handle) {
  (void)handle;
  int prc = openhex_power_init();
  if (prc != 0) return (AEEResult) (AEE_EFAILED + (prc << 16));
  if (openhex_vtcm_init() != 0) return AEE_EFAILED;
  openhex_dw_meta_reset();
  return AEE_SUCCESS;
}

AEEResult openhex_htp_mmap(remote_handle64 handle, uint32_t fd, uint64_t size, uint64_t *dsp_va) {
  (void)handle;
  if (!dsp_va || size == 0) return AEE_EBADPARM;
  // Write-back cached mapping for fast HTP tensor/weight access.
  void *va = HAP_mmap(NULL, (int)size, HAP_PROT_READ | HAP_PROT_WRITE | HAP_MEM_CACHE_WRITEBACK,
                      0, (int)fd, 0);
  if (va == NULL || va == (void *)-1) {
    *dsp_va = 0;
    return AEE_EFAILED;
  }
  g_arena_va = va;
  g_arena_size = (size_t)size;
  g_need_full_sync = 1;
  *dsp_va = (uint64_t)(uintptr_t)va;
  return AEE_SUCCESS;
}

AEEResult openhex_htp_munmap(remote_handle64 handle, uint64_t dsp_va, uint64_t size) {
  (void)handle;
  if ((void *)(uintptr_t)dsp_va == g_arena_va) {
    g_arena_va = NULL;
    g_arena_size = 0;
  }
  if (dsp_va && size) HAP_munmap((void *)(uintptr_t)dsp_va, (int)size);
  return AEE_SUCCESS;
}

static inline const float *fptr(uint64_t p) { return (const float *)(uintptr_t)p; }
static inline float *fptr_mut(uint64_t p) { return (float *)(uintptr_t)p; }
static inline void desc_clamp(const openhex_htp_desc_t *d, float *lo, float *hi) {
  if (d->attrs[10] == 1) { *lo = d->fattr[2]; *hi = d->fattr[3]; }
  else { *lo = -3.402823466e38f; *hi = 3.402823466e38f; }
}

static inline int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

static void op_copy(const openhex_htp_desc_t *d) {
  int64_t n = d->odims[0] * d->odims[1] * d->odims[2] * d->odims[3];
  const float *in = fptr(d->ptr[0]);
  float *out = fptr_mut(d->ptr[1]);
  hvx_copy_bytes(out, in, (size_t) n * sizeof(float));
}

static inline float bin_apply(int kind, float x, float y) {
  if (kind == 0) return x + y;
  if (kind == 1) return x - y;
  if (kind == 2) return x * y;
  return x / y;
}

static int64_t prod4(const int64_t *d) { return d[0] * d[1] * d[2] * d[3]; }


static inline void hvx_apply_scalar_f32(float *restrict dst, const float *restrict src,
                                        float s, int kind, int64_t n,
                                        bool clamp, float clo, float chi) {
  const HVX_Vector vlo = hvx_vec_splat_f32(clo);
  const HVX_Vector vhi = hvx_vec_splat_f32(chi);
  const HVX_Vector vs = hvx_vec_splat_f32(s);
  HVX_Vector vinv = Q6_V_vzero();
  if (kind == 3) vinv = hvx_vec_inverse_f32(vs);
  int64_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const HVX_Vector x = hvx_vmemu(src + i);
    HVX_Vector y;
    if (kind == 0) y = hvx_vec_add_f32_f32(x, vs);
    else if (kind == 1) y = hvx_vec_sub_f32_f32(x, vs);
    else if (kind == 2) y = hvx_vec_mul_f32_f32(x, vs);
    else y = hvx_vec_mul_f32_f32(x, vinv);
    if (clamp) y = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, y));
    hvx_vmemu(dst + i) = y;
  }
  if (i < n) {
    const uint32_t rem = (uint32_t) (n - i);
    const HVX_Vector x = hvx_vmemu(src + i);
    HVX_Vector y;
    if (kind == 0) y = hvx_vec_add_f32_f32(x, vs);
    else if (kind == 1) y = hvx_vec_sub_f32_f32(x, vs);
    else if (kind == 2) y = hvx_vec_mul_f32_f32(x, vs);
    else y = hvx_vec_mul_f32_f32(x, vinv);
    if (clamp) y = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, y));
    hvx_vec_store_u(dst + i, rem * 4u, y);
  }
}

static inline void hvx_scalar_apply_f32(float *restrict dst, float s,
                                        const float *restrict src, int kind, int64_t n,
                                        bool clamp, float clo, float chi) {
  const HVX_Vector vlo = hvx_vec_splat_f32(clo);
  const HVX_Vector vhi = hvx_vec_splat_f32(chi);
  const HVX_Vector vs = hvx_vec_splat_f32(s);
  int64_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const HVX_Vector x = hvx_vmemu(src + i);
    HVX_Vector y;
    if (kind == 0) y = hvx_vec_add_f32_f32(vs, x);
    else if (kind == 1) y = hvx_vec_sub_f32_f32(vs, x);
    else if (kind == 2) y = hvx_vec_mul_f32_f32(vs, x);
    else y = hvx_vec_mul_f32_f32(vs, hvx_vec_inverse_f32(x));
    if (clamp) y = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, y));
    hvx_vmemu(dst + i) = y;
  }
  if (i < n) {
    const uint32_t rem = (uint32_t) (n - i);
    const HVX_Vector x = hvx_vmemu(src + i);
    HVX_Vector y;
    if (kind == 0) y = hvx_vec_add_f32_f32(vs, x);
    else if (kind == 1) y = hvx_vec_sub_f32_f32(vs, x);
    else if (kind == 2) y = hvx_vec_mul_f32_f32(vs, x);
    else y = hvx_vec_mul_f32_f32(vs, hvx_vec_inverse_f32(x));
    if (clamp) y = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, y));
    hvx_vec_store_u(dst + i, rem * 4u, y);
  }
}

static void op_binary(const openhex_htp_desc_t *d, int kind) {
  const int64_t *od = d->odims;
  const int64_t *ad = d->idims;
  const int64_t *bd = d->kdims;
  int64_t n = prod4(od);
  const float *restrict a = fptr(d->ptr[0]);
  const float *restrict b = fptr(d->ptr[1]);
  float *restrict out = fptr_mut(d->ptr[2]);

  int a_same = (ad[0] == od[0] && ad[1] == od[1] && ad[2] == od[2] && ad[3] == od[3]);
  int b_same = (bd[0] == od[0] && bd[1] == od[1] && bd[2] == od[2] && bd[3] == od[3]);

  const bool clamp = (d->attrs[10] == 1);
  const float clo = d->fattr[2], chi = d->fattr[3];
  const HVX_Vector vlo = hvx_vec_splat_f32(clo);
  const HVX_Vector vhi = hvx_vec_splat_f32(chi);
  if ((d->attrs[9] == 1 || d->attrs[9] == 2) && a_same && b_same) {
    const bool dual = (d->attrs[9] == 2);
    const float *sc = fptr(d->ptr[4]);
    const float *sh = d->ptr[5] ? fptr(d->ptr[5]) : NULL;
    float *ep_out = (dual && d->ptr[6]) ? fptr_mut(d->ptr[6]) : out;
    const int64_t C = od[1], S = od[2] * od[3];
    const int64_t total = prod4(od);
    if (S < 32) {
      for (int64_t nn = 0; nn < od[0]; ++nn) {
        for (int64_t c = 0; c < C; ++c) {
          const int64_t off = (nn * C + c) * S;
          for (int64_t i = 0; i < S; ++i) {
            float z = bin_apply(kind, a[off + i], b[off + i]);
            if (dual) out[off + i] = z;
            z = z * sc[c] + (sh ? sh[c] : 0.0f);
            if (clamp) { if (z < clo) z = clo; if (z > chi) z = chi; }
            ep_out[off + i] = z;
          }
        }
      }
      return;
    }
    int64_t i = 0, pos = 0, c = 0, cached_c = -1;
    HVX_Vector vs = Q6_V_vzero(), vb = Q6_V_vzero();
    while (i + 32 <= total) {
      if (pos + 128 <= S) {
        if (c != cached_c) {
          cached_c = c;
          vs = hvx_vec_splat_f32(sc[c]);
          vb = hvx_vec_splat_f32(sh ? sh[c] : 0.0f);
        }
        HVX_Vector x[4], y[4], z[4];
        for (int u = 0; u < 4; ++u) {
          x[u] = *((const HVX_Vector *) (a + i + u * 32));
          y[u] = *((const HVX_Vector *) (b + i + u * 32));
          if (kind == 0) z[u] = hvx_vec_add_f32_f32(x[u], y[u]);
          else if (kind == 1) z[u] = hvx_vec_sub_f32_f32(x[u], y[u]);
          else if (kind == 2) z[u] = hvx_vec_mul_f32_f32(x[u], y[u]);
          else z[u] = hvx_vec_mul_f32_f32(x[u], hvx_vec_inverse_f32(y[u]));
        }
        if (dual) {
          for (int u = 0; u < 4; ++u) *((HVX_Vector *) (out + i + u * 32)) = z[u];
        }
        for (int u = 0; u < 4; ++u) {
          z[u] = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(z[u], vs), vb);
          if (clamp) z[u] = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, z[u]));
          *((HVX_Vector *) (ep_out + i + u * 32)) = z[u];
        }
        i += 128;
        pos += 128;
        if (pos == S) {
          pos = 0;
          if (++c == C) c = 0;
        }
      } else if (pos + 32 <= S) {
        if (c != cached_c) {
          cached_c = c;
          vs = hvx_vec_splat_f32(sc[c]);
          vb = hvx_vec_splat_f32(sh ? sh[c] : 0.0f);
        }
        const HVX_Vector x = *((const HVX_Vector *) (a + i));
        const HVX_Vector y = *((const HVX_Vector *) (b + i));
        HVX_Vector z;
        if (kind == 0) z = hvx_vec_add_f32_f32(x, y);
        else if (kind == 1) z = hvx_vec_sub_f32_f32(x, y);
        else if (kind == 2) z = hvx_vec_mul_f32_f32(x, y);
        else z = hvx_vec_mul_f32_f32(x, hvx_vec_inverse_f32(y));
        if (dual) *((HVX_Vector *) (out + i)) = z;
        z = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(z, vs), vb);
        if (clamp) z = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, z));
        *((HVX_Vector *) (ep_out + i)) = z;
        i += 32;
        pos += 32;
        if (pos == S) {
          pos = 0;
          if (++c == C) c = 0;
        }
      } else {
        const int64_t k = S - pos;
        const int64_t c1 = (c + 1 == C) ? 0 : (c + 1);
        const float sc0 = sc[c], sc1 = sc[c1];
        const float sh0 = sh ? sh[c] : 0.0f, sh1 = sh ? sh[c1] : 0.0f;
        const uint32_t rt = (uint32_t) (128 - 4 * k);
        const HVX_Vector vsm = Q6_V_valign_VVR(hvx_vec_splat_f32(sc1),
                                               hvx_vec_splat_f32(sc0), rt);
        const HVX_Vector vbm = Q6_V_valign_VVR(hvx_vec_splat_f32(sh1),
                                               hvx_vec_splat_f32(sh0), rt);
        const HVX_Vector x = *((const HVX_Vector *) (a + i));
        const HVX_Vector y = *((const HVX_Vector *) (b + i));
        HVX_Vector z;
        if (kind == 0) z = hvx_vec_add_f32_f32(x, y);
        else if (kind == 1) z = hvx_vec_sub_f32_f32(x, y);
        else if (kind == 2) z = hvx_vec_mul_f32_f32(x, y);
        else z = hvx_vec_mul_f32_f32(x, hvx_vec_inverse_f32(y));
        if (dual) *((HVX_Vector *) (out + i)) = z;
        z = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(z, vsm), vbm);
        if (clamp) z = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, z));
        *((HVX_Vector *) (ep_out + i)) = z;
        i += 32;
        c = c1;
        pos = 32 - k;
        cached_c = -1;
      }
    }
    while (i < total) {
      const float scv = sc[c];
      const float shv = sh ? sh[c] : 0.0f;
      float z = bin_apply(kind, a[i], b[i]);
      if (dual) out[i] = z;
      z = z * scv + shv;
      if (clamp) { if (z < clo) z = clo; if (z > chi) z = chi; }
      ep_out[i] = z;
      ++i;
      if (++pos == S) {
        pos = 0;
        if (++c == C) c = 0;
      }
    }
    return;
  }
  if (a_same && b_same) {
    if (!clamp) {
      // Explicit HVX vectorized elementwise (llama.cpp hvx-arith helpers).
      const uint32_t n32 = (uint32_t) n;
      if (kind == 0)      hvx_add_f32((uint8_t *) out, (const uint8_t *) a, (const uint8_t *) b, n32);
      else if (kind == 1) hvx_sub_f32((uint8_t *) out, (const uint8_t *) a, (const uint8_t *) b, n32);
      else if (kind == 2) hvx_mul_f32((uint8_t *) out, (const uint8_t *) a, (const uint8_t *) b, n32);
      else                hvx_div_f32((uint8_t *) out, (const uint8_t *) a, (const uint8_t *) b, n32);
      return;
    }
    int64_t i = 0;
    const bool aligned = ((((uintptr_t) a | (uintptr_t) b | (uintptr_t) out) & 127u) == 0);
    for (; i + 32 <= n; i += 32) {
      const HVX_Vector x = aligned ? *((const HVX_Vector *) (a + i)) : hvx_vmemu(a + i);
      const HVX_Vector y = aligned ? *((const HVX_Vector *) (b + i)) : hvx_vmemu(b + i);
      HVX_Vector z;
      if (kind == 0) z = hvx_vec_add_f32_f32(x, y);
      else if (kind == 1) z = hvx_vec_sub_f32_f32(x, y);
      else if (kind == 2) z = hvx_vec_mul_f32_f32(x, y);
      else z = hvx_vec_mul_f32_f32(x, hvx_vec_inverse_f32(y));
      z = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, z));
      if (aligned) *((HVX_Vector *) (out + i)) = z;
      else hvx_vmemu(out + i) = z;
    }
    if (i < n) {
      const uint32_t rem = (uint32_t) (n - i);
      const HVX_Vector x = hvx_vmemu(a + i), y = hvx_vmemu(b + i);
      HVX_Vector z;
      if (kind == 0) z = hvx_vec_add_f32_f32(x, y);
      else if (kind == 1) z = hvx_vec_sub_f32_f32(x, y);
      else if (kind == 2) z = hvx_vec_mul_f32_f32(x, y);
      else z = hvx_vec_mul_f32_f32(x, hvx_vec_inverse_f32(y));
      hvx_vec_store_u(out + i, rem * 4u, Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, z)));
    }
    return;
  }

  // Scalar broadcast (e.g. Preprocessor sub/mul) and NCHW channel broadcast.
  const int b_scalar = (bd[0] == 1 && bd[1] == 1 && bd[2] == 1 && bd[3] == 1);
  const int a_scalar = (ad[0] == 1 && ad[1] == 1 && ad[2] == 1 && ad[3] == 1);
  if (a_same && b_scalar) {
    hvx_apply_scalar_f32(out, a, b[0], kind, n, clamp, clo, chi);
    return;
  }
  if (b_same && a_scalar) {
    hvx_scalar_apply_f32(out, a[0], b, kind, n, clamp, clo, chi);
    return;
  }
  int b_chan = (bd[0] == 1 && bd[1] == od[1] && bd[2] == 1 && bd[3] == 1);
  int a_chan = (ad[0] == 1 && ad[1] == od[1] && ad[2] == 1 && ad[3] == 1);
  if (a_same && b_chan) {
    int64_t S = od[2] * od[3];
    for (int64_t nc = 0; nc < od[0] * od[1]; ++nc) {
      hvx_apply_scalar_f32(out + nc * S, a + nc * S, b[nc % od[1]], kind, S, clamp, clo, chi);
    }
    return;
  }
  if (b_same && a_chan) {
    int64_t S = od[2] * od[3];
    for (int64_t nc = 0; nc < od[0] * od[1]; ++nc) {
      hvx_scalar_apply_f32(out + nc * S, a[nc % od[1]], b + nc * S, kind, S, clamp, clo, chi);
    }
    return;
  }

  int64_t os[4] = {od[1] * od[2] * od[3], od[2] * od[3], od[3], 1};
  int64_t as[4] = {ad[1] * ad[2] * ad[3], ad[2] * ad[3], ad[3], 1};
  int64_t bs[4] = {bd[1] * bd[2] * bd[3], bd[2] * bd[3], bd[3], 1};
  for (int64_t i = 0; i < n; ++i) {
    int64_t rem = i;
    int64_t c0 = rem / os[0]; rem %= os[0];
    int64_t c1 = rem / os[1]; rem %= os[1];
    int64_t c2 = rem / os[2]; rem %= os[2];
    int64_t c3 = rem;
    int64_t ai = (ad[0] == 1 ? 0 : c0) * as[0] + (ad[1] == 1 ? 0 : c1) * as[1] +
                 (ad[2] == 1 ? 0 : c2) * as[2] + (ad[3] == 1 ? 0 : c3) * as[3];
    int64_t bi = (bd[0] == 1 ? 0 : c0) * bs[0] + (bd[1] == 1 ? 0 : c1) * bs[1] +
                 (bd[2] == 1 ? 0 : c2) * bs[2] + (bd[3] == 1 ? 0 : c3) * bs[3];
    float rv = bin_apply(kind, a[ai], b[bi]);
    if (clamp) { if (rv < clo) rv = clo; if (rv > chi) rv = chi; }
    out[i] = rv;
  }
}

static void op_unary(const openhex_htp_desc_t *d, int kind) {
  int64_t n = d->odims[0] * d->odims[1] * d->odims[2] * d->odims[3];
  const float *in = fptr(d->ptr[0]);
  float *out = fptr_mut(d->ptr[1]);
  if (kind == 0) {
    hvx_max_scalar_f32((uint8_t *) out, (const uint8_t *) in, 0.0f, (int) n);
  } else if (kind == 1) {
    float lo = d->fattr[0], hi = d->fattr[1];
    hvx_clamp_scalar_f32((uint8_t *) out, (const uint8_t *) in, lo, hi, (int) n);
  } else if (kind == 2) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
      const HVX_Vector x = hvx_vmemu(in + i);
      hvx_vmemu(out + i) = hvx_vec_sigmoid_f32(x);
    }
    if (i < n) {
      const uint32_t rem = (uint32_t) (n - i);
      hvx_vec_store_u(out + i, rem * 4u, hvx_vec_sigmoid_f32(hvx_vmemu(in + i)));
    }
  } else if (kind == 3) {
    for (int64_t i = 0; i < n; ++i) {
      float e = expf(2.0f * in[i]);
      out[i] = (e - 1.0f) / (e + 1.0f);
    }
  }
}

typedef struct {
  const float *in; float *out; int64_t n; float maxv;
  double psum[4];
} QdqSoftArgs;

static void qdq_soft_exp_worker(unsigned int nth, unsigned int wi, void *data) {
  QdqSoftArgs *a = (QdqSoftArgs *) data;
  const int64_t i0 = (a->n * wi) / nth;
  const int64_t i1 = (a->n * (wi + 1u)) / nth;
  float s = 0.0f;
  for (int64_t i = i0; i < i1; ++i) {
    const float e = expf(a->in[i] - a->maxv);
    a->out[i] = e;
    s += e;
  }
  a->psum[wi & 3u] = (double) s;
  asm volatile("syncht" ::: "memory");
}

static void qdq_soft_div_worker(unsigned int nth, unsigned int wi, void *data) {
  QdqSoftArgs *a = (QdqSoftArgs *) data;
  const int64_t i0 = (a->n * wi) / nth;
  const int64_t i1 = (a->n * (wi + 1u)) / nth;
  const float inv = (float) a->psum[0];
  for (int64_t i = i0; i < i1; ++i) a->out[i] *= inv;
  asm volatile("syncht" ::: "memory");
}

static void op_softmax(const openhex_htp_desc_t *d) {
  const int64_t *dim = d->odims;
  int64_t axis = (d->attrs[0] >= 0 && d->attrs[0] < 4) ? d->attrs[0] : 3;
  int64_t outer = 1, inner = 1;
  for (int i = 0; i < axis; ++i) outer *= dim[i];
  for (int i = (int)axis + 1; i < 4; ++i) inner *= dim[i];
  int64_t axis_n = dim[axis];
  const float *in = fptr(d->ptr[0]);
  float *out = fptr_mut(d->ptr[1]);
  if (outer == 1 && inner == 1 && axis_n >= 128) {
    QdqSoftArgs a;
    a.in = in; a.out = out; a.n = axis_n;
    float mx = in[0];
    for (int64_t i = 1; i < axis_n; ++i) if (in[i] > mx) mx = in[i];
    a.maxv = mx;
    openhex_parallel_run(qdq_soft_exp_worker, &a, 4u);
    double sum = a.psum[0] + a.psum[1] + a.psum[2] + a.psum[3];
    a.psum[0] = 1.0 / sum;
    openhex_parallel_run(qdq_soft_div_worker, &a, 4u);
    asm volatile("syncht" ::: "memory");
    return;
  }
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t j = 0; j < inner; ++j) {
      float mx = -1e30f;
      for (int64_t a = 0; a < axis_n; ++a) {
        float v = in[(o * axis_n + a) * inner + j];
        if (v > mx) mx = v;
      }
      float sum = 0.0f;
      for (int64_t a = 0; a < axis_n; ++a) {
        int64_t idx = (o * axis_n + a) * inner + j;
        float e = expf(in[idx] - mx);
        out[idx] = e;
        sum += e;
      }
      for (int64_t a = 0; a < axis_n; ++a) {
        int64_t idx = (o * axis_n + a) * inner + j;
        out[idx] /= sum;
      }
    }
  }
}

// HVX FP32 depthwise 3x3/5x5 conv (stride 1 or 2, dilation 1, batch 1).
// A zero-padded copy of the channel plane is built once per channel in VTCM;
// the inner loop is then pure HVX loads + qf32 MACs over 32 output columns.
#define DW_PAD_OFF 64u
static inline HVX_Vector dw_load(const float *p, uint32_t sw) {
  if (sw == 1) return hvx_vmemu(p);
  const HVX_Vector lo = hvx_vmemu(p);
  const HVX_Vector hi = hvx_vmemu(p + 32);
  return Q6_V_lo_W(Q6_W_vdeal_VVR(hi, lo, -4));
}

static inline HVX_Vector dw_mpy_add3(HVX_Vector acc,
                                     HVX_Vector x0, HVX_Vector w0,
                                     HVX_Vector x1, HVX_Vector w1,
                                     HVX_Vector x2, HVX_Vector w2) {
  const HVX_Vector p01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, w0),
                                                  Q6_Vqf32_vmpy_VsfVsf(x1, w1));
  const HVX_Vector p2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(x2, w2));
  return Q6_Vqf32_vadd_Vqf32Vqf32(p01, p2);
}

static int op_depthwise_conv_hvx(const openhex_htp_desc_t *d) {
  const int64_t N = d->idims[0], Cin = d->idims[1], H = d->idims[2], W = d->idims[3];
  const int64_t Cout = d->kdims[0], KH = d->kdims[2], KW = d->kdims[3];
  const int64_t OH = d->odims[2], OW = d->odims[3];
  const int64_t groups = d->attrs[0];
  const uint32_t sh = (uint32_t) d->attrs[1], sw = (uint32_t) d->attrs[2];
  const uint32_t pt = (uint32_t) d->attrs[3], pl = (uint32_t) d->attrs[4];
  const uint32_t pb = (uint32_t) d->attrs[5];
  const uint32_t dh = (uint32_t) d->attrs[7], dw = (uint32_t) d->attrs[8];
  if (N != 1 || groups != Cin || Cout != Cin || Cin <= 0 || !g_vtcm_base) return 0;
  if ((sh != 1 && sh != 2) || (sw != 1 && sw != 2)) return 0;
  if (dh != 1 || dw != 1) return 0;
  if (KH < 1 || KW < 1 || KH * KW > 16) return 0;
  if (W <= 0 || OW <= 0 || OH <= 0) return 0;
  const uint32_t Hpad = (uint32_t) (H + pt + pb);
  const uint32_t owpad = ((uint32_t) OW + 31u) & ~31u;
  int64_t need = (int64_t) DW_PAD_OFF + W;
  int64_t need2 = (int64_t) DW_PAD_OFF + (int64_t) ((owpad - 1u) * sw) - (int64_t) pl +
                  (KW - 1) + (sw == 2u ? 64 : 32) + 1;
  if (need2 > need) need = need2;
  if (need < 0) need = 0;
  const uint32_t row_stride = (uint32_t) (((uint64_t) need + 31u) & ~(uint64_t) 31u);
  const size_t plane_floats = (size_t) Hpad * row_stride;
  if (plane_floats * sizeof(float) > g_vtcm_size) return 0;

  float *plane = (float *) g_vtcm_base;
  const float *x = fptr(d->ptr[0]);
  const float *wt = fptr(d->ptr[1]);
  const float *bias = d->ptr[2] ? fptr(d->ptr[2]) : NULL;
  float *out = fptr_mut(d->ptr[3]);
  const HVX_Vector zero = Q6_V_vzero();
  float clo, chi;
  desc_clamp(d, &clo, &chi);
  const bool do_clamp = d->attrs[10] == 1;
  const HVX_Vector vlo = hvx_vec_splat_f32(clo);
  const HVX_Vector vhi = hvx_vec_splat_f32(chi);
  // Zero the whole padded plane once: padding rows/margins stay zero for all
  // channels, interior rows are fully overwritten by each channel copy.
  for (size_t i = 0; i < plane_floats; i += 32) *((HVX_Vector *) (plane + i)) = zero;

  for (uint32_t c = 0; c < (uint32_t) Cin; ++c) {
    const float *xc = x + (size_t) c * H * W;
    const float *wc = wt + (size_t) c * KH * KW;
    const float b = bias ? bias[c] : 0.0f;
    const HVX_Vector vb = hvx_vec_splat_f32(b);
    float *oc = out + (size_t) c * OH * OW;
    const float bn_sc = (d->attrs[9] == 1) ? fptr(d->ptr[4])[c] : 1.0f;
    HVX_Vector wv[16];
    for (int64_t t = 0; t < KH * KW; ++t) wv[t] = hvx_vec_splat_f32(wc[t] * bn_sc);
    // Copy this channel's input rows into the padded plane.
    for (uint32_t ih = 0; ih < (uint32_t) H; ++ih) {
      const float *src = xc + (size_t) ih * W;
      float *dst = plane + (size_t) (ih + pt) * row_stride + DW_PAD_OFF;
      uint32_t i = 0;
      for (; i + 32 <= (uint32_t) W; i += 32) {
        hvx_vmem(dst + i) = hvx_vmemu(src + i);
      }
      if (i < (uint32_t) W) {
        const uint32_t rem = (uint32_t) W - i;
        if (c + 1 < (uint32_t) Cin || ih + 1 < (uint32_t) H) {
          hvx_vec_store_u(dst + i, rem * 4u, hvx_vmemu(src + i));
        } else {
          for (uint32_t j = 0; j < rem; ++j) dst[i + j] = src[i + j];
        }
      }
    }
    asm volatile("syncht" ::: "memory");
    if (KH == 3 && KW == 3 && sh == 1 && sw == 1 && pl == 1 && pt == 1) {
      for (int64_t oh = 0; oh < OH; ++oh) {
        float *orow = oc + (size_t) oh * OW;
        int64_t ow0 = 0;
        for (; ow0 + 64 <= OW; ow0 += 64) {
          HVX_Vector acc0 = zero, acc1 = zero;
          for (int64_t kh = 0; kh < 3; ++kh) {
            const float *row = plane + (size_t) (oh + kh) * row_stride + DW_PAD_OFF + ow0;
            const HVX_Vector p0 = hvx_vmem(row - 32);
            const HVX_Vector c0 = hvx_vmem(row);
            const HVX_Vector c1 = hvx_vmem(row + 32);
            const HVX_Vector c2 = hvx_vmem(row + 64);
            const HVX_Vector lv0 = Q6_V_valign_VVR(c0, p0, 124);
            const HVX_Vector rv0 = Q6_V_valign_VVR(c1, c0, 4);
            const HVX_Vector lv1 = Q6_V_valign_VVR(c1, c0, 124);
            const HVX_Vector rv1 = Q6_V_valign_VVR(c2, c1, 4);
            acc0 = dw_mpy_add3(acc0, lv0, wv[kh * 3 + 0], c0, wv[kh * 3 + 1],
                               rv0, wv[kh * 3 + 2]);
            acc1 = dw_mpy_add3(acc1, lv1, wv[kh * 3 + 0], c1, wv[kh * 3 + 1],
                               rv1, wv[kh * 3 + 2]);
          }
          HVX_Vector r0 = hvx_vec_add_f32_f32(Q6_Vsf_equals_Vqf32(acc0), vb);
          HVX_Vector r1 = hvx_vec_add_f32_f32(Q6_Vsf_equals_Vqf32(acc1), vb);
          if (do_clamp) {
            r0 = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, r0));
            r1 = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, r1));
          }
          hvx_vec_store_u(orow + ow0, 32u * 4u, r0);
          hvx_vec_store_u(orow + ow0 + 32, 32u * 4u, r1);
        }
        for (; ow0 < OW; ow0 += 32) {
          HVX_Vector acc = zero;
          for (int64_t kh = 0; kh < 3; ++kh) {
            const float *row = plane + (size_t) (oh + kh) * row_stride + DW_PAD_OFF + ow0;
            const HVX_Vector pv = hvx_vmem(row - 32);
            const HVX_Vector cv = hvx_vmem(row);
            const HVX_Vector nv = hvx_vmem(row + 32);
            const HVX_Vector lv = Q6_V_valign_VVR(cv, pv, 124);
            const HVX_Vector rv = Q6_V_valign_VVR(nv, cv, 4);
            acc = dw_mpy_add3(acc, lv, wv[kh * 3 + 0], cv, wv[kh * 3 + 1], rv, wv[kh * 3 + 2]);
          }
          HVX_Vector res = hvx_vec_add_f32_f32(Q6_Vsf_equals_Vqf32(acc), vb);
          if (do_clamp) res = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, res));
          const uint32_t n = (uint32_t) ((OW - ow0 < 32) ? (OW - ow0) : 32);
          hvx_vec_store_u(orow + ow0, n * 4u, res);
        }
      }
    } else if (KH == 3 && KW == 3 && sh == 2 && sw == 2 && pl == 1 && pt == 1) {
      for (int64_t oh = 0; oh < OH; ++oh) {
        float *orow = oc + (size_t) oh * OW;
        HVX_Vector prevO[3] = {zero, zero, zero};
        for (int64_t ow0 = 0; ow0 < OW; ow0 += 32) {
          HVX_Vector acc = zero;
          for (int64_t kh = 0; kh < 3; ++kh) {
            const float *row = plane + (size_t) (2 * oh + kh) * row_stride + DW_PAD_OFF +
                               (size_t) ow0 * 2;
            const HVX_Vector v0 = hvx_vmem(row);
            const HVX_Vector v1 = hvx_vmem(row + 32);
            const HVX_VectorPair vp = Q6_W_vdeal_VVR(v1, v0, -4);
            const HVX_Vector ev = Q6_V_lo_W(vp);
            const HVX_Vector od = Q6_V_hi_W(vp);
            const HVX_Vector lv = Q6_V_valign_VVR(od, prevO[kh], 124);
            prevO[kh] = od;
            acc = dw_mpy_add3(acc, lv, wv[kh * 3 + 0], ev, wv[kh * 3 + 1], od, wv[kh * 3 + 2]);
          }
          HVX_Vector res = hvx_vec_add_f32_f32(Q6_Vsf_equals_Vqf32(acc), vb);
          if (do_clamp) res = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, res));
          const uint32_t n = (uint32_t) ((OW - ow0 < 32) ? (OW - ow0) : 32);
          hvx_vec_store_u(orow + ow0, n * 4u, res);
        }
      }
    } else {
      for (int64_t oh = 0; oh < OH; ++oh) {
        float *orow = oc + (size_t) oh * OW;
        for (int64_t ow0 = 0; ow0 < OW; ow0 += 32) {
          HVX_Vector acc = zero;
          for (int64_t kh = 0; kh < KH; ++kh) {
            const float *prow = plane + (size_t) (oh * sh + kh) * row_stride + DW_PAD_OFF +
                                (size_t) ow0 * sw;
            for (int64_t kw = 0; kw < KW; ++kw) {
              const float *p = prow + kw - (int64_t) pl;
              const HVX_Vector vx = dw_load(p, sw);
              acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(vx, wv[kh * KW + kw]));
            }
          }
          HVX_Vector res = hvx_vec_add_f32_f32(Q6_Vsf_equals_Vqf32(acc), vb);
          if (do_clamp) res = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, res));
          const uint32_t n = (uint32_t) ((OW - ow0 < 32) ? (OW - ow0) : 32);
          hvx_vec_store_u(orow + ow0, n * 4u, res);
        }
      }
    }
    asm volatile("syncht" ::: "memory");
  }
  return 1;
}

static void conv2d_epilogue_f32(const openhex_htp_desc_t *d, float *out,
                                int64_t N, int64_t Cout, int64_t OH, int64_t OW) {
  const int64_t S = OH * OW;
  if (d->attrs[9] == 1) {
    const float *sc = fptr(d->ptr[4]);
    const float *sh = d->ptr[2] ? fptr(d->ptr[2]) : NULL;
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t c = 0; c < Cout; ++c) {
        float *op = out + (n * Cout + c) * S;
        const float s = sc[c];
        const float b = sh ? sh[c] : 0.0f;
        for (int64_t i = 0; i < S; ++i) op[i] = op[i] * s + b;
      }
    }
  }
  if (d->attrs[10] == 1) {
    const float clo = d->fattr[2], chi = d->fattr[3];
    const int64_t total = N * Cout * OH * OW;
    for (int64_t i = 0; i < total; ++i) {
      float v = out[i];
      if (v < clo) v = clo;
      if (v > chi) v = chi;
      out[i] = v;
    }
  }
}

static void op_conv2d(const openhex_htp_desc_t *d) {
  int64_t N = d->idims[0], Cin = d->idims[1], H = d->idims[2], W = d->idims[3];
  int64_t Cout = d->kdims[0], CinG = d->kdims[1], KH = d->kdims[2], KW = d->kdims[3];
  int64_t OH = d->odims[2], OW = d->odims[3];
  int64_t groups = d->attrs[0];
  int64_t sh = d->attrs[1], sw = d->attrs[2];
  int64_t pt = d->attrs[3], pl = d->attrs[4], pb = d->attrs[5], pr = d->attrs[6];
  int64_t dh = d->attrs[7], dw = d->attrs[8];
  (void)pb; (void)pr;
  int64_t CoutG = Cout / groups;
  const float *restrict x = fptr(d->ptr[0]);
  const float *restrict wt = fptr(d->ptr[1]);
  const float *bias = d->ptr[2] ? fptr(d->ptr[2]) : NULL;
  float *restrict out = fptr_mut(d->ptr[3]);
  if (op_depthwise_conv_hvx(d)) return;

  if (KH == 1 && KW == 1 && sh == 1 && sw == 1 && pt == 0 && pl == 0 && dh == 1 && dw == 1) {
    // Pointwise 1x1 conv: vectorize over the contiguous spatial plane.
    int64_t S = OH * OW;
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t oc = 0; oc < Cout; ++oc) {
        int64_t g = oc / CoutG;
        float *restrict o = out + (n * Cout + oc) * S;
        float bv = bias ? bias[oc] : 0.0f;
        for (int64_t s = 0; s < S; ++s) o[s] = bv;
        const float *restrict wrow = wt + (oc * CinG) * KH * KW;
        for (int64_t ic = 0; ic < CinG; ++ic) {
          const float *restrict xp = x + ((n * Cin + g * CinG + ic) * H) * W;
          float wv = wrow[ic];
          for (int64_t s = 0; s < S; ++s) o[s] += xp[s] * wv;
        }
      }
    }
    conv2d_epilogue_f32(d, out, N, Cout, OH, OW);
    return;
  }

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t oc = 0; oc < Cout; ++oc) {
      int64_t g = oc / CoutG;
      float bv = bias ? bias[oc] : 0.0f;
      for (int64_t oh = 0; oh < OH; ++oh) {
        float *restrict orow = out + ((n * Cout + oc) * OH + oh) * OW;
        for (int64_t ow = 0; ow < OW; ++ow) orow[ow] = bv;
        for (int64_t ic = 0; ic < CinG; ++ic) {
          int64_t c = g * CinG + ic;
          const float *restrict xp = x + ((n * Cin + c) * H) * W;
          const float *restrict wp = wt + ((oc * CinG + ic) * KH) * KW;
          for (int64_t kh = 0; kh < KH; ++kh) {
            int64_t ih = oh * sh - pt + kh * dh;
            if (ih < 0 || ih >= H) continue;
            const float *restrict xrow = xp + ih * W;
            for (int64_t kw = 0; kw < KW; ++kw) {
              int64_t off = kw * dw - pl;
              float wv = wp[kh * KW + kw];
              if (sw == 1) {
                int64_t ow_lo = off < 0 ? -off : 0;
                int64_t ow_hi = W - off;
                if (ow_hi > OW) ow_hi = OW;
                if (ow_lo > OW) ow_lo = OW;
                if (ow_hi < ow_lo) ow_hi = ow_lo;
                for (int64_t ow = ow_lo; ow < ow_hi; ++ow) {
                  orow[ow] += xrow[ow + off] * wv;
                }
              } else {
                for (int64_t ow = 0; ow < OW; ++ow) {
                  int64_t iw = ow * sw + off;
                  if (iw >= 0 && iw < W) orow[ow] += xrow[iw] * wv;
                }
              }
            }
          }
        }
      }
    }
  }

  conv2d_epilogue_f32(d, out, N, Cout, OH, OW);

}

static inline HVX_Vector pool_load_sw(const float *p, uint32_t sw) {
  if (sw == 1u) return hvx_vmemu(p);
  const HVX_Vector lo = hvx_vmemu(p);
  const HVX_Vector hi = hvx_vmemu(p + 32);
  return Q6_V_lo_W(Q6_W_vdeal_VVR(hi, lo, -4));
}

// HVX FP32 max-pool (kernel/stride 1 or 2, arbitrary padding). Builds a
// negative-infinity padded channel plane in VTCM and maxes vectors over output
// columns (32 lanes).
static int op_pool2d_max_hvx(const openhex_htp_desc_t *d) {
  const int64_t N = d->idims[0], C = d->idims[1], H = d->idims[2], W = d->idims[3];
  const int64_t OH = d->odims[2], OW = d->odims[3];
  const int64_t KH = d->attrs[0], KW = d->attrs[1];
  const uint32_t sh = (uint32_t) d->attrs[2], sw = (uint32_t) d->attrs[3];
  const uint32_t pt = (uint32_t) d->attrs[4], pl = (uint32_t) d->attrs[5];
  const uint32_t pb = (uint32_t) d->attrs[6];
  if (!g_vtcm_base || (sh != 1u && sh != 2u) || (sw != 1u && sw != 2u) ||
      KH < 1 || KW < 1 || KH * KW > 25 || H <= 0 || W <= 0 || OH <= 0 || OW <= 0) {
    return 0;
  }
  const uint32_t Hpad = (uint32_t) (H + pt + pb);
  const uint32_t owpad = ((uint32_t) OW + 31u) & ~31u;
  int64_t need = 64 + W;
  int64_t need2 = 64 + (int64_t) ((owpad - 1u) * sw) - (int64_t) pl + (KW - 1) +
                  (sw == 2u ? 64 : 32) + 1;
  if (need2 > need) need = need2;
  if (need < 0) need = 0;
  const uint32_t row_stride = (uint32_t) (((uint64_t) need + 31u) & ~(uint64_t) 31u);
  const size_t plane_floats = (size_t) Hpad * row_stride;
  if (plane_floats * sizeof(float) > g_vtcm_size) return 0;

  float *plane = (float *) g_vtcm_base;
  const float *x = fptr(d->ptr[0]);
  float *out = fptr_mut(d->ptr[1]);
  const HVX_Vector neg_inf = hvx_vec_splat_f32(-3.402823466e38f);
  for (size_t i = 0; i < plane_floats; i += 32u) *((HVX_Vector *) (plane + i)) = neg_inf;

  const int64_t total_in = N * C * H * W;
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      const float *xc = x + (n * C + c) * H * W;
      for (int64_t ih = 0; ih < H; ++ih) {
        const float *src = xc + ih * W;
        float *dst = plane + (size_t) (ih + pt) * row_stride + 64u;
        uint32_t i = 0;
        for (; i + 32u <= (uint32_t) W; i += 32u) {
          *((HVX_Vector *) (dst + i)) = hvx_vmemu(src + i);
        }
        if (i < (uint32_t) W) {
          const uint32_t rem = (uint32_t) W - i;
          const int64_t off = (n * C + c) * H * W + ih * W + i;
          if (off + 32 <= total_in) {
            hvx_vec_store_u(dst + i, rem * 4u, hvx_vmemu(src + i));
          } else {
            for (uint32_t j = 0; j < rem; ++j) dst[i + j] = src[i + j];
          }
        }
      }
      asm volatile("syncht" ::: "memory");
      const bool do_bn = (d->attrs[9] == 1);
      const HVX_Vector vsc = do_bn ? hvx_vec_splat_f32(fptr(d->ptr[4])[c]) : Q6_V_vzero();
      const HVX_Vector vsh = do_bn ? hvx_vec_splat_f32(d->ptr[5] ? fptr(d->ptr[5])[c] : 0.0f)
                                   : Q6_V_vzero();
      const bool do_clamp = (d->attrs[10] == 1);
      const HVX_Vector vlo = hvx_vec_splat_f32(d->fattr[2]);
      const HVX_Vector vhi = hvx_vec_splat_f32(d->fattr[3]);
      if (KH == 3 && KW == 3 && sh == 2 && sw == 2 && pl == pt && (pl == 0 || pl == 1)) {
        for (int64_t oh = 0; oh < OH; ++oh) {
          float *orow = out + ((n * C + c) * OH + oh) * OW;
          HVX_Vector prevO[3] = {neg_inf, neg_inf, neg_inf};
          int64_t ow0 = 0;
          for (; ow0 + 64 <= OW; ow0 += 64) {
            HVX_Vector acc0 = neg_inf, acc1 = neg_inf;
            for (int64_t kh = 0; kh < 3; ++kh) {
              const float *row = plane + (size_t) (2 * oh + kh) * row_stride + 64u +
                                 (size_t) ow0 * 2;
              const HVX_Vector v0 = hvx_vmem(row);
              const HVX_Vector v1 = hvx_vmem(row + 32);
              const HVX_VectorPair vp0 = Q6_W_vdeal_VVR(v1, v0, -4);
              const HVX_Vector ev0 = Q6_V_lo_W(vp0);
              const HVX_Vector od0 = Q6_V_hi_W(vp0);
              if (pl == 1) {
                const HVX_Vector lv0 = Q6_V_valign_VVR(od0, prevO[kh], 124);
                const HVX_Vector v2 = hvx_vmem(row + 64);
                const HVX_Vector v3 = hvx_vmem(row + 96);
                const HVX_VectorPair vp1 = Q6_W_vdeal_VVR(v3, v2, -4);
                const HVX_Vector ev1 = Q6_V_lo_W(vp1);
                const HVX_Vector od1 = Q6_V_hi_W(vp1);
                const HVX_Vector lv1 = Q6_V_valign_VVR(od1, od0, 124);
                prevO[kh] = od1;
                acc0 = Q6_Vsf_vmax_VsfVsf(acc0, lv0);
                acc0 = Q6_Vsf_vmax_VsfVsf(acc0, ev0);
                acc0 = Q6_Vsf_vmax_VsfVsf(acc0, od0);
                acc1 = Q6_Vsf_vmax_VsfVsf(acc1, lv1);
                acc1 = Q6_Vsf_vmax_VsfVsf(acc1, ev1);
                acc1 = Q6_Vsf_vmax_VsfVsf(acc1, od1);
              } else {
                const HVX_Vector v2 = hvx_vmem(row + 64);
                const HVX_Vector v3 = hvx_vmem(row + 96);
                const HVX_Vector v4 = hvx_vmem(row + 128);
                const HVX_VectorPair vp1 = Q6_W_vdeal_VVR(v3, v2, -4);
                const HVX_Vector ev1 = Q6_V_lo_W(vp1);
                const HVX_Vector od1 = Q6_V_hi_W(vp1);
                const HVX_Vector rv0 = Q6_V_valign_VVR(v2, ev0, 4);
                const HVX_Vector rv1 = Q6_V_valign_VVR(v4, ev1, 4);
                acc0 = Q6_Vsf_vmax_VsfVsf(acc0, ev0);
                acc0 = Q6_Vsf_vmax_VsfVsf(acc0, od0);
                acc0 = Q6_Vsf_vmax_VsfVsf(acc0, rv0);
                acc1 = Q6_Vsf_vmax_VsfVsf(acc1, ev1);
                acc1 = Q6_Vsf_vmax_VsfVsf(acc1, od1);
                acc1 = Q6_Vsf_vmax_VsfVsf(acc1, rv1);
              }
            }
            if (do_bn) {
              acc0 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(acc0, vsc), vsh);
              acc1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(acc1, vsc), vsh);
            }
            if (do_clamp) {
              acc0 = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, acc0));
              acc1 = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, acc1));
            }
            hvx_vec_store_u(orow + ow0, 32u * 4u, acc0);
            hvx_vec_store_u(orow + ow0 + 32, 32u * 4u, acc1);
          }
          for (; ow0 < OW; ow0 += 32) {
            HVX_Vector acc = neg_inf;
            for (int64_t kh = 0; kh < 3; ++kh) {
              const float *row = plane + (size_t) (2 * oh + kh) * row_stride + 64u +
                                 (size_t) ow0 * 2;
              const HVX_Vector v0 = hvx_vmem(row);
              const HVX_Vector v1 = hvx_vmem(row + 32);
              const HVX_VectorPair vp = Q6_W_vdeal_VVR(v1, v0, -4);
              const HVX_Vector ev = Q6_V_lo_W(vp);
              const HVX_Vector od = Q6_V_hi_W(vp);
              if (pl == 1) {
                const HVX_Vector lv = Q6_V_valign_VVR(od, prevO[kh], 124);
                prevO[kh] = od;
                acc = Q6_Vsf_vmax_VsfVsf(acc, lv);
                acc = Q6_Vsf_vmax_VsfVsf(acc, ev);
                acc = Q6_Vsf_vmax_VsfVsf(acc, od);
              } else {
                const HVX_Vector v2 = hvx_vmem(row + 64);
                const HVX_Vector rv = Q6_V_valign_VVR(v2, ev, 4);
                acc = Q6_Vsf_vmax_VsfVsf(acc, ev);
                acc = Q6_Vsf_vmax_VsfVsf(acc, od);
                acc = Q6_Vsf_vmax_VsfVsf(acc, rv);
              }
            }
            if (do_bn) acc = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(acc, vsc), vsh);
            if (do_clamp) acc = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, acc));
            const uint32_t cnt = (uint32_t) ((OW - ow0 < 32) ? (OW - ow0) : 32);
            hvx_vec_store_u(orow + ow0, cnt * 4u, acc);
          }
        }
      } else {
        for (int64_t oh = 0; oh < OH; ++oh) {
          float *orow = out + ((n * C + c) * OH + oh) * OW;
          for (int64_t ow0 = 0; ow0 < OW; ow0 += 32) {
            HVX_Vector acc = neg_inf;
            for (int64_t kh = 0; kh < KH; ++kh) {
              const float *prow = plane + (size_t) (oh * sh + kh) * row_stride + 64u +
                                  (size_t) ow0 * sw;
              for (int64_t kw = 0; kw < KW; ++kw) {
                const HVX_Vector v = pool_load_sw(prow + kw - (int64_t) pl, sw);
                acc = Q6_Vsf_vmax_VsfVsf(acc, v);
              }
            }
            if (do_bn) acc = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(acc, vsc), vsh);
            if (do_clamp) acc = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, acc));
            const uint32_t cnt = (uint32_t) ((OW - ow0 < 32) ? (OW - ow0) : 32);
            hvx_vec_store_u(orow + ow0, cnt * 4u, acc);
          }
        }
      }
    }
  }
  return 1;
}

static void op_pool2d(const openhex_htp_desc_t *d, int is_avg) {
  if (!is_avg && op_pool2d_max_hvx(d)) return;
  int64_t N = d->idims[0], C = d->idims[1], H = d->idims[2], W = d->idims[3];
  int64_t OH = d->odims[2], OW = d->odims[3];
  if (is_avg && OH == 1 && OW == 1 && d->attrs[0] == H && d->attrs[1] == W &&
      d->attrs[4] == 0 && d->attrs[5] == 0) {
    const float *x = fptr(d->ptr[0]);
    float *out = fptr_mut(d->ptr[1]);
    const int64_t HW = H * W;
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t c = 0; c < C; ++c) {
        const float *xp = x + ((n * C + c) * H) * W;
        float r = hvx_reduce_sum_f32((const uint8_t *) xp, (int) HW) / (float) HW;
        if (d->attrs[9] == 1) {
          r = r * fptr(d->ptr[4])[c] + (d->ptr[5] ? fptr(d->ptr[5])[c] : 0.0f);
        }
        if (d->attrs[10] == 1) {
          if (r < d->fattr[2]) r = d->fattr[2];
          if (r > d->fattr[3]) r = d->fattr[3];
        }
        out[n * C + c] = r;
      }
    }
    return;
  }
  int64_t KH = d->attrs[0], KW = d->attrs[1];
  int64_t sh = d->attrs[2], sw = d->attrs[3];
  int64_t pt = d->attrs[4], pl = d->attrs[5];
  const float *x = fptr(d->ptr[0]);
  float *out = fptr_mut(d->ptr[1]);
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      const float *xp = x + ((n * C + c) * H) * W;
      for (int64_t oh = 0; oh < OH; ++oh) {
        for (int64_t ow = 0; ow < OW; ++ow) {
          int64_t ih0 = oh * sh - pt;
          int64_t iw0 = ow * sw - pl;
          float acc = is_avg ? 0.0f : -1e30f;
          int64_t cnt = 0;
          for (int64_t kh = 0; kh < KH; ++kh) {
            int64_t ih = ih0 + kh;
            if (ih < 0 || ih >= H) continue;
            for (int64_t kw = 0; kw < KW; ++kw) {
              int64_t iw = iw0 + kw;
              if (iw < 0 || iw >= W) continue;
              float v = xp[ih * W + iw];
              if (is_avg) { acc += v; cnt++; }
              else if (v > acc) acc = v;
            }
          }
          float r = is_avg ? (cnt ? acc / (float)cnt : 0.0f) : acc;
          if (d->attrs[9] == 1) {
            r = r * fptr(d->ptr[4])[c] + (d->ptr[5] ? fptr(d->ptr[5])[c] : 0.0f);
          }
          if (d->attrs[10] == 1) {
            if (r < d->fattr[2]) r = d->fattr[2];
            if (r > d->fattr[3]) r = d->fattr[3];
          }
          out[((n * C + c) * OH + oh) * OW + ow] = r;
        }
      }
    }
  }
}

static void op_global_avgpool(const openhex_htp_desc_t *d) {
  int64_t N = d->idims[0], C = d->idims[1], H = d->idims[2], W = d->idims[3];
  const float *x = fptr(d->ptr[0]);
  float *out = fptr_mut(d->ptr[1]);
  int64_t HW = H * W;
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      const float *xp = x + ((n * C + c) * H) * W;
      float acc = hvx_reduce_sum_f32((const uint8_t *) xp, (int) HW);
      out[n * C + c] = acc / (float)HW;
    }
  }
}

static void op_matmul(const openhex_htp_desc_t *d, int is_gemm) {
  // All tensors use left-padded 4D dims. For MatMul/Gemm the matrix dims are [2],[3].
  const float *A = fptr(d->ptr[0]);
  const float *B = fptr(d->ptr[1]);
  const float *C = (is_gemm && d->ptr[2]) ? fptr(d->ptr[2]) : NULL;
  float *out = fptr_mut(d->ptr[is_gemm ? 3 : 2]);
  int64_t M = d->odims[2], N = d->odims[3];
  int64_t K = d->idims[3];
  int transB = is_gemm ? (int)d->attrs[0] : 0;
  float alpha = d->fattr[0];
  float beta = d->fattr[1];
  if (!transB && alpha == 1.0f && M > 0 && N > 0 && K > 0) {
    const HVX_Vector vzero = Q6_V_vzero();
    for (int64_t m = 0; m < M; ++m) {
      const float *a = A + m * K;
      float *o = out + m * N;
      int64_t n0 = 0;
      for (; n0 + 256 <= N; n0 += 256) {
        HVX_Vector acc[8] = {vzero, vzero, vzero, vzero,
                             vzero, vzero, vzero, vzero};
        for (int64_t k = 0; k < K; ++k) {
          const HVX_Vector va = hvx_vec_splat_f32(a[k]);
          const float *bp = B + k * N + n0;
          #pragma unroll
          for (int u = 0; u < 8; ++u)
            acc[u] = hvx_vec_add_f32_f32(acc[u],
                hvx_vec_mul_f32_f32(hvx_vmemu(bp + u * 32), va));
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (C) acc[u] = hvx_vec_add_f32_f32(acc[u],
              hvx_vec_mul_f32_f32(hvx_vec_splat_f32(beta), hvx_vmemu(C + n0 + u * 32)));
          hvx_vmemu(o + n0 + u * 32) = acc[u];
        }
      }
      for (; n0 + 128 <= N; n0 += 128) {
        HVX_Vector acc[4] = {vzero, vzero, vzero, vzero};
        for (int64_t k = 0; k < K; ++k) {
          const HVX_Vector va = hvx_vec_splat_f32(a[k]);
          const float *bp = B + k * N + n0;
          #pragma unroll
          for (int u = 0; u < 4; ++u)
            acc[u] = hvx_vec_add_f32_f32(acc[u],
                hvx_vec_mul_f32_f32(hvx_vmemu(bp + u * 32), va));
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          if (C) acc[u] = hvx_vec_add_f32_f32(acc[u],
              hvx_vec_mul_f32_f32(hvx_vec_splat_f32(beta), hvx_vmemu(C + n0 + u * 32)));
          hvx_vmemu(o + n0 + u * 32) = acc[u];
        }
      }
      for (; n0 + 32 <= N; n0 += 32) {
        HVX_Vector acc = vzero;
        for (int64_t k = 0; k < K; ++k) {
          const HVX_Vector bv = hvx_vmemu(B + k * N + n0);
          acc = hvx_vec_add_f32_f32(acc,
                                    hvx_vec_mul_f32_f32(bv, hvx_vec_splat_f32(a[k])));
        }
        if (C) acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(
            hvx_vec_splat_f32(beta), hvx_vmemu(C + n0)));
        hvx_vmemu(o + n0) = acc;
      }
      for (; n0 < N; ++n0) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) acc += a[k] * B[k * N + n0];
        if (C) acc += beta * C[n0];
        o[n0] = acc;
      }
    }
    asm volatile("syncht" ::: "memory");
    return;
  }
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (int64_t k = 0; k < K; ++k) {
        float av = A[m * K + k];
        float bv = transB ? B[n * K + k] : B[k * N + n];
        acc += av * bv;
      }
      acc *= alpha;
      if (C) acc += beta * C[n];
      out[m * N + n] = acc;
    }
  }
}

static void op_batchnorm(const openhex_htp_desc_t *d) {
  int64_t N = d->idims[0], C = d->idims[1], H = d->idims[2], W = d->idims[3];
  const float *x = fptr(d->ptr[0]);
  const float *gamma = fptr(d->ptr[1]);
  const float *beta = fptr(d->ptr[2]);
  const float *mean = fptr(d->ptr[3]);
  const float *var = fptr(d->ptr[4]);
  float *out = fptr_mut(d->ptr[5]);
  float eps = d->fattr[0];
  const bool do_clamp = d->attrs[10] == 1;
  const float clo = d->fattr[2], chi = d->fattr[3];
  const HVX_Vector vlo = hvx_vec_splat_f32(clo);
  const HVX_Vector vhi = hvx_vec_splat_f32(chi);
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      float scale = gamma[c] / sqrtf(var[c] + eps);
      float shift = beta[c] - mean[c] * scale;
      const float *xp = x + ((n * C + c) * H) * W;
      float *op = out + ((n * C + c) * H) * W;
      const int64_t hw = H * W;
      const HVX_Vector vs = hvx_vec_splat_f32(scale);
      const HVX_Vector vb = hvx_vec_splat_f32(shift);
      int64_t i = 0;
      for (; i + 32 <= hw; i += 32) {
        HVX_Vector v = hvx_vec_mul_f32_f32(hvx_vmemu(xp + i), vs);
        v = hvx_vec_add_f32_f32(v, vb);
        if (do_clamp) v = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, v));
        hvx_vmemu(op + i) = v;
      }
      if (i < hw) {
        const uint32_t rem = (uint32_t) (hw - i);
        HVX_Vector v = hvx_vec_mul_f32_f32(hvx_vmemu(xp + i), vs);
        v = hvx_vec_add_f32_f32(v, vb);
        if (do_clamp) v = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, v));
        hvx_vec_store_u(op + i, rem * 4u, v);
      }
    }
  }
}

static void op_concat(const openhex_htp_desc_t *d) {
  int axis = (int)d->attrs[0];
  int64_t dims[4] = {d->odims[0], d->odims[1], d->odims[2], d->odims[3]};
  int64_t outer = 1, inner = 1;
  for (int i = 0; i < axis; ++i) outer *= dims[i];
  for (int i = axis + 1; i < 4; ++i) inner *= dims[i];
  int64_t a_dim = d->idims[axis];
  int64_t b_dim = d->kdims[axis];
  const float *a = fptr(d->ptr[0]);
  const float *b = fptr(d->ptr[1]);
  float *out = fptr_mut(d->ptr[2]);
  for (int64_t o = 0; o < outer; ++o) {
    hvx_copy_bytes(out + o * dims[axis] * inner, a + o * a_dim * inner,
                   (size_t) (a_dim * inner * 4));
    hvx_copy_bytes(out + (o * dims[axis] + a_dim) * inner, b + o * b_dim * inner,
                   (size_t) (b_dim * inner * 4));
  }
}

// Row-wise HVX im2col + HMX FP16 conv for generic kxk/strided/padded convs.
// For each output row, input rows are copied into a zero-padded scratch area in
// VTCM; each 128B weight-tile block is then produced with 2 HVX loads
// (stride-1 or stride-2) + fp16 interleave, and HMX computes one output row.
#define CONV_PAD_OFF 64u
#define CONV_MAX_K 8192u
static struct { uint32_t rowoff; uint32_t kw; } g_conv_taps[CONV_MAX_K] __attribute__((aligned(64)));
static uint32_t g_qdq_tap_off[CONV_MAX_K] __attribute__((aligned(64)));

static inline uint32_t qdq_row_stride_u32(uint32_t W, uint32_t OW, uint32_t sw, uint32_t KW) {
  uint32_t need = CONV_PAD_OFF + W;
  uint32_t need2 = CONV_PAD_OFF + (OW - 1u) * sw + (KW - 1u) + 1u + 384u;
  if (need2 > need) need = need2;
  return (need + 127u) & ~127u;
}

static inline void qdq_copy_bytes_hvx(uint8_t *dst, const uint8_t *src, size_t bytes) {
  size_t i = 0;
  for (; i + 128u <= bytes; i += 128u) {
    hvx_vmemu(dst + i) = hvx_vmemu(src + i);
  }
  if (i < bytes) {
    const uint32_t rem = (uint32_t) (bytes - i);
    hvx_vec_store_u(dst + i, rem, hvx_vmemu(src + i));
  }
}

static inline void qdq_fill_bytes_hvx(uint8_t *dst, uint8_t val, size_t bytes) {
  const HVX_Vector v = Q6_Vb_vsplat_R(val);
  size_t i = 0;
  for (; i + 128u <= bytes; i += 128u) hvx_vmemu(dst + i) = v;
  if (i < bytes) {
    hvx_vec_store_u(dst + i, (uint32_t) (bytes - i), v);
  }
}

static inline HVX_Vector conv_load_sw(const float *p, uint32_t sw) {
  if (sw == 1) return hvx_vmemu(p);
  const HVX_Vector lo = hvx_vmemu(p);
  const HVX_Vector hi = hvx_vmemu(p + 32);
  return Q6_V_lo_W(Q6_W_vdeal_VVR(hi, lo, -4));
}

static int op_conv2d_hmx_rowwise(const openhex_htp_desc_t *d) {
  const int64_t Cin = d->idims[1], H = d->idims[2], W = d->idims[3];
  const int64_t Cout = d->kdims[0], KH = d->kdims[2], KW = d->kdims[3];
  const int64_t OH = d->odims[2], OW = d->odims[3];
  const uint32_t sh = (uint32_t) d->attrs[1], sw = (uint32_t) d->attrs[2];
  const uint32_t pt = (uint32_t) d->attrs[3], pl = (uint32_t) d->attrs[4];
  if (sw != 1 && sw != 2) return AEE_EUNSUPPORTEDAPI;
  const uint32_t K = (uint32_t) (Cin * KH * KW);
  if (K == 0 || K > CONV_MAX_K) return AEE_EBADPARM;
  const uint32_t M = (uint32_t) Cout;
  const uint32_t S = (uint32_t) (OH * OW);
  const uint32_t M32 = (M + 31u) & ~31u;
  const uint32_t K32 = (K + 31u) & ~31u;
  const uint32_t n_rt = M32 / 32u;
  const uint32_t n_kt = K32 / 32u;
  const uint32_t n_col_row = ((uint32_t) OW + 31u) / 32u;
  const uint32_t rows = (uint32_t) (Cin * KH);
  uint32_t need = CONV_PAD_OFF + (uint32_t) W;
  uint32_t need2 = CONV_PAD_OFF + (uint32_t) ((OW - 1) * sw + (KW - 1)) + (sw == 2 ? 64u : 32u) + 1u;
  if (need2 > need) need = need2;
  const uint32_t row_stride = (need + 31u) & ~31u;
  const size_t sc_bytes = 2048;
  const size_t wt_bytes = (size_t) n_rt * n_kt * 2048;
  const size_t scratch_bytes = (size_t) rows * row_stride * sizeof(float);
  const size_t scratch_al = (scratch_bytes + 2047u) & ~(size_t) 2047u;
  const size_t b_row_bytes = (size_t) n_col_row * n_kt * 2048;
  const size_t o_row_bytes = (size_t) n_rt * n_col_row * 2048;
  const size_t min_scratch = sc_bytes + scratch_al + b_row_bytes + o_row_bytes;
  if (sc_bytes + wt_bytes + scratch_al + b_row_bytes + o_row_bytes > g_vtcm_size) return AEE_EFAILED;
  uint8_t *wA = wcache_acquire(d->ptr[1], wt_bytes, min_scratch);
  if (!wA && wcache_used_bytes()) wcache_clear();
  const size_t wused = wA ? wcache_used_bytes() : 0;
  const size_t fixed_bytes = sc_bytes + (wA ? 0 : wt_bytes) + scratch_al;
  if (fixed_bytes + b_row_bytes + o_row_bytes > g_vtcm_size - wused) return AEE_EFAILED;
  uint32_t max_rows = (uint32_t) ((g_vtcm_size - wused - fixed_bytes) /
                                  (b_row_bytes + o_row_bytes));
  if (max_rows > (uint32_t) OH) max_rows = (uint32_t) OH;
  if (max_rows > 16u) max_rows = 16u;
  if (max_rows == 0u) return AEE_EFAILED;
  const size_t b_bytes = (size_t) max_rows * b_row_bytes;

  uint8_t *v_sc = g_vtcm_base;
  uint8_t *v_A = wA ? wA : (v_sc + sc_bytes);
  float *v_rows = (float *) (v_sc + sc_bytes + (wA ? 0 : wt_bytes));
  uint8_t *v_B = (uint8_t *) v_rows + scratch_al;
  uint8_t *v_out = v_B + b_bytes;

  // Fill tap table (k -> padded-row offset, kw). K order is [Cin][KH][KW].
  uint32_t kk = 0;
  for (uint32_t ci = 0; ci < (uint32_t) Cin; ++ci)
    for (uint32_t kh = 0; kh < (uint32_t) KH; ++kh)
      for (uint32_t kw = 0; kw < (uint32_t) KW; ++kw, ++kk) {
        g_conv_taps[kk].rowoff = (ci * (uint32_t) KH + kh) * row_stride;
        g_conv_taps[kk].kw = kw;
      }

  if (!wA) hvx_copy_bytes(v_A, fptr(d->ptr[1]), wt_bytes);
  openhex_hmx_init_identity_scales((__fp16 *) v_sc);
  const float *bias = d->ptr[2] ? fptr(d->ptr[2]) : NULL;
  const float *row_scale = d->attrs[9] == 1 ? fptr(d->ptr[4]) : NULL;
  const float *x = fptr(d->ptr[0]);
  float *out = fptr_mut(d->ptr[3]);
  const HVX_Vector zero = Q6_V_vzero();
  // Zero scratch once; per output row we overwrite the valid [PAD_OFF, PAD_OFF+W)
  // segment of each live row, and zero that segment for out-of-range rows.
  for (size_t i = 0; i < (size_t) rows * row_stride; i += 32) *((HVX_Vector *) (v_rows + i)) = zero;
  asm volatile("syncht" ::: "memory");

  float clo, chi;
  desc_clamp(d, &clo, &chi);
  compute_res_hmx_mutex_t m;
  int use_lock2 = 0;
  if (openhex_hmx_lock(&m, &use_lock2) != 0) return AEE_EFAILED;
  for (uint32_t oh0 = 0; oh0 < (uint32_t) OH; oh0 += max_rows) {
    uint32_t R = (uint32_t) OH - oh0;
    if (R > max_rows) R = max_rows;
    for (uint32_t rr = 0; rr < R; ++rr) {
      const uint32_t oh = oh0 + rr;
      // Copy / zero each (ci, kh) input row for this output row.
      for (uint32_t kh = 0; kh < (uint32_t) KH; ++kh) {
        const int32_t ih = (int32_t) (oh * sh + kh) - (int32_t) pt;
        for (uint32_t ci = 0; ci < (uint32_t) Cin; ++ci) {
          float *dst = v_rows + (size_t) (ci * (uint32_t) KH + kh) * row_stride + CONV_PAD_OFF;
          uint32_t i = 0;
          if (ih >= 0 && ih < (int32_t) H) {
            const float *src = x + ((size_t) ci * H + (size_t) ih) * W;
            for (; i + 32 <= (uint32_t) W; i += 32) {
              *((HVX_Vector *) (dst + i)) = hvx_vmemu(src + i);
            }
            if (i < (uint32_t) W) {
              const uint32_t rem = (uint32_t) W - i;
              const size_t src_off = ((size_t) ci * H + (size_t) ih) * W + i;
              if (src_off + 32u <= (size_t) Cin * H * W) {
                hvx_vec_store_u(dst + i, rem * 4u, hvx_vmemu(src + i));
              } else {
                for (uint32_t j = 0; j < rem; ++j) dst[i + j] = src[i + j];
              }
            }
          } else {
            for (; i + 32 <= (uint32_t) W; i += 32) *((HVX_Vector *) (dst + i)) = zero;
            if (i < (uint32_t) W) {
              hvx_vec_store_u(dst + i, ((uint32_t) W - i) * 4u, zero);
            }
          }
        }
      }
      // Build the im2col B tiles for this output row into its subrange of
      // the batched column tiles.
      for (uint32_t ct = 0; ct < n_col_row; ++ct) {
        const uint32_t ow0 = ct * 32u;
        const uint32_t gct = rr * n_col_row + ct;
        for (uint32_t kt = 0; kt < n_kt; ++kt) {
          __fp16 *tile = (__fp16 *) (v_B + ((size_t) gct * n_kt + kt) * 2048);
          for (uint32_t p = 0; p < 16; ++p) {
            const uint32_t k0 = kt * 32u + 2u * p;
            const uint32_t k1 = k0 + 1u;
            HVX_Vector v0 = zero, v1 = zero;
            const uint32_t base = CONV_PAD_OFF + ow0 * sw - pl;
            if (k0 < K) {
              const float *p0 = v_rows + g_conv_taps[k0].rowoff + base + g_conv_taps[k0].kw;
              v0 = conv_load_sw(p0, sw);
            }
            if (k1 < K) {
              const float *p1 = v_rows + g_conv_taps[k1].rowoff + base + g_conv_taps[k1].kw;
              v1 = conv_load_sw(p1, sw);
            }
            *((HVX_Vector *) (tile + p * 64)) = hvx_vec_f32_to_f16_shuff(v0, v1);
          }
        }
      }
    }
    asm volatile("syncht" ::: "memory");
    openhex_hmx_gemm_fp16((__fp16 *) v_out, (const __fp16 *) v_A, (const __fp16 *) v_B,
                          (const __fp16 *) v_sc, n_rt, R * n_col_row, n_kt);
    for (uint32_t rr = 0; rr < R; ++rr) {
      const uint32_t oh = oh0 + rr;
      openhex_hmx_unpack_tiles_f32_sub(out, (const __fp16 *) v_out, M, (uint32_t) OW,
                                       n_col_row * 32u, S, oh * (uint32_t) OW,
                                       rr * n_col_row, R * n_col_row, bias, row_scale, NULL,
                                       clo, chi);
    }
  }
  openhex_hmx_unlock(&m, use_lock2);
  return AEE_SUCCESS;
}

// HMX FP16 conv (group=1, batch=1): output [1][Cout][OH][OW] =
//   im2col(x) [S][K] x weight [Cout][K]^T + bias
// Implemented as A = conv weights (activation tiles, prepacked once at setup) x
// B = im2col(x) (weight tiles, built per call in VTCM). Output rows are Cout so
// HMX output tiles unpack directly to NCHW rows (channel-major spatial).
static int op_conv2d_hmx_f16(const openhex_htp_desc_t *d) {
  const int64_t N = d->idims[0], Cin = d->idims[1], H = d->idims[2], W = d->idims[3];
  const int64_t Cout = d->kdims[0], CinG = d->kdims[1], KH = d->kdims[2], KW = d->kdims[3];
  const int64_t OH = d->odims[2], OW = d->odims[3];
  const int64_t group = d->attrs[0];
  const uint32_t sh = (uint32_t) d->attrs[1], sw = (uint32_t) d->attrs[2];
  const uint32_t pt = (uint32_t) d->attrs[3], pl = (uint32_t) d->attrs[4];
  const uint32_t dh = (uint32_t) d->attrs[7], dw = (uint32_t) d->attrs[8];
  if (N != 1 || group != 1 || CinG != Cin || !g_vtcm_base) return AEE_EBADPARM;
  if (!(KH == 1 && KW == 1 && sh == 1 && sw == 1 && pt == 0 && pl == 0 && dh == 1 && dw == 1)) {
    return op_conv2d_hmx_rowwise(d);
  }

  const uint32_t M = (uint32_t) Cout;
  const uint32_t S = (uint32_t) (OH * OW);
  const uint32_t K = (uint32_t) (Cin * KH * KW);
  if (M == 0 || S == 0 || K == 0) return AEE_EBADPARM;
  const uint32_t M32 = (M + 31u) & ~31u;
  const uint32_t K32 = (K + 31u) & ~31u;
  const uint32_t n_rt = M32 / 32u;
  const uint32_t n_kt = K32 / 32u;
  const uint32_t n_ct = (S + 31u) / 32u;
  const size_t sc_bytes = 2048;
  const size_t wt_bytes = (size_t) n_rt * n_kt * 2048;
  const size_t per_col_tile = (size_t) (n_kt + n_rt) * 2048;
  if (sc_bytes + wt_bytes + per_col_tile > g_vtcm_size) return AEE_EFAILED;
  uint8_t *wA = wcache_acquire(d->ptr[1], wt_bytes, sc_bytes + per_col_tile);
  if (!wA && wcache_used_bytes()) wcache_clear();
  const size_t wused = wA ? wcache_used_bytes() : 0;
  const size_t wt_in_scratch = wA ? 0 : wt_bytes;
  if (sc_bytes + wt_in_scratch + per_col_tile > g_vtcm_size - wused) return AEE_EFAILED;
  uint8_t *v_sc = g_vtcm_base;
  uint8_t *v_A = wA ? wA : (v_sc + sc_bytes);
  uint8_t *v_dyn = v_sc + sc_bytes + wt_in_scratch;
  const size_t avail = g_vtcm_size - wused - sc_bytes - wt_in_scratch;
  uint32_t max_chunk = (uint32_t) (avail / per_col_tile);
  if (max_chunk == 0) return AEE_EFAILED;
  if (max_chunk > n_ct) max_chunk = n_ct;

  if (!wA) hvx_copy_bytes(v_A, fptr(d->ptr[1]), wt_bytes);
  openhex_hmx_init_identity_scales((__fp16 *) v_sc);
  const float *bias = d->ptr[2] ? fptr(d->ptr[2]) : NULL;
  const float *row_scale = d->attrs[9] == 1 ? fptr(d->ptr[4]) : NULL;
  const float *x = fptr(d->ptr[0]);
  float *out = fptr_mut(d->ptr[3]);
  float clo, chi;
  desc_clamp(d, &clo, &chi);

  compute_res_hmx_mutex_t m;
  int use_lock2 = 0;
  if (openhex_hmx_lock(&m, &use_lock2) != 0) return AEE_EFAILED;
  for (uint32_t ct0 = 0; ct0 < n_ct; ct0 += max_chunk) {
    uint32_t chunk = n_ct - ct0;
    if (chunk > max_chunk) chunk = max_chunk;
    const uint32_t chunk_n = chunk * 32u;
    uint8_t *v_B = v_dyn;
    uint8_t *v_out = v_B + (size_t) chunk * n_kt * 2048;
    openhex_hmx_im2col_to_weight_tiles((__fp16 *) v_B, x, (uint32_t) Cin, (uint32_t) H,
                                       (uint32_t) W, (uint32_t) KH, (uint32_t) KW,
                                       (uint32_t) OH, (uint32_t) OW, sh, sw, pt, pl, dh, dw,
                                       ct0 * 32u, chunk_n, K32);
    openhex_hmx_gemm_fp16((__fp16 *) v_out, (const __fp16 *) v_A, (const __fp16 *) v_B,
                          (const __fp16 *) v_sc, n_rt, chunk, n_kt);
    uint32_t n_valid = (S > ct0 * 32u) ? (S - ct0 * 32u) : 0;
    if (n_valid > chunk_n) n_valid = chunk_n;
    openhex_hmx_unpack_tiles_f32(out, (const __fp16 *) v_out, M, n_valid, chunk_n, S,
                                 ct0 * 32u, bias, row_scale, NULL, clo, chi);
  }
  openhex_hmx_unlock(&m, use_lock2);
  return AEE_SUCCESS;
}

// HMX FP16 GEMM: out[M][N] = A[M][K] x W[N][K]^T (+ bias[N]).
// W is prepacked [N32][K32] weight tiles in DDR; A is fp32 runtime activation.
static int op_gemm_hmx_f16(const openhex_htp_desc_t *d) {
  const uint32_t M = (uint32_t) d->attrs[0];
  const uint32_t N = (uint32_t) d->attrs[1];
  const uint32_t K = (uint32_t) d->attrs[2];
  if (!M || !N || !K || !g_vtcm_base) return AEE_EBADPARM;
  const uint32_t M32 = (M + 31u) & ~31u;
  const uint32_t N32 = (N + 31u) & ~31u;
  const uint32_t K32 = (K + 31u) & ~31u;
  const uint32_t n_ct = N32 / 32u;
  const uint32_t n_kt = K32 / 32u;
  const uint32_t n_rt_total = M32 / 32u;
  const size_t sc_bytes = 2048;
  const size_t wt_bytes = (size_t) n_ct * n_kt * 2048;
  const size_t wt_al = (wt_bytes + 2047u) & ~(size_t) 2047u;
  const size_t per_row_tile = (size_t) (n_kt + n_ct) * 2048;
  if (sc_bytes + wt_al + 2048 > g_vtcm_size) return AEE_EFAILED;

  uint8_t *wA = wcache_acquire(d->ptr[1], wt_bytes, sc_bytes + per_row_tile + 2048u);
  if (!wA && wcache_used_bytes()) wcache_clear();
  const size_t wused = wA ? wcache_used_bytes() : 0u;
  const size_t weight_used = wA ? wused : wt_al;
  if (sc_bytes + weight_used + per_row_tile > g_vtcm_size) return AEE_EFAILED;
  uint8_t *base = g_vtcm_base;
  uint8_t *v_sc = base;
  uint8_t *v_W = wA ? wA : (base + sc_bytes);
  uint8_t *v_dyn = wA ? (base + sc_bytes) : (base + sc_bytes + wt_al);
  const size_t avail = g_vtcm_size - sc_bytes - weight_used;
  uint32_t max_chunk = (uint32_t) (avail / per_row_tile);
  if (max_chunk == 0) return AEE_EFAILED;
  if (max_chunk > n_rt_total) max_chunk = n_rt_total;

  if (!wA) copy_bytes_to_vtcm(v_W, fptr(d->ptr[1]), wt_bytes);
  openhex_hmx_init_identity_scales((__fp16 *) v_sc);
  asm volatile("syncht" ::: "memory");
  const float *A = fptr(d->ptr[0]);
  const float *C = d->ptr[2] ? fptr(d->ptr[2]) : NULL;
  float *out = fptr_mut(d->ptr[3]);
  float clo, chi;
  desc_clamp(d, &clo, &chi);

  compute_res_hmx_mutex_t m;
  int use_lock2 = 0;
  if (openhex_hmx_lock(&m, &use_lock2) != 0) return AEE_EFAILED;
  for (uint32_t rt0 = 0; rt0 < n_rt_total; rt0 += max_chunk) {
    uint32_t chunk = n_rt_total - rt0;
    if (chunk > max_chunk) chunk = max_chunk;
    const uint32_t row_start = rt0 * 32u;
    uint32_t rows = M - row_start;
    if (rows > chunk * 32u) rows = chunk * 32u;
    uint8_t *v_A = v_dyn;
    uint8_t *v_out = v_A + (size_t) chunk * n_kt * 2048;
    openhex_hmx_pack_f32_act_to_fp16_tiles((__fp16 *) v_A, A + (size_t) row_start * K, rows, K);
    openhex_hmx_gemm_fp16((__fp16 *) v_out, (const __fp16 *) v_A, (const __fp16 *) v_W,
                          (const __fp16 *) v_sc, chunk, n_ct, n_kt);
    openhex_hmx_unpack_tiles_f32(out, (const __fp16 *) v_out, rows, N, N32, N, 0, NULL, NULL, C,
                                 clo, chi);
  }
  openhex_hmx_unlock(&m, use_lock2);
  return AEE_SUCCESS;
}

static int op_pack_conv_qdq(const openhex_htp_desc_t *d) {
  if (!g_tail_vtcm && g_vtcm_base) {
    size_t tail_reserve = (size_t) d->attrs[7];
    if (tail_reserve == 0u) tail_reserve = 1605632u;
    tail_reserve = (tail_reserve + 2047u) & ~(size_t) 2047u;
    if (g_vtcm_size > tail_reserve + (3u * 1024u * 1024u)) {
      g_tail_vtcm = g_vtcm_base;
      g_vtcm_base += tail_reserve;
      g_vtcm_size -= tail_reserve;
      wcache_clear();
    }
  }
  const uint32_t Cout = (uint32_t) d->attrs[0];
  const uint32_t K = (uint32_t) d->attrs[1];
  const uint32_t Cin = (uint32_t) d->attrs[2];
  const uint32_t KH = (uint32_t) d->attrs[3];
  const uint32_t KW = (uint32_t) d->attrs[4];
  const int tap_major = (int) d->attrs[5];
  const int trans_w = (int) d->attrs[6];
  if (!Cout || !K || !d->ptr[0] || !d->ptr[1] || !d->ptr[2]) return AEE_EBADPARM;
  const uint32_t n_kt = tap_major ? (KH * KW * ((Cin + 31u) / 32u)) : ((K + 31u) / 32u);
  const uint32_t n_groups = (n_kt + 63u) / 64u;
  const uint32_t n_col_real = (Cout + 31u) / 32u;
  const uint32_t n_col = n_col_real;
  const size_t tiles_bytes = (size_t) n_col * n_kt * 1024u;
  const size_t l1_bytes = (size_t) n_col * n_groups * 32u * sizeof(int32_t);
  const size_t off_l1 = (tiles_bytes + 127u) & ~(size_t) 127u;
  const size_t off_sum = (off_l1 + l1_bytes + 127u) & ~(size_t) 127u;
  const size_t off_wscale = (off_sum + l1_bytes + 127u) & ~(size_t) 127u;
  const size_t total_bytes = off_wscale + (size_t) n_col * 32u * sizeof(float);
  uint8_t *tiles = (uint8_t *) (uintptr_t) d->ptr[1];
  int32_t *l1 = (int32_t *) (tiles + off_l1);
  int32_t *sum = (int32_t *) (tiles + off_sum);
  float *wscale = (float *) (tiles + off_wscale);
  const int8_t *w = (const int8_t *) (uintptr_t) d->ptr[0];
  const float *w_scale = fptr(d->ptr[2]);
  openhex_qdq_pack_conv_w_direct(tiles, l1, sum, wscale, w, w_scale, Cout, K,
                                 Cin, KH, KW, tap_major, trans_w);
  cache_flush(d->ptr[1], total_bytes);
  return AEE_SUCCESS;
}

typedef struct {
  uint8_t *act;
  const uint8_t *x_q;
  uint8_t *rows_ptr[4];
  uint32_t row_stride;
  uint32_t Cin, H, W, KH, KW, K, n_kt;
  uint32_t OH, OW, sh, sw, pt, pl, pr;
  uint32_t row_base, batch_rows, oh0, nrows;
  uint8_t pad;
  const uint32_t *tap_off;
} QdqConvPackArgs;

static const uint8_t __attribute__((aligned(128))) g_qdq_idx128[128] = {
  0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,
  32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,
  64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,
  96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127
};

static inline void qdq_copy_row_off64(uint8_t *row, const uint8_t *src, uint32_t W,
                                      HVX_Vector mask0, HVX_Vector padk0,
                                      HVX_Vector maskt, HVX_Vector padkt,
                                      HVX_Vector vpadb) {
  HVX_Vector raw = hvx_vmemu(src);
  raw = Q6_V_vor_VV(Q6_V_vand_VV(raw, mask0), padk0);
  *((HVX_Vector *) row) = Q6_V_valign_VVR(raw, vpadb, 64);
  if (W > 64u) {
    const uint8_t *sp = src + 64u;
    uint8_t *dp = row + 128u;
    uint32_t rem = W - 64u;
    while (rem >= 128u) {
      *((HVX_Vector *) dp) = hvx_vmemu(sp);
      sp += 128u; dp += 128u; rem -= 128u;
    }
    if (rem) {
      raw = hvx_vmemu(sp);
      raw = Q6_V_vor_VV(Q6_V_vand_VV(raw, maskt), padkt);
      *((HVX_Vector *) dp) = raw;
    }
  }
}

static void qdq_conv_pack_worker(unsigned int nth, unsigned int wi, void *data) {
  const QdqConvPackArgs *a = (const QdqConvPackArgs *) data;
  const uint32_t o0 = a->oh0 + (a->nrows * wi) / nth;
  const uint32_t o1 = a->oh0 + (a->nrows * (wi + 1u)) / nth;
  if (o0 >= o1) return;
  uint8_t *rows = a->rows_ptr[wi & 3u];
  const uint32_t KHi = a->KH, Cini = a->Cin;
  const uint32_t W_i = a->W;
  const HVX_Vector vpadb = Q6_Vb_vsplat_R((int32_t) a->pad);
  const HVX_Vector vzero = Q6_V_vzero();
  const HVX_Vector vallff = Q6_V_vsplat_R(0xFFFFFFFF);
  const HVX_Vector vidx = *(const HVX_Vector *) g_qdq_idx128;
  const uint32_t n0 = (W_i < 128u) ? W_i : 128u;
  HVX_Vector mask0, padk0, maskt, padkt;
  if (n0 >= 128u) {
    mask0 = vallff;
  } else {
    const HVX_VectorPred q = Q6_Q_vcmp_gt_VubVub(Q6_Vb_vsplat_R((int32_t) n0), vidx);
    mask0 = Q6_V_vmux_QVV(q, vallff, vzero);
  }
  padk0 = Q6_V_vand_VV(vpadb, Q6_V_vxor_VV(vallff, mask0));
  const uint32_t nt = (W_i > 64u) ? ((W_i - 64u) & 127u) : 0u;
  if (nt == 0u) {
    maskt = vzero;
  } else {
    const HVX_VectorPred q = Q6_Q_vcmp_gt_VubVub(Q6_Vb_vsplat_R((int32_t) nt), vidx);
    maskt = Q6_V_vmux_QVV(q, vallff, vzero);
  }
  padkt = Q6_V_vand_VV(vpadb, Q6_V_vxor_VV(vallff, maskt));
  const uint32_t row_blocks = (64u + W_i + 127u) / 128u;
  qdq_fill_bytes_hvx(rows, a->pad, (size_t) Cini * KHi * a->row_stride);
  asm volatile("syncht" ::: "memory");
  for (uint32_t oh = o0; oh < o1; ++oh) {
    uint32_t pos_lo = a->row_base;
    const uint32_t row_start = oh * a->OW;
    if (row_start > pos_lo) pos_lo = row_start;
    uint32_t pos_hi = a->row_base + a->batch_rows;
    const uint32_t row_end = row_start + a->OW;
    if (row_end < pos_hi) pos_hi = row_end;
    if (pos_lo >= pos_hi) continue;
    for (uint32_t ci = 0; ci < Cini; ++ci) {
      for (uint32_t kh = 0; kh < KHi; ++kh) {
        uint8_t *rowp = rows + (size_t) (ci * KHi + kh) * a->row_stride;
        const int32_t ih_i = (int32_t) (oh * a->sh + kh) - (int32_t) a->pt;
        const bool valid_h = (ih_i >= 0 && ih_i < (int32_t) a->H);
        if (valid_h) {
          const uint8_t *src = a->x_q + (((size_t) ci * a->H + (size_t) ih_i) * a->W);
          qdq_copy_row_off64(rowp, src, W_i, mask0, padk0, maskt, padkt, vpadb);
        } else {
          for (uint32_t b = 0; b < row_blocks; ++b)
            *((HVX_Vector *) (rowp + (size_t) b * 128u)) = vpadb;
        }
      }
    }
    uint32_t pos = pos_lo;
    while (pos < pos_hi) {
      const uint32_t rt = (pos - a->row_base) >> 6;
      uint32_t row_off = (pos - a->row_base) & 63u;
      uint32_t len = pos_hi - pos;
      if (len > 64u) len = 64u;
      if (len > 64u - row_off) len = 64u - row_off;
      const uint32_t ow = pos - row_start;
      const uint8_t *base_tap =
          rows + CONV_PAD_OFF + (size_t) (ow * a->sw) - a->pl;
      uint8_t *tiles_rt = a->act + (size_t) rt * a->n_kt * 2048u;
      openhex_qdq_pack_segment_a(tiles_rt, base_tap, a->tap_off, a->K, a->sw,
                                 row_off, len, a->pad);
      pos += len;
    }
  }
  asm volatile("syncht" ::: "memory");
}

static inline void qdq_copy_row_compact(uint8_t *dst, const uint8_t *src,
                                         uint32_t W, uint8_t pad);
static inline void qdq_copy_rows_compact(uint8_t *dst, uint32_t dst_stride,
                                          const uint8_t *src, uint32_t src_stride,
                                          uint32_t rows, uint32_t W, uint8_t pad);
static inline void qdq_copy_row_compact(uint8_t *dst, const uint8_t *src,
                                         uint32_t W, uint8_t pad) {
  const HVX_Vector vpad = Q6_Vb_vsplat_R(pad);
  uint32_t done = 0;
  for (; done + 128u <= W; done += 128u) {
    hvx_vmemu(dst + done) = hvx_vmemu(src + done);
  }
  const uint32_t rem = W - done;
  if (rem) {
    HVX_Vector raw = hvx_vmemu(src + done);
    const HVX_Vector idxv = *(const HVX_Vector *) g_qdq_idx128;
    const HVX_VectorPred q = Q6_Q_vcmp_gt_VubVub(Q6_Vb_vsplat_R((int32_t) rem), idxv);
    raw = Q6_V_vmux_QVV(q, raw, vpad);
    hvx_vec_store_u(dst + done, rem, raw);
  }
}

static inline void qdq_copy_rows_compact(uint8_t *dst, uint32_t dst_stride,
                                          const uint8_t *src, uint32_t src_stride,
                                          uint32_t rows, uint32_t W, uint8_t pad) {
  if (W == 0u || rows == 0u) return;
  const HVX_Vector vpad = Q6_Vb_vsplat_R(pad);
  const HVX_Vector idxv = *(const HVX_Vector *) g_qdq_idx128;
  if (W < 128u) {
    const HVX_VectorPred q = Q6_Q_vcmp_gt_VubVub(Q6_Vb_vsplat_R((int32_t) W), idxv);
    uint32_t r = 0;
    for (; r + 4u < rows; r += 4u) {
      const HVX_Vector a0 = hvx_vmemu(src + (size_t) (r + 0u) * src_stride);
      const HVX_Vector a1 = hvx_vmemu(src + (size_t) (r + 1u) * src_stride);
      const HVX_Vector a2 = hvx_vmemu(src + (size_t) (r + 2u) * src_stride);
      const HVX_Vector a3 = hvx_vmemu(src + (size_t) (r + 3u) * src_stride);
      const HVX_Vector b0 = Q6_V_vmux_QVV(q, a0, vpad);
      const HVX_Vector b1 = Q6_V_vmux_QVV(q, a1, vpad);
      const HVX_Vector b2 = Q6_V_vmux_QVV(q, a2, vpad);
      const HVX_Vector b3 = Q6_V_vmux_QVV(q, a3, vpad);
      hvx_vmemu(dst + (size_t) (r + 0u) * dst_stride) = b0;
      hvx_vmemu(dst + (size_t) (r + 1u) * dst_stride) = b1;
      hvx_vmemu(dst + (size_t) (r + 2u) * dst_stride) = b2;
      hvx_vmemu(dst + (size_t) (r + 3u) * dst_stride) = b3;
    }
    for (; r + 1u < rows; ++r) {
      const HVX_Vector a = hvx_vmemu(src + (size_t) r * src_stride);
      hvx_vmemu(dst + (size_t) r * dst_stride) = Q6_V_vmux_QVV(q, a, vpad);
    }
    {
      const HVX_Vector a = hvx_vmemu(src + (size_t) r * src_stride);
      const HVX_Vector b = Q6_V_vmux_QVV(q, a, vpad);
      hvx_vec_store_u(dst + (size_t) r * dst_stride, W, b);
    }
    return;
  }
  const bool compact_out = (dst_stride == W);
  for (uint32_t r = 0; r < rows; ++r) {
    const uint8_t *sr = src + (size_t) r * src_stride;
    uint8_t *dr = dst + (size_t) r * dst_stride;
    uint32_t i = 0;
    for (; i + 128u <= W; i += 128u) {
      hvx_vmemu(dr + i) = hvx_vmemu(sr + i);
    }
    if (i < W) {
      const uint32_t rem = W - i;
      HVX_Vector raw = hvx_vmemu(sr + i);
      if (r + 1u < rows && compact_out) {
        hvx_vmemu(dr + i) = raw;
      } else {
        if (!compact_out) {
          const HVX_VectorPred q = Q6_Q_vcmp_gt_VubVub(Q6_Vb_vsplat_R((int32_t) rem), idxv);
          raw = Q6_V_vmux_QVV(q, raw, vpad);
        }
        if (r + 1u < rows) hvx_vmemu(dr + i) = raw;
        else hvx_vec_store_u(dr + i, rem, raw);
      }
    }
  }
}

// Compact rows from a padded-stride source into contiguous rows through a
// scratch buffer. Forward full-vector stores into the scratch are overwritten
// by the following row, avoiding per-row masked stores.
static inline void qdq_copy_rows_compact_tmp(uint8_t *dst, const uint8_t *src,
                                             uint32_t src_stride, uint32_t rows,
                                             uint32_t W, uint8_t *tmp) {
  if (W == 0u || rows == 0u) return;
  if (W >= 128u) {
    qdq_copy_rows_compact(dst, W, src, src_stride, rows, W, 0);
    return;
  }
  for (uint32_t r = 0; r < rows; ++r) {
    hvx_vmemu(tmp + (size_t) r * W) =
        hvx_vmemu(src + (size_t) r * src_stride);
  }
  const size_t n = (size_t) rows * W;
  size_t i = 0;
  for (; i + 128u <= n; i += 128u) hvx_vmemu(dst + i) = hvx_vmemu(tmp + i);
  if (i < n) hvx_vec_store_u(dst + i, (uint32_t) (n - i), hvx_vmemu(tmp + i));
}

typedef struct {
  uint8_t *plane;
  const uint8_t *x_q;
  uint32_t Cin, H, W, pt, pl, PR, Hpad, chan_stride;
  uint8_t pad;
} QdqPlaneBuildArgs;

static void qdq_plane_build_worker(unsigned int nth, unsigned int wi, void *data) {
  const QdqPlaneBuildArgs *a = (const QdqPlaneBuildArgs *) data;
  const uint32_t c0 = (a->Cin * wi) / nth;
  const uint32_t c1 = (a->Cin * (wi + 1u)) / nth;
  for (uint32_t ci = c0; ci < c1; ++ci) {
    uint8_t *pp = a->plane + (size_t) ci * a->chan_stride;
    qdq_fill_bytes_hvx(pp, a->pad, a->chan_stride);
    const uint8_t *src = a->x_q + (size_t) ci * a->H * a->W;
    qdq_copy_rows_compact(pp + (size_t) a->pt * a->PR + a->pl, a->PR,
                          src, a->W, a->H, a->W, a->pad);
  }
  asm volatile("syncht" ::: "memory");
}

typedef struct {
  uint8_t *act;
  const uint8_t *plane;
  const uint32_t *tap_off;
  uint32_t K, n_kt, row_base, n_rt_batch, S_pad;
  uint8_t pad;
} QdqPlanePackArgs;

static void qdq_plane_pack_worker(unsigned int nth, unsigned int wi, void *data) {
  const QdqPlanePackArgs *a = (const QdqPlanePackArgs *) data;
  const uint32_t kt0 = (a->n_kt * wi) / nth;
  const uint32_t kt1 = (a->n_kt * (wi + 1u)) / nth;
  if (kt0 >= kt1) return;
  for (uint32_t rt = 0; rt < a->n_rt_batch; ++rt) {
    const uint32_t pos = a->row_base + rt * 64u;
    if (pos >= a->S_pad) break;
    uint32_t len = a->S_pad - pos;
    if (len > 64u) len = 64u;
    uint8_t *tiles_rt = a->act + (size_t) rt * a->n_kt * 2048u;
    openhex_qdq_pack_segment_a_range(tiles_rt, a->plane + pos, a->tap_off,
                                     a->K, 1u, 0u, len, a->pad, kt0, kt1);
  }
  asm volatile("syncht" ::: "memory");
}

typedef struct {
  int32_t s0, off0, s1, off1, m, zpoff, clo, chi;
  uint32_t sh, rsh;
} QdqConvAddFix;

static int qdq_conv_add_fix_from_params(const float *params, int mode,
                                        QdqConvAddFix *fx) {
  const int B = mode ? 1 : 2;
  const float s0 = params[0], o0 = params[1];
  const float s1 = mode ? 0.0f : params[2];
  const float o1 = mode ? 0.0f : params[3];
  const float inv = params[2 * B];
  const float zp = params[2 * B + 1];
  if (!(s0 >= 0.0f) || !(s1 >= 0.0f) || !(inv > 0.0f) || !(zp >= 0.0f)) return 0;
  const float F = 1048576.0f;
  const float fs0 = s0 * F, fs1 = s1 * F;
  const float fo0 = o0 * F, fo1 = o1 * F;
  if (!(fs0 < 1.0e9f) || !(fs1 < 1.0e9f)) return 0;
  if (!(fo0 > -1.0e9f && fo0 < 1.0e9f) || !(fo1 > -1.0e9f && fo1 < 1.0e9f)) return 0;
  const float K = inv / F;
  if (!(K > 1.0e-9f)) return 0;
  float v = 30000.0f / K;
  int E = 0;
  while (E < 40 && v > 2.0f) { v *= 0.5f; ++E; }
  if (E < 0) E = 0;
  int sh = (E <= 22) ? E : 22;
  int rsh = E - sh;
  float mf = K * (float) (1ULL << E);
  int32_t m = (int32_t) (mf + 0.5f);
  if (m < 1) m = 1;
  if (m > 30000) m = 30000;
  if (sh < 1) return 0;
  const float invK = 1.0f / K;
  const float lo_f = (-2.0f - zp) * invK;
  const float hi_f = (257.0f - zp) * invK;
  if (!(lo_f > -1.0e9f && hi_f < 1.0e9f) || lo_f >= hi_f) return 0;
  int32_t lo = (int32_t) lo_f; if ((float) lo > lo_f) lo--;
  int32_t hi = (int32_t) hi_f; if ((float) hi < hi_f) hi++;
  const float zp_sc = zp * (float) (1u << sh);
  double max_a = (double) (lo < 0 ? -(int64_t) lo : (int64_t) lo);
  double max_b = (double) (hi < 0 ? -(int64_t) hi : (int64_t) hi);
  if (max_b > max_a) max_a = max_b;
  max_a = (max_a / (double) (1u << rsh)) + 2.0;
  const double max_prod = max_a * (double) m + (double) zp_sc +
                          (double) (1u << (sh - 1));
  if (!(max_prod < 2.0e9)) return 0;
  fx->s0 = (int32_t) (fs0 + 0.5f);
  fx->s1 = (int32_t) (fs1 + 0.5f);
  fx->off0 = (int32_t) (fo0 + (fo0 >= 0.0f ? 0.5f : -0.5f));
  fx->off1 = (int32_t) (fo1 + (fo1 >= 0.0f ? 0.5f : -0.5f));
  fx->m = m; fx->sh = (uint32_t) sh; fx->rsh = (uint32_t) rsh;
  fx->zpoff = (int32_t) (zp_sc + 0.5f) + (int32_t) (1u << (sh - 1));
  fx->clo = lo; fx->chi = hi;
  return 1;
}

typedef struct {
  uint8_t *act;
  const uint8_t *x;
  uint32_t H, W, OH, OW, S, sh, sw, pt, pl, KH, KW;
  uint32_t n_cb, n_kt, row_base, n_rt_batch;
  uint8_t pad;
} QdqBlkPackArgs;

static inline HVX_Vector qdq_blk_load_pix(const uint8_t *x, uint32_t n_cb,
                                          uint32_t cb, uint32_t pin) {
  const uint32_t blk = pin >> 6, pb = pin & 63u;
  const uint8_t *base = x + (((size_t) blk * n_cb + cb) << 11);
  if (pb <= 60u) return hvx_vmemu(base + (size_t) pb * 32u);
  const HVX_Vector v = *(const HVX_Vector *) (base + 60u * 32u);
  return Q6_V_vror_VR(v, (int32_t) ((pb - 60u) * 32u));
}

static __attribute__((noinline)) void qdq_blk_pack_s1_worker(
    unsigned int nth, unsigned int wi, void *data) {
  const QdqBlkPackArgs *a = (const QdqBlkPackArgs *) data;
  const uint32_t total = a->n_rt_batch * a->n_kt;
  const uint32_t t0 = (total * wi) / nth;
  const uint32_t t1 = (total * (wi + 1u)) / nth;
  if (t0 >= t1) return;
  const HVX_Vector vpad = Q6_Vb_vsplat_R((int32_t) a->pad);
  const uint32_t OW = a->OW, W = a->W, H = a->H, n_cb = a->n_cb;
  const int32_t sh = (int32_t) a->sh;
  const int32_t ih_off = -(int32_t) a->pt;
  const int32_t iw_off = -(int32_t) a->pl;
  uint32_t rt = t0 / a->n_kt;
  uint32_t kt = t0 - rt * a->n_kt;
  uint32_t tap = kt / n_cb;
  uint32_t cb = kt - tap * n_cb;
  uint32_t kh = tap / a->KW;
  uint32_t kw = tap - kh * a->KW;
  uint32_t base_p = a->row_base + rt * 64u;
  uint32_t base_oh = base_p / OW;
  uint32_t base_ow = base_p - base_oh * OW;
  for (uint32_t task = t0; task < t1; ++task) {
    uint8_t *dst = a->act + ((size_t) rt * a->n_kt + kt) * 2048u;
    uint32_t rem = 64u, j0 = 0u;
    uint32_t cur_oh = base_oh, cur_ow = base_ow;
    const int32_t kh_off = (int32_t) kh + ih_off;
    const int32_t kw_off = (int32_t) kw + iw_off;
    while (rem > 0u) {
      uint32_t seg = OW - cur_ow;
      if (seg > rem) seg = rem;
      uint8_t *dg = dst + (size_t) j0 * 32u;
      const int32_t ih = (int32_t) cur_oh * sh + kh_off;
      if (ih < 0 || ih >= (int32_t) H) {
        for (uint32_t g = 0; g < (seg >> 2); ++g)
          *(HVX_Vector *) (dg + (size_t) g * 128u) = vpad;
      } else {
        const int32_t iw_first = (int32_t) cur_ow + kw_off;
        int32_t t_lo = (iw_first < 0) ? -iw_first : 0;
        int32_t t_hi = (int32_t) seg;
        const int32_t lim = (int32_t) W - iw_first;
        if (lim < t_hi) t_hi = lim;
        if (t_hi < 0) t_hi = 0;
        if (t_lo > (int32_t) seg) t_lo = (int32_t) seg;
        const uint32_t ng = seg >> 2;
        if (t_lo >= t_hi) {
          for (uint32_t g = 0; g < ng; ++g)
            *(HVX_Vector *) (dg + (size_t) g * 128u) = vpad;
        } else {
          uint32_t gs = ((uint32_t) t_lo + 3u) >> 2;
          uint32_t ge = (uint32_t) t_hi >> 2;
          if (gs > ng) gs = ng;
          if (ge > ng) ge = ng;
          for (uint32_t g = 0; g < gs; ++g) {
            uint8_t *gp = dg + (size_t) g * 128u;
            for (uint32_t k = 0; k < 4u; ++k) {
              const uint32_t t = g * 4u + k;
              HVX_Vector v = vpad;
              if (t >= (uint32_t) t_lo && t < (uint32_t) t_hi) {
                const uint32_t pin = (uint32_t) ih * W +
                                     (uint32_t) (iw_first + (int32_t) t);
                v = qdq_blk_load_pix(a->x, n_cb, cb, pin);
              }
              hvx_vec_store_u(gp + k * 32u, 32u, v);
            }
          }
          if (gs < ge) {
            uint32_t pin = (uint32_t) ih * W +
                           (uint32_t) (iw_first + (int32_t) (gs * 4u));
            uint8_t *dp = dg + (size_t) gs * 128u;
            uint32_t remg = ge - gs;
            while (remg > 0u) {
              const uint32_t pb = pin & 63u;
              if (pb <= 60u) {
                uint32_t n = ((60u - pb) >> 2) + 1u;
                if (n > remg) n = remg;
                const uint8_t *sp = a->x +
                    (((size_t) (pin >> 6) * n_cb + cb) << 11) +
                    (size_t) pb * 32u;
                if ((pb & 3u) == 0u) {
                  for (uint32_t i = 0; i < n; ++i)
                    *(HVX_Vector *) (dp + (size_t) i * 128u) =
                        *(const HVX_Vector *) (sp + (size_t) i * 128u);
                } else {
                  for (uint32_t i = 0; i < n; ++i)
                    *(HVX_Vector *) (dp + (size_t) i * 128u) =
                        hvx_vmemu(sp + (size_t) i * 128u);
                }
                pin += n * 4u;
                dp += (size_t) n * 128u;
                remg -= n;
              } else {
                for (uint32_t k = 0; k < 4u; ++k) {
                  const uint32_t pin2 = pin + k;
                  const HVX_Vector v = qdq_blk_load_pix(a->x, n_cb, cb, pin2);
                  hvx_vec_store_u(dp + k * 32u, 32u, v);
                }
                pin += 4u;
                dp += 128u;
                remg -= 1u;
              }
            }
          }
          for (uint32_t g = ge; g < ng; ++g) {
            uint8_t *gp = dg + (size_t) g * 128u;
            for (uint32_t k = 0; k < 4u; ++k) {
              const uint32_t t = g * 4u + k;
              HVX_Vector v = vpad;
              if (t >= (uint32_t) t_lo && t < (uint32_t) t_hi) {
                const uint32_t pin = (uint32_t) ih * W +
                                     (uint32_t) (iw_first + (int32_t) t);
                v = qdq_blk_load_pix(a->x, n_cb, cb, pin);
              }
              hvx_vec_store_u(gp + k * 32u, 32u, v);
            }
          }
        }
      }
      j0 += seg;
      rem -= seg;
      cur_ow += seg;
      if (cur_ow >= OW) { cur_ow -= OW; ++cur_oh; }
    }
    ++kt;
    if (kt == a->n_kt) {
      kt = 0; tap = 0; cb = 0; kh = 0; kw = 0;
      ++rt;
      base_p += 64u;
      base_ow += 64u;
      while (base_ow >= OW) { base_ow -= OW; ++base_oh; }
    } else {
      ++cb;
      if (cb == n_cb) {
        cb = 0; ++tap; ++kw;
        if (kw == a->KW) { kw = 0; ++kh; }
      }
    }
  }
  asm volatile("syncht" ::: "memory");
}

static __attribute__((noinline)) void qdq_blk_pack_s1_any_worker(
    unsigned int nth, unsigned int wi, void *data) {
  const QdqBlkPackArgs *a = (const QdqBlkPackArgs *) data;
  const uint32_t total = a->n_rt_batch * a->n_kt;
  const uint32_t t0 = (total * wi) / nth;
  const uint32_t t1 = (total * (wi + 1u)) / nth;
  if (t0 >= t1) return;
  const HVX_Vector vpad = Q6_Vb_vsplat_R((int32_t) a->pad);
  const uint32_t OW = a->OW, W = a->W, H = a->H, n_cb = a->n_cb;
  const int32_t sh = (int32_t) a->sh;
  const int32_t ih_off = -(int32_t) a->pt;
  const int32_t iw_off = -(int32_t) a->pl;
  uint32_t rt = t0 / a->n_kt;
  uint32_t kt = t0 - rt * a->n_kt;
  uint32_t tap = kt / n_cb;
  uint32_t cb = kt - tap * n_cb;
  uint32_t kh = tap / a->KW;
  uint32_t kw = tap - kh * a->KW;
  uint32_t base_p = a->row_base + rt * 64u;
  uint32_t base_oh = base_p / OW;
  uint32_t base_ow = base_p - base_oh * OW;
  for (uint32_t task = t0; task < t1; ++task) {
    uint8_t *dst = a->act + ((size_t) rt * a->n_kt + kt) * 2048u;
    uint32_t rem = 64u, j0 = 0u;
    uint32_t cur_oh = base_oh, cur_ow = base_ow;
    const int32_t kh_off = (int32_t) kh + ih_off;
    const int32_t kw_off = (int32_t) kw + iw_off;
    while (rem > 0u) {
      uint32_t seg = OW - cur_ow;
      if (seg > rem) seg = rem;
      uint8_t *dg = dst + (size_t) j0 * 32u;
      const int32_t ih = (int32_t) cur_oh * sh + kh_off;
      if (ih < 0 || ih >= (int32_t) H) {
        uint32_t t = 0;
        for (; t + 4u <= seg; t += 4u)
          hvx_vec_store_u(dg + (size_t) t * 32u, 128u, vpad);
        for (; t < seg; ++t)
          hvx_vec_store_u(dg + (size_t) t * 32u, 32u, vpad);
      } else {
        const int32_t iw_first = (int32_t) cur_ow + kw_off;
        uint32_t t = 0;
        for (; t + 4u <= seg; t += 4u) {
          uint8_t *gp = dg + (size_t) t * 32u;
          const int32_t iw = iw_first + (int32_t) t;
          if (iw >= 0 && iw + 3 < (int32_t) W) {
            const uint32_t pin = (uint32_t) ih * W + (uint32_t) iw;
            const uint32_t pb = pin & 63u;
            if (pb <= 60u) {
              const uint32_t blk = pin >> 6;
              const uint8_t *sp = a->x +
                  (((size_t) blk * n_cb + cb) << 11) + (size_t) pb * 32u;
              const HVX_Vector v = hvx_vmemu(sp);
              if ((((size_t) gp) & 127u) == 0u)
                *(HVX_Vector *) gp = v;
              else
                hvx_vec_store_u(gp, 128u, v);
              continue;
            }
          }
          for (uint32_t k = 0; k < 4u; ++k) {
            const int32_t iwk = iw + (int32_t) k;
            HVX_Vector v = vpad;
            if (iwk >= 0 && iwk < (int32_t) W) {
              const uint32_t pin = (uint32_t) ih * W + (uint32_t) iwk;
              v = qdq_blk_load_pix(a->x, n_cb, cb, pin);
            }
            hvx_vec_store_u(gp + k * 32u, 32u, v);
          }
        }
        for (; t < seg; ++t) {
          const int32_t iwk = iw_first + (int32_t) t;
          HVX_Vector v = vpad;
          if (iwk >= 0 && iwk < (int32_t) W) {
            const uint32_t pin = (uint32_t) ih * W + (uint32_t) iwk;
            v = qdq_blk_load_pix(a->x, n_cb, cb, pin);
          }
          hvx_vec_store_u(dg + (size_t) t * 32u, 32u, v);
        }
      }
      j0 += seg;
      rem -= seg;
      cur_ow += seg;
      if (cur_ow >= OW) { cur_ow -= OW; ++cur_oh; }
    }
    ++kt;
    if (kt == a->n_kt) {
      kt = 0; tap = 0; cb = 0; kh = 0; kw = 0;
      ++rt;
      base_p += 64u;
      base_ow += 64u;
      while (base_ow >= OW) { base_ow -= OW; ++base_oh; }
    } else {
      ++cb;
      if (cb == n_cb) {
        cb = 0; ++tap; ++kw;
        if (kw == a->KW) { kw = 0; ++kh; }
      }
    }
  }
  asm volatile("syncht" ::: "memory");
}

static void qdq_blk_pack_worker(unsigned int nth, unsigned int wi, void *data) {
  const QdqBlkPackArgs *a = (const QdqBlkPackArgs *) data;
  const uint32_t total = a->n_rt_batch * a->n_kt;
  const uint32_t t0 = (total * wi) / nth;
  const uint32_t t1 = (total * (wi + 1u)) / nth;
  const HVX_Vector vpad = Q6_Vb_vsplat_R((int32_t) a->pad);
  uint8_t lmb[4][128] __attribute__((aligned(128)));
  memset(lmb, 0, sizeof(lmb));
  for (uint32_t k = 0; k < 4u; ++k)
    for (uint32_t b = 0; b < 32u; ++b) lmb[k][k * 32u + b] = 0xFFu;
  const HVX_Vector vlm0 = *(const HVX_Vector *) lmb[0];
  const HVX_Vector vlm1 = *(const HVX_Vector *) lmb[1];
  const HVX_Vector vlm2 = *(const HVX_Vector *) lmb[2];
  const HVX_Vector vlm3 = *(const HVX_Vector *) lmb[3];
  const HVX_Vector vlm[4] = {vlm0, vlm1, vlm2, vlm3};
  uint32_t rt = t0 / a->n_kt;
  uint32_t kt = t0 - rt * a->n_kt;
  uint32_t tap = kt / a->n_cb;
  uint32_t cb = kt - tap * a->n_cb;
  uint32_t kh = tap / a->KW;
  uint32_t kw = tap - kh * a->KW;
  const uint32_t doh = 64u / a->OW;
  const uint32_t dow = 64u - doh * a->OW;
  uint32_t base_p = a->row_base + rt * 64u;
  uint32_t base_oh = base_p / a->OW;
  uint32_t base_ow = base_p - base_oh * a->OW;
  for (uint32_t task = t0; task < t1; ++task) {
    uint8_t *dst = a->act + ((size_t) rt * a->n_kt + kt) * 2048u;
    const uint32_t obase = a->row_base + rt * 64u;
    uint32_t oh = base_oh;
    uint32_t ow = base_ow;
    for (uint32_t j0 = 0; j0 < 64u; j0 += 4u) {
      const uint32_t pout = obase + j0;
      if (pout >= a->S) {
        *(HVX_Vector *) (dst + (size_t) j0 * 32u) = vpad;
        continue;
      }
      int handled = 0;
      if (ow + 3u < a->OW && pout + 3u < a->S) {
        const int32_t ih = (int32_t) (oh * a->sh + kh) - (int32_t) a->pt;
        const int32_t iw0 = (int32_t) (ow * a->sw + kw) - (int32_t) a->pl;
        if (ih < 0 || ih >= (int32_t) a->H) {
          *(HVX_Vector *) (dst + (size_t) j0 * 32u) = vpad;
          handled = 1;
        } else if (a->sw == 1u) {
          if (iw0 >= 0 && iw0 + 3 < (int32_t) a->W) {
            const uint32_t pin = (uint32_t) ih * a->W + (uint32_t) iw0;
            const uint32_t pb = pin & 63u;
            if (pb <= 60u) {
              const uint8_t *src = a->x +
                  (((size_t) (pin >> 6) * a->n_cb + cb) * 2048u) + (size_t) pb * 32u;
              HVX_Vector v;
              if ((pb & 3u) == 0u) v = *(const HVX_Vector *) src;
              else v = hvx_vmemu(src);
              *(HVX_Vector *) (dst + (size_t) j0 * 32u) = v;
              handled = 1;
            }
          } else if (iw0 + 3 < 0 || iw0 >= (int32_t) a->W) {
            *(HVX_Vector *) (dst + (size_t) j0 * 32u) = vpad;
            handled = 1;
          }
        } else {
          if (iw0 >= 0 && iw0 + 6 < (int32_t) a->W) {
            const uint32_t pin = (uint32_t) ih * a->W + (uint32_t) iw0;
            const uint32_t pb = pin & 63u;
            if (pb <= 56u) {
              const uint8_t *src = a->x +
                  (((size_t) (pin >> 6) * a->n_cb + cb) * 2048u) + (size_t) pb * 32u;
              const HVX_Vector v0 = hvx_vmemu(src);
              const HVX_Vector v1 = hvx_vmemu(src + 128u);
              *(HVX_Vector *) (dst + (size_t) j0 * 32u) =
                  Q6_V_lo_W(Q6_W_vdeal_VVR(v1, v0, -32));
              handled = 1;
            }
          } else if (iw0 + 6 < 0 || iw0 >= (int32_t) a->W) {
            *(HVX_Vector *) (dst + (size_t) j0 * 32u) = vpad;
            handled = 1;
          }
        }
      }
      if (!handled) {
        HVX_Vector raw = vpad;
        uint32_t ohk = oh, owk = ow;
        for (uint32_t k = 0; k < 4u; ++k) {
          const uint32_t p = pout + k;
          if (p < a->S) {
            const int32_t ihk = (int32_t) (ohk * a->sh + kh) - (int32_t) a->pt;
            const int32_t iwk = (int32_t) (owk * a->sw + kw) - (int32_t) a->pl;
            if (!(ihk < 0 || ihk >= (int32_t) a->H ||
                  iwk < 0 || iwk >= (int32_t) a->W)) {
              const uint32_t pin = (uint32_t) ihk * a->W + (uint32_t) iwk;
              const uint32_t pb = pin & 63u;
              const uint32_t slot = pb & 3u;
              const uint8_t *blk = a->x +
                  (((size_t) (pin >> 6) * a->n_cb + cb) * 2048u);
              const HVX_Vector vg = *(const HVX_Vector *)
                  (blk + (size_t) (pb & ~3u) * 32u);
              HVX_Vector vp = Q6_V_vror_VR(vg, (int32_t) (slot * 32u));
              vp = Q6_V_vror_VR(vp, (int32_t) (((4u - k) & 3u) * 32u));
              raw = Q6_V_vor_VV(raw, Q6_V_vand_VV(vp, vlm[k]));
            }
          }
          if (++owk == a->OW) { owk = 0; ++ohk; }
        }
        *(HVX_Vector *) (dst + (size_t) j0 * 32u) = raw;
      }
      ow += 4u;
      while (ow >= a->OW) { ow -= a->OW; oh++; }
    }
    ++kt;
    if (kt == a->n_kt) {
      kt = 0; tap = 0; cb = 0; kh = 0; kw = 0;
      ++rt;
      base_ow += dow;
      base_oh += doh;
      if (base_ow >= a->OW) { base_ow -= a->OW; ++base_oh; }
    } else {
      ++cb;
      if (cb == a->n_cb) {
        cb = 0; ++tap; ++kw;
        if (kw == a->KW) { kw = 0; ++kh; }
      }
    }
  }
  asm volatile("syncht" ::: "memory");
}

// Fixed-scale QDQ INT8 conv (group=1, batch=1, dilation=1, stride 1/2).
// Direct orientation: A=uint8 activation q_x, B=int8 weight q_w.  Produces
// requantized uint8 NCHW q_y directly.
static int op_conv2d_qdq(const openhex_htp_desc_t *d) {
  const int64_t N = d->idims[0], Cin = d->idims[1], H = d->idims[2], W = d->idims[3];
  const int64_t Cout = d->odims[1], OH = d->odims[2], OW = d->odims[3];
  const int64_t CinG = d->kdims[1], KH = d->kdims[2], KW = d->kdims[3];
  const int64_t group = d->attrs[0];
  const uint32_t sh = (uint32_t) d->attrs[1], sw = (uint32_t) d->attrs[2];
  const uint32_t pt = (uint32_t) d->attrs[3], pl = (uint32_t) d->attrs[4];
  if (N != 1 || group != 1 || CinG != Cin || !g_vtcm_base) return AEE_EBADPARM;
  if (sw != 1u && sw != 2u) return AEE_EBADPARM;
  const uint32_t M = (uint32_t) Cout;
  const bool in_blocked = (d->attrs[11] & 1) != 0;
  const uint32_t K = (uint32_t) (Cin * KH * KW);
  if (!M || !K || K > CONV_MAX_K) return AEE_EBADPARM;
  const uint32_t S = (uint32_t) (OH * OW);
  if (!S) return AEE_EBADPARM;
  const bool tap_major = (d->attrs[11] & 2) != 0;
  const uint32_t n_cb_in = ((uint32_t) Cin + 31u) / 32u;
  const uint32_t n_kt = tap_major
      ? ((uint32_t) (KH * KW) * n_cb_in)
      : ((K + 31u) / 32u);
  const uint32_t K_gemm = n_kt * 32u;
  const uint32_t n_groups = (n_kt + 63u) / 64u;
  const uint32_t n_col_real = (M + 31u) / 32u;
  const uint32_t n_col_tiles = n_col_real;
  const bool is_1x1 = (KH == 1 && KW == 1 && sh == 1 && sw == 1 &&
                       pt == 0 && pl == 0 && d->attrs[5] == 0 && d->attrs[6] == 0);
  const bool cache_in = tap_major && !is_1x1 && (KH > 1 || KW > 1);
  const size_t in_bytes = cache_in
      ? ((size_t) (((size_t) H * (size_t) W + 63u) / 64u) * n_cb_in * 2048u)
      : 0u;
  const size_t in_off_extra = (in_bytes + 2047u) & ~(size_t) 2047u;
  const uint32_t pb_u = (uint32_t) d->attrs[5], pr_u = (uint32_t) d->attrs[6];
  const uint32_t plane_PR = (uint32_t) W + pl + pr_u;
  const uint32_t plane_Hpad = (uint32_t) H + pt + pb_u;
  bool plane_pack = false;
  uint32_t S_pad = S;
  uint32_t plane_chan_stride = 0;
  size_t plane_al = 0;
  if (plane_pack) {
    plane_chan_stride = (plane_Hpad * plane_PR + 256u + 127u) & ~127u;
    plane_al = ((size_t) Cin * plane_chan_stride + 2047u) & ~(size_t) 2047u;
    S_pad = (uint32_t) OH * plane_PR;
  }
  uint32_t L = d->attrs[9] > 0 ? (uint32_t) d->attrs[9] : 1u;
  if (L > 32u) L = 32u;

  const size_t tiles_bytes = (size_t) n_col_tiles * n_kt * 1024u;
  const size_t l1_bytes = (size_t) n_col_tiles * n_groups * 32u * sizeof(int32_t);
  const size_t off_l1 = (tiles_bytes + 127u) & ~(size_t) 127u;
  const size_t off_sum = (off_l1 + l1_bytes + 127u) & ~(size_t) 127u;
  const size_t off_wscale = (off_sum + l1_bytes + 127u) & ~(size_t) 127u;
  const size_t packed_bytes = off_wscale + (size_t) n_col_tiles * 32u * sizeof(float);
  const size_t packed_al = (packed_bytes + 2047u) & ~(size_t) 2047u;
  const size_t scales_rt_bytes = (size_t) n_col_tiles * n_groups * 32u * sizeof(float);
  const size_t bias_rt_bytes = (size_t) n_col_tiles * n_groups * 512u;
  const size_t biasdyn_bytes = (size_t) n_col_tiles * 32u * sizeof(float);

  uint32_t row_stride = 0;
  size_t rows_bytes = 0;
  size_t rows_al = 0;
  size_t trans_bytes = 2304u;
  size_t off_trans = 0;
  size_t off_rtscales = 0, off_rtbias = 0, off_biasdyn = 0, off_act = 0, off_out = 0;
  size_t scratch_only = 0, total_scratch = 0, plane_off = 0;
  if (plane_pack) {
    const uint32_t cands[6] = {32u, 16u, 8u, 4u, 2u, 1u};
    int found = 0;
    for (int ci_l = 0; ci_l < 6 && !found; ++ci_l) {
      const uint32_t Lc = cands[ci_l];
      const size_t o_sc = 0;
      const size_t o_rb = (o_sc + scales_rt_bytes + 255u) & ~(size_t) 255u;
      const size_t o_bd = (o_rb + bias_rt_bytes + 127u) & ~(size_t) 127u;
      const size_t o_act = (o_bd + biasdyn_bytes + 2047u) & ~(size_t) 2047u;
      const size_t o_out = (o_act + (size_t) Lc * n_kt * 2048u + 2047u) & ~(size_t) 2047u;
      const size_t scr = o_out + (size_t) Lc * n_groups * n_col_tiles * 2u * 2048u;
      const size_t po = (scr + 2047u) & ~(size_t) 2047u;
      if (packed_al + po + plane_al <= (size_t) g_vtcm_size) {
        L = Lc;
        off_rtscales = o_sc; off_rtbias = o_rb; off_biasdyn = o_bd;
        off_act = o_act; off_out = o_out; scratch_only = scr;
        plane_off = po; total_scratch = po + plane_al;
        found = 1;
      }
    }
    if (!found) return AEE_EFAILED;
    off_trans = 0;
  } else {
    if (!is_1x1 && !tap_major) {
      row_stride = qdq_row_stride_u32((uint32_t) W, (uint32_t) OW, sw, (uint32_t) KW);
      rows_bytes = (size_t) Cin * (size_t) KH * row_stride;
    }
    rows_al = (rows_bytes + 2047u) & ~(size_t) 2047u;
    off_trans = rows_al;
    off_rtscales = (rows_al + trans_bytes + 127u) & ~(size_t) 127u;
    off_rtbias = (off_rtscales + scales_rt_bytes + 255u) & ~(size_t) 255u;
    off_biasdyn = (off_rtbias + bias_rt_bytes + 127u) & ~(size_t) 127u;
    const uint32_t lcands[6] = {L, 16u, 8u, 4u, 2u, 1u};
    int lfound = 0;
    for (int li = 0; li < 6 && !lfound; ++li) {
      uint32_t Lc = lcands[li];
      if (Lc == 0u || Lc > L) continue;
      if (li > 0) {
        // skip duplicates of L already tried
        int dup = 0;
        for (int pj = 0; pj < li; ++pj) if (lcands[pj] == Lc) dup = 1;
        if (dup) continue;
      }
      const size_t oa = (off_biasdyn + biasdyn_bytes + 2047u) & ~(size_t) 2047u;
      const size_t oo = (oa + (size_t) Lc * n_kt * 2048u + 2047u) & ~(size_t) 2047u;
      const size_t sc = oo + (size_t) Lc * n_groups * n_col_tiles * 2u * 2048u;
      const size_t sc_in = (sc + 2047u) & ~(size_t) 2047u;
      if (packed_al + sc_in + in_off_extra <= (size_t) g_vtcm_size) {
        L = Lc; off_act = oa; off_out = oo; scratch_only = sc;
        total_scratch = sc_in + in_off_extra; lfound = 1;
      }
    }
    if (!lfound) return AEE_EFAILED;
  }

  uint8_t *wA = wcache_acquire(d->ptr[1], packed_bytes, total_scratch);
  size_t wused = wcache_used_bytes();
  const size_t addoff = wA ? 0u : packed_al;
  if (!wA && wused + addoff + total_scratch > (size_t) g_vtcm_size) {
    const size_t need_scratch = addoff + total_scratch;
    if (need_scratch >= (size_t) g_vtcm_size) return AEE_EFAILED;
    wcache_evict_to((size_t) g_vtcm_size - need_scratch);
    wused = g_wcache_used;
  }
  if (wused + addoff + total_scratch > (size_t) g_vtcm_size) return AEE_EFAILED;
  uint8_t *base = g_vtcm_base;
  const uint8_t *packed = wA ? wA : base;
  if (!wA) copy_bytes_to_vtcm(base, (const void *) (uintptr_t) d->ptr[1], packed_bytes);
  const int32_t *l1_tab = (const int32_t *) (packed + off_l1);
  const int32_t *sum_tab = (const int32_t *) (packed + off_sum);
  const float *wscale_tab = (const float *) (packed + off_wscale);
  uint8_t *v_rows = rows_bytes ? (base + addoff) : NULL;
  uint8_t *v_trans = plane_pack ? NULL : (base + addoff + off_trans);
  float *v_scales = (float *) (base + addoff + off_rtscales);
  uint8_t *v_biasbanks = base + addoff + off_rtbias;
  float *v_biasdyn = (float *) (base + addoff + off_biasdyn);
  uint8_t *v_act = base + addoff + off_act;
  uint8_t *v_out = base + addoff + off_out;
  uint8_t *v_xcache = cache_in
      ? (base + addoff + ((scratch_only + 2047u) & ~(size_t) 2047u))
      : NULL;
  uint8_t *v_plane = plane_pack ? (base + addoff + plane_off) : NULL;
  uint32_t max_pack_threads = 1;
  if (!plane_pack && !is_1x1 && rows_bytes && rows_al) {
    const size_t base_used = wused + addoff + scratch_only;
    if (base_used <= (size_t) g_vtcm_size) {
      const size_t avail = (size_t) g_vtcm_size - base_used;
      uint32_t maxn = 1u + (uint32_t) (avail / rows_al);
      if (maxn > 4u) maxn = 4u;
      max_pack_threads = maxn;
    }
  }
  const uint8_t *x_q = (const uint8_t *) (uintptr_t) d->ptr[0];
  const float *bias_base = d->ptr[2] ? fptr(d->ptr[2]) : NULL;
  const float *bias_coef = d->ptr[4] ? fptr(d->ptr[4]) : NULL;
  if (!bias_base || !bias_coef) return AEE_EBADPARM;
  uint8_t *out_q = (uint8_t *) (uintptr_t) d->ptr[3];
  const int zp_x = (int) d->attrs[10];
  const uint8_t pad = (uint8_t) (zp_x & 0xFF);
  const uint8_t *x_lin = x_q;
  if (in_blocked && !is_1x1 && !tap_major) {
    openhex_qdq_blocked_to_nchw(g_qdq_nchw_tmp, x_q, (uint32_t) Cin,
                                (uint32_t) H, (uint32_t) W);
    asm volatile("syncht" ::: "memory");
    x_lin = g_qdq_nchw_tmp;
  }

  // Adaptive activation shift: center actual [min,max] (including padding zp)
  // around 128 so the special-math 16-bit fixed point keeps precision.
  uint32_t qmin = 0, qmax = 0;
  if (in_blocked) {
    openhex_qdq_scan_blocked_u8_minmax(x_q, (uint32_t) Cin,
                                       (uint32_t) (H * W), &qmin, &qmax);
  } else {
    openhex_qdq_scan_u8_minmax(x_q, (size_t) Cin * (size_t) H * (size_t) W,
                               &qmin, &qmax);
  }
  uint32_t lo = (qmin < (uint32_t) zp_x) ? qmin : (uint32_t) zp_x;
  uint32_t hi = (qmax > (uint32_t) zp_x) ? qmax : (uint32_t) zp_x;
  if (lo > 255u) lo = 255u;
  if (hi > 255u) hi = 255u;
  int32_t s = 128 - (int32_t) ((lo + hi) >> 1);
  const int32_t smin = -(int32_t) lo;
  const int32_t smax = 255 - (int32_t) hi;
  if (s < smin) s = smin;
  if (s > smax) s = smax;
  const int32_t lo_s = (int32_t) lo + s - 128;
  const int32_t hi_s = (int32_t) hi + s - 128;
  const uint32_t maxdev = (uint32_t) ((lo_s < 0 ? -lo_s : lo_s) >
                                      (hi_s < 0 ? -hi_s : hi_s)
                                          ? (lo_s < 0 ? -lo_s : lo_s)
                                          : (hi_s < 0 ? -hi_s : hi_s));
  const int32_t delta = 128 - s - zp_x;

  openhex_qdq_build_scales_bias(v_scales, v_biasbanks, l1_tab, sum_tab,
                                wscale_tab, n_col_tiles, n_groups, maxdev,
                                d->fattr[0]);
  openhex_qdq_build_dyn_bias(v_biasdyn, bias_base, bias_coef,
                             n_col_tiles * 32u, (float) delta);
  openhex_qdq_prep_decode_fixed(v_scales, v_biasdyn, n_col_tiles, n_groups);

  if (plane_pack) {
    QdqPlaneBuildArgs pla;
    pla.plane = v_plane; pla.x_q = x_q;
    pla.Cin = (uint32_t) Cin; pla.H = (uint32_t) H; pla.W = (uint32_t) W;
    pla.pt = pt; pla.pl = pl; pla.PR = plane_PR; pla.Hpad = plane_Hpad;
    pla.chan_stride = plane_chan_stride; pla.pad = pad;
    uint32_t bnth = 4u;
    if (bnth > (uint32_t) Cin) bnth = (uint32_t) Cin;
    if (bnth > 1u) openhex_parallel_run(qdq_plane_build_worker, &pla, bnth);
    else qdq_plane_build_worker(1u, 0u, &pla);
    asm volatile("syncht" ::: "memory");
  }

  compute_res_hmx_mutex_t m;
  int use_lock2 = 0;
  if (openhex_hmx_lock(&m, &use_lock2) != 0) return AEE_EFAILED;

  if (plane_pack) {
    uint32_t kk = 0;
    for (uint32_t ci = 0; ci < (uint32_t) Cin; ++ci)
      for (uint32_t kh = 0; kh < (uint32_t) KH; ++kh)
        for (uint32_t kw = 0; kw < (uint32_t) KW; ++kw, ++kk) {
          g_qdq_tap_off[kk] = (uint32_t) (ci * plane_chan_stride + kh * plane_PR + kw);
        }
  } else if (!is_1x1 && !tap_major) {
    uint32_t kk = 0;
    for (uint32_t ci = 0; ci < (uint32_t) Cin; ++ci)
      for (uint32_t kh = 0; kh < (uint32_t) KH; ++kh)
        for (uint32_t kw = 0; kw < (uint32_t) KW; ++kw, ++kk) {
          g_qdq_tap_off[kk] = (uint32_t) ((ci * (uint32_t) KH + kh) * row_stride + kw);
        }
  }
  QdqBlockAdd addblk;
  memset(&addblk, 0, sizeof(addblk));
  const bool add_fused = (d->attrs[11] & 4) != 0;
  if (add_fused) {
    const int amode = (d->attrs[11] & 8) ? 1 : 0;
    addblk.enabled = 1;
    addblk.mode = amode;
    addblk.relu = (d->attrs[11] & 16) ? 1 : 0;
    addblk.has_tail_out = (d->attrs[11] & 32) ? 1 : 0;
    const float *aparams = d->ptr[6] ? fptr(d->ptr[6]) : NULL;
    QdqConvAddFix afx;
    if (!aparams || !qdq_conv_add_fix_from_params(aparams, amode, &afx))
      return AEE_EFAILED;
    addblk.s0 = afx.s0; addblk.off0 = afx.off0;
    addblk.s1 = afx.s1; addblk.off1 = afx.off1;
    addblk.m = afx.m; addblk.sh = afx.sh; addblk.rsh = afx.rsh;
    addblk.zpoff = afx.zpoff; addblk.clo = afx.clo; addblk.chi = afx.chi;
    const int B = amode ? 1 : 2;
    const float inv = aparams[2 * B];
    uint32_t r_in = 0, r_out = 0;
    if (amode == 1) {
      addblk.tail_in = g_tail_vtcm ? (const int16_t *) g_tail_vtcm
                                   : (const int16_t *) (uintptr_t) d->ptr[5];
      if (!tail_r_get(d->ptr[5], &r_in)) {
        const float ratio = (2 * B + 2 < 7 && aparams[2 * B + 2] > 0.0f)
                                ? aparams[2 * B + 2] : 1.0f;
        if (!tail_r_from_inv(inv / ratio, &r_in)) return AEE_EFAILED;
      }
      addblk.tr_in = r_in;
    } else {
      addblk.shortcut = (const uint8_t *) (uintptr_t) d->ptr[5];
    }
    if (addblk.has_tail_out) {
      addblk.tail_out = g_tail_vtcm ? (int16_t *) g_tail_vtcm
                                    : (int16_t *) (uintptr_t) d->ptr[7];
      if (!tail_r_from_inv(inv, &r_out)) return AEE_EFAILED;
      tail_r_put(d->ptr[7], r_out);
      addblk.tr_out = r_out;
    }
  }
  if (cache_in) {
    copy_bytes_to_vtcm(v_xcache, x_q, in_bytes);
    asm volatile("syncht" ::: "memory");
  }
  const uint32_t S_loop = plane_pack ? S_pad : S;
  for (uint32_t row_base = 0; row_base < S_loop; row_base += L * 64u) {
    uint32_t remain = S_loop - row_base;
    uint32_t n_rt_batch = (remain + 63u) / 64u;
    if (n_rt_batch > L) n_rt_batch = L;

    const bool fast_blk = is_1x1 && in_blocked;
    if (fast_blk) {
      const uint32_t rt0 = row_base >> 6;
      const uint8_t *srcb = x_q + (size_t) rt0 * (size_t) n_kt * 2048u;
      openhex_qdq_copy_shift_bytes(v_act, srcb,
          (size_t) n_rt_batch * (size_t) n_kt * 2048u, s);
    } else if (in_blocked && tap_major) {
      QdqBlkPackArgs bp;
      bp.act = v_act; bp.x = cache_in ? v_xcache : x_q;
      bp.H = (uint32_t) H; bp.W = (uint32_t) W;
      bp.OH = (uint32_t) OH; bp.OW = (uint32_t) OW;
      bp.S = S; bp.sh = sh; bp.sw = sw; bp.pt = pt; bp.pl = pl;
      bp.KH = (uint32_t) KH; bp.KW = (uint32_t) KW;
      bp.n_cb = n_cb_in; bp.n_kt = n_kt;
      bp.row_base = row_base; bp.n_rt_batch = n_rt_batch;
      bp.pad = pad;
      const uint32_t tasks = n_rt_batch * n_kt;
      uint32_t nth = (tasks >= 8u) ? 4u : ((tasks >= 4u) ? 2u : 1u);
      const int fast_s1 = (sw == 1u && (OW & 3) == 0);
      if (fast_s1) {
        if (nth > 1u) openhex_parallel_run(qdq_blk_pack_s1_worker, &bp, nth);
        else qdq_blk_pack_s1_worker(1u, 0u, &bp);
      } else if (sw == 1u) {
        if (nth > 1u) openhex_parallel_run(qdq_blk_pack_s1_any_worker, &bp, nth);
        else qdq_blk_pack_s1_any_worker(1u, 0u, &bp);
      } else {
        if (nth > 1u) openhex_parallel_run(qdq_blk_pack_worker, &bp, nth);
        else qdq_blk_pack_worker(1u, 0u, &bp);
      }
      openhex_qdq_act_scatter_sync(v_act);
    } else if (is_1x1) {
      openhex_qdq_pack_act_1x1_a(v_act, x_lin, (uint32_t) Cin, S, row_base,
                                 n_rt_batch, n_kt);
    } else if (plane_pack) {
      QdqPlanePackArgs qp;
      qp.act = v_act; qp.plane = v_plane; qp.tap_off = g_qdq_tap_off;
      qp.K = K; qp.n_kt = n_kt; qp.row_base = row_base;
      qp.n_rt_batch = n_rt_batch; qp.S_pad = S_pad; qp.pad = pad;
      uint32_t nth = (n_kt < 4u) ? n_kt : 4u;
      if (nth < 1u) nth = 1u;
      if (nth > 1u) openhex_parallel_run(qdq_plane_pack_worker, &qp, nth);
      else qdq_plane_pack_worker(1u, 0u, &qp);
      openhex_qdq_act_scatter_sync(v_act);
    } else {
      uint32_t batch_rows = S - row_base;
      if (batch_rows > n_rt_batch * 64u) batch_rows = n_rt_batch * 64u;
      const uint32_t oh0 = row_base / (uint32_t) OW;
      const uint32_t oh_last = (row_base + batch_rows - 1u) / (uint32_t) OW;
      const uint32_t nrows = oh_last - oh0 + 1u;
      uint32_t nth = max_pack_threads;
      if (nth > nrows) nth = nrows;
      if (nth < 1u) nth = 1u;
      QdqConvPackArgs pa;
      pa.act = v_act; pa.x_q = x_lin;
      pa.rows_ptr[0] = v_rows;
      for (uint32_t k = 1; k < 4u; ++k) {
        pa.rows_ptr[k] = base + addoff + scratch_only + (size_t) (k - 1u) * rows_al;
      }
      pa.row_stride = row_stride;
      pa.Cin = (uint32_t) Cin; pa.H = (uint32_t) H; pa.W = (uint32_t) W;
      pa.KH = (uint32_t) KH; pa.KW = (uint32_t) KW; pa.K = K; pa.n_kt = n_kt;
      pa.OH = (uint32_t) OH; pa.OW = (uint32_t) OW;
      pa.sh = sh; pa.sw = sw; pa.pt = pt; pa.pl = pl; pa.pr = (uint32_t) d->attrs[6];
      pa.row_base = row_base; pa.batch_rows = batch_rows;
      pa.oh0 = oh0; pa.nrows = nrows; pa.pad = pad;
      pa.tap_off = g_qdq_tap_off;
      if (nth > 1u) openhex_parallel_run(qdq_conv_pack_worker, &pa, nth);
      else qdq_conv_pack_worker(1u, 0u, &pa);
      openhex_qdq_act_scatter_sync(v_act);
    }
    if (!fast_blk)
      openhex_qdq_shift_bytes(v_act, (size_t) n_rt_batch * n_kt * 2048u, s);

    openhex_qdq_gemm_core(v_out, v_act, v_scales, packed, v_scales, v_biasbanks,
                          n_rt_batch * 64u, n_col_tiles * 32u, K_gemm);
    (void) v_trans;
    openhex_qdq_decode_blocked_direct(out_q, S, v_out, n_rt_batch,
                                      n_col_tiles, n_groups, v_scales,
                                      v_biasdyn, M, row_base,
                                      add_fused ? &addblk : NULL);
  }
  openhex_hmx_unlock(&m, use_lock2);
  return AEE_SUCCESS;
}

#define DWB_META_STRIDE 1920u
#define DWB_META_POOL (1700u * 1024u)
#define DWB_WPOOL (2300u * 1024u)
#define DWB_MAX_ENT 64u
static uint8_t __attribute__((aligned(128))) g_dwb_meta[DWB_META_POOL];
static uint8_t __attribute__((aligned(128))) g_dwb_w[DWB_WPOOL];
static struct {
  uint64_t wkey;
  uint32_t C, K, blocks, meta_off, w_off;
} g_dwb_ent[DWB_MAX_ENT];
static uint32_t g_dwb_n = 0;
static uint32_t g_dwb_meta_used = 0;
static uint32_t g_dwb_w_used = 0;
static uint8_t __attribute__((aligned(128))) g_dwb_wp[2176];
static uint8_t __attribute__((aligned(128))) g_dwb_wt[2176];
static void openhex_dw_meta_reset(void) {
  g_dwb_n = 0; g_dwb_meta_used = 0; g_dwb_w_used = 0;
}

static void dwb_build_block(uint8_t *cmeta, uint8_t *wout,
                            const int8_t *w_src, const float *scale_mul,
                            const float *bias_scaled, uint32_t cb, uint32_t C,
                            uint32_t K) {
  const uint32_t cbase = cb * 32u;
  const uint32_t cvalid = (C - cbase < 32u) ? (C - cbase) : 32u;
  memset(g_dwb_wp, 0, 2048u);
  for (uint32_t c = 0; c < cvalid; ++c) {
    const uint8_t *src = (const uint8_t *) (w_src + (size_t) (cbase + c) * K);
    uint8_t *dst = g_dwb_wp + (size_t) c * 64u;
    for (uint32_t k = 0; k < K; ++k) dst[k] = src[k];
  }
  openhex_qdq_pack_act_32x64_blocks(g_dwb_wt, g_dwb_wp, 64u, 1u);
  uint32_t wabs[32];
  for (uint32_t l = 0; l < 32u; ++l) wabs[l] = 0u;
  int posv[32], negv[32];
  for (uint32_t l = 0; l < 32u; ++l) { posv[l] = 0; negv[l] = 0; }
  uint8_t gb[128];
  memset(gb, 0, sizeof(gb));
  int ng = 0;
  for (uint32_t t = 0; t < K; ++t) {
    const int8_t *wr = (const int8_t *) (g_dwb_wt + (size_t) t * 32u);
    int wp[32], wn[32];
    int overflow = 0;
    for (uint32_t l = 0; l < 32u; ++l) {
      const int v = (int) wr[l];
      wp[l] = v > 0 ? v : 0;
      wn[l] = v < 0 ? -v : 0;
      wabs[l] += (uint32_t) (wp[l] + wn[l]);
      if ((uint32_t) t > gb[ng] &&
          (posv[l] + wp[l] > 128 || negv[l] + wn[l] > 128)) overflow = 1;
    }
    if (overflow) {
      gb[++ng] = (uint8_t) t;
      for (uint32_t l = 0; l < 32u; ++l) { posv[l] = 0; negv[l] = 0; }
    }
    for (uint32_t l = 0; l < 32u; ++l) {
      posv[l] += wp[l]; negv[l] += wn[l];
    }
  }
  gb[++ng] = (uint8_t) K;
  uint8_t *hdr = cmeta;
  memset(hdr, 0, 128u);
  memcpy(hdr, gb, (size_t) ng + 1u);
  hdr[65] = (uint8_t) ng;

  float sce[32], sco[32], bie[32], bio[32];
  uint32_t sqe[32], bqe[32], she[32], hke[32], mke[32];
  uint32_t sqo[32], bqo[32], sho[32], hko[32], mko[32];
  int any_fast = 0, all_fast = 1;
  for (uint32_t k = 0; k < 16u; ++k) {
    for (uint32_t parity = 0; parity < 2u; ++parity) {
      const uint32_t c = 2u * k + parity;
      float sc = 0.0f, bi = 0.0f;
      int32_t sq_i = 0, bq_i = 0, ksh = 0;
      int fast = 0;
      if (c < cvalid) {
        sc = scale_mul[cbase + c];
        bi = bias_scaled[cbase + c];
        if (sc > 0.0f && sc < 256.0f) {
          fast = 1;
          float sqf = sc;
          while (sqf < 32768.0f && ksh < 22) { sqf *= 2.0f; ksh++; }
          sq_i = (int32_t) (sqf + 0.5f);
          const float bf = bi * (float) (1u << (uint32_t) ksh);
          if (ksh < 1 || ksh > 22 || sq_i <= 0 || sq_i > 65535 ||
              !(bf > -2000000000.0f && bf < 2000000000.0f)) {
            fast = 0;
          } else {
            bq_i = (int32_t) (bf + (bf >= 0.0f ? 0.5f : -0.5f));
            int64_t mag = (int64_t) wabs[c] * 255 * sq_i +
                          (bq_i < 0 ? -(int64_t) bq_i : (int64_t) bq_i);
            while (mag >= 2140000000LL && ksh > 1) {
              ksh--;
              sqf = sc * (float) (1u << (uint32_t) ksh);
              sq_i = (int32_t) (sqf + 0.5f);
              const float bf2 = bi * (float) (1u << (uint32_t) ksh);
              bq_i = (int32_t) (bf2 + (bf2 >= 0.0f ? 0.5f : -0.5f));
              mag = (int64_t) wabs[c] * 255 * sq_i +
                    (bq_i < 0 ? -(int64_t) bq_i : (int64_t) bq_i);
            }
            if (mag >= 2140000000LL || sq_i <= 0) fast = 0;
          }
        }
      }
      if (c < cvalid && fast) any_fast = 1;
      if (c < cvalid && !fast) all_fast = 0;
      const uint32_t hk_i = fast ? (1u << (uint32_t) (ksh - 1)) : 0u;
      const uint32_t mk_i = fast ? 0xFFFFFFFFu : 0u;
      if (parity == 0) {
        sce[k] = sc; sce[16u + k] = sc;
        bie[k] = bi; bie[16u + k] = bi;
        sqe[k] = (uint32_t) sq_i; sqe[16u + k] = (uint32_t) sq_i;
        bqe[k] = (uint32_t) bq_i; bqe[16u + k] = (uint32_t) bq_i;
        she[k] = (uint32_t) ksh; she[16u + k] = (uint32_t) ksh;
        hke[k] = hk_i; hke[16u + k] = hk_i;
        mke[k] = mk_i; mke[16u + k] = mk_i;
      } else {
        sco[k] = sc; sco[16u + k] = sc;
        bio[k] = bi; bio[16u + k] = bi;
        sqo[k] = (uint32_t) sq_i; sqo[16u + k] = (uint32_t) sq_i;
        bqo[k] = (uint32_t) bq_i; bqo[16u + k] = (uint32_t) bq_i;
        sho[k] = (uint32_t) ksh; sho[16u + k] = (uint32_t) ksh;
        hko[k] = hk_i; hko[16u + k] = hk_i;
        mko[k] = mk_i; mko[16u + k] = mk_i;
      }
    }
  }
  hdr[66] = (uint8_t) (any_fast != 0);
  hdr[67] = (uint8_t) all_fast;
  HVX_Vector *mv = (HVX_Vector *) (cmeta + 128u);
  mv[0] = hvx_vmemu(sce); mv[1] = hvx_vmemu(sco);
  mv[2] = hvx_vmemu(bie); mv[3] = hvx_vmemu(bio);
  mv[4] = hvx_vmemu(sqe); mv[5] = hvx_vmemu(bqe);
  mv[6] = hvx_vmemu(she); mv[7] = hvx_vmemu(hke);
  mv[8] = hvx_vmemu(mke);
  mv[9] = hvx_vmemu(sqo); mv[10] = hvx_vmemu(bqo);
  mv[11] = hvx_vmemu(sho); mv[12] = hvx_vmemu(hko);
  mv[13] = hvx_vmemu(mko);

  const HVX_Vector vzero = Q6_V_vzero();
  const HVX_Vector vmask32 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(32), Q6_V_vsplat_R(-1), vzero);
  for (uint32_t t = 0; t < K; ++t) {
    HVX_Vector v = hvx_vmemu(g_dwb_wt + (size_t) t * 32u);
    v = Q6_V_vand_VV(v, vmask32);
    const HVX_Vector q1 = Q6_V_vlalign_VVR(v, v, 96);
    const HVX_Vector q2 = Q6_V_vlalign_VVR(v, v, 64);
    const HVX_Vector q3 = Q6_V_vlalign_VVR(v, v, 32);
    const HVX_Vector wv = Q6_V_vor_VV(v, Q6_V_vor_VV(q1, Q6_V_vor_VV(q2, q3)));
    *((HVX_Vector *) (wout + (size_t) t * 128u)) = wv;
  }
}

#define QDQ_DWB_DECODE_FLOAT(ACC, SC, BI, OUTQ) do {                          \
  HVX_Vector _f = Q6_Vsf_equals_Vw(ACC);                                      \
  _f = hvx_vec_mul_f32_f32(_f, (SC));                                         \
  _f = hvx_vec_add_f32_f32(_f, (BI));                                         \
  _f = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, _f));                  \
  _f = hvx_vec_add_f32_f32(_f, vhalf);                                        \
  (OUTQ) = Q6_Vw_equals_Vsf(_f);                                              \
} while (0)
#define QDQ_DWB_DECODE_FAST(ACC, SQ, BQ, SH, HK, OUTQ) do {                   \
  HVX_Vector _r = Q6_Vw_vmpyieacc_VwVwVuh((BQ), (ACC), (SQ));                 \
  _r = Q6_Vw_vadd_VwVw(_r, (HK));                                             \
  _r = Q6_Vw_vasr_VwVw(_r, (SH));                                             \
  _r = Q6_Vw_vmax_VwVw(vzero, _r);                                            \
  (OUTQ) = Q6_Vw_vmin_VwVw(v_255_w, _r);                                      \
} while (0)

typedef struct {
  uint8_t *out_q;
  const uint8_t *x_q;
  const uint8_t *meta_base;
  const uint8_t *w_base;
  uint8_t *T_base;
  size_t T_al;
  uint32_t C, H, W, OH, OW, S, K, KH, KW, sh, sw, pt, pl, IR, blocks, parts;
  uint8_t pad;
  uint16_t tap_off[64];
} QdqDwbArgs;

static void qdq_dw_blocked_worker(unsigned int nth, unsigned int wi, void *data) {
  const QdqDwbArgs *a = (const QdqDwbArgs *) data;
  const uint32_t total = a->blocks * a->parts;
  const uint32_t t0 = (total * wi) / nth;
  const uint32_t t1 = (total * (wi + 1u)) / nth;
  if (t0 >= t1) return;
  uint8_t *T = a->T_base + (size_t) wi * a->T_al;
  const HVX_Vector vzero = Q6_V_vzero();
  const HVX_Vector vlo = hvx_vec_splat_f32(0.0f);
  const HVX_Vector vhi = hvx_vec_splat_f32(255.0f);
  const HVX_Vector vhalf = hvx_vec_splat_f32(0.5f);
  const HVX_Vector v_255_w = Q6_V_vsplat_R(255);
  const HVX_Vector v_allones = Q6_V_vsplat_R(-1);
  const HVX_VectorPred qlo64 = Q6_Q_vsetq_R(64);
  const uint32_t IR = a->IR, blocks = a->blocks;
  for (uint32_t task = t0; task < t1; ++task) {
    const uint32_t cb = task / a->parts;
    const uint32_t part = task % a->parts;
    const uint32_t oh0 = (a->OH * part) / a->parts;
    const uint32_t oh1 = (a->OH * (part + 1u)) / a->parts;
    if (oh0 >= oh1) continue;
    const uint32_t chunk_rows = oh1 - oh0;
    const uint32_t rows_needed = (chunk_rows - 1u) * a->sh + a->KH;
    const uint32_t row_stride = IR * 32u;
    const uint32_t left_bytes = a->pl * 32u;
    const uint32_t right_off = (a->pl + a->W) * 32u;
    const uint32_t right_bytes = row_stride - right_off;
    const uint32_t g0 = oh0 * a->sh;
    for (uint32_t r = 0; r < rows_needed; ++r) {
      const int32_t gy = (int32_t) (g0 + r) - (int32_t) a->pt;
      uint8_t *row0 = T + (size_t) r * row_stride;
      if (gy < 0 || gy >= (int32_t) a->H) {
        qdq_fill_bytes_hvx(row0, a->pad, row_stride);
        continue;
      }
      if (left_bytes) qdq_fill_bytes_hvx(row0, a->pad, left_bytes);
      if (right_bytes) qdq_fill_bytes_hvx(row0 + right_off, a->pad, right_bytes);
      uint8_t *dst_row = row0 + left_bytes;
      uint32_t copied = 0;
      while (copied < a->W) {
        const uint32_t p = (uint32_t) gy * a->W + copied;
        const uint32_t within = p & 63u;
        uint32_t seg = a->W - copied;
        if (seg > 64u - within) seg = 64u - within;
        const uint8_t *src = qdq_blk_pix_ptr(a->x_q, blocks, cb, p);
        qdq_copy_bytes_hvx(dst_row + (size_t) copied * 32u, src,
                           (size_t) seg * 32u);
        copied += seg;
      }
    }
    const uint8_t *cmeta = a->meta_base + (size_t) cb * DWB_META_STRIDE;
    const uint8_t *gb = cmeta;
    const int ng = (int) gb[65];
    const int any_fast = (int) gb[66];
    const int all_fast = (int) gb[67];
    const HVX_Vector *mv = (const HVX_Vector *) (cmeta + 128u);
    const HVX_Vector v_sce = mv[0], v_sco = mv[1];
    const HVX_Vector v_bie = mv[2], v_bio = mv[3];
    const HVX_Vector v_sqe = mv[4], v_bqe = mv[5], v_she = mv[6];
    const HVX_Vector v_hke = mv[7], v_mke = mv[8];
    const HVX_Vector v_sqo = mv[9], v_bqo = mv[10], v_sho = mv[11];
    const HVX_Vector v_hko = mv[12], v_mko = mv[13];
    const size_t wbytes = (size_t) a->K * 128u;
    uint8_t *wlocal = T + (a->T_al - wbytes);
    hvx_copy_bytes(wlocal, a->w_base + (size_t) cb * wbytes, wbytes);
    asm volatile("syncht" ::: "memory");
    const uint8_t *wvbuf = wlocal;
#define QDQ_DWB_EMIT_GROUP(ACC0, ACC1, ACC2, ACC3, NV, OWP) do {             \
        HVX_Vector _q0, _q1, _q2, _q3;                                        \
        if (all_fast) {                                                       \
          QDQ_DWB_DECODE_FAST((ACC0), v_sqe, v_bqe, v_she, v_hke, _q0);       \
          QDQ_DWB_DECODE_FAST((ACC1), v_sqe, v_bqe, v_she, v_hke, _q1);       \
          QDQ_DWB_DECODE_FAST((ACC2), v_sqo, v_bqo, v_sho, v_hko, _q2);       \
          QDQ_DWB_DECODE_FAST((ACC3), v_sqo, v_bqo, v_sho, v_hko, _q3);       \
        } else if (!any_fast) {                                               \
          QDQ_DWB_DECODE_FLOAT((ACC0), v_sce, v_bie, _q0);                    \
          QDQ_DWB_DECODE_FLOAT((ACC1), v_sce, v_bie, _q1);                    \
          QDQ_DWB_DECODE_FLOAT((ACC2), v_sco, v_bio, _q2);                    \
          QDQ_DWB_DECODE_FLOAT((ACC3), v_sco, v_bio, _q3);                    \
        } else {                                                              \
          HVX_Vector _qe0, _qe1, _qo2, _qo3, _qf0, _qf1, _qf2, _qf3;          \
          QDQ_DWB_DECODE_FAST((ACC0), v_sqe, v_bqe, v_she, v_hke, _qe0);     \
          QDQ_DWB_DECODE_FAST((ACC1), v_sqe, v_bqe, v_she, v_hke, _qe1);     \
          QDQ_DWB_DECODE_FAST((ACC2), v_sqo, v_bqo, v_sho, v_hko, _qo2);     \
          QDQ_DWB_DECODE_FAST((ACC3), v_sqo, v_bqo, v_sho, v_hko, _qo3);     \
          QDQ_DWB_DECODE_FLOAT((ACC0), v_sce, v_bie, _qf0);                   \
          QDQ_DWB_DECODE_FLOAT((ACC1), v_sce, v_bie, _qf1);                   \
          QDQ_DWB_DECODE_FLOAT((ACC2), v_sco, v_bio, _qf2);                   \
          QDQ_DWB_DECODE_FLOAT((ACC3), v_sco, v_bio, _qf3);                   \
          _q0 = Q6_V_vor_VV(Q6_V_vand_VV(_qe0, v_mke),                        \
                            Q6_V_vand_VV(_qf0, Q6_V_vxor_VV(v_mke, v_allones))); \
          _q1 = Q6_V_vor_VV(Q6_V_vand_VV(_qe1, v_mke),                        \
                            Q6_V_vand_VV(_qf1, Q6_V_vxor_VV(v_mke, v_allones))); \
          _q2 = Q6_V_vor_VV(Q6_V_vand_VV(_qo2, v_mko),                        \
                            Q6_V_vand_VV(_qf2, Q6_V_vxor_VV(v_mko, v_allones))); \
          _q3 = Q6_V_vor_VV(Q6_V_vand_VV(_qo3, v_mko),                        \
                            Q6_V_vand_VV(_qf3, Q6_V_vxor_VV(v_mko, v_allones))); \
        }                                                                     \
        const HVX_Vector _h0 = Q6_Vh_vshuffe_VhVh(_q2, _q0);                  \
        const HVX_Vector _B0 = Q6_Vb_vpacke_VhVh(_h0, _h0);                   \
        const HVX_Vector _h1 = Q6_Vh_vshuffe_VhVh(_q3, _q1);                  \
        const HVX_Vector _B1 = Q6_Vb_vpacke_VhVh(_h1, _h1);                   \
        const HVX_Vector _V = Q6_V_vmux_QVV(qlo64, _B0, _B1);                 \
        qdq_blk_store_pix4(a->out_q, blocks, cb,                              \
                           oh * a->OW + (OWP), (NV), _V);                     \
    } while (0)
    for (uint32_t oh = oh0; oh < oh1; ++oh) {
      const uint32_t row_base = ((oh - oh0) * a->sh) * IR;
      for (uint32_t ow0 = 0; ow0 < a->OW; ow0 += 8u) {
        const uint32_t ow1 = ow0 + 4u;
        const uint32_t nvalidA = (a->OW - ow0 > 4u) ? 4u : (a->OW - ow0);
        if (ow1 >= a->OW) {
          const uint32_t base_off = row_base + ow0 * a->sw;
          HVX_Vector acc0 = vzero, acc1 = vzero, acc2 = vzero, acc3 = vzero;
          for (int g = 0; g < ng; ++g) {
            HVX_VectorPair gp = Q6_W_vcombine_VV(vzero, vzero);
            for (uint32_t t = gb[g]; t < gb[g + 1]; ++t) {
              const uint32_t pbase = base_off + a->tap_off[t];
              HVX_Vector raw;
              if (a->sw == 1u) {
                raw = hvx_vmemu(T + (size_t) pbase * 32u);
              } else {
                const HVX_Vector V0 = hvx_vmemu(T + (size_t) pbase * 32u);
                const HVX_Vector V1 = hvx_vmemu(T + (size_t) (pbase + 4u) * 32u);
                raw = Q6_V_lo_W(Q6_W_vdeal_VVR(V1, V0, -32));
              }
              const HVX_Vector wv = *((const HVX_Vector *) (wvbuf + (size_t) t * 128u));
              gp = Q6_Wh_vmpyacc_WhVubVb(gp, raw, wv);
            }
            const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(gp));
            const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(gp));
            acc0 = Q6_Vw_vadd_VwVw(acc0, Q6_V_lo_W(vp01));
            acc1 = Q6_Vw_vadd_VwVw(acc1, Q6_V_hi_W(vp01));
            acc2 = Q6_Vw_vadd_VwVw(acc2, Q6_V_lo_W(vp23));
            acc3 = Q6_Vw_vadd_VwVw(acc3, Q6_V_hi_W(vp23));
          }
          QDQ_DWB_EMIT_GROUP(acc0, acc1, acc2, acc3, nvalidA, ow0);
          continue;
        }
        const uint32_t nvalidB = (a->OW - ow1 > 4u) ? 4u : (a->OW - ow1);
        const uint32_t baseA = row_base + ow0 * a->sw;
        const uint32_t baseB = row_base + ow1 * a->sw;
        HVX_Vector accA0 = vzero, accA1 = vzero, accA2 = vzero, accA3 = vzero;
        HVX_Vector accB0 = vzero, accB1 = vzero, accB2 = vzero, accB3 = vzero;
        for (int g = 0; g < ng; ++g) {
          HVX_VectorPair gpA = Q6_W_vcombine_VV(vzero, vzero);
          HVX_VectorPair gpB = Q6_W_vcombine_VV(vzero, vzero);
          for (uint32_t t = gb[g]; t < gb[g + 1]; ++t) {
            const uint32_t tap = a->tap_off[t];
            const uint32_t pA = baseA + tap;
            const uint32_t pB = baseB + tap;
            HVX_Vector rawA, rawB;
            if (a->sw == 1u) {
              rawA = hvx_vmemu(T + (size_t) pA * 32u);
              rawB = hvx_vmemu(T + (size_t) pB * 32u);
            } else {
              const HVX_Vector A0 = hvx_vmemu(T + (size_t) pA * 32u);
              const HVX_Vector A1 = hvx_vmemu(T + (size_t) (pA + 4u) * 32u);
              rawA = Q6_V_lo_W(Q6_W_vdeal_VVR(A1, A0, -32));
              const HVX_Vector B0 = hvx_vmemu(T + (size_t) pB * 32u);
              const HVX_Vector B1 = hvx_vmemu(T + (size_t) (pB + 4u) * 32u);
              rawB = Q6_V_lo_W(Q6_W_vdeal_VVR(B1, B0, -32));
            }
            const HVX_Vector wv = *((const HVX_Vector *) (wvbuf + (size_t) t * 128u));
            gpA = Q6_Wh_vmpyacc_WhVubVb(gpA, rawA, wv);
            gpB = Q6_Wh_vmpyacc_WhVubVb(gpB, rawB, wv);
          }
          {
            const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(gpA));
            const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(gpA));
            accA0 = Q6_Vw_vadd_VwVw(accA0, Q6_V_lo_W(vp01));
            accA1 = Q6_Vw_vadd_VwVw(accA1, Q6_V_hi_W(vp01));
            accA2 = Q6_Vw_vadd_VwVw(accA2, Q6_V_lo_W(vp23));
            accA3 = Q6_Vw_vadd_VwVw(accA3, Q6_V_hi_W(vp23));
          }
          {
            const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(gpB));
            const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(gpB));
            accB0 = Q6_Vw_vadd_VwVw(accB0, Q6_V_lo_W(vp01));
            accB1 = Q6_Vw_vadd_VwVw(accB1, Q6_V_hi_W(vp01));
            accB2 = Q6_Vw_vadd_VwVw(accB2, Q6_V_lo_W(vp23));
            accB3 = Q6_Vw_vadd_VwVw(accB3, Q6_V_hi_W(vp23));
          }
        }
        QDQ_DWB_EMIT_GROUP(accA0, accA1, accA2, accA3, nvalidA, ow0);
        QDQ_DWB_EMIT_GROUP(accB0, accB1, accB2, accB3, nvalidB, ow1);
      }
    }
  }
#undef QDQ_DWB_EMIT_GROUP
  asm volatile("syncht" ::: "memory");
}

static int op_conv2d_qdq_dw(const openhex_htp_desc_t *d) {
  const int64_t N = d->idims[0], Cin = d->idims[1], H = d->idims[2], W = d->idims[3];
  const int64_t Cout = d->odims[1], OH = d->odims[2], OW = d->odims[3];
  const int64_t KH = d->kdims[2], KW = d->kdims[3];
  const uint32_t sh = (uint32_t) d->attrs[1], sw = (uint32_t) d->attrs[2];
  const uint32_t pt = (uint32_t) d->attrs[3], pl = (uint32_t) d->attrs[4];
  const uint32_t pr_u = (uint32_t) d->attrs[6];
  if (N != 1 || Cin != Cout || (sh != 1u && sh != 2u) || (sw != 1u && sw != 2u) ||
      sh != sw || d->attrs[7] != 1 || d->attrs[8] != 1 || !g_vtcm_base)
    return AEE_EBADPARM;
  const uint32_t C = (uint32_t) Cout;
  const uint32_t K = (uint32_t) (KH * KW);
  if (!C || !K || K > 64u) return AEE_EBADPARM;
  const int8_t *w_src = (const int8_t *) (uintptr_t) d->ptr[1];
  const float *scale_src = fptr(d->ptr[2]);
  const float *bias_src = fptr(d->ptr[3]);
  const uint8_t *x_q = (const uint8_t *) (uintptr_t) d->ptr[0];
  uint8_t *out_q = (uint8_t *) (uintptr_t) d->ptr[4];
  const uint8_t pad = (uint8_t) ((uint32_t) d->attrs[10] & 0xFFu);
  const uint32_t blocks = (C + 31u) / 32u;
  const uint64_t wkey = (uint64_t) (uintptr_t) w_src;
  uint32_t ent = 0xFFFFFFFFu;
  for (uint32_t i = 0; i < g_dwb_n; ++i) {
    if (g_dwb_ent[i].wkey == wkey && g_dwb_ent[i].C == C &&
        g_dwb_ent[i].K == K) { ent = i; break; }
  }
  if (ent == 0xFFFFFFFFu) {
    const size_t need_meta = (size_t) blocks * DWB_META_STRIDE;
    const size_t need_w = (size_t) blocks * K * 128u;
    if (g_dwb_n >= DWB_MAX_ENT ||
        g_dwb_meta_used + need_meta > DWB_META_POOL ||
        g_dwb_w_used + need_w > DWB_WPOOL) return AEE_EFAILED;
    ent = g_dwb_n++;
    const uint32_t moff = g_dwb_meta_used;
    const uint32_t woff = g_dwb_w_used;
    g_dwb_meta_used += (uint32_t) need_meta;
    g_dwb_w_used += (uint32_t) need_w;
    g_dwb_ent[ent].wkey = wkey;
    g_dwb_ent[ent].C = C;
    g_dwb_ent[ent].K = K;
    g_dwb_ent[ent].blocks = blocks;
    g_dwb_ent[ent].meta_off = moff;
    g_dwb_ent[ent].w_off = woff;
    for (uint32_t cb = 0; cb < blocks; ++cb) {
      dwb_build_block(g_dwb_meta + moff + (size_t) cb * DWB_META_STRIDE,
                      g_dwb_w + woff + (size_t) cb * K * 128u,
                      w_src, scale_src, bias_src, cb, C, K);
    }
    asm volatile("syncht" ::: "memory");
  }
  const uint8_t *meta_base = g_dwb_meta + g_dwb_ent[ent].meta_off;
  const uint8_t *w_base = g_dwb_w + g_dwb_ent[ent].w_off;
  QdqDwbArgs a;
  a.out_q = out_q; a.x_q = x_q; a.meta_base = meta_base; a.w_base = w_base;
  a.C = C; a.H = (uint32_t) H; a.W = (uint32_t) W;
  a.OH = (uint32_t) OH; a.OW = (uint32_t) OW;
  a.S = (uint32_t) (OH * OW);
  a.K = K; a.KH = (uint32_t) KH; a.KW = (uint32_t) KW;
  a.sh = sh; a.sw = sw; a.pt = pt; a.pl = pl; a.pad = pad;
  a.blocks = blocks;
  uint32_t parts = 1u;
  if (blocks < 5u) parts = 4u;
  else if (blocks < 12u) parts = 2u;
  if (parts > a.OH) parts = a.OH;
  if (parts < 1u) parts = 1u;
  a.parts = parts;
  a.IR = (uint32_t) W + pl + pr_u + 4u;
  for (uint32_t t = 0; t < K; ++t) {
    const uint32_t kh = t / (uint32_t) KW, kw = t % (uint32_t) KW;
    a.tap_off[t] = (uint16_t) (kh * a.IR + kw);
  }
  uint32_t max_rows = (a.OH + parts - 1u) / parts;
  uint32_t max_rn = (max_rows - 1u) * sh + (uint32_t) KH;
  const size_t wbytes_al = ((size_t) K * 128u + 127u) & ~(size_t) 127u;
  size_t T_al = (((size_t) max_rn * a.IR * 32u + 127u) & ~(size_t) 127u) + wbytes_al;
  a.T_al = T_al;
  const size_t wused = wcache_used_bytes();
  const size_t avail = (g_vtcm_size > wused) ? (g_vtcm_size - wused) : 0;
  uint32_t nth = (blocks * parts >= 4u) ? 4u : (blocks * parts);
  if (nth < 1u) nth = 1u;
  if (T_al * nth > avail) {
    nth = (uint32_t) (avail / T_al);
    if (nth < 1u) return AEE_EFAILED;
  }
  a.T_base = g_vtcm_base;
  if (nth > 1u) openhex_parallel_run(qdq_dw_blocked_worker, &a, nth);
  else qdq_dw_blocked_worker(1u, 0u, &a);
  asm volatile("syncht" ::: "memory");
  return AEE_SUCCESS;
}

static inline void qdq_requant_bytes_u8(uint8_t *dst, const uint8_t *src,
                                       size_t n, float ratio, float offset) {
  if (ratio == 1.0f && offset == 0.0f) {
    qdq_copy_bytes_hvx(dst, src, n);
    return;
  }
  const float ar = ratio < 0.0f ? -ratio : ratio;
  const float ao = offset < 0.0f ? -offset : offset;
  if (ratio > 0.0f && ar < 120.0f && ao < 30000.0f) {
    const float F = 65536.0f;
    const int32_t m_i = (int32_t) (ratio * F + 0.5f);
    const float of = offset * F + 32768.0f;
    const int32_t o_i = (int32_t) (of >= 0.0f ? of + 0.5f : of - 0.5f);
    const HVX_Vector vm = Q6_V_vsplat_R(m_i);
    const HVX_Vector vo = Q6_V_vsplat_R(o_i);
    const HVX_Vector vsh = Q6_V_vsplat_R(16);
    size_t i = 0;
    for (; i + 128u <= n; i += 128u) {
      const HVX_Vector raw = hvx_vmemu(src + i);
      const HVX_VectorPair p16 = Q6_Wuh_vunpack_Vub(raw);
      const HVX_VectorPair pa = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
      const HVX_VectorPair pb = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));
      const HVX_Vector w[4] = {Q6_V_lo_W(pa), Q6_V_hi_W(pa),
                               Q6_V_lo_W(pb), Q6_V_hi_W(pb)};
      HVX_Vector r[4];
      for (int u = 0; u < 4; ++u) {
        HVX_Vector p = Q6_Vw_vmpyie_VwVuh(vm, w[u]);
        p = Q6_Vw_vadd_VwVw(p, vo);
        r[u] = Q6_Vw_vasr_VwVw(p, vsh);
      }
      const HVX_Vector vh01 = Q6_Vuh_vpack_VwVw_sat(r[1], r[0]);
      const HVX_Vector vh23 = Q6_Vuh_vpack_VwVw_sat(r[3], r[2]);
      hvx_vmemu(dst + i) = Q6_Vub_vpack_VhVh_sat(vh23, vh01);
    }
    for (; i < n; ++i) {
      float f = (float) src[i] * ratio + offset;
      if (f < 0.0f) f = 0.0f;
      if (f > 255.0f) f = 255.0f;
      dst[i] = (uint8_t) (int) (f + 0.5f);
    }
    return;
  }
  const HVX_Vector vr = hvx_vec_splat_f32(ratio);
  const HVX_Vector vo = hvx_vec_splat_f32(offset);
  const HVX_Vector vlo = hvx_vec_splat_f32(0.0f);
  const HVX_Vector vhi = hvx_vec_splat_f32(255.0f);
  const HVX_Vector vhalf = hvx_vec_splat_f32(0.5f);
  size_t i = 0;
  for (; i + 128u <= n; i += 128u) {
    const HVX_Vector raw = hvx_vmemu(src + i);
    const HVX_VectorPair p16 = Q6_Wuh_vunpack_Vub(raw);
    const HVX_VectorPair pa = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
    const HVX_VectorPair pb = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));
    HVX_Vector w[4] = {Q6_V_lo_W(pa), Q6_V_hi_W(pa), Q6_V_lo_W(pb), Q6_V_hi_W(pb)};
    for (int u = 0; u < 4; ++u) {
      HVX_Vector f = Q6_Vsf_equals_Vw(w[u]);
      f = hvx_vec_mul_f32_f32(f, vr);
      f = hvx_vec_add_f32_f32(f, vo);
      f = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, f));
      f = hvx_vec_add_f32_f32(f, vhalf);
      w[u] = Q6_Vw_equals_Vsf(f);
    }
    const HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(w[1], w[0]);
    const HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(w[3], w[2]);
    hvx_vmemu(dst + i) = Q6_Vb_vpacke_VhVh(vh23, vh01);
  }
  for (; i < n; ++i) {
    float f = (float) src[i] * ratio + offset;
    if (f < 0.0f) f = 0.0f;
    if (f > 255.0f) f = 255.0f;
    dst[i] = (uint8_t) (int) (f + 0.5f);
  }
}

static inline const uint8_t *qdq_blk_pix_ptr(const uint8_t *base, uint32_t ncb,
                                              uint32_t cb, uint32_t p) {
  return base + ((size_t) (p >> 6) * ncb + cb) * 2048u +
         (size_t) (p & 63u) * 32u;
}

static inline void qdq_blk_store_pix4(uint8_t *base, uint32_t ncb, uint32_t cb,
                                      uint32_t p, uint32_t nvalid, HVX_Vector v) {
  if (nvalid == 4u && (p & 63u) <= 60u) {
    hvx_vmemu(base + ((size_t) (p >> 6) * ncb + cb) * 2048u +
              (size_t) (p & 63u) * 32u) = v;
    return;
  }
  uint32_t within = p & 63u;
  uint32_t first = 64u - within;
  if (first > nvalid) first = nvalid;
  if (first) {
    hvx_vec_store_u(base + ((size_t) (p >> 6) * ncb + cb) * 2048u +
                    (size_t) within * 32u,
                    first * 32u, v);
  }
  if (nvalid > first) {
    const uint32_t rem = nvalid - first;
    const uint32_t p2 = p + first;
    hvx_vec_store_u(base + ((size_t) (p2 >> 6) * ncb + cb) * 2048u,
                    rem * 32u, Q6_V_vror_VR(v, (int32_t) (first * 32u)));
  }
}

typedef struct {
  const uint8_t *in;
  uint8_t *out;
  uint32_t C, H, W, OH, OW, kh_n, kw_n, sh, sw, pt, pl, ncb;
} QdqMaxPoolBlkArgs;

static inline HVX_Vector qdq_blk_load4pix(const uint8_t *in, uint32_t ncb,
                                          uint32_t cb, uint32_t p) {
  const uint32_t pb = p & 63u;
  const uint8_t *base = in + (((size_t) (p >> 6) * ncb + cb) << 11);
  if (pb <= 60u) return hvx_vmemu(base + (size_t) pb * 32u);
  const uint32_t shift = pb - 60u;  // 1..3 pixels across spatial-tile boundary
  const uint8_t *base2 = base + (size_t) ncb * 2048u;
  HVX_Vector v0 = *(const HVX_Vector *) (base + 60u * 32u);
  HVX_Vector v1 = *(const HVX_Vector *) base2;
  v0 = Q6_V_vror_VR(v0, (int32_t) (shift * 32u));
  v1 = Q6_V_vror_VR(v1, (int32_t) (shift * 32u));
  const HVX_VectorPred pr = Q6_Q_vsetq_R((uint32_t) ((4u - shift) * 32u));
  return Q6_V_vmux_QVV(pr, v0, v1);
}

static void qdq_maxpool_blk_worker(unsigned int nth, unsigned int wi, void *data) {
  const QdqMaxPoolBlkArgs *a = (const QdqMaxPoolBlkArgs *) data;
  const uint32_t parts = (a->ncb < 2u) ? 4u : ((a->ncb < 4u) ? 2u : 1u);
  const uint32_t total = a->ncb * parts;
  const uint32_t t0 = (total * wi) / nth;
  const uint32_t t1 = (total * (wi + 1u)) / nth;
  const HVX_Vector vzero = Q6_V_vzero();
  for (uint32_t task = t0; task < t1; ++task) {
    const uint32_t cb = task / parts;
    const uint32_t part = task % parts;
    const uint32_t oh0 = (a->OH * part) / parts;
    const uint32_t oh1 = (a->OH * (part + 1u)) / parts;
    uint8_t tmp[128] __attribute__((aligned(128)));
    const uint8_t *in = a->in;
    uint8_t *out = a->out;
    const int fast3 = (a->kh_n == 3u && a->kw_n == 3u &&
                       a->sh == 2u && a->sw == 2u);
    for (uint32_t oh = oh0; oh < oh1; ++oh) {
      for (uint32_t ow0 = 0; ow0 < a->OW; ow0 += 4u) {
        uint32_t nvalid = a->OW - ow0;
        if (nvalid > 4u) nvalid = 4u;
        if (fast3 && nvalid == 4u) {
          const int32_t iy0 = (int32_t) (oh * 2u) - (int32_t) a->pt;
          const int32_t ix0 = (int32_t) (ow0 * 2u) - (int32_t) a->pl;
          if (iy0 >= 0 && iy0 + 2 < (int32_t) a->H &&
              ix0 >= 0 && ix0 + 9 < (int32_t) a->W) {
            HVX_Vector acc = vzero;
            for (uint32_t r = 0; r < 3u; ++r) {
              const uint32_t p = (uint32_t) (iy0 + (int32_t) r) * a->W +
                                 (uint32_t) ix0;
              const HVX_Vector a0 = Q6_V_lo_W(Q6_W_vdeal_VVR(
                  qdq_blk_load4pix(in, a->ncb, cb, p + 4u),
                  qdq_blk_load4pix(in, a->ncb, cb, p), -32));
              const HVX_Vector a1 = Q6_V_lo_W(Q6_W_vdeal_VVR(
                  qdq_blk_load4pix(in, a->ncb, cb, p + 5u),
                  qdq_blk_load4pix(in, a->ncb, cb, p + 1u), -32));
              const HVX_Vector a2 = Q6_V_lo_W(Q6_W_vdeal_VVR(
                  qdq_blk_load4pix(in, a->ncb, cb, p + 6u),
                  qdq_blk_load4pix(in, a->ncb, cb, p + 2u), -32));
              acc = Q6_Vub_vmax_VubVub(acc, a0);
              acc = Q6_Vub_vmax_VubVub(acc, a1);
              acc = Q6_Vub_vmax_VubVub(acc, a2);
            }
            qdq_blk_store_pix4(out, a->ncb, cb, oh * a->OW + ow0,
                               nvalid, acc);
            continue;
          }
        }
        HVX_Vector acc = vzero;
        for (uint32_t kh = 0; kh < a->kh_n; ++kh) {
          const int32_t iy = (int32_t) (oh * a->sh + kh) - (int32_t) a->pt;
          if (iy < 0 || iy >= (int32_t) a->H) continue;
          for (uint32_t kw = 0; kw < a->kw_n; ++kw) {
            const int32_t x0 = (int32_t) (ow0 * a->sw + kw) - (int32_t) a->pl;
            HVX_Vector raw = vzero;
            int fast = 0;
            if (nvalid == 4u && x0 >= 0 && a->sw == 1u &&
                (uint32_t) x0 + 3u < a->W) {
              const uint32_t p = (uint32_t) iy * a->W + (uint32_t) x0;
              if ((p & 63u) <= 60u) {
                raw = hvx_vmemu(qdq_blk_pix_ptr(in, a->ncb, cb, p));
                fast = 1;
              }
            } else if (nvalid == 4u && x0 >= 0 && a->sw == 2u &&
                       (uint32_t) x0 + 6u < a->W) {
              const uint32_t p = (uint32_t) iy * a->W + (uint32_t) x0;
              if ((p & 63u) <= 56u) {
                const uint8_t *pp = qdq_blk_pix_ptr(in, a->ncb, cb, p);
                const HVX_Vector v0 = hvx_vmemu(pp);
                const HVX_Vector v1 = hvx_vmemu(pp + 128u);
                raw = Q6_V_lo_W(Q6_W_vdeal_VVR(v1, v0, -32));
                fast = 1;
              }
            }
            if (!fast) {
              for (uint32_t i = 0; i < 128u; ++i) tmp[i] = 0;
              for (uint32_t i = 0; i < nvalid; ++i) {
                const int32_t x = x0 + (int32_t) (i * a->sw);
                if (x < 0 || x >= (int32_t) a->W) continue;
                const uint8_t *srcp = qdq_blk_pix_ptr(in, a->ncb, cb,
                    (uint32_t) iy * a->W + (uint32_t) x);
                uint8_t *dstp = tmp + i * 32u;
                for (uint32_t q = 0; q < 4u; ++q)
                  ((uint64_t *) dstp)[q] = ((const uint64_t *) srcp)[q];
              }
              raw = *(const HVX_Vector *) tmp;
            }
            acc = Q6_Vub_vmax_VubVub(acc, raw);
          }
        }
        qdq_blk_store_pix4(out, a->ncb, cb, oh * a->OW + ow0, nvalid, acc);
      }
    }
  }
  asm volatile("syncht" ::: "memory");
}

static int op_qdq_maxpool_u8(const openhex_htp_desc_t *d) {
  QdqMaxPoolBlkArgs a;
  a.in = (const uint8_t *) (uintptr_t) d->ptr[0];
  a.out = (uint8_t *) (uintptr_t) d->ptr[1];
  a.C = (uint32_t) d->idims[1];
  a.H = (uint32_t) d->idims[2];
  a.W = (uint32_t) d->idims[3];
  a.OH = (uint32_t) d->odims[2];
  a.OW = (uint32_t) d->odims[3];
  a.kh_n = (uint32_t) d->attrs[0];
  a.kw_n = (uint32_t) d->attrs[1];
  a.sh = (uint32_t) d->attrs[2];
  a.sw = (uint32_t) d->attrs[3];
  a.pt = (uint32_t) d->attrs[4];
  a.pl = (uint32_t) d->attrs[5];
  a.ncb = (a.C + 31u) / 32u;
  uint32_t nth = 4u;
  if (nth > a.ncb * 4u) nth = a.ncb * 4u;
  if (nth > 1u) openhex_parallel_run(qdq_maxpool_blk_worker, &a, nth);
  else qdq_maxpool_blk_worker(1u, 0u, &a);
  asm volatile("syncht" ::: "memory");
  return AEE_SUCCESS;
}

typedef struct {
  const uint8_t *in;
  uint8_t *out;
  uint32_t C, HW, nrt, ncb;
  float ratio, offset;
} QdqGapBlkArgs;

static void qdq_gap_blk_worker(unsigned int nth, unsigned int wi, void *data) {
  const QdqGapBlkArgs *a = (const QdqGapBlkArgs *) data;
  const uint32_t cb0 = (a->ncb * wi) / nth;
  const uint32_t cb1 = (a->ncb * (wi + 1u)) / nth;
  const HVX_Vector vidx = *(const HVX_Vector *) g_qdq_idx128;
  const HVX_Vector vzero = Q6_V_vzero();
  for (uint32_t cb = cb0; cb < cb1; ++cb) {
    HVX_Vector acc = vzero;
    for (uint32_t rt = 0; rt < a->nrt; ++rt) {
      const uint8_t *tile = a->in + ((size_t) rt * a->ncb + cb) * 2048u;
      uint32_t valid = a->HW - rt * 64u;
      if (valid > 64u) valid = 64u;
      const uint32_t ng = valid >> 2;
      for (uint32_t rg = 0; rg < ng; ++rg) {
        const HVX_Vector raw = *((const HVX_Vector *) (tile + (size_t) rg * 128u));
        const HVX_VectorPair p16 = Q6_Wuh_vunpack_Vub(raw);
        const HVX_VectorPair pa = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        const HVX_VectorPair pb = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));
        acc = Q6_Vw_vadd_VwVw(acc, Q6_V_lo_W(pa));
        acc = Q6_Vw_vadd_VwVw(acc, Q6_V_hi_W(pa));
        acc = Q6_Vw_vadd_VwVw(acc, Q6_V_lo_W(pb));
        acc = Q6_Vw_vadd_VwVw(acc, Q6_V_hi_W(pb));
      }
      const uint32_t rem = valid & 3u;
      if (rem) {
        HVX_Vector raw = *((const HVX_Vector *) (tile + (size_t) ng * 128u));
        const HVX_VectorPred q = Q6_Q_vcmp_gt_VubVub(
            Q6_Vb_vsplat_R((int32_t) (rem * 32u)), vidx);
        raw = Q6_V_vmux_QVV(q, raw, vzero);
        const HVX_VectorPair p16 = Q6_Wuh_vunpack_Vub(raw);
        const HVX_VectorPair pa = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        const HVX_VectorPair pb = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));
        acc = Q6_Vw_vadd_VwVw(acc, Q6_V_lo_W(pa));
        acc = Q6_Vw_vadd_VwVw(acc, Q6_V_hi_W(pa));
        acc = Q6_Vw_vadd_VwVw(acc, Q6_V_lo_W(pb));
        acc = Q6_Vw_vadd_VwVw(acc, Q6_V_hi_W(pb));
      }
    }
    int32_t sums[32] __attribute__((aligned(128)));
    *((HVX_Vector *) sums) = acc;
    for (uint32_t l = 0; l < 32u; ++l) {
      const uint32_t c = cb * 32u + l;
      if (c >= a->C) break;
      float f = (float) sums[l] * a->ratio + a->offset;
      if (f < 0.0f) f = 0.0f;
      if (f > 255.0f) f = 255.0f;
      a->out[c] = (uint8_t) (int) (f + 0.5f);
    }
  }
  asm volatile("syncht" ::: "memory");
}

static int op_qdq_global_avg_u8(const openhex_htp_desc_t *d) {
  QdqGapBlkArgs a;
  a.in = (const uint8_t *) (uintptr_t) d->ptr[0];
  a.out = (uint8_t *) (uintptr_t) d->ptr[1];
  a.C = (uint32_t) d->idims[1];
  a.HW = (uint32_t) (d->idims[2] * d->idims[3]);
  a.nrt = (a.HW + 63u) / 64u;
  a.ncb = (a.C + 31u) / 32u;
  a.ratio = d->fattr[0];
  a.offset = d->fattr[1];
  uint32_t nth = (a.ncb < 4u) ? a.ncb : 4u;
  if (nth > 1u) openhex_parallel_run(qdq_gap_blk_worker, &a, nth);
  else qdq_gap_blk_worker(1u, 0u, &a);
  return AEE_SUCCESS;
}

typedef struct {
  const uint8_t *a, *b;
  uint8_t *out;
  uint32_t nrt, ncb_a, ncb_b;
  float ra, oa, rb, ob;
} QdqConcatBlkArgs;

static void qdq_concat_blk_worker(unsigned int nth, unsigned int wi, void *data) {
  const QdqConcatBlkArgs *a = (const QdqConcatBlkArgs *) data;
  const uint32_t t0 = (a->nrt * wi) / nth;
  const uint32_t t1 = (a->nrt * (wi + 1u)) / nth;
  const uint32_t ncb_out = a->ncb_a + a->ncb_b;
  const size_t abytes = (size_t) a->ncb_a * 2048u;
  const size_t bbytes = (size_t) a->ncb_b * 2048u;
  for (uint32_t rt = t0; rt < t1; ++rt) {
    uint8_t *od = a->out + (size_t) rt * ncb_out * 2048u;
    const uint8_t *ad = a->a + (size_t) rt * a->ncb_a * 2048u;
    const uint8_t *bd = a->b + (size_t) rt * a->ncb_b * 2048u;
    qdq_requant_bytes_u8(od, ad, abytes, a->ra, a->oa);
    qdq_requant_bytes_u8(od + abytes, bd, bbytes, a->rb, a->ob);
  }
  asm volatile("syncht" ::: "memory");
}

static int op_qdq_concat_u8(const openhex_htp_desc_t *d) {
  const uint32_t C_a = (uint32_t) d->idims[1];
  const uint32_t C_b = (uint32_t) d->kdims[1];
  const uint32_t H = (uint32_t) d->idims[2];
  const uint32_t W = (uint32_t) d->idims[3];
  if ((C_a & 31u) != 0u || (d->odims[1] != (int64_t) (C_a + C_b))) return AEE_EFAILED;
  QdqConcatBlkArgs a;
  a.a = (const uint8_t *) (uintptr_t) d->ptr[0];
  a.b = (const uint8_t *) (uintptr_t) d->ptr[1];
  a.out = (uint8_t *) (uintptr_t) d->ptr[2];
  a.nrt = (H * W + 63u) / 64u;
  a.ncb_a = (C_a + 31u) / 32u;
  a.ncb_b = (C_b + 31u) / 32u;
  a.ra = d->fattr[0]; a.oa = d->fattr[1];
  a.rb = d->fattr[2]; a.ob = d->fattr[3];
  uint32_t nth = (a.nrt >= 8u) ? 4u : ((a.nrt >= 4u) ? 2u : 1u);
  if (nth > 1u) openhex_parallel_run(qdq_concat_blk_worker, &a, nth);
  else qdq_concat_blk_worker(1u, 0u, &a);
  return AEE_SUCCESS;
}

static int op_qdq_copy_u8(const openhex_htp_desc_t *d) {
  size_t n = 1;
  for (int i = 0; i < 4; ++i) n *= (size_t) d->odims[i];
  const uint8_t *in = (const uint8_t *) (uintptr_t) d->ptr[0];
  uint8_t *out = (uint8_t *) (uintptr_t) d->ptr[1];
  if (d->attrs[0] != 0) {
    // Input is in the HMX tile-major blocked layout: convert to NCHW linear
    // before reshaping/requantizing into the consumer's linear layout.
    const uint32_t C = (uint32_t) d->idims[1];
    const uint32_t H = (uint32_t) d->idims[2];
    const uint32_t W = (uint32_t) d->idims[3];
    if ((size_t) C * H * W != n || n > sizeof(g_qdq_nchw_tmp)) return AEE_EBADPARM;
    openhex_qdq_blocked_to_nchw(g_qdq_nchw_tmp, in, C, H, W);
    asm volatile("syncht" ::: "memory");
    in = g_qdq_nchw_tmp;
  }
  qdq_requant_bytes_u8(out, in, n, d->fattr[0], d->fattr[1]);
  asm volatile("syncht" ::: "memory");
  return AEE_SUCCESS;
}

#define DEFINE_QDQ_ADD_FAST_F32(NAME, MODE, RELU)                             \
static __attribute__((noinline)) void NAME(                                   \
    const float *params, const uint8_t *b0, const uint8_t *b1,                \
    const float *acc_in, uint8_t *qout, float *tail, size_t n) {              \
  const int B = (MODE) ? 1 : 2;                                               \
  const float s0 = params[0], o0 = params[1];                                 \
  const float s1 = (MODE) ? 0.0f : params[2];                                 \
  const float o1 = (MODE) ? 0.0f : params[3];                                 \
  const float inv = params[2 * B];                                            \
  const float zp = params[2 * B + 1];                                         \
  const HVX_Vector vzero = Q6_V_vzero();                                      \
  const HVX_Vector vlo = hvx_vec_splat_f32(0.0f);                             \
  const HVX_Vector vhi = hvx_vec_splat_f32(255.0f);                           \
  const HVX_Vector vhalf = hvx_vec_splat_f32(0.5f);                           \
  const HVX_Vector vs0 = hvx_vec_splat_f32(s0);                               \
  const HVX_Vector vo0 = hvx_vec_splat_f32(o0);                               \
  const HVX_Vector vs1 = hvx_vec_splat_f32(s1);                               \
  const HVX_Vector vo1 = hvx_vec_splat_f32(o1);                               \
  const HVX_Vector vr = hvx_vec_splat_f32(inv);                               \
  const HVX_Vector vz = hvx_vec_splat_f32(zp);                                \
  size_t ii = 0;                                                              \
  for (; ii + 128u <= n; ii += 128u) {                                        \
    HVX_Vector acc0, acc1, acc2, acc3;                                        \
    if (MODE) {                                                               \
      acc0 = hvx_vmemu(acc_in + ii +  0u);                                    \
      acc1 = hvx_vmemu(acc_in + ii + 32u);                                    \
      acc2 = hvx_vmemu(acc_in + ii + 64u);                                    \
      acc3 = hvx_vmemu(acc_in + ii + 96u);                                    \
    }                                                                         \
    {                                                                         \
      const HVX_Vector raw = hvx_vmemu(b0 + ii);                              \
      const HVX_VectorPair p16 = Q6_Wuh_vunpack_Vub(raw);                     \
      const HVX_VectorPair pa = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));             \
      const HVX_VectorPair pb = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));             \
      HVX_Vector w0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(pa));                        \
      HVX_Vector w1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(pa));                        \
      HVX_Vector w2 = Q6_Vsf_equals_Vw(Q6_V_lo_W(pb));                        \
      HVX_Vector w3 = Q6_Vsf_equals_Vw(Q6_V_hi_W(pb));                        \
      w0 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(w0, vs0), vo0);            \
      w1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(w1, vs0), vo0);            \
      w2 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(w2, vs0), vo0);            \
      w3 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(w3, vs0), vo0);            \
      if (MODE) {                                                             \
        acc0 = hvx_vec_add_f32_f32(acc0, w0);                                 \
        acc1 = hvx_vec_add_f32_f32(acc1, w1);                                 \
        acc2 = hvx_vec_add_f32_f32(acc2, w2);                                 \
        acc3 = hvx_vec_add_f32_f32(acc3, w3);                                 \
      } else {                                                                \
        acc0 = w0; acc1 = w1; acc2 = w2; acc3 = w3;                           \
      }                                                                       \
    }                                                                         \
    if (!(MODE)) {                                                            \
      const HVX_Vector raw = hvx_vmemu(b1 + ii);                              \
      const HVX_VectorPair p16 = Q6_Wuh_vunpack_Vub(raw);                     \
      const HVX_VectorPair pa = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));             \
      const HVX_VectorPair pb = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));             \
      HVX_Vector w0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(pa));                        \
      HVX_Vector w1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(pa));                        \
      HVX_Vector w2 = Q6_Vsf_equals_Vw(Q6_V_lo_W(pb));                        \
      HVX_Vector w3 = Q6_Vsf_equals_Vw(Q6_V_hi_W(pb));                        \
      w0 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(w0, vs1), vo1);            \
      w1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(w1, vs1), vo1);            \
      w2 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(w2, vs1), vo1);            \
      w3 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(w3, vs1), vo1);            \
      acc0 = hvx_vec_add_f32_f32(acc0, w0);                                   \
      acc1 = hvx_vec_add_f32_f32(acc1, w1);                                   \
      acc2 = hvx_vec_add_f32_f32(acc2, w2);                                   \
      acc3 = hvx_vec_add_f32_f32(acc3, w3);                                   \
    }                                                                         \
    if (RELU) {                                                               \
      acc0 = Q6_Vsf_vmax_VsfVsf(vzero, acc0);                                 \
      acc1 = Q6_Vsf_vmax_VsfVsf(vzero, acc1);                                 \
      acc2 = Q6_Vsf_vmax_VsfVsf(vzero, acc2);                                 \
      acc3 = Q6_Vsf_vmax_VsfVsf(vzero, acc3);                                 \
    }                                                                         \
    HVX_Vector q0 = hvx_vec_add_f32_f32(                                      \
        Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi,                       \
            hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(acc0, vr), vz))),         \
        hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(acc0, vr), vz));              \
    (void) q0;                                                                \
    HVX_Vector f0 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(acc0, vr), vz);   \
    HVX_Vector f1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(acc1, vr), vz);   \
    HVX_Vector f2 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(acc2, vr), vz);   \
    HVX_Vector f3 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(acc3, vr), vz);   \
    f0 = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, f0));                \
    f1 = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, f1));                \
    f2 = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, f2));                \
    f3 = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, f3));                \
    f0 = hvx_vec_add_f32_f32(f0, vhalf);                                      \
    f1 = hvx_vec_add_f32_f32(f1, vhalf);                                      \
    f2 = hvx_vec_add_f32_f32(f2, vhalf);                                      \
    f3 = hvx_vec_add_f32_f32(f3, vhalf);                                      \
    q0 = Q6_Vw_equals_Vsf(f0);                                                \
    const HVX_Vector q1 = Q6_Vw_equals_Vsf(f1);                               \
    const HVX_Vector q2 = Q6_Vw_equals_Vsf(f2);                               \
    const HVX_Vector q3 = Q6_Vw_equals_Vsf(f3);                               \
    const HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(q1, q0);                        \
    const HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(q3, q2);                        \
    hvx_vmemu(qout + ii) = Q6_Vb_vpacke_VhVh(vh23, vh01);                     \
    if (tail) {                                                               \
      hvx_vmemu(tail + ii +  0u) = acc0;                                      \
      hvx_vmemu(tail + ii + 32u) = acc1;                                      \
      hvx_vmemu(tail + ii + 64u) = acc2;                                      \
      hvx_vmemu(tail + ii + 96u) = acc3;                                      \
    }                                                                         \
  }                                                                           \
  for (; ii < n; ++ii) {                                                      \
    float acc = (MODE) ? acc_in[ii] : 0.0f;                                   \
    acc += (float) b0[ii] * s0 + o0;                                          \
    if (!(MODE)) acc += (float) b1[ii] * s1 + o1;                             \
    if (RELU && acc < 0.0f) acc = 0.0f;                                       \
    float f = acc * inv + zp;                                                 \
    if (f < 0.0f) f = 0.0f;                                                   \
    if (f > 255.0f) f = 255.0f;                                               \
    qout[ii] = (uint8_t) (int) (f + 0.5f);                                    \
    if (tail) tail[ii] = acc;                                                 \
  }                                                                           \
  asm volatile("syncht" ::: "memory");                                        \
}

DEFINE_QDQ_ADD_FAST_F32(add_fast_m0_r0, 0, 0)
DEFINE_QDQ_ADD_FAST_F32(add_fast_m0_r1, 0, 1)
DEFINE_QDQ_ADD_FAST_F32(add_fast_m1_r0, 1, 0)
DEFINE_QDQ_ADD_FAST_F32(add_fast_m1_r1, 1, 1)

typedef struct {
  int32_t s0, s1;       // branch scale * 2^20
  int32_t off0, off1;   // branch offset * 2^20
  int32_t m;            // output quant multiplier (positive <= 65535)
  int32_t zpoff;        // zp * 2^sh + half
  int32_t clo, chi;     // accumulator saturation limits
  uint32_t sh, rsh;
  uint32_t tr_in, tr_out; // packed int16 tail right-shift amounts
} QdqAddFix;

static struct { uint64_t key; uint32_t rsh; } g_tail_r_map[64];
static uint32_t g_tail_r_n = 0;
static void tail_r_put(uint64_t key, uint32_t r) {
  for (uint32_t i = 0; i < g_tail_r_n; ++i)
    if (g_tail_r_map[i].key == key) { g_tail_r_map[i].rsh = r; return; }
  if (g_tail_r_n < 64u) { g_tail_r_map[g_tail_r_n].key = key; g_tail_r_map[g_tail_r_n].rsh = r; g_tail_r_n++; }
}
static int tail_r_get(uint64_t key, uint32_t *r) {
  for (uint32_t i = 0; i < g_tail_r_n; ++i)
    if (g_tail_r_map[i].key == key) { *r = g_tail_r_map[i].rsh; return 1; }
  return 0;
}
static int tail_r_from_inv(float inv, uint32_t *out) {
  if (!(inv >= 1.0f) || inv > 4096.0f) return 0;
  float x = 32.0f * inv;
  int e = 0;
  while (e < 20 && (float) (1u << e) < x) ++e;
  int r = 20 - e;
  if (r < 0) r = 0;
  if (r > 14) return 0;
  *out = (uint32_t) r;
  return 1;
}

#define DEFINE_QDQ_ADD_FIX(NAME, MODE, RELU)                                  \
static __attribute__((noinline)) void NAME(                                   \
    const QdqAddFix *fx, const uint8_t *b0, const uint8_t *b1,                \
    const uint16_t *tail_in, uint8_t *qout, int16_t *tail_out, size_t n) {    \
  const HVX_Vector v_s0 = Q6_V_vsplat_R(fx->s0);                              \
  const HVX_Vector v_s1 = Q6_V_vsplat_R(fx->s1);                              \
  const HVX_Vector v_off0 = Q6_V_vsplat_R(fx->off0);                          \
  const HVX_Vector v_off = Q6_V_vsplat_R((MODE) ? fx->off0                   \
                                                : (fx->off0 + fx->off1));     \
  const HVX_Vector v_m = Q6_V_vsplat_R(fx->m);                                \
  const HVX_Vector v_offq = Q6_V_vsplat_R(fx->zpoff);                         \
  const HVX_Vector v_sh = Q6_V_vsplat_R((int32_t) fx->sh);                    \
  const HVX_Vector v_rsh = Q6_V_vsplat_R((int32_t) fx->rsh);                  \
  const HVX_Vector v_trin = Q6_V_vsplat_R((int32_t) fx->tr_in);               \
  const HVX_Vector v_trout = Q6_V_vsplat_R((int32_t) fx->tr_out);             \
  const HVX_Vector v_clo = Q6_V_vsplat_R(fx->clo);                            \
  const HVX_Vector v_chi = Q6_V_vsplat_R(fx->chi);                            \
  const HVX_Vector v_zero = Q6_V_vsplat_R(0);                                 \
  const HVX_Vector v_1 = Q6_V_vsplat_R(1);                                    \
  size_t ii = 0;                                                              \
  _Pragma("clang loop unroll_count(2)")                                       \
  for (; ii + 128u <= n; ii += 128u) {                                        \
    HVX_Vector acc[4];                                                        \
    if (MODE) {                                                               \
      const HVX_Vector raw0 = *((const HVX_Vector *) ((const uint8_t *) (tail_in + ii)));    \
      const HVX_Vector raw1 = *((const HVX_Vector *) ((const uint8_t *) (tail_in + ii + 64u))); \
      const HVX_VectorPair p0 = Q6_Ww_vunpack_Vh(raw0);                       \
      const HVX_VectorPair p1 = Q6_Ww_vunpack_Vh(raw1);                       \
      const HVX_Vector tv[4] = {Q6_V_lo_W(p0), Q6_V_hi_W(p0),                 \
                                Q6_V_lo_W(p1), Q6_V_hi_W(p1)};                \
      const HVX_Vector raw = *((const HVX_Vector *) (b0 + ii));                              \
      const HVX_VectorPair p16 = Q6_Wuh_vunpack_Vub(raw);                     \
      const HVX_VectorPair pa = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));             \
      const HVX_VectorPair pb = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));             \
      const HVX_Vector bv[4] = {Q6_V_lo_W(pa), Q6_V_hi_W(pa),                 \
                                Q6_V_lo_W(pb), Q6_V_hi_W(pb)};                \
      for (int j = 0; j < 4; ++j) {                                           \
        HVX_Vector r = Q6_Vw_vmpyieacc_VwVwVuh(v_off0, v_s0, bv[j]);          \
        HVX_Vector t = Q6_Vw_vasl_VwVw(tv[j], v_trin);                        \
        acc[j] = Q6_Vw_vadd_VwVw(t, r);                                       \
      }                                                                       \
    } else {                                                                  \
      const HVX_Vector raw0 = *((const HVX_Vector *) (b0 + ii));                             \
      const HVX_Vector raw1 = *((const HVX_Vector *) (b1 + ii));                             \
      const HVX_VectorPair p0 = Q6_Wuh_vunpack_Vub(raw0);                     \
      const HVX_VectorPair q0 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p0));              \
      const HVX_VectorPair q1 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p0));              \
      const HVX_VectorPair p1 = Q6_Wuh_vunpack_Vub(raw1);                     \
      const HVX_VectorPair r0 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p1));              \
      const HVX_VectorPair r1 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p1));              \
      const HVX_Vector b0v[4] = {Q6_V_lo_W(q0), Q6_V_hi_W(q0),                \
                                  Q6_V_lo_W(q1), Q6_V_hi_W(q1)};              \
      const HVX_Vector b1v[4] = {Q6_V_lo_W(r0), Q6_V_hi_W(r0),                \
                                  Q6_V_lo_W(r1), Q6_V_hi_W(r1)};              \
      for (int j = 0; j < 4; ++j) {                                           \
        HVX_Vector a = Q6_Vw_vmpyieacc_VwVwVuh(v_off, v_s0, b0v[j]);          \
        acc[j] = Q6_Vw_vmpyieacc_VwVwVuh(a, v_s1, b1v[j]);                    \
      }                                                                       \
    }                                                                         \
    if (RELU) {                                                               \
      for (int j = 0; j < 4; ++j) acc[j] = Q6_Vw_vmax_VwVw(acc[j], v_zero);  \
    }                                                                         \
    if (tail_out) {                                                           \
      HVX_Vector t[4];                                                        \
      const HVX_Vector half = Q6_Vw_vasl_VwVw(v_1, Q6_Vw_vsub_VwVw(v_trout, v_1)); \
      const HVX_Vector zt = Q6_V_vzero();                                     \
      const HVX_VectorPred qz = Q6_Q_vcmp_eq_VwVw(v_trout, zt);               \
      const HVX_Vector hsel = Q6_V_vmux_QVV(qz, zt, half);                    \
      for (int j = 0; j < 4; ++j) {                                           \
        HVX_Vector a = Q6_Vw_vadd_VwVw(acc[j], hsel);                         \
        t[j] = Q6_Vw_vasr_VwVw(a, v_trout);                                   \
      }                                                                       \
      const HVX_Vector r0 = Q6_Vh_vpack_VwVw_sat(t[1], t[0]);                 \
      const HVX_Vector r1 = Q6_Vh_vpack_VwVw_sat(t[3], t[2]);                 \
      *((HVX_Vector *) ((uint8_t *) (tail_out + ii))) = r0;                            \
      *((HVX_Vector *) ((uint8_t *) (tail_out + ii + 64u))) = r1;                      \
    }                                                                         \
    HVX_Vector r[4];                                                          \
    for (int j = 0; j < 4; ++j) {                                             \
      HVX_Vector a = Q6_Vw_vmin_VwVw(v_chi, Q6_Vw_vmax_VwVw(v_clo, acc[j]));  \
      a = Q6_Vw_vasr_VwVw(a, v_rsh);                                          \
      r[j] = Q6_Vw_vmpyieacc_VwVwVuh(v_offq, a, v_m);                         \
      r[j] = Q6_Vw_vasr_VwVw(r[j], v_sh);                                     \
    }                                                                         \
    const HVX_Vector vh01 = Q6_Vuh_vpack_VwVw_sat(r[1], r[0]);                \
    const HVX_Vector vh23 = Q6_Vuh_vpack_VwVw_sat(r[3], r[2]);                \
    *((HVX_Vector *) (qout + ii)) = Q6_Vub_vpack_VhVh_sat(vh23, vh01);        \
  }                                                                           \
  for (; ii < n; ++ii) {                                                      \
    int32_t acc = 0;                                                          \
    if (MODE) {                                                               \
      int32_t tv = ((int32_t) (int16_t) tail_in[ii]) << fx->tr_in;            \
      acc = tv + (int32_t) b0[ii] * (int32_t) fx->s0 + fx->off0;              \
    } else {                                                                  \
      acc = (int32_t) b0[ii] * (int32_t) fx->s0 + fx->off0 +                 \
            (int32_t) b1[ii] * (int32_t) fx->s1 + fx->off1;                   \
    }                                                                         \
    if (RELU && acc < 0) acc = 0;                                             \
    if (tail_out) {                                                           \
      int32_t t = acc;                                                        \
      if (fx->tr_out) t = (t + (1 << (fx->tr_out - 1u))) >> fx->tr_out;      \
      if (t < -32768) t = -32768;                                             \
      if (t > 32767) t = 32767;                                               \
      tail_out[ii] = (int16_t) t;                                             \
    }                                                                         \
    int32_t a = acc;                                                          \
    if (a < fx->clo) a = fx->clo;                                             \
    if (a > fx->chi) a = fx->chi;                                             \
    a >>= fx->rsh;                                                            \
    int64_t prod = (int64_t) a * (int64_t) fx->m;                             \
    int64_t r = (prod + (int64_t) fx->zpoff) >> fx->sh;                       \
    if (r < 0) r = 0;                                                         \
    if (r > 255) r = 255;                                                     \
    qout[ii] = (uint8_t) r;                                                   \
  }                                                                           \
  asm volatile("syncht" ::: "memory");                                        \
}

DEFINE_QDQ_ADD_FIX(add_fix_m0_r0, 0, 0)
DEFINE_QDQ_ADD_FIX(add_fix_m0_r1, 0, 1)
DEFINE_QDQ_ADD_FIX(add_fix_m1_r0, 1, 0)
DEFINE_QDQ_ADD_FIX(add_fix_m1_r1, 1, 1)

static inline int qdq_add_fix_from_params(const float *params, int mode,
                                          QdqAddFix *fx) {
  const int B = mode ? 1 : 2;
  const float s0 = params[0], o0 = params[1];
  const float s1 = mode ? 0.0f : params[2];
  const float o1 = mode ? 0.0f : params[3];
  const float inv = params[2 * B], zp = params[2 * B + 1];
  if (!(s0 >= 0.0f) || !(s1 >= 0.0f) || !(inv > 0.0f) || !(zp >= 0.0f)) return 0;
  const float F = 1048576.0f; // 2^20
  const float fs0 = s0 * F, fs1 = s1 * F;
  const float fo0 = o0 * F, fo1 = o1 * F;
  if (!(fs0 < 1.0e9f) || !(fs1 < 1.0e9f)) return 0;
  if (!(fo0 > -1.0e9f && fo0 < 1.0e9f) || !(fo1 > -1.0e9f && fo1 < 1.0e9f)) return 0;
  const float K = inv / F;
  if (!(K > 1.0e-9f)) return 0;
  // Choose E so K*2^E ~ [15000,30000), split E into rsh + sh with sh<=22.
  float v = 30000.0f / K;
  int E = 0;
  while (E < 40 && v > 2.0f) { v *= 0.5f; ++E; }
  if (E < 0) E = 0;
  int sh = (E <= 22) ? E : 22;
  int rsh = E - sh;
  float mf = K * (float) (1ULL << E);
  int32_t m = (int32_t) (mf + 0.5f);
  if (m < 1) m = 1;
  if (m > 30000) m = 30000;
  if (sh < 1) return 0;
  const float invK = 1.0f / K;
  const float lo_f = (-2.0f - zp) * invK;
  const float hi_f = (257.0f - zp) * invK;
  if (!(lo_f > -1.0e9f && hi_f < 1.0e9f) || lo_f >= hi_f) return 0;
  int32_t lo = (int32_t) lo_f; if ((float) lo > lo_f) lo--;
  int32_t hi = (int32_t) hi_f; if ((float) hi < hi_f) hi++;
  const float zp_sc = zp * (float) (1u << sh);
  // The output requant computes (a * m + zpoff) in signed 32-bit lanes.
  // Check the worst-case magnitude explicitly instead of rejecting large sh.
  double max_a = (double) (lo < 0 ? -(int64_t) lo : (int64_t) lo);
  double max_b = (double) (hi < 0 ? -(int64_t) hi : (int64_t) hi);
  if (max_b > max_a) max_a = max_b;
  max_a = (max_a / (double) (1u << rsh)) + 2.0;
  const double max_prod = max_a * (double) m + (double) zp_sc +
                          (double) (1u << (sh - 1));
  if (!(max_prod < 2.0e9)) return 0;
  fx->s0 = (int32_t) (fs0 + 0.5f);
  fx->s1 = (int32_t) (fs1 + 0.5f);
  fx->off0 = (int32_t) (fo0 + (fo0 >= 0.0f ? 0.5f : -0.5f));
  fx->off1 = (int32_t) (fo1 + (fo1 >= 0.0f ? 0.5f : -0.5f));
  fx->m = m;
  fx->sh = (uint32_t) sh;
  fx->rsh = (uint32_t) rsh;
  fx->zpoff = (int32_t) (zp_sc + 0.5f) + (int32_t) (1u << (sh - 1));
  fx->clo = lo;
  fx->chi = hi;
  return 1;
}


typedef struct {
  int kind;  // 0=m0r0,1=m0r1,2=m1r0,3=m1r1
  int use_fix;
  QdqAddFix fx;
  const float *params;
  const uint8_t *b0, *b1;
  const float *acc_in;
  uint8_t *qout;
  float *tail;
  size_t n;
} QdqAddParArgs;

static void qdq_add_par_worker(unsigned int nth, unsigned int wi, void *data) {
  QdqAddParArgs *a = (QdqAddParArgs *) data;
  const size_t blocks = (a->n + 127u) / 128u;
  const size_t b0 = (blocks * wi) / nth;
  const size_t b1 = (blocks * (wi + 1u)) / nth;
  size_t start = b0 * 128u;
  size_t end = b1 * 128u;
  if (start > a->n) start = a->n;
  if (end > a->n) end = a->n;
  if (start >= end) return;
  const size_t cnt = end - start;
  const float *acc = a->acc_in ? a->acc_in + start : NULL;
  float *tail = a->tail ? a->tail + start : NULL;
  if (a->use_fix) {
    const uint16_t *tin = a->acc_in ? (const uint16_t *) ((const uint8_t *) a->acc_in + start * 2u) : NULL;
    int16_t *tout = a->tail ? (int16_t *) ((uint8_t *) a->tail + start * 2u) : NULL;
    if (a->kind == 0)
      add_fix_m0_r0(&a->fx, a->b0 + start, a->b1 + start, tin,
                    a->qout + start, tout, cnt);
    else if (a->kind == 1)
      add_fix_m0_r1(&a->fx, a->b0 + start, a->b1 + start, tin,
                    a->qout + start, tout, cnt);
    else if (a->kind == 2)
      add_fix_m1_r0(&a->fx, a->b0 + start, NULL, tin,
                    a->qout + start, tout, cnt);
    else
      add_fix_m1_r1(&a->fx, a->b0 + start, NULL, tin,
                    a->qout + start, tout, cnt);
    return;
  }
  if (a->kind == 0)
    add_fast_m0_r0(a->params, a->b0 + start, a->b1 + start, acc,
                   a->qout + start, tail, cnt);
  else if (a->kind == 1)
    add_fast_m0_r1(a->params, a->b0 + start, a->b1 + start, acc,
                   a->qout + start, tail, cnt);
  else if (a->kind == 2)
    add_fast_m1_r0(a->params, a->b0 + start, NULL, acc,
                   a->qout + start, tail, cnt);
  else
    add_fast_m1_r1(a->params, a->b0 + start, NULL, acc,
                   a->qout + start, tail, cnt);
}


// Fused QDQ residual Add (+ optional Relu) chain.  Up to 2 stages per op.
// attrs[0]=mode (0=start from branches, 1=continue from float ptr0),
// attrs[1]=S stages, attrs[2]=relu mask bits.
// ptr[0]=branch0 (start) or float acc_in (continue), ptr[1..2]=branches,
// ptr[3..4]=uint8 outputs q0/q1, ptr[5]=optional float tail, ptr[7]=params.
// params: [branch scale, offset]*B then [stage inv_scale, out_zp]*S.
static int op_qdq_add_chain(const openhex_htp_desc_t *d) {
  const int mode = (int) d->attrs[0];
  const int S = (int) d->attrs[1];
  const uint32_t relu_mask = (uint32_t) d->attrs[2];
  if (S < 1 || S > 2) return AEE_EBADPARM;
  const int B = mode ? S : (S + 1);
  const float *params = fptr(d->ptr[7]);
  const float *acc_in = mode ? fptr(d->ptr[0]) : NULL;
  const uint8_t *bq[3];
  if (mode) {
    bq[0] = (const uint8_t *) (uintptr_t) d->ptr[1];
    bq[1] = (const uint8_t *) (uintptr_t) d->ptr[2];
  } else {
    bq[0] = (const uint8_t *) (uintptr_t) d->ptr[0];
    bq[1] = (const uint8_t *) (uintptr_t) d->ptr[1];
    bq[2] = (const uint8_t *) (uintptr_t) d->ptr[2];
  }
  uint8_t *qo[2] = {(uint8_t *) (uintptr_t) d->ptr[3],
                    (uint8_t *) (uintptr_t) d->ptr[4]};
  float *tail = d->ptr[5] ? fptr_mut(d->ptr[5]) : NULL;
  const uint32_t add_C = (uint32_t) d->odims[1];
  const uint32_t add_S = (uint32_t) (d->odims[2] * d->odims[3]);
  const uint32_t add_cpad = (add_C + 31u) & ~31u;
  const uint32_t add_spad = (add_S + 63u) & ~63u;
  const size_t n = (size_t) add_cpad * (size_t) add_spad;
  if (S == 1 && B <= 2) {
    const bool relu = (relu_mask & 1u) != 0u;
    QdqAddParArgs pa;
    pa.kind = (mode ? 2 : 0) + (relu ? 1 : 0);
    pa.use_fix = qdq_add_fix_from_params(params, mode, &pa.fx);
    pa.params = params;
    if (pa.use_fix) {
      const int B = mode ? 1 : 2;
      const float inv = params[2 * B];
      uint32_t r_in = 0, r_out = 0;
      int ok_tail = 1;
      if (mode) {
        if (!tail_r_get(d->ptr[0], &r_in)) {
          const float ratio = (2 * B + 2 < 7 && params[2 * B + 2] > 0.0f) ? params[2 * B + 2] : 1.0f;
          if (!tail_r_from_inv(inv / ratio, &r_in)) ok_tail = 0;
        }
      }
      if (tail && !tail_r_from_inv(inv, &r_out)) ok_tail = 0;
      if (!ok_tail) pa.use_fix = 0;
      else {
        pa.fx.tr_in = r_in; pa.fx.tr_out = r_out;
        if (tail) tail_r_put(d->ptr[5], r_out);
        if (g_tail_vtcm) {
          if (mode) pa.acc_in = (const float *) (uintptr_t) g_tail_vtcm;
          if (tail) pa.tail = (float *) (uintptr_t) g_tail_vtcm;
        }
      }
    }
    pa.b0 = bq[0];
    pa.b1 = mode ? NULL : bq[1];
    pa.acc_in = mode ? acc_in : NULL;
    pa.qout = qo[0];
    pa.tail = tail;
    pa.n = n;
    if (n >= 16384u) {
      openhex_parallel_run(qdq_add_par_worker, &pa, 4u);
      asm volatile("syncht" ::: "memory");
    } else {
      qdq_add_par_worker(1u, 0u, &pa);
    }
    return AEE_SUCCESS;
  }
  const HVX_Vector vzero = Q6_V_vzero();
  const HVX_Vector vlo = hvx_vec_splat_f32(0.0f);
  const HVX_Vector vhi = hvx_vec_splat_f32(255.0f);
  const HVX_Vector vhalf = hvx_vec_splat_f32(0.5f);
  const HVX_Vector vmax0 = hvx_vec_splat_f32(0.0f);
  size_t idx = 0;
  for (; idx + 128u <= n; idx += 128u) {
    HVX_Vector acc[4];
    if (mode) {
      for (int u = 0; u < 4; ++u) acc[u] = hvx_vmemu(acc_in + idx + (size_t) u * 32u);
    } else {
      for (int u = 0; u < 4; ++u) acc[u] = vzero;
    }
    for (int j = 0; j < B; ++j) {
      const HVX_Vector raw = hvx_vmemu(bq[j] + idx);
      const HVX_VectorPair p16 = Q6_Wuh_vunpack_Vub(raw);
      const HVX_VectorPair pa = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
      const HVX_VectorPair pb = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));
      HVX_Vector w4[4] = {Q6_V_lo_W(pa), Q6_V_hi_W(pa), Q6_V_lo_W(pb), Q6_V_hi_W(pb)};
      const HVX_Vector vs = hvx_vec_splat_f32(params[2 * j]);
      const HVX_Vector vo = hvx_vec_splat_f32(params[2 * j + 1]);
      for (int u = 0; u < 4; ++u) {
        HVX_Vector f = Q6_Vsf_equals_Vw(w4[u]);
        f = hvx_vec_mul_f32_f32(f, vs);
        f = hvx_vec_add_f32_f32(f, vo);
        acc[u] = hvx_vec_add_f32_f32(acc[u], f);
      }
    }
    for (int i = 0; i < S; ++i) {
      const bool do_relu = ((relu_mask >> i) & 1u) != 0u;
      if (do_relu) {
        for (int u = 0; u < 4; ++u)
          acc[u] = Q6_Vsf_vmax_VsfVsf(vmax0, acc[u]);
      }
      const HVX_Vector vr = hvx_vec_splat_f32(params[2 * B + 2 * i]);
      const HVX_Vector vz = hvx_vec_splat_f32(params[2 * B + 2 * i + 1]);
      HVX_Vector qv[4];
      for (int u = 0; u < 4; ++u) {
        HVX_Vector f = hvx_vec_mul_f32_f32(acc[u], vr);
        f = hvx_vec_add_f32_f32(f, vz);
        f = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, f));
        f = hvx_vec_add_f32_f32(f, vhalf);
        qv[u] = Q6_Vw_equals_Vsf(f);
      }
      const HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(qv[1], qv[0]);
      const HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(qv[3], qv[2]);
      hvx_vmemu(qo[i] + idx) = Q6_Vb_vpacke_VhVh(vh23, vh01);
    }
    if (tail) {
      for (int u = 0; u < 4; ++u)
        hvx_vmemu(tail + idx + (size_t) u * 32u) = acc[u];
    }
  }
  for (; idx < n; ++idx) {
    float acc = mode ? acc_in[idx] : 0.0f;
    for (int j = 0; j < B; ++j) {
      acc += (float) bq[j][idx] * params[2 * j] + params[2 * j + 1];
    }
    for (int i = 0; i < S; ++i) {
      if (((relu_mask >> i) & 1u) != 0u && acc < 0.0f) acc = 0.0f;
      float f = acc * params[2 * B + 2 * i] + params[2 * B + 2 * i + 1];
      if (f < 0.0f) f = 0.0f;
      if (f > 255.0f) f = 255.0f;
      qo[i][idx] = (uint8_t) (int) (f + 0.5f);
    }
    if (tail) tail[idx] = acc;
  }
  asm volatile("syncht" ::: "memory");
  return AEE_SUCCESS;
}

static int op_qdq_transpose_u8(const openhex_htp_desc_t *d) {
  const uint8_t *in = (const uint8_t *) (uintptr_t) d->ptr[0];
  uint8_t *out = (uint8_t *) (uintptr_t) d->ptr[1];
  const int perm[4] = {(int) d->attrs[0], (int) d->attrs[1],
                       (int) d->attrs[2], (int) d->attrs[3]};
  const int64_t *id = d->idims;
  const int64_t *od = d->odims;
  // Special fast-ish path for NHWC [1,H,W,C] -> NCHW [1,C,H,W].
  if (perm[0] == 0 && perm[1] == 3 && perm[2] == 1 && perm[3] == 2 &&
      id[0] == 1) {
    const int64_t H = id[1], W = id[2], C = id[3];
    const int64_t plane = H * W;
    if (C == 3) {
      const uint8_t *p = in;
      uint8_t *o0 = out, *o1 = out + plane, *o2 = out + 2 * plane;
      for (int64_t i = 0; i < plane; ++i) {
        o0[i] = p[3 * i + 0];
        o1[i] = p[3 * i + 1];
        o2[i] = p[3 * i + 2];
      }
      asm volatile("syncht" ::: "memory");
      return AEE_SUCCESS;
    }
  }
  const int64_t is[4] = {id[1] * id[2] * id[3], id[2] * id[3], id[3], 1};
  int64_t idx = 0;
  for (int64_t o0 = 0; o0 < od[0]; ++o0)
    for (int64_t o1 = 0; o1 < od[1]; ++o1)
      for (int64_t o2 = 0; o2 < od[2]; ++o2)
        for (int64_t o3 = 0; o3 < od[3]; ++o3, ++idx) {
          const int64_t oc[4] = {o0, o1, o2, o3};
          int64_t ii = 0;
          for (int k = 0; k < 4; ++k) ii += oc[k] * is[perm[k]];
          out[idx] = in[ii];
        }
  asm volatile("syncht" ::: "memory");
  return AEE_SUCCESS;
}

static void op_transpose_f32(const openhex_htp_desc_t *d) {
  const int64_t *od = d->odims;
  const int64_t *id = d->idims;
  const float *in = fptr(d->ptr[0]);
  float *out = fptr_mut(d->ptr[1]);
  int perm[4];
  for (int k = 0; k < 4; ++k) perm[k] = (int) d->attrs[k];
  int valid = 1;
  for (int k = 0; k < 4; ++k) {
    if (perm[k] < 0 || perm[k] > 3) valid = 0;
  }
  if (!valid) return;
  const int64_t in_s[4] = {id[1] * id[2] * id[3], id[2] * id[3], id[3], 1};
  int64_t oc[4];
  int64_t idx = 0;
  for (oc[0] = 0; oc[0] < od[0]; ++oc[0]) {
    for (oc[1] = 0; oc[1] < od[1]; ++oc[1]) {
      for (oc[2] = 0; oc[2] < od[2]; ++oc[2]) {
        for (oc[3] = 0; oc[3] < od[3]; ++oc[3], ++idx) {
          int64_t ic[4];
          for (int k = 0; k < 4; ++k) ic[perm[k]] = oc[k];
          const int64_t ii = ic[0] * in_s[0] + ic[1] * in_s[1] + ic[2] * in_s[2] + ic[3];
          out[idx] = in[ii];
        }
      }
    }
  }
  asm volatile("syncht" ::: "memory");
}

typedef struct {
  const float *in;
  uint8_t *out;
  int64_t n;
  float inv;
  int zp, dtype;
} QdqQuantArgs;

static void qdq_quant_worker(unsigned int nth, unsigned int wi, void *data) {
  const QdqQuantArgs *a = (const QdqQuantArgs *) data;
  const HVX_Vector vinv = hvx_vec_splat_f32(a->inv);
  const HVX_Vector vzp = hvx_vec_splat_f32((float) a->zp);
  const HVX_Vector vhalf = hvx_vec_splat_f32(0.5f);
  const HVX_Vector vlo = hvx_vec_splat_f32(a->dtype ? -128.0f : 0.0f);
  const HVX_Vector vhi = hvx_vec_splat_f32(a->dtype ? 127.0f : 255.0f);
  const int64_t blocks = a->n / 128;
  const int64_t b0 = (blocks * wi) / nth;
  const int64_t b1 = (blocks * (wi + 1u)) / nth;
  for (int64_t b = b0; b < b1; ++b) {
    const int64_t i = b * 128;
    HVX_Vector w[4];
    for (int u = 0; u < 4; ++u) {
      HVX_Vector q = hvx_vec_mul_f32_f32(hvx_vmemu(a->in + i + u * 32), vinv);
      q = hvx_vec_add_f32_f32(q, vzp);
      q = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, q));
      q = hvx_vec_add_f32_f32(q, vhalf);
      w[u] = Q6_Vw_equals_Vsf(q);
    }
    HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(w[1], w[0]);
    HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(w[3], w[2]);
    hvx_vmemu(a->out + i) = Q6_Vb_vpacke_VhVh(vh23, vh01);
  }
  if (wi == 0u) {
    for (int64_t i = blocks * 128; i < a->n; ++i) {
      float q = a->in[i] * a->inv + (float) a->zp;
      if (q < (a->dtype ? -128.0f : 0.0f)) q = a->dtype ? -128.0f : 0.0f;
      if (q > (a->dtype ? 127.0f : 255.0f)) q = a->dtype ? 127.0f : 255.0f;
      int v = (int) nearbyintf(q);
      if (a->dtype) {
        if (v < -128) v = -128;
        if (v > 127) v = 127;
        a->out[i] = (uint8_t) (int8_t) v;
      } else {
        if (v < 0) v = 0;
        if (v > 255) v = 255;
        a->out[i] = (uint8_t) v;
      }
    }
  }
  asm volatile("syncht" ::: "memory");
}

static void op_quantize_linear(const openhex_htp_desc_t *d) {
  const int64_t n = prod4(d->odims);
  const int dtype = (int) d->attrs[0];
  const int zp = (int) d->attrs[1];
  const float scale = d->fattr[0];
  QdqQuantArgs a;
  a.in = fptr(d->ptr[0]);
  a.out = (uint8_t *) (uintptr_t) d->ptr[1];
  a.n = n;
  a.inv = (scale != 0.0f) ? (1.0f / scale) : 0.0f;
  a.zp = zp; a.dtype = dtype;
  if (n >= 32768) openhex_parallel_run(qdq_quant_worker, &a, 4u);
  else qdq_quant_worker(1u, 0u, &a);
  asm volatile("syncht" ::: "memory");
}

static void op_qdq_f32(const openhex_htp_desc_t *d) {
  // Fused QuantizeLinear + DequantizeLinear (same scalar scale/zero_point).
  const int64_t n = prod4(d->odims);
  const float *in = fptr(d->ptr[0]);
  float *out = fptr_mut(d->ptr[1]);
  const int dtype = (int) d->attrs[0];
  const int zp = (int) d->attrs[1];
  const float scale = d->fattr[0];
  const float inv = (scale != 0.0f) ? (1.0f / scale) : 0.0f;
  const HVX_Vector vinv = hvx_vec_splat_f32(inv);
  const HVX_Vector vzpf = hvx_vec_splat_f32((float) zp);
  const HVX_Vector vhalf = hvx_vec_splat_f32(0.5f);
  const HVX_Vector vlo = hvx_vec_splat_f32(dtype ? -128.0f : 0.0f);
  const HVX_Vector vhi = hvx_vec_splat_f32(dtype ? 127.0f : 255.0f);
  const HVX_Vector vzpi = Q6_V_vsplat_R(zp);
  const HVX_Vector vscale = hvx_vec_splat_f32(scale);
  int64_t i = 0;
  for (; i + 128 <= n; i += 128) {
    HVX_Vector w[4];
    for (int u = 0; u < 4; ++u) {
      HVX_Vector q = hvx_vec_mul_f32_f32(hvx_vmem(in + i + u * 32), vinv);
      q = hvx_vec_add_f32_f32(q, vzpf);
      q = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, q));
      q = hvx_vec_add_f32_f32(q, vhalf);
      w[u] = Q6_Vw_equals_Vsf(q);
      w[u] = Q6_Vw_vsub_VwVw(w[u], vzpi);
      HVX_Vector f = Q6_Vsf_equals_Vw(w[u]);
      f = hvx_vec_mul_f32_f32(f, vscale);
      hvx_vmem(out + i + u * 32) = f;
    }
  }
  for (; i < n; ++i) {
    float q = in[i] * inv + (float) zp;
    if (q < (dtype ? -128.0f : 0.0f)) q = dtype ? -128.0f : 0.0f;
    if (q > (dtype ? 127.0f : 255.0f)) q = dtype ? 127.0f : 255.0f;
    int v = (int) nearbyintf(q);
    if (dtype) {
      if (v < -128) v = -128;
      if (v > 127) v = 127;
    } else {
      if (v < 0) v = 0;
      if (v > 255) v = 255;
    }
    out[i] = (float) (v - zp) * scale;
  }
  asm volatile("syncht" ::: "memory");
}

static void op_dequantize_linear(const openhex_htp_desc_t *d) {
  const int64_t n = prod4(d->odims);
  const uint8_t *in = (const uint8_t *) (uintptr_t) d->ptr[0];
  float *out = fptr_mut(d->ptr[1]);
  if (d->attrs[2] == 1 && d->attrs[0] == 0) {
    const uint32_t C = (uint32_t) d->idims[1];
    const uint32_t H = (uint32_t) d->idims[2];
    const uint32_t W = (uint32_t) d->idims[3];
    openhex_qdq_blocked_to_nchw(g_qdq_nchw_tmp, in, C, H, W);
    asm volatile("syncht" ::: "memory");
    in = g_qdq_nchw_tmp;
  }
  const int dtype = (int) d->attrs[0];
  const int zp = (int) d->attrs[1];
  const float scale = d->fattr[0];
  const HVX_Vector vscale = hvx_vec_splat_f32(scale);
  const HVX_Vector vzp = hvx_vec_splat_f32((float) zp);
  int64_t i = 0;
  for (; i + 128 <= n; i += 128) {
    const HVX_Vector raw = hvx_vmemu(in + i);
    const HVX_VectorPair p16 = dtype ? Q6_Wh_vunpack_Vb(raw)
                                     : Q6_Wuh_vunpack_Vub(raw);
    const HVX_Vector h0 = Q6_V_lo_W(p16);
    const HVX_Vector h1 = Q6_V_hi_W(p16);
    const HVX_VectorPair p32_0 = Q6_Ww_vunpack_Vh(h0);
    const HVX_VectorPair p32_1 = Q6_Ww_vunpack_Vh(h1);
    const HVX_Vector w[4] = {Q6_V_lo_W(p32_0), Q6_V_hi_W(p32_0),
                             Q6_V_lo_W(p32_1), Q6_V_hi_W(p32_1)};
    for (int u = 0; u < 4; ++u) {
      HVX_Vector f = Q6_Vsf_equals_Vw(w[u]);
      f = hvx_vec_sub_f32_f32(f, vzp);
      f = hvx_vec_mul_f32_f32(f, vscale);
      hvx_vmem(out + i + u * 32) = f;
    }
  }
  for (; i < n; ++i) {
    const int v = dtype ? (int) (int8_t) in[i] : (int) in[i];
    out[i] = (float) (v - zp) * scale;
  }
  asm volatile("syncht" ::: "memory");
}

static int openhex_run_op_impl(const openhex_htp_desc_t *d) {
  switch (d->op) {
    case OPENHEX_HTP_OP_NOP: break;
    case OPENHEX_HTP_OP_COPY_F32: op_copy(d); break;
    case OPENHEX_HTP_OP_ADD_F32: op_binary(d, 0); break;
    case OPENHEX_HTP_OP_SUB_F32: op_binary(d, 1); break;
    case OPENHEX_HTP_OP_MUL_F32: op_binary(d, 2); break;
    case OPENHEX_HTP_OP_DIV_F32: op_binary(d, 3); break;
    case OPENHEX_HTP_OP_RELU_F32: op_unary(d, 0); break;
    case OPENHEX_HTP_OP_CLIP_F32: op_unary(d, 1); break;
    case OPENHEX_HTP_OP_SIGMOID_F32: op_unary(d, 2); break;
    case OPENHEX_HTP_OP_TANH_F32: op_unary(d, 3); break;
    case OPENHEX_HTP_OP_SOFTMAX_F32: op_softmax(d); break;
    case OPENHEX_HTP_OP_CONV2D_F32: op_conv2d(d); break;
    case OPENHEX_HTP_OP_MAXPOOL_F32: op_pool2d(d, 0); break;
    case OPENHEX_HTP_OP_AVGPOOL_F32: op_pool2d(d, 1); break;
    case OPENHEX_HTP_OP_GLOBAL_AVGPOOL_F32: op_global_avgpool(d); break;
    case OPENHEX_HTP_OP_MATMUL_F32: op_matmul(d, 0); break;
    case OPENHEX_HTP_OP_GEMM_F32: op_matmul(d, 1); break;
    case OPENHEX_HTP_OP_BATCHNORM_F32: op_batchnorm(d); break;
    case OPENHEX_HTP_OP_CONCAT_F32: op_concat(d); break;
    case OPENHEX_HTP_OP_QUANTIZE_LINEAR: op_quantize_linear(d); break;
    case OPENHEX_HTP_OP_DEQUANTIZE_LINEAR: op_dequantize_linear(d); break;
    case OPENHEX_HTP_OP_TRANSPOSE_F32: op_transpose_f32(d); break;
    case OPENHEX_HTP_OP_QDQ_F32: op_qdq_f32(d); break;
    case OPENHEX_HTP_OP_QDQ_PACK_CONV_W: {
      int rc = op_pack_conv_qdq(d);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_QDQ_CONV: {
      int rc = op_conv2d_qdq(d);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_QDQ_DEPTHWISE_CONV: {
      int rc = op_conv2d_qdq_dw(d);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_QDQ_MAXPOOL_U8: {
      int rc = op_qdq_maxpool_u8(d);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_QDQ_CONCAT_U8: {
      int rc = op_qdq_concat_u8(d);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_QDQ_POOL_GLOBAL_U8: {
      int rc = op_qdq_global_avg_u8(d);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_QDQ_COPY_U8: {
      int rc = op_qdq_copy_u8(d);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_QDQ_ADD_CHAIN: {
      int rc = op_qdq_add_chain(d);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_QDQ_TRANSPOSE_U8: {
      int rc = op_qdq_transpose_u8(d);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_HMX_PACK_W_F16: {
      // ptr[0]=fp32 weight [N][K] (DDR), ptr[1]=fp16 tiles out (DDR); attrs[0]=N, attrs[1]=K
      const uint32_t N = (uint32_t) d->attrs[0];
      const uint32_t K = (uint32_t) d->attrs[1];
      const size_t tiles_bytes = (size_t) ((N + 31u) / 32u) * ((K + 31u) / 32u) * 2048;
      if (!g_vtcm_base || tiles_bytes > g_vtcm_size) return AEE_EFAILED;
      if (d->attrs[2] == 1) {
        openhex_hmx_pack_f32_weight_transposed_to_fp16_tiles(
            (__fp16 *) g_vtcm_base, fptr(d->ptr[0]), N, K);
      } else {
        openhex_hmx_pack_f32_weight_to_fp16_tiles((__fp16 *) g_vtcm_base, fptr(d->ptr[0]), N, K);
      }
      hvx_copy_bytes(fptr_mut(d->ptr[1]), g_vtcm_base, tiles_bytes);
      cache_flush(d->ptr[1], tiles_bytes);
      break;
    }
    case OPENHEX_HTP_OP_HMX_PACK_ACT_F32: {
      // ptr[0]=fp32 matrix [M][K] (DDR), ptr[1]=fp16 activation tiles out (DDR);
      // attrs[0]=M, attrs[1]=K. Also used to prepack conv weights as A tiles.
      const uint32_t M = (uint32_t) d->attrs[0];
      const uint32_t K = (uint32_t) d->attrs[1];
      const size_t tiles_bytes = (size_t) ((M + 31u) / 32u) * ((K + 31u) / 32u) * 2048;
      if (!g_vtcm_base || tiles_bytes > g_vtcm_size) return AEE_EFAILED;
      openhex_hmx_pack_f32_act_to_fp16_tiles((__fp16 *) g_vtcm_base, fptr(d->ptr[0]), M, K);
      hvx_copy_bytes(fptr_mut(d->ptr[1]), g_vtcm_base, tiles_bytes);
      cache_flush(d->ptr[1], tiles_bytes);
      break;
    }
    case OPENHEX_HTP_OP_CONV2D_HMX_F16: {
      int rc = op_conv2d_hmx_f16(d);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_GEMM_HMX_F16: {
      int rc = op_gemm_hmx_f16(d);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_HMX_GEMM_F16: {
      // ptr[0]=act tiles, ptr[1]=weight tiles, ptr[2]=scales, ptr[3]=out tiles (all DDR);
      // attrs[0]=M, attrs[1]=N, attrs[2]=K
      const uint32_t M = (uint32_t) d->attrs[0];
      const uint32_t N = (uint32_t) d->attrs[1];
      const uint32_t K = (uint32_t) d->attrs[2];
      const size_t act_bytes = (size_t) (M / 32) * (K / 32) * 2048;
      const size_t wt_bytes = (size_t) (N / 32) * (K / 32) * 2048;
      const size_t out_bytes = (size_t) (M / 32) * (N / 32) * 2048;
      // HMX tile buffers must be 2048-byte aligned in VTCM.
      const size_t act_al = (act_bytes + 2047) & ~(size_t) 2047;
      const size_t wt_al = (wt_bytes + 2047) & ~(size_t) 2047;
      const size_t out_al = (out_bytes + 2047) & ~(size_t) 2047;
      const size_t sc_bytes = 2048;
      if (!g_vtcm_base || act_al + wt_al + sc_bytes + out_al > g_vtcm_size) return AEE_EFAILED;
      uint8_t *v_act = g_vtcm_base;
      uint8_t *v_wt = v_act + act_al;
      uint8_t *v_sc = v_wt + wt_al;
      uint8_t *v_out = v_sc + sc_bytes;
      hvx_copy_bytes(v_act, fptr(d->ptr[0]), act_bytes);
      hvx_copy_bytes(v_wt, fptr(d->ptr[1]), wt_bytes);
      if (d->ptr[2]) {
        memcpy(v_sc, fptr(d->ptr[2]), 256);
      } else {
        openhex_hmx_init_identity_scales((__fp16 *) v_sc);
      }
      compute_res_hmx_mutex_t m;
      int use_lock2 = 0;
      if (openhex_hmx_lock(&m, &use_lock2) != 0) return AEE_EFAILED;
      openhex_hmx_gemm_fp16((__fp16 *) v_out, (const __fp16 *) v_act, (const __fp16 *) v_wt,
                            (const __fp16 *) v_sc, M / 32, N / 32, K / 32);
      openhex_hmx_unlock(&m, use_lock2);
      // ptr[3] receives fp32 [M][N] row-major (unpacked from HMX output tiles).
      openhex_hmx_unpack_f16_out_to_f32(fptr_mut(d->ptr[3]), (const __fp16 *) v_out, M, N);
      cache_flush(d->ptr[3], (uint64_t) M * N * sizeof(float));
      break;
    }
    default: return AEE_EUNSUPPORTEDAPI;
  }
  return AEE_SUCCESS;
}

AEEResult openhex_htp_execute(remote_handle64 handle, uint64_t desc_va) {
  (void)handle;
  // Descriptor page is rewritten by the host before each RPC; drop stale lines.
  qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)desc_va, (qurt_size_t)sizeof(openhex_htp_desc_t),
                       QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
  const openhex_htp_desc_t *d = (const openhex_htp_desc_t *)(uintptr_t)desc_va;
  if (!d) return AEE_EBADPARM;
  if (g_need_full_sync || d->op == OPENHEX_HTP_OP_CACHE_SYNC_FULL) {
    arena_cache_sync();
    g_need_full_sync = 0;
    if (d->op == OPENHEX_HTP_OP_CACHE_SYNC_FULL) return AEE_SUCCESS;
  }
  if (d->op == OPENHEX_HTP_OP_EXEC_CHAIN) {
    const uint32_t n = (uint32_t) d->attrs[0];
    const uint64_t chain_va = d->ptr[0];
    if (!n || !chain_va) return AEE_EBADPARM;
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)chain_va,
                         (qurt_size_t)((uint64_t) n * sizeof(openhex_htp_desc_t)),
                         QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    compute_res_hmx_mutex_t cm;
    int cl2 = 0;
    if (openhex_hmx_lock(&cm, &cl2) != 0) return AEE_EFAILED;
    g_hmx_locked = 1;
    int chain_rc = AEE_SUCCESS;
    for (uint32_t k = 0; k < n; ++k) {
      const openhex_htp_desc_t *sd = (const openhex_htp_desc_t *)(uintptr_t)
          (chain_va + (uint64_t) k * sizeof(openhex_htp_desc_t));
      for (int i = 0; i < 8; ++i) {
        if ((sd->ptr_flags[i] & OPENHEX_HTP_PTR_HOST_IN) && sd->ptr_bytes[i]) {
          cache_invalidate(sd->ptr[i], sd->ptr_bytes[i]);
        }
      }
      int rc = openhex_run_op_impl(sd);
      if (rc != AEE_SUCCESS) { chain_rc = rc; break; }
      for (int i = 0; i < 8; ++i) {
        if ((sd->ptr_flags[i] & OPENHEX_HTP_PTR_OUT) && sd->ptr_bytes[i]) {
          cache_flush(sd->ptr[i], sd->ptr_bytes[i]);
        }
      }
    }
    g_hmx_locked = 0;
    openhex_hmx_unlock(&cm, cl2);
    return (AEEResult) chain_rc;
  }
  for (int i = 0; i < 8; ++i) {
    if ((d->ptr_flags[i] & OPENHEX_HTP_PTR_HOST_IN) && d->ptr_bytes[i]) {
      cache_invalidate(d->ptr[i], d->ptr_bytes[i]);
    }
  }
  int rc = openhex_run_op_impl(d);
  if (rc != AEE_SUCCESS) return (AEEResult) rc;
  // Clean output ranges so host uncached reads see fresh data; lines stay cached.
  for (int i = 0; i < 8; ++i) {
    if ((d->ptr_flags[i] & OPENHEX_HTP_PTR_OUT) && d->ptr_bytes[i]) {
      cache_flush(d->ptr[i], d->ptr_bytes[i]);
    }
  }
  return AEE_SUCCESS;
}
