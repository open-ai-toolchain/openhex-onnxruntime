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
#include "hmx_w8a8_core.h"

// Single shared arena mapped on the DSP. The DSP maps it write-back cached for
// fast tensor/weight access; explicit cache maintenance at RPC boundaries keeps
// it coherent with the host's uncached rpcmem writes/reads.
static void *g_arena_va = NULL;
static size_t g_arena_size = 0;
static int g_need_full_sync = 0;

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

// ---- VTCM + HMX (for HMX kernels) ----
static uint8_t *g_vtcm_base = NULL;
static unsigned int g_vtcm_size = 0;
static unsigned int g_crm_ctx = 0;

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
static size_t wcache_used_bytes(void) { return g_wcache_used; }

static uint8_t *wcache_acquire(uint64_t key, size_t bytes, size_t min_scratch) {
  if (!g_vtcm_base || bytes == 0) return NULL;
  const size_t need = (bytes + 2047u) & ~(size_t) 2047u;
  for (int i = 0; i < g_wcache_n; ++i) {
    if (g_wcache[i].key == key && g_wcache[i].bytes == (uint32_t) bytes) {
      if (min_scratch + g_wcache_used <= g_vtcm_size) {
        return g_vtcm_base + g_wcache[i].off;
      }
      wcache_clear();
      return NULL;
    }
  }
  const size_t new_used = g_wcache_used + need;
  if (new_used <= WCACHE_BUDGET && min_scratch + new_used <= g_vtcm_size &&
      g_wcache_n < WCACHE_MAX_ENTRIES) {
    const uint32_t off = (uint32_t) (g_vtcm_size - new_used);
    hvx_copy_bytes(g_vtcm_base + off, (const void *) (uintptr_t) key, bytes);
    asm volatile("syncht" ::: "memory");
    g_wcache[g_wcache_n].key = key;
    g_wcache[g_wcache_n].off = off;
    g_wcache[g_wcache_n].bytes = (uint32_t) bytes;
    g_wcache_n++;
    g_wcache_used = new_used;
    return g_vtcm_base + off;
  }
  if (g_wcache_n > 0) wcache_clear();
  return NULL;
}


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

static void op_softmax(const openhex_htp_desc_t *d) {
  const int64_t *dim = d->odims;
  int64_t axis = (d->attrs[0] >= 0 && d->attrs[0] < 4) ? d->attrs[0] : 3;
  int64_t outer = 1, inner = 1;
  for (int i = 0; i < axis; ++i) outer *= dim[i];
  for (int i = (int)axis + 1; i < 4; ++i) inner *= dim[i];
  int64_t axis_n = dim[axis];
  const float *in = fptr(d->ptr[0]);
  float *out = fptr_mut(d->ptr[1]);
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
static uint32_t g_w8_tap_off[CONV_MAX_K] __attribute__((aligned(64)));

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
  if (sc_bytes + wt_bytes + 2048 > g_vtcm_size) return AEE_EFAILED;

  uint8_t *v_sc = g_vtcm_base;
  uint8_t *v_W = v_sc + sc_bytes;
  uint8_t *v_dyn = v_W + wt_bytes;
  const size_t avail = g_vtcm_size - sc_bytes - wt_bytes;
  const size_t per_row_tile = (size_t) (n_kt + n_ct) * 2048;
  uint32_t max_chunk = (uint32_t) (avail / per_row_tile);
  if (max_chunk == 0) return AEE_EFAILED;
  if (max_chunk > n_rt_total) max_chunk = n_rt_total;

  hvx_copy_bytes(v_W, fptr(d->ptr[1]), wt_bytes);
  openhex_hmx_init_identity_scales((__fp16 *) v_sc);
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

// Prototype W8A8 GEMM op: quantizes fp32 A/B on DSP (slow path, tests/accuracy)
// then runs the HMX int8 W8A8 core.  ptr[0]=A[M][K], ptr[1]=B[N][K] (row-major
// N rows of K, i.e. transB), ptr[2]=bias[N] optional, ptr[3]=out[M][N].
static int op_w8a8_gemm_f32(const openhex_htp_desc_t *d) {
  const uint32_t M = (uint32_t) d->attrs[0];
  const uint32_t N = (uint32_t) d->attrs[1];
  const uint32_t K = (uint32_t) d->attrs[2];
  if (!M || !N || !K || !g_vtcm_base) return AEE_EBADPARM;
  const uint32_t n_kt = (K + 31u) / 32u;
  const uint32_t n_groups = (n_kt + 63u) / 64u;
  const uint32_t n_ct = (N + 31u) / 32u;
  const uint32_t mc_pad = (M + 63u) & ~63u;
  const uint32_t n_rt = mc_pad / 64u;
  const size_t act_bytes = (size_t) n_rt * n_kt * 2048;
  const size_t asc_bytes = (size_t) n_groups * mc_pad * sizeof(float);
  const size_t wt_bytes = (size_t) ((n_ct + 1u) / 2u) * n_kt * 2048;
  const size_t wtsc_bytes = (size_t) n_ct * n_groups * 32u * sizeof(float);
  const size_t wtb_bytes = (size_t) n_ct * n_groups * 512u;
  const size_t out_bytes = (size_t) n_groups * n_rt * n_ct * 2u * 2048u;
  const size_t scratch_bytes = (size_t) 4u * n_kt * 128u;
  size_t off = 0;
  uint8_t *v_act = g_vtcm_base + off; off = (off + act_bytes + 2047u) & ~(size_t) 2047u;
  float *v_asc = (float *) (g_vtcm_base + off); off = (off + asc_bytes + 2047u) & ~(size_t) 2047u;
  uint8_t *v_wt = g_vtcm_base + off; off = (off + wt_bytes + 2047u) & ~(size_t) 2047u;
  float *v_wtsc = (float *) (g_vtcm_base + off); off = (off + wtsc_bytes + 2047u) & ~(size_t) 2047u;
  uint8_t *v_wtb = g_vtcm_base + off; off = (off + wtb_bytes + 2047u) & ~(size_t) 2047u;
  uint8_t *v_out = g_vtcm_base + off; off = (off + out_bytes + 2047u) & ~(size_t) 2047u;
  uint8_t *v_scr = g_vtcm_base + off; off = (off + scratch_bytes + 2047u) & ~(size_t) 2047u;
  if (off > g_vtcm_size) return AEE_EFAILED;

  openhex_w8a8_quantize_weight_b_f32(v_wt, v_wtsc, v_wtb, fptr(d->ptr[1]), N, K);
  openhex_w8a8_quantize_rows_f32(v_act, v_asc, fptr(d->ptr[0]), M, K, v_scr);
  compute_res_hmx_mutex_t m;
  int use_lock2 = 0;
  if (openhex_hmx_lock(&m, &use_lock2) != 0) return AEE_EFAILED;
  openhex_w8a8_gemm_core(v_out, v_act, v_asc, v_wt, v_wtsc, v_wtb, M, N, K);
  openhex_hmx_unlock(&m, use_lock2);
  openhex_w8a8_decode_out(fptr_mut(d->ptr[3]), N, 0, v_out, n_ct, v_asc, v_wtsc,
                          M, N, K, NULL, NULL, d->ptr[2] ? fptr(d->ptr[2]) : NULL,
                          -3.402823466e38f, 3.402823466e38f);
  return AEE_SUCCESS;
}

static inline HVX_Vector w8a8_load_spatial32(const float *src, uint32_t valid) {
  if (valid >= 32u) return hvx_vmemu(src);
  float tmp[32] __attribute__((aligned(128)));
  *(HVX_Vector *) tmp = Q6_V_vzero();
  for (uint32_t i = 0; i < valid; ++i) tmp[i] = src[i];
  return *(const HVX_Vector *) tmp;
}

// Prepack fp32 conv weights [Cout][K] into u8 activation tiles (or packed int4
// tiles) + per-row scales. ptr[0]=fp32 weights, ptr[1]=packed out;
// attrs[0]=Cout, attrs[1]=K.
static int op_pack_conv_int(const openhex_htp_desc_t *d, int w4) {
  const uint32_t Cout = (uint32_t) d->attrs[0];
  const uint32_t K = (uint32_t) d->attrs[1];
  if (!Cout || !K || !g_vtcm_base) return AEE_EBADPARM;
  const uint32_t n_kt = (K + 31u) / 32u;
  const uint32_t n_groups = (n_kt + 63u) / 64u;
  const uint32_t n_rt64 = (Cout + 63u) / 64u;
  const uint32_t mc_pad = n_rt64 * 64u;
  const size_t tiles_bytes = (size_t) n_rt64 * n_kt * (w4 ? 1024u : 2048u);
  const size_t scales_bytes = (size_t) n_groups * mc_pad * sizeof(float);
  const size_t scratch_bytes = (size_t) 4u * n_kt * 128u;
  uint8_t *v_tiles = g_vtcm_base;
  float *v_scales = (float *) (g_vtcm_base + tiles_bytes);
  size_t off = (tiles_bytes + scales_bytes + 2047u) & ~(size_t) 2047u;
  uint8_t *v_scr = g_vtcm_base + off; off = (off + scratch_bytes + 2047u) & ~(size_t) 2047u;
  if (off > g_vtcm_size) return AEE_EFAILED;
  if (w4) {
    openhex_w8a8_pack_conv_w4_f32(v_tiles, v_scales, fptr(d->ptr[0]), Cout, K);
  } else {
    openhex_w8a8_quantize_rows_f32(v_tiles, v_scales, fptr(d->ptr[0]), Cout, K, v_scr);
  }
  const size_t total = tiles_bytes + scales_bytes;
  hvx_copy_bytes(fptr_mut(d->ptr[1]), v_tiles, total);
  cache_flush(d->ptr[1], total);
  return AEE_SUCCESS;
}

// W8A8 conv (group=1, batch=1, dilation=1): swapped orientation
//   M rows = Cout (u8 activation tiles = prepacked conv weights)
//   N cols = 32 spatial outputs (s8 weight.b = quantized im2col chunk)
// so HMX int8 output tiles unpack directly to NCHW rows.
static int op_conv2d_w8a8(const openhex_htp_desc_t *d, int w4) {
  const int64_t N = d->idims[0], Cin = d->idims[1], H = d->idims[2], W = d->idims[3];
  const int64_t Cout = d->kdims[0], CinG = d->kdims[1], KH = d->kdims[2], KW = d->kdims[3];
  const int64_t OH = d->odims[2], OW = d->odims[3];
  const int64_t group = d->attrs[0];
  const uint32_t sh = (uint32_t) d->attrs[1], sw = (uint32_t) d->attrs[2];
  const uint32_t pt = (uint32_t) d->attrs[3], pl = (uint32_t) d->attrs[4];
  if (N != 1 || group != 1 || CinG != Cin || !g_vtcm_base) return AEE_EBADPARM;
  if (sw != 1u && sw != 2u) return AEE_EBADPARM;
  const uint32_t M = (uint32_t) Cout;
  const uint32_t K = (uint32_t) (Cin * KH * KW);
  const uint32_t S = (uint32_t) (OH * OW);
  if (!M || !K || !S) return AEE_EBADPARM;
  const uint32_t n_kt = (K + 31u) / 32u;
  const uint32_t n_groups = (n_kt + 63u) / 64u;
  const uint32_t n_rt64 = (M + 63u) / 64u;
  const uint32_t mc_pad = n_rt64 * 64u;
  const bool is_1x1 = (KH == 1 && KW == 1 && sh == 1 && sw == 1 && pt == 0 && pl == 0);
  const size_t tiles_bytes = (size_t) n_rt64 * n_kt * 2048u;
  const size_t packed_bytes = (size_t) n_rt64 * n_kt * (w4 ? 1024u : 2048u);
  const size_t scales_bytes = (size_t) n_groups * mc_pad * sizeof(float);
  const uint32_t max_col_tiles = is_1x1 ? 8u : 2u;
  const size_t b_tiles_bytes = (size_t) n_kt * max_col_tiles * 1024u;
  const size_t b_scales_bytes = (size_t) max_col_tiles * n_groups * 32u * sizeof(float);
  const size_t b_bias_bytes = (size_t) max_col_tiles * n_groups * 512u;
  const size_t out_bytes = (size_t) n_groups * n_rt64 * max_col_tiles * 2u * 2048u;
  const uint32_t rows = (uint32_t) (Cin * KH);
  uint32_t row_stride = 0;
  size_t rows_bytes = 0;
  if (!is_1x1) {
    const uint32_t owpad = ((uint32_t) OW + 31u) & ~31u;
    int64_t need = (int64_t) CONV_PAD_OFF + W;
    int64_t need2 = (int64_t) CONV_PAD_OFF + (int64_t) ((owpad - 1u) * sw) - (int64_t) pl +
                    (KW - 1) + (sw == 2u ? 64 : 32) + 1;
    if (need2 > need) need = need2;
    if (need < 0) need = 0;
    row_stride = (uint32_t) (((uint64_t) need + 31u) & ~(uint64_t) 31u);
    rows_bytes = (size_t) rows * row_stride * sizeof(float);
  }
  size_t off = 0;
  uint8_t *v_act = g_vtcm_base + off; off = (off + tiles_bytes + 2047u) & ~(size_t) 2047u;
  float *v_asc = (float *) (g_vtcm_base + off); off = (off + scales_bytes + 2047u) & ~(size_t) 2047u;
  float *v_rows = (float *) (g_vtcm_base + off); off = (off + rows_bytes + 2047u) & ~(size_t) 2047u;
  uint8_t *v_bt = g_vtcm_base + off; off = (off + b_tiles_bytes + 2047u) & ~(size_t) 2047u;
  float *v_bsc = (float *) (g_vtcm_base + off); off = (off + b_scales_bytes + 2047u) & ~(size_t) 2047u;
  uint8_t *v_bb = g_vtcm_base + off; off = (off + b_bias_bytes + 2047u) & ~(size_t) 2047u;
  uint8_t *v_out = g_vtcm_base + off; off = (off + out_bytes + 2047u) & ~(size_t) 2047u;
  if (off > g_vtcm_size) return AEE_EFAILED;

  {
    const uint8_t *wpacked = (const uint8_t *) fptr(d->ptr[1]);
    if (w4) {
      openhex_w8a8_expand_w4_tiles(v_act, wpacked, n_rt64 * n_kt);
      memcpy(v_asc, wpacked + packed_bytes, scales_bytes);
    } else {
      hvx_copy_bytes(v_act, wpacked, packed_bytes + scales_bytes);
    }
  }
  const float *bias = d->ptr[2] ? fptr(d->ptr[2]) : NULL;
  const float *row_scale = d->attrs[9] == 1 ? fptr(d->ptr[4]) : NULL;
  const float *x = fptr(d->ptr[0]);
  float *out = fptr_mut(d->ptr[3]);
  const HVX_Vector zero = Q6_V_vzero();
  float clo, chi;
  desc_clamp(d, &clo, &chi);

  float w8_act_amax = 0.0f;
  // Tap table for generic conv (same layout as row-wise FP16 path).
  if (!is_1x1) {
    w8_act_amax = openhex_w8a8_amax_f32(x, (size_t) Cin * H * W);
    uint32_t kk = 0;
    for (uint32_t ci = 0; ci < (uint32_t) Cin; ++ci)
      for (uint32_t kh = 0; kh < (uint32_t) KH; ++kh)
        for (uint32_t kw = 0; kw < (uint32_t) KW; ++kw, ++kk) {
          g_conv_taps[kk].rowoff = (ci * (uint32_t) KH + kh) * row_stride;
          g_conv_taps[kk].kw = kw;
          g_w8_tap_off[kk] = g_conv_taps[kk].rowoff + kw;
        }
    for (size_t i = 0; i < (size_t) rows * row_stride; i += 32u) {
      *((HVX_Vector *) (v_rows + i)) = zero;
    }
    asm volatile("syncht" ::: "memory");
  }

  compute_res_hmx_mutex_t m;
  int use_lock2 = 0;
  if (openhex_hmx_lock(&m, &use_lock2) != 0) return AEE_EFAILED;
  if (is_1x1) {
    const uint32_t chunk_cols = max_col_tiles * 32u;
    for (uint32_t m0 = 0; m0 < S; m0 += chunk_cols) {
      const uint32_t valid_cols = (S - m0 < chunk_cols) ? (S - m0) : chunk_cols;
      const uint32_t pairs = (valid_cols + 63u) / 64u;
      const uint32_t tiles = pairs * 2u;
      for (uint32_t pr = 0; pr < pairs; ++pr) {
        const uint32_t off = pr * 64u;
        const uint32_t vc = (valid_cols > off) ? ((valid_cols - off < 64u) ? (valid_cols - off) : 64u) : 0u;
        openhex_w8a8_quantize_1x1_k64(
            v_bt + (size_t) pr * n_kt * 2048u,
            v_bsc + (size_t) (pr * 2u) * n_groups * 32u,
            v_bb + (size_t) (pr * 2u) * n_groups * 512u,
            x, (uint32_t) Cin, (uint32_t) (H * W), m0 + off, vc, K);
      }
      openhex_w8a8_gemm_core(v_out, v_act, v_asc, v_bt, v_bsc, v_bb,
                             M, tiles * 32u, K);
      openhex_w8a8_decode_out(out, S, m0, v_out, tiles, v_asc, v_bsc,
                              M, valid_cols, K, bias, row_scale, NULL, clo, chi);
    }
  } else {
    for (uint32_t oh = 0; oh < (uint32_t) OH; ++oh) {
      for (uint32_t kh = 0; kh < (uint32_t) KH; ++kh) {
        const int32_t ih = (int32_t) (oh * sh + kh) - (int32_t) pt;
        for (uint32_t ci = 0; ci < (uint32_t) Cin; ++ci) {
          float *dst = v_rows + (size_t) (ci * (uint32_t) KH + kh) * row_stride + CONV_PAD_OFF;
          uint32_t i = 0;
          if (ih >= 0 && ih < (int32_t) H) {
            const float *src = x + ((size_t) ci * H + (size_t) ih) * W;
            for (; i + 32u <= (uint32_t) W; i += 32u) *((HVX_Vector *) (dst + i)) = hvx_vmemu(src + i);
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
            for (; i + 32u <= (uint32_t) W; i += 32u) *((HVX_Vector *) (dst + i)) = zero;
            if (i < (uint32_t) W) {
              hvx_vec_store_u(dst + i, ((uint32_t) W - i) * 4u, zero);
            }
          }
        }
      }
      for (uint32_t ow0 = 0; ow0 < (uint32_t) OW; ow0 += 32u) {
        const uint32_t valid_cols = ((uint32_t) OW - ow0 < 32u) ? ((uint32_t) OW - ow0) : 32u;
        const float *base = v_rows + CONV_PAD_OFF + (size_t) (ow0 * sw) - pl;
        openhex_w8a8_quantize_taps_k32_fixed(v_bt, v_bsc, v_bb, base, g_w8_tap_off,
                                             K, sw, w8_act_amax);
        openhex_w8a8_gemm_core(v_out, v_act, v_asc, v_bt, v_bsc, v_bb, M, 32u, K);
        openhex_w8a8_decode_out(out, S, oh * (uint32_t) OW + ow0, v_out, 1u, v_asc, v_bsc,
                                M, valid_cols, K, bias, row_scale, NULL, clo, chi);
      }
    }
  }
  openhex_hmx_unlock(&m, use_lock2);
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

static void op_quantize_linear(const openhex_htp_desc_t *d) {
  const int64_t n = prod4(d->odims);
  const float *in = fptr(d->ptr[0]);
  uint8_t *out = (uint8_t *) (uintptr_t) d->ptr[1];
  const int dtype = (int) d->attrs[0];
  const int zp = (int) d->attrs[1];
  const float scale = d->fattr[0];
  const float inv = (scale != 0.0f) ? (1.0f / scale) : 0.0f;
  const HVX_Vector vinv = hvx_vec_splat_f32(inv);
  const HVX_Vector vzp = hvx_vec_splat_f32((float) zp);
  const HVX_Vector vhalf = hvx_vec_splat_f32(0.5f);
  const HVX_Vector vlo = hvx_vec_splat_f32(dtype ? -128.0f : 0.0f);
  const HVX_Vector vhi = hvx_vec_splat_f32(dtype ? 127.0f : 255.0f);
  int64_t i = 0;
  for (; i + 128 <= n; i += 128) {
    HVX_Vector w[4];
    for (int u = 0; u < 4; ++u) {
      HVX_Vector q = hvx_vec_mul_f32_f32(hvx_vmem(in + i + u * 32), vinv);
      q = hvx_vec_add_f32_f32(q, vzp);
      q = Q6_Vsf_vmax_VsfVsf(vlo, Q6_Vsf_vmin_VsfVsf(vhi, q));
      q = hvx_vec_add_f32_f32(q, vhalf);
      w[u] = Q6_Vw_equals_Vsf(q);
    }
    HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(w[1], w[0]);
    HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(w[3], w[2]);
    hvx_vmem(out + i) = Q6_Vb_vpacke_VhVh(vh23, vh01);
  }
  for (; i < n; ++i) {
    float q = in[i] * inv + (float) zp;
    if (q < (dtype ? -128.0f : 0.0f)) q = dtype ? -128.0f : 0.0f;
    if (q > (dtype ? 127.0f : 255.0f)) q = dtype ? 127.0f : 255.0f;
    int v = (int) nearbyintf(q);
    if (dtype) {
      if (v < -128) v = -128;
      if (v > 127) v = 127;
      out[i] = (uint8_t) (int8_t) v;
    } else {
      if (v < 0) v = 0;
      if (v > 255) v = 255;
      out[i] = (uint8_t) v;
    }
  }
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
    case OPENHEX_HTP_OP_HMX_PACK_W_F16: {
      // ptr[0]=fp32 weight [N][K] (DDR), ptr[1]=fp16 tiles out (DDR); attrs[0]=N, attrs[1]=K
      const uint32_t N = (uint32_t) d->attrs[0];
      const uint32_t K = (uint32_t) d->attrs[1];
      const size_t tiles_bytes = (size_t) ((N + 31u) / 32u) * ((K + 31u) / 32u) * 2048;
      if (!g_vtcm_base || tiles_bytes > g_vtcm_size) return AEE_EFAILED;
      openhex_hmx_pack_f32_weight_to_fp16_tiles((__fp16 *) g_vtcm_base, fptr(d->ptr[0]), N, K);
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
    case OPENHEX_HTP_OP_W8A8_GEMM_F32: {
      int rc = op_w8a8_gemm_f32(d);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_W8A8_PACK_CONV_W: {
      int rc = op_pack_conv_int(d, 0);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_W8A8_CONV: {
      int rc = op_conv2d_w8a8(d, 0);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_W4A8_PACK_CONV_W: {
      int rc = op_pack_conv_int(d, 1);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      break;
    }
    case OPENHEX_HTP_OP_W4A8_CONV: {
      int rc = op_conv2d_w8a8(d, 1);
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
    for (uint32_t k = 0; k < n; ++k) {
      const openhex_htp_desc_t *sd = (const openhex_htp_desc_t *)(uintptr_t)
          (chain_va + (uint64_t) k * sizeof(openhex_htp_desc_t));
      for (int i = 0; i < 8; ++i) {
        if ((sd->ptr_flags[i] & OPENHEX_HTP_PTR_HOST_IN) && sd->ptr_bytes[i]) {
          cache_invalidate(sd->ptr[i], sd->ptr_bytes[i]);
        }
      }
      int rc = openhex_run_op_impl(sd);
      if (rc != AEE_SUCCESS) return (AEEResult) rc;
      for (int i = 0; i < 8; ++i) {
        if ((sd->ptr_flags[i] & OPENHEX_HTP_PTR_OUT) && sd->ptr_bytes[i]) {
          cache_flush(sd->ptr[i], sd->ptr_bytes[i]);
        }
      }
    }
    return AEE_SUCCESS;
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
