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

// ---- VTCM + HMX (for HMX kernels) ----
static uint8_t *g_vtcm_base = NULL;
static unsigned int g_vtcm_size = 0;
static unsigned int g_crm_ctx = 0;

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

static inline int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

static void op_copy(const openhex_htp_desc_t *d) {
  int64_t n = d->odims[0] * d->odims[1] * d->odims[2] * d->odims[3];
  const float *in = fptr(d->ptr[0]);
  float *out = fptr_mut(d->ptr[1]);
  for (int64_t i = 0; i < n; ++i) out[i] = in[i];
}

static inline float bin_apply(int kind, float x, float y) {
  if (kind == 0) return x + y;
  if (kind == 1) return x - y;
  if (kind == 2) return x * y;
  return x / y;
}

static int64_t prod4(const int64_t *d) { return d[0] * d[1] * d[2] * d[3]; }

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

  if (a_same && b_same) {
    // Explicit HVX vectorized elementwise (llama.cpp hvx-arith helpers).
    const uint32_t n32 = (uint32_t) n;
    if (kind == 0)      hvx_add_f32((uint8_t *) out, (const uint8_t *) a, (const uint8_t *) b, n32);
    else if (kind == 1) hvx_sub_f32((uint8_t *) out, (const uint8_t *) a, (const uint8_t *) b, n32);
    else if (kind == 2) hvx_mul_f32((uint8_t *) out, (const uint8_t *) a, (const uint8_t *) b, n32);
    else                hvx_div_f32((uint8_t *) out, (const uint8_t *) a, (const uint8_t *) b, n32);
    return;
  }

  // NCHW channel broadcast: [1,C,1,1] against [N,C,H,W].
  int b_chan = (bd[0] == 1 && bd[1] == od[1] && bd[2] == 1 && bd[3] == 1);
  int a_chan = (ad[0] == 1 && ad[1] == od[1] && ad[2] == 1 && ad[3] == 1);
  if (a_same && b_chan) {
    int64_t S = od[2] * od[3];
    for (int64_t nc = 0; nc < od[0] * od[1]; ++nc) {
      float bv = b[nc % od[1]];
      const float *restrict ap = a + nc * S;
      float *restrict op = out + nc * S;
      for (int64_t s = 0; s < S; ++s) op[s] = bin_apply(kind, ap[s], bv);
    }
    return;
  }
  if (b_same && a_chan) {
    int64_t S = od[2] * od[3];
    for (int64_t nc = 0; nc < od[0] * od[1]; ++nc) {
      float av = a[nc % od[1]];
      const float *restrict bp = b + nc * S;
      float *restrict op = out + nc * S;
      for (int64_t s = 0; s < S; ++s) op[s] = bin_apply(kind, av, bp[s]);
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
    out[i] = bin_apply(kind, a[ai], b[bi]);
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
    for (int64_t i = 0; i < n; ++i) out[i] = 1.0f / (1.0f + expf(-in[i]));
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
}

static void op_pool2d(const openhex_htp_desc_t *d, int is_avg) {
  int64_t N = d->idims[0], C = d->idims[1], H = d->idims[2], W = d->idims[3];
  int64_t OH = d->odims[2], OW = d->odims[3];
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
          out[((n * C + c) * OH + oh) * OW + ow] = is_avg ? (cnt ? acc / (float)cnt : 0.0f) : acc;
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
      float acc = 0.0f;
      for (int64_t i = 0; i < HW; ++i) acc += xp[i];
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
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      float scale = gamma[c] / sqrtf(var[c] + eps);
      float shift = beta[c] - mean[c] * scale;
      const float *xp = x + ((n * C + c) * H) * W;
      float *op = out + ((n * C + c) * H) * W;
      int64_t hw = H * W;
      for (int64_t i = 0; i < hw; ++i) op[i] = xp[i] * scale + shift;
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
    memcpy(out + o * dims[axis] * inner, a + o * a_dim * inner, (size_t)(a_dim * inner * 4));
    memcpy(out + (o * dims[axis] + a_dim) * inner, b + o * b_dim * inner, (size_t)(b_dim * inner * 4));
  }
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
  } else {
    for (int i = 0; i < 8; ++i) {
      if ((d->ptr_flags[i] & OPENHEX_HTP_PTR_HOST_IN) && d->ptr_bytes[i]) {
        cache_invalidate(d->ptr[i], d->ptr_bytes[i]);
      }
    }
  }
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
    case OPENHEX_HTP_OP_HMX_PACK_W_F16: {
      // ptr[0]=fp32 weight [N][K] (DDR), ptr[1]=fp16 tiles out (DDR); attrs[0]=N, attrs[1]=K
      const uint32_t N = (uint32_t) d->attrs[0];
      const uint32_t K = (uint32_t) d->attrs[1];
      const size_t tiles_bytes = (size_t) (N / 32) * (K / 32) * 2048;
      if (!g_vtcm_base || tiles_bytes > g_vtcm_size) return AEE_EFAILED;
      openhex_hmx_pack_f32_weight_to_fp16_tiles((__fp16 *) g_vtcm_base, fptr(d->ptr[0]), N, K);
      memcpy(fptr_mut(d->ptr[1]), g_vtcm_base, tiles_bytes);
      cache_flush(d->ptr[1], tiles_bytes);
      break;
    }
    case OPENHEX_HTP_OP_HMX_PACK_ACT_F32: {
      // ptr[0]=fp32 activation [M][K] (DDR), ptr[1]=fp16 tiles out (DDR);
      // attrs[0]=M, attrs[1]=K
      const uint32_t M = (uint32_t) d->attrs[0];
      const uint32_t K = (uint32_t) d->attrs[1];
      openhex_hmx_pack_f32_act_to_fp16_tiles((__fp16 *) fptr_mut(d->ptr[1]), fptr(d->ptr[0]), M, K);
      cache_flush(d->ptr[1], (uint64_t) M * K * sizeof(__fp16));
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
      memcpy(v_act, fptr(d->ptr[0]), act_bytes);
      memcpy(v_wt, fptr(d->ptr[1]), wt_bytes);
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
  // Clean output ranges so host uncached reads see fresh data; lines stay cached.
  for (int i = 0; i < 8; ++i) {
    if ((d->ptr_flags[i] & OPENHEX_HTP_PTR_OUT) && d->ptr_bytes[i]) {
      cache_flush(d->ptr[i], d->ptr_bytes[i]);
    }
  }
  return AEE_SUCCESS;
}
