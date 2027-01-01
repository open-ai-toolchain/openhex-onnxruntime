// Fixed-scale QDQ INT8 execution core for OpenHex direct-HTP.
// Reuses vendored llama.cpp ggml-hexagon/htp W8A8 special-math kernels (MIT)
// for the HMX int8 tile dot product and output evaluation.
#include "hmx_qdq_core.h"
#include "work-queue.h"

#include <stdint.h>
#include <string.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "matmul-ops.h"
#include "hvx-utils.h"
#include "hmx-utils.h"
#include "matmul-internal.h"
#include "hmx-mm-w8a8-kernels.h"
#pragma clang diagnostic pop

atomic_uint htp_thread_count = 0;
static uint8_t __attribute__((aligned(4096))) g_par_wq_mem[4u * 32768u + 8192u];
static work_queue_t g_par_wq = NULL;
static int g_par_wq_tried = 0;
typedef struct { OpenHexParallelFn fn; void *data; } openhex_par_ctx_t;
static void openhex_par_bridge(const htp_thread_t *th, unsigned int nth,
                               unsigned int wi, void *data) {
  (void) th;
  openhex_par_ctx_t *c = (openhex_par_ctx_t *) data;
  c->fn(nth, wi, c->data);
}
int openhex_parallel_run(OpenHexParallelFn fn, void *data, unsigned int nth) {
  if (nth <= 1u) { fn(1u, 0u, data); return 1; }
  if (!g_par_wq_tried) {
    g_par_wq_tried = 1;
    const size_t need = work_queue_sizeof(4u, 32768u);
    if (need <= sizeof(g_par_wq_mem)) {
      g_par_wq = work_queue_init(g_par_wq_mem, 4u, 32768u, NULL, NULL);
    }
  }
  if (!g_par_wq) { fn(1u, 0u, data); return 1; }
  if (nth > 4u) nth = 4u;
  openhex_par_ctx_t ctx = { fn, data };
  work_queue_run(g_par_wq, openhex_par_bridge, &ctx, nth);
  return (int) nth;
}

static inline uint32_t qdq_ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }
static inline uint32_t qdq_align_up(uint32_t v, uint32_t a) { return (v + a - 1u) & ~(a - 1u); }

static inline HVX_Vector qdq_load_q8_32(const uint8_t *p, uint32_t valid, uint8_t pad) {
    if (valid >= 32u) {
        if ((((uintptr_t) p) & 127u) == 0u) {
            return *((const HVX_Vector *) p);
        }
        return hvx_vmemu(p);
    }
    uint8_t tmp[128] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < 32u; ++i) tmp[i] = pad;
    for (uint32_t i = 32; i < 128u; ++i) tmp[i] = pad;
    for (uint32_t i = 0; i < valid; ++i) tmp[i] = p[i];
    return *((const HVX_Vector *) tmp);
}

static inline HVX_Vector qdq_load_q8_32_stride2(const uint8_t *p, uint8_t pad) {
    (void) pad;
    // Extract even bytes 0,2,...,254 from two consecutive 128B vectors; the
    // low W vector holds even bytes 0,2,...,254 (first 32 are our lanes).
    const HVX_Vector lo = hvx_vmemu(p);
    const HVX_Vector hi = hvx_vmemu(p + 128);
    return Q6_V_lo_W(Q6_W_vdeal_VVR(hi, lo, -1));
}

// Unpack the low 32 uint8 bytes (q_x) into signed centered q_x - 128, then
// decompose D = q_x - zp_x exactly as D = B0 + 128*C1 with B0 in [-64,63]
// and C1 in [-2,2].  Both operands fit signed int8; keeping them small keeps
// HMX special-math output scales fine-grained even near activation zero.
static inline void qdq_decompose_q8(HVX_Vector raw, int zp_x,
                                    HVX_Vector *b0_s, HVX_Vector *b0_u,
                                    HVX_Vector *c1_s, HVX_Vector *c1_u) {
    const HVX_Vector sign80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector maskff = Q6_V_vsplat_R(0xFF);
    const HVX_Vector v64 = Q6_V_vsplat_R(64);
    const HVX_Vector v127 = Q6_V_vsplat_R(127);
    const HVX_Vector v7 = Q6_V_vsplat_R(7);
    const HVX_Vector s8 = Q6_V_vxor_VV(raw, sign80);
    const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(s8);
    const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
    const HVX_Vector qa = Q6_V_lo_W(p32);  // q_x - 128
    const HVX_Vector delta = Q6_V_vsplat_R(128 - zp_x);
    const HVX_Vector d = Q6_Vw_vadd_VwVw(qa, delta);  // q_x - zp_x
    const HVX_Vector t = Q6_V_vand_VV(Q6_Vw_vadd_VwVw(d, v64), v127);
    const HVX_Vector b0 = Q6_Vw_vsub_VwVw(t, v64);
    const HVX_Vector diff = Q6_Vw_vsub_VwVw(d, b0);
    const HVX_Vector c1 = Q6_Vw_vasr_VwVw(diff, v7);
    *b0_s = b0;
    *b0_u = Q6_V_vand_VV(b0, maskff);
    *c1_s = c1;
    *c1_u = Q6_V_vand_VV(c1, maskff);
}

void openhex_qdq_pack_conv_w_int8(uint8_t *tiles, float *scales,
                                  const int8_t *w, const float *w_scale,
                                  uint32_t Cout, uint32_t K) {
    const uint32_t n_kt = qdq_ceil_div(K, 32u);
    const uint32_t n_groups = qdq_ceil_div(n_kt, HTP_MM_HMX_W8A8_KGROUP_TILES);
    const uint32_t n_rt64 = qdq_ceil_div(Cout, 64u);
    const uint32_t mc_pad = n_rt64 * 64u;

    for (uint32_t g = 0; g < n_groups; ++g) {
        float *dst = scales + (size_t) g * mc_pad;
        for (uint32_t r = 0; r < mc_pad; ++r) {
            dst[r] = (r < Cout) ? w_scale[r] : 0.0f;
        }
    }

    for (uint32_t r0 = 0; r0 < n_rt64; ++r0) {
        for (uint32_t rg = 0; rg < 16u; ++rg) {
            const uint32_t rbase = r0 * 64u + rg * 4u;
            for (uint32_t kt = 0; kt < n_kt; ++kt) {
                int32_t ytmp[4][32] __attribute__((aligned(128)));
                for (uint32_t rr = 0; rr < 4u; ++rr) {
                    const uint32_t row = rbase + rr;
                    const int8_t *wr = (row < Cout) ? (w + (size_t) row * K) : NULL;
                    for (uint32_t l = 0; l < 32u; ++l) {
                        const uint32_t k = kt * 32u + l;
                        int32_t q = 0;
                        if (wr && k < K) q = (int32_t) wr[k];
                        int32_t y = q + 128;
                        if (y < 1) y = 1;
                        if (y > 255) y = 255;
                        ytmp[rr][l] = y;
                    }
                }
                const HVX_Vector y0 = *((const HVX_Vector *) ytmp[0]);
                const HVX_Vector y1 = *((const HVX_Vector *) ytmp[1]);
                const HVX_Vector y2 = *((const HVX_Vector *) ytmp[2]);
                const HVX_Vector y3 = *((const HVX_Vector *) ytmp[3]);
                const HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(y1, y0);
                const HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(y3, y2);
                const HVX_Vector vu8 = Q6_Vb_vpacke_VhVh(vh23, vh01);
                uint8_t *dst = tiles + ((size_t) (r0 * n_kt + kt)) * 2048u + rg * 128u;
                *((HVX_Vector *) dst) = vu8;
            }
        }
    }
    asm volatile("syncht" ::: "memory");
}

static inline int qdq_vec_any_nonzero(HVX_Vector v) {
    int32_t tmp[32] __attribute__((aligned(128)));
    *((HVX_Vector *) tmp) = v;
    for (int i = 0; i < 32; ++i) {
        if (tmp[i] != 0) return 1;
    }
    return 0;
}

void openhex_qdq_pack_1x1_k64_q8(uint8_t *wt_tiles0, float *wt_scales0,
                                 uint8_t *wt_bias0, uint8_t *wt_tiles1,
                                 float *wt_scales1, uint8_t *wt_bias1,
                                 int *any_carry, const uint8_t *x,
                                 uint32_t Cin, uint32_t HW,
                                 uint32_t m0, uint32_t valid_cols, uint32_t K,
                                 float scale_x, int zp_x) {
    (void) Cin;
    const uint32_t n_kt = qdq_ceil_div(K, 32u);
    const uint32_t n_groups = qdq_ceil_div(n_kt, 64u);
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector vscale = hvx_vec_splat_f32(scale_x);
    const uint8_t pad = (uint8_t) zp_x;
    const size_t total_bytes = (size_t) K * HW;
    uint32_t valid_ct[2];
    for (uint32_t ct = 0; ct < 2u; ++ct) {
        const int32_t v = (int32_t) valid_cols - (int32_t) (ct * 32u);
        valid_ct[ct] = (v <= 0) ? 0u : ((v >= 32) ? 32u : (uint32_t) v);
    }
    HVX_Vector bias_out0[2][4] __attribute__((aligned(128)));
    HVX_Vector bias_out1[2][4] __attribute__((aligned(128)));
    HVX_Vector vcarry_acc[2] = {zero, zero};
    int local_carry = 0;

    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t kt_start = g * 64u;
        uint32_t kt_count = n_kt - kt_start;
        if (kt_count > 64u) kt_count = 64u;
        HVX_Vector vsum0[2] = {zero, zero}, vl10[2] = {zero, zero};
        HVX_Vector vsum1[2] = {zero, zero}, vl11[2] = {zero, zero};

        for (uint32_t kt = 0; kt < kt_count; ++kt) {
            const uint32_t global_kt = kt_start + kt;
            const uint32_t kbase = global_kt * 32u;
            for (uint32_t ct = 0; ct < 2u; ++ct) {
                uint8_t *tile0 = wt_tiles0 + (size_t) global_kt * 2048u + ct * 1024u;
                uint8_t *tile1 = wt_tiles1 + (size_t) global_kt * 2048u + ct * 1024u;
                for (uint32_t p = 0; p < 8u; ++p) {
                    HVX_Vector b0[4], b1[4];
                    for (uint32_t j = 0; j < 4u; ++j) {
                        const uint32_t k = kbase + p * 4u + j;
                        HVX_Vector qb0 = zero;
                        HVX_Vector u0 = zero, u1 = zero;
                        if (k < K && valid_ct[ct] > 0u) {
                            const size_t off = (size_t) k * HW + m0 + ct * 32u;
                            HVX_Vector raw;
                            if (valid_ct[ct] >= 32u && off + 128u <= total_bytes) {
                                raw = (((uintptr_t) (x + off)) & 127u) == 0u
                                          ? *((const HVX_Vector *) (x + off))
                                          : hvx_vmemu(x + off);
                            } else {
                                raw = qdq_load_q8_32(x + off, valid_ct[ct], pad);
                            }
                            HVX_Vector c1s;
                            qdq_decompose_q8(raw, zp_x, &qb0, &u0, &c1s, &u1);
                            vsum0[ct] = Q6_Vw_vadd_VwVw(vsum0[ct], qb0);
                            vl10[ct] = Q6_Vw_vadd_VwVw(vl10[ct], Q6_Vw_vabs_Vw(qb0));
                            vsum1[ct] = Q6_Vw_vadd_VwVw(vsum1[ct], c1s);
                            vl11[ct] = Q6_Vw_vadd_VwVw(vl11[ct], Q6_Vw_vabs_Vw(c1s));
                            vcarry_acc[ct] = Q6_V_vor_VV(vcarry_acc[ct], c1s);
                        }
                        b0[j] = u0;
                        b1[j] = u1;
                    }
                    HVX_Vector w01 = Q6_V_vor_VV(b0[0], Q6_Vw_vasl_VwR(b0[1], 8));
                    HVX_Vector w23 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(b0[2], 16),
                                                 Q6_Vw_vasl_VwR(b0[3], 24));
                    *((HVX_Vector *) (tile0 + p * 128u)) = Q6_V_vor_VV(w01, w23);
                    HVX_Vector x01 = Q6_V_vor_VV(b1[0], Q6_Vw_vasl_VwR(b1[1], 8));
                    HVX_Vector x23 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(b1[2], 16),
                                                 Q6_Vw_vasl_VwR(b1[3], 24));
                    *((HVX_Vector *) (tile1 + p * 128u)) = Q6_V_vor_VV(x01, x23);
                }
            }
        }
        for (uint32_t ct = 0; ct < 2u; ++ct) {
            const size_t u = (size_t) ct * n_groups + g;
            hmx_w8a8_emit_scales_and_bias(vscale, 1.0f, vsum0[ct], vl10[ct],
                                          wt_scales0 + u * 32u, bias_out0[ct]);
            HVX_Vector *dst_b0 = (HVX_Vector *) (wt_bias0 + u * 512u);
            for (int i = 0; i < 4; ++i) dst_b0[i] = bias_out0[ct][i];
            hmx_w8a8_emit_scales_and_bias(vscale, 1.0f, vsum1[ct], vl11[ct],
                                          wt_scales1 + u * 32u, bias_out1[ct]);
            HVX_Vector *dst_b1 = (HVX_Vector *) (wt_bias1 + u * 512u);
            for (int i = 0; i < 4; ++i) dst_b1[i] = bias_out1[ct][i];
        }
    }
    if (!local_carry) {
        local_carry = qdq_vec_any_nonzero(vcarry_acc[0]) || qdq_vec_any_nonzero(vcarry_acc[1]);
    }
    if (any_carry) *any_carry |= local_carry;
    asm volatile("syncht" ::: "memory");
}

void openhex_qdq_pack_taps_k32_q8(uint8_t *wt_tiles0, float *wt_scales0,
                                  uint8_t *wt_bias0, uint8_t *wt_tiles1,
                                  float *wt_scales1, uint8_t *wt_bias1,
                                  int *any_carry, uint32_t col_tile,
                                  uint32_t n_col_tiles, const uint8_t *base,
                                  const uint32_t *tap_off, uint32_t K,
                                  uint32_t sw, float scale_x, int zp_x) {
    const uint32_t n_kt = qdq_ceil_div(K, 32u);
    const uint32_t n_groups = qdq_ceil_div(n_kt, 64u);
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector vscale = hvx_vec_splat_f32(scale_x);
    const uint8_t pad = (uint8_t) zp_x;
    HVX_Vector bias_out0[4] __attribute__((aligned(128)));
    HVX_Vector bias_out1[4] __attribute__((aligned(128)));
    HVX_Vector vcarry_acc = zero;
    const bool unpaired_tail = ((n_col_tiles & 1u) != 0u && col_tile + 1u == n_col_tiles);
    const size_t pair_base = unpaired_tail ? 0u : (size_t) (col_tile >> 1) * n_kt * 2048u;
    const size_t col_off = unpaired_tail ? (size_t) col_tile * n_kt * 1024u
                                         : (size_t) (col_tile & 1u) * 1024u;

    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t kt_start = g * 64u;
        uint32_t kt_count = n_kt - kt_start;
        if (kt_count > 64u) kt_count = 64u;
        HVX_Vector vsum0 = zero, vl10 = zero;
        HVX_Vector vsum1 = zero, vl11 = zero;
        for (uint32_t kt = 0; kt < kt_count; ++kt) {
            const uint32_t global_kt = kt_start + kt;
            const uint32_t kbase = global_kt * 32u;
            const size_t toff = unpaired_tail
                                    ? ((size_t) col_tile * n_kt * 1024u + (size_t) global_kt * 1024u)
                                    : (pair_base + (size_t) global_kt * 2048u + col_off);
            uint8_t *tile0 = wt_tiles0 + toff;
            uint8_t *tile1 = wt_tiles1 + toff;
            for (uint32_t p = 0; p < 8u; ++p) {
                const uint32_t kk = kbase + p * 4u;
                HVX_Vector b0[4], b1[4];
                for (uint32_t j = 0; j < 4u; ++j) {
                    const uint32_t k = kk + j;
                    HVX_Vector u0 = zero, u1 = zero;
                    if (k < K) {
                        const uint8_t *ptr = base + tap_off[k];
                        HVX_Vector raw = (sw == 1u)
                                             ? qdq_load_q8_32(ptr, 32u, pad)
                                             : qdq_load_q8_32_stride2(ptr, pad);
                        HVX_Vector b0s, c1s;
                        qdq_decompose_q8(raw, zp_x, &b0s, &u0, &c1s, &u1);
                        vsum0 = Q6_Vw_vadd_VwVw(vsum0, b0s);
                        vl10 = Q6_Vw_vadd_VwVw(vl10, Q6_Vw_vabs_Vw(b0s));
                        vsum1 = Q6_Vw_vadd_VwVw(vsum1, c1s);
                        vl11 = Q6_Vw_vadd_VwVw(vl11, Q6_Vw_vabs_Vw(c1s));
                        vcarry_acc = Q6_V_vor_VV(vcarry_acc, c1s);
                    }
                    b0[j] = u0;
                    b1[j] = u1;
                }
                HVX_Vector w01 = Q6_V_vor_VV(b0[0], Q6_Vw_vasl_VwR(b0[1], 8));
                HVX_Vector w23 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(b0[2], 16),
                                             Q6_Vw_vasl_VwR(b0[3], 24));
                *((HVX_Vector *) (tile0 + p * 128u)) = Q6_V_vor_VV(w01, w23);
                HVX_Vector x01 = Q6_V_vor_VV(b1[0], Q6_Vw_vasl_VwR(b1[1], 8));
                HVX_Vector x23 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(b1[2], 16),
                                             Q6_Vw_vasl_VwR(b1[3], 24));
                *((HVX_Vector *) (tile1 + p * 128u)) = Q6_V_vor_VV(x01, x23);
            }
        }
        hmx_w8a8_emit_scales_and_bias(vscale, 1.0f, vsum0, vl10,
                                      wt_scales0 + (size_t) g * 32u, bias_out0);
        HVX_Vector *dst_b0 = (HVX_Vector *) (wt_bias0 + (size_t) g * 512u);
        for (int i = 0; i < 4; ++i) dst_b0[i] = bias_out0[i];
        hmx_w8a8_emit_scales_and_bias(vscale, 1.0f, vsum1, vl11,
                                      wt_scales1 + (size_t) g * 32u, bias_out1);
        HVX_Vector *dst_b1 = (HVX_Vector *) (wt_bias1 + (size_t) g * 512u);
        for (int i = 0; i < 4; ++i) dst_b1[i] = bias_out1[i];
    }
    if (any_carry) *any_carry |= qdq_vec_any_nonzero(vcarry_acc);
    asm volatile("syncht" ::: "memory");
}

void openhex_qdq_gemm_core(uint8_t *out_tiles, const uint8_t *act_tiles,
                           const float *act_scales, const uint8_t *wt_tiles,
                           const float *wt_scales, const uint8_t *wt_bias,
                           uint32_t M, uint32_t N, uint32_t K) {
    (void) act_scales; (void) wt_scales;
    const uint32_t mc_pad = qdq_align_up(M, 64u);
    const uint32_t n_rt = mc_pad / 64u;
    const uint32_t n_ct = qdq_ceil_div(N, 32u);
    const uint32_t n_kt = qdq_ceil_div(K, 32u);
    const uint32_t n_groups = qdq_ceil_div(n_kt, HTP_MM_HMX_W8A8_KGROUP_TILES);
    core_dot_chunk_w8a8_sm(out_tiles, act_tiles, wt_tiles, wt_bias, n_rt, n_ct, n_kt, n_groups);
    asm volatile("syncht" ::: "memory");
}

void openhex_qdq_decode_out_u8_chunks(uint8_t *out, uint32_t dst_ld,
                                      const uint8_t *out_tiles,
                                      const uint8_t *out_tiles1,
                                      uint32_t n_col_tiles,
                                      const uint32_t *col_offsets,
                                      const uint32_t *col_ncols,
                                      const float *act_scales,
                                      const float *wt_scales,
                                      const float *wt_scales1,
                                      uint32_t M, uint32_t K,
                                      const float *row_bias,
                                      float out_scale, int out_zp,
                                      float second_scale) {
    const uint32_t mc_pad = qdq_align_up(M, 64u);
    const uint32_t n_kt = qdq_ceil_div(K, 32u);
    const uint32_t n_groups = qdq_ceil_div(n_kt, HTP_MM_HMX_W8A8_KGROUP_TILES);
    const size_t row_tile_stride = (size_t) n_col_tiles * 2u * 2048u;
    const size_t group_stride = (size_t) (mc_pad / 64u) * row_tile_stride;
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_lo = hvx_vec_splat_f32(0.0f);
    const HVX_Vector v_hi = hvx_vec_splat_f32(255.0f);
    const HVX_Vector v_half = hvx_vec_splat_f32(0.5f);
    const HVX_Vector v_zpf = hvx_vec_splat_f32((float) out_zp);
    const HVX_Vector v_inv = hvx_vec_splat_f32(out_scale != 0.0f ? (1.0f / out_scale) : 0.0f);
    const HVX_Vector v_second = hvx_vec_splat_f32(second_scale);
    const bool has_second = (out_tiles1 != NULL && wt_scales1 != NULL);
    uint32_t da_buf[16][32] __attribute__((aligned(128)));

    for (uint32_t r = 0; r < mc_pad; r += 4u) {
        if (r >= M) break;
        uint32_t (*da_ptr)[32] =
            stage_act_scales_to_l1d(da_buf, act_scales + (size_t) (r >> 5) * 32u,
                                    mc_pad, n_groups);
        const uint32_t lane = r & 31u;
        const uint32_t rg = (r & 63u) >> 2;
        const uint32_t r0 = r >> 6;
        const uint8_t *tile_base = out_tiles + (size_t) r0 * row_tile_stride +
                                   (size_t) rg * 128u;
        const uint8_t *tile_base1 =
            has_second ? (out_tiles1 + (size_t) r0 * row_tile_stride +
                          (size_t) rg * 128u)
                       : NULL;
        const bool full_quad = (r + 3u < M);
        for (uint32_t cb = 0; cb < n_col_tiles; ++cb) {
            const uint32_t ncols = col_ncols[cb];
            if (ncols == 0u) continue;
            const uint32_t c = cb * 32u;
            HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();
            w8a8_sm_eval_tile_quad_ng_none(tile_base, wt_scales, group_stride, n_groups,
                                           &da_ptr[0][lane], sign_80, NULL, c, 0, M, r,
                                           full_quad, &v0, &v1, &v2, &v3);
            if (has_second) {
                HVX_Vector w0, w1 = Q6_V_vzero(), w2 = Q6_V_vzero(), w3 = Q6_V_vzero();
                w8a8_sm_eval_tile_quad_ng_none(tile_base1, wt_scales1, group_stride, n_groups,
                                               &da_ptr[0][lane], sign_80, NULL, c, 0, M, r,
                                               full_quad, &w0, &w1, &w2, &w3);
                v0 = hvx_vec_add_f32_f32(v0, hvx_vec_mul_f32_f32(w0, v_second));
                v1 = hvx_vec_add_f32_f32(v1, hvx_vec_mul_f32_f32(w1, v_second));
                v2 = hvx_vec_add_f32_f32(v2, hvx_vec_mul_f32_f32(w2, v_second));
                v3 = hvx_vec_add_f32_f32(v3, hvx_vec_mul_f32_f32(w3, v_second));
            }
            const HVX_Vector vv[4] = {v0, v1, v2, v3};
            HVX_Vector w[4] = {Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
            for (uint32_t i = 0; i < 4u; ++i) {
                if (r + i >= M) break;
                HVX_Vector v = vv[i];
                if (row_bias) v = hvx_vec_add_f32_f32(v, hvx_vec_splat_f32(row_bias[r + i]));
                v = hvx_vec_mul_f32_f32(v, v_inv);
                v = hvx_vec_add_f32_f32(v, v_zpf);
                v = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, v));
                v = hvx_vec_add_f32_f32(v, v_half);
                w[i] = Q6_Vw_equals_Vsf(v);
            }
            const HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(w[1], w[0]);
            const HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(w[3], w[2]);
            const HVX_Vector vbytes = Q6_Vb_vpacke_VhVh(vh23, vh01);
            uint8_t tmp[128] __attribute__((aligned(128)));
            *((HVX_Vector *) tmp) = vbytes;
            const uint32_t gcol = col_offsets[cb];
            for (uint32_t i = 0; i < 4u; ++i) {
                if (r + i >= M) break;
                memcpy(out + (size_t) (r + i) * dst_ld + gcol, tmp + i * 32u, ncols);
            }
        }
    }
    asm volatile("syncht" ::: "memory");
}

// ---------------------------------------------------------------------------
// Direct orientation fixed-scale QDQ: A = activation uint8 (q_x), B = weight
// int8 (q_w).  HMX special math computes sum (q_x - 128) * q_w in 16-bit
// fixed-point; effective bias folds (128 - zp_x) * sum(q_w) and output scale.
// ---------------------------------------------------------------------------

void openhex_qdq_pack_conv_w_direct(uint8_t *tiles, int32_t *l1_out,
                                    int32_t *sum_out, float *wscale_out,
                                    const int8_t *w, const float *w_scale,
                                    uint32_t Cout, uint32_t K,
                                    uint32_t Cin, uint32_t KH, uint32_t KW,
                                    int tap_major, int trans_w) {
    const uint32_t taps = KH * KW;
    const uint32_t n_cb = qdq_ceil_div(Cin, 32u);
    const uint32_t n_kt = tap_major ? (taps * n_cb) : qdq_ceil_div(K, 32u);
    const uint32_t n_groups = qdq_ceil_div(n_kt, 64u);
    const uint32_t n_col_real = qdq_ceil_div(Cout, 32u);
    const uint32_t n_col_tiles = n_col_real + (n_col_real & 1u);
    memset(tiles, 0, (size_t) n_col_tiles * n_kt * 1024u);
    for (uint32_t i = 0; i < n_col_tiles * 32u; ++i) wscale_out[i] = w_scale[i];

    for (uint32_t ct = 0; ct < n_col_real; ++ct) {
        for (uint32_t kt = 0; kt < n_kt; ++kt) {
            uint8_t *tile = tiles + ((size_t) (ct >> 1) * n_kt + kt) * 2048u +
                            (size_t) (ct & 1u) * 1024u;
            const uint32_t tap = tap_major ? (kt / n_cb) : 0u;
            const uint32_t cb = tap_major ? (kt % n_cb) : 0u;
            for (uint32_t p = 0; p < 8u; ++p) {
                for (uint32_t col = 0; col < 32u; ++col) {
                    const uint32_t c = ct * 32u + col;
                    uint32_t word = 0;
                    for (uint32_t j = 0; j < 4u; ++j) {
                        int8_t val = 0;
                        if (tap_major) {
                            const uint32_t ci = cb * 32u + p * 4u + j;
                            if (c < Cout && ci < Cin)
                                val = w[((size_t) c * Cin + ci) * taps + tap];
                        } else {
                            const uint32_t k = kt * 32u + p * 4u + j;
                            if (c < Cout && k < K) {
                                val = trans_w ? w[(size_t) k * Cout + c]
                                              : w[(size_t) c * K + k];
                            }
                        }
                        word |= (uint32_t) (uint8_t) val << (8u * j);
                    }
                    const uint32_t poff = p * 128u + col * 4u;
                    tile[poff + 0u] = (uint8_t) (word & 0xFFu);
                    tile[poff + 1u] = (uint8_t) ((word >> 8) & 0xFFu);
                    tile[poff + 2u] = (uint8_t) ((word >> 16) & 0xFFu);
                    tile[poff + 3u] = (uint8_t) ((word >> 24) & 0xFFu);
                }
            }
        }
    }

    const uint32_t kgroup = HTP_MM_HMX_W8A8_KGROUP_TILES * 32u;
    for (uint32_t ct = 0; ct < n_col_real; ++ct) {
        for (uint32_t g = 0; g < n_groups; ++g) {
            const size_t goff = ((size_t) ct * n_groups + g) * 32u;
            const uint32_t k0 = g * kgroup;
            const uint32_t kend = n_kt * 32u;
            const uint32_t k1 = (k0 + kgroup < kend) ? (k0 + kgroup) : kend;
            for (uint32_t col = 0; col < 32u; ++col) {
                const uint32_t c = ct * 32u + col;
                int32_t sw = 0;
                int32_t l1 = 0;
                if (c < Cout) {
                    for (uint32_t k = k0; k < k1; ++k) {
                        int32_t v = 0;
                        if (tap_major) {
                            const uint32_t t = k / (n_cb * 32u);
                            const uint32_t rem = k - t * n_cb * 32u;
                            const uint32_t cb = rem >> 5;
                            const uint32_t ci = cb * 32u + (rem & 31u);
                            if (ci < Cin)
                                v = (int32_t) w[((size_t) c * Cin + ci) * taps + t];
                        } else {
                            if (k < K) {
                                v = (int32_t) (trans_w ? w[(size_t) k * Cout + c]
                                                       : w[(size_t) c * K + k]);
                            }
                        }
                        sw += v;
                        l1 += (v < 0) ? -v : v;
                    }
                }
                sum_out[goff + col] = sw;
                l1_out[goff + col] = l1;
            }
        }
    }
    if (n_col_real & 1u) {
        const uint32_t dct = n_col_real;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const size_t doff = ((size_t) dct * n_groups + g) * 32u;
            const size_t soff = ((size_t) (dct - 1u) * n_groups + g) * 32u;
            memcpy(l1_out + doff, l1_out + soff, 32u * sizeof(int32_t));
            memcpy(sum_out + doff, sum_out + soff, 32u * sizeof(int32_t));
        }
    }
    asm volatile("syncht" ::: "memory");
}

typedef struct {
    const uint8_t *p;
    size_t n;
    uint8_t mn[4];
    uint8_t mx[4];
} QdqScanArgs;

static void qdq_scan_worker(unsigned int nth, unsigned int wi, void *data) {
    QdqScanArgs *a = (QdqScanArgs *) data;
    const size_t t0 = (a->n * wi) / nth;
    const size_t t1 = (a->n * (wi + 1u)) / nth;
    const uint8_t *p = a->p + t0;
    const size_t len = t1 - t0;
    const HVX_Vector v255 = Q6_V_vsplat_R((int32_t) 0xFFFFFFFFu);
    HVX_Vector vmin = v255;
    HVX_Vector vmax = Q6_V_vzero();
    size_t i = 0;
    for (; i + 128u <= len; i += 128u) {
        const HVX_Vector v = hvx_vmemu(p + i);
        vmin = Q6_Vub_vmin_VubVub(vmin, v);
        vmax = Q6_Vub_vmax_VubVub(vmax, v);
    }
    uint8_t tmpmin[128] __attribute__((aligned(128)));
    uint8_t tmpmax[128] __attribute__((aligned(128)));
    *((HVX_Vector *) tmpmin) = vmin;
    *((HVX_Vector *) tmpmax) = vmax;
    uint32_t mn = 255u, mx = 0u;
    for (uint32_t k = 0; k < 128u; ++k) {
        if (tmpmin[k] < mn) mn = tmpmin[k];
        if (tmpmax[k] > mx) mx = tmpmax[k];
    }
    for (; i < len; ++i) {
        if (p[i] < mn) mn = p[i];
        if (p[i] > mx) mx = p[i];
    }
    a->mn[wi & 3u] = (uint8_t) mn;
    a->mx[wi & 3u] = (uint8_t) mx;
    asm volatile("syncht" ::: "memory");
}

void openhex_qdq_scan_u8_minmax(const uint8_t *p, size_t n,
                                uint32_t *qmin, uint32_t *qmax) {
    if (n == 0) { *qmin = 0; *qmax = 0; return; }
    QdqScanArgs a;
    a.p = p; a.n = n;
    uint32_t nth = (n >= 65536u) ? 4u : 1u;
    if (nth > 1u) openhex_parallel_run(qdq_scan_worker, &a, nth);
    else qdq_scan_worker(1u, 0u, &a);
    uint32_t mn = 255u, mx = 0u;
    for (uint32_t k = 0; k < nth; ++k) {
        if (a.mn[k] < mn) mn = a.mn[k];
        if (a.mx[k] > mx) mx = a.mx[k];
    }
    *qmin = mn;
    *qmax = mx;
}

typedef struct {
    const uint8_t *p;
    uint32_t C, S, n_rt, n_cb, rem_cv;
    uint8_t maskbuf[128] __attribute__((aligned(128)));
    uint8_t mn[4], mx[4];
} QdqBlkScanArgs;

static void qdq_blk_scan_worker(unsigned int nth, unsigned int wi, void *data) {
    QdqBlkScanArgs *a = (QdqBlkScanArgs *) data;
    const uint32_t rt0 = (a->n_rt * wi) / nth;
    const uint32_t rt1 = (a->n_rt * (wi + 1u)) / nth;
    const HVX_Vector vff = Q6_V_vsplat_R((int32_t) 0xFFFFFFFFu);
    const HVX_Vector vmask_rem = *(const HVX_Vector *) a->maskbuf;
    const HVX_Vector vnot_rem = Q6_V_vxor_VV(vmask_rem, vff);
    HVX_Vector mn0 = vff, mn1 = vff, mn2 = vff, mn3 = vff;
    HVX_Vector mx0 = Q6_V_vzero(), mx1 = Q6_V_vzero();
    HVX_Vector mx2 = Q6_V_vzero(), mx3 = Q6_V_vzero();
    for (uint32_t rt = rt0; rt < rt1; ++rt) {
        const uint32_t rem = a->S - rt * 64u;
        const uint32_t pix = rem < 64u ? rem : 64u;
        const uint32_t fullg = pix >> 2;
        const uint32_t rem4 = pix & 3u;
        HVX_Vector vpm = Q6_V_vzero();
        if (rem4) {
            uint8_t pmbuf[128] __attribute__((aligned(128)));
            memset(pmbuf, 0, 128u);
            for (uint32_t k = 0; k < rem4; ++k)
                memset(pmbuf + k * 32u, 0xFF, 32u);
            vpm = *(const HVX_Vector *) pmbuf;
        }
        for (uint32_t cb = 0; cb < a->n_cb; ++cb) {
            const uint8_t *blk = a->p + ((size_t) rt * a->n_cb + cb) * 2048u;
            const uint32_t cv = (cb + 1u == a->n_cb) ? a->rem_cv : 32u;
            if (cv == 32u) {
                uint32_t g = 0;
                for (; g + 4u <= fullg; g += 4u) {
                    const HVX_Vector v0 = hvx_vmemu(blk + (size_t) (g + 0u) * 128u);
                    const HVX_Vector v1 = hvx_vmemu(blk + (size_t) (g + 1u) * 128u);
                    const HVX_Vector v2 = hvx_vmemu(blk + (size_t) (g + 2u) * 128u);
                    const HVX_Vector v3 = hvx_vmemu(blk + (size_t) (g + 3u) * 128u);
                    mn0 = Q6_Vub_vmin_VubVub(mn0, v0);
                    mn1 = Q6_Vub_vmin_VubVub(mn1, v1);
                    mn2 = Q6_Vub_vmin_VubVub(mn2, v2);
                    mn3 = Q6_Vub_vmin_VubVub(mn3, v3);
                    mx0 = Q6_Vub_vmax_VubVub(mx0, v0);
                    mx1 = Q6_Vub_vmax_VubVub(mx1, v1);
                    mx2 = Q6_Vub_vmax_VubVub(mx2, v2);
                    mx3 = Q6_Vub_vmax_VubVub(mx3, v3);
                }
                for (; g < fullg; ++g) {
                    const HVX_Vector v = *(const HVX_Vector *) (blk + (size_t) g * 128u);
                    mn0 = Q6_Vub_vmin_VubVub(mn0, v);
                    mx0 = Q6_Vub_vmax_VubVub(mx0, v);
                }
                if (rem4) {
                    const HVX_Vector v = hvx_vmemu(blk + (size_t) fullg * 128u);
                    const HVX_Vector vm = Q6_V_vand_VV(v, vpm);
                    const HVX_Vector nv = Q6_V_vxor_VV(vpm, vff);
                    mx0 = Q6_Vub_vmax_VubVub(mx0, vm);
                    mn0 = Q6_Vub_vmin_VubVub(mn0, Q6_V_vor_VV(vm, nv));
                }
            } else {
                uint32_t g = 0;
                for (; g + 2u <= fullg; g += 2u) {
                    const HVX_Vector v0 = hvx_vmemu(blk + (size_t) (g + 0u) * 128u);
                    const HVX_Vector v1 = hvx_vmemu(blk + (size_t) (g + 1u) * 128u);
                    const HVX_Vector a0 = Q6_V_vand_VV(v0, vmask_rem);
                    const HVX_Vector a1 = Q6_V_vand_VV(v1, vmask_rem);
                    mx0 = Q6_Vub_vmax_VubVub(mx0, a0);
                    mx1 = Q6_Vub_vmax_VubVub(mx1, a1);
                    mn0 = Q6_Vub_vmin_VubVub(mn0, Q6_V_vor_VV(a0, vnot_rem));
                    mn1 = Q6_Vub_vmin_VubVub(mn1, Q6_V_vor_VV(a1, vnot_rem));
                }
                for (; g < fullg; ++g) {
                    const HVX_Vector v = *(const HVX_Vector *) (blk + (size_t) g * 128u);
                    const HVX_Vector vm = Q6_V_vand_VV(v, vmask_rem);
                    mx0 = Q6_Vub_vmax_VubVub(mx0, vm);
                    mn0 = Q6_Vub_vmin_VubVub(mn0, Q6_V_vor_VV(vm, vnot_rem));
                }
                if (rem4) {
                    const HVX_Vector v = hvx_vmemu(blk + (size_t) fullg * 128u);
                    const HVX_Vector vm = Q6_V_vand_VV(vmask_rem, vpm);
                    const HVX_Vector nv = Q6_V_vxor_VV(vm, vff);
                    const HVX_Vector vv = Q6_V_vand_VV(v, vm);
                    mx0 = Q6_Vub_vmax_VubVub(mx0, vv);
                    mn0 = Q6_Vub_vmin_VubVub(mn0, Q6_V_vor_VV(vv, nv));
                }
            }
        }
    }
    mn0 = Q6_Vub_vmin_VubVub(Q6_Vub_vmin_VubVub(mn0, mn1),
                             Q6_Vub_vmin_VubVub(mn2, mn3));
    mx0 = Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(mx0, mx1),
                             Q6_Vub_vmax_VubVub(mx2, mx3));
    uint8_t tmpmin[128] __attribute__((aligned(128)));
    uint8_t tmpmax[128] __attribute__((aligned(128)));
    *((HVX_Vector *) tmpmin) = mn0;
    *((HVX_Vector *) tmpmax) = mx0;
    uint32_t mn = 255u, mx = 0u;
    for (uint32_t k = 0; k < 128u; ++k) {
        if (tmpmin[k] < mn) mn = tmpmin[k];
        if (tmpmax[k] > mx) mx = tmpmax[k];
    }
    a->mn[wi & 3u] = (uint8_t) mn;
    a->mx[wi & 3u] = (uint8_t) mx;
    asm volatile("syncht" ::: "memory");
}

void openhex_qdq_scan_blocked_u8_minmax(const uint8_t *p, uint32_t C, uint32_t S,
                                        uint32_t *qmin, uint32_t *qmax) {
    if (C == 0u || S == 0u) { *qmin = 0; *qmax = 0; return; }
    QdqBlkScanArgs a;
    a.p = p; a.C = C; a.S = S;
    a.n_rt = (S + 63u) / 64u;
    a.n_cb = (C + 31u) / 32u;
    a.rem_cv = C - (a.n_cb - 1u) * 32u;
    for (uint32_t g = 0; g < 4u; ++g) {
        for (uint32_t c = 0; c < 32u; ++c) {
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t idx = k * 32u + c;
                a.maskbuf[idx] = (c < a.rem_cv) ? 0xFFu : 0u;
            }
        }
    }
    uint32_t nth = 1u;
    const size_t bytes = (size_t) a.n_rt * a.n_cb * 2048u;
    if (bytes >= 65536u && a.n_rt >= 4u) nth = 4u;
    else if (bytes >= 16384u && a.n_rt >= 2u) nth = 2u;
    if (nth > 1u) openhex_parallel_run(qdq_blk_scan_worker, &a, nth);
    else qdq_blk_scan_worker(1u, 0u, &a);
    uint32_t mn = 255u, mx = 0u;
    for (uint32_t k = 0; k < nth; ++k) {
        if (a.mn[k] < mn) mn = a.mn[k];
        if (a.mx[k] > mx) mx = a.mx[k];
    }
    *qmin = mn;
    *qmax = mx;
}

void openhex_qdq_shift_bytes(uint8_t *p, size_t n_bytes, int32_t s) {
    if (s == 0 || n_bytes == 0) return;
    const uint32_t mag = (uint32_t) (s < 0 ? -s : s);
    const HVX_Vector vc = Q6_V_vsplat_R((int32_t) (mag * 0x01010101u));
    if (s > 0) {
        for (size_t i = 0; i < n_bytes; i += 128u) {
            const HVX_Vector v = *((const HVX_Vector *) (p + i));
            *((HVX_Vector *) (p + i)) = Q6_Vw_vadd_VwVw(v, vc);
        }
    } else {
        for (size_t i = 0; i < n_bytes; i += 128u) {
            const HVX_Vector v = *((const HVX_Vector *) (p + i));
            *((HVX_Vector *) (p + i)) = Q6_Vw_vsub_VwVw(v, vc);
        }
    }
    asm volatile("syncht" ::: "memory");
}

void openhex_qdq_build_scales_bias(float *scales, uint8_t *bias_banks,
                                   const int32_t *l1_in, const int32_t *sum_in,
                                   const float *wscale, uint32_t n_col_tiles,
                                   uint32_t n_groups, uint32_t maxdev,
                                   float scale_const) {
    const HVX_Vector v127 = Q6_V_vsplat_R(127);
    const HVX_Vector v7 = Q6_V_vsplat_R(7);
    const HVX_Vector v_md_h = Q6_V_vsplat_R((int32_t) (maxdev * 0x00010001u));
    for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
        const HVX_Vector v_sc = hvx_vmemu(wscale + ct * 32u);
        for (uint32_t g = 0; g < n_groups; ++g) {
            const size_t goff = ((size_t) ct * n_groups + g) * 32u;
            const int32_t *l1p = l1_in + goff;
            const int32_t *sump = sum_in + goff;
            const HVX_Vector v_l1raw = hvx_vmemu(l1p);
            const HVX_Vector v_l1 = Q6_Vw_vasr_VwVw(
                Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(v_l1raw, v_md_h), v127), v7);
            const HVX_Vector v_sum = hvx_vmemu(sump);
            HVX_Vector bias_out[4] __attribute__((aligned(128)));
            float *dst_sc = scales + goff;
            hmx_w8a8_emit_scales_and_bias(v_sc, scale_const, v_sum, v_l1,
                                          dst_sc, bias_out);
            uint8_t *dst_b = bias_banks + ((size_t) ct * n_groups + g) * 512u;
            for (uint32_t i = 0; i < 4u; ++i) {
                *((HVX_Vector *) (dst_b + i * 128u)) = bias_out[i];
            }
        }
    }
    asm volatile("syncht" ::: "memory");
}

void openhex_qdq_build_dyn_bias(float *bias_dyn, const float *bias_base,
                                const float *coef, uint32_t n_floats,
                                float delta) {
    const HVX_Vector vd = hvx_vec_splat_f32(delta);
    for (uint32_t i = 0; i < n_floats; i += 32u) {
        const HVX_Vector vb = hvx_vmemu(bias_base + i);
        const HVX_Vector vc = hvx_vmemu(coef + i);
        const HVX_Vector vr = hvx_vec_add_f32_f32(vb, hvx_vec_mul_f32_f32(vc, vd));
        hvx_vmemu(bias_dyn + i) = vr;
    }
    asm volatile("syncht" ::: "memory");
}

// Byte transpose of 32 channel rows x 64 spatial bytes into the 64x32
// row-major HMX activation tile layout.  Fully unrolled so the 16 vectors
// stay in HVX registers instead of spilling a dynamically-indexed array.
#define QDQ_SHPAIR(X, Y) do {                                              \
    HVX_VectorPair _tp = Q6_W_vshuff_VVR((Y), (X), -2);                    \
    (X) = Q6_V_lo_W(_tp);                                                  \
    (Y) = Q6_V_hi_W(_tp);                                                  \
} while (0)

#define QDQ_TRANSPOSE16() do {                                             \
    QDQ_SHPAIR(v0, v8);  QDQ_SHPAIR(v1, v9);                               \
    QDQ_SHPAIR(v2, v10); QDQ_SHPAIR(v3, v11);                              \
    QDQ_SHPAIR(v4, v12); QDQ_SHPAIR(v5, v13);                              \
    QDQ_SHPAIR(v6, v14); QDQ_SHPAIR(v7, v15);                              \
    QDQ_SHPAIR(v0, v4);  QDQ_SHPAIR(v1, v5);                               \
    QDQ_SHPAIR(v2, v6);  QDQ_SHPAIR(v3, v7);                               \
    QDQ_SHPAIR(v8, v12); QDQ_SHPAIR(v9, v13);                              \
    QDQ_SHPAIR(v10, v14); QDQ_SHPAIR(v11, v15);                            \
    QDQ_SHPAIR(v0, v2);  QDQ_SHPAIR(v1, v3);                               \
    QDQ_SHPAIR(v4, v6);  QDQ_SHPAIR(v5, v7);                               \
    QDQ_SHPAIR(v8, v10); QDQ_SHPAIR(v9, v11);                              \
    QDQ_SHPAIR(v12, v14); QDQ_SHPAIR(v13, v15);                            \
    QDQ_SHPAIR(v0, v1);  QDQ_SHPAIR(v2, v3);                               \
    QDQ_SHPAIR(v4, v5);  QDQ_SHPAIR(v6, v7);                               \
    QDQ_SHPAIR(v8, v9);  QDQ_SHPAIR(v10, v11);                             \
    QDQ_SHPAIR(v12, v13); QDQ_SHPAIR(v14, v15);                            \
} while (0)

#define QDQ_STORE16_FULL(DST) do {                                         \
    hvx_vmemu((DST) +   0u) = v0;  hvx_vmemu((DST) + 128u) = v1;           \
    hvx_vmemu((DST) + 256u) = v2;  hvx_vmemu((DST) + 384u) = v3;           \
    hvx_vmemu((DST) + 512u) = v4;  hvx_vmemu((DST) + 640u) = v5;           \
    hvx_vmemu((DST) + 768u) = v6;  hvx_vmemu((DST) + 896u) = v7;           \
    hvx_vmemu((DST) + 1024u) = v8;  hvx_vmemu((DST) + 1152u) = v9;         \
    hvx_vmemu((DST) + 1280u) = v10; hvx_vmemu((DST) + 1408u) = v11;        \
    hvx_vmemu((DST) + 1536u) = v12; hvx_vmemu((DST) + 1664u) = v13;        \
    hvx_vmemu((DST) + 1792u) = v14; hvx_vmemu((DST) + 1920u) = v15;        \
} while (0)

#define QDQ_STORE_ONE_0(DST, BYTES) do { if ((BYTES) > 0u) { const uint32_t _r = (BYTES) - 0u; if (_r >= 128u) hvx_vmemu((DST) + 0u) = v0; else hvx_vec_store_u((DST) + 0u, _r, v0); } } while (0)
#define QDQ_STORE_ONE_1(DST, BYTES) do { if ((BYTES) > 128u) { const uint32_t _r = (BYTES) - 128u; if (_r >= 128u) hvx_vmemu((DST) + 128u) = v1; else hvx_vec_store_u((DST) + 128u, _r, v1); } } while (0)
#define QDQ_STORE_ONE_2(DST, BYTES) do { if ((BYTES) > 256u) { const uint32_t _r = (BYTES) - 256u; if (_r >= 128u) hvx_vmemu((DST) + 256u) = v2; else hvx_vec_store_u((DST) + 256u, _r, v2); } } while (0)
#define QDQ_STORE_ONE_3(DST, BYTES) do { if ((BYTES) > 384u) { const uint32_t _r = (BYTES) - 384u; if (_r >= 128u) hvx_vmemu((DST) + 384u) = v3; else hvx_vec_store_u((DST) + 384u, _r, v3); } } while (0)
#define QDQ_STORE_ONE_4(DST, BYTES) do { if ((BYTES) > 512u) { const uint32_t _r = (BYTES) - 512u; if (_r >= 128u) hvx_vmemu((DST) + 512u) = v4; else hvx_vec_store_u((DST) + 512u, _r, v4); } } while (0)
#define QDQ_STORE_ONE_5(DST, BYTES) do { if ((BYTES) > 640u) { const uint32_t _r = (BYTES) - 640u; if (_r >= 128u) hvx_vmemu((DST) + 640u) = v5; else hvx_vec_store_u((DST) + 640u, _r, v5); } } while (0)
#define QDQ_STORE_ONE_6(DST, BYTES) do { if ((BYTES) > 768u) { const uint32_t _r = (BYTES) - 768u; if (_r >= 128u) hvx_vmemu((DST) + 768u) = v6; else hvx_vec_store_u((DST) + 768u, _r, v6); } } while (0)
#define QDQ_STORE_ONE_7(DST, BYTES) do { if ((BYTES) > 896u) { const uint32_t _r = (BYTES) - 896u; if (_r >= 128u) hvx_vmemu((DST) + 896u) = v7; else hvx_vec_store_u((DST) + 896u, _r, v7); } } while (0)
#define QDQ_STORE_ONE_8(DST, BYTES) do { if ((BYTES) > 1024u) { const uint32_t _r = (BYTES) - 1024u; if (_r >= 128u) hvx_vmemu((DST) + 1024u) = v8; else hvx_vec_store_u((DST) + 1024u, _r, v8); } } while (0)
#define QDQ_STORE_ONE_9(DST, BYTES) do { if ((BYTES) > 1152u) { const uint32_t _r = (BYTES) - 1152u; if (_r >= 128u) hvx_vmemu((DST) + 1152u) = v9; else hvx_vec_store_u((DST) + 1152u, _r, v9); } } while (0)
#define QDQ_STORE_ONE_10(DST, BYTES) do { if ((BYTES) > 1280u) { const uint32_t _r = (BYTES) - 1280u; if (_r >= 128u) hvx_vmemu((DST) + 1280u) = v10; else hvx_vec_store_u((DST) + 1280u, _r, v10); } } while (0)
#define QDQ_STORE_ONE_11(DST, BYTES) do { if ((BYTES) > 1408u) { const uint32_t _r = (BYTES) - 1408u; if (_r >= 128u) hvx_vmemu((DST) + 1408u) = v11; else hvx_vec_store_u((DST) + 1408u, _r, v11); } } while (0)
#define QDQ_STORE_ONE_12(DST, BYTES) do { if ((BYTES) > 1536u) { const uint32_t _r = (BYTES) - 1536u; if (_r >= 128u) hvx_vmemu((DST) + 1536u) = v12; else hvx_vec_store_u((DST) + 1536u, _r, v12); } } while (0)
#define QDQ_STORE_ONE_13(DST, BYTES) do { if ((BYTES) > 1664u) { const uint32_t _r = (BYTES) - 1664u; if (_r >= 128u) hvx_vmemu((DST) + 1664u) = v13; else hvx_vec_store_u((DST) + 1664u, _r, v13); } } while (0)
#define QDQ_STORE_ONE_14(DST, BYTES) do { if ((BYTES) > 1792u) { const uint32_t _r = (BYTES) - 1792u; if (_r >= 128u) hvx_vmemu((DST) + 1792u) = v14; else hvx_vec_store_u((DST) + 1792u, _r, v14); } } while (0)
#define QDQ_STORE_ONE_15(DST, BYTES) do { if ((BYTES) > 1920u) { const uint32_t _r = (BYTES) - 1920u; if (_r >= 128u) hvx_vmemu((DST) + 1920u) = v15; else hvx_vec_store_u((DST) + 1920u, _r, v15); } } while (0)
#define QDQ_STORE8_FULL(DST) do {                                          \
    hvx_vmemu((DST) +   0u) = v0;  hvx_vmemu((DST) + 128u) = v1;           \
    hvx_vmemu((DST) + 256u) = v2;  hvx_vmemu((DST) + 384u) = v3;           \
    hvx_vmemu((DST) + 512u) = v4;  hvx_vmemu((DST) + 640u) = v5;           \
    hvx_vmemu((DST) + 768u) = v6;  hvx_vmemu((DST) + 896u) = v7;           \
} while (0)

#define QDQ_STORE16_PARTIAL(DST, BYTES) do { \
    QDQ_STORE_ONE_0(DST, BYTES); \
    QDQ_STORE_ONE_1(DST, BYTES); \
    QDQ_STORE_ONE_2(DST, BYTES); \
    QDQ_STORE_ONE_3(DST, BYTES); \
    QDQ_STORE_ONE_4(DST, BYTES); \
    QDQ_STORE_ONE_5(DST, BYTES); \
    QDQ_STORE_ONE_6(DST, BYTES); \
    QDQ_STORE_ONE_7(DST, BYTES); \
    QDQ_STORE_ONE_8(DST, BYTES); \
    QDQ_STORE_ONE_9(DST, BYTES); \
    QDQ_STORE_ONE_10(DST, BYTES); \
    QDQ_STORE_ONE_11(DST, BYTES); \
    QDQ_STORE_ONE_12(DST, BYTES); \
    QDQ_STORE_ONE_13(DST, BYTES); \
    QDQ_STORE_ONE_14(DST, BYTES); \
    QDQ_STORE_ONE_15(DST, BYTES); \
} while (0)

static void qdq_pack_act_1x1_rt(uint8_t *act_tiles, const uint8_t *x,
                                uint32_t Cin, uint32_t S, uint32_t row_base,
                                uint32_t rt, uint32_t n_kt) {
    const uint32_t pos = row_base + rt * 64u;
    if (pos >= S) return;
    const HVX_Vector zero = Q6_V_vzero();
    uint8_t *tile_base = act_tiles + (size_t) rt * n_kt * 2048u;
    for (uint32_t kt = 0; kt < n_kt; ++kt) {
        const uint32_t k0 = kt * 32u;
        HVX_Vector v0, v1, v2, v3, v4, v5, v6, v7;
        HVX_Vector v8, v9, v10, v11, v12, v13, v14, v15;
        if (k0 + 32u <= Cin) {
#define QDQ_LD_FULL(J) hvx_vmemu(x + (size_t) (k0 + (J)) * S + pos)
            v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(1), QDQ_LD_FULL(0), -1));
            v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(3), QDQ_LD_FULL(2), -1));
            v2 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(5), QDQ_LD_FULL(4), -1));
            v3 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(7), QDQ_LD_FULL(6), -1));
            v4 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(9), QDQ_LD_FULL(8), -1));
            v5 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(11), QDQ_LD_FULL(10), -1));
            v6 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(13), QDQ_LD_FULL(12), -1));
            v7 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(15), QDQ_LD_FULL(14), -1));
            v8 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(17), QDQ_LD_FULL(16), -1));
            v9 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(19), QDQ_LD_FULL(18), -1));
            v10 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(21), QDQ_LD_FULL(20), -1));
            v11 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(23), QDQ_LD_FULL(22), -1));
            v12 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(25), QDQ_LD_FULL(24), -1));
            v13 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(27), QDQ_LD_FULL(26), -1));
            v14 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(29), QDQ_LD_FULL(28), -1));
            v15 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_FULL(31), QDQ_LD_FULL(30), -1));
#undef QDQ_LD_FULL
        } else {
#define QDQ_LD_TAIL(J) ((k0 + (J) < Cin) ? hvx_vmemu(x + (size_t) (k0 + (J)) * S + pos) : zero)
            v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(1), QDQ_LD_TAIL(0), -1));
            v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(3), QDQ_LD_TAIL(2), -1));
            v2 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(5), QDQ_LD_TAIL(4), -1));
            v3 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(7), QDQ_LD_TAIL(6), -1));
            v4 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(9), QDQ_LD_TAIL(8), -1));
            v5 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(11), QDQ_LD_TAIL(10), -1));
            v6 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(13), QDQ_LD_TAIL(12), -1));
            v7 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(15), QDQ_LD_TAIL(14), -1));
            v8 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(17), QDQ_LD_TAIL(16), -1));
            v9 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(19), QDQ_LD_TAIL(18), -1));
            v10 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(21), QDQ_LD_TAIL(20), -1));
            v11 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(23), QDQ_LD_TAIL(22), -1));
            v12 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(25), QDQ_LD_TAIL(24), -1));
            v13 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(27), QDQ_LD_TAIL(26), -1));
            v14 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(29), QDQ_LD_TAIL(28), -1));
            v15 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_TAIL(31), QDQ_LD_TAIL(30), -1));
#undef QDQ_LD_TAIL
        }
        QDQ_TRANSPOSE16();
        uint8_t *tile = tile_base + (size_t) kt * 2048u;
        *((HVX_Vector *) (tile + 0u)) = v0;
        *((HVX_Vector *) (tile + 128u)) = v1;
        *((HVX_Vector *) (tile + 256u)) = v2;
        *((HVX_Vector *) (tile + 384u)) = v3;
        *((HVX_Vector *) (tile + 512u)) = v4;
        *((HVX_Vector *) (tile + 640u)) = v5;
        *((HVX_Vector *) (tile + 768u)) = v6;
        *((HVX_Vector *) (tile + 896u)) = v7;
        *((HVX_Vector *) (tile + 1024u)) = v8;
        *((HVX_Vector *) (tile + 1152u)) = v9;
        *((HVX_Vector *) (tile + 1280u)) = v10;
        *((HVX_Vector *) (tile + 1408u)) = v11;
        *((HVX_Vector *) (tile + 1536u)) = v12;
        *((HVX_Vector *) (tile + 1664u)) = v13;
        *((HVX_Vector *) (tile + 1792u)) = v14;
        *((HVX_Vector *) (tile + 1920u)) = v15;
    }
}

typedef struct {
    uint8_t *act_tiles;
    const uint8_t *x;
    uint32_t Cin, S, row_base, n_rt, n_kt;
} QdqPack1x1Args;

static void qdq_pack_1x1_worker(unsigned int nth, unsigned int wi, void *data) {
    const QdqPack1x1Args *a = (const QdqPack1x1Args *) data;
    const uint32_t r0 = (a->n_rt * wi) / nth;
    const uint32_t r1 = (a->n_rt * (wi + 1u)) / nth;
    for (uint32_t rt = r0; rt < r1; ++rt) {
        qdq_pack_act_1x1_rt(a->act_tiles, a->x, a->Cin, a->S, a->row_base, rt, a->n_kt);
    }
    asm volatile("syncht" ::: "memory");
}

void openhex_qdq_pack_act_1x1_a(uint8_t *act_tiles, const uint8_t *x,
                                uint32_t Cin, uint32_t S, uint32_t row_base,
                                uint32_t n_rt, uint32_t n_kt) {
    QdqPack1x1Args a;
    a.act_tiles = act_tiles; a.x = x; a.Cin = Cin; a.S = S;
    a.row_base = row_base; a.n_rt = n_rt; a.n_kt = n_kt;
    uint32_t nth = 1u;
    if ((size_t) Cin * (size_t) S >= 98304u && n_rt >= 4u) nth = (n_rt < 4u) ? n_rt : 4u;
    if (nth > 1u) openhex_parallel_run(qdq_pack_1x1_worker, &a, nth);
    else qdq_pack_1x1_worker(1u, 0u, &a);
}

void openhex_qdq_pack_act_32x64_blocks(uint8_t *tiles, const uint8_t *x,
                                       uint32_t stride, uint32_t n_blocks) {
    for (uint32_t b = 0; b < n_blocks; ++b) {
        qdq_pack_act_1x1_rt(tiles, x, 32u, stride, 0u, b, 1u);
    }
    asm volatile("syncht" ::: "memory");
}

// Specialized stride-1 segment packer with a compact stack frame and no
// per-tap temp buffers.  This is the hot path for 3x3 padded-plane packing.
#define QDQ_PACK_SW1_LOAD(J, K0)     hvx_vmemu(base + (size_t) tap_off[(K0) + (J)])

static __attribute__((noinline)) void qdq_pack_seg_sw1_tail(
        uint8_t *dst, const uint8_t *base, const uint32_t *tap_off,
        uint32_t K, uint32_t k0, uint32_t len) {
    const HVX_Vector zero = Q6_V_vzero();
    const uint32_t out_bytes = len * 32u;
#define LD_T(J) (((k0 + (J)) < K) ? hvx_vmemu(base + (size_t) tap_off[k0 + (J)]) : zero)
    HVX_Vector v0  = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(1),  LD_T(0),  -1));
    HVX_Vector v1  = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(3),  LD_T(2),  -1));
    HVX_Vector v2  = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(5),  LD_T(4),  -1));
    HVX_Vector v3  = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(7),  LD_T(6),  -1));
    HVX_Vector v4  = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(9),  LD_T(8),  -1));
    HVX_Vector v5  = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(11), LD_T(10), -1));
    HVX_Vector v6  = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(13), LD_T(12), -1));
    HVX_Vector v7  = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(15), LD_T(14), -1));
    HVX_Vector v8  = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(17), LD_T(16), -1));
    HVX_Vector v9  = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(19), LD_T(18), -1));
    HVX_Vector v10 = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(21), LD_T(20), -1));
    HVX_Vector v11 = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(23), LD_T(22), -1));
    HVX_Vector v12 = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(25), LD_T(24), -1));
    HVX_Vector v13 = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(27), LD_T(26), -1));
    HVX_Vector v14 = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(29), LD_T(28), -1));
    HVX_Vector v15 = Q6_V_lo_W(Q6_W_vshuff_VVR(LD_T(31), LD_T(30), -1));
#undef LD_T
    QDQ_TRANSPOSE16();
    if (out_bytes == 1024u) {
        QDQ_STORE8_FULL(dst);
    } else if (out_bytes == 2048u) {
        QDQ_STORE16_FULL(dst);
    } else {
        QDQ_STORE16_PARTIAL(dst, out_bytes);
    }
}

static __attribute__((noinline)) void qdq_pack_seg_sw1_64_full(
        uint8_t *tiles_rt, const uint8_t *base, const uint32_t *tap_off,
        uint32_t K, uint32_t kt0, uint32_t kt1) {
    const uint32_t n_full = K / 32u;
    if (kt1 > n_full) kt1 = n_full;
    for (uint32_t kt = kt0; kt < kt1; ++kt) {
        const uint32_t k0 = kt * 32u;
        const uint32_t *tp = tap_off + k0;
        const uint32_t s = k0 % 3u;
        HVX_Vector v0, v1, v2, v3, v4, v5, v6, v7;
        HVX_Vector v8, v9, v10, v11, v12, v13, v14, v15;
        HVX_Vector bv, ra;
        if (s == 0) {
            bv = hvx_vmemu(base + tp[0]);
            v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[3]);
            v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v2 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[6]);
            v3 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[9]);
            v4 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v5 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[12]);
            v6 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[15]);
            v7 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v8 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[18]);
            v9 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[21]);
            v10 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v11 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[24]);
            v12 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[27]);
            v13 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v14 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[30]);
            v15 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
        }
        else if (s == 1) {
            bv = hvx_vmemu(base + (size_t) (tap_off[k0] - 1u));
            v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[2]);
            v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[5]);
            v2 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v3 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[8]);
            v4 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[11]);
            v5 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v6 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[14]);
            v7 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[17]);
            v8 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v9 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[20]);
            v10 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[23]);
            v11 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v12 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[26]);
            v13 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[29]);
            v14 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v15 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
        }
        else {
            bv = hvx_vmemu(base + (size_t) (tap_off[k0] - 2u));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[1]);
            v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[4]);
            v2 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[7]);
            v3 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v4 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[10]);
            v5 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[13]);
            v6 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v7 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[16]);
            v8 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[19]);
            v9 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v10 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[22]);
            v11 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[25]);
            v12 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
            v13 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 2), Q6_V_valign_VVR(bv, bv, 1), -1));
            bv = hvx_vmemu(base + tp[28]);
            v14 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_valign_VVR(bv, bv, 1), bv, -1));
            ra = Q6_V_valign_VVR(bv, bv, 2);
            bv = hvx_vmemu(base + tp[31]);
            v15 = Q6_V_lo_W(Q6_W_vshuff_VVR(bv, ra, -1));
        }
        QDQ_TRANSPOSE16();
        QDQ_STORE16_FULL(tiles_rt + (size_t) kt * 2048u);
    }
}

static __attribute__((noinline)) void qdq_pack_seg_sw1_range(
        uint8_t *tiles_rt, const uint8_t *base, const uint32_t *tap_off,
        uint32_t K, uint32_t len, uint32_t kt0, uint32_t kt1) {
    const uint32_t n_kt = qdq_ceil_div(K, 32u);
    const uint32_t out_bytes = len * 32u;
    if (kt1 > n_kt) kt1 = n_kt;
    const uint32_t n_full = K / 32u;
    uint32_t kt = kt0;
    const uint32_t full_end = (kt1 < n_full) ? kt1 : n_full;
    for (; kt < full_end; ++kt) {
        const uint32_t k0 = kt * 32u;
        HVX_Vector v0  = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(1, k0),  QDQ_PACK_SW1_LOAD(0, k0),  -1));
        HVX_Vector v1  = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(3, k0),  QDQ_PACK_SW1_LOAD(2, k0),  -1));
        HVX_Vector v2  = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(5, k0),  QDQ_PACK_SW1_LOAD(4, k0),  -1));
        HVX_Vector v3  = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(7, k0),  QDQ_PACK_SW1_LOAD(6, k0),  -1));
        HVX_Vector v4  = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(9, k0),  QDQ_PACK_SW1_LOAD(8, k0),  -1));
        HVX_Vector v5  = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(11, k0), QDQ_PACK_SW1_LOAD(10, k0), -1));
        HVX_Vector v6  = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(13, k0), QDQ_PACK_SW1_LOAD(12, k0), -1));
        HVX_Vector v7  = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(15, k0), QDQ_PACK_SW1_LOAD(14, k0), -1));
        HVX_Vector v8  = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(17, k0), QDQ_PACK_SW1_LOAD(16, k0), -1));
        HVX_Vector v9  = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(19, k0), QDQ_PACK_SW1_LOAD(18, k0), -1));
        HVX_Vector v10 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(21, k0), QDQ_PACK_SW1_LOAD(20, k0), -1));
        HVX_Vector v11 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(23, k0), QDQ_PACK_SW1_LOAD(22, k0), -1));
        HVX_Vector v12 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(25, k0), QDQ_PACK_SW1_LOAD(24, k0), -1));
        HVX_Vector v13 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(27, k0), QDQ_PACK_SW1_LOAD(26, k0), -1));
        HVX_Vector v14 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(29, k0), QDQ_PACK_SW1_LOAD(28, k0), -1));
        HVX_Vector v15 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_PACK_SW1_LOAD(31, k0), QDQ_PACK_SW1_LOAD(30, k0), -1));
        QDQ_TRANSPOSE16();
        uint8_t *dd = tiles_rt + (size_t) kt * 2048u;
        if (out_bytes == 1024u) {
            QDQ_STORE8_FULL(dd);
        } else if (out_bytes == 2048u) {
            QDQ_STORE16_FULL(dd);
        } else {
            QDQ_STORE16_PARTIAL(dd, out_bytes);
        }
    }
    if (kt < kt1 && K % 32u != 0u) {
        qdq_pack_seg_sw1_tail(tiles_rt + (size_t) kt * 2048u, base,
                              tap_off, K, kt * 32u, len);
    }
}

static __attribute__((noinline)) void qdq_pack_segment_generic_range(uint8_t *tiles_rt, const uint8_t *base,
                                      const uint32_t *tap_off, uint32_t K,
                                      uint32_t sw, uint32_t row_off, uint32_t len,
                                      uint8_t pad, uint32_t kt0, uint32_t kt1) {
    if (len == 0u) return;
    if (len > 64u) len = 64u;
    const uint32_t n_kt = qdq_ceil_div(K, 32u);
    if (kt1 > n_kt) kt1 = n_kt;
    uint8_t *dst = tiles_rt + (size_t) row_off * 32u;
    const uint32_t out_bytes = len * 32u;
    const HVX_Vector zero = Q6_V_vzero();
    for (uint32_t kt = kt0; kt < kt1; ++kt) {
        const uint32_t k0 = kt * 32u;
        HVX_Vector v0, v1, v2, v3, v4, v5, v6, v7;
        HVX_Vector v8, v9, v10, v11, v12, v13, v14, v15;
        if (sw == 1u && k0 + 32u <= K) {
#define QDQ_LD_S1_FULL(J) hvx_vmemu(base + tap_off[k0 + (J)])
            v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(1), QDQ_LD_S1_FULL(0), -1));
            v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(3), QDQ_LD_S1_FULL(2), -1));
            v2 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(5), QDQ_LD_S1_FULL(4), -1));
            v3 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(7), QDQ_LD_S1_FULL(6), -1));
            v4 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(9), QDQ_LD_S1_FULL(8), -1));
            v5 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(11), QDQ_LD_S1_FULL(10), -1));
            v6 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(13), QDQ_LD_S1_FULL(12), -1));
            v7 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(15), QDQ_LD_S1_FULL(14), -1));
            v8 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(17), QDQ_LD_S1_FULL(16), -1));
            v9 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(19), QDQ_LD_S1_FULL(18), -1));
            v10 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(21), QDQ_LD_S1_FULL(20), -1));
            v11 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(23), QDQ_LD_S1_FULL(22), -1));
            v12 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(25), QDQ_LD_S1_FULL(24), -1));
            v13 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(27), QDQ_LD_S1_FULL(26), -1));
            v14 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(29), QDQ_LD_S1_FULL(28), -1));
            v15 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_FULL(31), QDQ_LD_S1_FULL(30), -1));
#undef QDQ_LD_S1_FULL
        } else if (sw == 2u && k0 + 32u <= K) {
#define QDQ_LD_S2_FULL(J) qdq_load_q8_32_stride2(base + tap_off[k0 + (J)], pad)
            v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(1), QDQ_LD_S2_FULL(0), -1));
            v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(3), QDQ_LD_S2_FULL(2), -1));
            v2 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(5), QDQ_LD_S2_FULL(4), -1));
            v3 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(7), QDQ_LD_S2_FULL(6), -1));
            v4 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(9), QDQ_LD_S2_FULL(8), -1));
            v5 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(11), QDQ_LD_S2_FULL(10), -1));
            v6 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(13), QDQ_LD_S2_FULL(12), -1));
            v7 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(15), QDQ_LD_S2_FULL(14), -1));
            v8 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(17), QDQ_LD_S2_FULL(16), -1));
            v9 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(19), QDQ_LD_S2_FULL(18), -1));
            v10 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(21), QDQ_LD_S2_FULL(20), -1));
            v11 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(23), QDQ_LD_S2_FULL(22), -1));
            v12 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(25), QDQ_LD_S2_FULL(24), -1));
            v13 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(27), QDQ_LD_S2_FULL(26), -1));
            v14 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(29), QDQ_LD_S2_FULL(28), -1));
            v15 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_FULL(31), QDQ_LD_S2_FULL(30), -1));
#undef QDQ_LD_S2_FULL
        } else if (sw == 1u) {
#define QDQ_LD_S1_TAIL(J) ((k0 + (J) < K) ? hvx_vmemu(base + tap_off[k0 + (J)]) : zero)
            v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(1), QDQ_LD_S1_TAIL(0), -1));
            v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(3), QDQ_LD_S1_TAIL(2), -1));
            v2 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(5), QDQ_LD_S1_TAIL(4), -1));
            v3 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(7), QDQ_LD_S1_TAIL(6), -1));
            v4 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(9), QDQ_LD_S1_TAIL(8), -1));
            v5 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(11), QDQ_LD_S1_TAIL(10), -1));
            v6 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(13), QDQ_LD_S1_TAIL(12), -1));
            v7 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(15), QDQ_LD_S1_TAIL(14), -1));
            v8 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(17), QDQ_LD_S1_TAIL(16), -1));
            v9 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(19), QDQ_LD_S1_TAIL(18), -1));
            v10 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(21), QDQ_LD_S1_TAIL(20), -1));
            v11 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(23), QDQ_LD_S1_TAIL(22), -1));
            v12 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(25), QDQ_LD_S1_TAIL(24), -1));
            v13 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(27), QDQ_LD_S1_TAIL(26), -1));
            v14 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(29), QDQ_LD_S1_TAIL(28), -1));
            v15 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S1_TAIL(31), QDQ_LD_S1_TAIL(30), -1));
#undef QDQ_LD_S1_TAIL
        } else {
#define QDQ_LD_S2_TAIL(J) ((k0 + (J) < K) ? qdq_load_q8_32_stride2(base + tap_off[k0 + (J)], pad) : zero)
            v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(1), QDQ_LD_S2_TAIL(0), -1));
            v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(3), QDQ_LD_S2_TAIL(2), -1));
            v2 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(5), QDQ_LD_S2_TAIL(4), -1));
            v3 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(7), QDQ_LD_S2_TAIL(6), -1));
            v4 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(9), QDQ_LD_S2_TAIL(8), -1));
            v5 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(11), QDQ_LD_S2_TAIL(10), -1));
            v6 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(13), QDQ_LD_S2_TAIL(12), -1));
            v7 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(15), QDQ_LD_S2_TAIL(14), -1));
            v8 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(17), QDQ_LD_S2_TAIL(16), -1));
            v9 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(19), QDQ_LD_S2_TAIL(18), -1));
            v10 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(21), QDQ_LD_S2_TAIL(20), -1));
            v11 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(23), QDQ_LD_S2_TAIL(22), -1));
            v12 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(25), QDQ_LD_S2_TAIL(24), -1));
            v13 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(27), QDQ_LD_S2_TAIL(26), -1));
            v14 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(29), QDQ_LD_S2_TAIL(28), -1));
            v15 = Q6_V_lo_W(Q6_W_vshuff_VVR(QDQ_LD_S2_TAIL(31), QDQ_LD_S2_TAIL(30), -1));
#undef QDQ_LD_S2_TAIL
        }
        QDQ_TRANSPOSE16();
        uint8_t *dd = dst + (size_t) kt * 2048u;
        if (out_bytes == 1024u) {
            QDQ_STORE8_FULL(dd);
        } else {
            QDQ_STORE16_PARTIAL(dd, out_bytes);
        }
    }
}

void openhex_qdq_pack_segment_a_range(uint8_t *tiles_rt, const uint8_t *base,
                                      const uint32_t *tap_off, uint32_t K,
                                      uint32_t sw, uint32_t row_off, uint32_t len,
                                      uint8_t pad, uint32_t kt0, uint32_t kt1) {
    if (len == 0u) return;
    if (len > 64u) len = 64u;
    if (sw == 1u && row_off == 0u) {
        if (len == 64u && (K & 31u) == 0u) {
            qdq_pack_seg_sw1_64_full(tiles_rt, base, tap_off, K, kt0, kt1);
        } else {
            qdq_pack_seg_sw1_range(tiles_rt, base, tap_off, K, len, kt0, kt1);
        }
        return;
    }
    qdq_pack_segment_generic_range(tiles_rt, base, tap_off, K, sw, row_off,
                                   len, pad, kt0, kt1);
}

void openhex_qdq_pack_segment_a(uint8_t *tiles_rt, const uint8_t *base,
                                const uint32_t *tap_off, uint32_t K,
                                uint32_t sw, uint32_t row_off, uint32_t len,
                                uint8_t pad) {
    const uint32_t n_kt = qdq_ceil_div(K, 32u);
    openhex_qdq_pack_segment_a_range(tiles_rt, base, tap_off, K, sw, row_off,
                                     len, pad, 0u, n_kt);
}

void openhex_qdq_act_scatter_sync(const uint8_t *act_base) {
    (void) act_base;
    asm volatile("syncht" ::: "memory");
}

#undef QDQ_STORE_ONE_0
#undef QDQ_STORE_ONE_1
#undef QDQ_STORE_ONE_2
#undef QDQ_STORE_ONE_3
#undef QDQ_STORE_ONE_4
#undef QDQ_STORE_ONE_5
#undef QDQ_STORE_ONE_6
#undef QDQ_STORE_ONE_7
#undef QDQ_STORE_ONE_8
#undef QDQ_STORE_ONE_9
#undef QDQ_STORE_ONE_10
#undef QDQ_STORE_ONE_11
#undef QDQ_STORE_ONE_12
#undef QDQ_STORE_ONE_13
#undef QDQ_STORE_ONE_14
#undef QDQ_STORE_ONE_15
#undef QDQ_STORE16_PARTIAL
#undef QDQ_STORE8_FULL
#undef QDQ_STORE16_FULL
#undef QDQ_TRANSPOSE16
#undef QDQ_SHPAIR

#define QDQ_WPAIR(X, Y) do {                                               \
    HVX_VectorPair _wp = Q6_W_vshuff_VVR((Y), (X), -4);                    \
    (X) = Q6_V_lo_W(_wp);                                                  \
    (Y) = Q6_V_hi_W(_wp);                                                  \
} while (0)

#define QDQ_WTRANSPOSE16() do {                                            \
    QDQ_WPAIR(v0, v8);  QDQ_WPAIR(v1, v9);                                 \
    QDQ_WPAIR(v2, v10); QDQ_WPAIR(v3, v11);                                \
    QDQ_WPAIR(v4, v12); QDQ_WPAIR(v5, v13);                                \
    QDQ_WPAIR(v6, v14); QDQ_WPAIR(v7, v15);                                \
    QDQ_WPAIR(v0, v4);  QDQ_WPAIR(v1, v5);                                 \
    QDQ_WPAIR(v2, v6);  QDQ_WPAIR(v3, v7);                                 \
    QDQ_WPAIR(v8, v12); QDQ_WPAIR(v9, v13);                                \
    QDQ_WPAIR(v10, v14); QDQ_WPAIR(v11, v15);                              \
    QDQ_WPAIR(v0, v2);  QDQ_WPAIR(v1, v3);                                 \
    QDQ_WPAIR(v4, v6);  QDQ_WPAIR(v5, v7);                                 \
    QDQ_WPAIR(v8, v10); QDQ_WPAIR(v9, v11);                                \
    QDQ_WPAIR(v12, v14); QDQ_WPAIR(v13, v15);                              \
    QDQ_WPAIR(v0, v1);  QDQ_WPAIR(v2, v3);                                 \
    QDQ_WPAIR(v4, v5);  QDQ_WPAIR(v6, v7);                                 \
    QDQ_WPAIR(v8, v9);  QDQ_WPAIR(v10, v11);                               \
    QDQ_WPAIR(v12, v13); QDQ_WPAIR(v14, v15);                              \
} while (0)

static uint8_t __attribute__((aligned(2048))) g_dec_tmp[4][4224];
#define QDQ_DEC_MAX_CT 128u
static HVX_Vector __attribute__((aligned(128))) g_dec_sq[QDQ_DEC_MAX_CT];
static HVX_Vector __attribute__((aligned(128))) g_dec_bq[QDQ_DEC_MAX_CT];
static HVX_Vector __attribute__((aligned(128))) g_dec_sh[QDQ_DEC_MAX_CT];
static uint8_t g_dec_ok[QDQ_DEC_MAX_CT];

void openhex_qdq_prep_decode_fixed(const float *scales, const float *bias,
                                   uint32_t n_col_tiles, uint32_t n_groups) {
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector v1 = Q6_V_vsplat_R(1);
    const HVX_Vector v23 = Q6_V_vsplat_R(23);
    const HVX_Vector v141 = Q6_V_vsplat_R(141);
    const HVX_Vector v127 = Q6_V_vsplat_R(127);
    const HVX_Vector vff = Q6_V_vsplat_R(255);
    const HVX_Vector vhalf = hvx_vec_splat_f32(0.5f);
    const HVX_Vector vnhalf = hvx_vec_splat_f32(-0.5f);
    const HVX_Vector vallff = Q6_V_vsplat_R(0xFFFFFFFF);
    if (n_col_tiles > QDQ_DEC_MAX_CT) n_col_tiles = QDQ_DEC_MAX_CT;
    for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
        g_dec_ok[ct] = 0;
        if (n_groups != 1u) continue;
        const HVX_Vector vsc = hvx_vmemu(scales + ct * 32u);
        const HVX_Vector vbi = hvx_vmemu(bias + ct * 32u);
        const HVX_Vector sbits = *((const HVX_Vector *) &vsc);
        const HVX_Vector sexp = Q6_V_vand_VV(Q6_Vw_vasr_VwVw(sbits, v23), vff);
        const HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VwVw(sbits, vzero);
        const HVX_VectorPred q_exp = Q6_Q_vcmp_gt_VwVw(sexp, Q6_V_vsplat_R(100));
        HVX_Vector vksh = Q6_Vw_vsub_VwVw(v141, sexp);
        vksh = Q6_Vw_vmin_VwVw(vksh, Q6_V_vsplat_R(30));
        vksh = Q6_Vw_vmax_VwVw(vksh, Q6_V_vsplat_R(1));
        for (int attempt = 0; attempt < 5; ++attempt) {
            const HVX_Vector vpowbits = Q6_Vw_vasl_VwVw(Q6_Vw_vadd_VwVw(vksh, v127), v23);
            HVX_Vector vpow = *((const HVX_Vector *) &vpowbits);
            const HVX_Vector vsq_f = hvx_vec_mul_f32_f32(vsc, vpow);
            const HVX_Vector vbq_f = hvx_vec_mul_f32_f32(vbi, vpow);
            HVX_Vector sq_i = Q6_Vw_equals_Vsf(hvx_vec_add_f32_f32(vsq_f, vhalf));
            HVX_VectorPred q_ok = Q6_Q_and_QQ(q_pos, q_exp);
            HVX_VectorPred qsq = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(sq_i, vzero),
                                             Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(65536), sq_i));
            q_ok = Q6_Q_and_QQ(q_ok, qsq);
            const HVX_Vector vmulsign = Q6_V_vmux_QVV(
                Q6_Q_vcmp_gt_VwVw(*((const HVX_Vector *) &vbq_f), vzero), vhalf, vnhalf);
            HVX_Vector bq_i = Q6_Vw_equals_Vsf(hvx_vec_add_f32_f32(vbq_f, vmulsign));
            const HVX_Vector vhalfk = Q6_Vw_vasl_VwVw(v1, Q6_Vw_vsub_VwVw(vksh, v1));
            bq_i = Q6_Vw_vadd_VwVw(bq_i, vhalfk);
            const HVX_Vector abq = Q6_Vw_vabs_Vw(bq_i);
            HVX_VectorPred qb = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(0x3FFFF000), abq);
            q_ok = Q6_Q_and_QQ(q_ok, qb);
            int32_t tmp[32] __attribute__((aligned(128)));
            *((HVX_Vector *) tmp) = Q6_V_vmux_QVV(q_ok, vallff, vzero);
            int any_bad = 0;
            for (int i = 0; i < 32; ++i) if (tmp[i] != -1) { any_bad = 1; break; }
            if (!any_bad) {
                const HVX_Vector sq_h = Q6_V_vor_VV(sq_i, Q6_Vw_vasl_VwR(sq_i, 16));
                const HVX_Vector vmask = Q6_V_vmux_QVV(q_ok, vallff, vzero);
                *((HVX_Vector *) &g_dec_sq[ct]) = Q6_V_vand_VV(sq_h, vmask);
                *((HVX_Vector *) &g_dec_bq[ct]) = Q6_V_vand_VV(bq_i, vmask);
                *((HVX_Vector *) &g_dec_sh[ct]) = Q6_V_vand_VV(vksh, vmask);
                g_dec_ok[ct] = 1;
                break;
            }
            if (attempt == 4) break;
            vksh = Q6_V_vmux_QVV(q_ok, vksh,
                                 Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(vksh, v1), v1));
        }
    }
    asm volatile("syncht" ::: "memory");
}

typedef struct {
    uint8_t *out;
    uint32_t S;
    const uint8_t *out_tiles;
    uint32_t n_rt;
    uint32_t n_col_tiles;
    const float *wt_scales;
    uint32_t n_groups;
    const float *bias_scaled;
    uint32_t Cout;
    uint32_t row_base;
} QdqDecArgs;

// Compute and transpose one (rt, 32-channel) block into tmp:
// tmp[c*64] holds the 64 spatial bytes for channel c.
static void qdq_decode_fill_tmp(const QdqDecArgs *a, uint32_t rt, uint32_t ct,
                                uint8_t *tmp) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_lo = hvx_vec_splat_f32(0.0f);
    const HVX_Vector v_hi = hvx_vec_splat_f32(255.0f);
    const HVX_Vector v_half = hvx_vec_splat_f32(0.5f);
    const size_t row_tile_stride = (size_t) a->n_col_tiles * 2u * 2048u;
    const size_t group_stride = (size_t) a->n_rt * row_tile_stride;
    const uint32_t cbase = ct * 32u;
    const uint8_t *tile_base = a->out_tiles +
        (size_t) rt * row_tile_stride + (size_t) ct * 2u * 2048u;
    const HVX_Vector v_bias = hvx_vmemu(a->bias_scaled + cbase);

    if (a->n_groups == 1u) {
        const uint32_t ct = (cbase >> 5);
        const int fast = (ct < QDQ_DEC_MAX_CT && g_dec_ok[ct]);
        if (fast) {
            const HVX_Vector v_sq = g_dec_sq[ct];
            const HVX_Vector v_bq = g_dec_bq[ct];
            const HVX_Vector v_sh = g_dec_sh[ct];
            for (uint32_t rg = 0; rg < 16u; ++rg) {
                const uint8_t *tp = tile_base + (size_t) rg * 128u;
                const HVX_Vector v_hi_s8 = Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80);
                const HVX_Vector v_lo_u8 = *(const HVX_Vector *) (tp + 2048u);
                const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);
                const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
                const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
                const HVX_Vector w0 = Q6_V_lo_W(vp01);
                const HVX_Vector w1 = Q6_V_hi_W(vp01);
                const HVX_Vector w2 = Q6_V_lo_W(vp23);
                const HVX_Vector w3 = Q6_V_hi_W(vp23);
                HVX_Vector r0 = Q6_Vw_vmpyieacc_VwVwVuh(v_bq, w0, v_sq);
                HVX_Vector r1 = Q6_Vw_vmpyieacc_VwVwVuh(v_bq, w1, v_sq);
                HVX_Vector r2 = Q6_Vw_vmpyieacc_VwVwVuh(v_bq, w2, v_sq);
                HVX_Vector r3 = Q6_Vw_vmpyieacc_VwVwVuh(v_bq, w3, v_sq);
                r0 = Q6_Vw_vasr_VwVw(r0, v_sh);
                r1 = Q6_Vw_vasr_VwVw(r1, v_sh);
                r2 = Q6_Vw_vasr_VwVw(r2, v_sh);
                r3 = Q6_Vw_vasr_VwVw(r3, v_sh);
                const HVX_Vector h01 = Q6_Vuh_vpack_VwVw_sat(r1, r0);
                const HVX_Vector h23 = Q6_Vuh_vpack_VwVw_sat(r3, r2);
                HVX_Vector bb = Q6_Vub_vpack_VhVh_sat(h23, h01);
                bb = Q6_Vb_vshuff_Vb(bb);
                bb = Q6_Vb_vshuff_Vb(bb);
                *((HVX_Vector *) (tmp + (size_t) rg * 128u)) = bb;
            }
        } else {
            const HVX_Vector v_sc = hvx_vmemu(a->wt_scales + cbase);
            for (uint32_t rg = 0; rg < 16u; ++rg) {
                const uint8_t *tp = tile_base + (size_t) rg * 128u;
                const HVX_Vector v_hi_s8 = Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80);
                const HVX_Vector v_lo_u8 = *(const HVX_Vector *) (tp + 2048u);
                const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);
                const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
                const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
                const HVX_Vector w[4] = {Q6_V_lo_W(vp01), Q6_V_hi_W(vp01),
                                         Q6_V_lo_W(vp23), Q6_V_hi_W(vp23)};
                HVX_Vector q[4];
                for (uint32_t i = 0; i < 4u; ++i) {
                    HVX_Vector f = Q6_Vsf_equals_Vw(w[i]);
                    f = hvx_vec_mul_f32_f32(f, v_sc);
                    f = hvx_vec_add_f32_f32(f, v_bias);
                    f = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, f));
                    f = hvx_vec_add_f32_f32(f, v_half);
                    q[i] = Q6_Vw_equals_Vsf(f);
                }
                const HVX_Vector w01 = Q6_V_vor_VV(q[0], Q6_Vw_vasl_VwR(q[1], 8));
                const HVX_Vector w23 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(q[2], 16),
                                                   Q6_Vw_vasl_VwR(q[3], 24));
                *((HVX_Vector *) (tmp + (size_t) rg * 128u)) = Q6_V_vor_VV(w01, w23);
            }
        }
    } else {
        HVX_Vector sc[4];
        for (uint32_t g = 0; g < a->n_groups; ++g) {
            sc[g] = hvx_vmemu(a->wt_scales + ((size_t) ct * a->n_groups + g) * 32u);
        }
        for (uint32_t rg = 0; rg < 16u; ++rg) {
            HVX_Vector acc0 = Q6_V_vzero();
            HVX_Vector acc1 = Q6_V_vzero();
            HVX_Vector acc2 = Q6_V_vzero();
            HVX_Vector acc3 = Q6_V_vzero();
            for (uint32_t g = 0; g < a->n_groups; ++g) {
                const uint8_t *tp = a->out_tiles +
                    (size_t) g * group_stride +
                    (size_t) rt * row_tile_stride +
                    (size_t) ct * 2u * 2048u + (size_t) rg * 128u;
                const HVX_Vector v_hi_s8 = Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80);
                const HVX_Vector v_lo_u8 = *(const HVX_Vector *) (tp + 2048u);
                const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);
                const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
                const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
                HVX_Vector f0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp01));
                HVX_Vector f1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp01));
                HVX_Vector f2 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp23));
                HVX_Vector f3 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp23));
                f0 = hvx_vec_mul_f32_f32(f0, sc[g]);
                f1 = hvx_vec_mul_f32_f32(f1, sc[g]);
                f2 = hvx_vec_mul_f32_f32(f2, sc[g]);
                f3 = hvx_vec_mul_f32_f32(f3, sc[g]);
                acc0 = hvx_vec_add_f32_f32(acc0, f0);
                acc1 = hvx_vec_add_f32_f32(acc1, f1);
                acc2 = hvx_vec_add_f32_f32(acc2, f2);
                acc3 = hvx_vec_add_f32_f32(acc3, f3);
            }
            const HVX_Vector acc[4] = {acc0, acc1, acc2, acc3};
            HVX_Vector q[4];
            for (uint32_t i = 0; i < 4u; ++i) {
                HVX_Vector v = hvx_vec_add_f32_f32(acc[i], v_bias);
                v = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, v));
                v = hvx_vec_add_f32_f32(v, v_half);
                q[i] = Q6_Vw_equals_Vsf(v);
            }
            const HVX_Vector w01 = Q6_V_vor_VV(q[0], Q6_Vw_vasl_VwR(q[1], 8));
            const HVX_Vector w23 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(q[2], 16),
                                               Q6_Vw_vasl_VwR(q[3], 24));
            *((HVX_Vector *) (tmp + (size_t) rg * 128u)) = Q6_V_vor_VV(w01, w23);
        }
    }

    HVX_Vector v0 = *((const HVX_Vector *) (tmp + 0u));
    HVX_Vector v1 = *((const HVX_Vector *) (tmp + 128u));
    HVX_Vector v2 = *((const HVX_Vector *) (tmp + 256u));
    HVX_Vector v3 = *((const HVX_Vector *) (tmp + 384u));
    HVX_Vector v4 = *((const HVX_Vector *) (tmp + 512u));
    HVX_Vector v5 = *((const HVX_Vector *) (tmp + 640u));
    HVX_Vector v6 = *((const HVX_Vector *) (tmp + 768u));
    HVX_Vector v7 = *((const HVX_Vector *) (tmp + 896u));
    HVX_Vector v8 = *((const HVX_Vector *) (tmp + 1024u));
    HVX_Vector v9 = *((const HVX_Vector *) (tmp + 1152u));
    HVX_Vector v10 = *((const HVX_Vector *) (tmp + 1280u));
    HVX_Vector v11 = *((const HVX_Vector *) (tmp + 1408u));
    HVX_Vector v12 = *((const HVX_Vector *) (tmp + 1536u));
    HVX_Vector v13 = *((const HVX_Vector *) (tmp + 1664u));
    HVX_Vector v14 = *((const HVX_Vector *) (tmp + 1792u));
    HVX_Vector v15 = *((const HVX_Vector *) (tmp + 1920u));
    QDQ_WTRANSPOSE16();
    *((HVX_Vector *) (tmp + 0u)) = v0;
    *((HVX_Vector *) (tmp + 128u)) = v1;
    *((HVX_Vector *) (tmp + 256u)) = v2;
    *((HVX_Vector *) (tmp + 384u)) = v3;
    *((HVX_Vector *) (tmp + 512u)) = v4;
    *((HVX_Vector *) (tmp + 640u)) = v5;
    *((HVX_Vector *) (tmp + 768u)) = v6;
    *((HVX_Vector *) (tmp + 896u)) = v7;
    *((HVX_Vector *) (tmp + 1024u)) = v8;
    *((HVX_Vector *) (tmp + 1152u)) = v9;
    *((HVX_Vector *) (tmp + 1280u)) = v10;
    *((HVX_Vector *) (tmp + 1408u)) = v11;
    *((HVX_Vector *) (tmp + 1536u)) = v12;
    *((HVX_Vector *) (tmp + 1664u)) = v13;
    *((HVX_Vector *) (tmp + 1792u)) = v14;
    *((HVX_Vector *) (tmp + 1920u)) = v15;
}

static void qdq_decode_emit_single(const QdqDecArgs *a, uint32_t tile_row,
                                   uint32_t valid_rows, uint32_t cbase,
                                   uint32_t cvalid, const uint8_t *tmp) {
    for (uint32_t c = 0; c < cvalid; ++c) {
        const HVX_Vector vrow = hvx_vmemu(tmp + (size_t) c * 64u);
        uint8_t *dst = a->out + (size_t) (cbase + c) * a->S + tile_row;
        hvx_vec_store_u(dst, valid_rows, vrow);
    }
}

static void qdq_decode_worker(unsigned int nth, unsigned int wi, void *data) {
    const QdqDecArgs *a = (const QdqDecArgs *) data;
    uint8_t *tmp0 = g_dec_tmp[wi & 3u];
    uint8_t *tmp1 = tmp0 + 2048u;
    const HVX_VectorPred q_lo = Q6_Q_vsetq_R(64);
    const uint32_t units = (a->n_rt + 1u) >> 1;
    const uint32_t total = units * a->n_col_tiles;
    const uint32_t t0 = (total * wi) / nth;
    const uint32_t t1 = (total * (wi + 1u)) / nth;

    for (uint32_t task = t0; task < t1; ++task) {
        const uint32_t unit = task / a->n_col_tiles;
        const uint32_t ct = task % a->n_col_tiles;
        if (ct * 32u >= a->Cout) continue;
        const uint32_t cbase = ct * 32u;
        const uint32_t cvalid = (a->Cout - cbase < 32u) ? (a->Cout - cbase) : 32u;
        const uint32_t rt0 = unit * 2u;
        const uint32_t tile_row0 = a->row_base + rt0 * 64u;
        if (tile_row0 >= a->S) continue;
        uint32_t valid0 = a->S - tile_row0;
        if (valid0 > 128u) valid0 = 128u;
        if (valid0 == 128u) {
            qdq_decode_fill_tmp(a, rt0, ct, tmp0);
            qdq_decode_fill_tmp(a, rt0 + 1u, ct, tmp1);
            for (uint32_t j = 0; j < 16u; ++j) {
                const HVX_Vector l0 = *((const HVX_Vector *) (tmp0 + (size_t) j * 128u));
                const HVX_Vector l1 = *((const HVX_Vector *) (tmp1 + (size_t) j * 128u));
                const HVX_Vector l0r = Q6_V_vror_VR(l0, 64);
                const HVX_Vector l1r = Q6_V_vror_VR(l1, 64);
                const HVX_Vector va = Q6_V_vmux_QVV(q_lo, l0, l1r);
                const HVX_Vector vb = Q6_V_vmux_QVV(q_lo, l0r, l1);
                const uint32_t c0 = j * 2u;
                const uint32_t c1 = c0 + 1u;
                if (c0 < cvalid) {
                    uint8_t *dst = a->out + (size_t) (cbase + c0) * a->S + tile_row0;
                    hvx_vmemu(dst) = va;
                }
                if (c1 < cvalid) {
                    uint8_t *dst = a->out + (size_t) (cbase + c1) * a->S + tile_row0;
                    hvx_vmemu(dst) = vb;
                }
            }
        } else {
            // Handle the one or two remaining single-row-tile pieces.
            uint32_t valid_left = valid0;
            for (uint32_t rt = rt0; rt < rt0 + 2u && valid_left > 0u; ++rt) {
                uint32_t vr = (valid_left > 64u) ? 64u : valid_left;
                const uint32_t tile_row = a->row_base + rt * 64u;
                qdq_decode_fill_tmp(a, rt, ct, tmp0);
                qdq_decode_emit_single(a, tile_row, vr, cbase, cvalid, tmp0);
                valid_left -= vr;
            }
        }
    }
    asm volatile("syncht" ::: "memory");
}

void openhex_qdq_decode_out_u8_direct(uint8_t *out, uint32_t S,
                                      const uint8_t *out_tiles,
                                      uint32_t n_rt, uint32_t n_col_tiles,
                                      const float *wt_scales,
                                      uint32_t n_groups,
                                      const float *bias_scaled,
                                      uint8_t *v_trans, uint32_t Cout,
                                      uint32_t K, uint32_t row_base) {
    (void) v_trans;
    (void) K;
    QdqDecArgs a;
    a.out = out;
    a.S = S;
    a.out_tiles = out_tiles;
    a.n_rt = n_rt;
    a.n_col_tiles = n_col_tiles;
    a.wt_scales = wt_scales;
    a.n_groups = n_groups;
    a.bias_scaled = bias_scaled;
    a.Cout = Cout;
    a.row_base = row_base;
    const uint32_t units = (n_rt + 1u) >> 1;
    const uint32_t tasks = units * n_col_tiles;
    uint32_t nth = 1u;
    if (tasks >= 8u) nth = 4u;
    else if (tasks >= 4u) nth = 2u;
    if (nth > 4u) nth = 4u;
    if (nth > 1u) openhex_parallel_run(qdq_decode_worker, &a, nth);
    else qdq_decode_worker(1u, 0u, &a);
}


static __attribute__((noinline)) void qdq_fill_rg_fast(
        const QdqDecArgs *a, uint32_t rt, uint32_t ct, uint8_t *tmp) {
    const size_t row_tile_stride = (size_t) a->n_col_tiles * 2u * 2048u;
    const uint8_t *tile_base = a->out_tiles +
        (size_t) rt * row_tile_stride + (size_t) ct * 2u * 2048u;
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_sq = g_dec_sq[ct];
    const HVX_Vector v_bq = g_dec_bq[ct];
    const HVX_Vector v_sh = g_dec_sh[ct];
    for (uint32_t rg = 0; rg < 16u; ++rg) {
        const uint8_t *tp = tile_base + (size_t) rg * 128u;
        const HVX_Vector v_hi_s8 = Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80);
        const HVX_Vector v_lo_u8 = *(const HVX_Vector *) (tp + 2048u);
        const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);
        const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
        const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
        HVX_Vector r0 = Q6_Vw_vmpyieacc_VwVwVuh(v_bq, Q6_V_lo_W(vp01), v_sq);
        HVX_Vector r1 = Q6_Vw_vmpyieacc_VwVwVuh(v_bq, Q6_V_hi_W(vp01), v_sq);
        HVX_Vector r2 = Q6_Vw_vmpyieacc_VwVwVuh(v_bq, Q6_V_lo_W(vp23), v_sq);
        HVX_Vector r3 = Q6_Vw_vmpyieacc_VwVwVuh(v_bq, Q6_V_hi_W(vp23), v_sq);
        r0 = Q6_Vw_vasr_VwVw(r0, v_sh);
        r1 = Q6_Vw_vasr_VwVw(r1, v_sh);
        r2 = Q6_Vw_vasr_VwVw(r2, v_sh);
        r3 = Q6_Vw_vasr_VwVw(r3, v_sh);
        const HVX_Vector h01 = Q6_Vuh_vpack_VwVw_sat(r1, r0);
        const HVX_Vector h23 = Q6_Vuh_vpack_VwVw_sat(r3, r2);
        HVX_Vector bb = Q6_Vub_vpack_VhVh_sat(h23, h01);
        bb = Q6_Vb_vshuff_Vb(bb);
        bb = Q6_Vb_vshuff_Vb(bb);
        *((HVX_Vector *) (tmp + (size_t) rg * 128u)) = bb;
    }
}

typedef struct {
    uint8_t *out;
    uint32_t S_compact, S_pad, PR, OW;
    const uint8_t *out_tiles;
    uint32_t n_rt, n_col_tiles;
    const float *wt_scales;
    uint32_t n_groups;
    const float *bias_scaled;
    uint32_t Cout, row_base;
} QdqDecPadArgs;

static inline __attribute__((always_inline)) void qdq_emit_pad_channel(
        uint8_t *oc, HVX_Vector vrow, const uint32_t *dst_off,
        const uint32_t *src_off, const uint32_t *seg_len, uint32_t nseg) {
    for (uint32_t sg = 0; sg < nseg; ++sg) {
        const uint32_t so = src_off[sg];
        const HVX_Vector sh = so ? Q6_V_valign_VVR(vrow, vrow, so) : vrow;
        hvx_vec_store_u(oc + dst_off[sg], seg_len[sg], sh);
    }
}

#define QDQ_EMIT_PAD_PAIR(VI, IDX) do {                                        \
    const uint32_t _c0 = 2u * (IDX);                                           \
    if (_c0 < cvalid) {                                                        \
        qdq_emit_pad_channel(a->out + (size_t) (cbase + _c0) * a->S_compact,   \
                             (VI), dst_off, src_off, seg_len, nseg);           \
    }                                                                          \
    if (_c0 + 1u < cvalid) {                                                   \
        qdq_emit_pad_channel(a->out + (size_t) (cbase + _c0 + 1u) * a->S_compact, \
                             Q6_V_vror_VR((VI), 64), dst_off, src_off, seg_len, nseg); \
    }                                                                          \
} while (0)

static __attribute__((noinline)) void qdq_decode_padded_tile_fast(
        const QdqDecPadArgs *a, const QdqDecArgs *da, uint32_t rt,
        uint32_t ct, uint8_t *tmp) {
    const uint32_t cbase = ct * 32u;
    const uint32_t cvalid = (a->Cout - cbase < 32u) ? (a->Cout - cbase) : 32u;
    const uint32_t tile_row = a->row_base + rt * 64u;
    if (tile_row >= a->S_pad) return;
    uint32_t nbytes = a->S_pad - tile_row;
    if (nbytes > 64u) nbytes = 64u;
    qdq_fill_rg_fast(da, rt, ct, tmp);
    HVX_Vector v0 = *((const HVX_Vector *) (tmp + 0u));
    HVX_Vector v1 = *((const HVX_Vector *) (tmp + 128u));
    HVX_Vector v2 = *((const HVX_Vector *) (tmp + 256u));
    HVX_Vector v3 = *((const HVX_Vector *) (tmp + 384u));
    HVX_Vector v4 = *((const HVX_Vector *) (tmp + 512u));
    HVX_Vector v5 = *((const HVX_Vector *) (tmp + 640u));
    HVX_Vector v6 = *((const HVX_Vector *) (tmp + 768u));
    HVX_Vector v7 = *((const HVX_Vector *) (tmp + 896u));
    HVX_Vector v8 = *((const HVX_Vector *) (tmp + 1024u));
    HVX_Vector v9 = *((const HVX_Vector *) (tmp + 1152u));
    HVX_Vector v10 = *((const HVX_Vector *) (tmp + 1280u));
    HVX_Vector v11 = *((const HVX_Vector *) (tmp + 1408u));
    HVX_Vector v12 = *((const HVX_Vector *) (tmp + 1536u));
    HVX_Vector v13 = *((const HVX_Vector *) (tmp + 1664u));
    HVX_Vector v14 = *((const HVX_Vector *) (tmp + 1792u));
    HVX_Vector v15 = *((const HVX_Vector *) (tmp + 1920u));
    QDQ_WTRANSPOSE16();
    uint32_t dst_off[24], src_off[24], seg_len[24];
    uint32_t nseg = 0;
    uint32_t p = tile_row, rem = nbytes, off = 0;
    while (rem > 0u && nseg < 24u) {
        const uint32_t row = p / a->PR;
        const uint32_t col = p % a->PR;
        uint32_t take = a->PR - col;
        if (take > rem) take = rem;
        if (col < a->OW) {
            uint32_t len = take;
            if (len > a->OW - col) len = a->OW - col;
            if (len > 0u) {
                dst_off[nseg] = row * a->OW + col;
                src_off[nseg] = off;
                seg_len[nseg] = len;
                nseg++;
            }
        }
        p += take; rem -= take; off += take;
    }
    QDQ_EMIT_PAD_PAIR(v0, 0);
    QDQ_EMIT_PAD_PAIR(v1, 1);
    QDQ_EMIT_PAD_PAIR(v2, 2);
    QDQ_EMIT_PAD_PAIR(v3, 3);
    QDQ_EMIT_PAD_PAIR(v4, 4);
    QDQ_EMIT_PAD_PAIR(v5, 5);
    QDQ_EMIT_PAD_PAIR(v6, 6);
    QDQ_EMIT_PAD_PAIR(v7, 7);
    QDQ_EMIT_PAD_PAIR(v8, 8);
    QDQ_EMIT_PAD_PAIR(v9, 9);
    QDQ_EMIT_PAD_PAIR(v10, 10);
    QDQ_EMIT_PAD_PAIR(v11, 11);
    QDQ_EMIT_PAD_PAIR(v12, 12);
    QDQ_EMIT_PAD_PAIR(v13, 13);
    QDQ_EMIT_PAD_PAIR(v14, 14);
    QDQ_EMIT_PAD_PAIR(v15, 15);
}

static void qdq_decode_padded_worker(unsigned int nth, unsigned int wi, void *data) {
    const QdqDecPadArgs *a = (const QdqDecPadArgs *) data;
    uint8_t *tmp = g_dec_tmp[wi & 3u];
    const uint32_t total = a->n_rt * a->n_col_tiles;
    const uint32_t t0 = (total * wi) / nth;
    const uint32_t t1 = (total * (wi + 1u)) / nth;
    QdqDecArgs da;
    da.out = a->out; da.S = a->S_compact; da.out_tiles = a->out_tiles;
    da.n_rt = a->n_rt; da.n_col_tiles = a->n_col_tiles;
    da.wt_scales = a->wt_scales; da.n_groups = a->n_groups;
    da.bias_scaled = a->bias_scaled; da.Cout = a->Cout;
    da.row_base = a->row_base;
    for (uint32_t task = t0; task < t1; ++task) {
        const uint32_t rt = task / a->n_col_tiles;
        const uint32_t ct = task % a->n_col_tiles;
        const uint32_t cbase = ct * 32u;
        if (cbase >= a->Cout) continue;
        const uint32_t cvalid = (a->Cout - cbase < 32u) ? (a->Cout - cbase) : 32u;
        const uint32_t tile_row = a->row_base + rt * 64u;
        if (tile_row >= a->S_pad) continue;
        if (a->n_groups == 1u && ct < QDQ_DEC_MAX_CT && g_dec_ok[ct]) {
            qdq_decode_padded_tile_fast(a, &da, rt, ct, tmp);
            continue;
        }
        qdq_decode_fill_tmp(&da, rt, ct, tmp);
        uint32_t nbytes = a->S_pad - tile_row;
        if (nbytes > 64u) nbytes = 64u;
        uint32_t nseg = 0;
        uint32_t dst_off[24], src_off[24], seg_len[24];
        uint32_t p = tile_row, rem = nbytes, off = 0;
        while (rem > 0u && nseg < 24u) {
            const uint32_t row = p / a->PR;
            const uint32_t col = p % a->PR;
            uint32_t take = a->PR - col;
            if (take > rem) take = rem;
            if (col < a->OW) {
                uint32_t len = take;
                if (len > a->OW - col) len = a->OW - col;
                if (len > 0u) {
                    dst_off[nseg] = row * a->OW + col;
                    src_off[nseg] = off;
                    seg_len[nseg] = len;
                    nseg++;
                }
            }
            p += take; rem -= take; off += take;
        }
        for (uint32_t c = 0; c < cvalid; ++c) {
            const HVX_Vector vrow = hvx_vmemu(tmp + (size_t) c * 64u);
            uint8_t *oc = a->out + (size_t) (cbase + c) * a->S_compact;
            for (uint32_t sg = 0; sg < nseg; ++sg) {
                const uint32_t so = src_off[sg];
                const HVX_Vector sh = so ? Q6_V_valign_VVR(vrow, vrow, so) : vrow;
                hvx_vec_store_u(oc + dst_off[sg], seg_len[sg], sh);
            }
        }
    }
    asm volatile("syncht" ::: "memory");
}

void openhex_qdq_decode_out_u8_direct_padded(
        uint8_t *out, uint32_t S_compact, const uint8_t *out_tiles,
        uint32_t n_rt, uint32_t n_col_tiles, const float *wt_scales,
        uint32_t n_groups, const float *bias_scaled, uint8_t *v_trans,
        uint32_t Cout, uint32_t K, uint32_t row_base, uint32_t S_pad,
        uint32_t PR, uint32_t OW) {
    (void) v_trans; (void) K;
    QdqDecPadArgs a;
    a.out = out; a.S_compact = S_compact; a.S_pad = S_pad; a.PR = PR; a.OW = OW;
    a.out_tiles = out_tiles; a.n_rt = n_rt; a.n_col_tiles = n_col_tiles;
    a.wt_scales = wt_scales; a.n_groups = n_groups; a.bias_scaled = bias_scaled;
    a.Cout = Cout; a.row_base = row_base;
    const uint32_t tasks = n_rt * n_col_tiles;
    uint32_t nth = 1u;
    if (tasks >= 16u) nth = 4u;
    else if (tasks >= 8u) nth = 3u;
    else if (tasks >= 4u) nth = 2u;
    if (nth > 4u) nth = 4u;
    if (nth > 1u) openhex_parallel_run(qdq_decode_padded_worker, &a, nth);
    else qdq_decode_padded_worker(1u, 0u, &a);
}

#undef QDQ_WPAIR
#undef QDQ_WTRANSPOSE16

// ---- Blocked HMX tile-major layout helpers ----
void openhex_qdq_copy_shift_bytes(uint8_t *dst, const uint8_t *src,
                                  size_t n_bytes, int32_t s) {
    size_t i = 0;
    if (s == 0) {
        for (; i + 128u <= n_bytes; i += 128u)
            *((HVX_Vector *) (dst + i)) = *((const HVX_Vector *) (src + i));
        for (; i < n_bytes; ++i) dst[i] = src[i];
        asm volatile("syncht" ::: "memory");
        return;
    }
    const uint32_t mag = (uint32_t) (s < 0 ? -s : s);
    const HVX_Vector vc = Q6_V_vsplat_R((int32_t) (mag * 0x01010101u));
    if (s > 0) {
        for (; i + 128u <= n_bytes; i += 128u) {
            const HVX_Vector v = *((const HVX_Vector *) (src + i));
            *((HVX_Vector *) (dst + i)) = Q6_Vw_vadd_VwVw(v, vc);
        }
        for (; i < n_bytes; ++i) dst[i] = (uint8_t) (src[i] + (uint8_t) s);
    } else {
        for (; i + 128u <= n_bytes; i += 128u) {
            const HVX_Vector v = *((const HVX_Vector *) (src + i));
            *((HVX_Vector *) (dst + i)) = Q6_Vw_vsub_VwVw(v, vc);
        }
        for (; i < n_bytes; ++i) dst[i] = (uint8_t) (src[i] + (uint8_t) s);
    }
    asm volatile("syncht" ::: "memory");
}

typedef struct {
    uint8_t *out;
    const uint8_t *out_tiles;
    const float *wt_scales;
    const float *bias_scaled;
    const QdqBlockAdd *add;
    uint32_t S, n_rt, n_col_tiles, n_groups, Cout, row_base, ncb_out;
} QdqDecBlkArgs;

static void qdq_decode_blocked_worker(unsigned int nth, unsigned int wi, void *data) {
    const QdqDecBlkArgs *a = (const QdqDecBlkArgs *) data;
    const uint32_t total = a->n_rt * a->ncb_out;
    const uint32_t t0 = (total * wi) / nth;
    const uint32_t t1 = (total * (wi + 1u)) / nth;
    const size_t row_tile_stride = (size_t) a->n_col_tiles * 2u * 2048u;
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_lo = hvx_vec_splat_f32(0.0f);
    const HVX_Vector v_hi = hvx_vec_splat_f32(255.0f);
    const HVX_Vector v_half = hvx_vec_splat_f32(0.5f);
    const int add_on = (a->add && a->add->enabled);
    const HVX_Vector a_off0 = add_on
        ? Q6_V_vsplat_R(a->add->mode ? a->add->off0
                                     : (a->add->off0 + a->add->off1))
        : Q6_V_vzero();
    const HVX_Vector a_s0 = add_on ? Q6_V_vsplat_R(a->add->s0) : Q6_V_vzero();
    const HVX_Vector a_s1 = add_on ? Q6_V_vsplat_R(a->add->s1) : Q6_V_vzero();
    const HVX_Vector a_m = add_on ? Q6_V_vsplat_R(a->add->m) : Q6_V_vzero();
    const HVX_Vector a_sh = add_on ? Q6_V_vsplat_R(a->add->sh) : Q6_V_vzero();
    const HVX_Vector a_rsh = add_on ? Q6_V_vsplat_R(a->add->rsh) : Q6_V_vzero();
    const HVX_Vector a_offq = add_on ? Q6_V_vsplat_R(a->add->zpoff) : Q6_V_vzero();
    const HVX_Vector a_clo = add_on ? Q6_V_vsplat_R(a->add->clo) : Q6_V_vzero();
    const HVX_Vector a_chi = add_on ? Q6_V_vsplat_R(a->add->chi) : Q6_V_vzero();
    const HVX_Vector a_trin = add_on ? Q6_V_vsplat_R((int32_t) a->add->tr_in) : Q6_V_vzero();
    const HVX_Vector a_trout = add_on ? Q6_V_vsplat_R((int32_t) a->add->tr_out) : Q6_V_vzero();
    const HVX_Vector a_zero = Q6_V_vsplat_R(0);
    const HVX_Vector a_one = Q6_V_vsplat_R(1);
    const HVX_Vector a_255 = Q6_V_vsplat_R(255);
#define QDQ_DEC_EMIT_RG(Q0, Q1, Q2, Q3, RG, SHV) do {                         \
        HVX_Vector _r[4] = {(Q0), (Q1), (Q2), (Q3)};                          \
        if (add_on) {                                                         \
          for (int _j = 0; _j < 4; ++_j) {                                    \
            HVX_Vector _q = Q6_Vw_vmax_VwVw(a_zero, _r[_j]);                  \
            _r[_j] = Q6_Vw_vmin_VwVw(a_255, _q);                              \
          }                                                                   \
          HVX_Vector _acc[4];                                                 \
          for (int _j = 0; _j < 4; ++_j)                                      \
            _acc[_j] = Q6_Vw_vmpyieacc_VwVwVuh(a_off0, a_s0, _r[_j]);         \
          const size_t _off = ((size_t) rt_glob * a->ncb_out + ct) * 2048u +  \
                              (size_t) (RG) * 128u;                           \
          if (a->add->mode == 0) {                                            \
            const HVX_Vector _raw = (SHV);                                    \
            const HVX_VectorPair _p16 = Q6_Wuh_vunpack_Vub(_raw);             \
            const HVX_VectorPair _pa = Q6_Ww_vunpack_Vh(Q6_V_lo_W(_p16));     \
            const HVX_VectorPair _pb = Q6_Ww_vunpack_Vh(Q6_V_hi_W(_p16));     \
            const HVX_Vector _b1[4] = {Q6_V_lo_W(_pa), Q6_V_hi_W(_pa),        \
                                       Q6_V_lo_W(_pb), Q6_V_hi_W(_pb)};       \
            for (int _j = 0; _j < 4; ++_j)                                    \
              _acc[_j] = Q6_Vw_vmpyieacc_VwVwVuh(_acc[_j], a_s1, _b1[_j]);    \
          } else {                                                            \
            const uint8_t *_tb = (const uint8_t *) (a->add->tail_in + _off);  \
            const HVX_Vector _r0 = *(const HVX_Vector *) (_tb);               \
            const HVX_Vector _r1 = *(const HVX_Vector *) (_tb + 128u);        \
            const HVX_VectorPair _p0 = Q6_Ww_vunpack_Vh(_r0);                 \
            const HVX_VectorPair _p1 = Q6_Ww_vunpack_Vh(_r1);                 \
            const HVX_Vector _tv[4] = {Q6_V_lo_W(_p0), Q6_V_hi_W(_p0),        \
                                       Q6_V_lo_W(_p1), Q6_V_hi_W(_p1)};       \
            for (int _j = 0; _j < 4; ++_j) {                                  \
              HVX_Vector _t = Q6_Vw_vasl_VwVw(_tv[_j], a_trin);               \
              _acc[_j] = Q6_Vw_vadd_VwVw(_acc[_j], _t);                       \
            }                                                                 \
          }                                                                   \
          if (a->add->relu) {                                                 \
            for (int _j = 0; _j < 4; ++_j)                                    \
              _acc[_j] = Q6_Vw_vmax_VwVw(_acc[_j], a_zero);                   \
          }                                                                   \
          if (a->add->has_tail_out) {                                         \
            HVX_Vector _t[4];                                                 \
            const HVX_Vector _half = Q6_Vw_vasl_VwVw(a_one,                   \
                Q6_Vw_vsub_VwVw(a_trout, a_one));                             \
            const HVX_VectorPred _qz = Q6_Q_vcmp_eq_VwVw(a_trout, a_zero);    \
            const HVX_Vector _hsel = Q6_V_vmux_QVV(_qz, a_zero, _half);       \
            for (int _j = 0; _j < 4; ++_j) {                                  \
              HVX_Vector _a = Q6_Vw_vadd_VwVw(_acc[_j], _hsel);               \
              _t[_j] = Q6_Vw_vasr_VwVw(_a, a_trout);                          \
            }                                                                 \
            const HVX_Vector _tr0 = Q6_Vh_vpack_VwVw_sat(_t[1], _t[0]);       \
            const HVX_Vector _tr1 = Q6_Vh_vpack_VwVw_sat(_t[3], _t[2]);       \
            uint8_t *_tob = (uint8_t *) (a->add->tail_out + _off);            \
            *(HVX_Vector *) (_tob) = _tr0;                                    \
            *(HVX_Vector *) (_tob + 128u) = _tr1;                             \
          }                                                                   \
          for (int _j = 0; _j < 4; ++_j) {                                    \
            HVX_Vector _a = Q6_Vw_vmin_VwVw(a_chi,                            \
                                            Q6_Vw_vmax_VwVw(a_clo, _acc[_j]));\
            _a = Q6_Vw_vasr_VwVw(_a, a_rsh);                                  \
            HVX_Vector _rr = Q6_Vw_vmpyieacc_VwVwVuh(a_offq, _a, a_m);        \
            _r[_j] = Q6_Vw_vasr_VwVw(_rr, a_sh);                              \
          }                                                                   \
        }                                                                     \
        const HVX_Vector _h01 = Q6_Vuh_vpack_VwVw_sat(_r[1], _r[0]);          \
        const HVX_Vector _h23 = Q6_Vuh_vpack_VwVw_sat(_r[3], _r[2]);          \
        const HVX_Vector _bb = Q6_Vub_vpack_VhVh_sat(_h23, _h01);             \
        *((HVX_Vector *) (dst_base + (size_t) (RG) * 128u)) = _bb;            \
    } while (0)
    const uint32_t base_rt = a->row_base >> 6;
    for (uint32_t task = t0; task < t1; ++task) {
        const uint32_t rt = task / a->ncb_out;
        const uint32_t ct = task % a->ncb_out;
        if (add_on && a->add->mode == 0 && a->add->shortcut && task + 1u < t1) {
            const size_t sh_next = ((size_t) base_rt * a->ncb_out + task + 1u) * 2048u;
            hex_l2fetch(a->add->shortcut + sh_next, 2048u, 2048u, 1u);
        }
        const uint32_t cbase = ct * 32u;
        if (cbase >= a->Cout) continue;
        const uint8_t *tile_base = a->out_tiles +
            (size_t) rt * row_tile_stride + (size_t) ct * 2u * 2048u;
        const uint32_t rt_glob = (a->row_base >> 6) + rt;
        uint8_t *dst_base = a->out +
            ((size_t) rt_glob * a->ncb_out + ct) * 2048u;
        if (a->n_groups == 1u) {
            const int fast = (ct < QDQ_DEC_MAX_CT && g_dec_ok[ct]);
            if (fast) {
                const HVX_Vector v_sq = g_dec_sq[ct];
                const HVX_Vector v_bq = g_dec_bq[ct];
                const HVX_Vector v_sh = g_dec_sh[ct];
                const int pf_short = (add_on && a->add->mode == 0 && a->add->shortcut);
                const size_t sh_base = ((size_t) rt_glob * a->ncb_out + ct) * 2048u;
                HVX_Vector sh_cur = Q6_V_vzero();
                if (pf_short) sh_cur = *(const HVX_Vector *) (a->add->shortcut + sh_base);
                for (uint32_t rg = 0; rg < 16u; ++rg) {
                    HVX_Vector sh_nxt = sh_cur;
                    if (pf_short && rg < 15u)
                        sh_nxt = *(const HVX_Vector *) (a->add->shortcut + sh_base + (size_t) (rg + 1u) * 128u);
                    const uint8_t *tp = tile_base + (size_t) rg * 128u;
                    const HVX_Vector v_hi_s8 = Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80);
                    const HVX_Vector v_lo_u8 = *(const HVX_Vector *) (tp + 2048u);
                    const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);
                    const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
                    const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
                    HVX_Vector r0 = Q6_Vw_vmpyieacc_VwVwVuh(v_bq, Q6_V_lo_W(vp01), v_sq);
                    HVX_Vector r1 = Q6_Vw_vmpyieacc_VwVwVuh(v_bq, Q6_V_hi_W(vp01), v_sq);
                    HVX_Vector r2 = Q6_Vw_vmpyieacc_VwVwVuh(v_bq, Q6_V_lo_W(vp23), v_sq);
                    HVX_Vector r3 = Q6_Vw_vmpyieacc_VwVwVuh(v_bq, Q6_V_hi_W(vp23), v_sq);
                    r0 = Q6_Vw_vasr_VwVw(r0, v_sh);
                    r1 = Q6_Vw_vasr_VwVw(r1, v_sh);
                    r2 = Q6_Vw_vasr_VwVw(r2, v_sh);
                    r3 = Q6_Vw_vasr_VwVw(r3, v_sh);
                    QDQ_DEC_EMIT_RG(r0, r1, r2, r3, rg, sh_cur);
                    sh_cur = sh_nxt;
                }
            } else {
                const HVX_Vector v_sc = hvx_vmemu(a->wt_scales + cbase);
                const HVX_Vector v_bias = hvx_vmemu(a->bias_scaled + cbase);
                const int pf_short = (add_on && a->add->mode == 0 && a->add->shortcut);
                const size_t sh_base = ((size_t) rt_glob * a->ncb_out + ct) * 2048u;
                HVX_Vector sh_cur = Q6_V_vzero();
                if (pf_short) sh_cur = *(const HVX_Vector *) (a->add->shortcut + sh_base);
                for (uint32_t rg = 0; rg < 16u; ++rg) {
                    HVX_Vector sh_nxt = sh_cur;
                    if (pf_short && rg < 15u)
                        sh_nxt = *(const HVX_Vector *) (a->add->shortcut + sh_base + (size_t) (rg + 1u) * 128u);
                    const uint8_t *tp = tile_base + (size_t) rg * 128u;
                    const HVX_Vector v_hi_s8 = Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80);
                    const HVX_Vector v_lo_u8 = *(const HVX_Vector *) (tp + 2048u);
                    const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);
                    const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
                    const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
                    const HVX_Vector w[4] = {Q6_V_lo_W(vp01), Q6_V_hi_W(vp01),
                                             Q6_V_lo_W(vp23), Q6_V_hi_W(vp23)};
                    HVX_Vector q[4];
                    for (uint32_t i = 0; i < 4u; ++i) {
                        HVX_Vector f = Q6_Vsf_equals_Vw(w[i]);
                        f = hvx_vec_mul_f32_f32(f, v_sc);
                        f = hvx_vec_add_f32_f32(f, v_bias);
                        f = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, f));
                        f = hvx_vec_add_f32_f32(f, v_half);
                        q[i] = Q6_Vw_equals_Vsf(f);
                    }
                    QDQ_DEC_EMIT_RG(q[0], q[1], q[2], q[3], rg, sh_cur);
                    sh_cur = sh_nxt;
                }
            }
        } else {
            HVX_Vector sc[4];
            for (uint32_t g = 0; g < a->n_groups; ++g)
                sc[g] = hvx_vmemu(a->wt_scales + ((size_t) ct * a->n_groups + g) * 32u);
            const HVX_Vector v_bias = hvx_vmemu(a->bias_scaled + cbase);
            const int pf_short = (add_on && a->add->mode == 0 && a->add->shortcut);
            const size_t sh_base = ((size_t) rt_glob * a->ncb_out + ct) * 2048u;
            HVX_Vector sh_cur = Q6_V_vzero();
            if (pf_short) sh_cur = *(const HVX_Vector *) (a->add->shortcut + sh_base);
            for (uint32_t rg = 0; rg < 16u; ++rg) {
                HVX_Vector sh_nxt = sh_cur;
                if (pf_short && rg < 15u)
                    sh_nxt = *(const HVX_Vector *) (a->add->shortcut + sh_base + (size_t) (rg + 1u) * 128u);
                HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero();
                HVX_Vector acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
                // n_groups > 1 uses group-major out_tiles layout.
                for (uint32_t g = 0; g < a->n_groups; ++g) {
                    const uint8_t *tp = a->out_tiles +
                        (size_t) g * ((size_t) a->n_rt * row_tile_stride) +
                        (size_t) rt * row_tile_stride +
                        (size_t) ct * 2u * 2048u + (size_t) rg * 128u;
                    const HVX_Vector v_hi_s8 = Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80);
                    const HVX_Vector v_lo_u8 = *(const HVX_Vector *) (tp + 2048u);
                    const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);
                    const HVX_VectorPair vp01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
                    const HVX_VectorPair vp23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
                    HVX_Vector f0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp01));
                    HVX_Vector f1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp01));
                    HVX_Vector f2 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp23));
                    HVX_Vector f3 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp23));
                    f0 = hvx_vec_mul_f32_f32(f0, sc[g]);
                    f1 = hvx_vec_mul_f32_f32(f1, sc[g]);
                    f2 = hvx_vec_mul_f32_f32(f2, sc[g]);
                    f3 = hvx_vec_mul_f32_f32(f3, sc[g]);
                    acc0 = hvx_vec_add_f32_f32(acc0, f0);
                    acc1 = hvx_vec_add_f32_f32(acc1, f1);
                    acc2 = hvx_vec_add_f32_f32(acc2, f2);
                    acc3 = hvx_vec_add_f32_f32(acc3, f3);
                }
                const HVX_Vector acc[4] = {acc0, acc1, acc2, acc3};
                HVX_Vector q[4];
                for (uint32_t i = 0; i < 4u; ++i) {
                    HVX_Vector v = hvx_vec_add_f32_f32(acc[i], v_bias);
                    v = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, v));
                    v = hvx_vec_add_f32_f32(v, v_half);
                    q[i] = Q6_Vw_equals_Vsf(v);
                }
                QDQ_DEC_EMIT_RG(q[0], q[1], q[2], q[3], rg, sh_cur);
                sh_cur = sh_nxt;
            }
        }
        const uint32_t valid = (a->S > rt_glob * 64u) ? (a->S - rt_glob * 64u) : 0u;
        if (valid < 64u) {
            const uint32_t keep = valid * 32u;
            memset(dst_base + keep, 0, 2048u - keep);
        }
    }
    asm volatile("syncht" ::: "memory");
}
#undef QDQ_DEC_EMIT_RG

void openhex_qdq_decode_blocked_direct(uint8_t *out, uint32_t S,
                                       const uint8_t *out_tiles, uint32_t n_rt,
                                       uint32_t n_col_tiles, uint32_t n_groups,
                                       const float *wt_scales,
                                       const float *bias_scaled, uint32_t Cout,
                                       uint32_t row_base,
                                       const QdqBlockAdd *add) {
    QdqDecBlkArgs a;
    a.out = out; a.out_tiles = out_tiles; a.wt_scales = wt_scales;
    a.bias_scaled = bias_scaled; a.add = add; a.S = S; a.n_rt = n_rt;
    a.n_col_tiles = n_col_tiles; a.n_groups = n_groups; a.Cout = Cout;
    a.row_base = row_base; a.ncb_out = (Cout + 31u) / 32u;
    const uint32_t tasks = n_rt * a.ncb_out;
    uint32_t nth = 1u;
    if (tasks >= 8u) nth = 4u;
    else if (tasks >= 4u) nth = 2u;
    if (nth > 1u) openhex_parallel_run(qdq_decode_blocked_worker, &a, nth);
    else qdq_decode_blocked_worker(1u, 0u, &a);
}

#define QDQ_BLK_WPAIR(X, Y) do {                                           \
    HVX_VectorPair _wp = Q6_W_vshuff_VVR((Y), (X), -4);                    \
    (X) = Q6_V_lo_W(_wp);                                                  \
    (Y) = Q6_V_hi_W(_wp);                                                  \
} while (0)
#define QDQ_BLK_WTRANSPOSE16() do {                                        \
    QDQ_BLK_WPAIR(v0, v8);  QDQ_BLK_WPAIR(v1, v9);                         \
    QDQ_BLK_WPAIR(v2, v10); QDQ_BLK_WPAIR(v3, v11);                        \
    QDQ_BLK_WPAIR(v4, v12); QDQ_BLK_WPAIR(v5, v13);                        \
    QDQ_BLK_WPAIR(v6, v14); QDQ_BLK_WPAIR(v7, v15);                        \
    QDQ_BLK_WPAIR(v0, v4);  QDQ_BLK_WPAIR(v1, v5);                         \
    QDQ_BLK_WPAIR(v2, v6);  QDQ_BLK_WPAIR(v3, v7);                         \
    QDQ_BLK_WPAIR(v8, v12); QDQ_BLK_WPAIR(v9, v13);                        \
    QDQ_BLK_WPAIR(v10, v14); QDQ_BLK_WPAIR(v11, v15);                      \
    QDQ_BLK_WPAIR(v0, v2);  QDQ_BLK_WPAIR(v1, v3);                         \
    QDQ_BLK_WPAIR(v4, v6);  QDQ_BLK_WPAIR(v5, v7);                         \
    QDQ_BLK_WPAIR(v8, v10); QDQ_BLK_WPAIR(v9, v11);                        \
    QDQ_BLK_WPAIR(v12, v14); QDQ_BLK_WPAIR(v13, v15);                      \
    QDQ_BLK_WPAIR(v0, v1);  QDQ_BLK_WPAIR(v2, v3);                         \
    QDQ_BLK_WPAIR(v4, v5);  QDQ_BLK_WPAIR(v6, v7);                         \
    QDQ_BLK_WPAIR(v8, v9);  QDQ_BLK_WPAIR(v10, v11);                       \
    QDQ_BLK_WPAIR(v12, v13); QDQ_BLK_WPAIR(v14, v15);                      \
} while (0)
typedef struct {
    uint8_t *out;
    const uint8_t *in;
    uint32_t C, S, nrt, ncb;
} QdqBlkToNchwArgs;

static void qdq_blocked_to_nchw_worker(unsigned int nth, unsigned int wi, void *data) {
    const QdqBlkToNchwArgs *a = (const QdqBlkToNchwArgs *) data;
    const uint32_t cb0 = (a->ncb * wi) / nth;
    const uint32_t cb1 = (a->ncb * (wi + 1u)) / nth;
    uint8_t *tmp = g_dec_tmp[wi & 3u];
    for (uint32_t cb = cb0; cb < cb1; ++cb) {
        for (uint32_t rt = 0; rt < a->nrt; ++rt) {
            const uint8_t *tile = a->in + ((size_t) rt * a->ncb + cb) * 2048u;
            for (uint32_t rg = 0; rg < 16u; ++rg) {
                const HVX_Vector raw = *((const HVX_Vector *) (tile + (size_t) rg * 128u));
                HVX_Vector cm = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(raw));
                *((HVX_Vector *) (tmp + (size_t) rg * 128u)) = cm;
            }
            HVX_Vector v0 = *((const HVX_Vector *) (tmp + 0u));
            HVX_Vector v1 = *((const HVX_Vector *) (tmp + 128u));
            HVX_Vector v2 = *((const HVX_Vector *) (tmp + 256u));
            HVX_Vector v3 = *((const HVX_Vector *) (tmp + 384u));
            HVX_Vector v4 = *((const HVX_Vector *) (tmp + 512u));
            HVX_Vector v5 = *((const HVX_Vector *) (tmp + 640u));
            HVX_Vector v6 = *((const HVX_Vector *) (tmp + 768u));
            HVX_Vector v7 = *((const HVX_Vector *) (tmp + 896u));
            HVX_Vector v8 = *((const HVX_Vector *) (tmp + 1024u));
            HVX_Vector v9 = *((const HVX_Vector *) (tmp + 1152u));
            HVX_Vector v10 = *((const HVX_Vector *) (tmp + 1280u));
            HVX_Vector v11 = *((const HVX_Vector *) (tmp + 1408u));
            HVX_Vector v12 = *((const HVX_Vector *) (tmp + 1536u));
            HVX_Vector v13 = *((const HVX_Vector *) (tmp + 1664u));
            HVX_Vector v14 = *((const HVX_Vector *) (tmp + 1792u));
            HVX_Vector v15 = *((const HVX_Vector *) (tmp + 1920u));
            QDQ_BLK_WTRANSPOSE16();
            HVX_Vector outv[16] = {v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15};
            const uint32_t p0 = rt * 64u;
            uint32_t valid = (a->S > p0) ? (a->S - p0) : 0u;
            if (valid > 64u) valid = 64u;
            const int full_ok = (rt + 1u < a->nrt) && (a->S - (rt + 1u) * 64u >= 64u);
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint32_t c0 = cb * 32u + 2u * j;
                if (c0 < a->C) {
                    uint8_t *d0 = a->out + (size_t) c0 * a->S + p0;
                    if (full_ok) hvx_vmemu(d0) = outv[j];
                    else if (valid) hvx_vec_store_u(d0, valid, outv[j]);
                }
                const uint32_t c1 = c0 + 1u;
                if (c1 < a->C) {
                    uint8_t *d1 = a->out + (size_t) c1 * a->S + p0;
                    const HVX_Vector hi = Q6_V_vror_VR(outv[j], 64);
                    if (full_ok) hvx_vmemu(d1) = hi;
                    else if (valid) hvx_vec_store_u(d1, valid, hi);
                }
            }
        }
    }
    asm volatile("syncht" ::: "memory");
}

void openhex_qdq_blocked_to_nchw(uint8_t *nchw, const uint8_t *blocked,
                                 uint32_t C, uint32_t H, uint32_t W) {
    QdqBlkToNchwArgs a;
    a.out = nchw; a.in = blocked; a.C = C;
    a.S = H * W;
    a.nrt = (a.S + 63u) / 64u;
    a.ncb = (C + 31u) / 32u;
    uint32_t nth = (a.ncb >= 4u) ? 4u : a.ncb;
    if (nth > 1u) openhex_parallel_run(qdq_blocked_to_nchw_worker, &a, nth);
    else qdq_blocked_to_nchw_worker(1u, 0u, &a);
}
