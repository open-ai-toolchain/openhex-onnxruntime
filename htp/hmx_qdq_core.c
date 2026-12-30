// Fixed-scale QDQ INT8 execution core for OpenHex direct-HTP.
// Reuses vendored llama.cpp ggml-hexagon/htp W8A8 special-math kernels (MIT)
// for the HMX int8 tile dot product and output evaluation.
#include "hmx_qdq_core.h"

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
