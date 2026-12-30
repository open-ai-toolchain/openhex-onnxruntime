// HMX W8A8 core wrapper: reuses llama.cpp ggml-hexagon/htp W8A8 kernels
// (hmx-mm-w8a8-kernels.h, MIT) for tile quantization, bias/scale banks, the HMX
// int8 special-math dot kernel and output evaluation.
#include "hmx_w8a8_core.h"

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

static inline uint32_t w8a8_ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }
static inline uint32_t w8a8_align_up(uint32_t v, uint32_t a) { return (v + a - 1u) & ~(a - 1u); }

void openhex_w8a8_quantize_rows_f32(uint8_t *act_tiles, float *act_scales,
                                    const float *a, uint32_t M, uint32_t K,
                                    uint8_t *scratch) {
    const uint32_t n_k_tiles = w8a8_ceil_div(K, 32u);
    const uint32_t n_groups = w8a8_ceil_div(n_k_tiles, HTP_MM_HMX_W8A8_KGROUP_TILES);
    const uint32_t mc_pad = w8a8_align_up(M, 64u);
    const uint32_t k_block = n_k_tiles * 32u;
    const size_t row_bytes = (size_t) n_k_tiles * 128u;  // k_block floats, 128B aligned
    const HVX_Vector zero = Q6_V_vzero();

    for (uint32_t r = 0; r < mc_pad; r += 4u) {
        const uint32_t valid = (r < M) ? ((M - r < 4u) ? (M - r) : 4u) : 0u;
        for (uint32_t q = 0; q < 4u; ++q) {
            float *dst = (float *) (scratch + (size_t) q * row_bytes);
            if (q < valid) {
                const float *src = a + (size_t) (r + q) * K;
                uint32_t i = 0;
                for (; i + 32u <= K; i += 32u) {
                    *((HVX_Vector *) (dst + i)) = hvx_vmemu(src + i);
                }
                if (i < K) {
                    const uint32_t rem = K - i;
                    if (q + r + 1u < M + 4u) {
                        hvx_vec_store_u(dst + i, rem * 4u, hvx_vmemu(src + i));
                    } else {
                        for (uint32_t j = 0; j < rem; ++j) dst[i + j] = src[i + j];
                    }
                    i = K;
                }
                for (; i + 32u <= k_block; i += 32u) *((HVX_Vector *) (dst + i)) = zero;
                for (; i < k_block; ++i) dst[i] = 0.0f;
            } else {
                for (uint32_t i = 0; i + 32u <= k_block; i += 32u) *((HVX_Vector *) (dst + i)) = zero;
                for (uint32_t i = (k_block & ~31u); i < k_block; ++i) dst[i] = 0.0f;
            }
        }
        quantize_act_step_rows_f32_w8a8(act_tiles, act_scales, scratch, row_bytes,
                                        r, valid, mc_pad, n_k_tiles, n_groups, K, false);
    }
    asm volatile("syncht" ::: "memory");
}

static inline void store_tile1024(uint8_t *dst, const uint8_t *src) {
    const HVX_Vector *s = (const HVX_Vector *) src;
    HVX_Vector *d = (HVX_Vector *) dst;
    for (int i = 0; i < 8; ++i) d[i] = s[i];
}

void openhex_w8a8_quantize_weight_b_f32(uint8_t *wt_tiles, float *wt_scales,
                                        uint8_t *wt_bias,
                                        const float *w, uint32_t N, uint32_t K) {
    const uint32_t n_ct = w8a8_ceil_div(N, 32u);
    const uint32_t n_kt = w8a8_ceil_div(K, 32u);
    const uint32_t n_groups = w8a8_ceil_div(n_kt, HTP_MM_HMX_W8A8_KGROUP_TILES);
    const uint32_t n_paired = n_ct & ~1u;
    uint8_t tile[1024] __attribute__((aligned(128)));
    float vs[32] __attribute__((aligned(128)));
    uint32_t vsum[32] __attribute__((aligned(128)));
    uint32_t vl1[32] __attribute__((aligned(128)));
    HVX_Vector bias_out[4] __attribute__((aligned(128)));

    for (uint32_t ct = 0; ct < n_ct; ++ct) {
        const uint32_t c0 = ct * 32u;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t k_start = g * HTP_MM_HMX_W8A8_KGROUP;
            uint32_t k_end = (g + 1u) * HTP_MM_HMX_W8A8_KGROUP;
            if (k_end > K) k_end = K;
            const uint32_t kt_start = g * HTP_MM_HMX_W8A8_KGROUP_TILES;
            uint32_t kt_count = n_kt - kt_start;
            if (kt_count > HTP_MM_HMX_W8A8_KGROUP_TILES) kt_count = HTP_MM_HMX_W8A8_KGROUP_TILES;
            float scale[32];
            for (uint32_t c = 0; c < 32u; ++c) {
                const uint32_t n = c0 + c;
                float mx = 0.0f;
                if (n < N) {
                    const float *row = w + (size_t) n * K;
                    for (uint32_t k = k_start; k < k_end; ++k) {
                        float av = row[k];
                        if (av < 0.0f) av = -av;
                        if (av > mx) mx = av;
                    }
                }
                scale[c] = (mx > 1e-30f) ? (mx / 127.0f) : 0.0f;
                vs[c] = scale[c];
                vsum[c] = 0;
                vl1[c] = 0;
            }
            // Quantize each k-tile of this superblock into weight.b tiles.
            for (uint32_t kt = 0; kt < kt_count; ++kt) {
                const uint32_t global_kt = kt_start + kt;
                for (uint32_t p = 0; p < 8u; ++p) {
                    for (uint32_t c = 0; c < 32u; ++c) {
                        const uint32_t n = c0 + c;
                        int32_t qv[4];
                        for (uint32_t j = 0; j < 4u; ++j) {
                            const uint32_t k = global_kt * 32u + p * 4u + j;
                            int32_t q = 0;
                            if (n < N && k < K && scale[c] > 0.0f) {
                                const float v = w[(size_t) n * K + k] / scale[c];
                                q = (int32_t) (v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
                                if (q > 127) q = 127;
                                if (q < -127) q = -127;
                            }
                            qv[j] = q;
                            vsum[c] += (uint32_t) q;
                            vl1[c] += (uint32_t) (q < 0 ? -q : q);
                        }
                        uint8_t *dstb = tile + p * 128u + c * 4u;
                        dstb[0] = (uint8_t) (int8_t) qv[0];
                        dstb[1] = (uint8_t) (int8_t) qv[1];
                        dstb[2] = (uint8_t) (int8_t) qv[2];
                        dstb[3] = (uint8_t) (int8_t) qv[3];
                    }
                }
                uint8_t *dst_tile;
                if (ct < n_paired) {
                    dst_tile = wt_tiles + (((size_t) (ct & ~1u) * n_kt + global_kt * 2u + (ct & 1u)) * 1024u);
                } else {
                    dst_tile = wt_tiles + ((size_t) ct * n_kt + global_kt) * 1024u;
                }
                store_tile1024(dst_tile, tile);
            }
            const uint32_t u = ct * n_groups + g;
            float *dst_scales = wt_scales + (size_t) u * 32u;
            HVX_Vector *dst_bias = (HVX_Vector *) (wt_bias + (size_t) u * 512u);
            hmx_w8a8_emit_scales_and_bias(*(const HVX_Vector *) vs, 1.0f,
                                          *(const HVX_Vector *) vsum, *(const HVX_Vector *) vl1,
                                          dst_scales, bias_out);
            for (int i = 0; i < 4; ++i) dst_bias[i] = bias_out[i];
        }
    }
    asm volatile("syncht" ::: "memory");
}



void openhex_w8a8_pack_conv_w4_f32(uint8_t *packed_tiles, float *act_scales,
                                   const float *w, uint32_t M, uint32_t K) {
    const uint32_t n_kt = w8a8_ceil_div(K, 32u);
    const uint32_t n_groups = w8a8_ceil_div(n_kt, HTP_MM_HMX_W8A8_KGROUP_TILES);
    const uint32_t n_rt64 = w8a8_ceil_div(M, 64u);
    const uint32_t mc_pad = n_rt64 * 64u;
    int32_t yv[4][32] __attribute__((aligned(128)));
    float s64[64] __attribute__((aligned(128)));
    float inv64[64];
    const HVX_Vector zp80 = Q6_Vb_vsplat_R(0x80);
    (void) zp80;

    for (uint32_t rt = 0; rt < n_rt64; ++rt) {
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t k_start = g * HTP_MM_HMX_W8A8_KGROUP;
            uint32_t k_end = (g + 1u) * HTP_MM_HMX_W8A8_KGROUP;
            if (k_end > K) k_end = K;
            const uint32_t kt_start = g * HTP_MM_HMX_W8A8_KGROUP_TILES;
            uint32_t kt_count = n_kt - kt_start;
            if (kt_count > HTP_MM_HMX_W8A8_KGROUP_TILES) kt_count = HTP_MM_HMX_W8A8_KGROUP_TILES;
            for (uint32_t r = 0; r < 64u; ++r) {
                const uint32_t row = rt * 64u + r;
                float mx = 0.0f;
                if (row < M) {
                    const float *wr = w + (size_t) row * K;
                    for (uint32_t k = k_start; k < k_end; ++k) {
                        float av = wr[k];
                        if (av < 0.0f) av = -av;
                        if (av > mx) mx = av;
                    }
                }
                s64[r] = (mx > 1e-30f) ? (mx / 7.0f) : 0.0f;
                inv64[r] = (mx > 1e-30f) ? (7.0f / mx) : 0.0f;
            }
            float *dst_sc = act_scales + (size_t) g * mc_pad + (size_t) rt * 64u;
            *((HVX_Vector *) (dst_sc + 0)) = *((const HVX_Vector *) (s64 + 0));
            *((HVX_Vector *) (dst_sc + 32)) = *((const HVX_Vector *) (s64 + 32));

            for (uint32_t kt = 0; kt < kt_count; ++kt) {
                const uint32_t global_kt = kt_start + kt;
                uint8_t *tile_dst = packed_tiles + ((size_t) rt * n_kt + global_kt) * 1024u;
                for (uint32_t m = 0; m < 8u; ++m) {
                    HVX_Vector u8v[2];
                    for (uint32_t half = 0; half < 2u; ++half) {
                        const uint32_t rg = 2u * m + half;
                        for (uint32_t qrow = 0; qrow < 4u; ++qrow) {
                            const uint32_t rloc = rg * 4u + qrow;
                            const uint32_t row = rt * 64u + rloc;
                            const float inv = inv64[rloc];
                            for (uint32_t l = 0; l < 32u; ++l) {
                                const uint32_t k = global_kt * 32u + l;
                                int32_t y = 128;
                                if (row < M && k < K && inv > 0.0f) {
                                    const float v = w[(size_t) row * K + k] * inv;
                                    int32_t q = (int32_t) (v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
                                    if (q > 7) q = 7;
                                    if (q < -7) q = -7;
                                    y = 128 + q;
                                }
                                yv[qrow][l] = y;
                            }
                        }
                        HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(*((const HVX_Vector *) yv[1]),
                                                          *((const HVX_Vector *) yv[0]));
                        HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(*((const HVX_Vector *) yv[3]),
                                                          *((const HVX_Vector *) yv[2]));
                        u8v[half] = Q6_Vb_vpacke_VhVh(vh23, vh01);
                    }
                    uint8_t u0[128] __attribute__((aligned(128)));
                    uint8_t u1[128] __attribute__((aligned(128)));
                    uint8_t pb[128] __attribute__((aligned(128)));
                    *((HVX_Vector *) u0) = u8v[0];
                    *((HVX_Vector *) u1) = u8v[1];
                    for (int jj = 0; jj < 128; ++jj) {
                        const uint8_t n0 = (uint8_t) ((int) u0[jj] - 120);
                        const uint8_t n1 = (uint8_t) ((int) u1[jj] - 120);
                        pb[jj] = (uint8_t) ((n0 & 0x0F) | ((n1 & 0x0F) << 4));
                    }
                    *((HVX_Vector *) (tile_dst + m * 128u)) = *((const HVX_Vector *) pb);
                }
            }
        }
    }
    asm volatile("syncht" ::: "memory");
}

void openhex_w8a8_expand_w4_tiles(uint8_t *u8_tiles, const uint8_t *packed_tiles,
                                  uint32_t n_tiles) {
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v120 = Q6_Vb_vsplat_R(0x78);
    for (uint32_t t = 0; t < n_tiles; ++t) {
        const uint8_t *src = packed_tiles + (size_t) t * 1024u;
        uint8_t *dst = u8_tiles + (size_t) t * 2048u;
        for (uint32_t m = 0; m < 8u; ++m) {
            const HVX_Vector P = hvx_vmemu(src + m * 128u);
            const HVX_Vector n0 = Q6_V_vand_VV(P, m0f);
            const HVX_Vector n1 = Q6_Vub_vlsr_VubR(P, 4);
            *((HVX_Vector *) (dst + (2u * m) * 128u)) = Q6_Vb_vadd_VbVb(n0, v120);
            *((HVX_Vector *) (dst + (2u * m + 1u) * 128u)) = Q6_Vb_vadd_VbVb(n1, v120);
        }
    }
    asm volatile("syncht" ::: "memory");
}

static inline void w8a8_quant_tile_vec(uint8_t *tile, const float *im2col_k,
                                       uint32_t row_stride, uint32_t lane_off,
                                       uint32_t global_kt, uint32_t n_kt,
                                       HVX_Vector v_inv, HVX_Vector vone,
                                       HVX_Vector v255, HVX_Vector v128,
                                       HVX_Vector *vsum, HVX_Vector *vl1) {
    (void) n_kt;
    for (uint32_t p = 0; p < 8u; ++p) {
        HVX_Vector b[4];
        HVX_Vector q[4];
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t k = global_kt * 32u + p * 4u + j;
            const HVX_Vector v = *((const HVX_Vector *) (im2col_k + (size_t) k * row_stride + lane_off));
            HVX_Vector y = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(v, v_inv));
            y = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(y, vone), v255);
            q[j] = Q6_Vw_vsub_VwVw(y, v128);
            b[j] = Q6_V_vxor_VV(y, v128);
        }
        HVX_Vector w01 = Q6_V_vor_VV(b[0], Q6_Vw_vasl_VwR(b[1], 8));
        HVX_Vector w23 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(b[2], 16), Q6_Vw_vasl_VwR(b[3], 24));
        *((HVX_Vector *) (tile + p * 128u)) = Q6_V_vor_VV(w01, w23);
        for (uint32_t j = 0; j < 4u; ++j) {
            *vsum = Q6_Vw_vadd_VwVw(*vsum, q[j]);
            *vl1 = Q6_Vw_vadd_VwVw(*vl1, Q6_Vw_vabs_Vw(q[j]));
        }
    }
}

static inline void w8a8_group_scales(const float *im2col_k, uint32_t row_stride,
                                     uint32_t lane_off, uint32_t k_start,
                                     uint32_t k_end, float *scale,
                                     float *inv, HVX_Vector *vscale,
                                     HVX_Vector *vinv) {
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t k = k_start; k < k_end; ++k) {
        const HVX_Vector v = *((const HVX_Vector *) (im2col_k + (size_t) k * row_stride + lane_off));
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, hvx_vec_abs_f32(v));
    }
    float maxv[32] __attribute__((aligned(128)));
    *((HVX_Vector *) maxv) = vmax;
    for (uint32_t l = 0; l < 32u; ++l) {
        const bool nz = maxv[l] > 1e-30f;
        scale[l] = nz ? (maxv[l] / 127.0f) : 0.0f;
        inv[l] = nz ? (127.0f / maxv[l]) : 0.0f;
    }
    *vscale = *((const HVX_Vector *) scale);
    *vinv = *((const HVX_Vector *) inv);
}

void openhex_w8a8_quantize_im2col_k32(uint8_t *wt_tiles, float *wt_scales,
                                      uint8_t *wt_bias, const float *im2col_k,
                                      uint32_t K) {
    const uint32_t n_kt = w8a8_ceil_div(K, 32u);
    const uint32_t n_groups = w8a8_ceil_div(n_kt, 64u);
    const HVX_Vector vone = Q6_V_vsplat_R(1);
    const HVX_Vector v255 = Q6_V_vsplat_R(255);
    const HVX_Vector v128 = Q6_V_vsplat_R(128);
    const HVX_Vector zero = Q6_V_vzero();
    float scale[32] __attribute__((aligned(128)));
    float inv[32] __attribute__((aligned(128)));
    HVX_Vector bias_out[4] __attribute__((aligned(128)));

    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t k_start = g * 2048u;
        uint32_t k_end = (g + 1u) * 2048u;
        if (k_end > K) k_end = K;
        const uint32_t kt_start = g * 64u;
        uint32_t kt_count = n_kt - kt_start;
        if (kt_count > 64u) kt_count = 64u;
        HVX_Vector vscale, vinv;
        w8a8_group_scales(im2col_k, 32u, 0u, k_start, k_end, scale, inv, &vscale, &vinv);
        HVX_Vector vsum = zero, vl1 = zero;
        for (uint32_t kt = 0; kt < kt_count; ++kt) {
            const uint32_t global_kt = kt_start + kt;
            w8a8_quant_tile_vec(wt_tiles + (size_t) global_kt * 1024u, im2col_k, 32u, 0u,
                                global_kt, n_kt, vinv, vone, v255, v128, &vsum, &vl1);
        }
        hmx_w8a8_emit_scales_and_bias(vscale, 1.0f, vsum, vl1,
                                      wt_scales + (size_t) g * 32u, bias_out);
        HVX_Vector *dst_bias = (HVX_Vector *) (wt_bias + (size_t) g * 512u);
        for (int i = 0; i < 4; ++i) dst_bias[i] = bias_out[i];
    }
    asm volatile("syncht" ::: "memory");
}

void openhex_w8a8_quantize_im2col_k64(uint8_t *wt_tiles, float *wt_scales,
                                      uint8_t *wt_bias, const float *im2col_k,
                                      uint32_t K) {
    const uint32_t n_kt = w8a8_ceil_div(K, 32u);
    const uint32_t n_groups = w8a8_ceil_div(n_kt, 64u);
    const HVX_Vector vone = Q6_V_vsplat_R(1);
    const HVX_Vector v255 = Q6_V_vsplat_R(255);
    const HVX_Vector v128 = Q6_V_vsplat_R(128);
    const HVX_Vector zero = Q6_V_vzero();
    float scale[2][32] __attribute__((aligned(128)));
    float inv[2][32] __attribute__((aligned(128)));
    HVX_Vector bias_out[2][4] __attribute__((aligned(128)));

    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t k_start = g * 2048u;
        uint32_t k_end = (g + 1u) * 2048u;
        if (k_end > K) k_end = K;
        const uint32_t kt_start = g * 64u;
        uint32_t kt_count = n_kt - kt_start;
        if (kt_count > 64u) kt_count = 64u;
        HVX_Vector vscale[2], vinv[2];
        for (uint32_t ct = 0; ct < 2u; ++ct) {
            w8a8_group_scales(im2col_k, 64u, ct * 32u, k_start, k_end,
                              scale[ct], inv[ct], &vscale[ct], &vinv[ct]);
        }
        HVX_Vector vsum[2] = {zero, zero}, vl1[2] = {zero, zero};
        for (uint32_t kt = 0; kt < kt_count; ++kt) {
            const uint32_t global_kt = kt_start + kt;
            for (uint32_t ct = 0; ct < 2u; ++ct) {
                w8a8_quant_tile_vec(wt_tiles + (size_t) global_kt * 2048u + ct * 1024u,
                                    im2col_k, 64u, ct * 32u, global_kt, n_kt,
                                    vinv[ct], vone, v255, v128, &vsum[ct], &vl1[ct]);
            }
        }
        for (uint32_t ct = 0; ct < 2u; ++ct) {
            const size_t u = (size_t) ct * n_groups + g;
            hmx_w8a8_emit_scales_and_bias(vscale[ct], 1.0f, vsum[ct], vl1[ct],
                                          wt_scales + u * 32u, bias_out[ct]);
            HVX_Vector *dst_bias = (HVX_Vector *) (wt_bias + u * 512u);
            for (int i = 0; i < 4; ++i) dst_bias[i] = bias_out[ct][i];
        }
    }
    asm volatile("syncht" ::: "memory");
}

static inline HVX_Vector w8a8_load_x_vec(const float *x, uint32_t Cin, uint32_t HW,
                                         uint32_t k, uint32_t m0, uint32_t lane_off,
                                         uint32_t valid_ct, HVX_Vector vmask, HVX_Vector zero) {
    if (valid_ct == 0u) return zero;
    const size_t off = (size_t) k * HW + m0 + lane_off;
    if (valid_ct >= 32u) return hvx_vmemu(x + off);
    if (off + 32u <= (size_t) Cin * HW) {
        return Q6_V_vand_VV(hvx_vmemu(x + off), vmask);
    }
    float tmp[32] __attribute__((aligned(128)));
    *((HVX_Vector *) tmp) = zero;
    for (uint32_t j = 0; j < valid_ct; ++j) tmp[j] = x[off + j];
    return *((const HVX_Vector *) tmp);
}

static inline HVX_Vector w8a8_load_tap_vec(const float *base, const uint32_t *tap_off,
                                           uint32_t k, uint32_t K, uint32_t sw,
                                           HVX_Vector zero) {
    if (k >= K) return zero;
    const float *p = base + tap_off[k];
    if (sw == 1u) return hvx_vmemu(p);
    const HVX_Vector lo = hvx_vmemu(p);
    const HVX_Vector hi = hvx_vmemu(p + 32);
    return Q6_V_lo_W(Q6_W_vdeal_VVR(hi, lo, -4));
}

static inline void w8a8_scale_inv_from_vmax(HVX_Vector vmax, float *scale, float *inv,
                                            HVX_Vector *vscale, HVX_Vector *vinv) {
    (void) scale; (void) inv;
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector veps = hvx_vec_splat_f32(1e-30f);
    const HVX_Vector vone = hvx_vec_splat_f32(1.0f);
    const HVX_VectorPred qnz = Q6_Q_vcmp_gt_VsfVsf(vmax, veps);
    const HVX_Vector vsafe = Q6_V_vmux_QVV(qnz, vmax, vone);
    const HVX_Vector vsc = hvx_vec_mul_f32_f32(vsafe, hvx_vec_splat_f32(1.0f / 127.0f));
    const HVX_Vector vin = hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vsafe),
                                              hvx_vec_splat_f32(127.0f));
    *vscale = Q6_V_vmux_QVV(qnz, vsc, zero);
    *vinv = Q6_V_vmux_QVV(qnz, vin, zero);
}

void openhex_w8a8_quantize_1x1_k64(uint8_t *wt_tiles, float *wt_scales,
                                   uint8_t *wt_bias, const float *x,
                                   uint32_t Cin, uint32_t HW,
                                   uint32_t m0, uint32_t valid_cols, uint32_t K) {
    const uint32_t n_kt = w8a8_ceil_div(K, 32u);
    const uint32_t n_groups = w8a8_ceil_div(n_kt, 64u);
    const HVX_Vector vone = Q6_V_vsplat_R(1);
    const HVX_Vector v255 = Q6_V_vsplat_R(255);
    const HVX_Vector v128 = Q6_V_vsplat_R(128);
    const HVX_Vector zero = Q6_V_vzero();
    float scale[2][32] __attribute__((aligned(128)));
    float inv[2][32] __attribute__((aligned(128)));
    HVX_Vector bias_out[2][4] __attribute__((aligned(128)));
    static const int32_t lane_idx[32] __attribute__((aligned(128))) = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
    const HVX_Vector vlanes = *((const HVX_Vector *) lane_idx);
    uint32_t valid_ct[2];
    HVX_Vector vmask[2];
    for (uint32_t ct = 0; ct < 2u; ++ct) {
        const int32_t v = (int32_t) valid_cols - (int32_t) (ct * 32u);
        valid_ct[ct] = (v <= 0) ? 0u : ((v >= 32) ? 32u : (uint32_t) v);
        vmask[ct] = (valid_ct[ct] >= 32u) ? Q6_V_vsplat_R(-1) :
            Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((int32_t) valid_ct[ct]), vlanes),
                          Q6_V_vsplat_R(-1), zero);
    }

    if (valid_cols >= 64u) {
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t k_start = g * 2048u;
            uint32_t k_end = (g + 1u) * 2048u;
            if (k_end > K) k_end = K;
            const uint32_t kt_start = g * 64u;
            uint32_t kt_count = n_kt - kt_start;
            if (kt_count > 64u) kt_count = 64u;
            HVX_Vector vmax0 = zero, vmax1 = zero, vmax2 = zero, vmax3 = zero;
            uint32_t k = k_start;
            const float *rp = x + (size_t) k_start * HW + m0;
            for (; k + 2u <= k_end; k += 2u, rp += (size_t) 2 * HW) {
                const HVX_Vector a0 = hvx_vmemu(rp);
                const HVX_Vector a1 = hvx_vmemu(rp + 32);
                const HVX_Vector b0 = hvx_vmemu(rp + HW);
                const HVX_Vector b1 = hvx_vmemu(rp + HW + 32);
                vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, hvx_vec_abs_f32(a0));
                vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, hvx_vec_abs_f32(a1));
                vmax2 = Q6_Vsf_vmax_VsfVsf(vmax2, hvx_vec_abs_f32(b0));
                vmax3 = Q6_Vsf_vmax_VsfVsf(vmax3, hvx_vec_abs_f32(b1));
            }
            for (; k < k_end; ++k, rp += HW) {
                const HVX_Vector a0 = hvx_vmemu(rp);
                const HVX_Vector a1 = hvx_vmemu(rp + 32);
                vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, hvx_vec_abs_f32(a0));
                vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, hvx_vec_abs_f32(a1));
            }
            const HVX_Vector vm0f = Q6_Vsf_vmax_VsfVsf(vmax0, vmax2);
            const HVX_Vector vm1f = Q6_Vsf_vmax_VsfVsf(vmax1, vmax3);
            HVX_Vector vscale0, vinv0, vscale1, vinv1;
            w8a8_scale_inv_from_vmax(vm0f, scale[0], inv[0], &vscale0, &vinv0);
            w8a8_scale_inv_from_vmax(vm1f, scale[1], inv[1], &vscale1, &vinv1);
            HVX_Vector vsum0 = zero, vl10 = zero, vsum1 = zero, vl11 = zero;
#define W8_Q64_STEP(XPTR, B0V, B1V) do { \
                const float *xp_ = (XPTR); \
                const HVX_Vector v0_ = hvx_vmemu(xp_); \
                const HVX_Vector v1_ = hvx_vmemu(xp_ + 32); \
                HVX_Vector y0_ = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(v0_, vinv0)); \
                HVX_Vector y1_ = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(v1_, vinv1)); \
                y0_ = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(y0_, vone), v255); \
                y1_ = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(y1_, vone), v255); \
                const HVX_Vector q0_ = Q6_Vw_vsub_VwVw(y0_, v128); \
                const HVX_Vector q1_ = Q6_Vw_vsub_VwVw(y1_, v128); \
                vsum0 = Q6_Vw_vadd_VwVw(vsum0, q0_); \
                vl10 = Q6_Vw_vadd_VwVw(vl10, Q6_Vw_vabs_Vw(q0_)); \
                vsum1 = Q6_Vw_vadd_VwVw(vsum1, q1_); \
                vl11 = Q6_Vw_vadd_VwVw(vl11, Q6_Vw_vabs_Vw(q1_)); \
                (B0V) = Q6_V_vxor_VV(y0_, v128); \
                (B1V) = Q6_V_vxor_VV(y1_, v128); \
            } while (0)
            for (uint32_t kt = 0; kt < kt_count; ++kt) {
                const uint32_t global_kt = kt_start + kt;
                const uint32_t kbase = global_kt * 32u;
                uint8_t *tile0 = wt_tiles + (size_t) global_kt * 2048u;
                uint8_t *tile1 = tile0 + 1024u;
                const float *xp = x + (size_t) kbase * HW + m0;
                if (kbase + 32u <= K) {
                    for (uint32_t p = 0; p < 8u; ++p) {
                        HVX_Vector b00, b01, b02, b03, b10, b11, b12, b13;
                        W8_Q64_STEP(xp,          b00, b10);
                        W8_Q64_STEP(xp + HW,     b01, b11);
                        W8_Q64_STEP(xp + 2 * HW, b02, b12);
                        W8_Q64_STEP(xp + 3 * HW, b03, b13);
                        xp += (size_t) 4 * HW;
                        *((HVX_Vector *) (tile0 + p * 128u)) = Q6_V_vor_VV(
                            Q6_V_vor_VV(b00, Q6_Vw_vasl_VwR(b01, 8)),
                            Q6_V_vor_VV(Q6_Vw_vasl_VwR(b02, 16), Q6_Vw_vasl_VwR(b03, 24)));
                        *((HVX_Vector *) (tile1 + p * 128u)) = Q6_V_vor_VV(
                            Q6_V_vor_VV(b10, Q6_Vw_vasl_VwR(b11, 8)),
                            Q6_V_vor_VV(Q6_Vw_vasl_VwR(b12, 16), Q6_Vw_vasl_VwR(b13, 24)));
                    }
                } else {
                    for (uint32_t p = 0; p < 8u; ++p) {
                        const uint32_t kk = kbase + p * 4u;
                        HVX_Vector b00, b01, b02, b03, b10, b11, b12, b13;
                        const float *zp = x + (size_t) (kbase * HW) + m0;
                        if (kk < K) W8_Q64_STEP(xp, b00, b10); else { b00 = zero; b10 = zero; }
                        if (kk + 1u < K) W8_Q64_STEP(xp + HW, b01, b11); else { b01 = zero; b11 = zero; }
                        if (kk + 2u < K) W8_Q64_STEP(xp + 2 * HW, b02, b12); else { b02 = zero; b12 = zero; }
                        if (kk + 3u < K) W8_Q64_STEP(xp + 3 * HW, b03, b13); else { b03 = zero; b13 = zero; }
                        xp += (size_t) 4 * HW;
                        (void) zp;
                        *((HVX_Vector *) (tile0 + p * 128u)) = Q6_V_vor_VV(
                            Q6_V_vor_VV(b00, Q6_Vw_vasl_VwR(b01, 8)),
                            Q6_V_vor_VV(Q6_Vw_vasl_VwR(b02, 16), Q6_Vw_vasl_VwR(b03, 24)));
                        *((HVX_Vector *) (tile1 + p * 128u)) = Q6_V_vor_VV(
                            Q6_V_vor_VV(b10, Q6_Vw_vasl_VwR(b11, 8)),
                            Q6_V_vor_VV(Q6_Vw_vasl_VwR(b12, 16), Q6_Vw_vasl_VwR(b13, 24)));
                    }
                }
            }
#undef W8_Q64_STEP
            const size_t u0 = g, u1 = (size_t) n_groups + g;
            hmx_w8a8_emit_scales_and_bias(vscale0, 1.0f, vsum0, vl10,
                                          wt_scales + u0 * 32u, bias_out[0]);
            hmx_w8a8_emit_scales_and_bias(vscale1, 1.0f, vsum1, vl11,
                                          wt_scales + u1 * 32u, bias_out[1]);
            HVX_Vector *dst_b0 = (HVX_Vector *) (wt_bias + u0 * 512u);
            HVX_Vector *dst_b1 = (HVX_Vector *) (wt_bias + u1 * 512u);
            for (int i = 0; i < 4; ++i) { dst_b0[i] = bias_out[0][i]; dst_b1[i] = bias_out[1][i]; }
        }
        asm volatile("syncht" ::: "memory");
        return;
    }


    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t k_start = g * 2048u;
        uint32_t k_end = (g + 1u) * 2048u;
        if (k_end > K) k_end = K;
        const uint32_t kt_start = g * 64u;
        uint32_t kt_count = n_kt - kt_start;
        if (kt_count > 64u) kt_count = 64u;
        HVX_Vector vscale[2], vinv[2];
        for (uint32_t ct = 0; ct < 2u; ++ct) {
            HVX_Vector vmax = zero;
            if (valid_ct[ct] > 0u) {
                for (uint32_t k = k_start; k < k_end; ++k) {
                    const HVX_Vector v = w8a8_load_x_vec(x, Cin, HW, k, m0, ct * 32u,
                                                         valid_ct[ct], vmask[ct], zero);
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, hvx_vec_abs_f32(v));
                }
            }
            w8a8_scale_inv_from_vmax(vmax, scale[ct], inv[ct], &vscale[ct], &vinv[ct]);
        }
        HVX_Vector vsum[2] = {zero, zero}, vl1[2] = {zero, zero};
        for (uint32_t kt = 0; kt < kt_count; ++kt) {
            const uint32_t global_kt = kt_start + kt;
            for (uint32_t ct = 0; ct < 2u; ++ct) {
                uint8_t *tile = wt_tiles + (size_t) global_kt * 2048u + ct * 1024u;
                for (uint32_t p = 0; p < 8u; ++p) {
                    HVX_Vector b[4];
                    HVX_Vector q[4];
                    for (uint32_t j = 0; j < 4u; ++j) {
                        const uint32_t k = global_kt * 32u + p * 4u + j;
                        const HVX_Vector v = w8a8_load_x_vec(x, Cin, HW, k, m0, ct * 32u,
                                                             valid_ct[ct], vmask[ct], zero);
                        HVX_Vector y = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(v, vinv[ct]));
                        y = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(y, vone), v255);
                        q[j] = Q6_Vw_vsub_VwVw(y, v128);
                        b[j] = Q6_V_vxor_VV(y, v128);
                    }
                    HVX_Vector w01 = Q6_V_vor_VV(b[0], Q6_Vw_vasl_VwR(b[1], 8));
                    HVX_Vector w23 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(b[2], 16),
                                                 Q6_Vw_vasl_VwR(b[3], 24));
                    *((HVX_Vector *) (tile + p * 128u)) = Q6_V_vor_VV(w01, w23);
                    for (uint32_t j = 0; j < 4u; ++j) {
                        vsum[ct] = Q6_Vw_vadd_VwVw(vsum[ct], q[j]);
                        vl1[ct] = Q6_Vw_vadd_VwVw(vl1[ct], Q6_Vw_vabs_Vw(q[j]));
                    }
                }
            }
        }
        for (uint32_t ct = 0; ct < 2u; ++ct) {
            const size_t u = (size_t) ct * n_groups + g;
            hmx_w8a8_emit_scales_and_bias(vscale[ct], 1.0f, vsum[ct], vl1[ct],
                                          wt_scales + u * 32u, bias_out[ct]);
            HVX_Vector *dst_bias = (HVX_Vector *) (wt_bias + u * 512u);
            for (int i = 0; i < 4; ++i) dst_bias[i] = bias_out[ct][i];
        }
    }
    asm volatile("syncht" ::: "memory");
}

void openhex_w8a8_quantize_taps_k32(uint8_t *wt_tiles, float *wt_scales,
                                    uint8_t *wt_bias, const float *base,
                                    const uint32_t *tap_off, uint32_t K, uint32_t sw) {
    const uint32_t n_kt = w8a8_ceil_div(K, 32u);
    const uint32_t n_groups = w8a8_ceil_div(n_kt, 64u);
    const HVX_Vector vone = Q6_V_vsplat_R(1);
    const HVX_Vector v255 = Q6_V_vsplat_R(255);
    const HVX_Vector v128 = Q6_V_vsplat_R(128);
    const HVX_Vector zero = Q6_V_vzero();
    float scale[32] __attribute__((aligned(128)));
    float inv[32] __attribute__((aligned(128)));
    HVX_Vector bias_out[4] __attribute__((aligned(128)));
#define W8_TAP_LOAD(kk) w8a8_load_tap_vec(base, tap_off, (kk), K, sw, zero)
#define W8_TAP_QUANT(vv, yy, qq, bb) do { \
        (yy) = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf((vv), vinv)); \
        (yy) = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw((yy), vone), v255); \
        (qq) = Q6_Vw_vsub_VwVw((yy), v128); \
        (bb) = Q6_V_vxor_VV((yy), v128); \
    } while (0)

    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t k_start = g * 2048u;
        uint32_t k_end = (g + 1u) * 2048u;
        if (k_end > K) k_end = K;
        const uint32_t kt_start = g * 64u;
        uint32_t kt_count = n_kt - kt_start;
        if (kt_count > 64u) kt_count = 64u;
        HVX_Vector vm0 = zero, vm1 = zero, vm2 = zero, vm3 = zero;
        uint32_t k = k_start;
        for (; k + 4u <= k_end; k += 4u) {
            const HVX_Vector v0 = W8_TAP_LOAD(k);
            const HVX_Vector v1 = W8_TAP_LOAD(k + 1u);
            const HVX_Vector v2 = W8_TAP_LOAD(k + 2u);
            const HVX_Vector v3 = W8_TAP_LOAD(k + 3u);
            vm0 = Q6_Vsf_vmax_VsfVsf(vm0, hvx_vec_abs_f32(v0));
            vm1 = Q6_Vsf_vmax_VsfVsf(vm1, hvx_vec_abs_f32(v1));
            vm2 = Q6_Vsf_vmax_VsfVsf(vm2, hvx_vec_abs_f32(v2));
            vm3 = Q6_Vsf_vmax_VsfVsf(vm3, hvx_vec_abs_f32(v3));
        }
        for (; k < k_end; ++k) {
            vm0 = Q6_Vsf_vmax_VsfVsf(vm0, hvx_vec_abs_f32(W8_TAP_LOAD(k)));
        }
        const HVX_Vector vmax = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(vm0, vm1),
                                                   Q6_Vsf_vmax_VsfVsf(vm2, vm3));
        HVX_Vector vscale, vinv;
        w8a8_scale_inv_from_vmax(vmax, scale, inv, &vscale, &vinv);
        HVX_Vector vsum = zero, vl1 = zero;
        for (uint32_t kt = 0; kt < kt_count; ++kt) {
            const uint32_t global_kt = kt_start + kt;
            const uint32_t kbase = global_kt * 32u;
            uint8_t *tile = wt_tiles + (size_t) global_kt * 1024u;
            if (kbase + 32u <= K) {
                for (uint32_t p = 0; p < 8u; ++p) {
                    const uint32_t kk = kbase + p * 4u;
                    const HVX_Vector v0 = W8_TAP_LOAD(kk);
                    const HVX_Vector v1 = W8_TAP_LOAD(kk + 1u);
                    const HVX_Vector v2 = W8_TAP_LOAD(kk + 2u);
                    const HVX_Vector v3 = W8_TAP_LOAD(kk + 3u);
                    HVX_Vector y0, y1, y2, y3, q0, q1, q2, q3, b0, b1, b2, b3;
                    W8_TAP_QUANT(v0, y0, q0, b0);
                    W8_TAP_QUANT(v1, y1, q1, b1);
                    W8_TAP_QUANT(v2, y2, q2, b2);
                    W8_TAP_QUANT(v3, y3, q3, b3);
                    const HVX_Vector w01 = Q6_V_vor_VV(b0, Q6_Vw_vasl_VwR(b1, 8));
                    const HVX_Vector w23 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(b2, 16),
                                                       Q6_Vw_vasl_VwR(b3, 24));
                    *((HVX_Vector *) (tile + p * 128u)) = Q6_V_vor_VV(w01, w23);
                    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(q0, q1),
                                                                 Q6_Vw_vadd_VwVw(q2, q3)));
                    vl1 = Q6_Vw_vadd_VwVw(vl1, Q6_Vw_vadd_VwVw(
                        Q6_Vw_vadd_VwVw(Q6_Vw_vabs_Vw(q0), Q6_Vw_vabs_Vw(q1)),
                        Q6_Vw_vadd_VwVw(Q6_Vw_vabs_Vw(q2), Q6_Vw_vabs_Vw(q3))));
                }
            } else {
                for (uint32_t p = 0; p < 8u; ++p) {
                    const uint32_t kk = kbase + p * 4u;
                    const HVX_Vector v0 = (kk < K) ? W8_TAP_LOAD(kk) : zero;
                    const HVX_Vector v1 = (kk + 1u < K) ? W8_TAP_LOAD(kk + 1u) : zero;
                    const HVX_Vector v2 = (kk + 2u < K) ? W8_TAP_LOAD(kk + 2u) : zero;
                    const HVX_Vector v3 = (kk + 3u < K) ? W8_TAP_LOAD(kk + 3u) : zero;
                    HVX_Vector y0, y1, y2, y3, q0, q1, q2, q3, b0, b1, b2, b3;
                    W8_TAP_QUANT(v0, y0, q0, b0);
                    W8_TAP_QUANT(v1, y1, q1, b1);
                    W8_TAP_QUANT(v2, y2, q2, b2);
                    W8_TAP_QUANT(v3, y3, q3, b3);
                    const HVX_Vector w01 = Q6_V_vor_VV(b0, Q6_Vw_vasl_VwR(b1, 8));
                    const HVX_Vector w23 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(b2, 16),
                                                       Q6_Vw_vasl_VwR(b3, 24));
                    *((HVX_Vector *) (tile + p * 128u)) = Q6_V_vor_VV(w01, w23);
                    vsum = Q6_Vw_vadd_VwVw(vsum, Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(q0, q1),
                                                                 Q6_Vw_vadd_VwVw(q2, q3)));
                    vl1 = Q6_Vw_vadd_VwVw(vl1, Q6_Vw_vadd_VwVw(
                        Q6_Vw_vadd_VwVw(Q6_Vw_vabs_Vw(q0), Q6_Vw_vabs_Vw(q1)),
                        Q6_Vw_vadd_VwVw(Q6_Vw_vabs_Vw(q2), Q6_Vw_vabs_Vw(q3))));
                }
            }
        }
        hmx_w8a8_emit_scales_and_bias(vscale, 1.0f, vsum, vl1,
                                      wt_scales + (size_t) g * 32u, bias_out);
        HVX_Vector *dst_bias = (HVX_Vector *) (wt_bias + (size_t) g * 512u);
        for (int i = 0; i < 4; ++i) dst_bias[i] = bias_out[i];
    }
#undef W8_TAP_QUANT
#undef W8_TAP_LOAD
    asm volatile("syncht" ::: "memory");
}

float openhex_w8a8_amax_f32(const float *x, size_t n) {
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector vm0 = zero, vm1 = zero;
    size_t i = 0;
    for (; i + 64u <= n; i += 64u) {
        const HVX_Vector a = hvx_vmemu(x + i);
        const HVX_Vector b = hvx_vmemu(x + i + 32u);
        vm0 = Q6_Vsf_vmax_VsfVsf(vm0, hvx_vec_abs_f32(a));
        vm1 = Q6_Vsf_vmax_VsfVsf(vm1, hvx_vec_abs_f32(b));
    }
    for (; i + 32u <= n; i += 32u) {
        vm0 = Q6_Vsf_vmax_VsfVsf(vm0, hvx_vec_abs_f32(hvx_vmemu(x + i)));
    }
    const HVX_Vector vm = Q6_Vsf_vmax_VsfVsf(vm0, vm1);
    float mx = hvx_reduce_max_f32((const uint8_t *) &vm, 32);
    for (; i < n; ++i) {
        float a = x[i];
        if (a < 0.0f) a = -a;
        if (a > mx) mx = a;
    }
    return mx;
}

void openhex_w8a8_quantize_taps_k32_fixed(uint8_t *wt_tiles, float *wt_scales,
                                          uint8_t *wt_bias, const float *base,
                                          const uint32_t *tap_off, uint32_t K,
                                          uint32_t sw, float act_amax) {
    const uint32_t n_kt = w8a8_ceil_div(K, 32u);
    const uint32_t n_groups = w8a8_ceil_div(n_kt, 64u);
    const HVX_Vector vone = Q6_V_vsplat_R(1);
    const HVX_Vector v255 = Q6_V_vsplat_R(255);
    const HVX_Vector v128 = Q6_V_vsplat_R(128);
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector bias_out[4] __attribute__((aligned(128)));
    const bool nz = act_amax > 1e-30f;
    const float sc = nz ? (act_amax / 127.0f) : 0.0f;
    const float invf = nz ? (127.0f / act_amax) : 0.0f;
    const HVX_Vector vscale = hvx_vec_splat_f32(sc);
    const HVX_Vector vinv = hvx_vec_splat_f32(invf);
#define W8_TAP_LOAD(kk) w8a8_load_tap_vec(base, tap_off, (kk), K, sw, zero)
#define W8_TAP_QUANT(vv, yy, qq, bb) do { \
        (yy) = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf((vv), vinv)); \
        (yy) = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw((yy), vone), v255); \
        (qq) = Q6_Vw_vsub_VwVw((yy), v128); \
        (bb) = Q6_V_vxor_VV((yy), v128); \
    } while (0)
    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t kt_start = g * 64u;
        uint32_t kt_count = n_kt - kt_start;
        if (kt_count > 64u) kt_count = 64u;
        HVX_Vector vsum = zero, vl1 = zero;
        for (uint32_t kt = 0; kt < kt_count; ++kt) {
            const uint32_t global_kt = kt_start + kt;
            const uint32_t kbase = global_kt * 32u;
            uint8_t *tile = wt_tiles + (size_t) global_kt * 1024u;
            for (uint32_t p = 0; p < 8u; ++p) {
                const uint32_t kk = kbase + p * 4u;
                const HVX_Vector v0 = W8_TAP_LOAD(kk);
                const HVX_Vector v1 = (kk + 1u < K) ? W8_TAP_LOAD(kk + 1u) : zero;
                const HVX_Vector v2 = (kk + 2u < K) ? W8_TAP_LOAD(kk + 2u) : zero;
                const HVX_Vector v3 = (kk + 3u < K) ? W8_TAP_LOAD(kk + 3u) : zero;
                HVX_Vector y0, y1, y2, y3, q0, q1, q2, q3, b0, b1, b2, b3;
                W8_TAP_QUANT(v0, y0, q0, b0);
                W8_TAP_QUANT(v1, y1, q1, b1);
                W8_TAP_QUANT(v2, y2, q2, b2);
                W8_TAP_QUANT(v3, y3, q3, b3);
                const HVX_Vector w01 = Q6_V_vor_VV(b0, Q6_Vw_vasl_VwR(b1, 8));
                const HVX_Vector w23 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(b2, 16),
                                                   Q6_Vw_vasl_VwR(b3, 24));
                *((HVX_Vector *) (tile + p * 128u)) = Q6_V_vor_VV(w01, w23);
                vsum = Q6_Vw_vadd_VwVw(vsum, Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(q0, q1),
                                                             Q6_Vw_vadd_VwVw(q2, q3)));
                vl1 = Q6_Vw_vadd_VwVw(vl1, Q6_Vw_vadd_VwVw(
                    Q6_Vw_vadd_VwVw(Q6_Vw_vabs_Vw(q0), Q6_Vw_vabs_Vw(q1)),
                    Q6_Vw_vadd_VwVw(Q6_Vw_vabs_Vw(q2), Q6_Vw_vabs_Vw(q3))));
            }
        }
        hmx_w8a8_emit_scales_and_bias(vscale, 1.0f, vsum, vl1,
                                      wt_scales + (size_t) g * 32u, bias_out);
        HVX_Vector *dst_bias = (HVX_Vector *) (wt_bias + (size_t) g * 512u);
        for (int i = 0; i < 4; ++i) dst_bias[i] = bias_out[i];
    }
#undef W8_TAP_QUANT
#undef W8_TAP_LOAD
    asm volatile("syncht" ::: "memory");
}

void openhex_w8a8_gemm_core(uint8_t *out_tiles, const uint8_t *act_tiles,
                            const float *act_scales, const uint8_t *wt_tiles,
                            const float *wt_scales, const uint8_t *wt_bias,
                            uint32_t M, uint32_t N, uint32_t K) {
    (void) act_scales; (void) wt_scales;
    const uint32_t mc_pad = w8a8_align_up(M, 64u);
    const uint32_t n_rt = mc_pad / 64u;
    const uint32_t n_ct = w8a8_ceil_div(N, 32u);
    const uint32_t n_kt = w8a8_ceil_div(K, 32u);
    const uint32_t n_groups = w8a8_ceil_div(n_kt, HTP_MM_HMX_W8A8_KGROUP_TILES);
    core_dot_chunk_w8a8_sm(out_tiles, act_tiles, wt_tiles, wt_bias, n_rt, n_ct, n_kt, n_groups);
    asm volatile("syncht" ::: "memory");
}

void openhex_w8a8_decode_out(float *out, uint32_t dst_ld, uint32_t dst_col_off,
                             const uint8_t *out_tiles, uint32_t out_tile_col_tiles,
                             const float *act_scales, const float *wt_scales,
                             uint32_t M, uint32_t N_chunk, uint32_t K,
                             const float *row_bias, const float *row_scale,
                             const float *col_bias,
                             float clamp_lo, float clamp_hi) {
    const bool do_clamp = clamp_lo < clamp_hi;
    const HVX_Vector v_lo = hvx_vec_splat_f32(clamp_lo);
    const HVX_Vector v_hi = hvx_vec_splat_f32(clamp_hi);
    const uint32_t mc_pad = w8a8_align_up(M, 64u);
    const uint32_t n_kt = w8a8_ceil_div(K, 32u);
    const uint32_t n_groups = w8a8_ceil_div(n_kt, HTP_MM_HMX_W8A8_KGROUP_TILES);
    const size_t row_tile_stride = (size_t) out_tile_col_tiles * 2u * 2048u;
    const size_t group_stride = (size_t) (mc_pad / 64u) * row_tile_stride;
    const uint32_t n_blocks = w8a8_ceil_div(N_chunk, 32u);
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    uint32_t da_buf[16][32] __attribute__((aligned(128)));

    for (uint32_t r = 0; r < mc_pad; r += 4u) {
        if (r >= M) break;
        uint32_t (*da_ptr)[32] = stage_act_scales_to_l1d(da_buf, act_scales + (size_t) (r >> 5) * 32u,
                                                         mc_pad, n_groups);
        const uint32_t lane = r & 31u;
        const uint32_t rg = (r & 63u) >> 2;
        const uint32_t r0 = r >> 6;
        const uint8_t *tile_base = out_tiles + (size_t) r0 * row_tile_stride + (size_t) rg * 128u;
        const bool full_quad = (r + 3u < M);
        for (uint32_t cb = 0; cb < n_blocks; ++cb) {
            const uint32_t c = cb * 32u;
            HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();
            w8a8_sm_eval_tile_quad_ng_none(tile_base, wt_scales, group_stride, n_groups,
                                           &da_ptr[0][lane], sign_80, NULL, c, 0, M, r,
                                           full_quad, &v0, &v1, &v2, &v3);
            const uint32_t ncols = (N_chunk - c < 32u) ? (N_chunk - c) : 32u;
            const uint32_t gcol = dst_col_off + c;
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t row = r + i;
                if (row >= M) break;
                HVX_Vector v = (i == 0) ? v0 : (i == 1) ? v1 : (i == 2) ? v2 : v3;
                if (row_scale) v = hvx_vec_mul_f32_f32(v, hvx_vec_splat_f32(row_scale[row]));
                if (row_bias) v = hvx_vec_add_f32_f32(v, hvx_vec_splat_f32(row_bias[row]));
                if (col_bias) {
                    if (ncols == 32u) {
                        v = hvx_vec_add_f32_f32(v, hvx_vmemu(col_bias + gcol));
                    } else {
                        float __attribute__((aligned(128))) tmp[32];
                        *(HVX_Vector *) tmp = v;
                        for (uint32_t j = 0; j < ncols; ++j) tmp[j] += col_bias[gcol + j];
                        v = *(const HVX_Vector *) tmp;
                    }
                }
                if (do_clamp) v = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, v));
                hvx_vec_store_u(out + (size_t) row * dst_ld + gcol, ncols * 4u, v);
            }
        }
    }
}
