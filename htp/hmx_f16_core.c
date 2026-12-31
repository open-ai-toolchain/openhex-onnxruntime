// HMX FP16 32x32 tile GEMM core + weight repack.
// Extracted from llama.cpp ggml-hexagon/htp (hmx-mm-f16-kernels.h / hmx-utils.h), MIT license.
// Single-threaded: HMX engine is shared, so callers must serialize (our DSP is single-threaded).

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "hmx_f16_core.h"
#include "hvx-utils.h"
#include "hmx-utils.h"
#include "hex-fastdiv.h"

#define HMX_TILE_ELMS 1024u
#define HMX_TILE_BYTES 2048u

// ---------------------------------------------------------------------------
// Weight repack: fp32 [N][K] row-major (N rows x K cols) -> fp16 HMX 32x32 tiles.
// N and K are zero-padded up to multiples of 32. Tile layout (verified on v73):
//   tiles ordered [n_col_tile][n_k_tile], each 2048 B = 1024 fp16.
//   inside a tile: 16 k-pair blocks (p=0..15) of 128 B, block p = 32 words
//   (n=0..31); word n holds fp16 (W[n][2p], W[n][2p+1]).
// ---------------------------------------------------------------------------
void openhex_hmx_pack_f32_weight_to_fp16_tiles(__fp16 *tiles, const float *w,
                                               uint32_t N, uint32_t K) {
    const uint32_t n_k_tiles = (K + 31u) / 32u;
    const uint32_t n_col_tiles = (N + 31u) / 32u;
    if (n_k_tiles == 0 || n_col_tiles == 0) return;

    if ((N & 31u) == 0 && (K & 31u) == 0) {
        const HVX_Vector v_scat_base = hvx_vmem(hmx_transpose_scatter_offsets);
        const HVX_Vector v_scat_step = Q6_V_vsplat_R(4);
        const HVX_VectorPred q_mask64 = Q6_Q_vsetq_R(64);

        const size_t row_stride = (size_t) K * sizeof(float);
        uint32_t t = 0;
        for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
            for (uint32_t kt = 0; kt < n_k_tiles; ++kt, ++t) {
                __fp16 *tile_base = tiles + (size_t) t * HMX_TILE_ELMS;
                const uint32_t byte_off = kt * 32 * sizeof(float);
                HVX_Vector v_off = v_scat_base;
                for (uint32_t r = 0; r < 32; r += 2) {
                    const uint32_t row0 = ct * 32 + r;
                    const uint32_t row1 = row0 + 1;
                    const uint8_t *r0 = (const uint8_t *) w + (size_t) row0 * row_stride;
                    const uint8_t *r1 = (const uint8_t *) w + (size_t) row1 * row_stride;
                    const HVX_Vector v0_f32 = (row0 < N) ? hvx_vmemu((const float *) (r0 + byte_off)) : Q6_V_vzero();
                    const HVX_Vector v1_f32 = (row1 < N) ? hvx_vmemu((const float *) (r1 + byte_off)) : Q6_V_vzero();
                    const HVX_Vector v_out = hvx_vec_f32_to_f16(v0_f32, v1_f32);
                    Q6_vscatter_QRMVwV(q_mask64, (size_t) tile_base, HMX_TILE_BYTES - 1, v_off, v_out);
                    v_off = Q6_Vw_vadd_VwVw(v_off, v_scat_step);
                    const HVX_Vector v_out_hi = Q6_V_vror_VR(v_out, 64);
                    Q6_vscatter_QRMVwV(q_mask64, (size_t) tile_base, HMX_TILE_BYTES - 1, v_off, v_out_hi);
                    v_off = Q6_Vw_vadd_VwVw(v_off, v_scat_step);
                }
            }
        }
        hvx_gather_sync(tiles);
        return;
    }

    // Generic padded path (used for prepacking weights with non-multiple shapes).
    for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
        for (uint32_t kt = 0; kt < n_k_tiles; ++kt) {
            __fp16 *tile = tiles + ((size_t) ct * n_k_tiles + kt) * HMX_TILE_ELMS;
            for (uint32_t p = 0; p < 16; ++p) {
                const uint32_t k0 = kt * 32 + 2 * p;
                const uint32_t k1 = k0 + 1;
                for (uint32_t n = 0; n < 32; ++n) {
                    const uint32_t row = ct * 32 + n;
                    float v0 = 0.0f, v1 = 0.0f;
                    if (row < N) {
                        if (k0 < K) v0 = w[(size_t) row * K + k0];
                        if (k1 < K) v1 = w[(size_t) row * K + k1];
                    }
                    tile[p * 64 + 2 * n + 0] = (__fp16) v0;
                    tile[p * 64 + 2 * n + 1] = (__fp16) v1;
                }
            }
        }
    }
    asm volatile("syncht" ::: "memory");
}

void openhex_hmx_pack_f32_weight_transposed_to_fp16_tiles(__fp16 *tiles, const float *w,
                                                           uint32_t N, uint32_t K) {
    const uint32_t n_k_tiles = (K + 31u) / 32u;
    const uint32_t n_col_tiles = (N + 31u) / 32u;
    if (n_k_tiles == 0 || n_col_tiles == 0) return;
    // Source w is [K][N] row-major; HMX tile expects [N][K].
    for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
        for (uint32_t kt = 0; kt < n_k_tiles; ++kt) {
            __fp16 *tile = tiles + ((size_t) ct * n_k_tiles + kt) * HMX_TILE_ELMS;
            for (uint32_t p = 0; p < 16; ++p) {
                const uint32_t k0 = kt * 32 + 2 * p;
                const uint32_t k1 = k0 + 1;
                for (uint32_t n = 0; n < 32; ++n) {
                    const uint32_t col = ct * 32 + n;
                    float v0 = 0.0f, v1 = 0.0f;
                    if (col < N) {
                        if (k0 < K) v0 = w[(size_t) k0 * N + col];
                        if (k1 < K) v1 = w[(size_t) k1 * N + col];
                    }
                    tile[p * 64 + 2 * n + 0] = (__fp16) v0;
                    tile[p * 64 + 2 * n + 1] = (__fp16) v1;
                }
            }
        }
    }
    asm volatile("syncht" ::: "memory");
}

// ---------------------------------------------------------------------------
// HMX FP16 32x32 tile GEMM core (activation [M][K] tiles, weight [K][N] tiles).
//   output[M][N] += activation[M][K] x weight[K][N]
// scales = 256-byte aligned bias/scale area (see openhex_hmx_init_scales).
// n_row_tiles = ceil(M/32), n_col_tiles = ceil(N/32), n_dot_tiles = ceil(K/32).
// ---------------------------------------------------------------------------
void openhex_hmx_gemm_fp16(__fp16 *restrict output, const __fp16 *restrict activation,
                           const __fp16 *restrict weight, const __fp16 *restrict scales,
                           uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
    if (n_dot_tiles == 0 || n_row_tiles == 0 || n_col_tiles == 0) return;

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) scales));

    const size_t dot_stride = (size_t) n_dot_tiles * HMX_TILE_ELMS;
    for (uint32_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 *row_base = activation + (size_t) r * dot_stride;
        const __fp16 *col_base = weight;
        __fp16 *out_tile = output + (size_t) r * n_col_tiles * HMX_TILE_ELMS;
        for (uint32_t c = 0; c < n_col_tiles; ++c) {
            asm volatile(HMX_CLRACC_F16());
            const uint32_t n_loops = n_dot_tiles / 32;
            const uint32_t rem = n_dot_tiles % 32;
            const __fp16 *row_tiles = row_base;
            const __fp16 *col_tiles = col_base;
            for (uint32_t l = 0; l < n_loops; ++l) {
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") :: "r"(65535), "r"(row_tiles), "r"(col_tiles));
                row_tiles += 32 * HMX_TILE_ELMS;
                col_tiles += 32 * HMX_TILE_ELMS;
            }
            if (rem > 0) {
                const uint32_t range = 2048u * rem - 1;
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") :: "r"(range), "r"(row_tiles), "r"(col_tiles));
            }
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") :: "r"(out_tile), "r"(0) : "memory");
            col_base += dot_stride;
            out_tile += HMX_TILE_ELMS;
        }
    }
    // Drain HMX VTCM stores before the caller reads them with scalar/HVX loads.
    asm volatile("syncht" ::: "memory");
}

// ---------------------------------------------------------------------------
// HMX FP16 conversion bias/scale register block (256 bytes per bank).
// On v73 the block is 32 columns x 8 bytes: the first 128 bytes hold one
// 32-bit word per output column with fp16 scale in the low half and fp16
// (post-scale) bias in the high half, i.e. (scale, bias) interleaved pairs;
// the second 128 bytes are zero for the FP16 conversion path.
// Output column j = scale_j * acc_j + bias_j.
// ---------------------------------------------------------------------------
void openhex_hmx_init_identity_scales(__fp16 *scales) {
    // 32-bit splat: low fp16 = 1.0 (scale), high fp16 = 0.0 (bias).
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
}

void openhex_hmx_init_scales(__fp16 *scales, const __fp16 *bias, uint32_t n) {
    volatile HVX_Vector *pv = (volatile HVX_Vector *) scales;
    uint16_t *bits = (uint16_t *) scales;
    for (uint32_t j = 0; j < 32; ++j) {
        uint16_t b = 0;
        if (j < n) memcpy(&b, &bias[j], sizeof(b));
        bits[2 * j + 0] = 0x3c00u;  // scale 1.0
        bits[2 * j + 1] = b;        // bias
    }
    pv[1] = Q6_V_vzero();
}

// ---------------------------------------------------------------------------
// Activation tiling: fp32 [M][K] row-major -> fp16 HMX 32x32 activation tiles.
// M, K zero-padded to multiples of 32. Layout per tile (row-tile rt, k-tile kt):
//   16 row-pair vectors of 128 B; vector i holds 64 fp16 lanes:
//   lane 2j = a[rt*32+2i][kt*32+j], lane 2j+1 = a[rt*32+2i+1][kt*32+j].
// ---------------------------------------------------------------------------
void openhex_hmx_pack_f32_act_to_fp16_tiles(__fp16 *tiles, const float *a,
                                            uint32_t M, uint32_t K) {
    const uint32_t n_kt = (K + 31u) / 32u;
    const uint32_t n_rt = (M + 31u) / 32u;
    if (n_kt == 0 || n_rt == 0) return;

    if ((M & 31u) == 0 && (K & 31u) == 0) {
        for (uint32_t r = 0; r < M; r += 2) {
            const uint32_t r0 = r / 32;
            const uint32_t r1 = r % 32;
            for (uint32_t c = 0; c < K; c += 32) {
                HVX_Vector v0 = hvx_vmemu(a + (size_t) r * K + c);
                HVX_Vector v1 = hvx_vmemu(a + (size_t) (r + 1) * K + c);
                HVX_Vector v_out = hvx_vec_f32_to_f16_shuff(v0, v1);
                __fp16 *tile = tiles + ((size_t) r0 * n_kt + (c / 32)) * HMX_TILE_ELMS;
                ((HVX_Vector *) tile)[r1 / 2] = v_out;
            }
        }
        asm volatile("syncht" ::: "memory");
        return;
    }

    const uint32_t M32 = n_rt * 32;
    for (uint32_t r = 0; r < M32; r += 2) {
        const uint32_t rt = r / 32;
        const uint32_t pair = (r % 32) / 2;
        const uint32_t row0 = r;
        const uint32_t row1 = r + 1;
        for (uint32_t kt = 0; kt < n_kt; ++kt) {
            __fp16 *tile = tiles + ((size_t) rt * n_kt + kt) * HMX_TILE_ELMS;
            __fp16 *vec = tile + pair * 64;
            for (uint32_t j = 0; j < 32; ++j) {
                const uint32_t k = kt * 32 + j;
                float v0 = (row0 < M && k < K) ? a[(size_t) row0 * K + k] : 0.0f;
                float v1 = (row1 < M && k < K) ? a[(size_t) row1 * K + k] : 0.0f;
                vec[2 * j + 0] = (__fp16) v0;
                vec[2 * j + 1] = (__fp16) v1;
            }
        }
    }
    asm volatile("syncht" ::: "memory");
}

// ---------------------------------------------------------------------------
// Output un-tiling: fp16 HMX 32x32 tiles -> fp32 [M][N].
// Legacy exact-multiple variant (M, N multiples of 32, aligned pointers).
// ---------------------------------------------------------------------------
void openhex_hmx_unpack_f16_out_to_f32(float *out, const __fp16 *tiles,
                                       uint32_t M, uint32_t N) {
    const uint32_t n_col_tiles = N / 32;
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    for (uint32_t r = 0; r < M; r += 2) {
        const uint32_t r0 = r / 32;
        const uint32_t r1 = (r % 32) / 2;
        for (uint32_t c = 0; c < N; c += 32) {
            const __fp16 *tile = tiles + ((size_t) r0 * n_col_tiles + (c / 32)) * HMX_TILE_ELMS;
            HVX_Vector v = ((const HVX_Vector *) tile)[r1];
            HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(v, one);
            HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
            HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
            hvx_vmem_store_nt(out + (size_t) r * N + c, o0);
            hvx_vmem_store_nt(out + (size_t) (r + 1) * N + c, o1);
        }
    }
}

static inline void store_row_f32(float *dst, HVX_Vector v, uint32_t n) {
    if (n >= 32) {
        hvx_vmemu(dst) = v;
    } else {
        hvx_vec_store_u(dst, n * 4u, v);
    }
}

// ---------------------------------------------------------------------------
// Generic output un-tiling for row-major [M_valid][N_valid] with dst row stride
// dst_ld and column block size N_padded (multiple of 32). tiles layout:
// [row_tile][col_tile][1024 fp16], 16 row-pair vectors per tile.
// Optional per-row bias (Conv: per output channel) or per-column bias (Gemm).
// ---------------------------------------------------------------------------
void openhex_hmx_unpack_tiles_f32_sub(float *out, const __fp16 *tiles,
                                      uint32_t M_valid, uint32_t N_valid, uint32_t N_padded_row,
                                      uint32_t dst_ld, uint32_t col_offset,
                                      uint32_t tile_col_start, uint32_t tile_col_stride,
                                      const float *row_bias, const float *row_scale,
                                      const float *col_bias,
                                      float clamp_lo, float clamp_hi) {
    const bool do_clamp = clamp_lo < clamp_hi;
    const HVX_Vector v_lo = hvx_vec_splat_f32(clamp_lo);
    const HVX_Vector v_hi = hvx_vec_splat_f32(clamp_hi);
    if (M_valid == 0 || N_valid == 0) return;
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector zero = Q6_V_vzero();

    uint32_t r = 0;
    while (r < M_valid) {
        const uint32_t rt = r / 32;
        const uint32_t rpair = (r % 32) / 2;
        if (r + 4 <= M_valid && (r % 32) <= 28) {
            const uint32_t row0 = r, row1 = r + 1, row2 = r + 2, row3 = r + 3;
            const HVX_Vector vrb0 = row_bias ? hvx_vec_splat_f32(row_bias[row0]) : zero;
            const HVX_Vector vrb1 = row_bias ? hvx_vec_splat_f32(row_bias[row1]) : zero;
            const HVX_Vector vrb2 = row_bias ? hvx_vec_splat_f32(row_bias[row2]) : zero;
            const HVX_Vector vrb3 = row_bias ? hvx_vec_splat_f32(row_bias[row3]) : zero;
            const HVX_Vector vrs0 = row_scale ? hvx_vec_splat_f32(row_scale[row0]) : zero;
            const HVX_Vector vrs1 = row_scale ? hvx_vec_splat_f32(row_scale[row1]) : zero;
            const HVX_Vector vrs2 = row_scale ? hvx_vec_splat_f32(row_scale[row2]) : zero;
            const HVX_Vector vrs3 = row_scale ? hvx_vec_splat_f32(row_scale[row3]) : zero;
            const __fp16 *tile = tiles +
                ((size_t) rt * tile_col_stride + tile_col_start) * HMX_TILE_ELMS;
            const uint32_t nct = (N_valid + 31u) / 32u;
            for (uint32_t ct = 0; ct < nct; ++ct, tile += HMX_TILE_ELMS) {
                const uint32_t c = ct * 32u;
                const HVX_Vector v0 = ((const HVX_Vector *) tile)[rpair];
                const HVX_Vector v1 = ((const HVX_Vector *) tile)[rpair + 1];
                const HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(v0, one);
                const HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(v1, one);
                HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp0));
                HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp0));
                HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp1));
                HVX_Vector o3 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp1));
                if (row_scale) {
                    o0 = hvx_vec_mul_f32_f32(o0, vrs0);
                    o1 = hvx_vec_mul_f32_f32(o1, vrs1);
                    o2 = hvx_vec_mul_f32_f32(o2, vrs2);
                    o3 = hvx_vec_mul_f32_f32(o3, vrs3);
                }
                if (row_bias) {
                    o0 = hvx_vec_add_f32_f32(o0, vrb0);
                    o1 = hvx_vec_add_f32_f32(o1, vrb1);
                    o2 = hvx_vec_add_f32_f32(o2, vrb2);
                    o3 = hvx_vec_add_f32_f32(o3, vrb3);
                }
                const uint32_t n = (N_valid - c < 32) ? (N_valid - c) : 32;
                const uint32_t gcol = col_offset + c;
                if (col_bias) {
                    if (n == 32) {
                        const HVX_Vector bv = hvx_vmemu(col_bias + gcol);
                        o0 = hvx_vec_add_f32_f32(o0, bv);
                        o1 = hvx_vec_add_f32_f32(o1, bv);
                        o2 = hvx_vec_add_f32_f32(o2, bv);
                        o3 = hvx_vec_add_f32_f32(o3, bv);
                    } else {
                        float __attribute__((aligned(128))) t0[32], t1[32], t2[32], t3[32];
                        *(HVX_Vector *) t0 = o0; *(HVX_Vector *) t1 = o1;
                        *(HVX_Vector *) t2 = o2; *(HVX_Vector *) t3 = o3;
                        for (uint32_t j = 0; j < n; ++j) {
                            const float bv = col_bias[gcol + j];
                            t0[j] += bv; t1[j] += bv; t2[j] += bv; t3[j] += bv;
                        }
                        o0 = *(const HVX_Vector *) t0; o1 = *(const HVX_Vector *) t1;
                        o2 = *(const HVX_Vector *) t2; o3 = *(const HVX_Vector *) t3;
                    }
                }
                if (do_clamp) {
                    o0 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, o0));
                    o1 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, o1));
                    o2 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, o2));
                    o3 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, o3));
                }
                store_row_f32(out + (size_t) row0 * dst_ld + gcol, o0, n);
                store_row_f32(out + (size_t) row1 * dst_ld + gcol, o1, n);
                store_row_f32(out + (size_t) row2 * dst_ld + gcol, o2, n);
                store_row_f32(out + (size_t) row3 * dst_ld + gcol, o3, n);
            }
            r += 4;
            continue;
        }
        const uint32_t row0 = r;
        const uint32_t row1 = r + 1;
        const bool has1 = row1 < M_valid;
        const HVX_Vector vrb0 = row_bias ? hvx_vec_splat_f32(row_bias[row0]) : zero;
        const HVX_Vector vrb1 = (row_bias && has1) ? hvx_vec_splat_f32(row_bias[row1]) : zero;
        const HVX_Vector vrs0 = row_scale ? hvx_vec_splat_f32(row_scale[row0]) : zero;
        const HVX_Vector vrs1 = (row_scale && has1) ? hvx_vec_splat_f32(row_scale[row1]) : zero;
        const __fp16 *tile = tiles +
            ((size_t) rt * tile_col_stride + tile_col_start) * HMX_TILE_ELMS;
        for (uint32_t c = 0; c < N_valid; c += 32u, tile += HMX_TILE_ELMS) {
            const HVX_Vector v = ((const HVX_Vector *) tile)[rpair];
            const HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(v, one);
            HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
            HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
            if (row_scale) {
                o0 = hvx_vec_mul_f32_f32(o0, vrs0);
                if (has1) o1 = hvx_vec_mul_f32_f32(o1, vrs1);
            }
            if (row_bias) {
                o0 = hvx_vec_add_f32_f32(o0, vrb0);
                if (has1) o1 = hvx_vec_add_f32_f32(o1, vrb1);
            }
            const uint32_t n = (N_valid - c < 32) ? (N_valid - c) : 32;
            const uint32_t gcol = col_offset + c;
            if (col_bias) {
                if (n == 32) {
                    HVX_Vector bv = hvx_vmemu(col_bias + gcol);
                    o0 = hvx_vec_add_f32_f32(o0, bv);
                    if (has1) o1 = hvx_vec_add_f32_f32(o1, bv);
                } else {
                    float __attribute__((aligned(128))) t0[32], t1[32];
                    *(HVX_Vector *) t0 = o0;
                    *(HVX_Vector *) t1 = o1;
                    for (uint32_t j = 0; j < n; ++j) {
                        t0[j] += col_bias[gcol + j];
                        t1[j] += col_bias[gcol + j];
                    }
                    o0 = *(HVX_Vector *) t0;
                    o1 = *(HVX_Vector *) t1;
                }
            }
            if (do_clamp) {
                o0 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, o0));
                if (has1) o1 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, o1));
            }
            store_row_f32(out + (size_t) row0 * dst_ld + gcol, o0, n);
            if (has1) store_row_f32(out + (size_t) row1 * dst_ld + gcol, o1, n);
        }
        r += 2;
    }
    asm volatile("syncht" ::: "memory");
}

void openhex_hmx_unpack_tiles_f32(float *out, const __fp16 *tiles,
                                  uint32_t M_valid, uint32_t N_valid, uint32_t N_padded,
                                  uint32_t dst_ld, uint32_t col_offset,
                                  const float *row_bias, const float *row_scale,
                                  const float *col_bias,
                                  float clamp_lo, float clamp_hi) {
    openhex_hmx_unpack_tiles_f32_sub(out, tiles, M_valid, N_valid, N_padded, dst_ld,
                                     col_offset, 0, N_padded / 32u, row_bias, row_scale,
                                     col_bias, clamp_lo, clamp_hi);
}

// Direct im2col: NCHW fp32 input -> HMX weight-tile layout [chunk_n][K_padded].
// Rows of the matrix are output spatial positions (spatial_start + n), columns
// are K = Cin*KH*KW in weight order [Cin][KH][KW]. Spatial and K are
// zero-padded to multiples of 32. Written directly (typically into VTCM).
// ---------------------------------------------------------------------------
void openhex_hmx_im2col_to_weight_tiles(__fp16 *tiles, const float *x,
                                        uint32_t Cin, uint32_t H, uint32_t W,
                                        uint32_t KH, uint32_t KW,
                                        uint32_t OH, uint32_t OW,
                                        uint32_t sh, uint32_t sw,
                                        uint32_t pad_t, uint32_t pad_l,
                                        uint32_t dh, uint32_t dw,
                                        uint32_t spatial_start, uint32_t chunk_n,
                                        uint32_t K_padded) {
    const uint32_t n_kt = K_padded / 32;
    const uint32_t total_spatial = OH * OW;
    const uint32_t K = Cin * KH * KW;
    const uint32_t n_ct = chunk_n / 32;

    // Fast path for 1x1 pointwise convs (the dominant shape in MobileNet-style
    // nets): input NCHW [Cin][HW] is directly a transposed im2col matrix, so each
    // weight-tile 128B block (32 spatial rows x a pair of input channels) is one
    // HVX load/convert/store.
    if (KH == 1 && KW == 1 && sh == 1 && sw == 1 && pad_t == 0 && pad_l == 0 &&
        dh == 1 && dw == 1) {
        const uint32_t HW = H * W;
        const HVX_Vector zero = Q6_V_vzero();
        static const int32_t lane_idx[32] __attribute__((aligned(128))) = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
        const HVX_Vector vlanes = *((const HVX_Vector *) lane_idx);
        for (uint32_t ct = 0; ct < n_ct; ++ct) {
            const uint32_t m0 = spatial_start + ct * 32;
            const bool full_m = (m0 + 32 <= total_spatial) && (m0 + 32 <= HW);
            if (full_m) {
                for (uint32_t kt = 0; kt < n_kt; ++kt) {
                    __fp16 *tile = tiles + ((size_t) ct * n_kt + kt) * HMX_TILE_ELMS;
                    const uint32_t kb = kt * 32;
                    if (kb + 32 <= Cin) {
                        const float *p0 = x + (size_t) kb * HW + m0;
                        const float *p1 = p0 + HW;
                        const size_t step = (size_t) 2 * HW;
                        __fp16 *blk = tile;
                        _Pragma("unroll(4)")
                        for (uint32_t p = 0; p < 16; ++p) {
                            const HVX_Vector v0 = hvx_vmemu(p0);
                            const HVX_Vector v1 = hvx_vmemu(p1);
                            *((HVX_Vector *) blk) = hvx_vec_f32_to_f16_shuff(v0, v1);
                            blk += 64;
                            p0 += step;
                            p1 += step;
                        }
                    } else {
                        for (uint32_t p = 0; p < 16; ++p) {
                            const uint32_t k0 = kb + 2 * p;
                            const uint32_t k1 = k0 + 1;
                            __fp16 *blk = tile + p * 64;
                            const HVX_Vector v0 = (k0 < Cin) ? hvx_vmemu(x + (size_t) k0 * HW + m0) : zero;
                            const HVX_Vector v1 = (k1 < Cin) ? hvx_vmemu(x + (size_t) k1 * HW + m0) : zero;
                            *((HVX_Vector *) blk) = hvx_vec_f32_to_f16_shuff(v0, v1);
                        }
                    }
                }
            } else {
                const uint32_t rem = (m0 < total_spatial) ? (total_spatial - m0) : 0u;
                const HVX_Vector vmask = Q6_V_vmux_QVV(
                    Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((int32_t) rem), vlanes),
                    Q6_V_vsplat_R(-1), Q6_V_vzero());
                for (uint32_t kt = 0; kt < n_kt; ++kt) {
                    __fp16 *tile = tiles + ((size_t) ct * n_kt + kt) * HMX_TILE_ELMS;
                    for (uint32_t p = 0; p < 16; ++p) {
                        const uint32_t k0 = kt * 32 + 2 * p;
                        const uint32_t k1 = k0 + 1;
                        __fp16 *blk = tile + p * 64;
                        HVX_Vector v0 = zero, v1 = zero;
                        if (k0 < Cin) {
                            if (k0 + 1u < Cin) {
                                v0 = Q6_V_vand_VV(hvx_vmemu(x + (size_t) k0 * HW + m0), vmask);
                            } else {
                                float tmp[32] __attribute__((aligned(128)));
                                for (uint32_t j = 0; j < 32; ++j)
                                    tmp[j] = (j < rem) ? x[(size_t) k0 * HW + m0 + j] : 0.0f;
                                v0 = *((const HVX_Vector *) tmp);
                            }
                        }
                        if (k1 < Cin) {
                            if (k1 + 1u < Cin) {
                                v1 = Q6_V_vand_VV(hvx_vmemu(x + (size_t) k1 * HW + m0), vmask);
                            } else {
                                float tmp[32] __attribute__((aligned(128)));
                                for (uint32_t j = 0; j < 32; ++j)
                                    tmp[j] = (j < rem) ? x[(size_t) k1 * HW + m0 + j] : 0.0f;
                                v1 = *((const HVX_Vector *) tmp);
                            }
                        }
                        *((HVX_Vector *) blk) = hvx_vec_f32_to_f16_shuff(v0, v1);
                    }
                }
            }
        }
        asm volatile("syncht" ::: "memory");
        return;
    }

    // Generic kxk/stride/pad path: build each 128B tile block on the stack
    // (cacheable) and commit it to VTCM with one 128B HVX store. Scalar VTCM
    // stores are extremely slow on v73 and were dominating small convs.
    // Decompose k into (ci, kh, kw) once per tile block (not per spatial row):
    // integer division is expensive on Hexagon.
    const uint32_t khw = KH * KW;
    __fp16 blk_buf[64] __attribute__((aligned(128)));
    for (uint32_t ct = 0; ct < n_ct; ++ct) {
        const uint32_t m_tile = spatial_start + ct * 32;
        for (uint32_t kt = 0; kt < n_kt; ++kt) {
            __fp16 *tile = tiles + ((size_t) ct * n_kt + kt) * HMX_TILE_ELMS;
            for (uint32_t p = 0; p < 16; ++p) {
                const uint32_t k[2] = {kt * 32 + 2 * p, kt * 32 + 2 * p + 1};
                bool kok[2];
                const float *xp[2] = {x, x};
                int32_t hoff[2] = {0, 0}, woff[2] = {0, 0};
                for (int q = 0; q < 2; ++q) {
                    kok[q] = k[q] < K;
                    if (kok[q]) {
                        const uint32_t ci = k[q] / khw;
                        const uint32_t rem = k[q] - ci * khw;
                        const uint32_t kh = rem / KW;
                        const uint32_t kw = rem - kh * KW;
                        xp[q] = x + (size_t) ci * H * W;
                        hoff[q] = (int32_t) (kh * dh) - (int32_t) pad_t;
                        woff[q] = (int32_t) (kw * dw) - (int32_t) pad_l;
                    }
                }
                uint32_t m = m_tile;
                uint32_t oh = (m < total_spatial) ? (m / OW) : 0;
                uint32_t ow = (m < total_spatial) ? (m - oh * OW) : 0;
                for (uint32_t j = 0; j < 32; ++j) {
                    float v[2] = {0.0f, 0.0f};
                    if (m < total_spatial) {
                        const int32_t ih0 = (int32_t) (oh * sh);
                        const int32_t iw0 = (int32_t) (ow * sw);
                        for (int q = 0; q < 2; ++q) {
                            if (kok[q]) {
                                const int32_t ih = ih0 + hoff[q];
                                const int32_t iw = iw0 + woff[q];
                                if (ih >= 0 && ih < (int32_t) H && iw >= 0 && iw < (int32_t) W) {
                                    v[q] = xp[q][(size_t) ih * W + (size_t) iw];
                                }
                            }
                        }
                        ++ow;
                        if (ow == OW) { ow = 0; ++oh; }
                    }
                    ++m;
                    blk_buf[2 * j + 0] = (__fp16) v[0];
                    blk_buf[2 * j + 1] = (__fp16) v[1];
                }
                *((HVX_Vector *) (tile + p * 64)) = *((const HVX_Vector *) blk_buf);
            }
        }
    }
    asm volatile("syncht" ::: "memory");
}
