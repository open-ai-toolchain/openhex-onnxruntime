// HMX FP16 32x32 tile GEMM core + weight repack.
// Extracted from llama.cpp ggml-hexagon/htp (hmx-mm-f16-kernels.h / hmx-utils.h), MIT license.
// Single-threaded: HMX engine is shared, so callers must serialize (our DSP is single-threaded).

#include <stddef.h>
#include <stdint.h>

#include "hmx_f16_core.h"
#include "hvx-utils.h"
#include "hmx-utils.h"
#include "hex-fastdiv.h"

// ---------------------------------------------------------------------------
// Weight repack: fp32 [N][K] row-major (N rows x K cols) -> fp16 HMX 32x32 tiles.
// Requires N and K multiples of 32, and `w`/`tiles` 128-byte aligned.
// Output layout matches core_dot_chunk_fp16: n_col_tiles = N/32, n_dot_tiles = K/32.
// ---------------------------------------------------------------------------
void openhex_hmx_pack_f32_weight_to_fp16_tiles(__fp16 *tiles, const float *w,
                                               uint32_t N, uint32_t K) {
    const uint32_t n_k_tiles = K / 32;
    const uint32_t n_col_tiles = N / 32;
    if (n_k_tiles == 0 || n_col_tiles == 0) return;

    const HVX_Vector v_scat_base = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector v_scat_step = Q6_V_vsplat_R(4);
    const HVX_VectorPred q_mask64 = Q6_Q_vsetq_R(64);

    const size_t row_stride = (size_t) K * sizeof(float);
    uint32_t t = 0;
    for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
        for (uint32_t kt = 0; kt < n_k_tiles; ++kt, ++t) {
            __fp16 *tile_base = tiles + (size_t) t * HMX_FP16_TILE_N_ELMS;
            const uint32_t byte_off = kt * 32 * sizeof(float);
            HVX_Vector v_off = v_scat_base;
            for (uint32_t r = 0; r < HMX_FP16_TILE_N_ROWS; r += 2) {
                const uint32_t row0 = ct * HMX_FP16_TILE_N_COLS + r;
                const uint32_t row1 = row0 + 1;
                const uint8_t *r0 = (const uint8_t *) w + (size_t) row0 * row_stride;
                const uint8_t *r1 = (const uint8_t *) w + (size_t) row1 * row_stride;
                const HVX_Vector v0_f32 = (row0 < N) ? hvx_vmem((const float *) (r0 + byte_off)) : Q6_V_vzero();
                const HVX_Vector v1_f32 = (row1 < N) ? hvx_vmem((const float *) (r1 + byte_off)) : Q6_V_vzero();
                const HVX_Vector v_out = hvx_vec_f32_to_f16(v0_f32, v1_f32);
                Q6_vscatter_QRMVwV(q_mask64, (size_t) tile_base, HMX_FP16_TILE_SIZE - 1, v_off, v_out);
                v_off = Q6_Vw_vadd_VwVw(v_off, v_scat_step);
                const HVX_Vector v_out_hi = Q6_V_vror_VR(v_out, 64);
                Q6_vscatter_QRMVwV(q_mask64, (size_t) tile_base, HMX_FP16_TILE_SIZE - 1, v_off, v_out_hi);
                v_off = Q6_Vw_vadd_VwVw(v_off, v_scat_step);
            }
        }
    }
    hvx_gather_sync(tiles);
}

// ---------------------------------------------------------------------------
// HMX FP16 32x32 tile GEMM core (activation [M][K] tiles, weight [K][N] tiles).
//   output[M][N] += activation[M][K] x weight[K][N]
// scales = 256-byte aligned bias/scale area (see openhex_hmx_init_scales).
// n_row_tiles = M/32, n_col_tiles = N/32, n_dot_tiles = K/32.
// ---------------------------------------------------------------------------
void openhex_hmx_gemm_fp16(__fp16 *restrict output, const __fp16 *restrict activation,
                           const __fp16 *restrict weight, const __fp16 *restrict scales,
                           uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
    if (n_dot_tiles == 0 || n_row_tiles == 0 || n_col_tiles == 0) return;

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) scales));

    const size_t dot_stride = (size_t) n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    for (uint32_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 *row_base = activation + (size_t) r * dot_stride;
        const __fp16 *col_base = weight;
        __fp16 *out_tile = output + (size_t) r * n_col_tiles * HMX_FP16_TILE_N_ELMS;
        for (uint32_t c = 0; c < n_col_tiles; ++c) {
            asm volatile(HMX_CLRACC_F16());
            const uint32_t n_loops = n_dot_tiles / 32;
            const uint32_t rem = n_dot_tiles % 32;
            const __fp16 *row_tiles = row_base;
            const __fp16 *col_tiles = col_base;
            for (uint32_t l = 0; l < n_loops; ++l) {
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") :: "r"(65535), "r"(row_tiles), "r"(col_tiles));
                row_tiles += 32 * HMX_FP16_TILE_N_ELMS;
                col_tiles += 32 * HMX_FP16_TILE_N_ELMS;
            }
            if (rem > 0) {
                const uint32_t range = 2048u * rem - 1;
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") :: "r"(range), "r"(row_tiles), "r"(col_tiles));
            }
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") :: "r"(out_tile), "r"(0) : "memory");
            col_base += dot_stride;
            out_tile += HMX_FP16_TILE_N_ELMS;
        }
    }
}

// ---------------------------------------------------------------------------
// Column scales (bias): write 32 fp16 values replicated into the 256-byte area
// that HMX_SET_BIAS consumes. `scales` must be 256-byte aligned (256 bytes).
// ---------------------------------------------------------------------------
void openhex_hmx_init_scales(__fp16 *scales, const __fp16 *bias, uint32_t n) {
    // hmx_init_column_scales writes one scale vector + one zero vector (256 bytes).
    // Build the scale vector from bias (first 32 lanes valid, pad with 0).
    HVX_VectorAlias v;
    for (int i = 0; i < 32; ++i) v.fp16[i] = (i < (int) n) ? bias[i] : (__fp16) 0.0f;
    hmx_init_column_scales(scales, v.v);
}

// ---------------------------------------------------------------------------
// Activation tiling: fp32 [M][K] row-major -> fp16 32x32 tiles (row-major within
// each tile). Requires M and K multiples of 32.
//   tiles[(r0/32)*(K/32) + (c0/32)][rr*32 + cc] = fp16(a[(r0+rr)*K + (c0+cc)])
// ---------------------------------------------------------------------------
void openhex_hmx_pack_f32_act_to_fp16_tiles(__fp16 *tiles, const float *a,
                                            uint32_t M, uint32_t K) {
    const uint32_t n_col_tiles = K / 32;
    for (uint32_t r0 = 0; r0 < M; r0 += 32) {
        for (uint32_t c0 = 0; c0 < K; c0 += 32) {
            __fp16 *tile = tiles + ((size_t)(r0 / 32) * n_col_tiles + (c0 / 32)) * HMX_FP16_TILE_N_ELMS;
            for (uint32_t rr = 0; rr < 32; ++rr) {
                const float *src = a + (size_t)(r0 + rr) * K + c0;
                __fp16 *dst = tile + (size_t) rr * 32;
                for (uint32_t cc = 0; cc < 32; ++cc) dst[cc] = (__fp16) src[cc];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Output un-tiling: fp16 32x32 tiles -> fp32 [M][N] row-major. M, N multiples of 32.
// ---------------------------------------------------------------------------
void openhex_hmx_unpack_f16_out_to_f32(float *out, const __fp16 *tiles,
                                       uint32_t M, uint32_t N) {
    const uint32_t n_col_tiles = N / 32;
    for (uint32_t r0 = 0; r0 < M; r0 += 32) {
        for (uint32_t c0 = 0; c0 < N; c0 += 32) {
            const __fp16 *tile = tiles + ((size_t)(r0 / 32) * n_col_tiles + (c0 / 32)) * HMX_FP16_TILE_N_ELMS;
            for (uint32_t rr = 0; rr < 32; ++rr) {
                float *dst = out + (size_t)(r0 + rr) * N + c0;
                const __fp16 *src = tile + (size_t) rr * 32;
                for (uint32_t cc = 0; cc < 32; ++cc) dst[cc] = (float) src[cc];
            }
        }
    }
}
