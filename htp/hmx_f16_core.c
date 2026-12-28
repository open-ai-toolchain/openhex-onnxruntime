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
// Activation tiling: fp32 [M][K] row-major -> fp16 HMX 32x32 tiles.
// HMX tile format (matches llama transfer_activation_row_pair_fp32_to_f16):
// element (row, col) of a tile lives at (row/2)*64 + col*2 + (row%2), i.e.
// each 128-byte vector holds two adjacent rows interleaved per column.
// Requires M, K multiples of 32 and 128B-aligned pointers.
// ---------------------------------------------------------------------------
void openhex_hmx_pack_f32_act_to_fp16_tiles(__fp16 *tiles, const float *a,
                                            uint32_t M, uint32_t K) {
    const uint32_t n_k_tiles = K / 32;
    for (uint32_t r = 0; r < M; r += 2) {
        const uint32_t r0 = r / 32;
        const uint32_t r1 = r % 32;
        for (uint32_t c = 0; c < K; c += 32) {
            HVX_Vector v0 = hvx_vmem(a + (size_t) r * K + c);
            HVX_Vector v1 = hvx_vmem(a + (size_t) (r + 1) * K + c);
            HVX_Vector v_out = hvx_vec_f32_to_f16_shuff(v0, v1);
            __fp16 *tile = tiles + ((size_t) r0 * n_k_tiles + (c / 32)) * HMX_FP16_TILE_N_ELMS;
            ((HVX_Vector *) tile)[r1 / 2] = v_out;
        }
    }
    asm volatile("syncht" ::: "memory");
}

// ---------------------------------------------------------------------------
// Output un-tiling: fp16 HMX 32x32 tiles -> fp32 [M][N] row-major.
// Inverse of the tile format above (same as llama output transfer): each
// 128-byte tile vector converts to one even row (lo) and one odd row (hi).
// M, N multiples of 32; pointers 128B aligned.
// ---------------------------------------------------------------------------
void openhex_hmx_unpack_f16_out_to_f32(float *out, const __fp16 *tiles,
                                       uint32_t M, uint32_t N) {
    const uint32_t n_col_tiles = N / 32;
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    for (uint32_t r = 0; r < M; r += 2) {
        const uint32_t r0 = r / 32;
        const uint32_t r1 = (r % 32) / 2;
        for (uint32_t c = 0; c < N; c += 32) {
            const __fp16 *tile = tiles + ((size_t) r0 * n_col_tiles + (c / 32)) * HMX_FP16_TILE_N_ELMS;
            HVX_Vector v = ((const HVX_Vector *) tile)[r1];
            HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(v, one);
            HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
            HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
            hvx_vmem_store_nt(out + (size_t) r * N + c, o0);
            hvx_vmem_store_nt(out + (size_t) (r + 1) * N + c, o1);
        }
    }
}
