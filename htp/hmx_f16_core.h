#ifndef OPENHEX_HMX_F16_CORE_H
#define OPENHEX_HMX_F16_CORE_H

#include <stdint.h>

// HMX FP16 32x32 tile GEMM primitives (extracted from llama.cpp ggml-hexagon/htp, MIT).

// fp32 [N][K] -> fp16 HMX weight tiles ([K][N] layout for HMX). N, K multiples of 32.
void openhex_hmx_pack_f32_weight_to_fp16_tiles(__fp16 *tiles, const float *w, uint32_t N, uint32_t K);

// fp32 [M][K] -> fp16 activation tiles (row-major 32x32 blocks). M, K multiples of 32.
void openhex_hmx_pack_f32_act_to_fp16_tiles(__fp16 *tiles, const float *a, uint32_t M, uint32_t K);

// HMX tile GEMM: out[M][N] = act[M][K] x weight[K][N] (+ bias via scales).
void openhex_hmx_gemm_fp16(__fp16 *output, const __fp16 *activation, const __fp16 *weight,
                           const __fp16 *scales, uint32_t n_row_tiles, uint32_t n_col_tiles,
                           uint32_t n_dot_tiles);

// fp16 32x32 tiles -> fp32 [M][N] row-major. M, N multiples of 32.
void openhex_hmx_unpack_f16_out_to_f32(float *out, const __fp16 *tiles, uint32_t M, uint32_t N);

// 256-byte aligned HMX scales area: scale=1.0, bias=0 (identity).
void openhex_hmx_init_identity_scales(__fp16 *scales);
// 256-byte aligned HMX bias/scale block: scale=1.0, per-column bias[0..n).
void openhex_hmx_init_scales(__fp16 *scales, const __fp16 *bias, uint32_t n);

#endif
