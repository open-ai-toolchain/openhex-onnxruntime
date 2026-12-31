#ifndef OPENHEX_HMX_F16_CORE_H
#define OPENHEX_HMX_F16_CORE_H

#include <stdint.h>

// HMX FP16 32x32 tile GEMM primitives (extracted from llama.cpp ggml-hexagon/htp, MIT).

// fp32 [N][K] -> fp16 HMX weight tiles. N, K zero-padded to multiples of 32.
void openhex_hmx_pack_f32_weight_to_fp16_tiles(__fp16 *tiles, const float *w, uint32_t N, uint32_t K);
// Same, but source is [K][N] row-major (transposed weight layout, e.g. MatMul B).
void openhex_hmx_pack_f32_weight_transposed_to_fp16_tiles(__fp16 *tiles, const float *w, uint32_t N, uint32_t K);

// fp32 [M][K] -> fp16 activation tiles. M, K zero-padded to multiples of 32.
void openhex_hmx_pack_f32_act_to_fp16_tiles(__fp16 *tiles, const float *a, uint32_t M, uint32_t K);

// HMX tile GEMM: out[M][N] = act[M][K] x weight[K][N] (+ bias/scale via scales).
void openhex_hmx_gemm_fp16(__fp16 *output, const __fp16 *activation, const __fp16 *weight,
                           const __fp16 *scales, uint32_t n_row_tiles, uint32_t n_col_tiles,
                           uint32_t n_dot_tiles);

// fp16 HMX output tiles -> fp32 [M][N] row-major (M, N multiples of 32).
void openhex_hmx_unpack_f16_out_to_f32(float *out, const __fp16 *tiles, uint32_t M, uint32_t N);

// Generic fp16 HMX output tiles -> fp32 [M_valid][N_valid] with row stride dst_ld.
// Output block is written starting at column col_offset (tile column 0 -> col_offset).
// Optional per-row or per-column fp32 bias (added in fp32 after HF conversion).
void openhex_hmx_unpack_tiles_f32(float *out, const __fp16 *tiles,
                                  uint32_t M_valid, uint32_t N_valid, uint32_t N_padded,
                                  uint32_t dst_ld, uint32_t col_offset,
                                  const float *row_bias, const float *row_scale,
                                  const float *col_bias,
                                  float clamp_lo, float clamp_hi);
// Same, but the output tiles are a column-tile subrange [tile_col_start, +n_col_row)
// inside a larger gemm result whose row-tile stride is tile_col_stride tiles.
void openhex_hmx_unpack_tiles_f32_sub(float *out, const __fp16 *tiles,
                                      uint32_t M_valid, uint32_t N_valid, uint32_t N_padded_row,
                                      uint32_t dst_ld, uint32_t col_offset,
                                      uint32_t tile_col_start, uint32_t tile_col_stride,
                                      const float *row_bias, const float *row_scale,
                                      const float *col_bias,
                                      float clamp_lo, float clamp_hi);

// Direct im2col into HMX weight-tile layout: x NCHW [Cin][H][W] -> tiles for
// output spatial rows [spatial_start, spatial_start+chunk_n) x K_padded cols.
void openhex_hmx_im2col_to_weight_tiles(__fp16 *tiles, const float *x,
                                        uint32_t Cin, uint32_t H, uint32_t W,
                                        uint32_t KH, uint32_t KW,
                                        uint32_t OH, uint32_t OW,
                                        uint32_t sh, uint32_t sw,
                                        uint32_t pad_t, uint32_t pad_l,
                                        uint32_t dh, uint32_t dw,
                                        uint32_t spatial_start, uint32_t chunk_n,
                                        uint32_t K_padded);

// 256-byte aligned HMX scales area: scale=1.0, bias=0 (identity).
void openhex_hmx_init_identity_scales(__fp16 *scales);
// 256-byte aligned HMX bias/scale block: scale=1.0, per-column bias[0..n).
void openhex_hmx_init_scales(__fp16 *scales, const __fp16 *bias, uint32_t n);

#endif
