#ifndef OPENHEX_HMX_W8A8_CORE_H
#define OPENHEX_HMX_W8A8_CORE_H

#include <stddef.h>
#include <stdint.h>

// Self-contained HMX W8A8 (u8 activation x s8 weight) helpers built on llama.cpp's
// ggml-hexagon/htp W8A8 tile kernels (MIT). All pointers are 2048-byte aligned
// VTCM/DDR buffers as documented; see hmx_w8a8_core.c.

// Quantize fp32 rows [M][K] to u8 activation tiles ([ceil(M/64)][n_k_tiles][2048])
// + per-row per-superblock float scales ([n_groups][mc_pad], mc_pad=roundup(M,64)).
// scratch must be 128B-aligned with 4 * (n_k_tiles * 128) bytes.
void openhex_w8a8_quantize_rows_f32(uint8_t *act_tiles, float *act_scales,
                                    const float *a, uint32_t M, uint32_t K,
                                    uint8_t *scratch);

// Quantize fp32 columns [N][K] (N rows of K) to s8 weight.b tiles + per-column
// per-superblock scales ([n_col_tiles][n_groups][32] floats) + bias banks
// ([n_col_tiles][n_groups][512] bytes). Uses internal stack tile staging.
void openhex_w8a8_quantize_weight_b_f32(uint8_t *wt_tiles, float *wt_scales,
                                        uint8_t *wt_bias,
                                        const float *w, uint32_t N, uint32_t K);

// INT4 (packed 4-bit) conv weights -> packed activation tile layout (half size of
// u8 tiles) + per-row per-superblock fp32 scales. Runtime expands packed nibbles
// back to u8 activation tiles (zero point 128, q4 in [-7,7]) and reuses the same
// HMX W8A8 int8 core.
void openhex_w8a8_pack_conv_w4_f32(uint8_t *packed_tiles, float *act_scales,
                                   const float *w, uint32_t M, uint32_t K);
void openhex_w8a8_expand_w4_tiles(uint8_t *u8_tiles, const uint8_t *packed_tiles,
                                  uint32_t n_tiles);

// Quantize k-major im2col fp32 [K_padded][32] (row k = 32 spatial lanes) to a
// single-column-block weight.b layout: tiles [n_k_tiles][1024] (unpaired),
// scales [n_groups][32] floats, bias banks [n_groups][512] bytes. Padded k rows
// must be zero; spatial lanes beyond the valid width must be zero.
void openhex_w8a8_quantize_im2col_k32(uint8_t *wt_tiles, float *wt_scales,
                                      uint8_t *wt_bias, const float *im2col_k,
                                      uint32_t K);
// Fused direct-from-input quantization (no fp32 im2col VTCM staging):
// 1x1 conv: x is NCHW [Cin][HW], 64 spatial columns starting at m0 (valid_cols<=64).
// Layout matches quantize_im2col_k64 (paired column tiles).
void openhex_w8a8_quantize_1x1_k64(uint8_t *wt_tiles, float *wt_scales,
                                   uint8_t *wt_bias, const float *x,
                                   uint32_t Cin, uint32_t HW,
                                   uint32_t m0, uint32_t valid_cols, uint32_t K);
// Row-wise kxk: base points at the first tap for this 32-column chunk;
// tap_off[k] is the float offset of tap k from base; sw=1/2 selects stride load.
void openhex_w8a8_quantize_taps_k32(uint8_t *wt_tiles, float *wt_scales,
                                    uint8_t *wt_bias, const float *base,
                                    const uint32_t *tap_off, uint32_t K, uint32_t sw);
// Global amax over n floats (HVX vector abs/max).
float openhex_w8a8_amax_f32(const float *x, size_t n);
// Row-wise kxk with a single per-tensor activation scale (skips per-chunk max scan).
void openhex_w8a8_quantize_taps_k32_fixed(uint8_t *wt_tiles, float *wt_scales,
                                          uint8_t *wt_bias, const float *base,
                                          const uint32_t *tap_off, uint32_t K,
                                          uint32_t sw, float act_amax);
void openhex_w8a8_quantize_im2col_k64(uint8_t *wt_tiles, float *wt_scales,
                                      uint8_t *wt_bias, const float *im2col_k,
                                      uint32_t K);

// HMX W8A8 GEMM: out[M][N] = A_u8[M][K] * B_s8[N][K]^T (+ bias).
// act_tiles/act_scales from openhex_w8a8_quantize_rows_f32(A);
// wt_tiles/wt_scales/wt_bias from openhex_w8a8_quantize_weight_b_f32(B).
// out_tiles size = n_groups*n_row_tiles_64*n_col_tiles*2*2048 bytes.
void openhex_w8a8_gemm_core(uint8_t *out_tiles, const uint8_t *act_tiles,
                            const float *act_scales, const uint8_t *wt_tiles,
                            const float *wt_scales, const uint8_t *wt_bias,
                            uint32_t M, uint32_t N, uint32_t K);

// Decode HMX W8A8 output tiles to fp32 [M][N_chunk] with column offset
// dst_col_off in rows of dst_ld. row_bias/col_bias optional (per row / per col).
void openhex_w8a8_decode_out(float *out, uint32_t dst_ld, uint32_t dst_col_off,
                             const uint8_t *out_tiles, uint32_t out_tile_col_tiles,
                             const float *act_scales, const float *wt_scales,
                             uint32_t M, uint32_t N_chunk, uint32_t K,
                             const float *row_bias, const float *row_scale,
                             const float *col_bias,
                             float clamp_lo, float clamp_hi);

#endif
