#ifndef OPENHEX_HMX_QDQ_CORE_H
#define OPENHEX_HMX_QDQ_CORE_H

#include <stddef.h>
#include <stdint.h>

// Fixed-scale INT8/QDQ execution helpers for official ONNX QDQ models.
// Uses the vendored llama.cpp ggml-hexagon HMX W8A8 special-math kernels
// (hmx-mm-w8a8-kernels.h, MIT) with model-provided scales/zero-points:
//   * weights: int8 (zp=0), per-tensor or per-channel scale, packed once into
//     the 64x32 activation-tile layout (byte = int8 weight + 128)
//   * activations: uint8 with fixed per-tensor scale/zero_point.  The signed
//     B-operand byte is (q_x - 128); the constant (128 - zp_x) * scale_x * w
//     contribution is folded into the per-output-channel effective bias.
//   * conv outputs are decoded directly to requantized uint8 q_y using the
//     model's output scale/zero_point (no float round-trip / separate QDQ pass).

// Prepack conv weights [Cout][K] int8 into HMX activation tiles + scales.
// w_scale is expanded to Cout floats (per-tensor scales repeated).
// Output layout: tiles (n_rt64 * n_kt * 2048 bytes) followed by scales
// (n_groups * mc_pad floats), matching the original OpenHex W8A8 conv format.
void openhex_qdq_pack_conv_w_int8(uint8_t *tiles, float *scales,
                                  const int8_t *w, const float *w_scale,
                                  uint32_t Cout, uint32_t K);

// Pack one 64-column (two 32-lane column tiles) spatial chunk of a 1x1 conv
// uint8 activation x [Cin][HW] (NCHW, byte layout) into weight.b tiles,
// per-column scales and bias banks.  The signed activation difference
// D = q_x - zp_x is decomposed exactly as D = B0 + 128*C1 with
// B0 in [-64,63] and C1 in [-2,2], keeping both HMX input operands small so
// the HMX special-math output normalization keeps high precision.  Both the
// primary (B0) and carry (C1) tile/scale/bias sets are filled; *any_carry is
// set if any C1 element is non-zero.  wt_* pointers are for this column pair.
void openhex_qdq_pack_1x1_k64_q8(uint8_t *wt_tiles0, float *wt_scales0,
                                 uint8_t *wt_bias0, uint8_t *wt_tiles1,
                                 float *wt_scales1, uint8_t *wt_bias1,
                                 int *any_carry, const uint8_t *x,
                                 uint32_t Cin, uint32_t HW,
                                 uint32_t m0, uint32_t valid_cols, uint32_t K,
                                 float scale_x, int zp_x);

// Pack one 32-column spatial chunk of row-wise kxk im2col data from staged
// uint8 rows into unpaired weight.b tiles + scales + bias banks (same B0/C1
// decomposition as above).  base points at the first row/tap byte position
// for this output row/chunk; tap_off[k] is the byte offset of tap k from base;
// sw=1/2 selects stride.  Staged rows need >=128 bytes right margin.
void openhex_qdq_pack_taps_k32_q8(uint8_t *wt_tiles0, float *wt_scales0,
                                  uint8_t *wt_bias0, uint8_t *wt_tiles1,
                                  float *wt_scales1, uint8_t *wt_bias1,
                                  int *any_carry, uint32_t col_tile,
                                  uint32_t n_col_tiles, const uint8_t *base,
                                  const uint32_t *tap_off, uint32_t K,
                                  uint32_t sw, float scale_x, int zp_x);

// INT8 HMX GEMM core wrapper.
void openhex_qdq_gemm_core(uint8_t *out_tiles, const uint8_t *act_tiles,
                           const float *act_scales, const uint8_t *wt_tiles,
                           const float *wt_scales, const uint8_t *wt_bias,
                           uint32_t M, uint32_t N, uint32_t K);

// Decode HMX INT8 output tiles for n_col_tiles 32-column blocks and requantize
// directly to uint8:
//   real = acc(B0) + second_scale*acc(C1) + bias   (when out_tiles1 != NULL)
//   q_y  = clamp(round(real / out_scale) + out_zp, 0, 255)
// Each block cb writes col_ncols[cb] bytes to out[row*dst_ld + col_offsets[cb]].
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
                                      float second_scale);

#endif
