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

// Direct orientation (A=activation u8, B=weight s8) fixed-scale QDQ helpers.
// Packed layout: tiles (n_col_tiles*n_kt*1024 bytes, pair-interleaved as core
// expects), scales (128-byte aligned), bias banks (128-byte aligned).  Per
// channel scales store w_scale * scale_const * 2^p so decode is just
// out_u8 = round(int16 * scale + bias_scaled).
void openhex_qdq_pack_conv_w_direct(uint8_t *tiles, int32_t *l1_out,
                                    int32_t *sum_out, float *wscale_out,
                                    const int8_t *w, const float *w_scale,
                                    uint32_t Cout, uint32_t K,
                                    uint32_t Cin, uint32_t KH, uint32_t KW,
                                    int tap_major, int trans_w);

// Scan uint8 activation tensor (n bytes) and return byte min/max via HVX.
void openhex_qdq_scan_u8_minmax(const uint8_t *p, size_t n,
                                uint32_t *qmin, uint32_t *qmax);

// Scan valid elements of a blocked uint8 activation tensor [rt][cb][2048]
// (64 spatial pixels x 32 channels, pixel-major) without including padding.
void openhex_qdq_scan_blocked_u8_minmax(const uint8_t *p, uint32_t C, uint32_t S,
                                        uint32_t *qmin, uint32_t *qmax);

// Byte-add a constant (s>=0) or byte-subtract (-s) to all bytes of n_bytes
// (n_bytes multiple of 128).  Caller guarantees valid bytes do not overflow /
// underflow; stale padding word values may wrap inside their 32-bit word.
void openhex_qdq_shift_bytes(uint8_t *p, size_t n_bytes, int32_t s);

// Build runtime special-math per-channel scales and bias banks from packed
// l1/sum/wscale tables and an activation max deviation (0..128).
void openhex_qdq_build_scales_bias(float *scales, uint8_t *bias_banks,
                                   const int32_t *l1_in, const int32_t *sum_in,
                                   const float *wscale, uint32_t n_col_tiles,
                                   uint32_t n_groups, uint32_t maxdev,
                                   float scale_const);

// bias_dyn = bias_base + delta * coef for n_col_tiles*32 floats (HVX).
void openhex_qdq_build_dyn_bias(float *bias_dyn, const float *bias_base,
                                const float *coef, uint32_t n_floats,
                                float delta);
void openhex_qdq_prep_decode_fixed(const float *scales, const float *bias,
                                   uint32_t n_col_tiles, uint32_t n_groups);


void openhex_qdq_pack_act_1x1_a(uint8_t *act_tiles, const uint8_t *x,
                                uint32_t Cin, uint32_t S, uint32_t row_base,
                                uint32_t n_rt, uint32_t n_kt);
// Pack n_blocks consecutive 64-position x 32-channel tiles from channel-major
// data x[32][stride] at positions [b*64, b*64+64) into pos-major tiles
// [n_blocks][64][32].  Serial helper for per-channel-block depthwise packing.
void openhex_qdq_pack_act_32x64_blocks(uint8_t *tiles, const uint8_t *x,
                                       uint32_t stride, uint32_t n_blocks);

void openhex_qdq_act_scatter_sync(const uint8_t *act_base);

// Pack one segment (up to 32 consecutive output spatial positions within one
// output row) of row-wise im2col uint8 data into A tiles.  base points at the
// first tap position (base+0) for output column 0; tap_off[k] is the byte
// offset of tap k; sw=1/2 selects stride.  Rows [row_off, row_off+32) (clamped
// to 63) of the 64-row tile are written; rows beyond the segment length are
// overwritten by subsequent segments.
void openhex_qdq_pack_segment_a(uint8_t *tiles_rt, const uint8_t *base,
                                const uint32_t *tap_off, uint32_t K,
                                uint32_t sw, uint32_t row_off, uint32_t len,
                                uint8_t pad);

void openhex_qdq_pack_segment_a_range(uint8_t *tiles_rt, const uint8_t *base,
                                      const uint32_t *tap_off, uint32_t K,
                                      uint32_t sw, uint32_t row_off, uint32_t len,
                                      uint8_t pad, uint32_t kt0, uint32_t kt1);

void openhex_qdq_decode_out_u8_direct_padded(
        uint8_t *out, uint32_t S_compact, const uint8_t *out_tiles,
        uint32_t n_rt, uint32_t n_col_tiles, const float *wt_scales,
        uint32_t n_groups, const float *bias_scaled, uint8_t *v_trans,
        uint32_t Cout, uint32_t K, uint32_t row_base, uint32_t S_pad,
        uint32_t PR, uint32_t OW);

void openhex_qdq_decode_out_u8_direct(uint8_t *out, uint32_t S,
                                      const uint8_t *out_tiles,
                                      uint32_t n_rt, uint32_t n_col_tiles,
                                      const float *wt_scales,
                                      uint32_t n_groups,
                                      const float *bias_scaled,
                                      uint8_t *v_trans, uint32_t Cout,
                                      uint32_t K, uint32_t row_base);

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

// Run a callback across up to 4 HTP HVX worker threads (index 0 runs on
// caller thread). Returns actual number of participating threads.
typedef void (*OpenHexParallelFn)(unsigned int nth, unsigned int wi, void *data);
int openhex_parallel_run(OpenHexParallelFn fn, void *data, unsigned int nth);


void openhex_qdq_copy_shift_bytes(uint8_t *dst, const uint8_t *src,
                                  size_t n_bytes, int32_t s);
typedef struct {
    int enabled;
    int mode;       // 0: q_conv + shortcut uint8 (blocked); 1: q_conv + prev tail int16
    int relu;
    int has_tail_out;
    const uint8_t *shortcut;
    const int16_t *tail_in;
    int16_t *tail_out;
    int32_t s0, off0, s1, off1, m, sh, rsh, zpoff, clo, chi;
    uint32_t tr_in, tr_out;
} QdqBlockAdd;

void openhex_qdq_decode_blocked_direct(uint8_t *out, uint32_t S,
                                       const uint8_t *out_tiles, uint32_t n_rt,
                                       uint32_t n_col_tiles, uint32_t n_groups,
                                       const float *wt_scales,
                                       const float *bias_scaled, uint32_t Cout,
                                       uint32_t row_base,
                                       const QdqBlockAdd *add);
void openhex_qdq_blocked_to_nchw(uint8_t *nchw, const uint8_t *blocked,
                                 uint32_t C, uint32_t H, uint32_t W);
#endif
