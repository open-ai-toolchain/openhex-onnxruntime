#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Shared host <-> HTP op descriptor. Placed in rpcmem-mapped (uncached on DSP) memory.
// Tensor layout: contiguous row-major float32 unless noted. CNN activations are NCHW.
#define OPENHEX_HTP_MAX_DIMS 4

enum openhex_htp_op {
  OPENHEX_HTP_OP_NOP = 0,
  OPENHEX_HTP_OP_COPY_F32 = 1,
  OPENHEX_HTP_OP_ADD_F32 = 2,
  OPENHEX_HTP_OP_SUB_F32 = 3,
  OPENHEX_HTP_OP_MUL_F32 = 4,
  OPENHEX_HTP_OP_DIV_F32 = 5,
  OPENHEX_HTP_OP_RELU_F32 = 6,
  OPENHEX_HTP_OP_CLIP_F32 = 7,
  OPENHEX_HTP_OP_SIGMOID_F32 = 8,
  OPENHEX_HTP_OP_TANH_F32 = 9,
  OPENHEX_HTP_OP_SOFTMAX_F32 = 10,
  OPENHEX_HTP_OP_CONV2D_F32 = 11,
  OPENHEX_HTP_OP_MAXPOOL_F32 = 12,
  OPENHEX_HTP_OP_AVGPOOL_F32 = 13,
  OPENHEX_HTP_OP_GLOBAL_AVGPOOL_F32 = 14,
  OPENHEX_HTP_OP_MATMUL_F32 = 15,
  OPENHEX_HTP_OP_GEMM_F32 = 16,
  OPENHEX_HTP_OP_BATCHNORM_F32 = 17,
  OPENHEX_HTP_OP_CONCAT_F32 = 18,
  OPENHEX_HTP_OP_QUANTIZE_LINEAR = 19,
  OPENHEX_HTP_OP_DEQUANTIZE_LINEAR = 20,
  OPENHEX_HTP_OP_TRANSPOSE_F32 = 21,
  OPENHEX_HTP_OP_QDQ_F32 = 22,
  OPENHEX_HTP_OP_CACHE_SYNC_FULL = 99,

  // HMX FP16 tile GEMM primitives (v0.2)
  OPENHEX_HTP_OP_HMX_PACK_W_F16 = 100,
  OPENHEX_HTP_OP_HMX_GEMM_F16 = 101,
  OPENHEX_HTP_OP_HMX_PACK_ACT_F32 = 102,
  OPENHEX_HTP_OP_CONV2D_HMX_F16 = 103,
  OPENHEX_HTP_OP_GEMM_HMX_F16 = 104,
  OPENHEX_HTP_OP_W8A8_GEMM_F32 = 105,  // test/prototype: fp32 inputs quantized to W8A8 on DSP
  OPENHEX_HTP_OP_W8A8_PACK_CONV_W = 106,  // prepack fp32 conv weights -> u8 act tiles + scales
  OPENHEX_HTP_OP_W8A8_CONV = 107,         // mixed-precision conv: W8A8 HMX int compute
  OPENHEX_HTP_OP_W4A8_PACK_CONV_W = 108,  // prepack fp32 conv weights -> packed int4 tiles + scales
  OPENHEX_HTP_OP_W4A8_CONV = 109,         // mixed-precision conv: W4A8 (INT4 weights, HMX int8 compute)
  OPENHEX_HTP_OP_EXEC_CHAIN = 200,        // execute array of descriptors in one FastRPC call
};

// Per-pointer cache-maintenance hints for the HTP execute RPC.
#define OPENHEX_HTP_PTR_OUT 1u      // written by the HTP op; flush to DDR after execution
#define OPENHEX_HTP_PTR_WEIGHT 2u   // initializer written once by host; cached on DSP
#define OPENHEX_HTP_PTR_HOST_IN 4u  // runtime input copied by host; invalidate before execution

typedef struct {
  uint32_t op;
  uint32_t ndim;
  int64_t odims[OPENHEX_HTP_MAX_DIMS];
  int64_t idims[OPENHEX_HTP_MAX_DIMS];  // input0 dims (or A dims)
  int64_t kdims[OPENHEX_HTP_MAX_DIMS];  // input1/weight dims (or B dims)
  int64_t attrs[12];
  float fattr[4];
  uint64_t ptr[8];  // ptr[0]=in0/A/x, ptr[1]=in1/B/w, ptr[2]=in2/bias, ptr[3]=out...
  uint64_t ptr_bytes[8];
  uint64_t ptr_flags[8];
} openhex_htp_desc_t;

#ifdef __cplusplus
}
#endif
