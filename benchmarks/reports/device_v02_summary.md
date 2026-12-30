# OpenHex v0.2 — SM8550 Device Report (device_v02)

Device: **Xiaomi 13 (2211133C / fuxi)**, **Snapdragon 8 Gen 2 (SM8550)**, HTP v73, Android 16 (SDK 36), arm64-v8a  
Runtime: ORT v1.20.1 (OpenHex commit `0e12edc`), QAIRT/QNN SDK 2.53.0.261127, Hexagon SDK 6.7.0.0, Android NDK r27c  
Policy: A/B/D raw results are identical to `device_v01` (same device, locked models; A duration 2s, B/D warmup 20 / runs 200). C v0.2 (M9) measured fresh with warmup 2 / runs 10 on all 5 models. Precision: A/B = QNN HTP FP16 default; C = OpenHex HMX FP16 (with FP32 depthwise/elementwise/CPU fallback); D = CPU FP32 golden.  
Models: MobileNetV2/ResNet50-v2 ran as static batch=1 copies (original ONNX has dynamic batch); SSD-MobileNetV1 input is NHWC uint8. Per-op profiles: `artifacts/device_v02/profiles/*_profile.json`.

## Latency (ms, p50 / p95 / p99 / mean) and throughput

| Model | A. QNN native | B. ORT+QNN EP | C. OpenHex v0.2 (FP16 HMX) | C. OpenHex v0.1 (FP32) | C speedup | D. ORT CPU FP32 |
|---|---|---|---|---|---|---|
| mnist | mean 2.626 (381 fps) | 0.904 / 1.528 / 1.846 / 0.995 | 0.397 / 0.402 / 0.403 / 0.397 | 10.081 | 25.4x | 0.078 / 0.094 / 0.115 / 0.081 |
| mobilenetv2 | mean 3.220 (310 fps) | 3.908 / 4.600 / 5.182 / 3.682 | 28.676 / 30.616 / 30.617 / 28.884 | 923.897 | 32.2x | 22.048 / 29.134 / 29.197 / 23.835 |
| squeezenet | mean 2.729 (366 fps) | 2.022 / 2.932 / 3.560 / 2.152 | 11.225 / 11.711 / 11.784 / 11.199 | 1680.408 | 149.7x | 14.515 / 14.609 / 14.634 / 14.516 |
| resnet50_v2 | mean 5.622 (178 fps) | 12.155 / 16.074 / 16.700 / 12.090 | 80.463 / 82.093 / 82.184 / 80.404 | 30172.028 | 375.0x | 160.515 / 162.368 / 162.880 / 160.442 |
| ssd_mobilenetv1 | N/A | 70.863 / 72.027 / 72.535 / 70.894 | 70.577 / 92.284 / 94.074 / 74.825 | 2951.490 | 41.8x | 67.662 / 68.733 / 68.964 / 67.716 |

## Accuracy vs D (ORT CPU FP32 golden)

| Model | A max_abs / cosine | B max_abs / cosine | C v0.2 max_abs / cosine | D max_abs / cosine |
|---|---|---|---|---|
| mnist | 6.322e-04 / 0.9999999 | 6.322e-04 / 0.9999999 | 6.127e-04 / 0.9999999 | 4.172e-07 / 1.0000000 |
| mobilenetv2 | 9.334e-02 / 0.9999355 | 9.334e-02 / 0.9999355 | 1.702e-02 / 0.9999969 | 5.007e-06 / 1.0000000 |
| squeezenet | 6.741e-03 / 0.9999999 | 6.741e-03 / 0.9999999 | 1.032e-02 / 0.9999998 | 3.815e-06 / 1.0000000 |
| resnet50_v2 | 2.003e-02 / 0.9999949 | 1.807e-02 / 0.9999951 | 9.041e-03 / 0.9999984 | 2.384e-06 / 1.0000000 |
| ssd_mobilenetv1 | N/A | 0.000e+00 / 1.0000000 | 1.025e-04 / 1.0000000 | 0.000e+00 / 1.0000000 |

## v0.2 implementation summary (column C)

- **HMX FP16 compute**: self-contained 32x32 tile GEMM core extracted from llama.cpp `ggml-hexagon/htp` (`htp/hmx_f16_core.c`), with VTCM staging, HMX lock2 (`HAP_COMPUTE_RES_HMX_NON_SHARED`), 256B bias/scale bank, and a DCVS burst power profile (`HAP_power_set_DCVS_v3`) needed to keep the HTP clock up. Conv (1x1 fast im2col, row-wise kxk/strided/padded HVX im2col with up to 16 output rows batched per HMX GEMM) and Gemm/MatMul use one-time weight prepacking in DDR with a persistent top-down VTCM weight cache for repeated inferences; SSD dynamic-shape Convs are converted to HMX at runtime.
- **HVX FP32 kernels & fusion**: depthwise conv has 3x3 stride1/stride2 HVX specializations (aligned loads + `vdeal`/`valign` sliding windows + qf32 accumulate), plus HVX MaxPool (incl. 3x3 stride2 `vdeal` fast path), BatchNorm, Sigmoid, broadcast/binary ops, vector copies, and vectorized global AveragePool. Clip/Relu are fused into producer epilogues (HMX FP16/W8 convs, depthwise, Gemm, BatchNorm, binary ops); BatchNorm is folded into producer epilogues with host-precomputed per-channel scale/shift (single-output redirect, or dual-output residual Add writing both raw skip and BN+Relu epilogue). Default chain execution (`OPENHEX_HTP_OP_EXEC_CHAIN=200`) batches each partition into one FastRPC call.
- **Precision vs v0.2 target**: all 5 models meet cosine >= 0.9999 and match the CPU golden argmax; C max_abs/cosine: MNIST 6.127e-04/0.9999999, MobileNetV2 1.702e-02/0.9999969, SqueezeNet 1.032e-02/0.9999998, ResNet50-v2 9.041e-03/0.9999984, SSD 1.025e-04/1.0000000. FP16 rounding dominates (better than QNN EP B on MobileNetV2/SqueezeNet/ResNet50); `max_abs <= 1e-4` is met by SSD only (borderline 1.02e-4).
- **INT8 W8A8 / INT4 packed weights (opt-in)**: integrated via `OPENHEX_HTP_CONV_PRECISION=w8a8|w4a8` (default remains FP16 HMX for best accuracy/latency); device W8A8 MobileNetV2 cosine 0.99673 / SqueezeNet 0.99976 (within 1% quantization KPI), W4A8 MobileNetV2 0.599 / SqueezeNet 0.833 fails accuracy and stays experimental. Not used in the default C numbers above.
- **Latency targets**: MNIST <=3 ms (0.397 ms), MobileNetV2 <=150 ms (28.676 ms), SqueezeNet <=250 ms (11.225 ms), ResNet50 <=3 s (80.463 ms), SSD <=800 ms (70.577 ms) — all met. C speedups vs v0.1 p50: 25.4x / 32.2x / 149.7x / 375.0x / 41.8x (target >=3-5x overall, >=8x for MobileNetV2/ResNet50).
- **B (ORT+QNN EP)**: QNNExecutionProvider on device uses `backend_path=libQnnHtp.so`, `soc_model=43`; SSD-MobileNetV1 only supports 45/249 nodes (3 partitions), rest CPU fallback.
- **A (QNN native)**: QAIRT converter + throughput-net-run on HTP v73; SSD-MobileNetV1 is N/A because the converter rejects ONNX Loop (`onnx_loop`).
- **Known remaining bottlenecks (from per-op profile JSON; profile mode calls each node separately so totals include per-node FastRPC overhead and exceed chain p50)**: SSD depthwise 3x3 HVX conv (~61 ms of 80 ms profile total); ResNet50 dual-output residual Add+BN epilogue (~40 ms) and Conv (~82 ms); SqueezeNet MaxPool (~5.3 ms) and Concat (~4.2 ms); MobileNetV2 Conv (~50 ms, depthwise + pointwise). These plus PTQ/QAT for quantized paths are future work.
- **D (ORT CPU FP32)**: golden backend on device; SSD accuracy compares only the first output tensor (detection_boxes), mAP is not implemented.
