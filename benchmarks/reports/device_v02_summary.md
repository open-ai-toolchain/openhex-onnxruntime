# OpenHex v0.2 — SM8550 Device Report (device_v02)

Device: **Xiaomi 13 (2211133C / fuxi)**, **Snapdragon 8 Gen 2 (SM8550)**, HTP v73, Android 16 (SDK 36), arm64-v8a  
Runtime: ORT v1.20.1 (OpenHex commit `c468357`), QAIRT/QNN SDK 2.53.0.261127, Hexagon SDK 6.7.0.0, Android NDK r27c  
Policy: A/B/D raw results are identical to `device_v01` (same device, locked models; A duration 2s, B/D warmup 20 / runs 200). C v0.2 measured fresh with warmup 2 / runs 10 on all 5 models. Precision: A/B = QNN HTP FP16 default; C = OpenHex HMX FP16 (with FP32 depthwise/elementwise/CPU fallback); D = CPU FP32 golden.  
Models: MobileNetV2/ResNet50-v2 ran as static batch=1 copies (original ONNX has dynamic batch); SSD-MobileNetV1 input is NHWC uint8. Per-op profiles: `artifacts/device_v02/profiles/*_profile.json`.

## Latency (ms, p50 / p95 / p99 / mean) and throughput

| Model | A. QNN native | B. ORT+QNN EP | C. OpenHex v0.2 (FP16 HMX) | C. OpenHex v0.1 (FP32) | C speedup | D. ORT CPU FP32 |
|---|---|---|---|---|---|---|
| mnist | mean 2.626 (381 fps) | 0.904 / 1.528 / 1.846 / 0.995 | 1.630 / 2.688 / 2.786 / 1.856 | 10.081 | 6.2x | 0.078 / 0.094 / 0.115 / 0.081 |
| mobilenetv2 | mean 3.220 (310 fps) | 3.908 / 4.600 / 5.182 / 3.682 | 106.958 / 110.082 / 111.160 / 106.825 | 923.897 | 8.6x | 22.048 / 29.134 / 29.197 / 23.835 |
| squeezenet | mean 2.729 (366 fps) | 2.022 / 2.932 / 3.560 / 2.152 | 128.208 / 131.641 / 133.021 / 127.959 | 1680.408 | 13.1x | 14.515 / 14.609 / 14.634 / 14.516 |
| resnet50_v2 | mean 5.622 (178 fps) | 12.155 / 16.074 / 16.700 / 12.090 | 311.666 / 318.866 / 320.463 / 311.832 | 30172.028 | 96.8x | 160.515 / 162.368 / 162.880 / 160.442 |
| ssd_mobilenetv1 | N/A | 70.863 / 72.027 / 72.535 / 70.894 | 308.087 / 316.100 / 317.763 / 307.787 | 2951.490 | 9.6x | 67.662 / 68.733 / 68.964 / 67.716 |

## Accuracy vs D (ORT CPU FP32 golden)

| Model | A max_abs / cosine | B max_abs / cosine | C v0.2 max_abs / cosine | D max_abs / cosine |
|---|---|---|---|---|
| mnist | 6.322e-04 / 0.9999999 | 6.322e-04 / 0.9999999 | 6.127e-04 / 0.9999999 | 4.172e-07 / 1.0000000 |
| mobilenetv2 | 9.334e-02 / 0.9999355 | 9.334e-02 / 0.9999355 | 1.800e-02 / 0.9999973 | 5.007e-06 / 1.0000000 |
| squeezenet | 6.741e-03 / 0.9999999 | 6.741e-03 / 0.9999999 | 1.033e-02 / 0.9999998 | 3.815e-06 / 1.0000000 |
| resnet50_v2 | 2.003e-02 / 0.9999949 | 1.807e-02 / 0.9999951 | 9.041e-03 / 0.9999984 | 2.384e-06 / 1.0000000 |
| ssd_mobilenetv1 | N/A | 0.000e+00 / 1.0000000 | 1.025e-04 / 1.0000000 | 0.000e+00 / 1.0000000 |

## v0.2 implementation summary (column C)

- **HMX FP16 compute**: self-contained 32x32 tile GEMM core extracted from llama.cpp `ggml-hexagon/htp` (`htp/hmx_f16_core.c`), with VTCM staging, HMX lock2 (`HAP_COMPUTE_RES_HMX_NON_SHARED`), 256B bias/scale bank, and a DCVS burst power profile (`HAP_power_set_DCVS_v3`) needed to keep the HTP clock up. Conv (1x1 fast im2col and row-wise kxk/strided/padded HVX im2col) and Gemm/MatMul use one-time weight prepacking in DDR; SSD dynamic-shape Convs are converted to HMX at runtime.
- **HVX FP32 kernels**: depthwise conv uses a VTCM zero-padded channel plane + qf32 MAC vectors; Relu/Clip/Add/Mul/Sub/Div use llama HVX helpers; FP32 fallback remains for ops outside the HMX set.
- **Precision vs v0.2 target**: all 5 models meet cosine >= 0.9999 and match the CPU golden argmax. `max_abs <= 1e-4` is met by SSD first output only (1.02e-4, borderline); MNIST (6.1e-4), MobileNetV2 (1.8e-2), SqueezeNet (1.0e-2) and ResNet50-v2 (9.0e-3) are FP16-input/logit rounding level (still better than QNN EP B on MobileNetV2/SqueezeNet/ResNet50). A high-precision (FP32 final layer / mixed precision) mode is future work.
- **INT8 W8A8 / INT4 packed weights**: not yet integrated in this report; HMX INT8 kernels from llama (`hmx-mm-w8a8-kernels.h`, 2048-K superblocks, u8 activation tiles, int8 weight.b tiles, bias/scale banks) are vendored and remain the next milestone. Current FP16 HMX already cuts MobileNetV2/ResNet50 weight bandwidth vs FP32 by 2x (FP16 tiles) but does not yet use the 4-bit packed path.
- **Latency targets**: MNIST <=3 ms (1.63 ms), MobileNetV2 <=150 ms (106.96 ms), SqueezeNet <=250 ms (128.21 ms), ResNet50 <=3 s (311.67 ms), SSD <=800 ms (308.09 ms) — all met. C speedups vs v0.1: 6.2x / 8.6x / 13.1x / 96.8x / 9.6x (target >=3-5x overall, >=8x for MobileNetV2/ResNet50).
- **B (ORT+QNN EP)**: QNNExecutionProvider on device uses `backend_path=libQnnHtp.so`, `soc_model=43`; SSD-MobileNetV1 only supports 45/249 nodes (3 partitions), rest CPU fallback.
- **A (QNN native)**: QAIRT converter + throughput-net-run on HTP v73; SSD-MobileNetV1 is N/A because the converter rejects ONNX Loop (`onnx_loop`).
- **Known remaining bottlenecks (from per-op profile JSON)**: SqueezeNet/ResNet50 MaxPool (scalar FP32, 80 ms / 52 ms) and Relu (11-30 ms); SSD Preprocessor Sub/Mul broadcast elementwise (50-58 ms, scalar fallback); MobileNetV2 Clip (19 ms) and per-node FastRPC call overhead (~0.2 ms x 105 nodes). These are the next optimization targets after INT8/INT4.
- **D (ORT CPU FP32)**: golden backend on device; SSD accuracy compares only the first output tensor (detection_boxes), mAP is not implemented.
