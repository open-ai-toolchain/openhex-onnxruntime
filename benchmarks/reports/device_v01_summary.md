# OpenHex v0.1 — SM8550 Device Report (device_v01)

Device: **Xiaomi 13 (2211133C / fuxi)**, **Snapdragon 8 Gen 2 (SM8550)**, HTP v73, Android 16 (SDK 36), arm64-v8a  
Runtime: ORT v1.20.1 (OpenHex commit `eaae87d`), QAIRT/QNN SDK 2.53.0.261127, Hexagon SDK 6.7.0.0, Android NDK r27c  
Policy: A uses qairt-throughput-net-run duration 2s; B/D warmup 20 / measured runs 200; C warmup 2 / runs 10 (ResNet50-v2 warmup 1 / runs 5) due unoptimized FP32 HTP software kernels; precision A/B = HTP FP16 default, C = HTP FP32, D = CPU FP32 golden  
Models: MobileNetV2/ResNet50-v2 ran as static batch=1 copies (original ONNX has dynamic batch); SSD-MobileNetV1 input is NHWC uint8.

## Latency (ms, p50 / p95 / p99 / mean) and throughput

| Model | A. QNN native | B. ORT+QNN EP | C. OpenHex ORT | D. ORT CPU FP32 |
|---|---|---|---|---|
| mnist | mean 2.626 (381 fps) | 0.904 / 1.528 / 1.846 / 0.995 | 10.081 / 12.430 / 13.573 / 10.439 | 0.078 / 0.094 / 0.115 / 0.081 |
| mobilenetv2 | mean 3.220 (310 fps) | 3.908 / 4.600 / 5.182 / 3.682 | 923.897 / 927.914 / 927.926 / 923.411 | 22.048 / 29.134 / 29.197 / 23.835 |
| squeezenet | mean 2.729 (366 fps) | 2.022 / 2.932 / 3.560 / 2.152 | 1680.408 / 1690.252 / 1693.508 / 1680.270 | 14.515 / 14.609 / 14.634 / 14.516 |
| resnet50_v2 | mean 5.622 (178 fps) | 12.155 / 16.074 / 16.700 / 12.090 | 30172.028 / 30234.761 / 30237.641 / 30170.693 | 160.515 / 162.368 / 162.880 / 160.442 |
| ssd_mobilenetv1 | N/A | 70.863 / 72.027 / 72.535 / 70.894 | 2951.490 / 2963.013 / 2963.750 / 2947.639 | 67.662 / 68.733 / 68.964 / 67.716 |

## Accuracy vs D (ORT CPU FP32 golden)

| Model | A max_abs / cosine | B max_abs / cosine | C max_abs / cosine | D max_abs / cosine |
|---|---|---|---|---|
| mnist | 6.322e-04 / 0.9999999 | 6.322e-04 / 0.9999999 | 4.321e-07 / 1.0000000 | 4.172e-07 / 1.0000000 |
| mobilenetv2 | 9.334e-02 / 0.9999355 | 9.334e-02 / 0.9999355 | 1.097e-05 / 1.0000000 | 5.007e-06 / 1.0000000 |
| squeezenet | 6.741e-03 / 0.9999999 | 6.741e-03 / 0.9999999 | 3.815e-06 / 1.0000000 | 3.815e-06 / 1.0000000 |
| resnet50_v2 | 2.003e-02 / 0.9999949 | 1.807e-02 / 0.9999951 | 1.216e-05 / 1.0000000 | 2.384e-06 / 1.0000000 |
| ssd_mobilenetv1 | N/A | 0.000e+00 / 1.0000000 | 1.192e-07 / 1.0000000 | 0.000e+00 / 1.0000000 |

## Notes / blockers

- **A (QNN native)**: QAIRT converter + qairt-net-run/qairt-throughput-net-run on HTP v73 works for MNIST, MobileNetV2, SqueezeNet, ResNet50-v2 (cosine >= 0.999935). `qairt-throughput-net-run` only reports min/mean/max latency, so A p50/p95/p99 are N/A. **SSD-MobileNetV1 is blocked** (`onnx_loop` unsupported by QAIRT converter); Tiny-YOLOv3 fallback also contains Loop/NMS.
- **B (ORT+QNN EP)**: QNNExecutionProvider works on device with `backend_path=libQnnHtp.so`, `soc_model=43` (SM8550). Do NOT ship Hexagon SDK stub `libcdsprpc.so` in `LD_LIBRARY_PATH` (it shadows `/vendor/lib64/libcdsprpc.so` and breaks HTP unsigned PD creation). Static batch=1 needed for MobileNetV2/ResNet50 (QNN EP rejects dynamic shapes: "GetTensorInfo Cannot get shape"). SSD-MobileNetV1: QNN EP supports only 45/249 nodes (3 partitions), rest CPU fallback (Loop/NMS).
- **C (OpenHex ORT)**: `OpenHexExecutionProvider` runs custom direct-HTP FastRPC kernels (no QNN dependency, no QNN headers/libs in OpenHex). Kernels are FP32 on HTP with shared rpcmem arena, DSP write-back cached mapping + targeted cache maintenance, and compiler auto-vectorized HVX inner loops (conv/binary/pool/etc). MNIST, MobileNetV2, SqueezeNet, ResNet50-v2 run their full optimized graph in one HTP partition; SSD-MobileNetV1 runs 110/249 nodes in 4 partitions (86/15/8/1) with CPU fallback for Loop/NMS/Cast/shape ops (first output matches D exactly). **Performance caveat**: C latency is far slower than QNN HTP because kernels are scalar/auto-vectorized FP32 reference kernels (not hand-tuned HVX/HMX or FP16); C used reduced iterations (warmup 2/runs 10; ResNet50 warmup 1/runs 5) and is reported as measured, not as an apples-to-apples optimized-NPU comparison. Accuracy matches D within <=1.2e-5 max_abs and cosine >= 0.9999999999.
- **D (ORT CPU FP32)**: all 5 locked models executed on device and match host CPU FP32 golden (cosine 1.0, max_abs <= 5e-6 for float inputs; SSD first output exact match). SSD accuracy here compares only the first output tensor (detection_boxes) because the runner dumps only output 0; mAP evaluation is not implemented in v0.1.
- Model variants: MobileNetV2/ResNet50 static batch=1 copies at `artifacts/static_models/`; original hashes remain in `scripts/models/models.lock.json`.
