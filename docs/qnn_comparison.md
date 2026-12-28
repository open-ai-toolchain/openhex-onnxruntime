# QNN Comparison Method (v0.1)

OpenHex has **zero QNN dependency**. QNN only appears as an external comparison configuration.

| Column | Binary / Runtime | Preparation | Status |
|---|---|---|---|
| A. QNN native | QAIRT SDK 2.53.0.261127 (`qairt-converter` + `qairt-net-run` / `qairt-throughput-net-run`) | Convert ONNX -> DLC on host; run on target with `--use_htp` (HTP v73 stubs/skels); host CPU backend used as conversion check | Installed at `~/.local/openhex-tools/qairt/2.53.0.261127`; on-device HTP run on SM8550 for MNIST/MobileNetV2/SqueezeNet/ResNet50-v2 (cosine >= 0.999935); SSD-MobileNetV1 blocked by ONNX `Loop` ops -> N/A (Tiny-YOLOv3 fallback also has Loop/NMS) |
| B. ORT + QNN EP | Official ONNX Runtime build with QNN EP enabled (`QNNExecutionProvider`) | Build ORT with `--use_qnn --qnn_path $QNN_SDK_ROOT`; push `libQnn*.so` + HTP skels | Built + run on SM8550: 4 models full HTP (static batch=1 copies for MobileNetV2/ResNet50); SSD-MobileNetV1 partial 45/249 nodes (3 partitions) + CPU fallback |
| C. OpenHex ONNX Runtime | This project's complete ORT build | Enable `OpenHexExecutionProvider` (direct Hexagon SDK/FastRPC, no QNN) | Built (`dist/ort-openhex-android-arm64/`) + run on SM8550: v0.2 HMX FP16 conv/gemm + HVX FP32 depthwise/elementwise via `libopenhex-htp-v73.so`; 4 models full HTP; SSD partial 110/249 nodes (4 partitions, 47 Conv on HMX) + CPU fallback; v0.2 latency p50 1.63/106.96/128.21/311.67/308.09 ms (v0.1 10.08/923.90/1680.41/30172.03/2951.49 ms); cosine >= 0.999997, FP16-level max_abs (SSD first output 1.02e-4), all argmax match; INT8 W8A8/INT4 pending |
| D. ORT + CPU FP32 | ORT CPU EP (golden) | Same input tensor/preprocessing as A/B/C | All 5 locked models executed on SM8550 and match host FP32 golden (cosine 1.0) |

## A-column commands (installed)
```bash
source scripts/env/openhex_env.sh
./scripts/eval/convert_qnn_models.sh                      # ONNX -> artifacts/qnn_models/*.dlc
./scripts/eval/run_qnn_native.sh --name mnist --shape 1,1,28,28 --mode host   # host CPU validation
./scripts/eval/run_qnn_native.sh --name mnist --shape 1,1,28,28 --mode device # SM8550 HTP (needs adb)
```
- Conversion inputs: MNIST `Input3 [1,1,28,28] NCHW`; MobileNetV2 `input [1,3,224,224] NCHW`; SqueezeNet/ResNet50 `data [1,3,224,224] NCHW`; Tiny-YOLOv3 `data [1,3,416,416] NCHW`.
- SSD-MobileNetV1 (`ssd_mobilenet_v1_12.onnx`) conversion failure: `KeyError: 'No translation registered for op type onnx_loop.'` (nodes `generic_loop_Loop__42` in Preprocessor and `generic_loop_Loop__74` in NMS postprocessing). Documented block; Tiny-YOLOv3 is the M-05 fallback per plan.
- `qairt-throughput-net-run` reports `min/mean/max` latency + throughput (no p50/p90/p95/p99); CSV percentile fields for A stay empty until a tool or harness exposes per-inference timings, and `notes` records this.

## Rules
- Same device, same power mode, same input tensor, same preprocessing. B/D use warmup 20/runs 200; A uses duration 2 s (no percentiles exposed); C uses warmup 2/runs 10 (ResNet50 warmup 1/runs 5) because its unoptimized FP32 HTP kernels are much slower than QNN HTP — the reduced iterations are recorded in results and summary.
- Outputs from A/B/C are compared against D (CPU FP32 golden) with `accuracy_check.py`; cosine + max/mean abs error.
- A/B/C/D columns are always kept in `results.csv` / `summary.md`; unavailable cells are marked `N/A` with an explicit reason (never silently dropped).
- Host CPU runs of A are conversion/accuracy validation only and must be labelled `qnn-cpu-host`, never reported as SM8550 HTP performance.
