# QNN Comparison Method (v0.1 origin, updated for v0.3 INT8/QDQ)

> **v0.3 INT8/QDQ A/B/C/D report:** [`docs/v0.3_int8_report.md`](v0.3_int8_report.md)
> and [`benchmarks/reports/device_v03_summary.md`](../benchmarks/reports/device_v03_summary.md).
> All five rows use the same official 8-bit quantized QDQ ONNX models and precision.
> A uses `qairt-throughput-net-run` on device HTP (mean only; no p50). B/C/D use the
> same `openhex_bench` runner protocol (warmup 10 / runs 50 × 3 fresh processes, median
> of p50s): B = ORT+QNN EP (`--ep qnn`), C = OpenHex v0.3 fixed-scale INT8
> (`OPENHEX_QDQ_INT8=1 --ep openhex`, no QNN deps), D = ORT CPU EP (`--ep cpu`).
> Results (ms): MNIST A 2.537 mean / B 0.910 / C **0.252** / D 0.046; MobileNetV2
> A 2.848 / B 2.398 / C **3.477** / D 4.916; SqueezeNet A 2.595 / B 1.886 / C **2.608**
> / D 3.278; ResNet50 A 4.035 / B 8.264 / C **7.223** / D 31.639; EfficientNet-Lite4
> A 3.682 / B 4.954 / C **7.949** / D 16.253. A/B/C/D model files, preprocessing,
> accuracy and reproduction commands are in the v0.3 report. The v0.1 FP32/FP16
> comparison methodology below is retained as historical context.

OpenHex has **zero QNN dependency**. QNN only appears as an external comparison configuration.

| Column | Binary / Runtime | Preparation | Status |
|---|---|---|---|
| A. QNN native | QAIRT SDK 2.53.0.261127 (`qairt-converter` + `qairt-net-run` / `qairt-throughput-net-run`) | Convert ONNX -> DLC on host; run on target with `--use_htp` (HTP v73 stubs/skels); host CPU backend used as conversion check | Installed at `~/.local/openhex-tools/qairt/2.53.0.261127`; on-device HTP run on SM8550 for MNIST/MobileNetV2/SqueezeNet/ResNet50-v2 (cosine >= 0.999935); SSD-MobileNetV1 blocked by ONNX `Loop` ops -> N/A (Tiny-YOLOv3 fallback also has Loop/NMS) |
| B. ORT + QNN EP | Official ONNX Runtime build with QNN EP enabled (`QNNExecutionProvider`) | Build ORT with `--use_qnn --qnn_path $QNN_SDK_ROOT`; push `libQnn*.so` + HTP skels | Built + run on SM8550: 4 models full HTP (static batch=1 copies for MobileNetV2/ResNet50); SSD-MobileNetV1 partial 45/249 nodes (3 partitions) + CPU fallback |
| C. OpenHex ONNX Runtime | This project's complete ORT build | Enable `OpenHexExecutionProvider` (direct Hexagon SDK/FastRPC, no QNN) | Built (`dist/ort-openhex-android-arm64/`) + run on SM8550: v0.2 M10 HMX FP16 conv/gemm + HVX FP32 depthwise/elementwise via `libopenhex-htp-v73.so`; 4 models full HTP; SSD partial 110/249 nodes (4 partitions, 47 Conv on HMX) + CPU fallback; default FP16 p50 0.38/27.96/10.51/67.05/67.93 ms, W8A8 INT8 opt-in 0.35/33.45/14.99/80.07/75.71 ms (hybrid 0.31/28.04/11.62/68.14/67.58 ms); accuracy vs QNN, profiling analysis and W8A8 details in `docs/qnn_native_analysis.md` |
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
