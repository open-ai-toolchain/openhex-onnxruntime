# QNN Comparison Method (v0.1)

OpenHex has **zero QNN dependency**. QNN only appears as an external comparison configuration.

| Column | Binary / Runtime | Preparation | Status |
|---|---|---|---|
| A. QNN native | QAIRT SDK 2.53.0.261127 (`qairt-converter` + `qairt-net-run` / `qairt-throughput-net-run`) | Convert ONNX -> DLC on host; run on target with `--use_htp` (HTP v73 stubs/skels); host CPU backend used as conversion check | SDK installed at `~/.local/openhex-tools/qairt/2.53.0.261127`; 4/5 models converted + host-CPU matched ORT golden; on-device HTP pending SM8550 connection; SSD-MobileNetV1 blocked by ONNX `Loop` ops -> Tiny-YOLOv3 fallback |
| B. ORT + QNN EP | Official ONNX Runtime build with QNN EP enabled (`QNNExecutionProvider`) | Build ORT with `--use_qnn --qnn_path $QNN_SDK_ROOT`; push `libQnn*.so` + HTP skels | Build/on-device run pending (no SM8550 connected) |
| C. OpenHex ONNX Runtime | This project's complete ORT build | Enable `OpenHexExecutionProvider` (direct Hexagon SDK, no QNN) | EP integration applied to `~/openhex-src/onnxruntime-openhex`; HTP kernels pending T-010 |
| D. ORT + CPU FP32 | ORT CPU EP (golden) | Same input tensor/preprocessing as A/B/C | Available for host validation (pip `onnxruntime` 1.18.1) and OpenHex runner; on-device run pending |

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
- Same device, same power mode, same warmup/runs (20/200), same input tensor, same preprocessing.
- Outputs from A/B/C are compared against D (CPU FP32 golden) with `accuracy_check.py`; cosine + max/mean abs error.
- A/B/C/D columns are always kept in `results.csv` / `summary.md`; unavailable cells are marked `N/A` with an explicit reason (never silently dropped).
- Host CPU runs of A are conversion/accuracy validation only and must be labelled `qnn-cpu-host`, never reported as SM8550 HTP performance.
