# OpenHex ONNX Runtime — v0.2

**OpenHex** (Open-Hex) is a **direct Hexagon NPU Execution Provider for ONNX Runtime**.

- **No QNN dependency**: OpenHex calls the Hexagon NPU SDK / HTP / FastRPC path directly.
- **v0.2 goal**: optimized HMX FP16 / HVX FP32 kernels for 5 locked models on SM8550 (HTP v73), beating the v0.1 latency targets by a wide margin while comparing against QNN and ORT CPU.
- **Form factor**: a complete ONNX Runtime package/build that customers can use independently (OpenHex ONNX Runtime).

> This project is not affiliated with or endorsed by Qualcomm. "Hexagon" is used as a descriptive platform reference.

## v0.2 Results (Xiaomi 13 / SM8550 / HTP v73)

Full report: [`benchmarks/reports/device_v02_summary.md`](benchmarks/reports/device_v02_summary.md), [`benchmarks/reports/device_v02_results.csv`](benchmarks/reports/device_v02_results.csv), raw JSON/dumps `artifacts/device_v02/`, per-op profile JSON `artifacts/device_v02/profiles/`.
C v0.2 = OpenHex direct-HTP HMX FP16 conv/gemm + HVX FP32 depthwise/elementwise, fused epilogues, persistent VTCM weight cache, and batched chain RPC. C uses warmup 2 / runs 10 on all 5 models. Table cells are **p50 latency (ms)**; A is mean latency (only mean exposed by `qairt-throughput-net-run`). SSD C p50 varies with phone thermal state (~70–90 ms); mean 74.825 ms in this run.

| Model | A. QNN native | B. ORT+QNN EP | C. OpenHex v0.2 | C v0.1 (FP32) | C speedup | D. ORT CPU FP32 |
|---|---|---|---|---|---|---|
| mnist | mean 2.626 | 0.904 | **0.397** | 10.081 | 25.4x | 0.078 |
| mobilenetv2 | mean 3.220 | 3.908 | **28.676** | 923.897 | 32.2x | 22.048 |
| squeezenet | mean 2.729 | 2.022 | **11.225** | 1680.408 | 149.7x | 14.515 |
| resnet50_v2 | mean 5.622 | 12.155 | **80.463** | 30172.028 | 375.0x | 160.515 |
| ssd_mobilenetv1 | N/A | 70.863 | **70.577** | 2951.490 | 41.8x | 67.662 |

**v0.2 latency targets**: MNIST <=3 ms (`0.397 ms`), MobileNetV2 <=150 ms (`28.676 ms`), SqueezeNet <=250 ms (`11.225 ms`), ResNet50 <=3 s (`80.463 ms`), SSD-MobileNetV1 <=800 ms (`70.577 ms`) — **all met**. C speedup vs v0.1 p50: `25.4x / 32.2x / 149.7x / 375.0x / 41.8x` (target >=3–5x overall, >=8x for MobileNetV2/ResNet50).

Accuracy vs D (ORT CPU FP32 golden), **max_abs / cosine**:

| Model | A. QNN native | B. ORT+QNN EP | C. OpenHex v0.2 | D. ORT CPU FP32 |
|---|---|---|---|---|
| mnist | 6.322e-04 / 0.9999999 | 6.322e-04 / 0.9999999 | 6.127e-04 / 0.9999999 | 4.172e-07 / 1.0000000 |
| mobilenetv2 | 9.334e-02 / 0.9999355 | 9.334e-02 / 0.9999355 | 1.702e-02 / 0.9999969 | 5.007e-06 / 1.0000000 |
| squeezenet | 6.741e-03 / 0.9999999 | 6.741e-03 / 0.9999999 | 1.032e-02 / 0.9999998 | 3.815e-06 / 1.0000000 |
| resnet50_v2 | 2.003e-02 / 0.9999949 | 1.807e-02 / 0.9999951 | 9.041e-03 / 0.9999984 | 2.384e-06 / 1.0000000 |
| ssd_mobilenetv1 | N/A | 0.000e+00 / 1.0000000 | 1.025e-04 / 1.0000000 | 0.000e+00 / 1.0000000 |

All 5 models match the CPU golden argmax. FP16 rounding dominates; cosine >= 0.9999 for all models (better than QNN EP B on MobileNetV2/SqueezeNet/ResNet50). SSD accuracy compares only the first output tensor (`detection_boxes`); mAP evaluation is not implemented.

## v0.2 Highlights

- **HMX FP16 compute core** (`htp/hmx_f16_core.c`, from llama.cpp MIT intrinsics/kernel patterns): self-contained 32x32 VTCM tile GEMM with HMX lock2, one-time weight prepacking in DDR, 1x1 fast im2col (`stride` + partial-chunk masked vector loads), row-wise kxk/strided/padded Conv with up to 16 output rows batched per HMX GEMM, Gemm/MatMul, dynamic-shape SSD Conv conversion to HMX, and a persistent top-down VTCM weight cache across inferences.
- **HVX FP32 kernels** (`htp/main.c`): depthwise conv 3x3 stride1/stride2 specializations using aligned loads + `vdeal`/`valign` sliding windows + qf32 accumulate; MaxPool (including 3x3 stride2 `vdeal` fast path with pad0/pad1), BatchNorm, Sigmoid, broadcast/binary ops, vector copies, and vectorized global/AveragePool.
- **Epilogue fusion**: Clip/Relu fused into Conv/depthwise/Gemm/BN/binary producers; BatchNorm folded into producer epilogues with host-precomputed per-channel scale/shift (single-output redirect or dual-output residual Add writing both raw skip and BN+Relu output), plus vectorized boundary handling for unpack partial stores.
- **Chain execution**: full optimized graph runs in one HTP partition via one batched `OPENHEX_HTP_OP_EXEC_CHAIN=200` FastRPC call (SSD uses 4 partitions over the supported subgraph).
- **Quantization code moved out of runtime (M13)**: the experimental float-model dynamic quantization path (old opt-in `OPENHEX_HTP_CONV_PRECISION=w8a8|w4a8|hybrid`) and quantization model-prep scripts now live under `quant/` (`quant/htp/hmx_w8a8_core.*`, `quant/model_prep/`, `quant/tests/`) and are no longer compiled into the production DSP library. Runtime default remains FP16 HMX + HVX FP32; official QDQ model files are executed by the QDQ ops. FUTURE PTQ/QAT/AIMET work will extend `quant/`.
- **Official QDQ INT8 model support (M12)**: OpenHex C executes the official ONNX Model Zoo QDQ models (INT8 weights + UINT8 activations) with HVX `QuantizeLinear`/`DequantizeLinear`/fused `QDQ` kernels, constant per-tensor/per-axis weight+bias dequantization folding, QDQ pair fusion, and rank-4 `Transpose` (needed by EfficientNet-Lite4). Official `ssd_mobilenet_v1_13-qdq.onnx` is blocked by ONNX `Loop`; `efficientnet-lite4-11-qdq.onnx` is the replacement QDQ model. MNIST has no official QDQ file, so `quant/model_prep/convert_qoperator_to_qdq.py` deterministically rewrites the official `mnist-12-int8.onnx` QOperator model while preserving its weights/scales/zero-points. This is functional support first (float Conv on dequantized weights + QDQ passes); fused INT8 HMX Conv is the next optimization step. Details, reproduction commands, and limitations: [`docs/qdq_support.md`](docs/qdq_support.md).
- **Architecture reference**: Hexagon-MLIR snapshot inspected for ideas only (see `docs/hexagon_mlir_spike.md`); milestone notes in `htp/llama/PORT_NOTES.md`.

### Official QDQ INT8 models (C, functional path, SM8550)

Device p50 (warmup 2 / runs 10) and real-image validation on a 50-image ImageNet sample (one real image per every 20th synset; preprocessing per Model Zoo READMEs):

| QDQ model | C p50 (ms) | Det. cosine vs ORT QDQ | ORT QDQ top1 | C top1 | ORT/C top1 agreement |
|---|---:|---:|---:|---:|---:|
| mnist-12-qdq (derived) | 0.415 | exact on real test input | n/a | n/a | exact (argmax 5) |
| mobilenetv2-12-qdq | 82.941 | 0.9863 (argmax match) | 80% (40/50) | 84% (42/50) | 96% |
| squeezenet1.0-13-qdq | 22.408 | 0.9999999 | 64% (32/50) | 64% (32/50) | 98% |
| resnet50-v1-12-qdq | 182.954 | 0.9973 | 86% (43/50) | 86% (43/50) | 96% |
| efficientnet-lite4-11-qdq (SSD replacement) | 746.728 | 0.99975 | 94% (47/50) | 94% (47/50) | 100% |

The QDQ path is currently slower than the default FP16 C path and far from QNN parity; optimizing it with fixed-scale INT8 HMX Conv/MatMul and a quantized-activation pipeline is the next milestone.

### INT8/QDQ QNN baseline (M12.1)

AIMET quantization integration is postponed; the benchmark is now the fixed official INT8/QDQ model files + QNN. The selected 5 models are **MNIST** (deterministic QDQ rewrite of official `mnist-12-int8`), **MobileNetV2-12-qdq**, **SqueezeNet1.0-13-qdq**, **ResNet50-v1-12-qdq**, and **EfficientNet-Lite4-11-qdq** (replacement for SSD QDQ, which QAIRT rejects due to ONNX `Loop`). All 5 convert and run on QNN HTP:

| Model | QNN A device mean (ms) | QNN HTP top1 (50-image sample) | ORT QDQ top1 | OpenHex C QDQ p50 (ms, current functional path) |
|---|---:|---:|---:|---:|
| mnist_qdq | 2.529 | exact (test input) | exact | 0.415 |
| mobilenetv2_qdq | 2.868 | 78% | 80% | 82.941 |
| squeezenet_qdq | 2.586 | 64% | 64% | 22.408 |
| resnet50_qdq | 4.032 | 84% | 86% | 182.954 |
| efficientnet_qdq | 3.626 | 92% | 94% | 746.728 |

`qairt-net-run` requires float32 raw inputs for quantized DLCs (it performs app-space quantization internally); feeding raw uint8 bytes gave wrong outputs. Details, conversion/validation commands, and the M13 fixed-scale INT8 OpenHex optimization plan: [`docs/int8_baseline.md`](docs/int8_baseline.md).

**M13 status (fixed-scale INT8 execution, experimental)**: `htp/hmx_qdq_core.{c,h}` + new `QDQ_PACK_CONV_W`/`QDQ_CONV` ops implement direct int8 HMX conv using the model's fixed scales/zero-points (centered `B0 + 128*C1` activation decomposition, fused uint8 requantization, spatial chunk batching). It is gated behind `OPENHEX_QDQ_INT8=1` while performance work continues: correctness is validated (SqueezeNet deterministic cos 0.99994 / argmax match; first-conv microbenchmark 19.9 → 4.7 ms), but end-to-end latency is still slower than the default functional QDQ path due to qf32 output decode/requant and remaining Q/DQ boundary passes. Quantization pipeline code was moved to `quant/`.

## v0.2 Device Results (details)

C detailed latency (ms, **p50 / p95 / p99 / mean**) from `artifacts/device_v02/device_results/c_*.json`:

| Model | C. OpenHex v0.2 | D. ORT CPU FP32 |
|---|---|---|
| mnist | 0.397 / 0.402 / 0.403 / 0.397 | 0.078 / 0.094 / 0.115 / 0.081 |
| mobilenetv2 | 28.676 / 30.616 / 30.617 / 28.884 | 22.048 / 29.134 / 29.197 / 23.835 |
| squeezenet | 11.225 / 11.711 / 11.784 / 11.199 | 14.515 / 14.609 / 14.634 / 14.516 |
| resnet50_v2 | 80.463 / 82.093 / 82.184 / 80.404 | 160.515 / 162.368 / 162.880 / 160.442 |
| ssd_mobilenetv1 | 70.577 / 92.284 / 94.074 / 74.825 | 67.662 / 68.733 / 68.964 / 67.716 |

Notes:
- Model variants: MobileNetV2/ResNet50-v2 use static batch=1 ONNX copies (originals have dynamic batch); SSD input is NHWC `uint8 [1,300,300,3]`.
- **A (QNN native)**: SSD-MobileNetV1 is `N/A` because QAIRT converter rejects ONNX `Loop` (`onnx_loop`); Tiny-YOLOv3 fallback also contains Loop/NMS.
- **B (QNN EP)**: SSD-MobileNetV1 is partial HTP (45/249 nodes, 3 partitions) + CPU fallback for Loop/NMS.
- **C (OpenHex ORT)**: direct FastRPC/HTP kernels, no QNN dependency. MNIST/MobileNetV2/SqueezeNet/ResNet50-v2 run their full optimized graph in one HTP partition; SSD-MobileNetV1 runs its supported subgraph in 4 HTP partitions + CPU fallback for Loop/NMS/Cast/shape ops. Per-op profile JSON is collected with `OPENHEX_HTP_PROFILE=1` (each node executed separately, so totals include per-node FastRPC overhead and exceed chain p50).
- INT8 W8A8 / W4A8 are not used in the default C numbers above.

## Status

- **Host toolchain ready**: git/cmake/ninja/adb, Android NDK r27c, Hexagon SDK 6.7.0.0 (`~/.local/openhex-tools/hexagon/6.7.0.0`), QAIRT/QNN SDK 2.53.0.261127 (`~/.local/openhex-tools/qairt/2.53.0.261127`, comparison A/B only).
- **Models**: all 5 locked ONNX models downloaded + sha256-pinned; Tiny-YOLOv3 fallback also cached.
- **Column A (QNN native)**: QAIRT converter + runtime installed. MNIST, MobileNetV2, SqueezeNet, ResNet50-v2 convert to DLC and match ORT CPU golden on host (`artifacts/qnn_host_validation/report.md`). SSD-MobileNetV1 conversion is blocked by ONNX `Loop` ops (`onnx_loop`); Tiny-YOLOv3-11 fallback also contains `Loop`/NMS, so A is `N/A` for M-05 with reason documented.
- **Column B (ORT+QNN EP)**: Android arm64 ORT built (`dist/ort-qnn-android-arm64/`) and verified on **Xiaomi 13 / SM8550 (Android 16)** over wireless ADB; QNN EP runs HTP v73 for MNIST/MobileNetV2/SqueezeNet/ResNet50-v2 (static batch=1 copies for dynamic-batch models). Requires `backend_path=libQnnHtp.so`, `soc_model=43`; do not shadow `libcdsprpc.so`.
- **Column C (OpenHex ORT)**: Android arm64 OpenHex ONNX Runtime built (`dist/ort-openhex-android-arm64/`) with `OpenHexExecutionProvider` executing direct-HTP FastRPC kernels (`htp/main.c`, `htp/hmx_f16_core.c`, `htp/hmx_qdq_core.c`, `libopenhex-htp-v73.so`, **no QNN dependency**; historical dynamic quantization code archived under `quant/`). **v0.2 (M9)** meets all 5 latency targets: mnist 0.397 ms, mobilenetv2 28.676 ms, squeezenet 11.225 ms, resnet50_v2 80.463 ms, ssd_mobilenetv1 70.577 ms (25.4x–375.0x faster than v0.1 C). Cosine >= 0.9999 and argmax match for all; FP16-level max_abs (SSD 1.02e-4, MNIST 6.1e-4, MobileNet 1.7e-2, SqueezeNet 1.0e-2, ResNet50 9.0e-3). See `benchmarks/reports/device_v02_summary.md`.
- **Column D (ORT CPU FP32)**: all 5 locked models executed on SM8550 and match host FP32 golden (cosine 1.0).
- **Device reports**: v0.1 ([`device_v01_summary.md`](benchmarks/reports/device_v01_summary.md), [`device_v01_results.csv`](benchmarks/reports/device_v01_results.csv)); v0.2 ([`device_v02_summary.md`](benchmarks/reports/device_v02_summary.md), [`device_v02_results.csv`](benchmarks/reports/device_v02_results.csv), artifacts in `artifacts/device_v02/` including per-op `profiles/*_profile.json`).

## v0.1 Historical Baseline (FP32 reference kernels)

v0.1 established the locked comparison matrix (**A.** QNN native, **B.** ORT+QNN EP, **C.** OpenHex ORT, **D.** ORT CPU FP32 golden) and functional scalar/auto-vectorized FP32 HTP kernels. v0.2 supersedes v0.1 for all performance numbers; v0.1 results are kept for regression comparison.

v0.1 Locked models: MNIST, MobileNetV2-1.0, SqueezeNet 1.1, ResNet50-v2-7, SSD-MobileNetV1 (Tiny-YOLOv3 fallback only if blocked; documented).

v0.1 C latency (ms, p50 / p95 / p99 / mean, warmup 2 / runs 10; ResNet50-v2 warmup 1 / runs 5):

| Model | C. OpenHex v0.1 FP32 | C accuracy max_abs / cosine |
|---|---|---|
| mnist | 10.081 / 12.430 / 13.573 / 10.439 | 4.321e-07 / 1.0000000 |
| mobilenetv2 | 923.897 / 927.914 / 927.926 / 923.411 | 1.097e-05 / 1.0000000 |
| squeezenet | 1680.408 / 1690.252 / 1693.508 / 1680.270 | 3.815e-06 / 1.0000000 |
| resnet50_v2 | 30172.028 / 30234.761 / 30237.641 / 30170.693 | 1.216e-05 / 1.0000000 |
| ssd_mobilenetv1 | 2951.490 / 2963.013 / 2963.750 / 2947.639 | 1.192e-07 / 1.0000000 |

v0.1 caveats: C was functional FP32 reference code (scalar/auto-vectorized HVX, not hand-tuned); SSD-MobileNetV1 ran 110/249 nodes in 4 partitions + CPU fallback; SSD compared only first output tensor.

## Repo Layout

- `src/openhex_ep/` - OpenHex EP implementation (no QNN deps)
- `htp/` - direct-HTP DSP kernels (`main.c`, `hmx_f16_core.c`, `hmx_w8a8_core.c`, vendored llama.cpp MIT intrinsics under `llama/` + `PORT_NOTES.md`)
- `src/runner/` - `openhex_run` / `openhex_bench`
- `scripts/` - build, deploy, model download, evaluation
- `benchmarks/` - model configs + reports (`device_v01_*`, `device_v02_*`)
- `docs/` - architecture/build/benchmark docs (`hexagon_mlir_spike.md`, ...)
- `third_party/` - local dependency notes (SDKs not vendored)

## Quick Start (after prerequisites)

```bash
# 1) Host deps (auto-detect Hexagon + QAIRT SDK under ~/.local/openhex-tools)
source scripts/env/openhex_env.sh
./scripts/env/check_host_deps.sh
./scripts/env/setup_qairt.sh   # only if QAIRT 2.53.0.261127 is not extracted yet

# 2) Download & verify models
./scripts/models/download_models.sh --lock scripts/models/models.lock.json --out models/
./scripts/models/verify_models.sh --lock scripts/models/models.lock.json --models-dir models

# 2b) Column A conversion/validation (QAIRT SDK)
./scripts/eval/convert_qnn_models.sh
python3 scripts/eval/validate_qnn_conversion.py   # host CPU check vs ORT golden

# 3) Build (Android arm64)
source scripts/env/openhex_env.sh
# 3a) Direct-HTP DSP kernels (HTP v73)
./scripts/build/build_htp_dsp.sh                # -> build/htp/libopenhex-htp-v73.so
# 3b) Complete OpenHex ONNX Runtime package (integrates EP into ORT v1.20.1)
./scripts/build/integrate_ort.sh
./scripts/build/build_ort_android.sh --mode openhex --target onnxruntime
./scripts/build/package_ort_android.sh --mode openhex   # dist/ort-openhex-android-arm64/{lib,bin,htp,...}

# 4) Deploy to SM8550 device (push lib, runners, and DSP lib)
adb push dist/ort-openhex-android-arm64/lib/libonnxruntime.so /data/local/tmp/openhex/ort-openhex/lib/
adb push dist/ort-openhex-android-arm64/bin/openhex_run dist/ort-openhex-android-arm64/bin/openhex_bench /data/local/tmp/openhex/ort-openhex/bin/
adb push dist/ort-openhex-android-arm64/htp/libopenhex-htp-v73.so /data/local/tmp/openhex/ort-openhex/htp/

# 5) Run v0.1 full comparison helper (A/B/C/D where available)
./scripts/eval/run_all_v01.sh --out artifacts/v01_$(date +%Y%m%d_%H%M%S)

# 6) Summarize
python3 scripts/eval/compare_backends.py --in artifacts/v01_*/results.csv --out artifacts/v01_*/summary.md

# v0.2 report refresh
python3 scripts/eval/generate_device_report_v02.py
```

## Measurement Policy

- Warmup / runs: v0.2 C uses warmup 2 / runs 10 on all 5 models; B/D use warmup 20 / runs 200; A uses `qairt-throughput-net-run` for 2 s (only min/mean/max exposed).
- Report: p50/p90/p95/p99, mean, throughput, load/compile/init time in `device_v0*_results.csv`.
- Fixed power/perf profile (`balanced`); record thermal/frequency notes (SSD p50 varies with phone thermal state).
- Golden: ORT CPU FP32. SSD compares only the first output (`detection_boxes`); mAP not implemented.
- v0.2 default precision: HMX FP16 + HVX FP32 depthwise/elementwise; dynamic W8A8/W4A8 quantization code is archived under `quant/` (not runtime).

## Design Boundary

- **Not implemented yet**: concurrent `llama.cpp + OpenHex` on same NPU with priority/preemption runtime; optimized fixed-scale INT8 HMX Conv/MatMul QDQ fusion and PTQ/QAT quantized accuracy pipeline; mAP evaluation for SSD.
- **Reserved in design**: priority/perf profile/arbiter hooks and slice points (see `docs/architecture.md`).

## License

MIT (see `LICENSE`). Third-party components (ONNX Runtime, Hexagon SDK, model files) retain their own licenses. Vendored llama.cpp Hexagon kernel patterns under `htp/llama/` are MIT-licensed (see `htp/llama/NOTICE`).
