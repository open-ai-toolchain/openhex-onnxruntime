# OpenHex ONNX Runtime

**OpenHex** (Open-Hex) is a **direct Hexagon NPU Execution Provider for ONNX Runtime**.

- **No QNN dependency**: OpenHex calls the Hexagon NPU SDK / HTP / FastRPC path directly.
- **Goal (v0.1)**: run 5 models end-to-end on SM8550 (HTP v73), compare against QNN and ORT CPU, and publish a reproducible package.
- **Form factor**: a complete ONNX Runtime package/build that customers can use independently (OpenHex ONNX Runtime).

> This project is not affiliated with or endorsed by Qualcomm. "Hexagon" is used as a descriptive platform reference.

## v0.1 Scope

**Must-run comparison models (locked):**
1. MNIST
2. MobileNetV2-1.0
3. SqueezeNet 1.1
4. ResNet50-v2-7
5. SSD-MobileNetV1 (fallback: Tiny-YOLOv3, only if blocked; must be documented)

**Comparison matrix (locked):**
- **A. QNN (native QNN SDK direct run)**
- **B. ONNX Runtime + QNN EP** (main ORT-to-ORT baseline)
- **C. OpenHex ONNX Runtime** (this project)
- **D. ONNX Runtime + CPU EP (FP32)** (**golden**, correctness + perf baseline)

## Status

- **Host toolchain ready**: git/cmake/ninja/adb, Android NDK r27c, Hexagon SDK 6.7.0.0 (`~/.local/openhex-tools/hexagon/6.7.0.0`), QAIRT/QNN SDK 2.53.0.261127 (`~/.local/openhex-tools/qairt/2.53.0.261127`, comparison A/B only).
- **Models**: all 5 locked ONNX models downloaded + sha256-pinned; Tiny-YOLOv3 fallback also cached.
- **Column A (QNN native)**: QAIRT converter + runtime installed. MNIST, MobileNetV2, SqueezeNet, ResNet50-v2 convert to DLC and match ORT CPU golden on host (`artifacts/qnn_host_validation/report.md`). SSD-MobileNetV1 conversion is blocked by ONNX `Loop` ops (`onnx_loop`); Tiny-YOLOv3-11 fallback also contains `Loop`/NMS, so A is `N/A` for M-05 with reason documented.
- **Column B (ORT+QNN EP)**: Android arm64 ORT built (`dist/ort-qnn-android-arm64/`) and verified on **Xiaomi 13 / SM8550 (Android 16)** over wireless ADB; QNN EP runs HTP v73 for MNIST/MobileNetV2/SqueezeNet/ResNet50-v2 (static batch=1 copies for dynamic-batch models). Requires `backend_path=libQnnHtp.so`, `soc_model=43`; do not shadow `libcdsprpc.so`.
- **Column C (OpenHex ORT)**: Android arm64 OpenHex ONNX Runtime built (`dist/ort-openhex-android-arm64/`) with `OpenHexExecutionProvider` executing direct-HTP FastRPC kernels (`htp/main.c`, `htp/hmx_f16_core.c`, `htp/hmx_w8a8_core.c`, `libopenhex-htp-v73.so`, **no QNN dependency**). **v0.2 (M8)**: self-contained HMX FP16 tile GEMM/Conv core (from llama.cpp MIT intrinsics/kernel patterns), one-time weight prepacking + persistent VTCM weight cache, 1x1 and row-wise kxk/strided/padded Conv with multi-row HMX batching, Gemm, dynamic-shape SSD Convs, HVX FP32 depthwise (3x3 stride1/2 specialized), MaxPool, BatchNorm, Sigmoid, broadcast/binary ops, vector copies and global AveragePool. Clip/Relu epilogues are fused into Conv/depthwise/Gemm/BN/binary producers; BatchNorm is folded into producer epilogues (including dual-output residual Add); default partitions execute through one batched chain RPC. **All 5 latency targets are met**: mnist **0.371 ms**, mobilenetv2 **30.110 ms**, squeezenet **11.604 ms**, resnet50_v2 **80.092 ms**, ssd_mobilenetv1 **89.755 ms** (27.1x–376.7x faster than v0.1 C). Cosine >= 0.9999 and argmax match for all; FP16-level max_abs (SSD 1.02e-4, MNIST 6.1e-4, MobileNet 1.7e-2, SqueezeNet 1.0e-2, ResNet50 9.0e-3). INT8 W8A8 / W4A8 packed-weight paths are integrated as opt-in (`OPENHEX_HTP_CONV_PRECISION=w8a8|w4a8`; default remains FP16 HMX); W8A8 MobileNetV2 cosine 0.99673 / SqueezeNet 0.99976, W4A8 still fails accuracy and stays experimental. See `benchmarks/reports/device_v02_summary.md`.
- **Column D (ORT CPU FP32)**: all 5 locked models executed on SM8550 and match host FP32 golden (cosine 1.0).
- **Device reports**: v0.1 (`benchmarks/reports/device_v01_summary.md` + `device_v01_results.csv`), v0.2 (`benchmarks/reports/device_v02_summary.md` + `device_v02_results.csv`, artifacts in `artifacts/device_v02/` including per-op profile JSON). On-device A/B/C/D: A 4/5 (SSD blocked by ONNX Loop), B QNN EP 4 full-HTP + SSD partial 45/249 nodes, C 4 full-HTP + SSD partial 110/249 nodes (v0.1 FP32; v0.2 HMX FP16), D 5/5.

## v0.1 Device Results (Xiaomi 13 / SM8550 / HTP v73)

Full report and JSON/CSV artifacts: [`benchmarks/reports/device_v01_summary.md`](benchmarks/reports/device_v01_summary.md), [`benchmarks/reports/device_v01_results.csv`](benchmarks/reports/device_v01_results.csv).  
Latency cells are **p50 / p95 / p99 / mean (ms)**. A uses `qairt-throughput-net-run` 2 s (only mean exposed); B/D use warmup 20 / runs 200; C uses warmup 2 / runs 10 (ResNet50-v2 warmup 1 / runs 5) because its unoptimized FP32 HTP kernels are much slower than QNN HTP. A/B precision = HTP FP16 default, C = HTP FP32, D = CPU FP32 golden.

| Model | A. QNN native | B. ORT+QNN EP | C. OpenHex ORT | D. ORT CPU FP32 |
|---|---|---|---|---|
| mnist | mean 2.626 (381 fps) | 0.904 / 1.528 / 1.846 / 0.995 | 10.081 / 12.430 / 13.573 / 10.439 | 0.078 / 0.094 / 0.115 / 0.081 |
| mobilenetv2 | mean 3.220 (310 fps) | 3.908 / 4.600 / 5.182 / 3.682 | 923.897 / 927.914 / 927.926 / 923.411 | 22.048 / 29.134 / 29.197 / 23.835 |
| squeezenet | mean 2.729 (366 fps) | 2.022 / 2.932 / 3.560 / 2.152 | 1680.408 / 1690.252 / 1693.508 / 1680.270 | 14.515 / 14.609 / 14.634 / 14.516 |
| resnet50_v2 | mean 5.622 (178 fps) | 12.155 / 16.074 / 16.700 / 12.090 | 30172.028 / 30234.761 / 30237.641 / 30170.693 | 160.515 / 162.368 / 162.880 / 160.442 |
| ssd_mobilenetv1 | N/A | 70.863 / 72.027 / 72.535 / 70.894 | 2951.490 / 2963.013 / 2963.750 / 2947.639 | 67.662 / 68.733 / 68.964 / 67.716 |

Accuracy vs D (ORT CPU FP32 golden), **max_abs / cosine**:

| Model | A. QNN native | B. ORT+QNN EP | C. OpenHex ORT | D. ORT CPU FP32 |
|---|---|---|---|---|
| mnist | 6.322e-04 / 0.9999999 | 6.322e-04 / 0.9999999 | 4.321e-07 / 1.0000000 | 4.172e-07 / 1.0000000 |
| mobilenetv2 | 9.334e-02 / 0.9999355 | 9.334e-02 / 0.9999355 | 1.097e-05 / 1.0000000 | 5.007e-06 / 1.0000000 |
| squeezenet | 6.741e-03 / 0.9999999 | 6.741e-03 / 0.9999999 | 3.815e-06 / 1.0000000 | 3.815e-06 / 1.0000000 |
| resnet50_v2 | 2.003e-02 / 0.9999949 | 1.807e-02 / 0.9999951 | 1.216e-05 / 1.0000000 | 2.384e-06 / 1.0000000 |
| ssd_mobilenetv1 | N/A | 0.000e+00 / 1.0000000 | 1.192e-07 / 1.0000000 | 0.000e+00 / 1.0000000 |

Key caveats:
- **A (QNN native)**: SSD-MobileNetV1 is `N/A` because QAIRT converter rejects ONNX `Loop` (`onnx_loop`); Tiny-YOLOv3 fallback also contains Loop/NMS.
- **B (QNN EP)**: SSD-MobileNetV1 is partial HTP (45/249 nodes, 3 partitions) + CPU fallback for Loop/NMS.
- **C (OpenHex ORT)**: direct FastRPC/HTP FP32 kernels, no QNN dependency. MNIST/MobileNetV2/SqueezeNet/ResNet50-v2 run their full optimized graph in one HTP partition; SSD-MobileNetV1 runs 110/249 nodes in 4 partitions (86/15/8/1) + CPU fallback for Loop/NMS/Cast/shape ops. C is functional FP32 reference code (scalar/auto-vectorized HVX, not hand-tuned), so its latency is not competitive with QNN HTP.
- **SSD accuracy**: compares only the first output tensor (`detection_boxes`); mAP evaluation is not implemented in v0.1.
- Model variants: MobileNetV2/ResNet50-v2 use static batch=1 ONNX copies (originals have dynamic batch); SSD input is NHWC `uint8 [1,300,300,3]`.

## v0.2 Device Results (Xiaomi 13 / SM8550 / HTP v73)

Full report: [`benchmarks/reports/device_v02_summary.md`](benchmarks/reports/device_v02_summary.md), [`benchmarks/reports/device_v02_results.csv`](benchmarks/reports/device_v02_results.csv), raw JSON/dumps `artifacts/device_v02/`, per-op profile JSON `artifacts/device_v02/profiles/`. C v0.2 = HMX FP16 conv/gemm + HVX FP32 depthwise/elementwise with epilogue fusion and chain RPC; C uses warmup 2 / runs 10 on all 5 models. Table cells are **p50 latency (ms)** (A is mean; SSD C p50 varies ~71–90 ms with phone thermal state, mean 89.672 ms in this run).

| Model | A. QNN native | B. ORT+QNN EP | C. OpenHex v0.2 | C v0.1 (FP32) | C speedup | D. ORT CPU FP32 |
|---|---|---|---|---|---|---|
| mnist | mean 2.626 | 0.904 | **0.371** | 10.081 | 27.1x | 0.078 |
| mobilenetv2 | mean 3.220 | 3.908 | **30.110** | 923.897 | 30.7x | 22.048 |
| squeezenet | mean 2.729 | 2.022 | **11.604** | 1680.408 | 144.8x | 14.515 |
| resnet50_v2 | mean 5.622 | 12.155 | **80.092** | 30172.028 | 376.7x | 160.515 |
| ssd_mobilenetv1 | N/A | 70.863 | **89.755** | 2951.490 | 32.9x | 67.662 |

Accuracy vs D (max_abs / cosine): mnist 6.13e-4 / 0.9999999; mobilenetv2 1.70e-2 / 0.9999969; squeezenet 1.03e-2 / 0.9999998; resnet50_v2 9.04e-3 / 0.9999984; ssd_mobilenetv1 (first output) 1.02e-4 / 1.0000000. All argmax match. v0.2 latency targets (MNIST <=3 ms, MobileNetV2 <=150 ms, SqueezeNet <=250 ms, ResNet50 <=3 s, SSD <=800 ms) are all met with large margin. INT8 W8A8 / W4A8 paths are opt-in via `OPENHEX_HTP_CONV_PRECISION` (default FP16 HMX).

## Repo Layout

- `src/openhex_ep/` - OpenHex EP implementation (no QNN deps)
- `src/runner/` - `openhex_run` / `openhex_bench`
- `scripts/` - build, deploy, model download, evaluation
- `benchmarks/` - model configs + report templates
- `docs/` - architecture/build/benchmark docs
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

# 5) Run v0.1 full comparison (A/B/C/D where available)
./scripts/eval/run_all_v01.sh --out artifacts/v01_$(date +%Y%m%d_%H%M%S)

# 6) Summarize
python3 scripts/eval/compare_backends.py --in artifacts/v01_*/results.csv --out artifacts/v01_*/summary.md
```

## Measurement Policy (v0.1)

- Warmup: 20, measured runs: 200 for B/D; A uses `qairt-throughput-net-run` 2 s duration; C uses warmup 2 / runs 10 (ResNet50 warmup 1 / runs 5) because its unoptimized FP32 HTP kernels are much slower than QNN HTP
- Report: p50/p90/p95/p99, mean, throughput, load/compile/init time
- Fixed power/perf mode; record thermal/frequency notes
- Golden: ORT CPU FP32
- C accuracy matches D: max_abs <= 1.2e-5, cosine >= 0.9999999999 (SSD compares first output only; mAP not implemented)

## Design Boundary (v0.1)

- **Not implemented in v0.1**: concurrent `llama.cpp + OpenHex` on same NPU with priority/preemption runtime.
- **Reserved in design**: priority/perf profile/arbiter hooks and slice points (see `docs/architecture.md`).

## License

MIT (see `LICENSE`). Third-party components (ONNX Runtime, Hexagon SDK, model files) retain their own licenses.
