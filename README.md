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
- **Column C (OpenHex ORT)**: Android arm64 OpenHex ONNX Runtime built (`dist/ort-openhex-android-arm64/`) with `OpenHexExecutionProvider` registered, but **HTP kernels are still pending T-010**; device runs currently fall back to CPU EP and C is reported as N/A.
- **Column D (ORT CPU FP32)**: all 5 locked models executed on SM8550 and match host FP32 golden (cosine 1.0).
- **Device report**: `benchmarks/reports/device_v01_summary.md` + `device_v01_results.csv` (A/B/C/D, with blockers documented). On-device B/C/A summary: A 4/5 (SSD blocked by ONNX Loop), B QNN EP 4 full-HTP + SSD partial 45/249 nodes, C N/A (T-010), D 5/5.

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
export ANDROID_NDK=/path/to/android-ndk
export HEXAGON_SDK_ROOT=/path/to/hexagon-sdk
export ORT_ROOT=/path/to/onnxruntime-android-arm64
./scripts/build/build_openhex_android.sh --api 31

# 4) Package & deploy
./scripts/build/package_android.sh --build-dir build/android-arm64 --out dist/android-arm64
./scripts/device/deploy_adb.sh --dist dist/android-arm64

# 5) Run v0.1 full comparison (A/B/C/D where available)
./scripts/eval/run_all_v01.sh --out artifacts/v01_$(date +%Y%m%d_%H%M%S)

# 6) Summarize
python3 scripts/eval/compare_backends.py --in artifacts/v01_*/results.csv --out artifacts/v01_*/summary.md
```

## Measurement Policy (v0.1)

- Warmup: 20, measured runs: 200
- Report: p50/p90/p95/p99, mean, throughput, RSS peak, load/compile/init time
- Fixed power/perf mode; record thermal/frequency notes
- Golden: ORT CPU FP32

## Design Boundary (v0.1)

- **Not implemented in v0.1**: concurrent `llama.cpp + OpenHex` on same NPU with priority/preemption runtime.
- **Reserved in design**: priority/perf profile/arbiter hooks and slice points (see `docs/architecture.md`).

## License

MIT (see `LICENSE`). Third-party components (ONNX Runtime, Hexagon SDK, model files) retain their own licenses.
