# OpenHex ONNX Runtime — v0.3 (Fixed-Scale INT8/QDQ)

**OpenHex** (Open-Hex) is a **direct Hexagon NPU Execution Provider for ONNX Runtime**.

- **No QNN dependency**: OpenHex calls the Hexagon NPU SDK / HTP / FastRPC path directly.
- **v0.3 goal**: optimize execution of **fixed official 8-bit QDQ models** (INT8 weights +
  UINT8 activations) with a fused fixed-scale INT8 path, gated by
  `OPENHEX_QDQ_INT8=1`, and report complete A/B/C/D latency and accuracy on the same
  quantized models and precision.
- **Form factor**: a complete ONNX Runtime package/build that customers can use
  independently (OpenHex ONNX Runtime).

> This project is not affiliated with or endorsed by Qualcomm. "Hexagon" is used as a
> descriptive platform reference.

## v0.3 Results (Xiaomi 13 / SM8550 / HTP v73)

All rows use the **same 8-bit quantized QDQ ONNX model** and precision. Lower is better.
A exposes only mean latency (`qairt-throughput-net-run`, no p50); B/C/D show p50
(warmup 10 / runs 50, 3 independent processes, median-of-p50s).

| Model (8-bit QDQ) | A. QNN native (mean) | B. ORT+QNN EP (p50) | C. OpenHex v0.3 (p50) | D. ORT CPU EP (p50) | C vs A |
|---|---:|---:|---:|---:|---:|
| MNIST (derived QDQ) | 2.537 ms | 0.910 ms | **0.252 ms** | 0.046 ms | C 10.1x faster |
| MobileNetV2-12 | 2.848 ms | 2.398 ms | **3.477 ms** | 4.916 ms | C 1.22x slower |
| SqueezeNet1.0-13 | 2.595 ms | 1.886 ms | **2.608 ms** | 3.278 ms | parity (1.005x) |
| ResNet50-v1-12 | 4.035 ms | 8.264 ms | **7.223 ms** | 31.639 ms | C 1.79x slower |
| EfficientNet-Lite4-11 | 3.682 ms | 4.954 ms | **7.949 ms** | 16.253 ms | C 2.16x slower |

- **All five OpenHex C latencies are single-digit milliseconds** (0.252–7.949 ms p50).
- **MNIST and SqueezeNet meet or beat QNN A**; **MobileNetV2, ResNet50 and
  EfficientNet-Lite4 are still above QNN A** (1.22x–2.16x). They are not claimed as
  parity.
- **Accuracy** (50-image real ImageNet sample, same QDQ models): C top-1
  42/50 MobileNetV2, 32/50 SqueezeNet, 43/50 ResNet50, 46/50 EfficientNet-Lite4;
  MNIST matches ORT CPU exactly on the official test input (`max_abs = 0`). Details in
  [`docs/v0.3_int8_report.md`](docs/v0.3_int8_report.md),
  [`benchmarks/reports/device_v03_summary.md`](benchmarks/reports/device_v03_summary.md),
  [`benchmarks/reports/device_v03_results.csv`](benchmarks/reports/device_v03_results.csv).

## Quick Start — build OpenHex ONNX Runtime and run on Xiaomi 13

Prerequisites (once): Android NDK r27c, Hexagon SDK 6.7.0.0, ONNX Runtime v1.20.1 source
at `~/openhex-src/onnxruntime`, adb-connected Xiaomi 13 (SM8550 / HTP v73). QAIRT/QNN is
needed **only** for columns A/B; OpenHex C has zero QNN dependency. See
[`docs/build.md`](docs/build.md) for host setup.

```bash
cd /path/to/openhex-onnxruntime
source scripts/env/openhex_env.sh

# 1) Download official 8-bit/QDQ ONNX files (sha256-verified) and prepare static batch=1 artifacts
./scripts/models/download_qdq_models.sh --prepare
# downloads/quant_models/*.onnx
# artifacts/quant_models/{mnist-12-qdq,mobilenetv2-12-qdq,squeezenet1.0-13-qdq,resnet50-v1-12-qdq,efficientnet-lite4-11-qdq}-static.onnx

# 2) Build direct-HTP DSP library (SM8550 / HTP v73)
./scripts/build/build_htp_dsp.sh                 # -> build/htp/libopenhex-htp-v73.so

# 3) Integrate OpenHex EP into the ORT source tree
./scripts/build/integrate_ort.sh                 # -> ~/openhex-src/onnxruntime-openhex

# 4) Build the complete ORT shared library
./scripts/build/build_ort_android.sh --mode openhex --target onnxruntime --jobs 10

# 5) Package a directly usable ORT dist + CLI runners
./scripts/build/package_ort_android.sh --mode openhex
# -> dist/ort-openhex-android-arm64/{lib/libonnxruntime.so, bin/openhex_bench, bin/openhex_run, htp/libopenhex-htp-v73.so, include/, ...}
```

Deploy and run on Xiaomi 13:

```bash
source scripts/env/openhex_env.sh
DIST=dist/ort-openhex-android-arm64
adb shell 'mkdir -p /data/local/tmp/openhex/ort-openhex/{lib,bin,htp} /data/local/tmp/openhex/models'
adb push $DIST/lib/libonnxruntime.so /data/local/tmp/openhex/ort-openhex/lib/
adb push $DIST/bin/openhex_run $DIST/bin/openhex_bench /data/local/tmp/openhex/ort-openhex/bin/
adb push $DIST/htp/libopenhex-htp-v73.so /data/local/tmp/openhex/ort-openhex/htp/
adb push artifacts/quant_models/*-static.onnx /data/local/tmp/openhex/models/

adb shell 'cd /data/local/tmp/openhex/ort-openhex && \
  export LD_LIBRARY_PATH=$PWD/lib \
         ADSP_LIBRARY_PATH="$PWD/htp;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp" \
         OPENHEX_QDQ_INT8=1 && \
  ./bin/openhex_bench \
    --model /data/local/tmp/openhex/models/mobilenetv2-12-qdq-static.onnx \
    --ep openhex --warmup 10 --runs 50 --output-json /tmp/c.json'
```

`openhex_bench` prints and saves JSON with `latency_p50_ms`, `latency_p90_ms`,
`latency_p95_ms`, `latency_p99_ms`, `latency_mean_ms`, `throughput_fps`, and `load_ms`.
Repeat 3 fresh processes and take the median p50. For D (ORT CPU EP), the same package
with `--ep cpu` and `LD_LIBRARY_PATH=$PWD/lib` (no `OPENHEX_QDQ_INT8`). For B (ORT+QNN
EP), use the `ort-qnn` package with QNN libs/skel and `--ep qnn`; for A, run
`./scripts/eval/convert_qnn_qdq_models.sh` and `./scripts/eval/run_qnn_native.sh
--mode device`. Full commands for all four columns are in
[`docs/v0.3_int8_report.md`](docs/v0.3_int8_report.md#6-quick-start--build-openhex-onnx-runtime-and-run-on-xiaomi-13).

## Model, quantization, download and preprocessing

The five locked 8-bit models are official ONNX Model Zoo classifiers; MNIST has no
official QDQ file and is derived deterministically from the official
`mnist-12-int8.onnx` QOperator model. All are **INT8 symmetric weights** (per-channel /
per-tensor, zero point 0) and **UINT8 affine activations** (per-tensor scalar scale and
zero point), with INT32 biases and explicit `QuantizeLinear`/`DequantizeLinear` nodes.

| Model | Official source file | Input | Preprocessing |
|---|---|---|---|
| MNIST | `mnist-12-int8.onnx` → deterministic QDQ rewrite | `Input3 [1,1,28,28]` NCHW | 28x28 grayscale MNIST float32 |
| MobileNetV2-12 | `mobilenetv2-12-qdq.onnx` | `input [1,3,224,224]` NCHW | RGB, resize shorter 256, center crop 224, /255, mean `[0.485,0.456,0.406]` std `[0.229,0.224,0.225]` |
| SqueezeNet1.0-13 | `squeezenet1.0-13-qdq.onnx` | `data_0 [1,3,224,224]` NCHW | BGR, resize shorter 256, center crop 224, subtract `[104,117,123]` |
| ResNet50-v1-12 | `resnet50-v1-12-qdq.onnx` | `data [1,3,224,224]` NCHW | RGB, resize shorter 256, center crop 224, /255, ImageNet mean/std |
| EfficientNet-Lite4-11 | `efficientnet-lite4-11-qdq.onnx` | `images:0 [1,224,224,3]` NHWC | RGB, resize shorter 256, center crop 224, `pixel/127.5 - 1` |

- Download/checksum lock: [`scripts/models/qdq_models.lock.json`](scripts/models/qdq_models.lock.json);
  script: [`scripts/models/download_qdq_models.sh`](scripts/models/download_qdq_models.sh).
- Static batch=1 preparation: `quant/model_prep/prepare_qdq_models.py` (MNIST rewrite via
  `convert_qoperator_to_qdq.py`; freezes batch for MobileNetV2/ResNet50; ORT basic
  optimization + shape inference). Outputs and SHA-256 are listed in
  [`docs/v0.3_int8_report.md`](docs/v0.3_int8_report.md#2-locked-5-models-information-quantization-and-preprocessing).
- Official `ssd_mobilenet_v1_13-qdq.onnx` is blocked by ONNX `Loop`;
  EfficientNet-Lite4-11 QDQ is the locked replacement.

## v0.3 Highlights

- **Fixed-scale INT8/QDQ runtime** (`OPENHEX_QDQ_INT8=1`) in
  `htp/hmx_qdq_core.{c,h}`, `htp/main.c`, and
  `src/openhex_ep/htp/ort_htp_plan.cc`:
  - planner fuses `DequantizeLinear(UINT8 act) → Conv/MatMul(INT8 weights) →
    QuantizeLinear` into direct INT8 HMX ops; activations stay UINT8 between quantized
    layers;
  - exact `q_x - zp_x = B0 + 128*C1` activation decomposition for HMX special-math
    fixed-point accumulation, per-channel scale/bias tables, folded UINT8 requantization;
  - fused residual Add (+Relu) chains with int16 VTCM tail, fused depthwise conv,
    MatMul classifier fusion, quantized MaxPool/Concat/GAP/Reshape/Transpose plumbing;
  - tap-major blocked packing, cached input/output spans, VTCM weight cache, parallel
    HVX workers, per-chain HMX locking, prebuilt `EXEC_CHAIN` descriptors;
  - speedups M13→M20: fixed-scale INT8 execution is now single-digit ms on all 5 models.
- **M20 correctness fix**: `QDQ_COPY_U8` converts blocked HMX layout to NCHW linear
  before reshape/requantize; MNIST `MaxPool→Reshape→MatMul` now matches ORT CPU exactly.
- **Default path preserved**: without `OPENHEX_QDQ_INT8=1`, the functional float-QDQ
  path remains intact. Quantization algorithms are unchanged and quantization/model-prep
  code lives under `quant/`; AIMET is still postponed.
- **Runtime isolation**: OpenHex runtime has no QNN headers/libs; QNN tooling stays
  under `scripts/eval/` for A/B comparison only.
- **Documentation**: full model/quantization details, reproducible Xiaomi 13 protocol,
  A/B/C/D tables, accuracy, build/run steps and gap analysis in
  [`docs/v0.3_int8_report.md`](docs/v0.3_int8_report.md).

## Repository layout

- `src/openhex_ep/` — OpenHex EP implementation (no QNN deps)
- `htp/` — direct-HTP DSP kernels (`main.c`, `hmx_f16_core.c`, `hmx_qdq_core.*`,
  vendored llama.cpp MIT intrinsics under `llama/` + `PORT_NOTES.md`)
- `src/runner/` — `openhex_run` / `openhex_bench`
- `quant/` — quantization model-prep and archived quantization kernels/tests
- `scripts/` — build, deploy, model download/prep, evaluation
- `benchmarks/` — configs + reports (`device_v01_*`, `device_v02_*`, `device_v03_*`)
- `docs/` — detailed docs (`v0.3_int8_report.md`, `build.md`, `qdq_support.md`,
  `int8_baseline.md`, `qnn_comparison.md`, ...)
- `third_party/` — dependency notes (SDKs not vendored)

## Previous milestones (historical)

- v0.2: optimized HMX FP16 / HVX FP32 kernels for 5 FP32/FP16 models; reports
  [`device_v02_summary.md`](benchmarks/reports/device_v02_summary.md),
  [`device_v02_results.csv`](benchmarks/reports/device_v02_results.csv).
- v0.1: locked A/B/C/D methodology and FP32 reference kernels; reports
  [`device_v01_summary.md`](benchmarks/reports/device_v01_summary.md).
- QDQ support/detail history: [`docs/qdq_support.md`](docs/qdq_support.md),
  [`docs/int8_baseline.md`](docs/int8_baseline.md),
  [`docs/qnn_comparison.md`](docs/qnn_comparison.md),
  [`docs/qnn_native_analysis.md`](docs/qnn_native_analysis.md).

## Measurement policy

- Same device (Xiaomi 13 / SM8550 / HTP v73), same 8-bit QDQ model files, same
  preprocessing and inputs for A/B/C/D; balanced performance profile.
- A: `qairt-throughput-net-run` 2 s (min/mean/max only, no p50). B/C/D:
  `openhex_bench` warmup 10 / runs 50 × 3 processes (median p50; ranges recorded).
- Latency inputs: deterministic synthetic float32 generated identically in
  `run_qnn_native.sh` and `openhex_bench`. Accuracy inputs: 50-image real ImageNet
  sample (`EliSchwartz/imagenet-sample-images`, every 20th synset image) with
  model-specific preprocessing; public sample is directional, not a full 50k validation.
- Report p50/p90/p95/p99, mean, throughput, and load/init time where available; keep
  unavailable A percentile cells explicitly blank. Thermal/frequency variance is
  recorded via ranges.

## Design boundaries

- **Not implemented yet**: concurrent `llama.cpp + OpenHex` priority/preemption
  runtime; full 50k ImageNet validation; AIMET PTQ/QAT pipeline; further latency
  optimization to close remaining MobileNetV2/ResNet50/EfficientNet gaps vs QNN A.
- **Reserved in design**: priority/perf-profile/arbiter hooks and slice points (see
  [`docs/architecture.md`](docs/architecture.md)).

## License

MIT (see `LICENSE`). Third-party components (ONNX Runtime, Hexagon SDK, model files)
retain their own licenses. Vendored llama.cpp Hexagon kernel patterns under `htp/llama/`
are MIT-licensed (see `htp/llama/NOTICE`).
