# OpenHex C support for official QDQ quantized models (M12 → v0.3)

> **v0.3 update:** OpenHex C now executes these five 8-bit QDQ models through a
> **fixed-scale INT8 runtime** (`OPENHEX_QDQ_INT8=1`): fused INT8 HMX Conv/MatMul and
> depthwise Conv, UINT8 quantized plumbing (MaxPool/Concat/GAP/Reshape/Transpose),
> fused residual Add (+Relu), and direct uint8 requantization. Latency on Xiaomi 13
> (p50): MNIST 0.252 ms, MobileNetV2 3.477 ms, SqueezeNet 2.608 ms, ResNet50 7.223 ms,
> EfficientNet-Lite4 7.949 ms. Full A/B/C/D tables, accuracy, model/quantization details,
> download/preprocessing and Quick Start are in
> [`docs/v0.3_int8_report.md`](v0.3_int8_report.md). The default float-graph QDQ path
> remains intact when `OPENHEX_QDQ_INT8` is not set. M20 fixed `QDQ_COPY_U8` layout for
> blocked tensors (MNIST reshape→MatMul) so MNIST matches ORT CPU exactly on the official
> test input. The M12 notes below are kept as historical implementation context.

## v0.3 fixed-scale INT8/QDQ summary

- Planner (`src/openhex_ep/htp/ort_htp_plan.cc`) fuses
  `DequantizeLinear(UINT8 activation) → Conv/MatMul(INT8 weights) → QuantizeLinear` and
  keeps activations UINT8 between quantized ops.
- DSP kernels (`htp/hmx_qdq_core.{c,h}`, `htp/main.c`) use fixed model scales/zero
  points with exact `q_x - zp_x = B0 + 128*C1` HMX special-math decomposition,
  per-channel scale/bias tables, folded requantization, tap-major blocked packing,
  VTCM weight cache, fused Add/Relu chains, and fast decode/pool/depthwise paths.
- Quantized plumbing ops: MaxPool, Concat, GlobalAveragePool, Reshape/Flatten/Squeeze
  copy, Transpose; NHWC EfficientNet input Transpose; blocked↔NCHW conversion at
  boundaries. Blocked `QDQ_COPY_U8` inputs are converted to NCHW before reshape (M20).
- Gating: `OPENHEX_QDQ_INT8=1` enables fixed-scale INT8 execution; default stays the
  functional float-QDQ path. Quantization algorithms unchanged; model-prep code under
  `quant/`; runtime has no QNN dependency.
- Model download/checksum lock: `scripts/models/qdq_models.lock.json` +
  `scripts/models/download_qdq_models.sh --prepare`. Prepared static artifacts and
  SHA-256: see `docs/v0.3_int8_report.md`.

## M12 historical notes (functional float-QDQ path)

M12 functional support executed the official ONNX Model Zoo **QDQ** INT8 models
(INT8 weights + UINT8 activations, per-tensor activation quantization, per-tensor or per-axis weight
quantization) through the normal `OpenHexExecutionProvider` direct-HTP path. The
implementation first kept Q/DQ on the float graph so existing OpenHex kernels,
epilogue fusion, and chain execution worked; fused INT8 HMX convolution followed in
M13–M20. The original M12 notes are retained below for history.

Functional overview: Q/DQ operate on the float graph so all existing
OpenHex kernels, epilogue fusion, and chain execution keep working; fused INT8 HMX
convolution is the next optimization milestone (see Limitations).

## Supported model set

| Locked model | Official QDQ file | Artifact used on device | Notes |
|---|---|---|---|
| MNIST | no official QDQ file | `artifacts/quant_models/mnist-12-qdq-static.onnx` | deterministic rewrite from official `mnist-12-int8.onnx` (QOperator); weights/scales/zero-points preserved |
| MobileNetV2-1.0 | `mobilenetv2-12-qdq.onnx` | `artifacts/quant_models/mobilenetv2-12-qdq-static.onnx` | batch dim fixed to 1 for static planner |
| SqueezeNet 1.0 | `squeezenet1.0-13-qdq.onnx` | `artifacts/quant_models/squeezenet1.0-13-qdq-static.onnx` | already batch 1 |
| ResNet50-v1 | `resnet50-v1-12-qdq.onnx` | `artifacts/quant_models/resnet50-v1-12-qdq-static.onnx` | batch dim fixed to 1 |
| SSD-MobileNetV1 replacement | `efficientnet-lite4-11-qdq.onnx` | `artifacts/quant_models/efficientnet-lite4-11-qdq-static.onnx` | official `ssd_mobilenet_v1_13-qdq.onnx` is blocked by ONNX `Loop`; EfficientNet-Lite4 is an official QDQ classifier that QAIRT converts (`/tmp/qnn_candidates/efficientnet.dlc`) and OpenHex runs |

ShuffleNet-v2-12 QDQ also converts with QAIRT, but it uses `Split`/`Transpose` channel
shuffle and 2+ input `Concat`, which OpenHex C does not support yet; EfficientNet-Lite4 was
chosen because it only needed input `Transpose`, `AveragePool`, `Squeeze`, `MatMul`,
`Softmax`, `Add`, `Conv`, and Q/DQ.

## Model preparation workflow

```bash
source scripts/env/openhex_env.sh
# downloads/quant_models/ contains the official .onnx files from onnx/models
# (downloads are gitignored; MNIST has no official QDQ so it is rewritten deterministically).
./scripts/models/download_qdq_models.sh            # fetch + sha256-verify official source files
python3 quant/model_prep/prepare_qdq_models.py     # -> artifacts/quant_models/*-static.onnx
```

`prepare_qdq_models.py` calls `quant/model_prep/convert_qoperator_to_qdq.py` for MNIST. The
rewrite keeps the official quantized convolution/MatMul weights, activation and weight
scales, zero points, and int32 bias scales unchanged, emitting explicit
`QuantizeLinear`/`DequantizeLinear` nodes around `Conv`/`MatMul`/`Add` with a per-axis
`DequantizeLinear` for int32 bias (`axis=0` for Conv, `axis=1` for MatMul). MaxPool on
quantized tensors is lifted to float (max pooling commutes with positive-scale
dequantization). The resulting MNIST QDQ model matches the official `mnist-12-int8.onnx`
output exactly on the ONNX Zoo test input and on deterministic input.

## OpenHex C implementation

Files changed for M12:

- `htp/openhex_htp_common.h`: new op codes `OPENHEX_HTP_OP_QUANTIZE_LINEAR=19`,
  `_DEQUANTIZE_LINEAR=20`, `_TRANSPOSE_F32=21`, `_QDQ_F32=22`.
- `htp/main.c`: HVX `op_quantize_linear` / `op_dequantize_linear` (uint8/int8 scalar
  scale/zero_point), fused single-pass `op_qdq_f32` (QuantizeLinear + DequantizeLinear),
  and rank-4 `op_transpose_f32`.
- `src/openhex_ep/htp/ort_htp_plan.cc`:
  - claims `QuantizeLinear` and `DequantizeLinear` (with scalar activation scale/zero
    point) and rank-4 `Transpose`;
  - constant-folds `DequantizeLinear` on initializers into float initializers,
    supporting per-tensor and per-axis (axis from attribute, default 1) scales and
    int8/uint8/int32 zero points — this covers QDQ weights and int32 biases;
  - tracks `raw_bytes` for UINT8/INT8/INT32 tensors so arena sizing and pointer byte
    lengths are correct for quantized intermediate buffers;
  - fuses single-consumer `QuantizeLinear -> DequantizeLinear` pairs with identical
    scalar scale/zero_point into one `OPENHEX_HTP_OP_QDQ_F32` node (avoids the
    intermediate uint8 buffer and reduces node count; 61/66 Q nodes on MobileNetV2,
    70/74 on ResNet50, 114/119 on EfficientNet).
- `src/runner/openhex_bench.cc`: `--input-file <raw float32/uint8>`,
  `--input-count N`, `--dump-all-outputs <raw float32>` for real-image accuracy sweeps.

## M12 device results (historical functional path)

Benchmark command (warmup 2 / runs 10, deterministic bench input, ORT CPU QDQ reference
computed on the same `*-static.onnx` input):

```bash
./bin/openhex_bench --model /data/local/tmp/openhex/models/<model>-static.onnx \
  --ep openhex --warmup 2 --runs 10 --output-json out.json --dump-output out.bin
```

| QDQ model | C p50 (ms) | C mean (ms) | max_abs vs ORT QDQ | mean_abs | cosine | argmax ref/C |
|---|---:|---:|---:|---:|---:|---|
| mnist-12-qdq | 0.415 | 0.472 | 0 | 0 | n/a (all-zero deterministic output) | 0 / 0 |
| mobilenetv2-12-qdq | 82.941 | 82.728 | 1.1256 | 0.264515 | 0.986309 | 904 / 904 |
| squeezenet1.0-13-qdq | 22.408 | 22.730 | 2.35e-05 | 7.67e-08 | 0.9999999 | 728 / 728 |
| resnet50-v1-12-qdq | 182.954 | 182.958 | 0.4603 | 0.08946 | 0.997278 | 92 / 21 |
| efficientnet-lite4-11-qdq | 746.728 | 746.155 | 0.00877 | 6.32e-05 | 0.999746 | 556 / 556 |

Notes:

- On deterministic bench input both official MNIST int8 and derived QDQ produce an
  all-zero 10-class output (input quant scale is 1.0); on the ONNX Zoo MNIST test input
  (`test_data_set_0/input_0.pb`) OpenHex matches both models exactly (`max_abs=0`,
  argmax 5).
- MobileNetV2/ResNet50/EfficientNet deep QDQ graphs amplify tiny float/quantization
  boundary differences over 50–90 layers on random input (ResNet argmax can differ when
  logits are near-tied). Real-image validation below is the meaningful check.
- The current C QDQ path runs float Conv on dequantized weights plus explicit QDQ passes;
  it is slower than the default FP16 C path and is **not yet** the optimized INT8 path.

### Real-image validation (50-image ImageNet sample)

Source: `EliSchwartz/imagenet-sample-images` (one real ImageNet image per class, 1000
images; evaluation subset = every 20th synset image, 50 images, labels from sorted WNID
ordering). Preprocessing follows ONNX Model Zoo READMEs: RGB resize shorter side 256 +
center crop 224 + ImageNet mean/std for MobileNetV2/ResNet50; BGR mean subtraction
`[104,117,123]` for SqueezeNet 1.0 (empirically required by the official model);
NHWC `[-1,1]` for EfficientNet-Lite4. Sweep command:

```bash
./bin/openhex_bench --model /data/local/tmp/openhex/models/<model>-static.onnx \
  --input-file eval50_X.bin --input-count 50 --runs 50 \
  --dump-all-outputs out_all.bin
```

| Model | ORT CPU float top1 | ORT CPU QDQ top1 | C QDQ top1 | ORT/C top1 agreement | mean cosine (50 images) | C p50 in sweep (ms) |
|---|---:|---:|---:|---:|---:|---:|
| mobilenetv2-12-qdq | 84% (42/50) | 80% (40/50) | 84% (42/50) | 96% | 0.97667 | 82.44 |
| squeezenet1.0-13-qdq | 64% (32/50) | 64% (32/50) | 64% (32/50) | 98% | 0.99737 | 22.96 |
| resnet50-v1-12-qdq | 86% (43/50) | 86% (43/50) | 86% (43/50) | 96% | 0.97718 | 183.19 |
| efficientnet-lite4-11-qdq | 92% (46/50) | 94% (47/50) | 94% (47/50) | 100% | 0.99969 | 743.70 |

This 50-image subset is directional evidence for functional correctness, not a
replacement for the 50k ImageNet validation set. Official ONNX Model Zoo full-validation
top-1 references (from each model README): MobileNetV2 QDQ 67.40% (int8 68.30%,
reported INT8 drop 1.70% vs FP32), SqueezeNet 1.0 QDQ 56.54% (top-5 79.76%, drop 0.65%),
ResNet50-v1 QDQ 74.43% (int8 74.77%), EfficientNet-Lite4 QDQ 76.90% (int8 77.56%,
FP32 77.70%), MNIST-12-int8 top-1 error 1.1%.

## QNN column status for QDQ models

- QAIRT converter accepts all 5 selected QDQ models: MNIST derived QDQ,
  `mobilenetv2-12-qdq`, `squeezenet1.0-13-qdq`, `resnet50-v1-12-qdq`, and
  `efficientnet-lite4-11-qdq` (also `shufflenet-v2-12-qdq`). Official
  `ssd_mobilenet_v1_13-qdq.onnx` is rejected with
  `No translation registered for op type onnx_loop.`.
- Conversion logs still contain `wrong signed offset 128/2147483648` warnings and a few
  ops fall back to float, but the DLCs **do run on device HTP** and were validated on
  the 50-image ImageNet sample: QNN top1 78/64/84/92% vs ORT QDQ 80/64/86/94%
  (MobileNetV2/SqueezeNet/ResNet50/EfficientNet), MNIST exact on the official test input.
- Critical runtime detail: `qairt-net-run` must be fed **float32 raw input** for these
  quantized DLCs (it quantizes app-space inputs using the DLC encoding and writes float32
  outputs); feeding raw uint8 input bytes previously produced wrong/garbage outputs and
  caused the earlier "QNN QDQ unusable" conclusion. The earlier conclusion is corrected.
- QNN A device mean baseline on SM8550 HTP v73: MNIST 2.529 ms, MobileNetV2 2.868 ms,
  SqueezeNet 2.586 ms, ResNet50 4.032 ms, EfficientNet-Lite4 3.626 ms. Full details,
  commands, and the M13 optimization plan are in [`docs/int8_baseline.md`](int8_baseline.md).

## M12 limitations and next milestones (historical; addressed in v0.3)

1. **Performance**: fuse `DequantizeLinear -> Conv -> QuantizeLinear` patterns into a
   true INT8/W8A8 HMX Conv kernel using the model-provided fixed activation/weight
   scales and zero points, keeping activations uint8 between layers; add HMX MatMul for
   the classifier and residual/Add handling in quantized domain. Today's QDQ path is
   correct but slow (`mnist 0.42`, `mobilenet 82.9`, `squeezenet 22.4`, `resnet 183`,
   `efficientnet 747 ms`).
2. Fix the QAIRT QDQ signed-offset conversion issue to obtain a valid A (QNN native) INT8
   baseline, then B (ORT+QNN EP) and D (ORT CPU) INT8 baselines in the A/B/C/D tables.
3. Measure full 50k ImageNet validation accuracy for the official QDQ models once dataset
   access is available; the 50-image sample and Model Zoo full-val references are recorded
   above.
4. After C INT8 latency reaches/exceeds QNN, integrate the open-source Qualcomm AIMET
   PTQ/QAT pipeline to produce/validate our own quantized models on the same locked set.


## M13 update: quantization code separated; fixed-scale INT8 path (experimental)

- Quantization/model-preparation code now lives in `quant/` (`quant/model_prep/`,
  `quant/htp/hmx_w8a8_core.*`, `quant/tests/test_w8a8.c`); the old runtime
  `OPENHEX_HTP_CONV_PRECISION` dynamic W8A8/W4A8 hooks were removed from the production
  DSP/planner code (see `quant/README.md`).
- New fixed-scale QDQ execution engine under active optimization:
  `htp/hmx_qdq_core.{c,h}` + `OPENHEX_HTP_OP_QDQ_PACK_CONV_W` /
  `OPENHEX_HTP_OP_QDQ_CONV`. Planner fuses `DQ(q_x)->Conv(int8 weights)->Q(q_y)` patterns
  and writes uint8 outputs directly using model-provided scales/zero-points. Activation
  values are decomposed exactly as `q_x - zp_x = B0 + 128*C1` (`B0` in [-64,63], `C1` in
  [-2,2]) so the HMX special-math 16-bit output normalization stays precise even when
  zero_point is far from 128.
- It is currently opt-in via `OPENHEX_QDQ_INT8=1` (default keeps the functional float-QDQ
  path until the INT8 decode/requant and plumbing overhead are reduced). Microbenchmark:
  SqueezeNet first 3x3 stride-2 conv 19.9 ms -> 4.7 ms; end-to-end SqueezeNet with the
  opt-in path ~30 ms vs ~23 ms default (decode/packing and remaining Q/DQ boundaries are
  the current bottlenecks). Correctness: deterministic SqueezeNet argmax 728 matches ORT
  (cos 0.99994); synthetic QDQ conv tests match to 1 output LSB.
