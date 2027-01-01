# INT8/QDQ baseline: 5 models QNN can run (M12.1 → v0.3)

> **v0.3 status:** the fixed-scale INT8/QDQ runtime is implemented and measured. Model
> selection, quantization format, download/preprocessing, A/B/C/D protocol, accuracy and
> reproducible Xiaomi 13 steps are consolidated in
> [`docs/v0.3_int8_report.md`](v0.3_int8_report.md). Current OpenHex C p50 vs QNN A mean:
> MNIST **0.252** vs 2.537 ms (C faster); MobileNetV2 **3.477** vs 2.848 ms (1.22x);
> SqueezeNet **2.608** vs 2.595 ms (parity); ResNet50 **7.223** vs 4.035 ms (1.79x);
> EfficientNet-Lite4 **7.949** vs 3.682 ms (2.16x). All are single-digit ms; the three
> larger models are not yet at QNN parity. The M12.1 locked baseline and original plan
> below are kept for history.

Decision: **AIMET integration is postponed.** Focus is now on optimizing OpenHex
ONNX Runtime execution of fixed official INT8/QDQ model files, using QNN on the same
5 models as the baseline. Only the runtime is changed; model quantization parameters
are no longer in scope for this phase.

Quantization/model-preparation logic lives under `quant/` (`quant/model_prep/`, plus the
archived dynamic W8A8/W4A8 core in `quant/htp/`). Runtime work in `htp/` focuses on
executing the fixed model files (new fixed-scale INT8 QDQ conv path in
`htp/hmx_qdq_core.*`, currently opt-in via `OPENHEX_QDQ_INT8=1`).

## Selected 5 INT8/QDQ models

| # | Model | QDQ ONNX source | Input | QNN (QAIRT) status |
|---|---|---|---|---|
| 1 | MNIST | no official QDQ file; deterministic QDQ rewrite of official `mnist-12-int8.onnx` (QOperator) | `Input3 [1,1,28,28]` NCHW | converts and runs exactly (`max_abs=0`, argmax 5 on official test input) |
| 2 | MobileNetV2-1.0 | official `mobilenetv2-12-qdq.onnx` | `input [1,3,224,224]` NCHW | converts; runs on HTP |
| 3 | SqueezeNet 1.0 | official `squeezenet1.0-13-qdq.onnx` | `data_0 [1,3,224,224]` NCHW | converts; runs on HTP |
| 4 | ResNet50-v1 | official `resnet50-v1-12-qdq.onnx` | `data [1,3,224,224]` NCHW | converts; runs on HTP |
| 5 | EfficientNet-Lite4 | official `efficientnet-lite4-11-qdq.onnx` | `images:0 [1,224,224,3]` NHWC | converts; runs on HTP; replaces SSD QDQ |

Why these 5:

- Keep the 4 classifier models from the locked set (MNIST, MobileNetV2, SqueezeNet,
  ResNet50) using the official QDQ files.
- Official `ssd_mobilenet_v1_13-qdq.onnx` cannot be converted by QAIRT because of ONNX
  `Loop` (`No translation registered for op type onnx_loop.`). `efficientnet-lite4-11-qdq`
  is an official ONNX Model Zoo QDQ model that both QAIRT and OpenHex C can execute, so it
  replaces SSD in the INT8 baseline set.
- MNIST has no official QDQ file; `quant/model_prep/convert_qoperator_to_qdq.py` rewrites the
  official `mnist-12-int8.onnx` deterministically while preserving weights/scales/zero
  points. Per-axis bias `DequantizeLinear` now emits a zero_point vector matching the
  per-channel scale vector, which QAIRT requires (previously it raised
  `cannot reshape array of size 1 into shape (8,)`).
- ShuffleNet-v2-12 QDQ also converts with QAIRT, but OpenHex C does not yet support its
  `Split`/channel-shuffle pattern; EfficientNet-Lite4 is the supported replacement.
- All five are **fixed model files**; no AIMET PTQ/QAT work is planned in this phase.

## Reproduce QNN DLC baseline

```bash
source scripts/env/openhex_env.sh
python3 quant/model_prep/prepare_qdq_models.py
./scripts/eval/convert_qnn_qdq_models.sh   # -> artifacts/qnn_models_qdq/*.dlc + status.json
```

### Important QAIRT runtime input/output format finding

`qairt-net-run` must be given **float32 raw input files** for these quantized DLCs even
though the DLC input tensor is `uFxp_8`; it performs app-space quantization using the
DLC input encoding automatically. With float32 input, output raw files are float32
(dequantized app-space output). Feeding a raw `uint8` file of `numel` bytes instead makes
`qairt-net-run` use a byte-sized path and produced zero/garbage outputs in our tests
(`graph tensor-set size` drops from ~13 KB to ~0.8 KB for MNIST). The existing
`scripts/eval/run_qnn_native.sh` already generates float32 inputs, so it works with
QDQ DLCs when passed `--dlc artifacts/qnn_models_qdq/<name>.dlc`.

Example single-image accuracy run:

```bash
./scripts/eval/run_qnn_native.sh --name mobilenetv2_qdq \
  --shape 1,3,224,224 --dlc "$PWD/artifacts/qnn_models_qdq/mobilenetv2_qdq.dlc" --mode device
```

## QNN A device baseline (Xiaomi 13 / SM8550 / HTP v73)

Latency: `qairt-throughput-net-run --backend htp --perf_profile balanced --duration_sec 2
--warmup 1` (tool exposes min/mean/max only; no p50):

| Model | QNN A mean (ms) | min / max (ms) | throughput (inf/s) | iterations |
|---|---:|---:|---:|---:|
| mnist_qdq | 2.5287 | 0.8510 / 4.4876 | 395.2 | 791 |
| mobilenetv2_qdq | 2.8682 | 1.7292 / 6.7744 | 348.4 | 697 |
| squeezenet_qdq | 2.5856 | 0.8353 / 4.5281 | 386.4 | 773 |
| resnet50_qdq | 4.0319 | 2.4279 / 5.5616 | 247.9 | 497 |
| efficientnet_qdq | 3.6257 | 2.2260 / 5.4723 | 275.6 | 552 |

Accuracy: 50-image real ImageNet sample (`EliSchwartz/imagenet-sample-images`, every 20th
synset image, preprocessing per Model Zoo README: RGB mean/std for MobileNet/ResNet, BGR
mean `[104,117,123]` for SqueezeNet, NHWC `[-1,1]` for EfficientNet). QNN outputs were
compared with ORT CPU static QDQ reference outputs on the same 50 inputs:

| Model | QNN top1 | ORT QDQ top1 | top1 agreement | mean cosine |
|---|---:|---:|---:|---:|
| mnist_qdq | exact | exact | 100% (argmax 5) | n/a (max_abs 0) |
| mobilenetv2_qdq | 78% (39/50) | 80% (40/50) | 94% | 0.9765 |
| squeezenet_qdq | 64% (32/50) | 64% (32/50) | 96% | 0.9954 |
| resnet50_qdq | 84% (42/50) | 86% (43/50) | 94% | 0.9770 |
| efficientnet_qdq | 92% (46/50) | 94% (47/50) | 98% | 0.9991 |

Notes:

- QAIRT conversion logs still print `wrong signed offset 128/2147483648` warnings and
  fall back a few ops to float, but the converted DLCs execute on HTP and match the ORT
  QDQ reference top1 within one or two sample images; MNIST matches bit-exactly.
- Host `qairt-net-run --use_cpu` can fail graph composition for mixed-precision
  `ElementWiseBinary`; device HTP execution is the baseline used here.
- The 50-image subset is a directional check; full 50k validation evaluation remains a
  later step.

## OpenHex C current position vs QNN A INT8 baseline (superseded by v0.3)

Historical M12 position (functional float QDQ path, before fixed-scale INT8 execution;
p50 from `docs/qdq_support.md`): MNIST 0.415, MobileNetV2 82.941, SqueezeNet 22.408,
ResNet50 182.954, EfficientNet-Lite4 746.728 ms. **Superseded** by v0.3 fixed-scale
INT8 results (MNIST 0.252, MobileNetV2 3.477, SqueezeNet 2.608, ResNet50 7.223,
EfficientNet-Lite4 7.949 ms p50) in [`docs/v0.3_int8_report.md`](v0.3_int8_report.md).

This confirms the plan: keep the 5 INT8/QDQ models fixed and optimize OpenHex C runtime
execution of QDQ graphs, not the quantization pipeline.

## M13 optimization focus (OpenHex fixed-scale INT8 execution)

1. **QDQ-aware planner**: recognize `DequantizeLinear(Q(weight/bias)) -> Conv/MatMul ->
   QuantizeLinear -> DequantizeLinear` node units; keep activations quantized (UINT8)
   between quantized ops instead of materializing float dequantized tensors and separate
   Q/DQ passes.
2. **Fixed-scale HMX INT8 Conv/MatMul**: prepack the model's existing INT8 weights directly
   into HMX int8 tiles with per-channel scales (no per-inference float dequant/requant);
   consume UINT8 activations with model input scale/zero-point; fuse int32 bias and
   output requantization (model output scale/zero-point) into the epilogue.
3. **Quantized plumbing**: keep MaxPool/Concat/Reshape in uint8 where encoding matches
   (official QDQ models mostly share scale/zero-point); handle residual Add with mixed
   input encodings via fixed-point rescale/requantize to the output encoding; fuse
   input Transpose+Q for EfficientNet NHWC; final DQ only at the graph output.
4. **Performance tuning**: weight prepack/caching, VTCM tiling, coalesced tile loads, and
   later multi-thread HVX / NHWC internal layout to target alignment with QNN A:
   MobileNetV2 < 2.87 ms, SqueezeNet < 2.59 ms, ResNet50 < 4.03 ms,
   EfficientNet-Lite4 < 3.63 ms (MNIST already below QNN A).
5. **Validation**: every milestone compares p50 latency and 50-image real-image top1
   against QNN A and ORT CPU QDQ; later add B (ORT+QNN EP) and D (ORT CPU) INT8 columns.
