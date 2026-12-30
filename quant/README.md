# Quantization workspace (paused)

This directory owns all quantization-pipeline code. It is intentionally separated from
the runtime (`htp/` + `src/openhex_ep/`) so the INT8 latency optimization phase can focus
on executing fixed official INT8/QDQ model files without mixing in model-quantization
logic.

Current status (v0.2 M13):

- **Paused**: AIMET / PTQ / QAT / calibration / model-generation work is not part of the
  runtime build. When the quantization feature starts, extend this directory.
- **Runtime scope right now**: `htp/` contains only FP16 HMX + HVX FP32 kernels and the
  QDQ fixed-scale INT8 execution path under optimization (`hmx_qdq_core.*`). The old
  opt-in float-model dynamic quantization path (`OPENHEX_HTP_CONV_PRECISION=w8a8|w4a8|hybrid`)
  was moved out of the runtime planner/DSP lib to keep the runtime clean.

## Contents

| Path | Description |
|---|---|
| `quant/htp/hmx_w8a8_core.c`, `.h` | Moved from `htp/`: experimental float-to-W8A8/W4A8 dynamic quantization HMX core (prepack/quantize/decode helpers). Not compiled into `libopenhex-htp-v73.so`; kept as the starting point for the future quantization feature. |
| `quant/model_prep/convert_qoperator_to_qdq.py` | Deterministic QOperator -> QDQ rewrite of the official MNIST INT8 ONNX model (preserves official weights/scales/zero-points). |
| `quant/model_prep/prepare_qdq_models.py` | Prepares the fixed batch=1 QDQ artifacts in `artifacts/quant_models/*-static.onnx` for the 5-model INT8 baseline. |
| `quant/tests/test_w8a8.c` | Moved device numeric test for the legacy W8A8/W4A8 runtime ops. |

## Future extension points

- Model quantization/calibration pipeline (AIMET PTQ/QAT, calibration data handling,
  quantized model export).
- QDQ model validation/conversion utilities that generate new quantized model files.
- Optional dynamic quantization kernels if needed again, compiled/registered only by
  quantization tooling rather than the production runtime.

The current INT8 benchmark models are fixed files prepared by `quant/model_prep/`:
MNIST derived QDQ, MobileNetV2-12-qdq, SqueezeNet1.0-13-qdq, ResNet50-v1-12-qdq, and
EfficientNet-Lite4-11-qdq. See `docs/int8_baseline.md`.
