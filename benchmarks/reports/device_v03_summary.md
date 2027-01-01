# OpenHex v0.3 — SM8550 Device Report (device_v03, 8-bit QDQ INT8)

Device: **Xiaomi 13 (2211133C / fuxi)**, **Snapdragon 8 Gen 2 (SM8550)**, HTP v73,
Android 16 (SDK 36), arm64-v8a.
Runtime: ONNX Runtime v1.20.1 (OpenHex v0.3, M20 `613ae81`), QAIRT/QNN SDK
2.53.0.261127 (columns A/B only), Hexagon SDK 6.7.0.0, Android NDK r27c.
Models: the five locked **8-bit quantized (INT8 weights + UINT8 activations) QDQ ONNX
files**, same files and precision for A/B/C/D:
`mnist-12-qdq-static`, `mobilenetv2-12-qdq-static`, `squeezenet1.0-13-qdq-static`,
`resnet50-v1-12-qdq-static`, `efficientnet-lite4-11-qdq-static`. Inputs/preprocessing
and download/preparation details: [`docs/v0.3_int8_report.md`](../../docs/v0.3_int8_report.md).

Policy:
- **A**: QAIRT `qairt-throughput-net-run --backend htp --perf_profile balanced
  --duration_sec 2 --warmup 1`; tool exposes min/mean/max only (no p50).
- **B/C/D**: `openhex_bench` warmup 10 / runs 50 in 3 independent processes; numbers
  below are median-of-p50s; ranges are min–max of the 3 p50s.
- **C**: OpenHex ONNX Runtime fixed-scale INT8 path, `OPENHEX_QDQ_INT8=1`,
  direct-HTP `libopenhex-htp-v73.so`, no QNN dependency.
- **D**: ORT 1.20.1 CPU EP, same static QDQ model.

## Latency (ms; lower is better)

| Model | A. QNN native mean | B. ORT+QNN EP p50 (range) | C. OpenHex v0.3 p50 (range) | D. ORT CPU EP p50 (range) | C vs A |
|---|---:|---:|---:|---:|---:|
| MNIST QDQ | 2.537 | 0.910 (0.879–0.936) | **0.252 (0.239–0.286)** | 0.046 (0.044–0.047) | C 10.1x faster |
| MobileNetV2 QDQ | 2.848 | 2.398 (2.357–2.404) | **3.477 (3.249–3.482)** | 4.916 (4.911–4.922) | C 1.22x slower |
| SqueezeNet QDQ | 2.595 | 1.886 (1.798–1.943) | **2.608 (2.589–2.658)** | 3.278 (3.259–3.281) | parity (1.005x) |
| ResNet50 QDQ | 4.035 | 8.264 (8.246–8.273) | **7.223 (7.206–7.279)** | 31.639 (30.423–32.303) | C 1.79x slower |
| EfficientNet-Lite4 QDQ | 3.682 | 4.954 (4.408–5.039) | **7.949 (7.874–7.954)** | 16.253 (15.949–16.514) | C 2.16x slower |

Full p50/p90/p99/mean and A min/max/throughput/iterations: `device_v03_results.csv`.
All five OpenHex C latencies are single-digit milliseconds (0.252–7.949 ms p50).
MNIST and SqueezeNet reach/beat QNN A; MobileNetV2, ResNet50 and EfficientNet-Lite4
remain 1.22x–2.16x above QNN A (not claimed as parity).

## Accuracy (8-bit QDQ models, Xiaomi 13)

50-image real ImageNet sample (`EliSchwartz/imagenet-sample-images`, every 20th synset
image), preprocessing per ONNX Model Zoo README:

| Model | A top1 (M12.1) | B top1 | C top1 | D top1 | B vs D agree / cos | C vs D agree / cos |
|---|---:|---:|---:|---:|---|---|
| MobileNetV2-12 | 39/50 | 41/50 | **42/50** | 41/50 | 47/50 / 0.982718 | 46/50 / 0.984667 |
| SqueezeNet1.0-13 | 32/50 | 32/50 | **32/50** | 32/50 | 49/50 / 0.996095 | 49/50 / 0.996836 |
| ResNet50-v1-12 | 42/50 | 43/50 | **43/50** | 43/50 | 50/50 / 0.998686 | 50/50 / 0.999014 |
| EfficientNet-Lite4-11 | 46/50 | 46/50 | **46/50** | 46/50 | 50/50 / 0.999584 | 50/50 / 0.999861 |

- MNIST: device C matches device D exactly on the official test input (`max_abs = 0`,
  argmax 5); B also predicts argmax 5.
- Host ORT 1.18.1 CPU QDQ reference top1: MobileNetV2 40/50, SqueezeNet 32/50,
  ResNet50 43/50, EfficientNet-Lite4 47/50 (1-image differences due to runtime rounding
  and near-tied logits).
- Deterministic synthetic input (C vs D cosine): MobileNetV2 0.991322, SqueezeNet
  0.999995, ResNet50 0.997902, EfficientNet-Lite4 0.998463; MNIST exact.
- 50-image subset is directional; full 50k ImageNet validation is future work.

## Notes

- **M20 fix**: `QDQ_COPY_U8` now converts blocked HMX tile input to NCHW linear before
  reshape/requantize; fixes the MNIST MaxPool→Reshape→MatMul path (`max_abs = 0`).
- B ResNet50 (ORT+QNN EP) is slower than native QNN A on this device/build; reported
  as measured. Thermal/clock variation is visible across fresh processes.
- A uses only min/mean/max (no p50); all B/C/D rows use the same `openhex_bench` binary
  protocol. B package: ORT+QNN EP with QNN 2.53 HTP libs/skel; C package has no QNN
  libraries.
- Full methodology, model/quantization details, download/preprocessing, build Quick
  Start and remaining gap analysis: [`docs/v0.3_int8_report.md`](../../docs/v0.3_int8_report.md).
