# QNN Native (Column A) Rerun & Latency/Accuracy Analysis (2026-12-30)

## Rerun results (SM8550, HTP v73, `qairt-throughput-net-run --backend htp --perf_profile balanced`, duration 2 s, warmup 20)

| Model | A mean (ms) | A min / max (ms) | iterations | build (s) | A max_abs / cosine vs D |
|---|---|---|---|---|---|
| mnist | 2.5626 | 1.5538 / 6.1003 | 780 | 0.402 | 6.318e-4 / 0.99999991 |
| mobilenetv2 | 3.1233 | 2.1908 / 5.0335 | 640 | 0.658 | 9.334e-2 / 0.99993545 |
| squeezenet | 2.7137 | 1.8730 / 4.5085 | 737 | 0.480 | 6.742e-3 / 0.99999988 |
| resnet50_v2 | 5.5047 | 4.2538 / 13.9153 | 364 | 1.288 | 2.003e-2 / 0.99999487 |
| ssd_mobilenetv1 | N/A | N/A | N/A | N/A | converter rejects ONNX Loop |

Commands: `./scripts/eval/run_qnn_native.sh --name <m> --shape <shape> --mode device --duration 2 --out-dir artifacts/qnn_a_20261230`.

## What QNN is actually executing (from DLC / profiling logs)

- `qairt-dlc-info` on all 4 DLCs shows all tensors and ops in **Float_32**, `Quantizer command: N/A`, no quantization encodings. **Column A is QNN HTP FP16 execution, not INT8**. The input is `Transpose` NCHW -> NATIVE (NHWC) and internal Conv2d / DepthWiseConv2d / Pool / ElementWiseNeuron nodes use NHWC layouts.
- `qairt-net-run --profiling_level detailed --profiling_option optrace` followed by host `qnn-profile-viewer` extract shows:
  - **Number of HVX threads used: 4** during execute.
  - Finalize / graph optimization phases (MobileNetV2 example): total finalize ~261 ms, `Graph Optimizations` 159 ms, `Graph Sequencing for Target` 16.6 ms, `VTCM Allocation` 3.2 ms, `Parallelization Optimization` 1.7 ms.
  - Activation fusion is active: in the per-op cycles table Conv events report 0 cycles while the paired `Clip/ReLU` event carries the cycles, consistent with `htpFoldReluActivationIntoConv` fusion.
  - Backend platform options exposed by QAIRT 2.53 include `htpFoldReluActivationIntoConvOff`, `htpShortDepthConvOnHmxOff`, `htpVtcmRetention`, `htpWeightsPacking`, `htpCachedWeights`, `htpDLBCWeights`, `htpUseExtendedUdma`, `htpAdvancedActivationFusion`, `numHvxThreads`, `htpVtcmSizeMb` — i.e. QNN relies on native layout, activation fusion, HMX short-depth conv, weight packing/caching, VTCM allocation/retention and UDMA weight streaming rather than INT8.
  - Quick throughput probes toggling `numHvxThreads:1/2`, `htpFoldReluActivationIntoConvOff:ON`, `htpShortDepthConvOnHmxOff:ON`, `htpVtcmRetention:OFF`, `htpWeightsPacking:OFF`, `htpUseExtendedUdma:OFF`, `htpAdvancedActivationFusion:OFF`, `htpCachedWeights:OFF` all stayed within ~3.04–3.21 ms mean on MobileNetV2 (noise-level), indicating the default optimized path is mostly selected/prepared at conversion/finalize time.
- Actionable ideas borrowed for OpenHex:
  1. Multi-thread HVX (4 HVX hardware threads) for elementwise/depthwise/pool kernels.
  2. NHWC-native internal layout (channel-vectorized depthwise/pointwise; avoids NCHW im2col and makes depthwise channel-vectorized).
  3. Keep epilogue/activation fusion (already implemented in OpenHex M6).
  4. VTCM weight retention / packing (OpenHex has FP16 top-down cache; W8 path still copies packed weights each call).
  5. Graph-level VTCM allocation/sequence + UDMA weight streaming (future M12).

## Apple-to-apple accuracy comparison vs D (CPU FP32 golden)

| Model | QNN A (FP16) max_abs / cos | QNN B (ORT+QNN EP) max_abs / cos | OpenHex FP16 default max_abs / cos | OpenHex W8A8 all-conv max_abs / cos | OpenHex hybrid max_abs / cos |
|---|---|---|---|---|---|
| mnist | 6.318e-4 / 0.99999991 | 6.322e-4 / 0.99999991 | 6.127e-4 / 0.99999994 | 3.415e-2 / 0.99981463 | 6.127e-4 / 0.99999994 |
| mobilenetv2 | 9.334e-2 / 0.99993545 | 9.334e-2 / 0.99993545 | 1.702e-2 / 0.99999696 | 7.250e-1 / 0.99682397 | 4.320e-1 / 0.99874747 |
| squeezenet | 6.742e-3 / 0.99999988 | 6.742e-3 / 0.99999988 | 1.032e-2 / 0.99999994 | 3.227e-1 / 0.99975145 | 1.166e-1 / 0.99994993 |
| resnet50_v2 | 2.003e-2 / 0.99999487 | 1.807e-2 / 0.99999511 | 9.041e-3 / 0.99999845 | 2.952e-1 / 0.99857128 | 1.377e-1 / 0.99965733 |
| ssd_mobilenetv1 | N/A | 0.0 / 1.0 (first output) | 1.025e-4 / 0.999999999 | 1.415e-3 / 0.99999929 | 5.566e-4 / 0.99999982 |

Takeaways:
- QNN A/B is FP16; OpenHex default FP16 is comparable or better on MobileNetV2, ResNet50-v2 and MNIST, slightly lower cosine/max_abs on SqueezeNet, and slightly higher max_abs on SSD first output. All argmax match.
- Comparing OpenHex W8A8 to QNN FP16 is not apples-to-apples: W8A8 has lower precision (cosine loss 0.32% MobileNetV2, 0.14% ResNet50-v2, 0.025% SqueezeNet, all within the 1% KPI but below QNN FP16 accuracy). It stays opt-in until the quantized activation pipeline is optimized; default FP16 is the fair QNN comparison.

## W8A8 optimization summary (opt-in `OPENHEX_HTP_CONV_PRECISION=w8a8|hybrid`)

- Vectorized scale/inverse-scale computation (replacing 32 scalar divisions per chunk), tail-vectorized W8 rowwise row copies, fused direct-from-input 1x1 quantization (removed fp32 im2col VTCM staging), unrolled 4-row tap quantization and fixed per-tensor activation scale for rowwise 3x3, 256-column 1x1 chunks.
- W8A8 chain p50 (warmup 2/runs 10): MNIST 0.35 ms, MobileNetV2 33.45 ms, SqueezeNet 14.99 ms, ResNet50-v2 80.07 ms, SSD 75.71 ms (from initial W8 0.60 / 39.90 / 21.81 / 139.53 / 83.46 ms; ResNet −43%).
- Hybrid mode (`OPENHEX_HTP_CONV_PRECISION=hybrid`) uses W8 only on shape-filtered layers where it tends to win (256-col 1x1 and large-K small-spatial 3x3): MNIST 0.31 ms, MobileNetV2 28.04 ms, SqueezeNet 11.62 ms, ResNet50-v2 68.14 ms, SSD 67.58 ms.
- Default remains FP16: currently faster (MNIST 0.38, MobileNetV2 27.96, SqueezeNet 10.51, ResNet50-v2 67.05, SSD 67.93 ms) and more accurate. To make INT8 both fast and QNN-accurate, next step is a true quantized-activation pipeline (quantize each activation tensor once / reuse int8 tiles, ideally with NHWC layout) rather than re-quantizing im2col per conv.
