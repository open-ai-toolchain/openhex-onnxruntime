# Supported Ops and Models (v0.1)

## Locked v0.1 models
| ID | Model | Input | Source |
|---|---|---|---|
| M-01 | MNIST (`mnist-8.onnx`) | 1x1x28x28 | https://github.com/onnx/models/tree/main/validated/vision/classification/mnist |
| M-02 | MobileNetV2-1.0 (`mobilenetv2-12.onnx`) | 1x3x224x224 | https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet |
| M-03 | SqueezeNet 1.1 (`squeezenet1.1-7.onnx`) | 1x3x224x224 | https://github.com/onnx/models/tree/main/validated/vision/classification/squeezenet |
| M-04 | ResNet50-v2-7 (`resnet50-v2-7.onnx`) | 1x3x224x224 | https://github.com/onnx/models/tree/main/validated/vision/classification/resnet |
| M-05 | SSD-MobileNetV1 (`ssd_mobilenet_v1_12.onnx`) | 1x3x300x300 | https://github.com/onnx/models/tree/main/validated/vision/object_detection_segmentation/ssd-mobilenetv1 |
| M-05b | Tiny-YOLOv3 (`tiny-yolov3-11.onnx`, fallback only) | 1x3x416x416 | https://github.com/onnx/models/tree/main/validated/vision/object_detection_segmentation/tiny-yolov3 |

## Implemented direct-HTP kernels (v0.1, FP32, no QNN)
DSP side (`htp/main.c` -> `libopenhex-htp-v73.so`) provides:
- Copy/Identity (also used for Reshape/Flatten/Squeeze/Unsqueeze/Dropout shape-preserving copies)
- Add, Sub, Mul, Div (equal-shape, NCHW channel `[1,C,1,1]` broadcast, generic NumPy broadcast)
- Relu, Clip, Sigmoid, Tanh, Softmax (arbitrary axis normalized at plan time)
- Conv2D (4D NCHW, groups incl. depthwise, asymmetric pads, auto_pad SAME_UPPER/SAME_LOWER, dilations); fast 1x1 pointwise and stride-1 vectorized spatial paths
- MaxPool, AveragePool (count_include_pad=0), GlobalAveragePool
- MatMul, Gemm (transB, alpha/beta, optional bias)
- BatchNormalization (inference, 5 inputs)
- Concat (2 inputs, rank 4, any axis)

Host planner (`src/openhex_ep/htp/ort_htp_plan.cc`, `htp_dynamic.cc`) supports static-shaped graphs plus runtime shape-inferred plans for dynamic/symbolic shapes (enables SSD-MobileNetV1 backbone partitions). Cluster/CPU fallback remains for unsupported ops (e.g. Loop, NMS, Cast, Shape/Gather/Slice, Transpose, Split, Resize, Expand, NonMaxSuppression).

## Locked-model coverage on device (SM8550, column C)
- MNIST, MobileNetV2, SqueezeNet, ResNet50-v2: full optimized graph runs on HTP in one partition (C FP32 matches D golden, max_abs <= 1.2e-5, cosine >= 0.9999999999).
- SSD-MobileNetV1: 110/249 nodes claimed on HTP in 4 partitions (86/15/8/1); remaining preprocessing/postprocessing ops (Loop/NMS/Cast/shape/transpose/etc.) run on ORT CPU EP. First output (`detection_boxes`) matches D golden exactly.

## v0.2 HMX FP16 paths
- Conv (group=1, batch=1, dilation=1, stride-h any, stride-w 1/2, any kxk): HMX FP16 (1x1 direct HVX im2col; row-wise kxk/strided/padded) with bias; grouped/depthwise Conv uses HVX FP32 depthwise kernel (stride 1/2, k3x3/5x5) or scalar fallback.
- Gemm (transB=1, alpha=beta=1, 2D weight initializer, optional 1D bias): HMX FP16. MatMul remains FP32.
- Dynamic-shape graphs (SSD): eligible Convs converted to HMX at runtime plan build; remaining supported ops run on FP32 HVX/scalar kernels.
- Still FP32: Relu/Clip/Sigmoid/Tanh/Softmax, Add/Sub/Mul/Div (HVX for equal shapes; scalar for broadcast), MaxPool/AveragePool/GlobalAveragePool, BatchNormalization, Concat, Reshape/Identity/MatMul/Gemm fallback, SSD CPU fallback (Loop/NMS/Cast/shape ops).
- Historical experimental dynamic quantization (`OPENHEX_HTP_CONV_PRECISION=w8a8|w4a8`) was moved out of the runtime in M13 to `quant/htp/` and is no longer compiled into `libopenhex-htp-v73.so`; see `quant/README.md`.
- M13 experimental fixed-scale QDQ INT8 Conv path (`OPENHEX_QDQ_INT8=1`) uses model-provided fixed scales/zero-points and `htp/hmx_qdq_core.*`; see `docs/qdq_support.md`.

## Known limits (v0.1)
- HTP kernels are scalar/compiler-auto-vectorized FP32 reference kernels (no hand-tuned HVX/HMX intrinsics, no FP16/QDQ), so C latency is much slower than QNN HTP (see report caveats).
- Dynamic-shape plans are built on first Run; shape-changing ops (Reshape/Transpose/Split/Resize) are left on CPU and split partitions.
- No runtime preemption / multi-process NPU arbitration (design reserved only).


## v0.2 M12: official QDQ quantized models (functional support)
- Additional DSP ops: `QuantizeLinear` (UINT8/INT8, scalar per-tensor scale/zero-point), `DequantizeLinear` (same), fused single-pass `QDQ` for single-consumer Q->DQ pairs, rank-4 `Transpose` (NCHW<->NHWC permutation).
- Planner: supports QDQ NodeUnits; folds constant `DequantizeLinear` weights/biases (INT8/UINT8/INT32 -> FLOAT) with per-tensor or per-axis scales (Conv axis 0, MatMul axis 1); tracks raw byte sizes for quantized intermediate tensors; converts dynamic batch dims to static batch=1 in prepared artifacts.
- Models covered: official `mobilenetv2-12-qdq`, `squeezenet1.0-13-qdq`, `resnet50-v1-12-qdq`, `efficientnet-lite4-11-qdq` (SSD QDQ replacement), plus deterministically derived `mnist-12-qdq` from official `mnist-12-int8` QOperator. ShuffleNet-v2 QDQ is not yet covered (`Split`, `Transpose` channel shuffle, 2+ input `Concat`).
- Current execution is functional only: float Conv on dequantized weights with QDQ passes; fixed-scale INT8 HMX Conv/MatMul fusion is next. See `docs/qdq_support.md`.

## v0.3 fixed-scale INT8/QDQ runtime
- Opt-in fixed-scale INT8 execution (`OPENHEX_QDQ_INT8=1`) for the five locked 8-bit QDQ models: MNIST (derived QDQ), MobileNetV2-12, SqueezeNet1.0-13, ResNet50-v1-12, EfficientNet-Lite4-11.
- Planner fuses `DQ(UINT8 act) -> Conv/MatMul(INT8 weights) -> Q` into direct INT8 HMX ops and keeps activations UINT8 between quantized ops; supports fused residual Add (+Relu) chains, MatMul classifier fusion, quantized MaxPool/Concat/GlobalAveragePool/Reshape/Transpose plumbing, blocked HMX layout with NCHW conversion at boundaries, and M20 blocked-layout `QDQ_COPY_U8` fix.
- Default path without `OPENHEX_QDQ_INT8` stays the functional float-QDQ path. Runtime has no QNN dependency; quantization/model-prep code remains under `quant/`.
- Device results, model/quantization details, download/preprocessing and Quick Start: `docs/v0.3_int8_report.md` and `benchmarks/reports/device_v03_summary.md`.
