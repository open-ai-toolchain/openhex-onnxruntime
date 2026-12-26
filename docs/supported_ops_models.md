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

## Kernel registry (v0.1 target P0 set)
Registered in `src/openhex_ep/kernels/kernel_registry.cc` as stubs pending T-010 HTP implementation:
Identity, Add, Mul, Sub, Div, MatMul, Gemm, Conv, MaxPool, AveragePool, GlobalAveragePool, Relu, Relu6, Sigmoid, Tanh, Softmax, Reshape, Transpose, Concat, Resize, Flatten, Squeeze, Unsqueeze, Constant, Cast, Shape, Gather, Slice, Pad, BatchNormalization, Split, QuantizeLinear, DequantizeLinear.

## Known limits (v0.1)
- HTP kernel execution is a skeleton until Hexagon SDK bring-up completes.
- No runtime preemption / multi-process NPU arbitration (design reserved only).
