# QNN Comparison Method (v0.1)

OpenHex has **zero QNN dependency**. QNN only appears as an external comparison configuration.

| Column | Binary / Runtime | Preparation |
|---|---|---|
| A. QNN native | QNN SDK (`qnn-net-run` / SDK runner) | Convert ONNX models to QNN containers using Qualcomm converter; record conversion config |
| B. ORT + QNN EP | Official ONNX Runtime build with QNN EP enabled | Enable `QNNExecutionProvider`; record QNN backend library version |
| C. OpenHex ONNX Runtime | This project's complete ORT build | Enable `OpenHexExecutionProvider` |
| D. ORT + CPU FP32 | This project's complete ORT build (CPU EP) | Golden output + perf baseline |

Rules:
- Same device, same power mode, same warmup/runs (20/200), same input tensor, same preprocessing.
- Outputs from A/B/C are compared against D (CPU FP32 golden) with `accuracy_check.py`.
- If A is unavailable, record `N/A` with explicit reason; never silently drop the column.
