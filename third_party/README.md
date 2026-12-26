# Third-party dependencies (not vendored)

| Component | Version (v0.1 target) | Source | Notes |
|---|---|---|---|
| ONNX Runtime | v1.20.1 | https://github.com/microsoft/onnxruntime | Base for the complete `OpenHex ONNX Runtime` package |
| llama.cpp (Hexagon HTP reference) | master snapshot 2026-12-26 | https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-hexagon | Runtime reference only (no code copy) |
| Android NDK | r27c | https://dl.google.com/android/repository/android-ndk-r27c-linux.zip | Cross-compilation |
| Qualcomm Hexagon NPU SDK | user-provided | Qualcomm QPM3 / SDK portal | Proprietary; must be accepted locally |
| ONNX models (5 locked) | pinned by sha256 | https://github.com/onnx/models | See `scripts/models/models.lock.json` |
