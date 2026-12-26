# Integrating OpenHex into the complete ONNX Runtime tree (v0.1)

OpenHex ships as a **complete OpenHex ONNX Runtime package** (not a standalone plugin).
Integration steps against ORT v1.20.1 (`~/openhex-src/onnxruntime`):

1. Copy `src/openhex_ep/` into `onnxruntime/core/providers/openhex/`.
2. Add `onnxruntime/core/providers/openhex/CMakeLists.txt` with `-Donnxruntime_USE_OPENHEX` and Hexagon SDK linkage.
3. Add `OpenHex` to `onnxruntime/core/providers/provider_types.h` / provider registration list (mirroring how other built-in EPs are registered; QNN EP directory is used **only** as an ORT structure reference, with zero QNN dependency).
4. Add `openhex_provider_factory_creator.h` / `OrtApi` entry so `AppendExecutionProvider("OpenHex", opts)` and `register_execution_provider_library` work.
5. Build Android arm64 (`--android --android_abi arm64-v8a --config Release --use_openhex`).

This integration patch will be generated and validated once T-005/T-006 start with the ORT source tree and Hexagon SDK available.
