# Version Lock (v0.1)

- Host OS: Ubuntu 22.04 (x86_64 VM)
- Android NDK: r27c (`~/.local/openhex-tools/android-ndk-r27c`); llama.cpp manifest uses r29 (Docker image)
- CMake: 3.22.1, Ninja: 1.10.1, Git: 2.34.1, adb: 1.0.41 (platform-tools 37.0.3)
- ONNX Runtime base: v1.20.1 (`~/openhex-src/onnxruntime`)
- llama.cpp reference: master snapshot 2026-12-26 (`~/openhex-src/llama.cpp`)
- Qualcomm Hexagon SDK: 6.7.0.0 (repackaged via https://github.com/snapdragon-toolchain/hexagon-sdk, HEXAGON_Tools 21.0.04; no Qualcomm QPM login required)
- Qualcomm AI Runtime (QAIRT / QNN) SDK: 2.53.0.261127 (`~/.local/openhex-tools/qairt/2.53.0.261127`, zip sha256 `8984f54e1404afc04678dabb6cf4ee04d983143753061889da831f7ebadba580`; comparison columns A/B only, zero QNN dependency in OpenHex)
- Host Python deps for QAIRT conversion: numpy 1.26.4, onnx 1.16.1, onnxruntime 1.18.1, pandas 2.3.3, onnxsim 0.6.2, scipy 1.15.3, pyyaml 6.0.3, pillow 10.2.0
- Target device: Snapdragon 8 Gen 2 (SM8550 / HTP v73), Android adb
