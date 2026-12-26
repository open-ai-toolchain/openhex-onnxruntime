# Build Guide (v0.1 skeleton)

## Host tools (no root required)
```bash
source scripts/env/openhex_env.sh
./scripts/env/setup_tools.sh
./scripts/env/check_host_deps.sh
```
`setup_tools.sh` extracts `git/cmake/ninja/adb` from Ubuntu `.deb` packages plus Google `platform-tools` into `~/.local/openhex-tools`; Android NDK r27c can be downloaded directly from dl.google.com into `~/.local/openhex-tools/android-ndk-r27c`.

## Dependencies (user-provided, not vendored)
| Dependency | Env var | Notes |
|---|---|---|
| Android NDK | `ANDROID_NDK` | r27c verified on this VM |
| Qualcomm Hexagon NPU SDK | `HEXAGON_SDK_ROOT` | Requires Qualcomm account/QPM3; not in git |
| ONNX Runtime (Android arm64 / host) | `ORT_ROOT` | v1.20.1 used as reference base for the complete package |
| SM8550 Android device | `adb devices` | HTP v73, adb enabled |

## Two build modes
1. **Complete OpenHex ONNX Runtime package (v0.1 delivery)**: take ONNX Runtime v1.20.1 source (`~/openhex-src/onnxruntime`), add `onnxruntime/core/providers/openhex/` and register `OpenHexExecutionProvider` in ORT provider factory, then build Android arm64 with `-Donnxruntime_USE_OPENHEX=ON`.
2. **Standalone dev build (this repo)**: `./scripts/build/build_openhex_android.sh` for fast EP/runtime iteration against `ORT_ROOT` and `HEXAGON_SDK_ROOT`.

## Reference source checkout on this machine
- `~/openhex-src/llama.cpp` — main HTP runtime reference (`ggml/src/ggml-hexagon/htp`)
- `~/openhex-src/onnxruntime` — ORT v1.20.1 base + QNN EP directory used **only as structure reference** (no QNN dependency in OpenHex)
