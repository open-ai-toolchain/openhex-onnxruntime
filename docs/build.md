# Build Guide (v0.3)

## Host tools (no root required)

### v0.3 8-bit QDQ Quick Start (summary)

For the complete model/quantization details, A/B/C/D report and Xiaomi 13 steps see
[`docs/v0.3_int8_report.md`](v0.3_int8_report.md). Minimal path:

```bash
source scripts/env/openhex_env.sh
./scripts/models/download_qdq_models.sh --prepare
./scripts/build/build_htp_dsp.sh
./scripts/build/integrate_ort.sh
./scripts/build/build_ort_android.sh --mode openhex --target onnxruntime --jobs 10
./scripts/build/package_ort_android.sh --mode openhex
# -> dist/ort-openhex-android-arm64/{lib,bin,htp,include}
```

Deploy `libonnxruntime.so`, `openhex_bench`, and `htp/libopenhex-htp-v73.so` to
`/data/local/tmp/openhex/ort-openhex/` and push the prepared `*-static.onnx` models to
`/data/local/tmp/openhex/models/`. Run column C with:

```bash
adb shell 'cd /data/local/tmp/openhex/ort-openhex && \
  export LD_LIBRARY_PATH=$PWD/lib \
         ADSP_LIBRARY_PATH="$PWD/htp;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp" \
         OPENHEX_QDQ_INT8=1 && \
  ./bin/openhex_bench --model /data/local/tmp/openhex/models/mobilenetv2-12-qdq-static.onnx \
    --ep openhex --warmup 10 --runs 50 --output-json /tmp/c.json'
```

`integrate_ort.sh` syncs the current `src/openhex_ep` + `htp/openhex_htp_common.h` +
`htp/generated/*` into `~/openhex-src/onnxruntime-openhex`; re-run it after EP changes
before rebuilding ORT. `package_ort_android.sh --mode openhex` builds the self-contained
dist (including `openhex_bench`/`openhex_run`) and copies
`build/htp/libopenhex-htp-v73.so` (produced by `build_htp_dsp.sh`). Do not put the
Hexagon SDK stub `libcdsprpc.so` in `LD_LIBRARY_PATH`.
```bash
source scripts/env/openhex_env.sh
./scripts/env/setup_tools.sh
./scripts/env/check_host_deps.sh
```
`setup_tools.sh` extracts `git/cmake/ninja/adb` from Ubuntu `.deb` packages plus Google `platform-tools` into `~/.local/openhex-tools`; Android NDK r27c can be downloaded directly from dl.google.com into `~/.local/openhex-tools/android-ndk-r27c`.

## Where downloaded/installed files live (this VM)
| Path | Contents |
|---|---|
| `~/Documents/Default_Project/downloads/` | Central download folder: `sdks/v2.53.0.261127.zip` (QAIRT zip), `models/`, `references/` (see its `README.md`) |
| `~/.local/openhex-tools/hexagon/6.7.0.0` | Hexagon SDK 6.7.0.0 |
| `~/.local/openhex-tools/qairt/2.53.0.261127` | QAIRT/QNN SDK 2.53.0 (comparison A/B only) |
| `~/.local/openhex-tools/android-ndk-r27c` | Android NDK r27c |
| `~/.local/openhex-tools/android-sdk` | Android SDK cmdline-tools + platform-tools |
| `~/openhex-src/onnxruntime` | ORT v1.20.1 source (column B) |
| `~/openhex-src/onnxruntime-openhex` | ORT v1.20.1 + OpenHex EP (column C) |
| `~/openhex-src/builds/` | Out-of-tree ORT Android build outputs/logs |
| `openhex-onnxruntime/models/` | 5 locked ONNX models (+ Tiny-YOLOv3 fallback) |

## Dependencies (user-provided, not vendored)
| Dependency | Env var | Notes |
|---|---|---|
| Android NDK | `ANDROID_NDK` | r27c installed locally; llama.cpp manifest uses r29 |
| Qualcomm Hexagon NPU SDK | `HEXAGON_SDK_ROOT` | **No Qualcomm login required**: use repackaged `snapdragon-toolchain/hexagon-sdk` v6.7.0.0 (same version as llama.cpp `ggml/src/ggml-hexagon/toolchain.json`) |
| Qualcomm AI Runtime (QAIRT/QNN) SDK 2.53.0.261127 | `QNN_SDK_ROOT` / `QAIRT_SDK_ROOT` | **Comparison columns A/B only** (OpenHex has zero QNN dependency). Installed at `~/.local/openhex-tools/qairt/2.53.0.261127` |
| ONNX Runtime (Android arm64 / host) | `ORT_ROOT` | v1.20.1 used as reference base for the complete package |
| SM8550 Android device | `adb devices` | HTP v73, adb enabled |

### Hexagon SDK installation (recommended, matches llama.cpp docs)
`docs/backend/snapdragon/README.md` in llama.cpp points to `https://github.com/snapdragon-toolchain` for cross-compilation toolchains. Two equivalent routes:

1. **Direct Linux tarball (used on this VM, no Docker/Qualcomm account):**
   ```bash
   # v6.7.0.0 pinned by llama.cpp ggml/src/ggml-hexagon/toolchain.json
   URL="https://github.com/snapdragon-toolchain/hexagon-sdk/releases/download/v6.7.0.0/hexagon-sdk-v6.7.0.0-amd64-lnx.tar.xz"
   python3 -c "import urllib.request; urllib.request.urlretrieve('$URL','/tmp/opencode/hexagon-sdk.tar.xz')"
   mkdir -p "$HOME/.local/openhex-tools/hexagon"
   tar -xJf /tmp/opencode/hexagon-sdk.tar.xz -C "$HOME/.local/openhex-tools/hexagon"
   export HEXAGON_SDK_ROOT="$HOME/.local/openhex-tools/hexagon/6.7.0.0"
   export HEXAGON_TOOLS_ROOT="$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04"
   ```
2. **Public Docker image (`snapdragon-toolchain/docker`, `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`):**
   Includes NDK r29 + Hexagon SDK 6.7.0.0 + `HEXAGON_Tools/21.0.04` + CMake; useful if DSP-side HTP compilation needs an isolated toolchain environment:
   ```bash
   docker run -it --rm -u $(id -u):$(id -g) -v "$PWD:/workspace" \
     ghcr.io/snapdragon-toolchain/arm64-android:v0.8
   ```
   Inside: `HEXAGON_SDK_ROOT=/opt/hexagon/6.7.0.0`, `ANDROID_NDK_ROOT=/opt/android-ndk-r29`.
   (llama.cpp's `scripts/snapdragon/build.py` automates pulling/running this image.)

### QAIRT / QNN SDK 2.53.0 installation (comparison columns A and B only)
Follows Qualcomm `tutorial_sample_app_linux` (bundled in the SDK under `docs/QAIRT-Docs/QAIRT-API/tutorial_sample_app_linux.html`). OpenHex code never links or includes QNN.

```bash
# Direct zip download (no QPM login required)
URL="https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.53.0.261127/v2.53.0.261127.zip"
python3 scripts/env/parallel_download.py "$URL" /tmp/opencode/v2.53.0.261127.zip --connections 12 --chunk-mb 16 --insecure
unzip -q /tmp/opencode/v2.53.0.261127.zip -d "$HOME/.local/openhex-tools"   # -> qairt/2.53.0.261127
# Or reproduce with the helper: ./scripts/env/setup_qairt.sh
source scripts/env/openhex_env.sh
qairt-converter --help          # uses $QNN_SDK_ROOT/bin/x86_64-linux-clang
qairt-net-run --help
```
Host Python packages installed user-local: `numpy==1.26.4 onnx==1.16.1 onnxruntime==1.18.1 pandas==2.3.3 onnxsim==0.6.2 scipy==1.15.3 pyyaml==6.0.3 pillow==10.2.0` (via Tsinghua PyPI mirror for speed).

Notes:
- Old `/home/qairt` (created Oct 6) is owned by user `qairt` with mode 750 and current user `chenbd` has no passwordless sudo; it could not be inspected, so QAIRT was extracted once to `~/.local/openhex-tools/qairt/2.53.0.261127` with user confirmation. If `/home/qairt` already contains QAIRT 2.53.0, remove one copy after comparing (`du -sh`).
- `scripts/eval/convert_qnn_models.sh`: ONNX -> DLC for A. MNIST, MobileNetV2, SqueezeNet, ResNet50-v2 convert and match ORT CPU golden (max abs err ≤ 6e-6, cosine ≥ 0.999999). **SSD-MobileNetV1 (`ssd_mobilenet_v1_12.onnx`) is blocked**: it contains ONNX `Loop` ops (`generic_loop_Loop__42` / `__74`) and QAIRT reports `No translation registered for op type onnx_loop`. Fallback Tiny-YOLOv3 is downloaded and used for M-05 when conversion passes; this is documented in the report.
- `scripts/eval/run_qnn_native.sh --mode host|device`: A column runner. `host` validates conversion using QNN CPU backend; `device` pushes QAIRT Android arm64 runtime + HTP v73 skeleton to `/data/local/tmp/openhex/qnn` and runs `qairt-net-run --use_htp` / `qairt-throughput-net-run --backend htp`.

## Direct-HTP DSP library + OpenHex ORT build (column C)
```bash
source scripts/env/openhex_env.sh
./scripts/build/build_htp_dsp.sh                         # builds build/htp/libopenhex-htp-v73.so; refreshes htp/generated*
./scripts/build/integrate_ort.sh                         # syncs src/openhex_ep + htp common/generated files into ~/openhex-src/onnxruntime-openhex
./scripts/build/build_ort_android.sh --mode openhex --target onnxruntime
./scripts/build/package_ort_android.sh --mode openhex    # dist/ort-openhex-android-arm64/{lib,bin,htp,configs,...}
```
Device staging and C run env:
```bash
adb push dist/ort-openhex-android-arm64/lib/libonnxruntime.so /data/local/tmp/openhex/ort-openhex/lib/
adb push dist/ort-openhex-android-arm64/bin/openhex_run dist/ort-openhex-android-arm64/bin/openhex_bench /data/local/tmp/openhex/ort-openhex/bin/
adb push dist/ort-openhex-android-arm64/htp/libopenhex-htp-v73.so /data/local/tmp/openhex/ort-openhex/htp/
adb shell 'cd /data/local/tmp/openhex/ort-openhex && \
  LD_LIBRARY_PATH=$PWD/lib ADSP_LIBRARY_PATH="$PWD/htp;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp" \
  ./bin/openhex_bench --model /data/local/tmp/openhex/models/mnist-8.onnx --ep openhex --warmup 2 --runs 10'
```
- Note: ORT's `utils.cc` `ProviderIsCpuBased` includes OpenHex via `apply_ort_patches.py`; without it ORT inserts `MemcpyToHost/FromHost` nodes assigned to OpenHex and session init fails with "Kernel not found".
- HTP runtime constraints: enable unsigned PD on CDSP domain 3; use system `/vendor/lib64/libcdsprpc.so` on device (do not put Hexagon SDK's `libcdsprpc.so` in `LD_LIBRARY_PATH`); DSP lib is loaded from the `ADSP_LIBRARY_PATH`/managed path via `file:///libopenhex-htp-v73.so?...&_dom=cdsp&_session=0`.

## Two build modes
1. **Complete OpenHex ONNX Runtime package (v0.1 delivery)**: take ONNX Runtime v1.20.1 source (`~/openhex-src/onnxruntime`), add `onnxruntime/core/providers/openhex/` and register `OpenHexExecutionProvider` in ORT provider factory, then build Android arm64 with `-Donnxruntime_USE_OPENHEX=ON`.
2. **Standalone dev build (this repo)**: `./scripts/build/build_openhex_android.sh` for fast EP/runtime iteration against `ORT_ROOT` and `HEXAGON_SDK_ROOT`.

## Reference source checkout on this machine
- `~/openhex-src/llama.cpp` — main HTP runtime reference (`ggml/src/ggml-hexagon/htp`)
- `~/openhex-src/onnxruntime` — ORT v1.20.1 base + QNN EP directory used **only as structure reference** (no QNN dependency in OpenHex)
