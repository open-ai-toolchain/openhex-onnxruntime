#!/usr/bin/env bash
# Build an Android arm64 ONNX Runtime shared library for comparison columns:
#   --mode qnn      : ORT + QNNExecutionProvider (column B, uses QAIRT SDK 2.53.0)
#   --mode openhex  : OpenHex ONNX Runtime (column C, OpenHexExecutionProvider, zero QNN deps)
#   --mode cpu      : ORT CPU only baseline (column D)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env/openhex_env.sh"

MODE="qnn"; API=31; JOBS=10; SRC=""; BUILD_DIR=""; EXTRA_DEFINES=(); TARGET=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --api) API="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --src) SRC="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --define) EXTRA_DEFINES+=("$2"); shift 2 ;;
    --target) TARGET="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done
case "$MODE" in
  qnn) SRC="${SRC:-$HOME/openhex-src/onnxruntime}" ;;
  openhex) SRC="${SRC:-$HOME/openhex-src/onnxruntime-openhex}" ;;
  cpu) SRC="${SRC:-$HOME/openhex-src/onnxruntime}" ;;
  *) echo "--mode must be qnn|openhex|cpu" >&2; exit 2 ;;
esac
BUILD_DIR="${BUILD_DIR:-$HOME/openhex-src/builds/ort-${MODE}-android}"
SDK="${ANDROID_SDK_ROOT:-$HOME/.local/openhex-tools/android-sdk}"
NDK="${ANDROID_NDK:?set ANDROID_NDK or source scripts/env/openhex_env.sh}"
CMakeBin="$(command -v cmake)"
echo "cmake: $CMakeBin ($($CMakeBin --version | head -1))"
echo "mode=$MODE src=$SRC build=$BUILD_DIR"

EIGEN_DIR="${OPENHEX_EIGEN_PATH:-$HOME/Documents/Default_Project/downloads/references/eigen-e7248b26a1ed53fa030c5c459f7ea095dfd276ac}"
ARGS=(--build_dir "$BUILD_DIR" --config Release --update --build
      --android --android_abi arm64-v8a --android_api "$API"
      --android_sdk_path "$SDK" --android_ndk_path "$NDK"
      --build_shared_lib --skip_tests --skip_submodule_sync
      --cmake_generator Ninja --parallel "$JOBS"
      --cmake_path "$CMakeBin")
if [[ -d "$EIGEN_DIR" ]]; then
  ARGS+=(--use_preinstalled_eigen --eigen_path "$EIGEN_DIR")
fi
case "$MODE" in
  qnn)
    : "${QNN_SDK_ROOT:?QAIRT SDK not configured}"
    ARGS+=(--use_qnn --qnn_home "$QNN_SDK_ROOT")
    ;;
  openhex)
    ARGS+=(--cmake_extra_defines onnxruntime_USE_OPENHEX=ON onnxruntime_USE_QNN=OFF)
    ;;
  cpu)
    ARGS+=(--cmake_extra_defines onnxruntime_USE_QNN=OFF onnxruntime_USE_OPENHEX=OFF)
    ;;
esac
for d in "${EXTRA_DEFINES[@]}"; do ARGS+=(--cmake_extra_defines "$d"); done
[[ -n "$TARGET" ]] && ARGS+=(--target "$TARGET")

cd "$SRC"
python3 tools/ci_build/build.py "${ARGS[@]}" 2>&1 | tee "$BUILD_DIR.log"
