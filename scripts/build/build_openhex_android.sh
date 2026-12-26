#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env/openhex_env.sh"

BUILD_DIR="$ROOT/build/android-arm64"
API="${ANDROID_API_LEVEL:-31}"
BUILD_TYPE="Release"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --api) API="$2"; shift 2 ;;
    --debug) BUILD_TYPE="Debug"; shift ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done

: "${ANDROID_NDK:?set ANDROID_NDK or source scripts/env/openhex_env.sh}"
: "${HEXAGON_SDK_ROOT:?set HEXAGON_SDK_ROOT to local Qualcomm Hexagon SDK}"
: "${ORT_ROOT:?set ORT_ROOT to Android arm64 ONNX Runtime}"

cmake -S "$ROOT" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-${API} \
  -DANDROID_API_LEVEL=${API} \
  -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" \
  -DORT_ROOT="$ORT_ROOT" \
  -DOPENHEX_BUILD_RUNNER=ON \
  -DOPENHEX_BUILD_TESTS=OFF \
  -DOPENHEX_ENABLE_PROFILING=ON \
  -DCMAKE_BUILD_TYPE="$BUILD_TYPE"
cmake --build "$BUILD_DIR" -j
