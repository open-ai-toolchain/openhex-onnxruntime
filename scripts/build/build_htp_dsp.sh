#!/usr/bin/env bash
# Build the OpenHex direct-HTP FastRPC DSP library (SM8550 / HTP v73) with the
# Hexagon SDK toolchain. Produces build/htp/libopenhex-htp-v73.so and refreshes
# the generated client stub/header under htp/generated/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env/openhex_env.sh"

BUILD_DIR="${OPENHEX_HTP_BUILD_DIR:-$ROOT/build/htp-dsp}"
DSP_VERSION="${OPENHEX_DSP_VERSION:-v73}"
PREBUILT_LIB_DIR="${OPENHEX_PREBUILT_LIB_DIR:-toolv21_v73}"

cmake -S "$ROOT/htp" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ROOT/htp/cmake-toolchain.cmake" \
  -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" \
  -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS_ROOT" \
  -DDSP_VERSION="$DSP_VERSION" \
  -DPREBUILT_LIB_DIR="$PREBUILT_LIB_DIR" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR"

mkdir -p "$ROOT/htp/generated" "$ROOT/build/htp"
cp -f "$BUILD_DIR/openhex_htp.h" "$ROOT/htp/generated/openhex_htp.h"
cp -f "$BUILD_DIR/openhex_htp_stub.c" "$ROOT/htp/generated/openhex_htp_stub.c"
cp -f "$BUILD_DIR/libopenhex-htp-${DSP_VERSION}.so" "$ROOT/build/htp/"
echo "Built HTP DSP lib: $ROOT/build/htp/libopenhex-htp-${DSP_VERSION}.so"
