#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env/openhex_env.sh"

BUILD_DIR="$ROOT/build/host"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done

: "${ORT_ROOT:?set ORT_ROOT to host ONNX Runtime}"

cmake -S "$ROOT" -B "$BUILD_DIR" -G Ninja \
  -DORT_ROOT="$ORT_ROOT" \
  -DOPENHEX_BUILD_TESTS=ON \
  -DCMAKE_BUILD_TYPE=Debug
cmake --build "$BUILD_DIR" -j
ctest --test-dir "$BUILD_DIR" --output-on-failure
