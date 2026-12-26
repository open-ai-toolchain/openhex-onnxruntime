#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="$ROOT/build/android-arm64"
OUT="$ROOT/dist/android-arm64"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done
rm -rf "$OUT"
mkdir -p "$OUT/bin" "$OUT/lib" "$OUT/configs" "$OUT/scripts"
cp -f "$BUILD_DIR"/bin/openhex_run "$BUILD_DIR"/bin/openhex_bench "$OUT/bin/" 2>/dev/null || true
cp -f "$BUILD_DIR"/lib/libopenhex_ep.so "$OUT/lib/" 2>/dev/null || true
cp -f "$ROOT"/benchmarks/configs/*.yaml "$OUT/configs/"
cp -f "$ROOT"/scripts/eval/*.sh "$ROOT"/scripts/eval/*.py "$OUT/scripts/"
echo "Packaged to $OUT"
