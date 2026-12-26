#!/usr/bin/env bash
# Deploy a packaged ORT Android arm64 dist (B: qnn, C: openhex, D: cpu) to a connected device.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env/openhex_env.sh"
MODE="qnn"; DIST=""; SERIAL=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --dist) DIST="$2"; shift 2 ;;
    --serial) SERIAL="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done
DIST="${DIST:-$ROOT/dist/ort-${MODE}-android-arm64}"
[[ -d "$DIST" ]] || { echo "dist not found: $DIST" >&2; exit 1; }
ADB=(adb); [[ -n "$SERIAL" ]] && ADB=(adb -s "$SERIAL")
"${ADB[@]}" get-state >/dev/null 2>&1 || { echo "No adb device connected" >&2; exit 1; }
DEV="/data/local/tmp/openhex/ort-${MODE}"
"${ADB[@]}" shell "mkdir -p $DEV"
"${ADB[@]}" push "$DIST" "$DEV" >/dev/null
"${ADB[@]}" shell "chmod +x $DEV/bin/* $DEV/scripts/*.sh 2>/dev/null || true; mkdir -p $DEV/models"
# Models are pushed separately by the caller (large files).
cat <<EOF
Deployed $DIST -> $DEV
Example:
  adb ${SERIAL:+-s $SERIAL }shell "LD_LIBRARY_PATH=$DEV/lib${MODE/qnn/:$DEV/qnn/lib}${MODE/openhex/:$HEXAGON_SDK_ROOT/ipc/fastrpc/remote/ship/android_aarch64} ADSP_LIBRARY_PATH='$DEV/qnn/skel;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp' $DEV/bin/openhex_bench --model $DEV/models/mnist-8.onnx --ep $MODE --input-shape 1,1,28,28 --warmup 20 --runs 200"
EOF
