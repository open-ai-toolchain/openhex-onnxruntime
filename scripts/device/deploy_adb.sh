#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env/openhex_env.sh"
DIST="$ROOT/dist/android-arm64"
DEVICE_DIR="/data/local/tmp/openhex"
SERIAL=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dist) DIST="$2"; shift 2 ;;
    --serial) SERIAL="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done
ADB=(adb)
[ -n "$SERIAL" ] && ADB=(adb -s "$SERIAL")
"${ADB[@]}" shell "mkdir -p $DEVICE_DIR/bin $DEVICE_DIR/lib $DEVICE_DIR/models $DEVICE_DIR/configs $DEVICE_DIR/results"
"${ADB[@]}" push "$DIST/" "$DEVICE_DIR/"
"${ADB[@]}" shell "chmod +x $DEVICE_DIR/bin/* $DEVICE_DIR/scripts/*.sh"
echo "Deployed $DIST -> $DEVICE_DIR"
