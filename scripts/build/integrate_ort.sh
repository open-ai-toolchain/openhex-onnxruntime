#!/usr/bin/env bash
# Integrate OpenHex EP into an ONNX Runtime source tree to produce a complete
# "OpenHex ONNX Runtime" package (independent, no QNN dependency).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ORT_SRC="${ORT_SRC_ROOT:-$HOME/openhex-src/onnxruntime}"
DEST=""
IN_PLACE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ort-src) ORT_SRC="$2"; shift 2 ;;
    --dest) DEST="$2"; shift 2 ;;
    --in-place) IN_PLACE=1; shift ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done

: "${ORT_SRC:?set ORT_SRC_ROOT to an ONNX Runtime v1.20.x source tree}"
[[ -f "$ORT_SRC/cmake/CMakeLists.txt" ]] || { echo "Not an ORT source tree: $ORT_SRC" >&2; exit 1; }

if [[ $IN_PLACE -eq 1 ]]; then
  DEST="$ORT_SRC"
else
  DEST="${DEST:-$HOME/openhex-src/onnxruntime-openhex}"
  if [[ ! -d "$DEST" ]]; then
    echo "Cloning ORT source tree -> $DEST"
    mkdir -p "$(dirname "$DEST")"
    cp -a "$ORT_SRC" "$DEST"
  fi
fi

python3 "$ROOT/ort_integration/apply_ort_patches.py" \
  --ort-src "$DEST" --openhex-root "$ROOT"

echo "ORT_INTEGRATED_SRC=$DEST"
