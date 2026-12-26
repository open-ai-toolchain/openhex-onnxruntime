#!/usr/bin/env bash
# Download + extract Qualcomm AI Runtime (QAIRT / QNN) SDK 2.53.0.261127 for
# comparison columns A (QNN native) and B (ORT + QNN EP).
# OpenHex itself has zero QNN dependency; this is an external comparison toolchain.
set -euo pipefail

VER="${QAIRT_VERSION:-2.53.0.261127}"
URL="${QAIRT_ZIP_URL:-https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.53.0.261127/v2.53.0.261127.zip}"
ZIP="${QAIRT_ZIP_PATH:-$HOME/Documents/Default Project/downloads/sdks/v2.53.0.261127.zip}"
TOOLS="${OPENHEX_TOOLS_HOME:-$HOME/.local/openhex-tools}"
DEST="$TOOLS/qairt/$VER"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ -x "$DEST/bin/qnn-onnx-converter" || -x "$DEST/bin/x86_64-linux-clang/qnn-onnx-converter" ]]; then
  echo "QAIRT $VER already extracted at $DEST"
else
  if [[ ! -f "$ZIP" ]]; then
    echo "Downloading QAIRT $VER zip (3.1 GB) -> $ZIP"
    python3 "$ROOT/scripts/env/parallel_download.py" "$URL" "$ZIP" \
      --connections 12 --chunk-mb 16 --insecure
  fi
  echo "Extracting $ZIP -> $TOOLS"
  mkdir -p "$TOOLS"
  unzip -q -o "$ZIP" -d "$TOOLS"
fi

# Python dependencies needed by qnn-onnx-converter (host side).
if [[ "${QAIRT_SKIP_PIP:-0}" != "1" ]]; then
  python3 - <<'PY'
import importlib.util, subprocess, sys
need = [m for m in ("onnx", "numpy", "onnxruntime") if importlib.util.find_spec(m) is None]
if need:
    pkgs = {"onnx": "onnx==1.16.1", "numpy": "numpy==1.26.4", "onnxruntime": "onnxruntime==1.18.1"}
    args = [sys.executable, "-m", "pip", "install", "--user", "--quiet"] + [pkgs[m] for m in need]
    print("pip install:", " ".join(pkgs[m] for m in need))
    subprocess.check_call(args)
else:
    print("python deps (onnx/numpy/onnxruntime): already present")
PY
fi

echo "QAIRT $VER ready at $DEST"
echo "Run: source $ROOT/scripts/env/openhex_env.sh"
