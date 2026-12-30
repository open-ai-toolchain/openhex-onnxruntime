#!/usr/bin/env bash
# Column A (QNN native) INT8/QDQ baseline preparation for the 5 selected
# official QDQ models. OpenHex itself has zero QNN dependency; this script is
# external comparison tooling only.
#
# Models:
#   mnist-12-qdq              derived deterministically from official mnist-12-int8 (QOperator)
#   mobilenetv2-12-qdq        official QDQ, batch fixed to 1
#   squeezenet1.0-13-qdq      official QDQ, already batch 1
#   resnet50-v1-12-qdq        official QDQ, batch fixed to 1
#   efficientnet-lite4-11-qdq official QDQ, replacement for SSD QDQ (Loop blocked)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env/openhex_env.sh"
OUT="${QNN_QDQ_MODELS_DIR:-$ROOT/artifacts/qnn_models_qdq}"
mkdir -p "$OUT"
[[ -n "${QNN_SDK_ROOT:-}" && -x "$QNN_SDK_ROOT/bin/x86_64-linux-clang/qairt-converter" ]] || {
  echo "QAIRT SDK not found; run scripts/env/setup_qairt.sh" >&2; exit 1; }

# Ensure the batch=1 QDQ static ONNX artifacts exist.
for m in mnist-12-qdq mobilenetv2-12-qdq squeezenet1.0-13-qdq resnet50-v1-12-qdq efficientnet-lite4-11-qdq; do
  if [[ ! -f "$ROOT/artifacts/quant_models/${m}-static.onnx" ]]; then
    python3 "$ROOT/quant/model_prep/prepare_qdq_models.py"
    break
  fi
done

convert_one() {
  local name="$1" onnx="$2" input="$3" shape="$4" layout="$5"
  local dlc="$OUT/$name.dlc"
  local log="$OUT/$name.convert.log"
  if [[ -f "$dlc" ]]; then
    echo "OK   $name.dlc (cached)"
    return 0
  fi
  echo "==> converting $name ($shape $layout)"
  if timeout 900 qairt-converter --input_network "$onnx" \
       --source_model_input_shape "$input" "$shape" \
       --source_model_input_layout "$input" "$layout" \
       --output_path "$dlc" >"$log" 2>&1; then
    if grep -q "INFO_CONVERSION_SUCCESS" "$log"; then
      echo "OK   $dlc"
      return 0
    fi
  fi
  echo "FAIL $name (see $log)"
  tail -5 "$log" || true
  return 1
}

fail=0
convert_one mnist_qdq          "$ROOT/artifacts/quant_models/mnist-12-qdq-static.onnx"          Input3   1,1,28,28   NCHW || fail=1
convert_one mobilenetv2_qdq    "$ROOT/artifacts/quant_models/mobilenetv2-12-qdq-static.onnx"    input    1,3,224,224 NCHW || fail=1
convert_one squeezenet_qdq     "$ROOT/artifacts/quant_models/squeezenet1.0-13-qdq-static.onnx"  data_0   1,3,224,224 NCHW || fail=1
convert_one resnet50_qdq       "$ROOT/artifacts/quant_models/resnet50-v1-12-qdq-static.onnx"    data     1,3,224,224 NCHW || fail=1
convert_one efficientnet_qdq   "$ROOT/artifacts/quant_models/efficientnet-lite4-11-qdq-static.onnx" "images:0" 1,224,224,3 NHWC || fail=1

python3 - "$OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
names = ["mnist_qdq", "mobilenetv2_qdq", "squeezenet_qdq", "resnet50_qdq", "efficientnet_qdq"]
status = {n: ("converted" if os.path.exists(os.path.join(out, n + ".dlc")) else "failed") for n in names}
json.dump(status, open(os.path.join(out, "status.json"), "w"), indent=2)
print("wrote", os.path.join(out, "status.json"))
PY
exit "$fail"
