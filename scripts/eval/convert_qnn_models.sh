#!/usr/bin/env bash
# Column A (QNN native) model preparation: ONNX -> QAIRT DLC using qairt-converter.
# OpenHex itself has zero QNN dependency; this script is external comparison tooling.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env/openhex_env.sh"
OUT="${QNN_MODELS_DIR:-$ROOT/artifacts/qnn_models}"
mkdir -p "$OUT"
[[ -n "${QNN_SDK_ROOT:-}" && -x "$QNN_SDK_ROOT/bin/x86_64-linux-clang/qairt-converter" ]] || {
  echo "QAIRT SDK not found; run scripts/env/setup_qairt.sh" >&2; exit 1; }

convert_one() {
  local name="$1" onnx="$2" input="$3" shape="$4" layout="$5"
  local log="$OUT/$name.convert.log"
  if [[ -f "$OUT/$name.dlc" ]]; then
    echo "OK   $name.dlc (cached)"
    return 0
  fi
  if [[ ! -f "$onnx" ]]; then
    echo "SKIP $name (missing $onnx)"
    return 1
  fi
  echo "==> converting $name ($shape $layout)"
  if timeout 900 qairt-converter --input_network "$onnx" \
       --source_model_input_shape "$input" "$shape" \
       --source_model_input_layout "$input" "$layout" \
       --output_path "$OUT/$name.dlc" >"$log" 2>&1; then
    echo "OK   $OUT/$name.dlc"
    return 0
  else
    echo "FAIL $name (see $log)"
    tail -4 "$log" || true
    return 1
  fi
}

fail=0
convert_one mnist          "$ROOT/models/mnist/mnist-8.onnx"                                Input3 1,1,28,28     NCHW || fail=1
convert_one mobilenetv2    "$ROOT/models/mobilenetv2/mobilenetv2-12.onnx"                  input  1,3,224,224   NCHW || fail=1
convert_one squeezenet     "$ROOT/models/squeezenet/squeezenet1.1-7.onnx"                  data   1,3,224,224   NCHW || fail=1
convert_one resnet50_v2    "$ROOT/models/resnet50_v2/resnet50-v2-7.onnx"                  data   1,3,224,224   NCHW || fail=1
# SSD-MobileNetV1 (onnx/models ssd_mobilenet_v1_12) contains ONNX Loop ops (pre/post-processing);
# QAIRT converter rejects onnx_loop. Tiny-YOLOv3-11 from onnx/models also contains Loop/NMS ops.
# Documented block in report: A column is N/A for M-05; B/C/D still cover it (Loop falls back to CPU).
if ! convert_one ssd_mobilenetv1 "$ROOT/models/ssd_mobilenetv1/ssd_mobilenet_v1_12.onnx" inputs 1,300,300,3 NHWC; then
  echo "BLOCKED ssd_mobilenetv1: ONNX Loop op (onnx_loop) unsupported by QAIRT converter (documented; fallback Tiny-YOLOv3 also has Loop/NMS)"
fi

python3 - "$OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
locked = ["mnist", "mobilenetv2", "squeezenet", "resnet50_v2", "ssd_mobilenetv1"]
status = {}
for n in locked:
    status[n] = "converted" if os.path.exists(os.path.join(out, n + ".dlc")) else (
        "blocked_onnx_loop" if n == "ssd_mobilenetv1" else "failed")
status["tiny_yolov3_fallback"] = "blocked_onnx_loop_nms (onnx/models tiny-yolov3-11.onnx)"
json.dump(status, open(os.path.join(out, "status.json"), "w"), indent=2)
print("wrote", os.path.join(out, "status.json"))
PY
exit "$fail"
