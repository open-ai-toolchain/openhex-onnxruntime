#!/usr/bin/env bash
# Run all 5 locked models across available backends, emit results.csv and summary.md.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/artifacts/v01_$(date +%Y%m%d_%H%M%S)"
EPS="cpu,qnn,openhex,a-qnn-native"
WARMUP=20
RUNS=200
QNN_NATIVE_MODE="${QNN_NATIVE_MODE:-device}"   # device (SM8550 HTP) | host (conversion validation)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --eps) EPS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --a-mode) QNN_NATIVE_MODE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done
mkdir -p "$OUT/raw"

IFS=',' read -ra EP_LIST <<< "$EPS"
# Locked v0.1 model set (tiny_yolov3.yaml is fallback-only, run explicitly if needed).
for name in mnist mobilenetv2 squeezenet resnet50_v2 ssd_mobilenetv1; do
  cfg="$ROOT/benchmarks/configs/${name}.yaml"
  [ -f "$cfg" ] || { echo "SKIP $name (config missing)"; continue; }
  model="$(grep '^model_path:' "$cfg" | awk '{print $2}')"
  shape="$(grep '^  shape:' "$cfg" | head -1 | sed 's/.*\[//;s/\].*//;s/ //g')"
  [ -f "$ROOT/$model" ] || { echo "SKIP $name (model missing: $model)"; continue; }
  for ep in "${EP_LIST[@]}"; do
    echo "==> $name / $ep"
    if [ "$ep" = "a-qnn-native" ]; then
      dlc="$ROOT/artifacts/qnn_models/${name}.dlc"
      if [ ! -f "$dlc" ]; then
        echo "    A. QNN native N/A for $name (DLC missing: $(basename "$dlc"); see docs/qnn_comparison.md)"
        echo "A_N/A $name (DLC missing)" >> "$OUT/failures.txt"
        continue
      fi
      echo "    A. QNN native mode=$QNN_NATIVE_MODE"
      "$ROOT/scripts/eval/run_qnn_native.sh" --name "$name" --shape "$shape" \
        --mode "$QNN_NATIVE_MODE" --warmup "$WARMUP" --runs "$RUNS" \
        --out-dir "$OUT/raw" || echo "FAILED $name/a-qnn-native" >> "$OUT/failures.txt"
      continue
    fi
    "$ROOT/scripts/eval/run_model.sh" \
      --model "$ROOT/$model" --ep "$ep" --input-shape "$shape" \
      --warmup "$WARMUP" --runs "$RUNS" --out-dir "$OUT/raw" || echo "FAILED $name/$ep" >> "$OUT/failures.txt"
  done
done

python3 "$ROOT/scripts/eval/perf_profile.py" --in-dir "$OUT/raw" --out "$OUT/results.csv"
python3 "$ROOT/scripts/eval/compare_backends.py" --in "$OUT/results.csv" --out "$OUT/summary.md"
echo "Done: $OUT"
