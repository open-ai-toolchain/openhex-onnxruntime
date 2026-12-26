#!/usr/bin/env bash
# Run all 5 locked models across available backends, emit results.csv and summary.md.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/artifacts/v01_$(date +%Y%m%d_%H%M%S)"
EPS="cpu,qnn,openhex,a-qnn-native"
WARMUP=20
RUNS=200

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --eps) EPS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done
mkdir -p "$OUT/raw"

IFS=',' read -ra EP_LIST <<< "$EPS"
for cfg in "$ROOT"/benchmarks/configs/*.yaml; do
  name="$(basename "$cfg" .yaml)"
  model="$(grep '^model_path:' "$cfg" | awk '{print $2}')"
  shape="$(grep '^  shape:' "$cfg" | head -1 | sed 's/.*\[//;s/\].*//;s/,//g;s/ //g')"
  [ -f "$ROOT/$model" ] || { echo "SKIP $name (model missing: $model)"; continue; }
  for ep in "${EP_LIST[@]}"; do
    echo "==> $name / $ep"
    if [ "$ep" = "a-qnn-native" ]; then
      echo "    A. QNN native requires external QNN SDK conversion; mark N/A if unavailable."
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
