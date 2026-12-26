#!/usr/bin/env bash
# Run one model on one backend (cpu|qnn|openhex|a-qnn-native) and emit raw JSON + output dump.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

MODEL=""
EP="cpu"
SHAPE=""
WARMUP=20
RUNS=200
OUT_DIR="$ROOT/artifacts/local"
RUNNER=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --ep) EP="$2"; shift 2 ;;
    --input-shape) SHAPE="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --runner) RUNNER="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done

: "${MODEL:?--model required}"
if [ -z "$RUNNER" ]; then
  for cand in "$ROOT/build/android-arm64/bin/openhex_bench" \
              "$ROOT/build/host/bin/openhex_bench" \
              "$ROOT/dist/android-arm64/bin/openhex_bench" \
              /data/local/tmp/openhex/bin/openhex_bench; do
    if [ -x "$cand" ]; then RUNNER="$cand"; break; fi
  done
fi
: "${RUNNER:?openhex_bench not found; build first or pass --runner}"

mkdir -p "$OUT_DIR"
BASE="$(basename "$MODEL" .onnx)"
RAW="$OUT_DIR/${BASE}_${EP}.json"
DUMP="$OUT_DIR/${BASE}_${EP}.bin"

ARGS=(--model "$MODEL" --ep "$EP" --warmup "$WARMUP" --runs "$RUNS" --output-json "$RAW" --dump-output "$DUMP")
[ -n "$SHAPE" ] && ARGS+=(--input-shape "$SHAPE")
"$RUNNER" "${ARGS[@]}"
