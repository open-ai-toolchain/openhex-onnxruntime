#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env/openhex_env.sh"
OUT="$ROOT/artifacts/collect_$(date +%Y%m%d_%H%M%S)"
SERIAL=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --serial) SERIAL="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done
mkdir -p "$OUT"
ADB=(adb)
[ -n "$SERIAL" ] && ADB=(adb -s "$SERIAL")
"${ADB[@]}" logcat -d > "$OUT/logcat.txt" || true
"${ADB[@]}" pull /data/local/tmp/openhex/results "$OUT/results" || true
echo "Collected artifacts in $OUT"
