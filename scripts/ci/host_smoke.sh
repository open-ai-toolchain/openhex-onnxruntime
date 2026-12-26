#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env/openhex_env.sh"

cmake -S "$ROOT" -B "$ROOT/build/host" -G Ninja \
  -DORT_ROOT="${ORT_ROOT:-$ROOT/build/host/ort}" \
  -DOPENHEX_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build "$ROOT/build/host" -j
ctest --test-dir "$ROOT/build/host" --output-on-failure
python3 -m py_compile "$ROOT"/scripts/eval/*.py "$ROOT"/tests/python/*.py
echo "host_smoke OK"
