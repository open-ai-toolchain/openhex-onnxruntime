#!/usr/bin/env bash
# Download and checksum the 5 locked v0.1 ONNX models.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOCK="$ROOT/scripts/models/models.lock.json"
OUT="$ROOT/models"
WITH_FALLBACK=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --lock) LOCK="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --with-fallback) WITH_FALLBACK=1; shift ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done
mkdir -p "$OUT"

python3 - "$LOCK" "$OUT" "$WITH_FALLBACK" <<'PY'
import sys, json, hashlib, os, urllib.request
lock_path, out = sys.argv[1], sys.argv[2]
with_fallback = len(sys.argv) > 3 and sys.argv[3] == "1"
with open(lock_path) as f:
    spec = json.load(f)

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fp:
        for b in iter(lambda: fp.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

entries = list(spec['models'])
if with_fallback:
    entries.append(spec['fallback'])

for m in entries:
    dst = os.path.join(out, m['id'], m['filename'])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        print(f"Downloading {m['id']}: {m['download_url']}")
        urllib.request.urlretrieve(m['download_url'], dst)
    digest = sha256(dst)
    print(f"{m['id']:18s} {os.path.getsize(dst):>12d} bytes  sha256={digest}")
    if m.get('sha256') and m['sha256'] != digest:
        raise SystemExit(f"CHECKSUM MISMATCH for {m['id']}: expected {m['sha256']}, got {digest}")
PY
