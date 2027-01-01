#!/usr/bin/env bash
# Download and sha256-verify the official ONNX Model Zoo 8-bit/QDQ files used by
# the v0.3 fixed-scale INT8 benchmark. Run prepare_qdq_models.py afterwards to
# derive the batch=1 static ONNX artifacts under artifacts/quant_models/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOCK="$ROOT/scripts/models/qdq_models.lock.json"
OUT="$ROOT/downloads/quant_models"
PREPARE=0
FORCE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --lock) LOCK="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --prepare) PREPARE=1; shift ;;
    --force) FORCE=1; shift ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done
mkdir -p "$OUT"

python3 - "$LOCK" "$OUT" "$FORCE" <<'PY'
import sys, json, hashlib, os, urllib.request

lock_path, out, force = sys.argv[1], sys.argv[2], sys.argv[3] == "1"

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

with open(lock_path) as f:
    spec = json.load(f)

for m in spec["models"]:
    expected = m["sha256"]
    dst = os.path.join(out, m["filename"])
    if force and os.path.exists(dst):
        os.remove(dst)
    if not os.path.exists(dst):
        print(f"Downloading {m['id']}: {m['download_url']}")
        tmp = dst + ".part"
        urllib.request.urlretrieve(m["download_url"], tmp)
        os.replace(tmp, dst)
    digest = sha256(dst)
    size = os.path.getsize(dst)
    print(f"{m['id']:26s} {size:>10d} bytes  sha256={digest}")
    if digest != expected:
        raise SystemExit(
            f"CHECKSUM MISMATCH for {m['id']}: expected {expected}, got {digest}"
        )
    if m.get("size_bytes") and size != m["size_bytes"]:
        raise SystemExit(
            f"SIZE MISMATCH for {m['id']}: expected {m['size_bytes']}, got {size}"
        )
print("All QDQ source models verified.")
PY

if [[ "$PREPARE" == "1" ]]; then
  python3 "$ROOT/quant/model_prep/prepare_qdq_models.py" \
    --input-dir "$OUT" --out-dir "$ROOT/artifacts/quant_models"
fi
