#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOCK="$ROOT/scripts/models/models.lock.json"
MODELS_DIR="$ROOT/models"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --lock) LOCK="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done

python3 - "$LOCK" "$MODELS_DIR" <<'PY'
import sys, json, hashlib, os
lock_path, root = sys.argv[1], sys.argv[2]
with open(lock_path) as f:
    spec = json.load(f)
for m in spec['models']:
    p = os.path.join(root, m['id'], m['filename'])
    assert os.path.isfile(p), f"Missing model: {p}"
    with open(p, 'rb') as fp:
        head = fp.read(16)
    # ONNX protobuf ModelProto typically starts with ir_version field tag (0x08).
    assert len(head) >= 8 and head[0] == 0x08, f"Invalid ONNX protobuf header: {p}"
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    if m.get('sha256'):
        assert h == m['sha256'], f"Checksum mismatch: {p}"
    print(f"OK  {m['id']:18s} {os.path.getsize(p):>12d} bytes  sha256={h}")
PY
