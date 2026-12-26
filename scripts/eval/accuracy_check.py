#!/usr/bin/env python3
"""Compare float32 output dumps against CPU FP32 golden."""
import argparse
import json
import math
import struct


def read_floats(path):
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 4
    return list(struct.unpack(f"<{n}f", data[: n * 4]))


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--out", required=False)
    args = ap.parse_args()

    ref, cand = read_floats(args.golden), read_floats(args.candidate)
    if len(ref) != len(cand):
        raise SystemExit(f"size mismatch: golden={len(ref)} candidate={len(cand)}")
    max_abs = max(abs(x - y) for x, y in zip(ref, cand))
    mean_abs = sum(abs(x - y) for x, y in zip(ref, cand)) / len(ref)
    max_rel = max(abs(x - y) / max(abs(x), 1e-8) for x, y in zip(ref, cand))
    cos = cosine(ref, cand)
    nan_count = sum(1 for v in cand if math.isnan(v))
    inf_count = sum(1 for v in cand if math.isinf(v))
    top1_match = 1.0 if (ref.index(max(ref)) == cand.index(max(cand))) else 0.0
    result = {
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "max_rel_err": max_rel,
        "cosine": cos,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "top1_match": top1_match,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
