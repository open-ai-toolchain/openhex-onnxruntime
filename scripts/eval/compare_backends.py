#!/usr/bin/env python3
"""Generate 5-model A/B/C/D comparison summary from results.csv."""
import argparse
import csv
import os

EPS = [
    ("A. QNN native", "a-qnn-native"),
    ("B. ORT+QNN EP", "qnn"),
    ("C. OpenHex ORT", "openhex"),
    ("D. ORT CPU FP32", "cpu"),
]


def fmt(rows, ep, key):
    for r in rows:
        if r.get("ep_name") == ep and r.get(key):
            try:
                return f"{float(r[key]):.2f}"
            except ValueError:
                return r[key]
    return "N/A"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.inp) as f:
        rows = list(csv.DictReader(f))
    models = sorted({r.get("model_name", "") for r in rows if r.get("model_name")})

    lines = ["# OpenHex v0.1 Benchmark Summary", "", "A. QNN native | B. ORT+QNN EP | C. OpenHex ORT | D. ORT CPU FP32 (golden)", ""]
    lines += ["| Model | " + " | ".join(label for label, _ in EPS) + " |", "|---|---:|---:|---:|---:|"]
    for m in models:
        subset = [r for r in rows if r.get("model_name") == m]
        cells = [fmt(subset, ep, "latency_p50_ms") + "/" + fmt(subset, ep, "latency_p95_ms") for _, ep in EPS]
        lines.append(f"| {os.path.basename(m)} | " + " | ".join(cells) + " |")

    lines += ["", "## Accuracy / Notes", "", "See `results.csv` for max_abs_err, cosine, Top-1/mAP delta, memory and run metadata."]
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
