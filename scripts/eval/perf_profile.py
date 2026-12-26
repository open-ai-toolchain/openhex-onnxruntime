#!/usr/bin/env python3
"""Parse raw runner JSON files into a flat results.csv row set."""
import argparse
import csv
import glob
import json
import os

CSV_HEADER = open(
    os.path.join(os.path.dirname(__file__), "..", "..", "benchmarks", "report_templates", "results_template.csv")
).read().strip().split(",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--golden-backend", default="cpu")
    args = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.in_dir, "*.json"))):
        if os.path.basename(path).endswith("_env.json"):
            continue
        with open(path) as f:
            data = json.load(f)
        row = {k: "" for k in CSV_HEADER}
        row.update({
            "run_id": os.path.basename(args.out),
            "ep_name": data.get("ep", ""),
            "model_name": data.get("model", ""),
            "warmup_runs": data.get("warmup_runs", ""),
            "measured_runs": data.get("measured_runs", ""),
            "load_ms_first": data.get("load_ms", ""),
            "latency_p50_ms": data.get("latency_p50_ms", ""),
            "latency_p90_ms": data.get("latency_p90_ms", ""),
            "latency_p95_ms": data.get("latency_p95_ms", ""),
            "latency_p99_ms": data.get("latency_p99_ms", ""),
            "latency_mean_ms": data.get("latency_mean_ms", ""),
            "throughput_fps": data.get("throughput_fps", ""),
            "golden_backend": args.golden_backend,
            "raw_json_path": path,
        })
        rows.append(row)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
