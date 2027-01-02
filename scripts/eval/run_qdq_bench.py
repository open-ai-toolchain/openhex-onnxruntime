#!/usr/bin/env python3
"""Run the locked 5-model 8-bit QDQ A/B/C/D benchmark on an adb-connected device.

This consolidates the v0.3 measurement protocol so optimization milestones can be
compared consistently:
  A = QNN native qairt-throughput-net-run (mean/min/max only, no p50)
  B = ORT + QNNExecutionProvider (openhex_bench --ep qnn)
  C = OpenHex ONNX Runtime fixed-scale INT8 (OPENHEX_QDQ_INT8=1 --ep openhex)
  D = ORT CPU EP (openhex_bench --ep cpu)

Assumes device packages/models are deployed under --device-root (default
/data/local/tmp/openhex):
  ort-openhex/{lib,bin,htp}, ort-qnn/{lib,bin,qnn/{lib,skel}},
  models/*-static.onnx, and QAIRT DLCs on host for A.
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEVICE_ROOT_DEFAULT = "/data/local/tmp/openhex"
MODELS = {
    "mnist": {
        "file": "mnist-12-qdq-static.onnx",
        "a_key": "mnist_qdq",
        "shape": "1,1,28,28",
        "layout": "NCHW",
    },
    "mobilenetv2": {
        "file": "mobilenetv2-12-qdq-static.onnx",
        "a_key": "mobilenetv2_qdq",
        "shape": "1,3,224,224",
        "layout": "NCHW",
    },
    "squeezenet": {
        "file": "squeezenet1.0-13-qdq-static.onnx",
        "a_key": "squeezenet_qdq",
        "shape": "1,3,224,224",
        "layout": "NCHW",
    },
    "resnet50": {
        "file": "resnet50-v1-12-qdq-static.onnx",
        "a_key": "resnet50_qdq",
        "shape": "1,3,224,224",
        "layout": "NCHW",
    },
    "efficientnet": {
        "file": "efficientnet-lite4-11-qdq-static.onnx",
        "a_key": "efficientnet_qdq",
        "shape": "1,224,224,3",
        "layout": "NHWC",
    },
}


def adb_prefix(serial):
    return ["adb"] + (["-s", serial] if serial else [])


def run(cmd, timeout=300):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(
            f"command failed ({r.returncode}): {' '.join(cmd)}\n{r.stdout[-1000:]}\n{r.stderr[-1000:]}"
        )
    return r.stdout


def parse_json_output(text):
    a = text.find("{")
    b = text.rfind("}")
    if a < 0 or b < a:
        raise ValueError(f"no JSON in output: {text[-500:]}")
    return json.loads(text[a : b + 1])


def run_a(model_key, spec, args, out_dir):
    if args.dlc_dir is None:
        return None
    dlc = Path(args.dlc_dir) / f"{spec['a_key']}.dlc"
    if not dlc.is_file():
        print(f"[warn] missing DLC for A: {dlc}, skipping A for {model_key}", file=sys.stderr)
        return None
    a_dir = out_dir / "a"
    cmd = [
        str(ROOT / "scripts/eval/run_qnn_native.sh"),
        "--name", spec["a_key"],
        "--shape", spec["shape"],
        "--dlc", str(dlc),
        "--mode", "device",
        "--duration", str(args.a_duration),
        "--warmup", str(args.a_warmup),
        "--out-dir", str(a_dir),
    ]
    if args.serial:
        cmd += ["--serial", args.serial]
    run(cmd, timeout=args.timeout)
    jp = a_dir / f"{spec['a_key']}_a-qnn-native.json"
    data = json.loads(jp.read_text())
    return {
        "backend": "A",
        "protocol": f"qairt-throughput-net-run HTP balanced duration={args.a_duration}s warmup={args.a_warmup}",
        "warmup_runs": args.a_warmup,
        "measured_runs": data.get("measured_runs", ""),
        "reps": 1,
        "latency_p50_ms": None,
        "p50_range_min_ms": None,
        "p50_range_max_ms": None,
        "latency_p90_ms": None,
        "latency_p99_ms": None,
        "latency_mean_ms": data.get("latency_mean_ms"),
        "latency_min_ms": data.get("latency_min_ms"),
        "latency_max_ms": data.get("latency_max_ms"),
        "throughput_fps": data.get("throughput_fps"),
        "iterations": data.get("measured_runs", ""),
        "raw_reps": [data],
    }


def run_bcd(model_key, spec, backend, args, out_dir):
    env = ""
    runner = f"{args.device_root}/ort-openhex/bin/openhex_bench"
    if backend == "B":
        env = (
            f"export LD_LIBRARY_PATH=/data/local/tmp/openhex/ort-qnn/lib:"
            f"/data/local/tmp/openhex/ort-qnn/qnn/lib "
            f"ADSP_LIBRARY_PATH=\"/data/local/tmp/openhex/ort-qnn/qnn/skel;"
            f"/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp\" "
            f"QNN_BACKEND_PATH=libQnnHtp.so QNN_SOC_MODEL=43"
        )
        ep = "qnn"
        runner = f"{args.device_root}/ort-qnn/bin/openhex_bench"
    elif backend == "C":
        env = (
            f"export LD_LIBRARY_PATH={args.device_root}/ort-openhex/lib "
            f"ADSP_LIBRARY_PATH=\"{args.device_root}/ort-openhex/htp;"
            f"/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp\" "
            f"OPENHEX_QDQ_INT8=1"
        )
        ep = "openhex"
    else:
        env = f"export LD_LIBRARY_PATH={args.device_root}/ort-openhex/lib"
        ep = "cpu"
    model_path = f"{args.device_root}/models/{spec['file']}"
    reps = []
    for rep in range(args.reps):
        tmp = f"/tmp/openhex_bench_{backend}_{rep}.json"
        shell = (
            f"{env} && {runner} --model {model_path} --ep {ep} "
            f"--warmup {args.warmup} --runs {args.runs} --output-json {tmp}"
        )
        out = run(adb_prefix(args.serial) + ["shell", shell], timeout=args.timeout)
        j = parse_json_output(out)
        raw_dir = out_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        (raw_dir / f"{model_key}_{backend}_rep{rep}.json").write_text(json.dumps(j, indent=2))
        reps.append(j)
    p50s = [r["latency_p50_ms"] for r in reps]
    p90s = [r["latency_p90_ms"] for r in reps]
    p99s = [r["latency_p99_ms"] for r in reps]
    means = [r["latency_mean_ms"] for r in reps]
    return {
        "backend": backend,
        "protocol": f"openhex_bench warmup={args.warmup} runs={args.runs} x{args.reps} processes median p50",
        "warmup_runs": args.warmup,
        "measured_runs": args.runs,
        "reps": args.reps,
        "latency_p50_ms": statistics.median(p50s),
        "p50_range_min_ms": min(p50s),
        "p50_range_max_ms": max(p50s),
        "latency_p90_ms": statistics.median(p90s),
        "latency_p99_ms": statistics.median(p99s),
        "latency_mean_ms": statistics.median(means),
        "latency_min_ms": None,
        "latency_max_ms": None,
        "throughput_fps": 1000.0 / statistics.median(means),
        "iterations": args.runs,
        "raw_reps": reps,
    }


def fmt(v, nd=4):
    if v is None or v == "":
        return ""
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all", help="comma list of mnist,mobilenetv2,squeezenet,resnet50,efficientnet or all")
    ap.add_argument("--backends", default="A,B,C,D")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--a-duration", type=int, default=2)
    ap.add_argument("--a-warmup", type=int, default=1)
    ap.add_argument("--dlc-dir", default=str(ROOT / "artifacts/qnn_models_qdq"))
    ap.add_argument("--device-root", default=DEVICE_ROOT_DEFAULT)
    ap.add_argument("--serial", default="")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out-dir", default=str(ROOT / "artifacts/v04_bench"))
    args = ap.parse_args()

    model_keys = list(MODELS) if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    backends = [b.strip().upper() for b in args.backends.split(",") if b.strip()]
    for m in model_keys:
        if m not in MODELS:
            ap.error(f"unknown model {m}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for mk in model_keys:
        spec = MODELS[mk]
        results[mk] = {}
        for be in backends:
            print(f"[bench] {mk} {be} ...", flush=True)
            if be == "A":
                r = run_a(mk, spec, args, out_dir)
            elif be in ("B", "C", "D"):
                r = run_bcd(mk, spec, be, args, out_dir)
            else:
                ap.error(f"unknown backend {be}")
            if r is not None:
                results[mk][be] = r

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2))
    cols = [
        "model", "backend", "input_shape", "input_layout", "protocol", "warmup_runs",
        "measured_runs", "reps", "latency_p50_ms", "p50_range_min_ms", "p50_range_max_ms",
        "latency_p90_ms", "latency_p99_ms", "latency_mean_ms", "latency_min_ms",
        "latency_max_ms", "throughput_fps", "iterations",
    ]
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for mk, by_be in results.items():
            spec = MODELS[mk]
            for be, r in by_be.items():
                row = {c: "" for c in cols}
                row.update({k: r.get(k) for k in cols if k in r})
                row["model"] = mk
                row["backend"] = be
                row["input_shape"] = spec["shape"]
                row["input_layout"] = spec["layout"]
                w.writerow(row)

    lines = [
        "# QDQ A/B/C/D benchmark (generated by scripts/eval/run_qdq_bench.py)",
        "",
        f"Protocol: A duration={args.a_duration}s/warmup={args.a_warmup}; B/C/D warmup={args.warmup}/runs={args.runs} x {args.reps} processes (median p50).",
        "",
        "| Model | A mean (ms) | B p50 (ms) | C p50 (ms) | D p50 (ms) | C p50 range |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for mk in model_keys:
        by = results.get(mk, {})
        a = by.get("A", {})
        b = by.get("B", {})
        c = by.get("C", {})
        d = by.get("D", {})
        crange = ""
        if c.get("latency_p50_ms") is not None:
            crange = f"{fmt(c.get('p50_range_min_ms'))}-{fmt(c.get('p50_range_max_ms'))}"
        lines.append(
            f"| {mk} | {fmt(a.get('latency_mean_ms'), 3)} | {fmt(b.get('latency_p50_ms'), 3)} | "
            f"{fmt(c.get('latency_p50_ms'), 3)} | {fmt(d.get('latency_p50_ms'), 3)} | {crange} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {out_dir}/summary.json, results.csv, summary.md")


if __name__ == "__main__":
    main()
