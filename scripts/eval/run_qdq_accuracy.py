#!/usr/bin/env python3
"""Run 50-image real-image accuracy sweeps for locked 8-bit QDQ models on device.

Inputs are raw float32 tensors with model-specific preprocessing already applied:
  --std-bin  : MobileNetV2 + ResNet50 (NCHW RGB ImageNet mean/std)
  --bgr-bin  : SqueezeNet (NCHW BGR mean subtraction)
  --eff-bin  : EfficientNet-Lite4 (NHWC [-1,1])
  --labels   : .npy int labels, one per image
  --mnist-input : optional raw float32 [1,1,28,28] official MNIST test input for
                  C-vs-D max_abs/argmax check.

Sweeps use `openhex_bench --input-count 50 --runs 50 --dump-all-outputs`.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "mobilenetv2": ("mobilenetv2-12-qdq-static.onnx", "std"),
    "squeezenet": ("squeezenet1.0-13-qdq-static.onnx", "bgr"),
    "resnet50": ("resnet50-v1-12-qdq-static.onnx", "std"),
    "efficientnet": ("efficientnet-lite4-11-qdq-static.onnx", "eff"),
}
EP = {"B": "qnn", "C": "openhex", "D": "cpu"}


def adb_prefix(serial):
    return ["adb"] + (["-s", serial] if serial else [])


def run(cmd, timeout=600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"failed: {' '.join(cmd)}\n{r.stdout[-1000:]}\n{r.stderr[-1000:]}")
    return r.stdout


def shell_env(backend, root, extra=""):
    if backend == "B":
        return (
            f"cd {root}/ort-qnn && export LD_LIBRARY_PATH=$PWD/lib:$PWD/qnn/lib "
            f"ADSP_LIBRARY_PATH=\"$PWD/qnn/skel;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp\" "
            f"QNN_BACKEND_PATH=libQnnHtp.so QNN_SOC_MODEL=43 {extra}"
        )
    if backend == "C":
        return (
            f"cd {root}/ort-openhex && export LD_LIBRARY_PATH=$PWD/lib "
            f"ADSP_LIBRARY_PATH=\"$PWD/htp;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp\" "
            f"OPENHEX_QDQ_INT8=1 {extra}"
        )
    return f"cd {root}/ort-openhex && export LD_LIBRARY_PATH=$PWD/lib {extra}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all")
    ap.add_argument("--backends", default="B,C,D")
    ap.add_argument("--labels", default="/tmp/eval50_labels.npy")
    ap.add_argument("--std-bin", default="/tmp/eval50_X_std.bin")
    ap.add_argument("--bgr-bin", default="/tmp/eval50_X_bgr.bin")
    ap.add_argument("--eff-bin", default="/tmp/eval50_X_eff.bin")
    ap.add_argument("--mnist-input", default="")
    ap.add_argument("--device-root", default="/data/local/tmp/openhex")
    ap.add_argument("--serial", default="")
    ap.add_argument("--out-dir", default=str(ROOT / "artifacts/v04_accuracy"))
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    models = list(MODELS) if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    backends = [b.strip().upper() for b in args.backends.split(",") if b.strip()]
    labels = np.load(args.labels)
    bins = {"std": Path(args.std_bin), "bgr": Path(args.bgr_bin), "eff": Path(args.eff_bin)}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pushed = {}
    for key, p in bins.items():
        if p.is_file():
            dst = f"{args.device_root}/accuracy/{p.name}"
            run(adb_prefix(args.serial) + ["shell", f"mkdir -p {args.device_root}/accuracy"])
            run(adb_prefix(args.serial) + ["push", str(p), dst])
            pushed[key] = dst

    results = {"models": {}, "mnist": {}}
    for mk in models:
        mfile, bkey = MODELS[mk]
        if bkey not in pushed:
            print(f"[warn] missing input bin for {mk} ({bkey}), skipping", file=sys.stderr)
            continue
        results["models"][mk] = {}
        outs = {}
        for be in backends:
            runner = f"{args.device_root}/{'ort-qnn' if be == 'B' else 'ort-openhex'}/bin/openhex_bench"
            cmd = (
                f"{shell_env(be, args.device_root)} && {runner} "
                f"--model {args.device_root}/models/{mfile} --ep {EP[be]} "
                f"--input-file {pushed[bkey]} --input-count {len(labels)} --runs {len(labels)} "
                f"--dump-all-outputs /tmp/acc_{be}.bin >/dev/null 2>&1"
            )
            run(adb_prefix(args.serial) + ["shell", cmd], timeout=args.timeout)
            local = out_dir / f"{mk}_{be}.bin"
            run(adb_prefix(args.serial) + ["pull", f"/tmp/acc_{be}.bin", str(local)])
            outs[be] = np.fromfile(local, dtype=np.float32).reshape(len(labels), -1)
        if "D" not in outs:
            print(f"[warn] D backend missing for {mk}, only top1 computed", file=sys.stderr)
            ref = None
        else:
            ref = outs["D"]
        for be, arr in outs.items():
            top1 = int((arr.argmax(1) == labels).sum())
            row = {"top1": top1, "n": int(len(labels))}
            if ref is not None:
                row["agree_d"] = int((arr.argmax(1) == ref.argmax(1)).sum())
                cos = np.sum(arr * ref, axis=1) / (
                    np.linalg.norm(arr, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12
                )
                row["mean_cos_d"] = float(np.mean(cos))
            results["models"][mk][be] = row
            print(f"{mk} {be}: top1={top1}/{len(labels)} {row}", flush=True)

    if args.mnist_input:
        mp = Path(args.mnist_input)
        if mp.is_file():
            run(adb_prefix(args.serial) + ["push", str(mp), f"{args.device_root}/accuracy/{mp.name}"])
            out = {}
            for be in [b for b in backends if b in ("B", "C", "D")]:
                runner = f"{args.device_root}/{'ort-qnn' if be == 'B' else 'ort-openhex'}/bin/openhex_bench"
                cmd = (
                    f"{shell_env(be, args.device_root)} && {runner} "
                    f"--model {args.device_root}/models/mnist-12-qdq-static.onnx --ep {EP[be]} "
                    f"--input-file {args.device_root}/accuracy/{mp.name} --warmup 1 --runs 1 "
                    f"--dump-output /tmp/mnist_{be}.bin >/dev/null 2>&1"
                )
                run(adb_prefix(args.serial) + ["shell", cmd], timeout=args.timeout)
                local = out_dir / f"mnist_{be}.bin"
                run(adb_prefix(args.serial) + ["pull", f"/tmp/mnist_{be}.bin", str(local)])
                out[be] = np.fromfile(local, dtype=np.float32)
            if "D" in out:
                for be, arr in out.items():
                    results["mnist"][be] = {
                        "max_abs_vs_d": float(np.max(np.abs(arr - out["D"]))),
                        "argmax": int(arr.argmax()),
                        "d_argmax": int(out["D"].argmax()),
                    }
                    print(f"mnist {be}: {results['mnist'][be]}", flush=True)

    (out_dir / "accuracy.json").write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_dir}/accuracy.json")


if __name__ == "__main__":
    main()
