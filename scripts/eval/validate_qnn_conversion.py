#!/usr/bin/env python3
"""Host-side validation of QAIRT DLC conversions (column A preparation).

Runs `qairt-net-run --use_cpu` on deterministic inputs and compares outputs with
ONNX Runtime CPU FP32 golden. This validates the QNN conversion/runtime setup;
it is NOT SM8550 HTP performance data.
"""
import glob
import json
import os
import struct
import subprocess
import sys

import numpy as np
import onnxruntime as ort

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
QNN = os.environ.get("QNN_SDK_ROOT", os.path.expanduser("~/.local/openhex-tools/qairt/2.53.0.261127"))
DLC_DIR = os.path.join(ROOT, "artifacts", "qnn_models")
OUT_DIR = os.path.join(ROOT, "artifacts", "qnn_host_validation")
# QAIRT input_list uses space-separated paths; keep runtime files in a space-free dir.
HOST_WORK = "/tmp/opencode/openhex_qnn_host"

CASES = [
    ("mnist", "models/mnist/mnist-8.onnx", "Input3", [1, 1, 28, 28]),
    ("mobilenetv2", "models/mobilenetv2/mobilenetv2-12.onnx", "input", [1, 3, 224, 224]),
    ("squeezenet", "models/squeezenet/squeezenet1.1-7.onnx", "data", [1, 3, 224, 224]),
    ("resnet50_v2", "models/resnet50_v2/resnet50-v2-7.onnx", "data", [1, 3, 224, 224]),
]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    env = dict(os.environ, QAIRT_SDK_ROOT=QNN, QNN_SDK_ROOT=QNN,
               PATH=f"{QNN}/bin/x86_64-linux-clang:" + os.environ["PATH"],
               LD_LIBRARY_PATH=f"{QNN}/lib/x86_64-linux-clang:" + os.environ.get("LD_LIBRARY_PATH", ""),
               PYTHONPATH=f"{QNN}/lib/python:{QNN}/benchmarks/QNN:" + os.environ.get("PYTHONPATH", ""))
    rows = []
    for name, model_rel, input_name, shape in CASES:
        dlc = os.path.join(DLC_DIR, name + ".dlc")
        if not os.path.exists(dlc):
            rows.append({"model": name, "status": "MISSING_DLC"})
            continue
        n = int(np.prod(shape))
        data = np.array([((i * 1103515245 + 12345) & 0x7fffffff) / 2147483648.0 for i in range(n)],
                        dtype=np.float32)
        work = os.path.join(HOST_WORK, name)
        os.makedirs(work, exist_ok=True)
        os.makedirs(os.path.join(OUT_DIR, name), exist_ok=True)
        raw = os.path.join(work, "input0.raw")
        data.tofile(raw)
        with open(os.path.join(work, "input_list.txt"), "w") as f:
            f.write(raw + "\n")
        out_dir = os.path.join(work, "qnn_out")
        subprocess.run(["rm", "-rf", out_dir], check=True)
        proc = subprocess.run(
            ["qairt-net-run", "--input_dlc", dlc, "--use_cpu",
             "--input_list", os.path.join(work, "input_list.txt"), "--output_dir", out_dir],
            env=env, capture_output=True, text=True, timeout=900)
        (open(os.path.join(OUT_DIR, name, "qairt-net-run.log"), "w").write(proc.stdout + proc.stderr))
        if proc.returncode != 0:
            rows.append({"model": name, "status": "QNN_RUN_FAILED", "returncode": proc.returncode})
            continue
        outputs = sorted(glob.glob(os.path.join(out_dir, "Result_0", "*.raw")))
        if not outputs:
            rows.append({"model": name, "status": "NO_OUTPUT"})
            continue
        qnn = np.fromfile(outputs[0], dtype=np.float32)
        sess = ort.InferenceSession(os.path.join(ROOT, model_rel), providers=["CPUExecutionProvider"])
        golden = sess.run(None, {input_name: data.reshape(shape)})[0].reshape(-1)
        if qnn.size != golden.size:
            rows.append({"model": name, "status": "SIZE_MISMATCH", "qnn": int(qnn.size), "golden": int(golden.size)})
            continue
        max_abs = float(np.max(np.abs(golden - qnn)))
        mean_abs = float(np.mean(np.abs(golden - qnn)))
        denom = float(np.linalg.norm(golden) * np.linalg.norm(qnn))
        cos = float(np.dot(golden, qnn) / denom) if denom else 0.0
        rows.append({"model": name, "status": "OK", "qnn_backend": "qnn-cpu-host",
                     "qnn_output": os.path.relpath(outputs[0], ROOT), "numel": int(qnn.size),
                     "max_abs_err": max_abs, "mean_abs_err": mean_abs, "cosine": cos})
        print(f"{name:14s} OK  numel={qnn.size} max_abs={max_abs:.3e} cos={cos:.7f}")

    result = {"note": "Host x86_64 QNN CPU backend vs ORT CPU FP32 golden; conversion validation only, not SM8550 HTP perf.",
              "sd_mobilenetv1": "BLOCKED: QAIRT converter rejects ONNX Loop op (onnx_loop) in ssd_mobilenet_v1_12.onnx",
              "rows": rows}
    with open(os.path.join(OUT_DIR, "validation.json"), "w") as f:
        json.dump(result, f, indent=2)
    lines = ["# QNN SDK 2.53.0 conversion validation (host x86_64, CPU backend)", "",
             "| Model | Status | max_abs_err | cosine | Note |", "|---|---|---|---|---|"]
    for r in rows:
        if r.get("status") == "OK":
            lines.append(f"| {r['model']} | OK | {r['max_abs_err']:.3e} | {r['cosine']:.7f} | DLC ran with qairt-net-run --use_cpu |")
        else:
            lines.append(f"| {r['model']} | {r.get('status')} | | | |")
    lines.append("| ssd_mobilenetv1 | BLOCKED | | | ONNX Loop op (onnx_loop) unsupported by QAIRT converter; fallback Tiny-YOLOv3 also contains Loop/NMS (see report) |")
    open(os.path.join(OUT_DIR, "report.md"), "w").write("\n".join(lines) + "\n")
    print("wrote", os.path.join(OUT_DIR, "report.md"))


if __name__ == "__main__":
    sys.exit(main())
