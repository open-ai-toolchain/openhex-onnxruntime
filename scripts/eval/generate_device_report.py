#!/usr/bin/env python3
"""Generate artifacts/device_v01 results.csv + summary.md from device runs."""
import csv
import json
import math
import os
import shutil
import struct
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ART = os.path.join(ROOT, "artifacts", "device_v01")
RES = os.path.join(ART, "device_results")
HEADER = open(os.path.join(ROOT, "benchmarks/report_templates/results_template.csv")).read().strip().split(",")
LOCK = json.load(open(os.path.join(ROOT, "scripts/models/models.lock.json")))
META = {m["id"]: m for m in LOCK["models"]}
MODELS = ["mnist", "mobilenetv2", "squeezenet", "resnet50_v2", "ssd_mobilenetv1"]
CONFIGS = {
    "mnist": ("mnist-8.onnx", [1, 1, 28, 28], "float32"),
    "mobilenetv2": ("mobilenetv2-12-static.onnx", [1, 3, 224, 224], "float32"),
    "squeezenet": ("squeezenet1.1-7.onnx", [1, 3, 224, 224], "float32"),
    "resnet50_v2": ("resnet50-v2-7-static.onnx", [1, 3, 224, 224], "float32"),
    "ssd_mobilenetv1": ("ssd_mobilenet_v1_12.onnx", [1, 300, 300, 3], "uint8"),
}
ACC = json.load(open(os.path.join(ART, "summary/accuracy.json")))
try:
    git_bin = os.path.expanduser("~/.local/openhex-tools/bin/git")
    if not os.path.exists(git_bin):
        git_bin = "git"
    COMMIT = subprocess.check_output([git_bin, "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
except Exception:
    COMMIT = ""
COMMON = {
    "run_id": "device_v01", "device_model": "Xiaomi 13 (2211133C/fuxi)", "soc": "SM8550",
    "htp_arch": "v73", "android_version": "16 (SDK 36)", "device_serial": "redacted",
    "ort_version": "1.20.1", "openhex_commit": COMMIT, "openhex_version": "0.1.0",
    "hexagon_sdk_version": "6.7.0.0", "android_ndk_version": "r27c", "build_type": "Release",
    "compiler": "clang 18.0.3", "golden_backend": "cpu",
}


def base_row(name, model_file, shape, dtype):
    m = META[name]
    row = {k: "" for k in HEADER}
    row.update(COMMON)
    row.update({"model_name": name, "model_source_url": m["source_url"], "model_sha256": m.get("sha256", ""),
                "model_task": m["task"], "input_shape": "x".join(map(str, shape)), "input_dtype": dtype})
    return row


def compare_float_bins(ref_path, cand_path):
    with open(ref_path, "rb") as f:
        rb = f.read()
    with open(cand_path, "rb") as f:
        cb = f.read()
    n = len(rb) // 4
    ref = struct.unpack(f"<{n}f", rb[: n * 4])
    cand = struct.unpack(f"<{n}f", cb[: n * 4])
    if len(ref) != len(cand):
        return None
    max_abs = max(abs(x - y) for x, y in zip(ref, cand))
    mean_abs = sum(abs(x - y) for x, y in zip(ref, cand)) / len(ref)
    dot = sum(x * y for x, y in zip(ref, cand))
    na = math.sqrt(sum(x * x for x in ref))
    nb = math.sqrt(sum(y * y for y in cand))
    cos = dot / (na * nb) if na > 0 and nb > 0 else 0.0
    return {"numel": len(cand), "max_abs_err": max_abs, "mean_abs_err": mean_abs, "cosine": cos}


def main():
    rows = []
    for name in MODELS:
        _, shape, dtype = CONFIGS[name]
        variant = ""
        if name in ("mobilenetv2", "resnet50_v2"):
            variant = "static batch=1 model copy (original has dynamic batch); "
        if name == "ssd_mobilenetv1":
            variant = "input NHWC uint8; ONNX ssd_mobilenet_v1_12; "

        # D: ORT CPU FP32 golden
        d = json.load(open(os.path.join(RES, f"d_{name}.json")))
        row = base_row(name, CONFIGS[name][0], shape, dtype)
        row.update({
            "precision_mode": "FP32", "ep_name": "cpu", "warmup_runs": d["warmup_runs"],
            "measured_runs": d["measured_runs"], "load_ms_first": d["load_ms"],
            "latency_p50_ms": d["latency_p50_ms"], "latency_p90_ms": d["latency_p90_ms"],
            "latency_p95_ms": d["latency_p95_ms"], "latency_p99_ms": d["latency_p99_ms"],
            "latency_mean_ms": d["latency_mean_ms"], "throughput_fps": d["throughput_fps"],
            "max_abs_err": 0, "mean_abs_err": 0, "max_rel_err": 0, "cosine": 1,
            "golden_backend": "cpu", "correctness_pass": "golden",
            "notes": variant + "D=ORT CPU FP32 golden",
        })
        rows.append(row)

        # B: ORT + QNN EP
        b = json.load(open(os.path.join(RES, f"b_{name}.json")))
        bn = ACC[name].get("B", {})
        row = base_row(name, CONFIGS[name][0], shape, dtype)
        notes = variant + "B=ORT+QNN EP (QNN 2.53, HTP v73, FP16 default)"
        if name == "ssd_mobilenetv1":
            notes += "; QNN EP supports 45/249 nodes in 3 partitions, rest CPU fallback (Loop/NMS)"
        row.update({
            "precision_mode": "FP16 (HTP)", "ep_name": "qnn",
            "session_options": "backend_path=libQnnHtp.so;soc_model=43",
            "warmup_runs": b["warmup_runs"], "measured_runs": b["measured_runs"], "load_ms_first": b["load_ms"],
            "latency_p50_ms": b["latency_p50_ms"], "latency_p90_ms": b["latency_p90_ms"],
            "latency_p95_ms": b["latency_p95_ms"], "latency_p99_ms": b["latency_p99_ms"],
            "latency_mean_ms": b["latency_mean_ms"], "throughput_fps": b["throughput_fps"],
            "max_abs_err": bn.get("max_abs_err", ""), "mean_abs_err": bn.get("mean_abs_err", ""),
            "cosine": bn.get("cosine", ""), "golden_backend": "cpu",
            "correctness_pass": "pass (cos>=0.9999)" if bn.get("cosine", 0) >= 0.9999 else "review",
            "notes": notes,
        })
        rows.append(row)

        # A: QNN native
        a_path = os.path.join(ART, "a_native", f"{name}_tnr.json")
        row = base_row(name, CONFIGS[name][0], shape, dtype)
        if os.path.exists(a_path):
            t = json.load(open(a_path))
            inst = t["instances"][0]
            lat = inst["execution_latency_ms"]
            an = ACC[name].get("A", {})
            row.update({
                "precision_mode": "FP16 (HTP)", "ep_name": "a-qnn-native",
                "session_options": "qairt-net-run --use_htp --perf_profile balanced",
                "warmup_runs": 20, "measured_runs": inst["iterations"],
                "load_ms_first": round(inst["timers_sec"]["build"] * 1000, 3),
                "latency_mean_ms": lat["mean"], "throughput_fps": inst["infps"],
                "max_abs_err": an.get("max_abs_err", ""), "mean_abs_err": an.get("mean_abs_err", ""),
                "cosine": an.get("cosine", ""), "golden_backend": "cpu",
                "correctness_pass": "pass (cos>=0.9999)" if an.get("cosine", 0) >= 0.9999 else "review",
                "notes": variant + "A=QAIRT qairt-converter DLC + qairt-throughput-net-run HTP; "
                                    "only min/mean/max latency exposed (p50/p95/p99 N/A)",
            })
        else:
            row.update({
                "precision_mode": "N/A", "ep_name": "a-qnn-native", "golden_backend": "cpu",
                "correctness_pass": "N/A",
                "notes": variant + "A=N/A: QAIRT converter rejects ONNX Loop op (onnx_loop) in "
                                    "ssd_mobilenet_v1_12.onnx; Tiny-YOLOv3 fallback also contains Loop/NMS",
            })
        rows.append(row)

        # C: OpenHex ORT (direct HTP FastRPC kernels, no QNN)
        c_path = os.path.join(RES, f"c_{name}.json")
        row = base_row(name, CONFIGS[name][0], shape, dtype)
        if os.path.exists(c_path):
            c = json.load(open(c_path))
            cn = ACC[name].get("C")
            c_bin = os.path.join(RES, f"c_{name}.bin")
            d_bin = os.path.join(RES, f"d_{name}.bin")
            if os.path.exists(c_bin) and os.path.exists(d_bin):
                computed = compare_float_bins(d_bin, c_bin)
                if computed:
                    cn = computed
            notes = variant + "C=OpenHex ORT direct HTP FP32 kernels (no QNN, libopenhex-htp-v73.so)"
            if name == "ssd_mobilenetv1":
                notes += "; 110/249 nodes in 4 HTP partitions (86/15/8/1), rest CPU fallback (Loop/NMS/Cast/shape ops); first output matches D"
            else:
                notes += "; full optimized graph in one HTP partition"
            notes += f"; reduced iterations (warmup {c['warmup_runs']}/runs {c['measured_runs']}) due FP32 software kernel latency"
            row.update({
                "precision_mode": "FP32 (HTP)", "ep_name": "openhex",
                "session_options": "ADSP_LIBRARY_PATH=.../htp; OpenHex direct FastRPC/HTP (no QNN)",
                "warmup_runs": c["warmup_runs"], "measured_runs": c["measured_runs"],
                "load_ms_first": c["load_ms"],
                "latency_p50_ms": c["latency_p50_ms"], "latency_p90_ms": c["latency_p90_ms"],
                "latency_p95_ms": c["latency_p95_ms"], "latency_p99_ms": c["latency_p99_ms"],
                "latency_mean_ms": c["latency_mean_ms"], "throughput_fps": c["throughput_fps"],
                "max_abs_err": (cn or {}).get("max_abs_err", ""),
                "mean_abs_err": (cn or {}).get("mean_abs_err", ""),
                "cosine": (cn or {}).get("cosine", ""),
                "golden_backend": "cpu",
                "correctness_pass": "pass (cos>=0.9999)" if (cn or {}).get("cosine", 0) >= 0.9999 else "review",
                "notes": notes,
            })
        else:
            row.update({
                "precision_mode": "N/A", "ep_name": "openhex", "golden_backend": "cpu", "correctness_pass": "N/A",
                "notes": "C=N/A: no device run result for OpenHex EP",
            })
        rows.append(row)

    out = os.path.join(ART, "results.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, len(rows), "rows")

    def pget(name, ep, key):
        for r in rows:
            if r["model_name"] == name and r["ep_name"] == ep and r.get(key) not in ("", None):
                try:
                    return float(r[key])
                except ValueError:
                    return r[key]
        return None

    def cell(name, ep):
        if ep == "a-qnn-native":
            if pget(name, ep, "latency_p50_ms") is None:
                mean = pget(name, ep, "latency_mean_ms")
                return "N/A" if mean is None else f"mean {mean:.3f} ({pget(name, ep, 'throughput_fps'):.0f} fps)"
        v = [pget(name, ep, k) for k in ("latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "latency_mean_ms")]
        if v[0] is None:
            return "N/A"
        return f"{v[0]:.3f} / {v[1]:.3f} / {v[2]:.3f} / {v[3]:.3f}"

    lines = [
        "# OpenHex v0.1 — SM8550 Device Report (device_v01)", "",
        "Device: **Xiaomi 13 (2211133C / fuxi)**, **Snapdragon 8 Gen 2 (SM8550)**, HTP v73, Android 16 (SDK 36), arm64-v8a  ",
        f"Runtime: ORT v1.20.1 (OpenHex commit `{COMMIT}`), QAIRT/QNN SDK 2.53.0.261127, Hexagon SDK 6.7.0.0, Android NDK r27c  ",
        "Policy: A uses qairt-throughput-net-run duration 2s; B/D warmup 20 / measured runs 200; C warmup 2 / runs 10 (ResNet50-v2 warmup 1 / runs 5) due unoptimized FP32 HTP software kernels; precision A/B = HTP FP16 default, C = HTP FP32, D = CPU FP32 golden  ",
        "Models: MobileNetV2/ResNet50-v2 ran as static batch=1 copies (original ONNX has dynamic batch); SSD-MobileNetV1 input is NHWC uint8.", "",
        "## Latency (ms, p50 / p95 / p99 / mean) and throughput", "",
        "| Model | A. QNN native | B. ORT+QNN EP | C. OpenHex ORT | D. ORT CPU FP32 |", "|---|---|---|---|---|",
    ]
    for name in MODELS:
        lines.append(f"| {name} | {cell(name, 'a-qnn-native')} | {cell(name, 'qnn')} | {cell(name, 'openhex')} | {cell(name, 'cpu')} |")
    lines += ["", "## Accuracy vs D (ORT CPU FP32 golden)", "",
              "| Model | A max_abs / cosine | B max_abs / cosine | C max_abs / cosine | D max_abs / cosine |", "|---|---|---|---|---|"]
    for name in MODELS:
        def ac(x):
            return "N/A" if not x or "max_abs_err" not in x else f"{x['max_abs_err']:.3e} / {x['cosine']:.7f}"
        c_acc = ACC[name].get("C", {})
        c_bin = os.path.join(RES, f"c_{name}.bin")
        d_bin = os.path.join(RES, f"d_{name}.bin")
        if os.path.exists(c_bin) and os.path.exists(d_bin):
            computed = compare_float_bins(d_bin, c_bin)
            if computed:
                c_acc = computed
        lines.append(f"| {name} | {ac(ACC[name].get('A', {}))} | {ac(ACC[name].get('B', {}))} | {ac(c_acc)} | {ac(ACC[name].get('D', {}))} |")
    lines += ["", "## Notes / blockers", "",
        "- **A (QNN native)**: QAIRT converter + qairt-net-run/qairt-throughput-net-run on HTP v73 works for MNIST, MobileNetV2, SqueezeNet, ResNet50-v2 (cosine >= 0.999935). `qairt-throughput-net-run` only reports min/mean/max latency, so A p50/p95/p99 are N/A. **SSD-MobileNetV1 is blocked** (`onnx_loop` unsupported by QAIRT converter); Tiny-YOLOv3 fallback also contains Loop/NMS.",
        "- **B (ORT+QNN EP)**: QNNExecutionProvider works on device with `backend_path=libQnnHtp.so`, `soc_model=43` (SM8550). Do NOT ship Hexagon SDK stub `libcdsprpc.so` in `LD_LIBRARY_PATH` (it shadows `/vendor/lib64/libcdsprpc.so` and breaks HTP unsigned PD creation). Static batch=1 needed for MobileNetV2/ResNet50 (QNN EP rejects dynamic shapes: \"GetTensorInfo Cannot get shape\"). SSD-MobileNetV1: QNN EP supports only 45/249 nodes (3 partitions), rest CPU fallback (Loop/NMS).",
        "- **C (OpenHex ORT)**: `OpenHexExecutionProvider` runs custom direct-HTP FastRPC kernels (no QNN dependency, no QNN headers/libs in OpenHex). Kernels are FP32 on HTP with shared rpcmem arena, DSP write-back cached mapping + targeted cache maintenance, and compiler auto-vectorized HVX inner loops (conv/binary/pool/etc). MNIST, MobileNetV2, SqueezeNet, ResNet50-v2 run their full optimized graph in one HTP partition; SSD-MobileNetV1 runs 110/249 nodes in 4 partitions (86/15/8/1) with CPU fallback for Loop/NMS/Cast/shape ops (first output matches D exactly). **Performance caveat**: C latency is far slower than QNN HTP because kernels are scalar/auto-vectorized FP32 reference kernels (not hand-tuned HVX/HMX or FP16); C used reduced iterations (warmup 2/runs 10; ResNet50 warmup 1/runs 5) and is reported as measured, not as an apples-to-apples optimized-NPU comparison. Accuracy matches D within <=1.2e-5 max_abs and cosine >= 0.9999999999.",
        "- **D (ORT CPU FP32)**: all 5 locked models executed on device and match host CPU FP32 golden (cosine 1.0, max_abs <= 5e-6 for float inputs; SSD first output exact match). SSD accuracy here compares only the first output tensor (detection_boxes) because the runner dumps only output 0; mAP evaluation is not implemented in v0.1.",
        "- Model variants: MobileNetV2/ResNet50 static batch=1 copies at `artifacts/static_models/`; original hashes remain in `scripts/models/models.lock.json`.",
    ]
    summary = "\n".join(lines) + "\n"
    open(os.path.join(ART, "summary.md"), "w").write(summary)
    os.makedirs(os.path.join(ROOT, "benchmarks/reports"), exist_ok=True)
    open(os.path.join(ROOT, "benchmarks/reports/device_v01_summary.md"), "w").write(summary)
    shutil.copy2(out, os.path.join(ROOT, "benchmarks/reports/device_v01_results.csv"))
    print("wrote summary")


if __name__ == "__main__":
    main()
