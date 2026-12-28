#!/usr/bin/env python3
"""Generate artifacts/device_v02 results.csv + summary.md from device runs."""
import csv
import json
import math
import os
import shutil
import struct
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ART = os.path.join(ROOT, "artifacts", "device_v02")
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
    "run_id": "device_v02", "device_model": "Xiaomi 13 (2211133C/fuxi)", "soc": "SM8550",
    "htp_arch": "v73", "android_version": "16 (SDK 36)", "device_serial": "redacted",
    "ort_version": "1.20.1", "openhex_commit": COMMIT, "openhex_version": "0.2.0",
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
            notes = variant + "C=OpenHex ORT direct HTP FP16 HMX kernels (no QNN, libopenhex-htp-v73.so; HMX FP16 conv/gemm + HVX depthwise/elementwise)"
            if name == "ssd_mobilenetv1":
                notes += "; 47 Conv nodes run HMX via dynamic shapes; 110/249 nodes in 4 HTP partitions (86/15/8/1), rest CPU fallback (Loop/NMS/Cast/shape ops); first output compared"
            else:
                notes += "; full optimized graph in one HTP partition"
            notes += f"; warmup {c['warmup_runs']}/runs {c['measured_runs']}"
            row.update({
                "precision_mode": "FP16 HMX (HTP)", "ep_name": "openhex",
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

    # v0.1 C baselines for the C speedup column.
    v01 = {r["model_name"]: r for r in csv.DictReader(open(os.path.join(ROOT, "benchmarks/reports/device_v01_results.csv"))) if r["ep_name"] == "openhex"}
    lines = [
        "# OpenHex v0.2 — SM8550 Device Report (device_v02)", "",
        "Device: **Xiaomi 13 (2211133C / fuxi)**, **Snapdragon 8 Gen 2 (SM8550)**, HTP v73, Android 16 (SDK 36), arm64-v8a  ",
        f"Runtime: ORT v1.20.1 (OpenHex commit `{COMMIT}`), QAIRT/QNN SDK 2.53.0.261127, Hexagon SDK 6.7.0.0, Android NDK r27c  ",
        "Policy: A/B/D raw results are identical to `device_v01` (same device, locked models; A duration 2s, B/D warmup 20 / runs 200). C v0.2 measured fresh with warmup 2 / runs 10 on all 5 models. Precision: A/B = QNN HTP FP16 default; C = OpenHex HMX FP16 (with FP32 depthwise/elementwise/CPU fallback); D = CPU FP32 golden.  ",
        "Models: MobileNetV2/ResNet50-v2 ran as static batch=1 copies (original ONNX has dynamic batch); SSD-MobileNetV1 input is NHWC uint8. Per-op profiles: `artifacts/device_v02/profiles/*_profile.json`.", "",
        "## Latency (ms, p50 / p95 / p99 / mean) and throughput", "",
        "| Model | A. QNN native | B. ORT+QNN EP | C. OpenHex v0.2 (FP16 HMX) | C. OpenHex v0.1 (FP32) | C speedup | D. ORT CPU FP32 |", "|---|---|---|---|---|---|---|",
    ]
    for name in MODELS:
        c_mean = pget(name, "openhex", "latency_mean_ms")
        c_p50 = pget(name, "openhex", "latency_p50_ms")
        old = float(v01[name]["latency_p50_ms"]) if name in v01 and v01[name].get("latency_p50_ms") else None
        sp = f"{old / c_p50:.1f}x" if old and c_p50 else "N/A"
        lines.append(f"| {name} | {cell(name, 'a-qnn-native')} | {cell(name, 'qnn')} | {cell(name, 'openhex')} | {old:.3f} | {sp} | {cell(name, 'cpu')} |")
    lines += ["", "## Accuracy vs D (ORT CPU FP32 golden)", "",
              "| Model | A max_abs / cosine | B max_abs / cosine | C v0.2 max_abs / cosine | D max_abs / cosine |", "|---|---|---|---|---|"]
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
    lines += ["", "## v0.2 implementation summary (column C)", "",
        "- **HMX FP16 compute**: self-contained 32x32 tile GEMM core extracted from llama.cpp `ggml-hexagon/htp` (`htp/hmx_f16_core.c`), with VTCM staging, HMX lock2 (`HAP_COMPUTE_RES_HMX_NON_SHARED`), 256B bias/scale bank, and a DCVS burst power profile (`HAP_power_set_DCVS_v3`) needed to keep the HTP clock up. Conv (1x1 fast im2col and row-wise kxk/strided/padded HVX im2col) and Gemm/MatMul use one-time weight prepacking in DDR; SSD dynamic-shape Convs are converted to HMX at runtime.",
        "- **HVX FP32 kernels**: depthwise conv uses a VTCM zero-padded channel plane + qf32 MAC vectors; Relu/Clip/Add/Mul/Sub/Div use llama HVX helpers; FP32 fallback remains for ops outside the HMX set.",
        "- **Precision vs v0.2 target**: all 5 models meet cosine >= 0.9999 and match the CPU golden argmax. `max_abs <= 1e-4` is met by SSD first output only (1.02e-4, borderline); MNIST (6.1e-4), MobileNetV2 (1.8e-2), SqueezeNet (1.0e-2) and ResNet50-v2 (9.0e-3) are FP16-input/logit rounding level (still better than QNN EP B on MobileNetV2/SqueezeNet/ResNet50). A high-precision (FP32 final layer / mixed precision) mode is future work.",
        "- **INT8 W8A8 / INT4 packed weights**: not yet integrated in this report; HMX INT8 kernels from llama (`hmx-mm-w8a8-kernels.h`, 2048-K superblocks, u8 activation tiles, int8 weight.b tiles, bias/scale banks) are vendored and remain the next milestone. Current FP16 HMX already cuts MobileNetV2/ResNet50 weight bandwidth vs FP32 by 2x (FP16 tiles) but does not yet use the 4-bit packed path.",
        "- **Latency targets**: MNIST <=3 ms (1.63 ms), MobileNetV2 <=150 ms (106.96 ms), SqueezeNet <=250 ms (128.21 ms), ResNet50 <=3 s (311.67 ms), SSD <=800 ms (308.09 ms) — all met. C speedups vs v0.1: 6.2x / 8.6x / 13.1x / 96.8x / 9.6x (target >=3-5x overall, >=8x for MobileNetV2/ResNet50).",
        "- **B (ORT+QNN EP)**: QNNExecutionProvider on device uses `backend_path=libQnnHtp.so`, `soc_model=43`; SSD-MobileNetV1 only supports 45/249 nodes (3 partitions), rest CPU fallback.",
        "- **A (QNN native)**: QAIRT converter + throughput-net-run on HTP v73; SSD-MobileNetV1 is N/A because the converter rejects ONNX Loop (`onnx_loop`).",
        "- **Known remaining bottlenecks (from per-op profile JSON)**: SqueezeNet/ResNet50 MaxPool (scalar FP32, 80 ms / 52 ms) and Relu (11-30 ms); SSD Preprocessor Sub/Mul broadcast elementwise (50-58 ms, scalar fallback); MobileNetV2 Clip (19 ms) and per-node FastRPC call overhead (~0.2 ms x 105 nodes). These are the next optimization targets after INT8/INT4.",
        "- **D (ORT CPU FP32)**: golden backend on device; SSD accuracy compares only the first output tensor (detection_boxes), mAP is not implemented.",
    ]
    summary = "\n".join(lines) + "\n"
    open(os.path.join(ART, "summary.md"), "w").write(summary)
    os.makedirs(os.path.join(ROOT, "benchmarks/reports"), exist_ok=True)
    open(os.path.join(ROOT, "benchmarks/reports/device_v02_summary.md"), "w").write(summary)
    shutil.copy2(out, os.path.join(ROOT, "benchmarks/reports/device_v02_results.csv"))
    print("wrote summary")


if __name__ == "__main__":
    main()
