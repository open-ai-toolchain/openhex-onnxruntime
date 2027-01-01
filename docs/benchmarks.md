# Benchmark Policy (v0.1 origin; v0.3 INT8/QDQ update)

> **v0.3 INT8/QDQ benchmark policy:** the five locked models are official 8-bit QDQ ONNX
> files (INT8 weights + UINT8 activations). A = `qairt-throughput-net-run --backend htp
> --perf_profile balanced --duration_sec 2 --warmup 1` (min/mean/max only, no p50).
> B/C/D = `openhex_bench` warmup 10 / runs 50 × 3 independent processes, median p50 with
> per-rep ranges; B = ORT+QNN EP, C = OpenHex v0.3 (`OPENHEX_QDQ_INT8=1`, direct HTP, no
> QNN), D = ORT CPU EP. Latency input is the same deterministic synthetic float32 tensor
> for all four; accuracy uses 50 real ImageNet images with model-specific preprocessing
> and MNIST official test input. Reports:
> `benchmarks/reports/device_v03_summary.md`, `device_v03_results.csv`, and
> `docs/v0.3_int8_report.md`. The v0.1/v0.2 FP32/FP16 policy below is historical.

## Locked comparison matrix (4 columns)
- **A. QNN native**: QNN SDK direct run (model converted to QNN container); optional if conversion unavailable (must be marked N/A with reason).
- **B. ONNX Runtime + QNN EP**: main ORT-to-ORT baseline.
- **C. OpenHex ONNX Runtime**: complete ORT package with `OpenHexExecutionProvider` (direct Hexagon NPU SDK, no QNN).
- **D. ONNX Runtime + CPU EP (FP32)**: **golden** for correctness and performance baseline.

## Measurement
- B/D: warmup 20, measured runs 200; A: `qairt-throughput-net-run` duration 2 s (min/mean/max only)
- C: warmup 2, measured runs 10 (ResNet50-v2 warmup 1, runs 5) due to unoptimized FP32 HTP software kernels; recorded per row and in report policy
- p50/p90/p95/p99, mean, throughput, load/compile/init time, peak RSS/NPU memory
- Fixed power mode; record frequency/thermal notes
- Identical deterministic input and preprocessing across all backends (golden: CPU FP32)
- C precision is HTP FP32 (direct kernels); B/A are HTP FP16 default + QDQ where applicable; D is CPU FP32 golden
- C SSD-MobileNetV1 is partial HTP (110/249 nodes, 4 partitions) + CPU fallback for Loop/NMS/Cast/shape ops; accuracy compares first output (`detection_boxes`)

## Artifacts
- `artifacts/<run_id>/raw/*.json` - per model/backend raw timings
- `artifacts/<run_id>/results.csv` - machine-readable full table (template: `benchmarks/report_templates/results_template.csv`)
- `artifacts/<run_id>/summary.md` - A/B/C/D comparison table
