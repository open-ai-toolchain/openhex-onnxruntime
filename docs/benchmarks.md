# Benchmark Policy (v0.1)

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
