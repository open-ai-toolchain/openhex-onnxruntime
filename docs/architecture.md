# OpenHex v0.1 Architecture

## 1. Goals and Non-Goals

### v0.1 goals
- Direct Hexagon NPU EP for ONNX Runtime (**no QNN dependency**).
- Run 5 locked models on SM8550 (HTP v73): MNIST, MobileNetV2, SqueezeNet, ResNet50-v2-7, SSD-MobileNetV1 (fallback Tiny-YOLOv3).
- Produce A/B/C/D comparison report:
  - A: QNN native (QNN SDK direct)
  - B: ONNX Runtime + QNN EP
  - C: OpenHex ONNX Runtime
  - D: ONNX Runtime + CPU EP (FP32, golden)

### v0.1 non-goals
- No production-grade coverage of all ONNX ops.
- No concurrent `llama.cpp + OpenHex` runtime preemption implementation.
- No QNN runtime/link/build dependency inside OpenHex.

## 2. Reference Boundaries (locked)

- **Main runtime reference**: `ggml-org/llama.cpp` `ggml/src/ggml-hexagon/` (focus `htp/`)
  - https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-hexagon
  - https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-hexagon/htp
- **ORT EP structure reference only**: `microsoft/onnxruntime` QNN EP directory layout/interface patterns
  - https://github.com/microsoft/onnxruntime/tree/main/onnxruntime/core/providers/qnn
  - **Policy**: do not copy QNN dependencies, headers, libs, or build flags.
- **Optional kernel/compiler reference**: `qualcomm/hexagon-mlir` (only when kernel/precompile gaps require it)

## 3. OpenHex Package Shape

OpenHex is delivered as a **complete ONNX Runtime package** with OpenHex EP built in.
This allows customers to use OpenHex ONNX Runtime independently.

Planned integration modes:
- **In-tree ORT build (primary for v0.1 package)**: add `onnxruntime/core/providers/openhex/` and build ORT with `-Donnxruntime_USE_OPENHEX=ON`.
- **Standalone dev build (this repo skeleton)**: build EP/library/runner against an existing ORT + Hexagon SDK for fast iteration.

## 4. Runtime Components (implemented in v0.1)

```
ORT Session
  -> OpenHexExecutionProvider (GetCapability / Compile / Run)
      -> Static planner (HtpGraphPlan) + dynamic template planner (HtpGraphTemplate)
      -> HtpSession (host FastRPC driver, src/openhex_ep/htp/htp_driver.cc)
          -> unsigned PD enable + DSP search path (cdsp domain 3)
          -> one shared rpcmem arena (binary layout: 4 KiB descriptor page + tensors)
          -> fastrpc_mmap + HAP_mmap (DSP write-back cached)
          -> descriptor RPC per node (openhex_htp_execute)
      -> libopenhex-htp-v73.so (DSP side, htp/main.c; scalar + compiler-auto-vectorized HVX FP32 kernels)
          -> Copy, Add/Sub/Mul/Div (NCHW + broadcast), Relu/Clip/Sigmoid/Tanh/Softmax,
             Conv2D (groups=1 + depthwise), MaxPool/AveragePool/GlobalAveragePool,
             MatMul/Gemm, BatchNormalization, Concat
  -> Unsupported nodes / subgraphs remain on ORT CPU EP
```

### Key responsibilities
- **GetCapability**: claim statically-shaped supported nodes, or dynamically-shaped nodes for ops whose shapes can be inferred at runtime; unsupported nodes fall back to CPU. OpenHex is registered as a CPU-memory-based EP in ORT (`ProviderIsCpuBased`) so no Memcpy nodes are inserted; the provider copies to/from the rpcmem arena.
- **Compile**: for static graphs build a self-contained per-partition plan (weights loaded once at first run); for dynamic graphs (e.g. SSD-MobileNetV1) build a shape-independent template and materialize the concrete plan on first `Run` from actual runtime input shapes.
- **Run**: copy runtime inputs into the arena, issue one FastRPC `execute` per node with a descriptor, copy graph outputs back to ORT CPU tensors.
- **Cache coherence**: DSP maps the arena write-back cached; descriptor and runtime-input ranges are invalidated before use; each node output range is cleaned after execution; initial weights get one full-arena sync. This keeps large weight sets cached on HTP while staying coherent with host uncached rpcmem writes/reads.
- **Profiling**: existing load/run timings are reported by the runner; per-op profiling hooks remain in `runtime/profiler.*`.

## 5. Memory & Layout

- One shared rpcmem arena per session; 64-byte aligned tensor blocks; weights/activations allocated once per partition.
- NCHW float32 tensors left-padded to 4D descriptors; generic fallback broadcast for binary elementwise ops.
- v0.1: correctness first; FP32 HTP kernels are scalar/auto-vectorized HVX (no hand-tuned HVX/HMX, no FP16/QDQ path), so column C is functional not performance-competitive with QNN HTP.

## 6. Future Design (Reserved, NOT implemented in v0.1)

### Target future scenario
`llama.cpp` (low-priority, large model) and OpenHex (high-priority, perception model, 10 FPS / 100 ms budget) share one NPU.

### Reserved design
- **Dual-process isolation**: process A = llama.cpp (LOW), process B = ORT+OpenHex (HIGH).
- **User-space NPU Arbiter (future component)**: Unix socket/shared-memory+futex; state: owner, priority, deadline, preempt_requested.
- **Separate FastRPC/HTP sessions** per priority to avoid queue head-of-line blocking.
- **Cooperative preemption (default future mode)**:
  - LOW work is sliced (layer/token/subgraph) and yields at slice boundaries when HIGH is pending.
  - HIGH path uses fixed shape, cached graph, preallocated buffers, low-latency submit.
  - Watchdog fallback: pause/flush/restart LOW worker (never corrupt HIGH).
- **Hardware preemption**: only if SDK/firmware exposes reliable support (capability probe).

### v0.1 hooks reserved now
- Session options (parsed/logged, default OFF): `priority`, `perf_profile`, `max_slice_ms`, `arbiter_endpoint`.
- Execution slice/checkpoint points around graph partitions and queue submit/wait.
- Metrics fields reserved: `queue_wait_ms`, `submit_to_start_ms`, `preempt_count`.

## 7. v0.1 Validation Policy

- Warmup 20 / runs 200; report p50/p90/p95/p99/mean/throughput/RSS/load/compile.
- Golden: ORT CPU FP32 (D). Compare A/B/C/D in one report.
- Fixed device power/perf mode and thermal notes.
- Per-step artifacts: binaries/scripts, CSV/MD report, logs, failure list.
