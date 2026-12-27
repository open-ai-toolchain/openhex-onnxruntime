# llama.cpp HTP 复用 —— 移植说明与结论（v0.2）

## 结论（重要）
llama.cpp 的 `ggml-hexagon/htp` 是**双端系统**：
- **DSP 端**：内核（`op_*` 入口，如 `op_conv_2d`/`op_binary`/`op_fill`）
- **主机端**：`htp-kparams.cpp`（295 KB）+ `htp-lower.cpp` + `htp-repack.cpp` 负责
  - 计算每个 op 的 `kernel_params`（tiling / VTCM 布局 / 分块 / 线程数）
  - 权重重排/打包/降精度

DSP 内核几乎都依赖：
- `htp_ops_context`（`src[]`/`dst`/`op_params`/`kernel_params`）
- `htp_context`（`vtcm_base`、`dma[]`、`hvx_queue`、`hmx_queue`、`ddr_spad`、`mdev`、多线程）
- 主机预先算好的 `kernel_params` 与重排后的权重

**因此直接复用 DSP 内核 = 必须同时复用/重写主机端的参数生成与权重打包**，这和 ORT 自己的
`GraphViewer`/`Compile`/`Plan` 大量重复，且工作量为“多日”级别，不适合 v0.2 一夜完成。

## 采用的策略（低风险）
不移植 llama 的 op+参数两端系统，而是：
1. 把 vendored 的 `hvx-*.h`、`hmx-utils.h`、`hmx-w8a8-utils.h` 当作**可复用的 HVX/HMX intrinsics 库**；
2. 在我们自己的 `htp/main.c`（拆分为 `htp/kernels/*.c`）里，用这些 intrinsics **重写/加速我们自己的内核**，
   保持现有的 descriptor / rpcmem arena / 单 FastRPC 模型不变；
3. 主机端 plan 与权重打包逻辑继续由 `src/openhex_ep/htp/ort_htp_plan.cc` 承担（只借鉴 llama 的
   repack 思路与量化约定，不搬运 `htp-kparams.cpp`）。

这样能拿到手写 HVX/HMX 的提速，又不引入 llama 的 graph 调度/多线程/参数生成复杂度。

## vendored 文件来源
- 目录：`htp/llama/`
- 来源：`ggml-org/llama.cpp` `ggml/src/ggml-hexagon/htp/` + `ggml/src/ggml-common.h`
- 许可：MIT（`htp/llama/NOTICE` 已声明）
- 82 个文件：HVX/HMX 工具头、runtime 头、内核源码（作为**参考实现**保留，不直接编译进最终 lib）

## op 入口 → 主机参数依赖（决定“能否直接复用”）
| llama 入口 | 我们的 ONNX op | 直接复用可行性 |
|---|---|---|
| `op_conv_2d` / `op_conv_2d_dw` | Conv / depthwise Conv | 低（需 `htp_conv2d_kernel_params` + VTCM/DMA/HMX queue + 权重重排） |
| `op_mul_mat`（`matmul-hmx-f16` / `-w8a8`） | Gemm / MatMul | 低（需 mm 参数 + 打包） |
| `op_binary` / `op_unary` | Add/Sub/Mul/Div / Relu/Clip/Sigmoid/Tanh | 中（需 VTCM staging + kernel_params） |
| `op_pool_2d` | MaxPool / AveragePool | 中（需参数） |
| `op_softmax` / `op_cpy` / `op_concat` / `op_pad` / `op_fill` | 对应 op | 中（需参数） |

> 结论：**算法/intrinsics 可复用，但 op 入口绑定主机参数生成，不能整文件直连。**
> 因此 v0.2 用“拿 intrinsics + 自写内核”的方式落地。

## 后续 TODO（修正后）
- [ ] P0-3：`htp/kernels/` 拆分 `main.c`，用 `hvx-utils.h` 重写 elementwise/pool（HVX FP32）
- [ ] P0-4：用 `hvx-utils.h`/`hvx-mm-kernels-float` 的思路自写 FP32 HVX Gemm
- [ ] P0-5：FP16 Conv/Gemm（自写，参考 `hmx-utils.h`/`hmx-mm-f16-kernels.h` 的 tile 布局）
- [ ] P1：INT8 W8A8 + INT4 packed 权重（参考 `hmx-w8a8-utils.h` 的 pack/unpack）
- [ ] P2：cache/RPC/epilogue 融合 + profiling + device_v02 报告
