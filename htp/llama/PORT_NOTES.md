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

## 实测结论（device_v01 复测，2026-12-27）
- **P0-3 elementwise HVX 生效**：用 `hvx_add/sub/mul/div_f32` + `hvx_max_scalar_f32`/`hvx_clamp_scalar_f32`
  重写 Add/Mul/Relu/Clip 后：
  - MobileNetV2：924ms → **824ms**（约 -11%），精度不变（max_abs 1.05e-5，argmax 一致）
  - MNIST：基本不变（conv 主导，elementwise 占比小），精度不变
- **手写 HVX 1x1 pointwise conv 无收益**：自写 OC_B=8 分块 micro-kernel（`Q6_Vqf32_vmpy_VsfVsf` +
  `Q6_Vqf32_vadd_Vqf32Vqf32` 累加），正确性可达成（max_abs 8.3e-6），但延迟反而从 824ms 升到 ~1030ms
  （编译器对简单的 per-oc 空间向量化循环已经优化得很好）。**结论：pointwise conv 的瓶颈在矩阵引擎，
  不是 HVX 向量 FMA；需要 HMX 才能进一步提速。** 该 micro-kernel 已回滚。

## 修正后的关键结论
- 单纯手写 HVX 对 1x1 conv 无收益；**真正的提速必须走 HMX**（`conv2d-ops.c` 的 HMX_WINDOW/HMX_TILED 或
  `matmul-hmx-f16.h`/`matmul-hmx-w8a8.c`），而这需要移植“运行时子集”：VTCM staging + hmx_queue + 权重重排。
- FP32 HVX 路径已被编译器吃满；后续 P0-5/P1 的重心是 **HMX Conv/Gemm + INT8/W4A8**，而不是继续手写 HVX。

## A1 完成（2026-12-27）
- 新增 `htp/hmx_f16_core.c`：从 llama `hmx-mm-f16-kernels.h` 抽出**自包含**的
  HMX FP16 32x32 tile GEMM 核心 + 权重重排，只依赖 `hvx-utils.h`/`hmx-utils.h`/`hex-fastdiv.h`
  （不含 hmx-queue/htp-ctx/线程），已编译进 `libopenhex-htp-v73.so`。
  - `openhex_hmx_pack_f32_weight_to_fp16_tiles`：fp32 [N][K] → fp16 HMX tile（verbatim 移植 llama 的
    `quantize_f32_weight_to_fp16_tiles_task`，布局与 llama 一致）
  - `openhex_hmx_gemm_fp16`：`mxmem/mxclracc.hf` 内联汇编的 HMX 矩阵乘核心
  - `openhex_hmx_init_scales`：bias/scale 256 字节区
- **约束**：N、K 必须是 32 的倍数，指针 128 字节对齐；tile = 32x32 fp16 = 2048 字节；
  `n_col_tiles=N/32`、`n_dot_tiles=K/32`、`n_row_tiles=M/32`。
- 下一步验证：加一个 FastRPC 测试入口，在设备上跑小矩阵 GEMM，比对主机 golden（数值验证 A1+B4）。

## 后续 TODO（修正后）
- [x] P0-3：elementwise HVX（已完成并验证，MobileNet -11%）
- [x] A1：HMX FP16 tile GEMM 核心 + 权重重排（已编译进库）
- [ ] B4：设备端小矩阵 GEMM 数值自测（比对主机 golden）
- [ ] P0-4：HMX 运行时子集 shim（htp-ctx/tensor/vtcm/hmx-queue 单线程化），接 `matmul-hmx-f16`
- [ ] P0-5：HMX Conv（`conv2d-ops.c`，DDR 直算单线程先跑通，再补 VTCM/DMA）
- [ ] P1：INT8 W8A8（`matmul-hmx-w8a8.c`）+ INT4 packed 权重（`hmx-w8a8-utils.h`）
- [ ] P2：cache/RPC/epilogue 融合 + profiling + device_v02 报告
