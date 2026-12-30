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

## 设备实测：HMX 需要 VTCM（关键结论，2026-12-27）
- 写了 `tests/htp/test_hmx_gemm.c` 直接调 `openhex_htp_execute` 的 `HMX_PACK_W_F16` / `HMX_GEMM_F16`，
  用 DDR(rpcmem arena) 里的 tile 跑 32x32 GEMM。
- 结果：`pack_w/gemm` 都返回 **0x8000040D = AEE_EBADSTATE**，输出全 0。
  - 根因：`Q6_vscatter_*`（权重重排）和 HMX 的 `mxmem` 都要求 **VTCM** 内存，不能直接操作 DDR。
- 结论：**HMX 端到端必须先分配 VTCM（`HAP_compute_res_acquire`）+ HMX 加锁
  （本 SDK 6.7.0.0 用 `HAP_compute_res_hmx_lock3/unlock3`，和 llama 旧代码的 `hmx_param` 不同）**，
  并把 activation/weight tile 暂存到 VTCM 再算。
- 下一步：在 DSP `openhex_htp_start` 分配 VTCM + 锁 HMX，`HMX_GEMM_F16` 内部做 DDR→VTCM→DDR staging，
  重跑 `test_hmx_gemm` 验数值。

## 后续 TODO（修正后）
- [x] P0-3：elementwise HVX（已完成并验证，MobileNet -11%）
- [x] A1：HMX FP16 tile GEMM 核心 + 权重重排（已编译进库）
- [x] B4-1：设备端 GEMM 测试 harness + 发现「HMX 需 VTCM」
- [x] B4-2：DSP 分配 VTCM + HMX 锁 + DDR↔VTCM staging，GEMM 数值自测通过（4/4 PASS）

## B4-2 完成（2026-12-28）：HMX FP16 GEMM 在设备上数值通过
- **VTCM 分配**（ASLR 无关，本机 SM8550/v73）：
  - `HAP_compute_res_query_VTCM(0, &total, &tl, &avail, &al)` 拿 avail（8MB）；
  - `HAP_compute_res_attr_init` + `set_serialize(0)` + **`set_cache_mode(0)`（non-cached！）**
    + `set_vtcm_param_v2(avail, avail, avail)` + **`set_hmx_param(1)`**；
  - `HAP_compute_res_acquire(&attr, 1e6)` → ctx；`HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vp, &vs)`
    得到 VTCM 地址（本机 0xFC000000）。cached 模式下 acquire 后不可直接访问。
- **HMX 加锁**：v73 上 `HAP_compute_res_hmx_lock3` 返回 0x80000404 (NOT_SUPPORTED，无自主抢占)，
  必须用 **`HAP_compute_res_hmx_lock2(ctx, HAP_COMPUTE_RES_HMX_NON_SHARED)` / `unlock2`**。
- **功耗初始化**：在 `openhex_htp_start` 里先做（同 llama `main.c`）：
  `HAP_power_set_apptype(COMPUTE_CLIENT_CLASS)` → `HAP_power_set_HVX(power_up)` →
  `HAP_power_set_HMX(power_up)`；否则 HMX 指令不工作。
- **DSP staging**：`HMX_PACK_W_F16`、`HMX_PACK_ACT_F32`、`HMX_GEMM_F16` 均把输入拷贝进 VTCM
  （2048B 对齐），计算后拷回 DDR；`HAP_mmap` 映射为 writeback cached，必须靠 descriptor 的
  `ptr_flags`（HOST_IN → invalidate；OUT → flush；WEIGHT → 常驻）做 cache 维护，否则读到旧数据。
- **关键坑：v73 的 256B bias/scale 寄存器块布局**（`bias = mxmem2(addr)`，`cvt.hf/:after.hf` 使用）：
  - 不是「scale 向量 + bias 向量」两半；而是 **32 列 × 2 个 32-bit word**：
    前 128B 每个 word = `fp16 scale`（低 16 位）+ `fp16 bias`（高 16 位），即 **(scale, bias) 交错对**；
    后 128B 在 FP16 路径下须为 0。输出列 j = `scale_j * acc_j + bias_j`。
  - 之前 `openhex_hmx_init_identity_scales` 用 `Q6_Vh_vsplat_R(0x3c00)`（16-bit splat）导致每个
    32-bit word 为 (1.0, 1.0) → 结果恒定 `+1.0` 偏移；正确写法是
    **`hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00))`**（32-bit splat 0x00003c00）。
  - 探针还发现后 128B 字段在 FP16 路径会被解释为其它控制位（bit10 = 取反等），故必须清零。
- **设备测试**：`tests/htp/test_hmx_gemm.c` 覆盖 (M,N,K) = 32×32×32、64×64×64、32×96×1024、
  128×128×128，全部 `PASS`（max_abs 0.0012–0.0023，fp16 舍入级别）。
- 下一步：把 HMX FP16 GEMM 接入 host plan（权重 setup 时打包一次到 DDR，运行时打包 activation，
  GEMM 输出直接 fp32），先替换 MobileNetV2/MNIST 的大 Conv/Gemm。
- [ ] P0-4：HMX 运行时子集 shim（htp-ctx/tensor/vtcm/hmx-queue 单线程化），接 `matmul-hmx-f16`
- [ ] P0-5：HMX Conv（`conv2d-ops.c`，DDR 直算单线程先跑通，再补 VTCM/DMA）
- [ ] P1：INT8 W8A8（`matmul-hmx-w8a8.c`）+ INT4 packed 权重（`hmx-w8a8-utils.h`）
- [ ] P2：cache/RPC/epilogue 融合 + profiling + device_v02 报告

## M2 完成（2026-12-28）：HMX FP16 Conv/Gemm 接入 + HVX depthwise + 动态图 HMX
- **关键发现 1：HTP power/DCVS**。B4-2 加入 `HAP_power_set_apptype(COMPUTE_CLIENT_CLASS)` + HVX/HMX power_up 后，
  默认 DCVS 会把 HTP 降到低功耗档，导致连 FP32 scalar/HVX 节点都比 v0.1 慢 2–4x（NOP RPC 0.40→0.76 ms）。
  修复：与 llama.cpp BURST profile 一致，追加 `HAP_power_set_DCVS_v3`（`dcvs_enable=FALSE`、
  bus/core min/max/target=`HAP_DCVS_VCORNER_MAX`、`sleep_disable=TRUE`），再开 HVX/HMX。修复后 MNIST 8 节点 profile 总和恢复。
- **关键发现 2：DDR 向量 load 对齐**。`openhex_hmx_pack_f32_act_to_fp16_tiles` /
  `pack_f32_weight_to_fp16_tiles` exact 路径的 `hvx_vmem` 对齐 load 不能用于 64B 对齐而非 128B 对齐的
  initializer 地址（v73 aligned vmem 会按 128B 截断地址）；改为 `hvx_vmemu`。同时 host arena 张量对齐 64→256B
  （`kTensorAlign=256`，`Reserve` 对齐 256B），修复 MobileNetV2 精度（此前 cos 0.28）。
- **关键发现 3：VTCM 中 HMX tile buffer 必须 2KB 对齐**。`openhex_hmx_gemm_fp16` 的 act/weight/out tile
  基址须 2048B 对齐；row-wise conv 的 scratch 区按 2048B 向上对齐后修复小 K 通道错误。
- **FP16 HMX Conv（全尺寸）**：
  - 1x1 pointwise：`openhex_hmx_im2col_to_weight_tiles` fast path（NCHW 直接 HVX load→f16 交错成 B tiles），
    A=conv weights [Cout][K]（setup 时 PACK_ACT 一次，存 DDR），B=im2col [spatial][K]，输出 HMX tile 直接
    unpack 成 NCHW（行=Cout），支持非 32 倍数（padding）与 VTCM 分块。
  - kxk/strided/padded：row-wise HVX im2col。按输出行把输入行拷贝进 VTCM 零填充 scratch，每 128B B tile
    block 用 2 次 HVX load（stride1/stride2 用 `W_vdeal_VVR` 去交错）+ `hvx_vec_f32_to_f16_shuff` 生成；
    每输出行跑一次 HMX GEMM，再按行 unpack（支持任意 OH/OW、非对称 pad、stride2）。
  - 支持 bias（fp32 unpack 时按输出通道加）；Host 端为每个可加速 Conv 生成一次性 prepack 节点
    （`HMX_PACK_ACT_F32`），在 `HtpExecState::Init` 执行。
- **HVX FP32 depthwise**：每个通道在 VTCM 构建一次全平面零填充副本，按 32 输出列向量化 qf32 MAC；
  stride1/2、k3x3/5x5 数值与 FP32 参考一致（max_abs ≤ 4e-7）。
- **Gemm HMX**：ONNX Gemm（transB=1, alpha=beta=1, 2D weight initializer）走 `HMX_PACK_W_F16` prepack +
  `OPENHEX_HTP_OP_GEMM_HMX_F16`（支持 padded M/N/K、fp32 bias）。
- **动态形状图（SSD）也接 HMX**：`BuildPlanFromTemplate` 在运行时 shape 已知时把可加速 Conv 转成
  `CONV2D_HMX_F16` 并插入 prepack 节点（SSD 的 Conv 全为 claim-dyn）。
- **测试**：`tests/htp/test_hmx_ops.c` 覆盖 GEMM（含 1x1000x1280、K=1152 长 dot、K=27 padded）、
  1x1/k3x3/k5x5 Conv（stride1/2、pad、非对称/大 shape、64B 偏移）、depthwise 7 组，全部 PASS。
- **设备结果（Xiaomi 13 / SM8550 / HTP v73，C 列 OpenHex ORT，无 QNN）**：
  | 模型 | A QNN native mean | B QNN EP p50 | C v0.1 FP32 p50 | C v0.2 FP16-HMX p50 | C 加速比 vs v0.1 | D CPU p50 |
  |---|---|---|---|---|---|---|
  | MNIST | 2.626 ms | 0.904 ms | 10.081 ms | **1.508 ms** | 6.7x | 0.078 ms |
  | MobileNetV2 | 3.220 ms | 3.908 ms | 923.897 ms | **104.8 ms** | 8.8x | 22.048 ms |
  | SqueezeNet | 2.729 ms | 2.022 ms | 1680.408 ms | **132.4 ms** | 12.7x | 14.515 ms |
  | ResNet50-v2 | 5.622 ms | 12.155 ms | 30172.028 ms | **321.9 ms** | 93.7x | 160.515 ms |
  | SSD-MobileNetV1 | N/A | 70.863 ms | 2951.490 ms | **298.8 ms** | 9.9x | 67.662 ms |
  - MobileNetV2/SqueezeNet/MNIST: warmup2/runs10；ResNet50 warmup1/runs3；SSD warmup1/runs5（临时里程碑值，最终统一复测）。
  - 精度 vs ORT CPU FP32 golden（max_abs / cosine / argmax）：
    MNIST 6.13e-4 / 0.99999994 / 一致；MobileNetV2 1.80e-2 / 0.9999973 / 一致；
    SqueezeNet 1.03e-2 / 0.99999994 / 一致；ResNet50 9.04e-3 / 0.9999985 / 一致；
    SSD 输出0 1.02e-4 / 1.0（FP16 误差；v0.1 FP32 为 1.19e-7）。
  - 仍为 FP32 路径：depthwise 之后的 Clip/Add 等 elementwise（HVX f32）与 SSD 的 CPU fallback 子图（Loop/NMS/Cast/shape）。
- 下一步：W8A8 INT8（`hmx-mm-w8a8-kernels.h` / `hmx-w8a8-utils.h`）与 INT4 packed 权重（复用 INT8 计算、DDR 带宽减半）。


## M2 最终复测（device_v02，2026-12-28，统一 warmup2/runs10）
- MNIST p50 1.630 ms（v0.1 10.081，6.2x）；MobileNetV2 106.958 ms（923.897，8.6x）；SqueezeNet 128.208 ms（1680.408，13.1x）；ResNet50-v2 311.666 ms（30172.028，96.8x）；SSD-MobileNetV1 308.087 ms（2951.490，9.6x）。
- 精度 vs D：cosine 0.9999973–1.0，argmax 全部一致；max_abs MNIST 6.13e-4 / MobileNet 1.80e-2 / SqueezeNet 1.03e-2 / ResNet50 9.04e-3 / SSD 首输出 1.02e-4（FP16 舍入级别，1e-4 目标仅 SSD 接近）。
- 报告与产物：`benchmarks/reports/device_v02_summary.md`、`device_v02_results.csv`、`artifacts/device_v02/`（raw JSON/bins + `profiles/*_profile.json`）。
- 剩余瓶颈（profile）：SqueezeNet/ResNet50 MaxPool 标量 FP32（80/52 ms）、Relu（11–30 ms）、SSD Preprocessor Sub/Mul 广播标量（50–58 ms）、MobileNet Clip 19 ms；INT8 W8A8 / INT4 packed weights 未实现，为下一里程碑。

## M3（进行中，2026-12-28）：HMX INT8 W8A8 / INT4 packed 原型
- 新增 `htp/hmx_w8a8_core.c/.h`：直接复用 vendored llama.cpp `hmx-mm-w8a8-kernels.h` 的静态函数（`quantize_act_step_rows_f32_w8a8`、`core_dot_chunk_w8a8_sm`、`w8a8_sm_eval_tile_quad_ng_none`、`hmx_w8a8_emit_scales_and_bias`），并自写：
  - `openhex_w8a8_quantize_weight_b_f32`：fp32 [N][K] -> s8 weight.b tile + 每列每 superblock(2048K) scale + 512B bias/scale bank（weight.b 布局按 llama Q8_0 tiled 布局验证：128B 向量 p、字节 4*row+j = k 4p+j）。
  - `openhex_w8a8_quantize_rows_f32` / `openhex_w8a8_quantize_im2col_k32` / `openhex_w8a8_gemm_core` / `openhex_w8a8_decode_out`。
  - 交换操作数方向的 Conv：A=weights [Cout][K] 作为 u8 activation tiles（prepack），B=im2col [32 spatial][K] 作为 s8 weight.b tiles（运行时按输出行 32 列块量化），输出 [Cout][spatial] 直接 NCHW，无需转置。使用 u8=128+q（bias bank 自动减 128*sum_w）与 fp32 bias 行。
  - INT4 packed：`openhex_w8a8_pack_conv_w4_f32` 每行每 superblock 量化到 [-7,7]（scale=max/7），按 2 个 128B u8 tile 向量 -> 1 个 128B packed 向量（低/高 nibble，u8解码=120+n），`openhex_w8a8_expand_w4_tiles` 运行时用 HVX(`vand`/`vlsr`/字节加) 展开回 u8 activation tiles 再复用同一 HMX INT8 core。
  - 新 op：105 W8A8 GEMM 测试、106/107 W8A8 pack/conv、108/109 W4A8 pack/conv。Host 通过 `OPENHEX_HTP_CONV_PRECISION=w8a8|w4a8` 选择（**默认仍为 fp16**）。
- 设备测试（`tests/htp/test_w8a8.c`）：W8A8 GEMM 6 组（含 K=2304 双 superblock、1x1000x1280）全部 cos>=0.99996；W8A8 Conv 6 组（1x1/3x3/5x5/stride2/pad）全部 PASS（cos>=0.99998）；W4A8 Conv 4 组 PASS（cos 0.9928–0.9987）。**注意 256B 对齐**：packed tensor/输出 buffer 需 256B 对齐（测试中 4B 对齐布局会出错，host plan 张量已 256B 对齐）。
- 整模型实验（opt-in，非默认）：
  - MobileNetV2 W8A8 322ms / cos 0.99693 / argmax 一致；W4A8 318ms / cos 0.593。
  - SqueezeNet W8A8 350ms / cos 0.99975；W4A8 350ms / cos 0.833。
  - 结论：**尚未达到 v0.2 精度/延迟验收**。原因：(1) 运行时 im2col 量化仍为标量循环（每元素一次乘加+字节写），且按输出行 32 列做大量小 core_dot 调用（未配对/未合并列块），延迟比 FP16 HMX 慢 3x；(2) W8A8 单层精度足够但深层累积后 MobileNet cos 0.9969（HMX 16-bit 输出量化的右移 p 损失 + 每 superblock 权重 scale）；(3) INT4 每 2048K 才有一个 scale，动态范围不足，需改为 Q4_0 风格每 32/64K block scale 并在运行时 rescale 到 int8/u8 tiles（llama `rescale_q4_0_weight_superblock_impl` 思路），同时向量化量化并使用成对列块大 chunk。
- 下一步：向量化 im2col 量化（HVX 32x32 字节转置/批量列块）、把 W8A8 输出精度/scale 策略调到 cosine>=0.9999、W4 改为 block-scale packed + rescale；达标后再切默认并更新 device_v02 报告。

## M3b（2026-12-28）：W8/W4 向量化 + 1x1 成对 64 列块
- `openhex_w8a8_quantize_im2col_k32` 改为 HVX 向量量化：max 向量化；qf32 乘 inv + `hmx_qf32_to_i32_zp128`
  得 128+q，向量打包 4 个 k 字节为 32-bit word（无需标量转置），向量累加 sum/abs；新增
  `openhex_w8a8_quantize_im2col_k64` 处理成对 64 列块（paired weight.b [kt][2*1024]，scales/bias 按
  [ct][g] 布局），core_dot 走 paired 64-col 分支。
- 1x1 W8/W4 conv 改为按 flat spatial 64 列成对 chunk（`[Kpad][64]` k-major 暂存）；
  generic kxk 仍按输出行 32 列 chunk（量化已向量化）。host budget 同步。
- 设备测试 `test_w8a8`：原 GEMM/Conv/depthwise 用例 + 新增 Cout=96/144 大 shape 全部 PASS。
- 整模型（opt-in）新结果：
  - MobileNetV2：W8A8 109.5ms（原 322ms）/ cos 0.99673；W4A8 104.8ms（原 318ms）/ cos 0.599。
  - SqueezeNet：W8A8 136.5ms（原 350ms）/ cos 0.99976；W4A8 133.9ms（原 350ms）/ cos 0.833。
  - 默认 FP16-HMX 106.2ms / 128.2ms（未改）；W8/W4 延迟已接近/略优于 FP16，但精度仍不达标。
- 精度根因：W8 是激活/权重双边 8-bit 量化（每层 cos≈0.99999，MobileNet 深层累积 + 残差放大到 0.9967）；
  W4 目前仍是每 2048K 单一 scale，未实现 Q4_0 每 32K block scale + 运行时 rescale。下一步：混合精度
  （敏感层/首尾层保留 FP16）+ 校准，W4 改 block-scale packed + rescale；另见 `docs/hexagon_mlir_spike.md`。

## M4（2026-12-29）：延时优化（链式 RPC + HVX MaxPool / 广播 / BN / Sigmoid）
- DSP 新增 `OPENHEX_HTP_OP_EXEC_CHAIN=200`：host 把一个 partition 的 node descriptors 顺序写入 arena 保留区，
  一次 FastRPC 调用完成整图执行；`OPENHEX_HTP_PROFILE=1` 保留逐节点路径用于 profile。
- HVX FP32 MaxPool（VTCM `-FLT_MAX` padded plane，32 列向量 max，stride1/2，kernel<=5x5）。
- `op_binary` scalar broadcast / channel broadcast HVX 向量化；Sigmoid 用 `hvx_vec_sigmoid_f32`；
  BatchNormalization 按通道 HVX 向量化。
- 真机默认路径（FP16 HMX + 链式执行）warmup2/runs10，全部与 D golden 数值一致（max_abs/cos 与 M2 相同）：
  | 模型 | v0.1 C | v0.2 M2 | **v0.2 M4** | 相对 v0.1 |
  |---|---|---|---|---|
  | mnist | 10.081 ms | 1.630 | **0.396 ms** | 25.4x |
  | mobilenetv2 | 923.897 ms | 106.958 | **56.075 ms** | 16.5x |
  | squeezenet | 1680.408 ms | 128.208 | **29.153 ms** | 57.6x |
  | resnet50_v2 | 30172.028 ms | 311.666 | **176.239 ms** | 171.2x |
  | ssd_mobilenetv1 | 2951.490 ms | 308.087 | **114.876 ms** | 25.7x |

## M4b（2026-12-29）：HVX 128B 对齐向量拷贝替代 memcpy（权重/激活 staging、Copy、Concat）
- 新增 `hvx_copy_bytes`（128B 对齐 HVX 向量 load/store，非对齐回退 vmemu + 尾部 memcpy）；
  用于 FP16/W8 conv 权重 DDR→VTCM staging、Gemm、prepack 输出、Reshape/Copy、Concat。
- 真机结果（默认 FP16 + chain，warmup2/runs10，精度与 D golden 完全一致）：
  mnist **0.367 ms**、mobilenetv2 **52.95 ms**、squeezenet **22.19 ms**、
  resnet50_v2 **127.32 ms**、ssd_mobilenetv1 **99.47 ms**（相比 M4 分别 -7%/-5.5%/-24%/-28%/-14%）。
- 下一步：Conv 计算优化（rowwise 多行批处理减少 core_dot 调用、depthwise 3x3 特化、双缓冲权重），
  以及 Conv+Clip/Relu 融合减少 elementwise 读写；不再构建 Hexagon-MLIR，只借鉴其 tiling/double-buffer 思路。

## M5（2026-12-29）：Conv 计算优化（depthwise 3x3 特化 + rowwise FP16 conv 多行 batching）
- `op_depthwise_conv_hvx`：
  - 修正 plane row_stride 按 OWpad 留足 padding 尾部；k3x3 stride1 pad1 特化用对齐 3-vector load +
    `Q6_V_valign_VVR` 左右邻移位 + `dw_mpy_add3`（避免 9 次非对齐 VTCM load 和运行时循环）；
  - k3x3 stride2 pad2 路径特化 + 3-tap helper；其它 kernel 走通用路径。
  - MobileNetV2 52.95→**41.88 ms**（-21%），SSD 99.47→**90.44 ms**（-9%），精度不变。
- `op_conv2d_hmx_rowwise`：多个输出行打包进一次 HMX GEMM（按 VTCM 预算取 R<=16 行，
  B tiles 与输出 tiles 按 [row_local*n_col_row+ct] 子区间布局），新增 `openhex_hmx_unpack_tiles_f32_sub`
  按 column-tile 子区间 unpack；ResNet 3x3 大行数减少 core_dot 调用。
- 真机最终（默认 FP16 + chain，warmup2/runs10）：
  mnist **0.49 ms**、mobilenetv2 **41.88 ms**、squeezenet **22.48 ms**、
  resnet50_v2 **126.56 ms**、ssd_mobilenetv1 **90.44 ms**；max_abs/cos 与 D golden 保持一致。
- 下一步：Conv/BN 后接 Clip/Relu 的 epilogue 融合（省掉 MobileNet 17ms Clip / SSD 25ms Clip /
  ResNet 26ms Relu / 26ms BN 的读写），以及 1x1 pointwise conv 的权重预取/双缓冲。

## M6（2026-12-29）：激活 epilogue 融合（Conv/BN/Add + Clip/Relu）
- Plan 层 `FuseActivationEpilogues`：当 Relu/Clip 的输入仅被该节点消费且 producer 为
  HMX FP16 Conv/Gemm、W8/W4 Conv、BatchNorm、Add/Sub/Mul/Div 时，把 clamp 参数写入 producer
  descriptor（attrs[10]=1, fattr[2]=lo, fattr[3]=hi），删除 Clip/Relu 节点，并把其输出 tensor
  alias 到 producer 输出（`HtpGraphPlan::tensor_alias`，executor 布局跳过 alias 并在 offsets 中解析）。
- DSP：HMX FP16 unpack（1x1/rowwise/Gemm）、W8 decode、BatchNorm、binary（equal/scalar/channel）
  在输出写回前直接应用 min/max clamp；binary clamped 路径使用 128B 对齐 load/store。
- 设备验证（精度与 D golden 完全一致，argmax 一致）：
  - MobileNetV2 41.88→**38.49 ms**（35 Clip 全部融合）；SqueezeNet 22.48→**20.49 ms**（26 Relu 全融合）；
  - SSD 90.44→**84.56 ms**（22 Conv+Clip + 13 Add+Clip 融合，剩余 13 Add-Clip 因多消费者未融合）；
  - ResNet50 126.56→**128.63 ms**（93 节点，50 Relu 中 48 融合进 BN；性能在当前波动/BN clamp 开销内持平）；
  - MNIST 0.42 ms。
- 下一步：1×1 pointwise conv 权重复用/预取（VTCM 常驻缓存或 DMA 双缓冲）与剩余 ResNet 大 3x3/1x1 conv；
  之后刷新 device_v02 报告/profile JSON。

## M7（2026-12-29）：权重常驻缓存 + depthwise 激活融合 + BN epilogue 折叠 + rowwise 尾部向量化
- **VTCM 权重常驻缓存**（`wcache_acquire`）：HMX FP16 1x1 与 rowwise conv 的 prepacked 权重 tile
  首次从 DDR 拷入 VTCM 顶部向下分配的 2KB 对齐区域（预算 6MB），后续推理命中直接复用，
  不再重复拷贝；当新权重无法与当前缓存共存时整体清空回退到普通布局。
  MobileNetV2 权重 4.27MB、SqueezeNet 2.55MB 全部可常驻。
- **depthwise + Clip/Relu 融合**：`FuseActivationEpilogues` 加入 `CONV2D_F32`（depthwise HVX 路径）；
  `op_depthwise_conv_hvx` 在写回前应用 clamp，并对 BN 折叠（attrs[9]）按通道缩放权重/偏置。
  之前 MobileNet 17 个、SSD 13 个挂在 depthwise 后的 Clip 未融合（~7ms / ~9ms），现已消除。
- **BN 折叠到 producer epilogue**（`ort_htp_plan.cc` 预扫描，宿主侧由 BN 参数预计算 scale/shift）：
  - 单消费者：producer 直接写 BN 输出 tensor（attrs[9]=1），BN 节点删除；
    支持 Conv（HMX/W8/F32，ptr[4]=scale，ptr[2]=folded bias/shift）、binary Add/Sub/Mul/Div、
    MaxPool（HVX 与标量路径均支持，ptr[4]=scale, ptr[5]=shift）。
  - 双消费者（ResNet residual Add 输出还被 skip 连接使用）：保留原始 Add 输出并新增 BN epilogue
    输出（attrs[9]=2, ptr[6]=epilogue out），一次读入同时写原输出和 BN(+clamp) 输出；
    `epilogue_producer` 映射让 `FuseActivationEpilogues` 能把后续 Relu/Clip 继续融进该 epilogue，
    且 clamp 只作用于 epilogue 输出。ResNet 18 个 BN 中 17 个折叠（剩余输入 BN），节点 91→75。
- **rowwise 输入行拷贝尾部向量化**：输入宽度 W 非 32 倍数时（ResNet W=56/28/14 等）原标量尾部拷贝
  （每行最多 24 个标量 × Cin × OH）是主要瓶颈；改为 `hvx_vec_store_u(dst, rem*4, hvx_vmemu(src))`
  掩码向量写（仅最后 tensor 边界行回退标量），越界行用掩码零向量写。
  **ResNet50-v2 128.8 → 100.4 ms（-22%）**，精度不变。
- 真机（默认 FP16 + chain，warmup2/runs10）：mnist ~0.39–0.43ms、mobilenetv2 **37.26ms**、
  squeezenet **19.34ms**、resnet50_v2 **100.36ms**、ssd_mobilenetv1 **82.9–88.7ms**（手机热态有波动，
  比 M6 的 84.6ms 持平/略好）；所有模型 max_abs/cos 与 D golden 一致，argmax 一致。
- 踩坑记录：v73（__HVX_ARCH__ < 79）没有直接 Vsf 算术，`Q6_Vqf32_equals_Vsf` 与 `Q6_Vqf32_vmpy_Vqf32Vqf32`
  在 v73 上的行为与 qf32 期望不一致，尝试用 qf32 链式乘加会破坏精度且没有提速，已回退为
  `hvx_vec_mul_f32_f32` + `hvx_vec_add_f32_f32`。
- 下一步：1x1 stride1 im2col 最后 partial chunk（S 非 32 倍数）标量回退向量化；SSD 剩余 depthwise 优化；
  Conv 大 3x3（im2col 行复用/多输出行共享 scratch）；刷新 device_v02 报告。

## M8（2026-12-29）：im2col partial chunk 向量化 + unpack partial store 向量化 + 全局平均池化 HVX
- `openhex_hmx_im2col_to_weight_tiles` 1×1 快速路径最后一个不足 32 列的 spatial chunk 原为逐元素标量
  回退（S=28x28/14x14/7x7、SSD 150x150/75x75/... 等所有非 32 倍数空间尺寸都命中）；
  改为向量加载 + lane 掩码清零（仅最后一通道用 32 元素标量 tile），HMX 多算的无效列由 unpack n_valid 丢弃。
- `store_row_f32` 部分列写由标量循环改为 `hvx_vec_store_u` 掩码向量写，消除 unpack 每行末尾标量写。
- `op_global_avgpool` 与 `op_pool2d` 全局 AveragePool 特化改用 `hvx_reduce_sum_f32`。
- 真机（默认 FP16 + chain，warmup2/runs10）：
  mnist **0.368ms**、mobilenetv2 **30.96ms**、squeezenet **12.6–14.8ms**（avgpool 后 ~12.6ms）、
  resnet50_v2 **80.08ms**、ssd_mobilenetv1 **71.31ms**；所有精度与 D golden 一致（SqueezeNet avgpool
  求和顺序变化使 max_abs 1.0327e-2→1.0320e-2，cos 0.99999994 不变）。

## M9（2026-12-29）：depthwise / MaxPool 3x3 stride2 单次 vdeal 特化
- 发现 `Q6_W_vdeal_VVR(v1, v0, -4)` 的 pair 同时给出偶数序列 E=lo 与奇数序列 O=hi，
  一次 2×对齐 load + 1×vdeal 即可得到 stride2 所需全部采样；深度卷积 stride2 左抽头用
  `Q6_V_valign_VVR(O, prevO, 124)` 从上一 chunk 的奇数序列滑动得到，免去 3×dw_load（6 次 load + 3 vdeal）。
- `op_pool2d_max_hvx` 新增 3x3 stride2 pad0/pad1 特化：
  - pad0（SqueezeNet MaxPool）：E/O + `valign(row+64, E, 4)` 得到右邻 E[j+1]；
  - pad1（ResNet MaxPool）：同 depthwise 用 O/prevO 滑动得到左邻；
  - 仍保留 BN/clamp epilogue 与普通/标量 fallback。
- 真机（默认 FP16 + chain，warmup2/runs10，精度与 D golden 完全一致）：
  mnist 0.397ms、mobilenetv2 **28.676ms**、squeezenet **11.225ms**、
  resnet50_v2 **80.463ms**、ssd_mobilenetv1 **70.577ms**（SSD p50 热态仍有 ~70–90ms 波动）。

## M10（2026-12-30）：ILP 展开优化（BN epilogue / depthwise / MaxPool / HMX unpack / 1x1 im2col）
- **Binary + BN epilogue 融合（attrs[9]=1/2）**：从逐通道 `hvx_vmemu` 小循环改为**整张量对齐循环 +
  4×向量展开**（`pos+128<=S` 时一次处理 4 个 128B 向量，解码原始 Add 与 BN+clamp 输出）；
  跨通道边界一个向量用 `valign` 混合相邻两通道的 scale/shift 向量，尾部标量收尾。
  ResNet50-v2 Add+BN epilogue 瓶颈显著下降。
- **Depthwise 3x3 stride1**：2 个相邻输出 chunk（64 列）展开并共享滑窗向量（4 次 load 产生 2 个 chunk 的
  lv/cv/rv），减少 load/valign 并提升 ILP；尾部保留单 chunk 路径。
- **MaxPool 3x3 stride2 pad0/pad1**：2 个输出 chunk 展开，pad0 共享相邻 chunk 的 E/O 输入向量，
  pad1 共享 `vdeal` 序列；保留 BN/clamp epilogue。
- **HMX unpack（`openhex_hmx_unpack_tiles_f32_sub`）**：4 行一组展开（一次处理同一 tile 的两个 row-pair
  向量，4 路 qf32 转换/scale/bias/clamp/store 交错），tile 指针按 32 列递增，去掉每次乘加/除法；
  剩余 2 行/最后 tile 尾部仍走原 2-row 路径。
- **1x1 im2col 快速路径**：把 `full_m` 判断提到最外层；完整 32 通道的 kt 去掉边界判断，
  `p` 循环指针步进并对 4 展开；仅最后 partial chunk / 尾 kt 走原有掩码/标量路径。
- 真机（默认 FP16 + chain，warmup2/runs10，所有模型与 D golden max_abs/cos 完全一致）：
  mnist **0.383ms**、mobilenetv2 **27.992ms**、squeezenet **10.553ms**、
  resnet50_v2 **66.824ms**（80.46 → -17%）、ssd_mobilenetv1 **~67.7–68.8ms**（热态 64–76ms 波动）。
- 尝试后回退的实验（记录避免重复踩坑）：
  - fp16 depthwise（fp16 输入平面 + `Q6_Wqf32_vmpy_VhfVhf` qf32 pair 累加）：无链式收益且 MobileNet
    余弦 0.999997→0.999924/max_abs 0.105，回退；
  - `Q6_Vhf_vmpyacc_VhfVhfVhf` 在 v73 链接器无法选择 intrinsic（LLVM ERROR），不可用；
  - `Q6_Vqf32_vmpy_Vqf32Vqf32` 链式乘加在 v73 语义不符合预期会破坏精度；
  - 省掉权重复制实验仅省 ~4.5ms（ResNet），说明当前瓶颈主要在展开/指令级并行而非 DDR 权重拷贝。


## M11（2026-12-30）：HMX INT8 W8A8 路径优化 + hybrid 模式 + QNN A 重测/分析
- **W8A8 conv 路径优化**：
  - 修复 W8 rowwise 输入行拷贝尾部（此前仍是标量尾部）→ ResNet W8 139.5→112.4 ms。
  - 新增直接量化函数（`openhex_w8a8_quantize_1x1_k64` / `quantize_taps_k32` /
    `quantize_taps_k32_fixed`），去掉 fp32 im2col VTCM 暂存；scale/inv 计算向量化（去掉每 32 lane 标量除法）；
    1x1 快速路径 full-chunk 展开并一次处理 64 列；rowwise 3x3 用 per-tensor amax 跳过每 chunk max 扫描，
    并对 4 个 k 行显式展开。
  - 1x1 W8 chunk 从 64 列扩大到 256 列（8 个 32 列 tile / 4 对），减少 gemm/decode 调用次数。
  - W8A8 全模型（env `OPENHEX_HTP_CONV_PRECISION=w8a8`）p50：
    mnist ~0.35ms、mobilenetv2 **33.45ms**、squeezenet **14.99ms**、
    resnet50_v2 **80.07ms**（初始 139.5ms，-43%）、ssd_mobilenetv1 **75.71ms**；
    精度：mnist cos .999815 / max_abs .034；mobilenet cos .996824 / max_abs .725；
    squeezenet cos .999751 / max_abs .323；resnet cos .998571 / max_abs .295；ssd cos .999999 / max_abs .0014。
    全部在 1% cosine loss KPI 内，但低于 QNN FP16 精度。
- **Hybrid 模式**（`OPENHEX_HTP_CONV_PRECISION=hybrid`）：仅对形状过滤后更可能受益的层使用 W8
  （1x1: K>=256 且 K>=2*Cout；3x3: K>=1024、S<=256）；按当前规则选择后 p50
  mnist .31ms、mobilenetv2 28.04ms、squeezenet 11.62ms、resnet50_v2 68.14ms、ssd 67.58ms；
  精度介于 FP16 与全 W8 之间（MobileNet cos .998747、ResNet .999657）。默认仍为 FP16（更快且精度更高）。
- **QNN A 重测与低延迟来源分析**：见 `docs/qnn_native_analysis.md`。
  关键发现：DLC 为 Float32 图且 `Quantizer command: N/A`，QNN A 实际走 HTP **FP16** 而非 INT8；
  profile 显示 execute 使用 **4 个 HVX 线程**、NHWC NATIVE 布局、Conv+激活融合、权重打包/VTCM 分配/驻留和
  UDMA 流式加载；finalize 的 Graph Optimizations 约占 159ms（MobileNetV2）。
- Apple-to-apple：默认 FP16 C 精度与 QNN A/B（FP16）互有胜负且整体相当/更好：
  MobileNetV2/ResNet50-v2/ MNIST C 更好，SqueezeNet 余弦略低但同量级，SSD 仅比 B 高 1e-4 max_abs。
  W8A8 属于更低精度，不应与 QNN FP16 直接比精度；其 1% KPI 通过但默认保留 opt-in。
- 下一步（若要 INT8 默认且快）：做真正的量化激活流水线（每层激活只量化一次/直接复用 int8 tile，
  理想情况配 NHWC 内部布局）+ 4 HVX 线程并行，而不是每 conv 重新量化 im2col。


## M12（2026-12-30）：OpenHex C 支持官方 QDQ 量化模型（功能版）
- **新增 DSP 算子**（`htp/main.c`、`htp/openhex_htp_common.h`）：
  - `OPENHEX_HTP_OP_QUANTIZE_LINEAR=19` / `DEQUANTIZE_LINEAR=20`：HVX 128-lane 的
    UINT8/INT8 per-tensor scale/zero_point 量化与反量化；尾部标量精确 IEEE 路径。
  - `OPENHEX_HTP_OP_QDQ_F32=22`：单遍 fused Quantize+Dequantize（整数域减 zero_point），
    用于单消费者 Q->DQ 对，避免中间 uint8 buffer。
  - `OPENHEX_HTP_OP_TRANSPOSE_F32=21`：rank-4 任意 perm（EfficientNet-Lite4 输入 NHWC->NCHW）。
- **Planner/EP**（`src/openhex_ep/htp/ort_htp_plan.cc`）：
  - 支持 QuantizeLinear/DequantizeLinear/Transpose；Q/DQ 张量支持 UINT8/INT8/INT32 raw_bytes；
  - 常量 DQ 折叠：INT8 权重/UINT8 偏置/INT32 bias 按 per-tensor 或 per-axis（Conv axis=0、
    MatMul axis=1）折叠为 FLOAT initializer，保留官方 QDQ 权重/scale/zero_point；
  - 自动把单消费者且 scale/zp 相同的 Q->DQ 对融合为 QDQ_F32（MobileNet 61/66、ResNet 70/74、
    EfficientNet 114/119、SqueezeNet 31/39、MNIST 6/8）。
- **模型准备**（原 `scripts/eval/`，M13 已移至 `quant/model_prep/`）：
  - MNIST 无官方 QDQ，按官方 `mnist-12-int8.onnx`（QOperator）确定性重写为等价 QDQ
    （保留权重/scale/zp；官方 `mnist-12-int8` 与派生 QDQ 在 ONNX Zoo 测试输入上输出完全一致）；
  - MobileNetV2/ResNet50 固定 batch=1；SqueezeNet/EfficientNet 原生 batch=1；统一 ORT basic
    优化 + shape inference 生成 `artifacts/quant_models/*-static.onnx`。
  - SSD 官方 QDQ 被 ONNX Loop 阻塞（QAIRT 亦拒绝 `onnx_loop`）；选用官方
    `efficientnet-lite4-11-qdq.onnx` 作为替换（QAIRT converter 可转换，OpenHex C 可执行）。
- **Runner**（`src/runner/`）：`openhex_bench` 新增 `--input-file`、`--input-count N`、
  `--dump-all-outputs`，支持真实图片批量精度 sweep（一次 session 连续跑 N 个输入并输出全部预测）。
- **真机结果（Xiaomi 13 / SM8550 / HTP v73，warmup 2/runs 10）**：
  - MNIST QDQ p50 0.415 ms；MobileNetV2 QDQ 82.941 ms；SqueezeNet QDQ 22.408 ms；
    ResNet50 QDQ 182.954 ms；EfficientNet-Lite4 QDQ 746.728 ms（当前为 float Conv + QDQ pass
    功能路径，尚未做 fixed-scale INT8 HMX 融合；延迟高于默认 FP16）。
  - 确定性输入下与 ORT CPU QDQ 对比：MobileNet cos 0.9863/argmax 一致；SqueezeNet cos
    0.9999999；ResNet cos 0.9973（深层量化边界翻转导致随机输入 argmax 可不同）；
    EfficientNet cos 0.99975/argmax 一致；MNIST 随机输入全 0、真实测试输入 max_abs=0。
  - 真实 ImageNet 50 图子集（EliSchwartz/imagenet-sample-images，每 20 个 synset 取 1 张；
    MobileNet/ResNet 用 ImageNet mean/std，SqueezeNet 用 BGR mean[104,117,123]，
    EfficientNet 用 NHWC[-1,1]）：C top1 84/64/86/94% vs ORT QDQ 80/64/86/94%，
    top1 一致率 96/98/96/100%，平均 cosine 0.9767/0.9974/0.9772/0.9997。
  - QAIRT 对 MobileNet/SqueezeNet/ResNet/EfficientNet/ShuffleNet QDQ 均可转换但存在
    `wrong signed offset 128/2147483648` 警告，MobileNet DLC 输出错误（max_abs 7.68e31/cos 0），
    因此 QNN A/B INT8 基线暂不可用，需后续修复。
- **下一步（M13）**：识别 QDQ Conv/MatMul 模式并直接调用 fixed-scale INT8/W8A8 HMX 内核，
  激活在层间保持 uint8，避免 float Conv + 逐层 QDQ；之后再修复 QAIRT QDQ offset 问题、
  对齐/超过 QNN INT8 延迟，并接入 AIMET PTQ/QAT。


## M12.1（2026-12-30）：确定 5 个 QNN 可跑通的官方 INT8/QDQ 模型 + INT8 baseline
- 暂停 AIMET 集成；聚焦固定 INT8 模型文件上的 OpenHex Runtime 执行优化。
- 选定 5 个 QDQ 模型（固定模型文件，不再改量化参数）：
  1. MNIST QDQ（官方 `mnist-12-int8` 确定性重写，补 per-axis bias zero_point 向量以通过 QAIRT；
     QNN/ORT 均精准匹配，测试输入 max_abs=0）；
  2. `mobilenetv2-12-qdq`；
  3. `squeezenet1.0-13-qdq`；
  4. `resnet50-v1-12-qdq`；
  5. `efficientnet-lite4-11-qdq`（替代 Loop 阻塞的 SSD QDQ）。
- 关键修正：`qairt-net-run` 对量化 DLC 必须喂 **float32 raw input**（工具内部按 DLC input
  encoding 做 app-space 量化并输出 float32）；之前喂 raw uint8 导致全零/错误输出，
  误判 QNN QDQ 不可用。修正后 device HTP 全部 5 个模型正确运行：
  - QNN A device mean（qairt-throughput-net-run, htp balanced 2s）：
    MNIST 2.5287ms、MobileNetV2 2.8682ms、SqueezeNet 2.5856ms、ResNet50 4.0319ms、
    EfficientNet 3.6257ms（min/max 见 `docs/int8_baseline.md`）。
  - 50 图真实 ImageNet 子集 top1：QNN 78/64/84/92% vs ORT QDQ 80/64/86/94%，
    top1 一致率 94/96/94/98%，平均 cosine 0.9765/0.9954/0.9770/0.9991；MNIST 官方测试输入精确一致。
- OpenHex C 当前 QDQ 功能路径 p50 0.415 / 82.941 / 22.408 / 182.954 / 746.728ms，
  除 MNIST 外与 QNN A 差 8.7x–206x；M13 将实现 fixed-scale QDQ 感知 planner + HMX INT8
  Conv/MatMul（权重直接从模型 int8 prepack，激活层间保持 uint8，bias+requant 融合），
  目标对齐/超过 QNN A（MobileNetV2<2.87ms、SqueezeNet<2.59ms、ResNet50<4.03ms、
  EfficientNet<3.63ms）。
- 脚本：`scripts/eval/convert_qnn_qdq_models.sh`（生成 `artifacts/qnn_models_qdq/*.dlc`）；
  文档：`docs/int8_baseline.md`。


## M13（2026-12-30）：量化代码迁移到 quant/ + 固定 scale INT8 QDQ 执行优化（实验）
- **量化代码移出 runtime**（架构清理）：
  - 新建顶层 `quant/`：
    - `quant/htp/hmx_w8a8_core.{c,h}`（原 `htp/` 的动态 W8A8/W4A8 量化核心，不再编译进 runtime）；
    - `quant/model_prep/convert_qoperator_to_qdq.py`、`prepare_qdq_models.py`（模型量化准备脚本）；
    - `quant/tests/test_w8a8.c`（原 `tests/htp/test_w8a8.c`）；
    - `quant/README.md`（后续 AIMET/PTQ/QAT/校准等量化功能扩写入口）。
  - runtime 删除旧 `OPENHEX_HTP_CONV_PRECISION=w8a8|w4a8|hybrid` 动态量化分支及
    `W8A8_*`/`W4A8_*` op：`htp/main.c`、`htp/openhex_htp_common.h`、`htp/CMakeLists.txt`、
    `ort_htp_plan.cc`、`htp_dynamic.cc`、`htp_executor.cc`。FP16 HMX 默认路径与功能版 QDQ
    路径保持不变并复测通过（device p50: MNIST .408 / MobileNet 87.25 / SqueezeNet 24.45 /
    ResNet50 182.76 / EfficientNet 740.2ms，与 M12 一致；输出精度一致）。
  - 文档/脚本路径同步更新（`quant/model_prep/prepare_qdq_models.py` 等）。
- **固定 scale INT8 QDQ Conv 实验路径**（新增 `htp/hmx_qdq_core.{c,h}` + ops
  `QDQ_PACK_CONV_W=110` / `QDQ_CONV=111`）：
  - Planner 识别 `DQ(x_q) -> Conv(int8 weight, int32 bias DQ) -> Q(q_y)` 模式（要求
    group=1、dilation=1、stride 1/2、static batch1），权重直接从模型 int8 initializer
    prepack 到 HMX int8 tile；输入输出激活使用模型固定 scale/zero-point，输出直接
    requantize 为 uint8，跳过 Conv 输出 Q 与下一层输入 DQ；MaxPool/Concat/Add 边界仍走
    原 DQ/Q 功能算子。按 VTCM 预算自适应选择空间 chunk batching（最多 8 个 32-col tile）。
  - **关键精度发现**：
    1. 踩坑：HMX special math 输出为 16-bit 定点，`hmx_w8a8_emit_scales_and_bias` 的
       `p` 由 B 操作数 l1 决定；最初用 B=q_x-128，当激活集中在 zero_point（大量 q_x=0）
       时 l1 极大 → p 增大 → 解码步长变大，SqueezeNet 输出错乱。
    2. 修复：将 `D = q_x - zp_x` 精确分解为 `B0 + 128*C1`，B0∈[-64,63]、C1∈[-2,2]
       （均适合 HMX S8，且零激活为 0 不会放大 l1），第二项用同一权重 A tile 再跑一次
       HMX GEMM（仅 C1 非零时），decode 时把 C1 部分乘 128 合并后直接 requantize 到 q_y。
       修正后 synthetic QDQ conv（任意 zero_point）与 ORT 误差 ≤1 输出 LSB；SqueezeNet
       确定性输入 argmax 728/728、cos 0.99994；MobileNet/ResNet/EfficientNet 输出 argmax
       与 ORT 一致（cos 0.985/0.998/0.9993）。
    3. Stride2 行卷积的标量字节 gather 从 VTCM 读极慢（首层 Conv 19.9ms）；改为
       `Q6_W_vdeal_VVR(hi,lo,-1)` 向量偶字节抽取 + 行缓冲 384B margin 后，首层 Conv
       19.9→6.6ms，整网 SqueezeNet 45→30ms；随后 `qdq_sqzconv0` 单 conv 到 4.7ms（profile）。
  - **当前瓶颈与现状**：完整功能正确，但端到端仍慢于默认 float-QDQ 功能路径
    （SqueezeNet ~30ms vs 23ms、MobileNet ~105 vs 87、ResNet ~326 vs 183、EfficientNet
    ~760 vs 740ms），所以暂以环境变量 `OPENHEX_QDQ_INT8=1` opt-in 保留，默认不启用。
    profile 显示主要开销在输出 tile 的 qf32 decode/requant（每输出一次浮点缩放链）以及
    MaxPool/Concat/Add 边界的 DQ/Q 浮点 pass；下一步需实现 HMX 输出定点直接 requant
    /更快的整数 decode，以及 uint8 域 MaxPool/Concat/Add 以消除 DQ/Q 边界。
