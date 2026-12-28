# Hexagon-MLIR feasibility / spike notes (2026-12-28)

Source snapshot: `downloads/references/hexagon-mlir` (github.com/qualcomm/hexagon-mlir main,
BSD-3-Clause, no release binaries / no prebuilt wheels at time of check).

## What it is
- Open-source MLIR compiler stack for Qualcomm Hexagon NPU:
  PyTorch -> Torch-MLIR or StableHLO -> Linalg -> Hexagon LLVM backend; Triton kernels via triton-shared.
- Backend passes include: `PreprocessWeightsForHMXPass` (FP16 weight WH/HMX block layout),
  `MatmulToConvPass` (matmul -> linalg.conv_2d_nhwc_fhwc for HMX), `ConvTilingPass` (tiling along H/OC
  for 16-bit conv), `ScheduleMatmulForHVXPass`, `DoubleBufferGenericS1/S2` (DDR<->TCM double-buffered DMA),
  `PackUnpackUtils` (FP16 / INT8 Croûton layout pack/unpack, `Conv2DNhwcHwcfQOp`), `MatmulToHexKLPass`
  (uses Qualcomm HexKL library kernels).
- No ONNX Runtime EP and no direct ONNX path; no W8A8 HMX / INT4 packed-weight path found (FP16 conv + i8
  linalg quantized conv layout only).

## Build cost
- `scripts/build_hexagon_mlir.sh`: clones LLVM (pinned by Triton), builds LLVM+MLIR+Clang+LLD with
  RelWithDebInfo+assertions, builds Triton + triton-shared + qcom backend; downloads Hexagon SDK 6.6.0.0
  (~3 GB), Hexagon Tools 19.0.02, HexKL 1.0 beta2; needs Python 3.11.
- Feasible on this host (16 cores, 21 GB RAM, 146 GB free) but expected hours and large downloads;
  would need ONNX->PyTorch/StableHLO conversion for our locked models, with high risk on SSD Loop/NMS.

## Borrowable architecture ideas for OpenHex (no MLIR dependency)
1. HMX weight layout preprocessing (2x1 + (N/2)x64 block linearize) - compare with our FP16/W8 tile packing.
2. Conv tiling along H / output channels to fit VTCM/register budgets.
3. Double-buffered DDR<->VTCM DMA overlap with compute (our kernels currently single-buffer synchronous copy).
4. INT8 Croûton layout packing / layout propagation ideas for quantized conv.
Recommendation: treat Hexagon-MLIR as a separate comparison/spike branch after W8/W4 accuracy tuning; do not
block the OpenHex ORT EP roadmap on a full LLVM/MLIR build.
