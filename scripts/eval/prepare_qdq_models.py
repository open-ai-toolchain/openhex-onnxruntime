#!/usr/bin/env python3
"""Prepare the locked batch=1 QDQ model artifacts used for OpenHex QDQ tests.

Inputs (official ONNX Model Zoo files, downloaded under downloads/quant_models/):
  mnist-12-int8.onnx                -> deterministic QOperator->QDQ rewrite (mnist-12-qdq.onnx)
  mobilenetv2-12-qdq.onnx           -> batch dim fixed to 1
  squeezenet1.0-13-qdq.onnx         -> already static batch=1
  resnet50-v1-12-qdq.onnx           -> batch dim fixed to 1
  efficientnet-lite4-11-qdq.onnx    -> already static batch=1 (SSD QDQ replacement; SSD QDQ has ONNX Loop)

Outputs under artifacts/quant_models/*-static.onnx are ORT basic-optimized and have
inferred value_info shapes so every intermediate tensor shape is static for the
OpenHex static planner.
"""

import argparse
import os
import subprocess
import sys

import onnx
import onnxruntime as ort
from onnx import shape_inference
from onnx import TensorProto


def freeze_dynamic_dims(model):
    def fix_shape(shape):
        for d in shape.dim:
            if d.HasField("dim_param") or not d.HasField("dim_value") or d.dim_value <= 0:
                d.ClearField("dim_param")
                d.dim_value = 1

    for vi in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            fix_shape(vi.type.tensor_type.shape)
    return model


def optimize_basic(src, dst):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.optimized_model_filepath = dst
    ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
    model = onnx.load(dst)
    model = shape_inference.infer_shapes(model)
    onnx.save(model, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="downloads/quant_models")
    ap.add_argument("--out-dir", default="artifacts/quant_models")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    qdq_dir = args.input_dir

    # MNIST has no official QDQ file; derive it deterministically from the
    # official QOperator INT8 model while preserving its weights/scales/zps.
    mnist_qdq = os.path.join(qdq_dir, "mnist-12-qdq.onnx")
    script = os.path.join(os.path.dirname(__file__), "convert_qoperator_to_qdq.py")
    subprocess.check_call(
        [
            sys.executable,
            script,
            "--input",
            os.path.join(args.input_dir, "mnist-12-int8.onnx"),
            "--output",
            mnist_qdq,
        ]
    )

    models = [
        ("mnist-12-qdq", mnist_qdq, False),
        ("mobilenetv2-12-qdq", os.path.join(qdq_dir, "mobilenetv2-12-qdq.onnx"), True),
        ("squeezenet1.0-13-qdq", os.path.join(qdq_dir, "squeezenet1.0-13-qdq.onnx"), False),
        ("resnet50-v1-12-qdq", os.path.join(qdq_dir, "resnet50-v1-12-qdq.onnx"), True),
        ("efficientnet-lite4-11-qdq", os.path.join(qdq_dir, "efficientnet-lite4-11-qdq.onnx"), False),
    ]
    for name, src, fix_batch in models:
        dst = os.path.join(args.out_dir, name + "-static.onnx")
        if fix_batch:
            model = freeze_dynamic_dims(onnx.load(src))
            tmp = os.path.join(args.out_dir, name + "-batch1-tmp.onnx")
            onnx.save(model, tmp)
            src_for_opt = tmp
        else:
            src_for_opt = src
        optimize_basic(src_for_opt, dst)
        if fix_batch and os.path.exists(tmp):
            os.remove(tmp)
        print(f"prepared {dst}")


if __name__ == "__main__":
    main()
