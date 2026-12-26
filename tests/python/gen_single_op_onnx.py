#!/usr/bin/env python3
"""Generate single-op ONNX graphs for op-level correctness tests (T-010)."""
import argparse
import onnx
from onnx import helper, TensorProto

OPS = ["Add", "Mul", "Sub", "Div", "MatMul", "Relu", "Sigmoid", "Tanh", "Softmax"]


def make_graph(op, shape):
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, shape)
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, shape)
    node = helper.make_node(op, ["X"], ["Y"], domain="")
    graph = helper.make_graph([node], f"single_{op}", [x], [y])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="tests/python/generated")
    ap.add_argument("--shape", default="1,3,4,4")
    args = ap.parse_args()
    shape = [int(x) for x in args.shape.split(",")]
    import os
    os.makedirs(args.out_dir, exist_ok=True)
    for op in OPS:
        path = os.path.join(args.out_dir, f"{op.lower()}.onnx")
        onnx.save(make_graph(op, shape), path)
        print("wrote", path)


if __name__ == "__main__":
    main()
