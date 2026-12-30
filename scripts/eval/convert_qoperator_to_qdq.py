#!/usr/bin/env python3
"""Deterministic QOperator -> QDQ rewrite preserving official quantization parameters.

Official ONNX Model Zoo INT8 models use QLinear* operators (QOperator format), while
the validated QDQ models use QuantizeLinear/DequantizeLinear pairs around float
operators.  This script rewrites the official QOperator MNIST model into an
equivalent QDQ graph without touching any of the official quantized weights, scales
or zero points, so that OpenHex/QNN QDQ tooling can consume it.

For every QLinearConv/QLinearMatMul/QLinearAdd it emits:
  * DequantizeLinear for constant weights/biases (per-tensor or per-axis, axis
    preserved from ONNX's quantization axis convention),
  * the corresponding float operator,
  * QuantizeLinear + DequantizeLinear for the output using the original output
    scale/zero_point.

Standalone MaxPool on quantized tensors is lifted to float; max pooling commutes
with positive-scale dequantization, so the numeric result is identical.
"""

import argparse

import numpy
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference


def _tensor(name, array):
    return numpy_helper.from_array(array, name)


def _copy_attrs(src, skip=()):
    return [a for a in src.attribute if a.name not in skip]


def convert(src_path: str, dst_path: str) -> None:
    model = onnx.load(src_path)
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}
    used_inits = set()

    def keep_init(name):
        if name in inits and name not in used_inits:
            new_graph_initializers.append(inits[name])
            used_inits.add(name)
        return name

    new_nodes = []
    new_graph_initializers = []
    # quantized tensor name -> (q_tensor_name or None, float_tensor_name, scale, zp)
    quant = {}
    # float tensor -> scale/zp metadata if it is known to be on the quantization grid
    scale_init_map = {}
    uid = [0]

    def fresh(prefix):
        uid[0] += 1
        return f"{prefix}_{uid[0]}"

    def add_qdq(prefix, float_name, scale_name, zp_name):
        """Emit QuantizeLinear + DequantizeLinear using existing initializer names."""
        keep_init(scale_name)
        keep_init(zp_name)
        q = fresh(prefix + "_quant")
        f = fresh(prefix + "_dequant")
        new_nodes.append(helper.make_node("QuantizeLinear", [float_name, scale_name, zp_name], [q]))
        new_nodes.append(helper.make_node("DequantizeLinear", [q, scale_name, zp_name], [f]))
        return q, f

    def ensure_float(name, scale_name, zp_name):
        if name in quant:
            return quant[name][1]
        keep_init(scale_name)
        keep_init(zp_name)
        if name in inits and inits[name].data_type in (
            TensorProto.UINT8,
            TensorProto.INT8,
            TensorProto.INT32,
        ):
            # Constant quantized operand (e.g. QLinearAdd bias): dequantize directly.
            keep_init(name)
            f = fresh(name + "_const_dequant")
            new_nodes.append(helper.make_node("DequantizeLinear", [name, scale_name, zp_name], [f]))
            return f
        # Float activation; materialize explicit Q/DQ boundary.
        q, f = add_qdq(name + "_in", name, scale_name, zp_name)
        return f

    def add_weight_dq(prefix, w_name, w_scale_name, w_zp_name, axis):
        keep_init(w_name)
        keep_init(w_scale_name)
        keep_init(w_zp_name)
        out = fresh(prefix + "_w_dequant")
        # Per-axis only when scale is non-scalar; axis defaults to 1 in ONNX.
        kwargs = {"axis": axis} if len(inits[w_scale_name].dims) > 0 else {}
        new_nodes.append(
            helper.make_node("DequantizeLinear", [w_name, w_scale_name, w_zp_name], [out], **kwargs)
        )
        return out

    def add_bias_dq(prefix, bias_name, x_scale_name, w_scale_name, w_shape, axis):
        """Create a per-axis float bias from int32 bias and (x_scale * w_scale)."""
        keep_init(bias_name)
        x_sc = numpy_helper.to_array(inits[x_scale_name])
        w_sc = numpy_helper.to_array(inits[w_scale_name])
        if w_sc.ndim == 0:
            # per-tensor weight: bias scale scalar = x_scale * w_scale
            sc = (x_sc * w_sc).astype(numpy.float32)
            sc_name = fresh(prefix + "_bias_scale")
            new_graph_initializers.append(_tensor(sc_name, numpy.array(sc, dtype=numpy.float32)))
            zp_name = fresh(prefix + "_bias_zp")
            new_graph_initializers.append(_tensor(zp_name, numpy.array(0, dtype=numpy.int32)))
            out = fresh(prefix + "_bias_dequant")
            new_nodes.append(helper.make_node("DequantizeLinear", [bias_name, sc_name, zp_name], [out]))
            return out
        # w_scale is 1-D along Cout (conv axis 0, matmul axis 1)
        sc = (x_sc * w_sc).astype(numpy.float32)
        sc_name = fresh(prefix + "_bias_scale")
        new_graph_initializers.append(_tensor(sc_name, sc))
        zp_name = fresh(prefix + "_bias_zp")
        # Per-axis DequantizeLinear needs a zero_point of matching shape in QAIRT.
        new_graph_initializers.append(_tensor(zp_name, numpy.zeros(sc.shape, dtype=numpy.int32)))
        out = fresh(prefix + "_bias_dequant")
        new_nodes.append(helper.make_node("DequantizeLinear", [bias_name, sc_name, zp_name], [out], axis=axis))
        return out

    for node in graph.node:
        op = node.op_type
        if op == "QuantizeLinear":
            x, s, z = node.input[:3]
            keep_init(s)
            keep_init(z)
            q = node.output[0]
            new_nodes.append(helper.make_node("QuantizeLinear", [x, s, z], [q]))
            f = fresh(q + "_dequant")
            new_nodes.append(helper.make_node("DequantizeLinear", [q, s, z], [f]))
            quant[q] = (q, f, s, z)
        elif op == "DequantizeLinear":
            x, s, z = node.input[:3]
            keep_init(s)
            keep_init(z)
            if x in quant and quant[x][0] is not None:
                src = quant[x][0]
            else:
                src = x
            new_nodes.append(helper.make_node("DequantizeLinear", [src, s, z], [node.output[0]]))
            # Output float name now materialized; leave quant map entry's float alias
            if x in quant:
                q, f, old_s, old_z = quant[x]
                quant[x] = (q, node.output[0], old_s, old_z)
        elif op == "QLinearConv":
            x, xs, xz, w, ws, wz, ys, yz = node.input[:8]
            bias = node.input[8] if len(node.input) > 8 else None
            xf = ensure_float(x, xs, xz)
            # Conv weights are per-output-channel along axis 0.
            wf = add_weight_dq(node.name, w, ws, wz, axis=0)
            conv_inputs = [xf, wf]
            if bias:
                conv_inputs.append(add_bias_dq(node.name, bias, xs, ws, inits[w].dims, axis=0))
            yf = fresh(node.name + "_conv")
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            new_nodes.append(helper.make_node("Conv", conv_inputs, [yf], **attrs))
            q, f = add_qdq(node.name + "_out", yf, ys, yz)
            quant[node.output[0]] = (q, f, ys, yz)
        elif op == "QLinearMatMul":
            a, as_, az, b, bs, bz, ys, yz = node.input[:8]
            af = ensure_float(a, as_, az)
            # MatMul weights [K, N]: per-column quantization uses axis 1.
            bf = add_weight_dq(node.name, b, bs, bz, axis=1)
            yf = fresh(node.name + "_matmul")
            new_nodes.append(helper.make_node("MatMul", [af, bf], [yf]))
            q, f = add_qdq(node.name + "_out", yf, ys, yz)
            quant[node.output[0]] = (q, f, ys, yz)
        elif op == "QLinearAdd":
            a, as_, az, b, bs, bz, ys, yz = node.input[:8]
            af = ensure_float(a, as_, az)
            bf = ensure_float(b, bs, bz)
            yf = fresh(node.name + "_add")
            new_nodes.append(helper.make_node("Add", [af, bf], [yf]))
            q, f = add_qdq(node.name + "_out", yf, ys, yz)
            quant[node.output[0]] = (q, f, ys, yz)
        elif op == "MaxPool":
            x = node.input[0]
            if x in quant:
                xf = quant[x][1]
                attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
                yf = fresh(node.name + "_maxpool")
                new_nodes.append(helper.make_node("MaxPool", [xf], [yf], **attrs))
                # MaxPool preserves the quantization grid when scale > 0.
                _, _, s, z = quant[x]
                quant[node.output[0]] = (None, yf, s, z)
            else:
                new_nodes.append(node)
                used_inits.update(node.input)
        else:
            # Preserve non-quantized shape/reshape nodes, taking their float alias
            # if they consume a dequantized tensor.
            inputs = []
            for i in node.input:
                if i in quant:
                    inputs.append(quant[i][1])
                else:
                    inputs.append(i)
                    keep_init(i)
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            new_nodes.append(helper.make_node(op, inputs, list(node.output), **attrs))
            if not node.output:
                continue
            # If output keeps the same grid (Reshape/Squeeze/Flatten), propagate.
            if len(node.input) == 1 and node.input[0] in quant:
                _, _, s, z = quant[node.input[0]]
                quant[node.output[0]] = (None, node.output[0], s, z)

    # Graph outputs: produce DequantizeLinear with the original output tensor names
    # where the source graph exposed a quantized tensor.
    produced = {o for n in new_nodes for o in n.output}
    fixed_outputs = []
    for out in graph.output:
        if out.name in produced:
            fixed_outputs.append(out)
        elif out.name in quant:
            q, f, s, z = quant[out.name]
            keep_init(s)
            keep_init(z)
            dq = fresh(out.name + "_dq_out")
            new_nodes.append(helper.make_node("DequantizeLinear", [q, s, z], [dq]))
            fixed_outputs.append(helper.make_tensor_value_info(dq, TensorProto.FLOAT, None))
        else:
            fixed_outputs.append(out)

    new_graph = helper.make_graph(
        new_nodes,
        graph.name + "_qdq",
        list(graph.input),
        fixed_outputs,
        initializer=new_graph_initializers,
        value_info=list(graph.value_info),
    )
    opsets = []
    for imp in model.opset_import:
        if imp.domain == "" and imp.version < 13:
            opsets.append(helper.make_opsetid("", 13))
        else:
            opsets.append(imp)
    new_model = helper.make_model(new_graph, opset_imports=opsets, producer_name="openhex_qoperator_to_qdq")
    new_model.ir_version = model.ir_version
    new_model = shape_inference.infer_shapes(new_model)
    onnx.checker.check_model(new_model)
    onnx.save(new_model, dst_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    convert(args.input, args.output)


if __name__ == "__main__":
    main()
