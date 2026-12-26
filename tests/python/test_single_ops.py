#!/usr/bin/env python3
"""Compare generated single-op models between CPU EP and OpenHex EP (T-010)."""
import argparse
import glob
import os
import numpy as np
import onnxruntime as ort


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="tests/python/generated")
    args = ap.parse_args()
    for path in sorted(glob.glob(os.path.join(args.models_dir, "*.onnx"))):
        seed = ort.SessionOptions()
        seed.intra_op_num_threads = 1
        ref = ort.InferenceSession(path, seed, providers=["CPUExecutionProvider"])
        inp_name = ref.get_inputs()[0].name
        shape = ref.get_inputs()[0].shape
        rng = np.random.default_rng(42)
        x = rng.random(shape, dtype=np.float32)
        expected = ref.run(None, {inp_name: x})[0]

        cand = ort.InferenceSession(path, seed, providers=["OpenHexExecutionProvider", "CPUExecutionProvider"])
        actual = cand.run(None, {inp_name: x})[0]
        err = float(np.max(np.abs(expected - actual)))
        print(f"{os.path.basename(path):18s} max_abs_err={err:.6e} {'PASS' if err <= 1e-2 else 'FAIL'}")


if __name__ == "__main__":
    main()
