"""Convert the dense ReLU ONNX controllers to .mat weight files for CORA.

CORA's readONNXNetwork needs MATLAB's Deep Learning Toolbox; this script avoids
that dependency. Each network is a chain of MatMul/Gemm (+Add bias), Relu and a
constant Add, which is saved as W1,b1,act1, W2,b2,act2, ... (y = act(W*x + b),
column-vector convention). run_nn_experiments.m rebuilds the CORA
neuralNetwork from these.

    uv run --no-project --with onnx --with numpy --with scipy \
        python -I cora/networks/onnx_to_mat.py

Add --with onnxruntime to also cross-check the .mat weights against the ONNX file.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
from scipy.io import savemat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # repository root
# Base+ReLU and PDT networks (report Sect. 4); the output is the dose in mg
FILES = {
    "base300v2": ROOT / "verification/models/base_300_v2.onnx",
    "pdt300v2": ROOT / "verification/models/pdt_property2_v2.onnx",
}


def convert(path):
    g = onnx.load(str(path)).graph
    init = {t.name: numpy_helper.to_array(t).astype(np.float64) for t in g.initializer}
    layers = []  # dicts with W, b, act

    for n in g.node:
        op = n.op_type
        if op in ("Identity", "Cast"):
            continue
        if op == "MatMul":
            W = init[n.input[1]].T
            layers.append(dict(W=W, b=np.zeros(W.shape[0]), act="none"))
        elif op == "Gemm":
            a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
            B = init[n.input[1]]
            W = B if a.get("transB", 0) else B.T
            W = W * a.get("alpha", 1.0)
            b = init[n.input[2]].ravel() * a.get("beta", 1.0) if len(n.input) > 2 else np.zeros(W.shape[0])
            layers.append(dict(W=W, b=b, act="none"))
        elif op == "Add":
            c = init[n.input[1]] if n.input[1] in init else init[n.input[0]]
            if layers and layers[-1]["act"] == "none":
                layers[-1]["b"] = layers[-1]["b"] + c.ravel()
            else:  # constant shift after an activation
                d = layers[-1]["W"].shape[0]
                layers.append(dict(W=np.eye(d), b=np.broadcast_to(c.ravel(), d).copy(), act="none"))
        elif op == "Relu":
            layers[-1]["act"] = "relu"
        else:
            raise ValueError(f"{path.name}: unsupported op {op}")
    return layers


def forward(layers, z):
    for L in layers:
        z = L["W"] @ z + L["b"][:, None]
        if L["act"] == "relu":
            z = np.maximum(z, 0)
    return z


for k, f in FILES.items():
    layers = convert(f)
    out = {"nLayers": len(layers)}
    for i, L in enumerate(layers, 1):
        out[f"W{i}"] = L["W"]
        out[f"b{i}"] = L["b"][:, None]
        out[f"act{i}"] = L["act"]
    savemat(HERE / f"{k}.mat", out)
    print(k, [(L["W"].shape, L["act"]) for L in layers])

    try:  # cross-check against onnxruntime when available
        import onnxruntime as ort
        s = ort.InferenceSession(str(f))
        nin = layers[0]["W"].shape[1]
        Z = np.random.default_rng(1).standard_normal((50, nin)) * 2
        ref = np.array([s.run(None, {s.get_inputs()[0].name: r[None].astype(np.float32)})[0].item() for r in Z])
        print("   max |onnx - mat| =", np.abs(ref - forward(layers, Z.T).ravel()).max())
    except ImportError:
        pass
