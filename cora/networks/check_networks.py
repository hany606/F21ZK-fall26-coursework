"""Sanity checks for the NN dosing controllers used in run_nn_experiments.m.

Prints the MAE of each network on the full dataset and its dose range over a
wide input box, and writes reference doses (mg) on physical inputs
[C, T, WBC, Age, Weight] to reference_outputs.csv. run_nn_experiments.m compares
its CORA network against these values.

Run from anywhere:
    uv run --no-project --with onnxruntime --with numpy --with pandas \
        python -I cora/networks/check_networks.py
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # repository root

sc300 = json.loads((ROOT / "verification" / "scalers_300.json").read_text())
MU, SD = np.array(sc300["x_mean"]), np.array(sc300["x_scale"])

# The ONNX networks take the standardised state and return the dose in mg.
NETS = {
    "base300v2": ROOT / "verification/models/base_300_v2.onnx",
    "pdt300v2": ROOT / "verification/models/pdt_property2_v2.onnx",
}


def dose(path, X):
    s = ort.InferenceSession(str(path))
    z = ((X - MU) / SD).astype(np.float32)
    return s.run(None, {s.get_inputs()[0].name: z})[0].ravel().astype(np.float64)


data = ROOT / "training" / "data_robust_300"
X = pd.read_csv(data / "patient_states.csv")[["C", "T", "WBC", "Age", "Weight"]].to_numpy(np.float64)
y = pd.read_csv(data / "dose_targets.csv")["Dose"].to_numpy(np.float64)
for k, f in NETS.items():
    print(f"{k} MAE on data_robust_300 (all samples): {np.abs(dose(f, X) - y).mean():.4f} mg")

# dose ranges over a wide input box, incl. concentrations far outside the data
rng = np.random.default_rng(0)
lo = np.array([0, 36.5, 7.5, 18, 50]); hi = np.array([30, 40, 20, 89, 100])
G = lo + rng.random((5000, 5)) * (hi - lo)
for k, f in NETS.items():
    d = dose(f, G)
    print(f"{k:9s} dose on box: min {d.min():9.4f} max {d.max():9.4f} | C>=28.5: max {d[G[:, 0] >= 28.5].max():9.4f}")

# reference outputs for the MATLAB comparison
R = lo + rng.random((300, 5)) * (hi - lo)
ref = pd.DataFrame(R, columns=["C", "T", "WBC", "Age", "Weight"])
for k, f in NETS.items():
    ref[k] = dose(f, R)
ref.to_csv(HERE / "reference_outputs.csv", index=False)
print("wrote", HERE.name + "/reference_outputs.csv")
