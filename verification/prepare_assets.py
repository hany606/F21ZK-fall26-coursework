"""Helpers shared by the training notebook and the Vehicle verification.

- write_idx_assets(): writes the 80/20 by-patient split of the dataset as IDX
  files (verification/data/) and the scaler statistics (scalers_300.json).
- export_keras_to_onnx(): exports a Keras model to ONNX with fixed input/output
  names ("patient_state" -> "dose_output") for Vehicle/Marabou and CORA.

Run `python verification/prepare_assets.py` to regenerate the IDX files.
"""

from __future__ import annotations

import json
from pathlib import Path

import idx2numpy
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = ["C", "T", "WBC", "Age", "Weight"]
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "training" / "data_robust_300"
OUTPUT_DIR = Path(__file__).resolve().parent


def load_existing_experiment():
    states = pd.read_csv(DATA_DIR / "patient_states.csv")
    targets = pd.read_csv(DATA_DIR / "dose_targets.csv")
    x = states[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y = targets["Dose"].to_numpy(dtype=np.float32)
    groups = np.repeat(np.arange(300), 47)
    train, test = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=314).split(
            x, y, groups=groups
        )
    )
    x_scaler = StandardScaler().fit(x[train])
    y_scaler = StandardScaler().fit(y[train, None])
    return states, targets, x, y, train, test, x_scaler, y_scaler


def write_idx_assets() -> None:
    _, _, x, y, train, test, x_scaler, y_scaler = load_existing_experiment()
    data_dir = OUTPUT_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for suffix, indices in (
        ("all", np.arange(len(x))),
        ("train", train),
        ("test", test),
    ):
        idx2numpy.convert_to_file(str(data_dir / f"patient_states_{suffix}.idx"), x[indices].astype(np.float64))
        idx2numpy.convert_to_file(str(data_dir / f"dose_targets_{suffix}.idx"), y[indices].astype(np.float64))

    metadata = {
        "feature_names": FEATURE_NAMES,
        "x_mean": x_scaler.mean_.tolist(),
        "x_scale": x_scaler.scale_.tolist(),
        "y_mean": float(y_scaler.mean_[0]),
        "y_scale": float(y_scaler.scale_[0]),
        "raw_feature_min": x.min(axis=0).tolist(),
        "raw_feature_max": x.max(axis=0).tolist(),
        "split": {"random_state": 314, "train_size": int(len(train)), "test_size": int(len(test))},
    }
    (OUTPUT_DIR / "scalers_300.json").write_text(json.dumps(metadata, indent=2) + "\n")

    for suffix, indices in (
        ("all", np.arange(len(x))),
        ("train", train),
        ("test", test),
    ):
        x_roundtrip = idx2numpy.convert_from_file(str(data_dir / f"patient_states_{suffix}.idx"))
        y_roundtrip = idx2numpy.convert_from_file(str(data_dir / f"dose_targets_{suffix}.idx"))
        np.testing.assert_allclose(x_roundtrip, x[indices])
        np.testing.assert_allclose(y_roundtrip, y[indices])
        print(suffix, x_roundtrip.shape, x_roundtrip.dtype, y_roundtrip.shape, y_roundtrip.dtype)


def export_keras_to_onnx(model, destination: Path) -> None:
    """Export a Keras model taking the standardised state. Input scaling is done by the caller (Vehicle spec or CORA)."""
    import tensorflow as tf
    import tf2onnx

    destination.parent.mkdir(parents=True, exist_ok=True)
    signature = [tf.TensorSpec((None, 5), tf.float32, name="patient_state")]
    @tf.function(input_signature=signature)
    def forward(x):
        return model(x, training=False)

    # from_function avoids the Keras 3 output-name lookup failure in tf2onnx 1.17.
    tf2onnx.convert.from_function(
        forward, input_signature=signature, opset=13, output_path=str(destination)
    )
    import onnx

    onnx_model = onnx.load(str(destination))
    input_name = onnx_model.graph.input[0].name
    output_name = onnx_model.graph.output[0].name
    for node in onnx_model.graph.node:
        node.input[:] = ["patient_state" if name == input_name else name for name in node.input]
        node.output[:] = ["dose_output" if name == output_name else name for name in node.output]
    onnx_model.graph.input[0].name = "patient_state"
    onnx_model.graph.output[0].name = "dose_output"
    onnx.save(onnx_model, destination)


if __name__ == "__main__":
    write_idx_assets()
