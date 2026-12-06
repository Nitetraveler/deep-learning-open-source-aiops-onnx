"""Independent offline scoring using deployed preprocessing semantics."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import onnxruntime as ort
from sklearn.metrics import f1_score

from features import FEATURES, WINDOW, DAY, make_windows

root = Path("models/green-deployed")

scaler = json.loads(
    (root / "scaler.json").read_text()
)

threshold = json.loads(
    (root / "threshold.json").read_text()
)["threshold"]

assert scaler["features"] == FEATURES

df = pd.read_csv("data/telemetry.csv")

raw = df[FEATURES].to_numpy(
    dtype=np.float32
)[7 * DAY:]

windows = make_windows(raw, WINDOW, 1)

mean = np.asarray(
    scaler["mean"], dtype=np.float32
)

std = np.asarray(
    scaler["std"], dtype=np.float32
)

X = ((windows - mean) / std).astype(np.float32)

data = np.load("data/windows.npz")
original = data["X_test"]
y = data["y_test"]

assert X.shape == original.shape == (10049, 32, 4)

print("Offline input dtype:", original.dtype)
print("Serving input dtype:", X.dtype)

print(
    "Maximum preprocessing difference:",
    float(np.abs(X - original).max())
)

print(
    "Different input elements:",
    int(np.count_nonzero(X != original))
)

so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1

session = ort.InferenceSession(
    str(root / "ae.onnx"),
    sess_options=so,
    providers=["CPUExecutionProvider"],
)

name = session.get_inputs()[0].name

scores = []

for i in range(0, len(X), 256):
    batch = X[i:i+256]

    recon = session.run(
        None, {name: batch}
    )[0]

    per_feature = (
        (recon - batch) ** 2
    ).mean(axis=1)

    scores.extend(
        per_feature.mean(axis=1)
    )

scores = np.asarray(scores, dtype=np.float64)

previous = np.load(
    root / "test_scores-original.npy"
)

assert scores.shape == (10049,)
assert np.isfinite(scores).all()

print(
    "Maximum score difference from previous offline:",
    float(np.abs(scores - previous).max())
)

print(
    "Classification agreement with previous offline:",
    int(((scores > threshold) ==
         (previous > threshold)).sum()),
    "/", len(scores)
)

f1 = float(f1_score(y, scores > threshold))

print("Independent offline F1:", f1)

np.save(root / "test_scores.npy", scores)

report = {
    "windows": len(scores),
    "preprocessing_max_difference": float(
        np.abs(X - original).max()
    ),
    "previous_score_max_difference": float(
        np.abs(scores - previous).max()
    ),
    "f1": f1,
    "threshold": threshold,
    "batch_size": 256,
    "preprocessing_dtype": "float32",
    "model_source": "actual deployed INT8 artifact",
}

Path("reports/int8-preprocessing-investigation.json").write_text(
    json.dumps(report, indent=2)
)

print("PASS: Independent offline scores regenerated")
