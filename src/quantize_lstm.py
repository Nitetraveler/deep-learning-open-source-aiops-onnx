"""Quantise the LSTM and measure actual INT8 performance."""
import json
import time
from pathlib import Path

import mlflow
import numpy as np
import onnx
import onnxruntime as ort

from onnxruntime.quantization import quantize_dynamic, QuantType
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix
)

root = Path("models/run-c")
fp32 = root / "ae.onnx"
int8 = root / "ae.int8.onnx"

quantize_dynamic(
    str(fp32),
    str(int8),
    weight_type=QuantType.QInt8,
)

data = np.load("data/windows.npz")
Xv = data["X_val"]
Xt = data["X_test"]
y = data["y_test"]

so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1

results = {}

for name, path in [("fp32", fp32), ("int8", int8)]:
    m = onnx.load(str(path))
    onnx.checker.check_model(m)

    ops = sorted({n.op_type for n in m.graph.node})
    print(name, "operators:", ops)

    if name == "int8":
        assert any(
            "Integer" in op or "Quant" in op
            for op in ops
        ), "No quantised operators found"

    session = ort.InferenceSession(
        str(path),
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name

    def score(X):
        scores = []

        for i in range(0, len(X), 256):
            x = X[i:i+256]
            out = session.run(None, {input_name: x})[0]
            scores.extend(((out - x) ** 2).mean(axis=(1, 2)))

        return np.asarray(scores, dtype=np.float64)

    val = score(Xv)
    test = score(Xt)

    threshold = float(np.percentile(val, 99.5))
    pred = test > threshold

    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()

    x = Xt[:1]

    for _ in range(50):
        session.run(None, {input_name: x})

    start = time.perf_counter()

    for _ in range(2000):
        session.run(None, {input_name: x})

    latency = (time.perf_counter() - start) / 2000 * 1000

    result = {
        "bytes": path.stat().st_size,
        "ort_ms_b1": latency,
        "threshold": threshold,
        "percentile": 99.5,
        "f1": float(f1_score(y, pred)),
        "precision": float(precision_score(y, pred)),
        "recall": float(recall_score(y, pred)),
        "fpr": float(fp / (fp + tn)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "operators": ops,
    }

    results[name] = result

    np.save(root / f"test_scores_{name}.npy", test)
    np.save(root / f"val_scores_{name}.npy", val)

    (root / f"threshold_{name}.json").write_text(
        json.dumps(result, indent=2)
    )

    print(name, json.dumps(result, indent=2))

results["comparison"] = {
    "size_reduction_pct": 100 * (
        1 - results["int8"]["bytes"] / results["fp32"]["bytes"]
    ),
    "speedup": (
        results["fp32"]["ort_ms_b1"] /
        results["int8"]["ort_ms_b1"]
    ),
    "f1_change": results["int8"]["f1"] - results["fp32"]["f1"],
}

(root / "quantization-report.json").write_text(
    json.dumps(results, indent=2)
)

cfg = json.loads((root / "model_config.json").read_text())

with mlflow.start_run(run_id=cfg["run_id"]):
    for name in ("fp32", "int8"):
        r = results[name]

        mlflow.log_metrics({
            f"onnx_bytes_{name}": r["bytes"],
            f"ort_ms_b1_{name}": r["ort_ms_b1"],
            f"f1_{name}": r["f1"],
        })

    mlflow.log_artifact(str(int8))
    mlflow.log_artifact(str(root / "quantization-report.json"))
    mlflow.log_artifact(str(root / "threshold_int8.json"))

print("Comparison:", json.dumps(results["comparison"], indent=2))
print("PASS: INT8 quantisation and evaluation completed")
