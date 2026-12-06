"""Export to ONNX, validate graph, check parity, benchmark and register."""
import argparse, json, os, time
import numpy as np
import onnx
import onnxruntime as ort
import torch
import mlflow
from mlflow.models import infer_signature
from model import build_model

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True)
p.add_argument("--registered-name", default="aiops-window-ae")
p.add_argument("--arch", choices=["dense", "lstm"], default=None)
args = p.parse_args()
torch.set_num_threads(1)

cfg = json.load(open(f"{args.model_dir}/model_config.json"))
arch = args.arch or cfg.get("arch", "dense")
assert arch == cfg.get("arch", "dense"), "Architecture/config mismatch"
model = build_model(arch, cfg["window"], cfg["n_features"], cfg["hidden"], cfg["bottleneck"])
model.load_state_dict(torch.load(f"{args.model_dir}/ae.pt", weights_only=True))
model.eval()
onnx_path = f"{args.model_dir}/ae.onnx"

dummy = torch.zeros(1, cfg["window"], cfg["n_features"])

torch.onnx.export(
    model, dummy, onnx_path,
    input_names=["window"],
    output_names=["reconstruction"],
    dynamic_axes={
        "window": {0: "batch"},
        "reconstruction": {0: "batch"},
    },
    opset_version=17,
    do_constant_folding=True,
)

m = onnx.load(onnx_path)
onnx.checker.check_model(m)

dims = [
    d.dim_param or d.dim_value
    for d in m.graph.input[0].type.tensor_type.shape.dim
]

print(f"onnx file: {onnx_path} ({os.path.getsize(onnx_path)/1024:.1f} KiB) opset={m.opset_import[0].version}")
print(f"input '{m.graph.input[0].name}' dims={dims}")
print(f"ops: {sorted({n.op_type for n in m.graph.node})}")

so = ort.SessionOptions()
so.intra_op_num_threads = 1

sess = ort.InferenceSession(
    onnx_path,
    sess_options=so,
    providers=["CPUExecutionProvider"],
)

X = np.load("data/windows.npz")["X_test"][:512]

with torch.no_grad():
    t_out = model(torch.from_numpy(X)).numpy()

o_out = sess.run(None, {"window": X})[0]
max_diff = float(np.abs(t_out - o_out).max())

print(f"parity: max |torch - onnxruntime| = {max_diff:.2e}")

assert max_diff < 1e-4, "PARITY FAILURE"


def bench(fn, iters):
    for _ in range(20):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1000


def torch_run(x):
    with torch.inference_mode():
        return model(x)


x1, x256 = X[:1], X[:256]
tx1, tx256 = torch.from_numpy(x1), torch.from_numpy(x256)

res = {
    "torch_ms_b1": bench(lambda: torch_run(tx1), 2000),
    "ort_ms_b1": bench(lambda: sess.run(None, {"window": x1}), 2000),
    "torch_ms_b256": bench(lambda: torch_run(tx256), 200),
    "ort_ms_b256": bench(lambda: sess.run(None, {"window": x256}), 200),
}

for k, v in res.items():
    print(f"  {k:14s} {v:8.4f} ms")

report = {
    **res,
    "onnx_max_abs_diff": max_diff,
    "onnx_bytes": os.path.getsize(onnx_path),
    "speedup_b1": res["torch_ms_b1"] / res["ort_ms_b1"],
    "speedup_b256": res["torch_ms_b256"] / res["ort_ms_b256"],
}

with open(f"{args.model_dir}/onnx-benchmark.json", "w") as f:
    json.dump(report, f, indent=2)

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

with mlflow.start_run(run_id=cfg["run_id"]):
    mlflow.log_metrics({"onnx_max_abs_diff": max_diff, **res})
    mlflow.onnx.log_model(
        onnx_model=m,
        artifact_path="onnx_model",
        signature=infer_signature(X[:5], o_out[:5]),
        pip_requirements=["onnxruntime==1.18.1", "onnx==1.16.1"],
        registered_model_name=args.registered_name,
    )

print("exported, logged and registered")
