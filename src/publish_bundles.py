"""Publish complete deployment bundles and register the INT8 variant."""
import hashlib
import json
import shutil
from pathlib import Path

import mlflow
import onnx
from mlflow import MlflowClient

client = MlflowClient()
name = "aiops-window-ae"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(run_dir, variant="fp32"):
    root = Path(run_dir)
    cfg = json.loads((root / "model_config.json").read_text())
    rid = cfg["run_id"]

    bundle = root / f"bundle-{variant}"
    bundle.mkdir(exist_ok=True)

    sources = {
        "ae.onnx": root / (
            "ae.int8.onnx" if variant == "int8" else "ae.onnx"
        ),
        "threshold.json": root / (
            "threshold_int8.json" if variant == "int8" else "threshold.json"
        ),
        "test_scores.npy": root / (
            "test_scores_int8.npy" if variant == "int8" else "test_scores.npy"
        ),
        "scaler.json": Path("data/scaler.json"),
    }

    for dest, source in sources.items():
        shutil.copy2(source, bundle / dest)

    cfg["variant"] = variant
    cfg.setdefault("arch", "dense")

    (bundle / "model_config.json").write_text(
        json.dumps(cfg, indent=2)
    )

    manifest = {
        "run_id": rid,
        "variant": variant,
        "files": {
            p.name: digest(p)
            for p in sorted(bundle.iterdir())
            if p.name != "manifest.json"
        },
    }

    (bundle / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    with mlflow.start_run(run_id=rid):
        mlflow.log_artifact("data/scaler.json")
        mlflow.log_artifacts(
            str(bundle),
            artifact_path=f"deployment/{variant}",
        )

        if variant == "int8":
            mlflow.onnx.log_model(
                onnx_model=onnx.load(str(bundle / "ae.onnx")),
                artifact_path="onnx_int8",
                pip_requirements=[
                    "onnx==1.16.1",
                    "onnxruntime==1.18.1",
                ],
                registered_model_name=name,
            )

    print("PASS: Published", rid, variant)

    return rid


for run in ("run-a", "run-b", "run-c"):
    publish(f"models/{run}")

rid = publish("models/run-c", "int8")

versions = client.search_model_versions(f"name='{name}'")

for v in versions:
    variant = "int8" if v.source.rstrip("/").endswith("/onnx_int8") else "fp32"

    client.set_model_version_tag(
        name, v.version, "variant", variant
    )

    client.set_model_version_tag(
        name, v.version, "bundle_path", f"deployment/{variant}"
    )

    print("Version:", v.version, "Variant:", variant, "Run:", v.run_id)

candidates = [
    v for v in versions
    if v.run_id == rid
    and v.source.rstrip("/").endswith("/onnx_int8")
]

assert len(candidates) >= 1

candidate = max(candidates, key=lambda v: int(v.version))

Path("reports/int8-candidate-version.txt").write_text(
    str(candidate.version) + "\n"
)

print("INT8 candidate version:", candidate.version)
print("PASS: All deployment bundles published")
