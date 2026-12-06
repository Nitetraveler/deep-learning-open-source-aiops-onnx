"""Download and verify a registry-selected deployment bundle."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import mlflow
import onnx
from mlflow import MlflowClient

p = argparse.ArgumentParser()
p.add_argument(
    "--alias",
    choices=["champion", "challenger"],
    default="champion",
)
args = p.parse_args()

client = MlflowClient()

version = client.get_model_version_by_alias(
    "aiops-window-ae", args.alias
)

variant = version.tags.get("variant", "fp32")
bundle_path = version.tags["bundle_path"]

cache = Path("models/registry-cache").resolve()
cache.mkdir(parents=True, exist_ok=True)

destination = tempfile.mkdtemp(
    prefix=f"{args.alias}-v{version.version}-",
    dir=cache,
)

downloaded = Path(
    mlflow.artifacts.download_artifacts(
        run_id=version.run_id,
        artifact_path=bundle_path,
        dst_path=destination,
    )
)

manifest = json.loads(
    (downloaded / "manifest.json").read_text()
)

assert manifest["run_id"] == version.run_id
assert manifest["variant"] == variant

required = {
    "ae.onnx",
    "scaler.json",
    "threshold.json",
    "model_config.json",
    "test_scores.npy",
}

assert required.issubset(manifest["files"])

for filename, expected in manifest["files"].items():
    actual = hashlib.sha256(
        (downloaded / filename).read_bytes()
    ).hexdigest()

    assert actual == expected, f"Checksum mismatch: {filename}"

cfg = json.loads(
    (downloaded / "model_config.json").read_text()
)

assert cfg["run_id"] == version.run_id
assert cfg["variant"] == variant

onnx.checker.check_model(
    onnx.load(str(downloaded / "ae.onnx"))
)

print(
    f"{args.alias}: version={version.version} "
    f"run={version.run_id} variant={variant}",
    file=sys.stderr,
)

print(str(downloaded))
