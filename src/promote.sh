#!/usr/bin/env bash
set -euo pipefail

python - "$@" <<'PY'
import json
import sys
from pathlib import Path
from mlflow import MlflowClient

client = MlflowClient()
name = "aiops-window-ae"

incumbent = client.get_model_version_by_alias(
    name, "champion"
)

candidate_version = (
    sys.argv[1] if len(sys.argv) > 1
    else Path("reports/int8-candidate-version.txt").read_text().strip()
)

candidate = client.get_model_version(name, candidate_version)


def metrics(version):
    run = client.get_run(version.run_id)
    variant = version.tags.get("variant", "fp32")

    if variant == "int8":
        f1 = run.data.metrics["f1_int8"]
        latency = run.data.metrics["ort_ms_b1_int8"]
    else:
        f1 = run.data.metrics["f1"]
        latency = run.data.metrics["ort_ms_b1"]

    return {
        "version": version.version,
        "run_id": version.run_id,
        "variant": variant,
        "f1": f1,
        "ort_ms_b1": latency,
    }


old = metrics(incumbent)
new = metrics(candidate)

f1_pass = new["f1"] >= old["f1"] - 0.01
latency_pass = new["ort_ms_b1"] < old["ort_ms_b1"]

if f1_pass and latency_pass:
    client.set_registered_model_alias(
        name, "champion", candidate.version
    )
    decision = "promoted"
else:
    client.set_registered_model_alias(
        name, "challenger", candidate.version
    )
    decision = "retained_incumbent"

report = {
    "incumbent": old,
    "candidate": new,
    "minimum_f1": old["f1"] - 0.01,
    "f1_condition_pass": f1_pass,
    "latency_condition_pass": latency_pass,
    "decision": decision,
    "champion_version": client.get_model_version_by_alias(
        name, "champion"
    ).version,
}

Path("reports/promotion-decision.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("PASS: Conditional promotion policy executed")
PY
