# Fault Drill 1 — Missing Model Artifact

Author: Tariq Hussain

Root cause: MODEL_DIR pointed to /app/missing, where ae.onnx
does not exist.

The isolated container exited unsuccessfully with a missing
model error.

Remediation: Restore the correct model directory and verify
artifact availability before deployment.

The production champion remained unchanged.
