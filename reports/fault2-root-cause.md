# Fault Drill 2 — Training/Serving Skew

Author: Tariq Hussain

Root cause: The inference scaler was fitted using all fourteen
days rather than the normal training period.

Impact: The service remained healthy but failed numerical
parity against the offline model.

Remediation: Version and deploy the training scaler, ONNX
model, threshold and model configuration together.

Health checks alone cannot detect training/serving skew.
