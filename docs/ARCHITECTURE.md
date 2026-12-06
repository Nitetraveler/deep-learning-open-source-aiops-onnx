# Architecture

Author: Tariq Hussain

Telemetry -> Chronological split -> Train-only scaler ->
Sliding windows -> PyTorch autoencoders -> Threshold calibration ->
ONNX export -> MLflow registry -> Conditional promotion ->
Containerised inference -> Prometheus and replay.

Deployment bundles contain the model, scaler, threshold,
configuration, offline scores and SHA256 manifest.

Champion: Dense FP32, version 1, port 8000.
Challenger: LSTM INT8, version 4, port 8002.

API endpoints: /health, /score, /score_batch and /metrics.

Input dimensions: 32 time steps by four features.

![Architecture](../portfolio/01-system-architecture.png)
