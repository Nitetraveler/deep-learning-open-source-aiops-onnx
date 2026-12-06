# Deep Learning Open Source Perspective

## From PyTorch Training to a Containerised ONNX Anomaly Detector

**Author: Tariq Hussain**

**Completed: 6 December 2026**

**Environment: Ubuntu 24.04 LTS**

![Tasks](https://img.shields.io/badge/Main_Tasks-8%2F8-brightgreen)
![Challenge](https://img.shields.io/badge/Challenge-7%2F7-brightgreen)
![Validation](https://img.shields.io/badge/Validation-25%2F25-brightgreen)
![Graphics](https://img.shields.io/badge/Graphics-30%2F30-blue)

## Executive Summary

End-to-end AIOps anomaly detection using PyTorch, Dense and LSTM
autoencoders, ONNX Runtime, INT8 quantisation, MLflow, FastAPI,
Docker, Prometheus and blue/green deployment.

![Architecture](portfolio/01-system-architecture.png)

## Final Technical Acceptance

| Requirement | Result |
|---|---|
| Main laboratory | 8/8 PASS |
| Challenge | 7/7 PASS |
| Original validator | 18/18 PASS |
| Challenge validator | 7/7 PASS |
| Engineering graphics | 30/30 |
| Production and challenger health | PASS |

## Dataset

- 20,160 synthetic telemetry observations
- 1,350 anomalous minutes
- 1,722 anomalous test windows
- Four telemetry features
- Train-only standardisation
- Window dimensions: 32 x 4

![Telemetry](portfolio/02-telemetry-cpu_pct.png)
![Anomaly distribution](portfolio/06-anomaly-distribution.png)

## Model Comparison

| Model | Parameters | F1 |
|---|---:|---:|
| Dense A | 18,704 | 0.962963 |
| Dense B | 17,156 | 0.957321 |
| LSTM FP32 | 11,924 | 0.955679 |
| LSTM INT8 | 11,924 before quantisation | 0.955040 |

![Training](portfolio/11-training-run-a.png)
![Model comparison](portfolio/15-f1-comparison.png)
![ROC curves](portfolio/20-roc-curves.png)

## INT8 Quantisation

- FP32 model: 52,047 bytes
- INT8 model: 22,312 bytes
- Size reduction: 57.13%
- FP32 latency: 0.093539 ms
- INT8 latency: 0.121901 ms

The INT8 candidate passed the accuracy condition but failed
the latency condition. The dense champion was retained.

![Compression](portfolio/23-int8-compression.png)
![Latency](portfolio/24-inference-latency.png)

## Blue/Green Deployment

| Property | Champion | Challenger |
|---|---|---|
| Registry version | 1 | 4 |
| Architecture | Dense FP32 | LSTM INT8 |
| Port | 8000 | 8002 |
| Replay windows | 10,049 | 10,049 |
| Flag agreement | 100% | 100% |
| Maximum score difference | 0.0003662 | 0.000000 |
| Health | Healthy | Healthy |

![Deployment](portfolio/29-blue-green-deployment.png)

## Production Performance

- 2,000 HTTP requests
- Concurrency: 8
- Failed requests: 0
- Throughput: 619.27 requests/second
- Mean response time: 12.918 ms
- P95: 19 ms
- P99: 21 ms

![HTTP performance](portfolio/25-http-latency-percentiles.png)

## Fault Investigation

Missing model artifacts and contaminated scaler configurations
were deliberately tested in isolated containers.

An additional INT8 preprocessing precision discrepancy was
diagnosed and corrected through independent offline scoring.

The original numerical acceptance tolerance was preserved.

![Recovery](portfolio/27-int8-parity-recovery.png)

## Repository Contents

- src/: training, evaluation, quantisation and registry tools
- data/: synthetic datasets and feature engineering artifacts
- models/: trained models and deployment bundles
- service/: champion inference application
- service-green/: INT8 challenger application
- samples/: API requests
- evidence/: execution logs and validation
- reports/: technical investigations and measured results
- portfolio/: 30 engineering graphics
- docs/: architecture and reproduction documentation
- backups/: MLflow SQLite backup
- mlruns/: MLflow artifacts

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Reproduction](docs/REPRODUCTION.md)
- [Security](docs/SECURITY.md)
- [MLflow recovery](docs/MLFLOW-RECOVERY.md)
- [Complete graphics gallery](portfolio/README.md)
- [Numerical recovery](reports/int8-parity-root-cause.md)
- [Main validation](evidence/validation-after-challenge.log)
- [Challenge validation](evidence/challenge-final-validation.log)

## Limitations

The dataset is synthetic. Results are specific to the tested
CPU, runtime configuration and workload.

The test dataset participates in model selection, so independent
generalisation requires a separate untouched evaluation dataset.

MLflow database recovery may require artifact path migration.

## Author

**Tariq Hussain**

Deep Learning | AIOps | MLOps | ONNX | Docker

![Final acceptance](portfolio/30-final-acceptance.png)
