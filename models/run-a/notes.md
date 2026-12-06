# Threshold Calibration and Evaluation

Author: Tariq Hussain

## 1. Lowest incident recall

The measured lowest recall is memory_leak: 0.8524.

Memory leaks are particularly difficult to detect during their early
stages because the injected memory increase begins at zero and rises
gradually. Early windows can resemble normal telemetry.

## 2. CPU spike false negatives

Windows containing only one to three anomalous minutes near incident
boundaries may remain below the reconstruction-error threshold because
the error is averaged across all 32 time steps and four features.

## 3. Threshold sensitivity

| Metric | P99.5 | P99.0 |
|---|---:|---:|
| Threshold | 0.271461 | 0.252833 |
| Precision | 0.983061 | 0.961131 |
| Recall | 0.943670 | 0.947735 |
| F1 | 0.962963 | 0.954386 |
| False positive rate | 0.003363 | 0.007926 |
| False positives | 28 | 66 |
| False negatives | 97 | 90 |

Lowering the threshold increases or preserves the number of detected
anomalies, but may also increase false alarms and alert fatigue.

The deployment calibration remains P99.5 as required by the laboratory.

## Reproducibility correction

Sensitivity evaluation is performed without overwriting the official
calibration or changing immutable MLflow run parameters.
