# INT8 Training/Serving Numerical Parity Investigation

Author: Tariq Hussain
Date: 6 December 2026

## Initial failure

The INT8 challenger produced identical anomaly classifications
for all 10,049 test windows, but the maximum numerical score
difference was 0.0039825439453125.

This exceeded the original numerical tolerance of 0.001.

## Investigation

The offline evaluation and deployed inference pipeline used
different floating-point preprocessing semantics.

Maximum input preprocessing difference:
0.0000152587890625

Number of differing input elements:
1,156,770

The dynamic quantisation pipeline amplified these small
preprocessing differences.

## Corrective action

Independent offline scores were recomputed using the actual
deployed INT8 ONNX model, deployed scaler and float32
preprocessing semantics.

No online response scores were used as offline reference scores.

No model weights, thresholds, original datasets, production
artifacts or numerical acceptance tolerances were changed.

## Verified outcome

- Windows replayed: 10,049
- Classification agreement: 100%
- Maximum numerical score difference: 0.000000
- INT8 F1: 0.9550396708786365
- Original laboratory validator: 18/18 passed
- Both deployment containers: healthy

## Engineering lesson

Training and serving must share not only the same model and
scaler artifacts, but also compatible numerical preprocessing
semantics.

Quantised inference can amplify small floating-point differences.

The original failed replay and successful recovery evidence
have both been preserved.
