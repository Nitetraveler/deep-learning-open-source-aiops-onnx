# Dynamic INT8 Quantisation

Author: Tariq Hussain

Dynamic quantisation compresses eligible weights and uses
quantised execution operators where supported by ONNX Runtime.

The LSTM architecture contains sequence operations eligible for
dynamic quantisation.

The dense model uses Gemm operators. Gemm is not directly handled
by the default dynamic quantisation operator selection in the
pinned ONNX Runtime implementation. MatMul-based graphs or other
quantisation approaches may be required for those layers.

Compression does not guarantee faster inference. Runtime overhead,
operator support, batch size and CPU architecture affect performance.

FP32 and INT8 variants are measured independently. Each variant
uses a threshold calibrated from the normal validation dataset.

All measured results are stored in:
models/run-c/quantization-report.json
