# Reproduction Guide

Author: Tariq Hussain

Ubuntu 24.04, Python 3.12 and Docker are required.

Clone into ~/dl-aiops.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install pip==24.1.2 setuptools==70.3.0 wheel
    pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt -c constraints.txt
    pip install matplotlib==3.9.2
    pip check

Reproduction stages:

1. src/generate_data.py
2. src/features.py
3. src/train.py
4. src/evaluate.py
5. src/export_onnx.py
6. src/quantize_lstm.py
7. src/publish_bundles.py
8. src/promote.sh
9. src/resolve_champion.py
10. Container deployment and replay

Use --help for supported Python command options.

Build existing completed models:

    docker build -t aiops-ae:1.0 service/
    docker build -t aiops-ae:2.0-int8 service-green/

Deploy champion:

    docker run -d --name aiops-ae -p 127.0.0.1:8000:8000 --cpus 1 --memory 512m --read-only --tmpfs /tmp -e ORT_THREADS=1 aiops-ae:1.0

Deploy challenger:

    docker run -d --name aiops-ae-green -p 127.0.0.1:8002:8000 --cpus 1 --memory 512m --read-only --tmpfs /tmp -e ORT_THREADS=1 aiops-ae:2.0-int8

Replay:

    source env.sh
    python src/replay.py --model-dir models/run-a
    python src/replay.py --url http://127.0.0.1:8002 --model-dir models/green-deployed

Restore MLflow before running the complete original validator.

    ./validate.sh

Verify repository integrity:

    sha256sum -c evidence/SHA256SUMS

Use a separate working copy for retraining to preserve
the original completed artifacts and evidence.
