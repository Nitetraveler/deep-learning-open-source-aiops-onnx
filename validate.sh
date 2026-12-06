#!/usr/bin/env bash
source "$HOME/dl-aiops/env.sh" >/dev/null
MLF=http://127.0.0.1:5000
pass=0; fail=0
check() { local d="$1"; shift; if "$@" >/dev/null 2>&1; then echo "PASS  $d"; pass=$((pass+1)); else echo "FAIL  $d"; fail=$((fail+1)); fi; }

t_rows()     { [ "$(wc -l < data/telemetry.csv)" -eq 20161 ]; }
t_alias()    { curl -sf -G "$MLF/api/2.0/mlflow/registered-models/alias" --data-urlencode name=aiops-window-ae --data-urlencode alias=champion; }
t_versions() { curl -sf -G "$MLF/api/2.0/mlflow/model-versions/search" --data-urlencode "filter=name='aiops-window-ae'" | jq -e '.model_versions | length >= 2'; }
t_runs()     { curl -sf -X POST "$MLF/api/2.0/mlflow/runs/search" -H 'Content-Type: application/json' -d '{"experiment_ids":["1"]}' | jq -e '.runs | length >= 2'; }
t_healthy()  { [ "$(docker inspect -f '{{.State.Health.Status}}' aiops-ae)" = healthy ]; }
t_normal()   { curl -sf -X POST localhost:8000/score -H 'Content-Type: application/json' -d @samples/normal.json | jq -e '.is_anomaly == false'; }
t_spike()    { curl -sf -X POST localhost:8000/score -H 'Content-Type: application/json' -d @samples/cpu_spike.json | jq -e '.is_anomaly == true and .top_feature == "cpu_pct"'; }
t_422()      { [ "$(curl -s -o /dev/null -w '%{http_code}' -X POST localhost:8000/score -H 'Content-Type: application/json' -d @samples/bad_shape.json)" = 422 ]; }
t_metrics()  { curl -sf localhost:8000/metrics | grep -q '^anomaly_windows_scored_total [1-9]'; }
t_notorch()  { docker exec aiops-ae python -c "import importlib.util as u,sys; sys.exit(1 if u.find_spec('torch') else 0)"; }
t_parity()   { python src/replay.py --model-dir "$(python src/resolve_champion.py 2>/dev/null)"; }

check "T1 torch is CPU build"            python -c "import torch,sys; sys.exit(0 if torch.__version__.endswith('+cpu') else 1)"
check "T1 lock file and licence report"  test -s requirements.lock -a -s licenses.csv
check "T2 telemetry has 20160 rows"      t_rows
check "T2 windows shapes and labels"     python -c "import numpy as np,sys; d=np.load('data/windows.npz'); sys.exit(0 if d['X_test'].shape==(10049,32,4) and int(d['y_test'].sum())==1722 else 1)"
check "T3 run-a weights and config"      test -f models/run-a/ae.pt -a -f models/run-a/model_config.json
check "T4 run-a F1 >= 0.6 at p99.5"      python -c "import json,sys; t=json.load(open('models/run-a/threshold.json')); sys.exit(0 if t['f1']>=0.6 and t['percentile']==99.5 else 1)"
check "T5 ONNX model valid"              python -c "import onnx; onnx.checker.check_model(onnx.load('models/run-a/ae.onnx'))"
check "T6 MLflow server healthy"         curl -sf "$MLF/health"
check "T6 >= 2 tracked runs"             t_runs
check "T6 >= 2 registered versions"      t_versions
check "T6 champion alias set"            t_alias
check "T7 container healthy"             t_healthy
check "T7 image has no torch"            t_notorch
check "T7 normal window not flagged"     t_normal
check "T7 cpu spike flagged as cpu_pct"  t_spike
check "T7 bad shape returns 422"         t_422
check "T8 Prometheus metrics exported"   t_metrics
check "T8 serving parity on champion"    t_parity
echo "----"; echo "passed=$pass failed=$fail"
[ "$fail" -eq 0 ]
