# Usage: source ~/dl-aiops/env.sh
cd "$HOME/dl-aiops" || return
source "$HOME/dl-aiops/.venv/bin/activate"

export TORCH_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

if curl -sf http://127.0.0.1:5000/health >/dev/null 2>&1
then
    export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
else
    export MLFLOW_TRACKING_URI="sqlite:///$HOME/dl-aiops/mlflow.db"
fi

echo "venv: $(python -V)"
echo "MLFLOW_TRACKING_URI=$MLFLOW_TRACKING_URI"
