#!/usr/bin/env bash
set -euo pipefail

project_dir="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$project_dir"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

if command -v conda >/dev/null 2>&1; then
  set +u
  eval "$(conda shell.bash hook)"
  conda activate ai_quant
  set -u
else
  echo "conda command not found. Activate ai_quant before running this script."
  exit 1
fi

python -m src.modeling.build_dataset
python -m src.modeling.train_baselines
python -m src.modeling.train_lightgbm
python -m src.modeling.predict
python -m src.factor_analysis.run_factor_analysis
python -m src.backtest.run_backtest
python -m src.backtest.cost_sensitivity
