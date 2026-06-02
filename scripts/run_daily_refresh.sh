#!/usr/bin/env bash
set -euo pipefail

project_dir="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$project_dir"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

if [[ "${DISABLE_MARKET_DATA_PROXY:-1}" == "1" ]]; then
  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
fi

if command -v conda >/dev/null 2>&1; then
  set +u
  eval "$(conda shell.bash hook)"
  conda activate ai_quant
  set -u
else
  echo "conda command not found. Please activate ai_quant before running this script."
  exit 1
fi

python -m src.data_collector.fetch_daily_data --start 20210101 --end auto --force
python -m src.data_cleaning.build_clean_panel
python -m src.data_cleaning.validate_data_quality
python -m src.feature_engineering.build_factors
python -m src.labeling.build_labels
python -m src.modeling.build_dataset
python -m src.modeling.predict
python -m src.modeling.score_live_signals --model lightgbm --top-k 5
python -m src.paper_trading.evaluate_live_signals
