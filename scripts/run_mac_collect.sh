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
  echo "conda command not found. Please activate ai_quant before running this script."
  exit 1
fi

python -m src.data_collector.fetch_trade_calendar
python -m src.data_collector.fetch_daily_data --start 20210101 --end auto
python -m src.data_collector.fetch_realtime_snapshot --once
