#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SESSION_NAME="${SESSION_NAME:-quant_daily_refresh}"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is not installed."
  exit 1
fi

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  echo "tmux session already running: ${SESSION_NAME}"
  echo "Attach with: tmux attach -t ${SESSION_NAME}"
  exit 0
fi

mkdir -p "${PROJECT_ROOT}/logs"
tmux new-session -d -s "${SESSION_NAME}" \
  "cd ${PROJECT_ROOT} && bash scripts/run_daily_refresh_loop.sh 2>&1 | tee -a logs/daily_refresh_loop.log"

echo "daily refresh loop started in tmux session: ${SESSION_NAME}"
echo "attach: tmux attach -t ${SESSION_NAME}"
echo "stop:   bash scripts/stop_daily_refresh_tmux.sh"
echo "log:    tail -f ${PROJECT_ROOT}/logs/daily_refresh_loop.log"
