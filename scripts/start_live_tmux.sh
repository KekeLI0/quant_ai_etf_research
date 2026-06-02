#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SESSION_NAME="${SESSION_NAME:-quant_live}"
LIVE_ARGS="$*"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is not installed. Install it with: brew install tmux"
  exit 1
fi

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  echo "tmux session already running: ${SESSION_NAME}"
  echo "Attach with: tmux attach -t ${SESSION_NAME}"
  exit 0
fi

mkdir -p "${PROJECT_ROOT}/logs"
if command -v caffeinate >/dev/null 2>&1; then
  live_prefix="caffeinate -dimsu"
else
  live_prefix=""
fi
tmux new-session -d -s "${SESSION_NAME}" \
  "cd ${PROJECT_ROOT} && ${live_prefix} bash scripts/run_live_system.sh ${LIVE_ARGS} 2>&1 | tee -a logs/live_system.log"

echo "live system started in tmux session: ${SESSION_NAME}"
echo "attach: tmux attach -t ${SESSION_NAME}"
echo "stop:   bash scripts/stop_live_tmux.sh"
echo "log:    tail -f ${PROJECT_ROOT}/logs/live_system.log"
