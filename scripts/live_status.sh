#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${SESSION_NAME:-quant_live}"

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  echo "live system is running in tmux session: ${SESSION_NAME}"
  tmux capture-pane -pt "${SESSION_NAME}" -S -30
else
  echo "live system is not running: ${SESSION_NAME}"
fi
