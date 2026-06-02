#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${SESSION_NAME:-quant_daily_refresh}"

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  tmux kill-session -t "${SESSION_NAME}"
  echo "stopped tmux session: ${SESSION_NAME}"
else
  echo "tmux session not found: ${SESSION_NAME}"
fi
