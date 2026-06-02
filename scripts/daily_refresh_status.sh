#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${SESSION_NAME:-quant_daily_refresh}"
LAUNCHD_LABEL="${LAUNCHD_LABEL:-com.keke.quant-ai-etf-daily-refresh}"

if launchctl print "gui/$(id -u)/${LAUNCHD_LABEL}" >/dev/null 2>&1; then
  echo "daily refresh loop is running via launchd: ${LAUNCHD_LABEL}"
  launchctl print "gui/$(id -u)/${LAUNCHD_LABEL}" | sed -n '1,24p'
elif command -v tmux >/dev/null 2>&1 && tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  echo "daily refresh loop is running in tmux session: ${SESSION_NAME}"
  tmux capture-pane -pt "${SESSION_NAME}" -S -30
else
  echo "daily refresh loop is not running: ${SESSION_NAME}"
fi
