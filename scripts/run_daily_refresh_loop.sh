#!/usr/bin/env bash
set -euo pipefail

project_dir="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$project_dir"

mkdir -p logs data/paper_trading

run_after_hhmm="${RUN_AFTER_HHMM:-1610}"
sleep_seconds="${SLEEP_SECONDS:-900}"
stamp_file="${STAMP_FILE:-data/paper_trading/daily_refresh_last_run.txt}"

echo "starting daily refresh loop; run_after_hhmm=${run_after_hhmm}; sleep_seconds=${sleep_seconds}"

while true; do
  current_date="$(TZ=Asia/Shanghai date +%F)"
  current_hhmm="$(TZ=Asia/Shanghai date +%H%M)"
  weekday="$(TZ=Asia/Shanghai date +%u)"
  last_run=""
  if [[ -f "$stamp_file" ]]; then
    last_run="$(cat "$stamp_file")"
  fi

  if [[ "$weekday" -le 5 && "$current_hhmm" -ge "$run_after_hhmm" && "$last_run" != "$current_date" ]]; then
    echo "[$(TZ=Asia/Shanghai date '+%F %T')] running daily refresh for ${current_date}"
    if bash scripts/run_daily_refresh.sh; then
      echo "$current_date" > "$stamp_file"
      echo "[$(TZ=Asia/Shanghai date '+%F %T')] daily refresh ok"
    else
      echo "[$(TZ=Asia/Shanghai date '+%F %T')] daily refresh failed; will retry later"
    fi
  else
    echo "[$(TZ=Asia/Shanghai date '+%F %T')] daily refresh loop waiting"
  fi

  sleep "$sleep_seconds"
done
