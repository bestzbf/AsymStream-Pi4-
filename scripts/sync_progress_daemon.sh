#!/usr/bin/env bash
# Periodic CPU-only milestone sync daemon: checks 5090 (via 16T NAS + SSH) & 3090 progress
# every INTERVAL_SEC (default 20 min) and pushes to GitHub origin/main ONLY on completed milestones.
set -euo pipefail

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

ROOT="/home/zbf/Desktop/codecode"
PY="/home/zbf/miniconda3/envs/pi4_stream/bin/python"
INTERVAL_SEC="${INTERVAL_SEC:-1200}"
export PYTHONNOUSERSITE=1

cd "${ROOT}"
printf "[%s] [github-sync-daemon] started (interval=%ss)\n" "$(date '+%Y-%m-%d %H:%M:%S')" "${INTERVAL_SEC}"

while true; do
  if ! "${PY}" -u scripts/sync_progress_to_github.py --check-remote --push; then
    printf "[%s] [github-sync-daemon] sync attempt failed; will retry after %ss\n" "$(date '+%Y-%m-%d %H:%M:%S')" "${INTERVAL_SEC}"
  fi
  sleep "${INTERVAL_SEC}"
done
