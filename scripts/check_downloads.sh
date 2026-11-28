#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/zbf/Desktop/codecode"
DATA_STORAGE="/mnt/data/asymstream_pi4_data"

echo "=== 1. Active Download Processes & Proxy Audit ==="
PIDS=$(pgrep -f "download_pi4_weights.sh|download_datasets.sh|curl .*hf-mirror|curl .*tum\.de|curl .*uni-bonn\.de|curl .*tue\.mpg\.de" || true)
if [[ -z "${PIDS}" ]]; then
  echo "(no active download processes)"
else
  for pid in ${PIDS}; do
    cmd=$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || echo "exited")
    proxy_vars=$(tr '\0' '\n' < "/proc/${pid}/environ" 2>/dev/null | grep -iE '^(http_proxy|https_proxy|all_proxy)=' || true)
    echo "PID ${pid}: ${cmd}"
    echo "   proxy env: ${proxy_vars:-NONE (clean zero-proxy)}"
  done
fi

echo ""
echo "=== 2. Disk Space ==="
df -h / /mnt/data

echo ""
echo "=== 3. In-Progress Checkpoints & Archives ==="
ls -lh "${ROOT_DIR}/checkpoints/pi4/" 2>/dev/null || true
find "${DATA_STORAGE}/_archives" -type f -exec ls -lh {} + 2>/dev/null || echo "(no active archives)"

echo ""
echo "=== 4. Recent Download Logs ==="
for logf in "${ROOT_DIR}/logs/download_pi4.log" "${ROOT_DIR}/logs/download_eval_academic.log" "${ROOT_DIR}/logs/download_pointodyssey.log" "${ROOT_DIR}/logs/download_pointodyssey_train.log"; do
  echo "--- $(basename "${logf}") ---"
  if [[ -f "${logf}" ]]; then
    tr '\r' '\n' < "${logf}" | grep -v '^[[:space:]]*$' | tail -n 5 || true
  else
    echo "(not created yet)"
  fi
done

echo ""
echo "=== 5. Extracted Dataset Readiness ==="
PYTHONNOUSERSITE=1 /home/zbf/miniconda3/envs/pi4_stream/bin/python "${ROOT_DIR}/scripts/check_datasets.py"
