#!/usr/bin/env bash
# Automatically resume zbf-3090 Tier-2 paired pipeline + light-compute queue after scheduled pause.
set -euo pipefail

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

MAIN_ROOT="/home/zbf/Desktop/codecode"
WORKTREE="/home/zbf/Desktop/codecode-worktrees/tier2-paired-20261201"
PY="/home/zbf/miniconda3/envs/pi4_stream/bin/python"
RUN_DIR="${MAIN_ROOT}/outputs/tier2_paired_20261201"
NAS_CACHE_DIR="/home/zbf/16t/f/zbf/tier2_cache_20261201"
LOG_RESUME="${MAIN_ROOT}/logs/tier2_paired_20261201_resumed.log"
LOG_LIGHT="${MAIN_ROOT}/logs/run_3090_light_tasks.log"

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export CUDA_HOME="/home/zbf/cuda-12.1-local"
export PATH="/home/zbf/cuda-12.1-local/bin:${PATH}"

mkdir -p "${MAIN_ROOT}/logs"
printf "[%s] [3090-resume] Scheduled 10h pause complete; resuming Tier-2 pipeline...\n" \
  "$(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "${LOG_RESUME}"

if pgrep -f "[r]un_paired_refiner.py" >/dev/null 2>&1; then
  printf "[%s] [3090-resume] run_paired_refiner.py already running; skipping duplicate launch.\n" \
    "$(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "${LOG_RESUME}"
else
  cd "${WORKTREE}"
  "${PY}" -u "${WORKTREE}/scripts/run_paired_refiner.py" \
    --run-dir "${RUN_DIR}" \
    --data-root "/mnt/data/asymstream_pi4_data" \
    --gpu 0 \
    --previous-queue-lock "${MAIN_ROOT}/logs/.post_row2_pipeline.lock" \
    --teacher-reference "${MAIN_ROOT}/outputs/pointodyssey/row5g_asymstream_pose_gcr_pointodyssey_test_results.json" \
    >> "${LOG_RESUME}" 2>&1
  printf "[%s] [3090-resume] run_paired_refiner.py finished cleanly.\n" \
    "$(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "${LOG_RESUME}"
fi

# Sync full Tier-2 cache onto 16T NAS so weidian-5090 can reuse it with 0 B local disk cost.
if [[ -d "${RUN_DIR}/full/cache" && -d "/home/zbf/16t/f/zbf" ]]; then
  mkdir -p "${NAS_CACHE_DIR}"
  rsync -rtW --no-perms --no-owner --no-group "${RUN_DIR}/full/cache/" "${NAS_CACHE_DIR}/" \
    >> "${LOG_RESUME}" 2>&1 || true
  printf "[%s] [3090-resume] Synced Tier-2 cache -> %s\n" \
    "$(date '+%Y-%m-%d %H:%M:%S %Z')" "${NAS_CACHE_DIR}" | tee -a "${LOG_RESUME}"
fi

# Now run the ~12-15 min light-compute queue sequentially on RTX 3090.
cd "${MAIN_ROOT}"
printf "[%s] [3090-resume] Launching post-Tier2 light-compute queue...\n" \
  "$(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "${LOG_RESUME}"
exec bash "${MAIN_ROOT}/scripts/run_3090_light_tasks.sh" >> "${LOG_LIGHT}" 2>&1
