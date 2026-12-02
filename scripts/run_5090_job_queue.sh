#!/usr/bin/env bash
# Ordered (config:dataset) single-GPU job queue for weidian-5090 (local outputs + 16T sync).
# Usage:
#   GPU_ID=0 JOBS="configs/ablations/row5g_asymstream_pose_gcr.yaml:tapvid3d_pstudio ..." bash scripts/run_5090_job_queue.sh
set -euo pipefail

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY_BIN="${PY_BIN:-/home/v6-5090/.conda/envs/pi4_stream/bin/python}"
GPU_ID="${GPU_ID:-0}"
JOBS="${JOBS:?JOBS list of config:dataset pairs is required}"
DATA_ROOT="${DATA_ROOT:-/media/f/zbf/asymstream_pi4_data}"
LOCAL_OUT="${LOCAL_OUT:-${ROOT}/outputs/worker_gpu${GPU_ID}}"
SHARED_OUT="${SHARED_OUT:-/media/f/zbf/shared_results/weidian-5090-gpu${GPU_ID}}"
WAIT_FOR_SYNC="${WAIT_FOR_SYNC:-1}"

export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

log() {
  printf "[%s] [GPU %s] %s\n" "$(date '+%Y-%m-%d %H:%M:%S')" "${GPU_ID}" "$*"
}

wait_for_marker() {
  local marker="$1"
  local label="$2"
  while [[ ! -f "${marker}" ]]; do
    log "Waiting for ${label} sync marker (${marker})..."
    sleep 60
  done
}

cd "${ROOT}"
mkdir -p "${LOCAL_OUT}" "${SHARED_OUT}"

for job in ${JOBS}; do
  cfg="${job%%:*}"
  ds="${job#*:}"
  split="test"
  if [[ -z "${cfg}" || -z "${ds}" || "${cfg}" == "${job}" ]]; then
    log "[ERROR] Invalid job spec '${job}' (expected config:dataset)"
    exit 1
  fi

  if [[ "${WAIT_FOR_SYNC}" == "1" ]]; then
    if [[ "${ds}" == "pointodyssey" ]]; then
      wait_for_marker "${DATA_ROOT}/pointodyssey/test/.sync_done" "pointodyssey/test"
    elif [[ "${ds}" == tapvid3d_* ]]; then
      sub="${ds#tapvid3d_}"
      wait_for_marker "${DATA_ROOT}/tapvid3d/${sub}/.sync_done" "tapvid3d/${sub}"
    else
      wait_for_marker "${DATA_ROOT}/${ds}/.sync_done" "${ds}"
    fi
  fi

  cfg_stem="$(basename "${cfg}" .yaml)"
  out_json="${LOCAL_OUT}/${ds}/${cfg_stem}_${ds}_${split}_results.json"
  if [[ -f "${out_json}" ]]; then
    log "[SKIP] Already finished: ${out_json}"
    mkdir -p "${SHARED_OUT}/${ds}"
    rsync -rtW --no-perms --no-owner --no-group "${LOCAL_OUT}/${ds}/" "${SHARED_OUT}/${ds}/"
    continue
  fi

  log "[START] config=${cfg_stem} dataset=${ds} split=${split}"
  "${PY_BIN}" -u scripts/run_eval.py \
    --config "${cfg}" \
    --dataset "${ds}" \
    --split "${split}" \
    --data-root "${DATA_ROOT}" \
    --override "output_dir=${LOCAL_OUT}"

  mkdir -p "${SHARED_OUT}/${ds}"
  rsync -rtW --no-perms --no-owner --no-group "${LOCAL_OUT}/${ds}/" "${SHARED_OUT}/${ds}/"
  log "[DONE] Synced ${cfg_stem}/${ds} -> ${SHARED_OUT}/${ds}/"
done

log "All queued jobs completed cleanly."
