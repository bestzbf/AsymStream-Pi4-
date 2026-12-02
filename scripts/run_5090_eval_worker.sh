#!/usr/bin/env bash
# Generic single-GPU evaluation worker for weidian-5090 (writes locally, syncs JSONs to 16T).
set -euo pipefail

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY_BIN="${PY_BIN:-/home/v6-5090/.conda/envs/pi4_stream/bin/python}"
GPU_ID="${GPU_ID:-0}"
CONFIG="${CONFIG:?CONFIG path is required}"
DATA_ROOT="${DATA_ROOT:-/media/f/zbf/asymstream_pi4_data}"
LOCAL_OUT="${LOCAL_OUT:-${ROOT}/outputs/worker_gpu${GPU_ID}}"
SHARED_OUT="${SHARED_OUT:-/media/f/zbf/shared_results/weidian-5090-gpu${GPU_ID}}"
DATASETS="${DATASETS:-bonn tum_dynamics sintel tapvid3d_pstudio pointodyssey}"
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

for ds in ${DATASETS}; do
  split="test"
  if [[ "${ds}" == "pointodyssey" ]]; then
    if [[ "${WAIT_FOR_SYNC}" == "1" ]]; then
      wait_for_marker "${DATA_ROOT}/pointodyssey/test/.sync_done" "pointodyssey/test"
    fi
  elif [[ "${ds}" == tapvid3d_* ]]; then
    sub="${ds#tapvid3d_}"
    if [[ "${WAIT_FOR_SYNC}" == "1" ]]; then
      wait_for_marker "${DATA_ROOT}/tapvid3d/${sub}/.sync_done" "tapvid3d/${sub}"
    fi
  else
    if [[ "${WAIT_FOR_SYNC}" == "1" ]]; then
      wait_for_marker "${DATA_ROOT}/${ds}/.sync_done" "${ds}"
    fi
  fi

  cfg_stem="$(basename "${CONFIG}" .yaml)"
  out_json="${LOCAL_OUT}/${ds}/${cfg_stem}_${ds}_${split}_results.json"
  if [[ -f "${out_json}" ]]; then
    log "[SKIP] Already finished: ${out_json}"
    mkdir -p "${SHARED_OUT}/${ds}"
    rsync -rtW --no-perms --no-owner --no-group "${LOCAL_OUT}/${ds}/" "${SHARED_OUT}/${ds}/"
    continue
  fi

  log "[START] config=${cfg_stem} dataset=${ds} split=${split}"
  "${PY_BIN}" -u scripts/run_eval.py \
    --config "${CONFIG}" \
    --dataset "${ds}" \
    --split "${split}" \
    --data-root "${DATA_ROOT}" \
    --override "output_dir=${LOCAL_OUT}"

  mkdir -p "${SHARED_OUT}/${ds}"
  rsync -rtW --no-perms --no-owner --no-group "${LOCAL_OUT}/${ds}/" "${SHARED_OUT}/${ds}/"
  log "[DONE] Synced ${ds} results -> ${SHARED_OUT}/${ds}/"
done

log "All assigned datasets completed for $(basename "${CONFIG}" .yaml)."
