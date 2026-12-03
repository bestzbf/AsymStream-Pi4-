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
MAX_LOCAL_GB="${MAX_LOCAL_GB:-95}"
MIN_ROOT_FREE_GB="${MIN_ROOT_FREE_GB:-25}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-2}"
FAST_TRACKER="${FAST_TRACKER:-1}"
FAST_TRACKER_CHUNK="${FAST_TRACKER_CHUNK:-256}"
THREADS_PER_WORKER="${THREADS_PER_WORKER:-4}"
PI4_PATCHED_SRC="${PI4_PATCHED_SRC:-}"

export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${THREADS_PER_WORKER}"
export MKL_NUM_THREADS="${THREADS_PER_WORKER}"
export OPENBLAS_NUM_THREADS="${THREADS_PER_WORKER}"
export NUMEXPR_NUM_THREADS="${THREADS_PER_WORKER}"
if [[ -n "${PI4_PATCHED_SRC}" && -d "${PI4_PATCHED_SRC}" ]]; then
  export PYTHONPATH="${PI4_PATCHED_SRC}:${PYTHONPATH:-}"
fi
# Route any future model/HF/torch caches onto the 5.2T NAS rather than local NVMe (<100 GiB cap)
mkdir -p /media/f/zbf/.cache/huggingface /media/f/zbf/.cache/torch
export HF_HOME="/media/f/zbf/.cache/huggingface"
export TORCH_HOME="/media/f/zbf/.cache/torch"

log() {
  printf "[%s] [GPU %s] %s\n" "$(date '+%Y-%m-%d %H:%M:%S')" "${GPU_ID}" "$*"
}

enforce_disk_budget() {
  local used_mib used_gb free_gb
  used_mib="$(du -sBM /mnt/zbf "${HOME}/.conda/envs/pi4_stream" "${HOME}/.cache/torch" "${HOME}/.cache/huggingface" "${HOME}/.triton" 2>/dev/null | awk '{gsub(/M/,"",$1); s+=$1} END{print s+0}')"
  used_gb=$(( (used_mib + 1023) / 1024 ))
  free_gb="$(df -BG --output=avail / 2>/dev/null | tail -n 1 | tr -dc '0-9')"
  log "[DISK] project_local=${used_gb}GiB (${used_mib}MiB, cap=${MAX_LOCAL_GB}GiB), root_free=${free_gb}GiB (min=${MIN_ROOT_FREE_GB}GiB)"
  if [[ "${used_gb:-0}" -gt "${MAX_LOCAL_GB}" ]]; then
    log "[ABORT] Local NVMe project usage (${used_gb}GiB) exceeds hard cap (${MAX_LOCAL_GB}GiB < 100GiB)."
    exit 2
  fi
  if [[ "${free_gb:-0}" -lt "${MIN_ROOT_FREE_GB}" ]]; then
    log "[ABORT] Root NVMe free space (${free_gb}GiB) below safety floor (${MIN_ROOT_FREE_GB}GiB)."
    exit 2
  fi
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
      sub="${sub%_minival}"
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

  log "[START] config=${cfg_stem} dataset=${ds} split=${split} workers=${WORKERS_PER_GPU} fast_tracker=${FAST_TRACKER} omp=${THREADS_PER_WORKER}"
  enforce_disk_budget

  extra_args=()
  if [[ "${FAST_TRACKER}" == "1" ]]; then
    extra_args+=(--fast-tracker --fast-tracker-chunk "${FAST_TRACKER_CHUNK}")
  fi

  # Use multi-worker sharding on datasets with >= 12 sequences to saturate RTX 5090 32G/600W
  eff_workers="${WORKERS_PER_GPU}"
  if [[ "${ds}" == "bonn" || "${ds}" == "tum_dynamics" || "${ds}" == "tum_long" ]]; then
    eff_workers=1
  fi

  if [[ "${eff_workers}" -le 1 ]]; then
    "${PY_BIN}" -u scripts/run_eval.py \
      --config "${cfg}" \
      --dataset "${ds}" \
      --split "${split}" \
      --data-root "${DATA_ROOT}" \
      "${extra_args[@]}" \
      --override "output_dir=${LOCAL_OUT}"
  else
    pids=()
    for ((s=0; s<eff_workers; s++)); do
      shard_json="${LOCAL_OUT}/${ds}/${cfg_stem}_${ds}_${split}_shard${s}of${eff_workers}_results.json"
      if [[ -f "${shard_json}" ]]; then
        log "[SKIP-SHARD] ${s}/${eff_workers} already exists: ${shard_json}"
        continue
      fi
      "${PY_BIN}" -u scripts/run_eval.py \
        --config "${cfg}" \
        --dataset "${ds}" \
        --split "${split}" \
        --data-root "${DATA_ROOT}" \
        --shard-idx "${s}" \
        --num-shards "${eff_workers}" \
        "${extra_args[@]}" \
        --override "output_dir=${LOCAL_OUT}" &
      pids+=($!)
    done
    failed=0
    if (( ${#pids[@]} > 0 )); then
      for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then
          failed=1
        fi
      done
    fi
    if [[ "${failed}" -ne 0 ]]; then
      log "[ERROR] One or more shard workers failed for ${cfg_stem}/${ds}"
      exit 1
    fi
    "${PY_BIN}" -u scripts/run_eval.py \
      --config "${cfg}" \
      --dataset "${ds}" \
      --split "${split}" \
      --data-root "${DATA_ROOT}" \
      --merge-shards "${eff_workers}" \
      --cleanup-shards \
      "${extra_args[@]}" \
      --override "output_dir=${LOCAL_OUT}"
  fi

  mkdir -p "${SHARED_OUT}/${ds}"
  rsync -rtW --no-perms --no-owner --no-group "${LOCAL_OUT}/${ds}/" "${SHARED_OUT}/${ds}/"
  log "[DONE] Synced ${cfg_stem}/${ds} -> ${SHARED_OUT}/${ds}/"
done

log "All queued jobs completed cleanly."
