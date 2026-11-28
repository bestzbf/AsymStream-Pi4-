#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

PY=/home/zbf/miniconda3/envs/pi4_stream/bin/python
ROOT=/home/zbf/Desktop/codecode

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

wait_for_gpu_free() {
  while pgrep -f "run_pointodyssey_test_suite.sh|run_eval.py" >/dev/null 2>&1; do
    log "[WAIT] Active benchmark still running on RTX 3090; waiting 60s before Tier-2 GPU work..."
    sleep 60
  done
}

count_pointodyssey_split() {
  local split="$1"
  local dir="${ROOT}/data/pointodyssey/${split}"
  if [[ -d "${dir}" ]]; then
    find "${dir}" -maxdepth 3 -name "anno.npz" | wc -l
  else
    echo 0
  fi
}

cache_optional_datasets() {
  wait_for_gpu_free
  log "[CACHE] Caching TUM RGB-D Dynamics (real_selfsup) -> outputs/tier2_cache/tum_selfsup"
  "${PY}" "${ROOT}/scripts/cache_tier2_features.py" \
    --dataset tum --max-frames 512 \
    --cache-dir "${ROOT}/outputs/tier2_cache/tum_selfsup"

  wait_for_gpu_free
  log "[CACHE] Caching Bonn RGB-D Dynamic (real_selfsup) -> outputs/tier2_cache/bonn_selfsup"
  "${PY}" "${ROOT}/scripts/cache_tier2_features.py" \
    --dataset bonn --max-frames 512 \
    --cache-dir "${ROOT}/outputs/tier2_cache/bonn_selfsup"

  if [[ -d "${ROOT}/data/dynamic_replica/train" ]] && [[ $(find "${ROOT}/data/dynamic_replica/train" -maxdepth 2 -mindepth 1 -type d | wc -l) -gt 0 ]]; then
    wait_for_gpu_free
    log "[CACHE] Caching Dynamic Replica train -> outputs/tier2_cache/dynamic_replica_train"
    "${PY}" "${ROOT}/scripts/cache_tier2_features.py" \
      --dataset dynamic_replica --split train --max-frames 512 \
      --cache-dir "${ROOT}/outputs/tier2_cache/dynamic_replica_train"
  fi

  if [[ -d "${ROOT}/data/stereo4d/train" ]] && [[ $(find "${ROOT}/data/stereo4d/train" -maxdepth 2 \( -name "*.npz" -o -name "metadata.npz" \) | wc -l) -gt 0 ]]; then
    wait_for_gpu_free
    log "[CACHE] Caching Stereo4D train -> outputs/tier2_cache/stereo4d_train"
    "${PY}" "${ROOT}/scripts/cache_tier2_features.py" \
      --dataset stereo4d --split train --max-frames 512 \
      --cache-dir "${ROOT}/outputs/tier2_cache/stereo4d_train"
  fi
}

join_existing_caches() {
  local out=""
  local d
  for d in "$@"; do
    if [[ -d "${d}" ]] && [[ $(find "${d}" -maxdepth 1 -name "*.npz" | wc -l) -gt 0 ]]; then
      if [[ -z "${out}" ]]; then
        out="${d}"
      else
        out="${out},${d}"
      fi
    fi
  done
  echo "${out}"
}

main() {
  log "=== Auto Tier-2 Multi-Dataset & Real Self-Supervised Pipeline Started ==="

  # Stage 1: Cache real self-supervised videos once RTX 3090 benchmark finishes
  cache_optional_datasets

  # Wait until PointOdyssey val or train becomes available
  while [[ "$(count_pointodyssey_split val)" -eq 0 && "$(count_pointodyssey_split train)" -eq 0 ]]; do
    log "[WAIT] PointOdyssey val/train still downloading/extracting; checking again in 90s..."
    sleep 90
  done

  if [[ "$(count_pointodyssey_split val)" -gt 0 ]]; then
    wait_for_gpu_free
    log "[CACHE] Caching PointOdyssey val -> outputs/tier2_cache/pointodyssey_val"
    "${PY}" "${ROOT}/scripts/cache_tier2_features.py" \
      --dataset pointodyssey --split val --max-frames 512 \
      --cache-dir "${ROOT}/outputs/tier2_cache/pointodyssey_val"
  fi

  # Stage 1 Prototype training if val is ready before full train completes
  if [[ "$(count_pointodyssey_split train)" -eq 0 ]] && [[ "$(count_pointodyssey_split val)" -gt 0 ]]; then
    wait_for_gpu_free
    PROTO_CACHE=$(join_existing_caches \
      "${ROOT}/outputs/tier2_cache/pointodyssey_val" \
      "${ROOT}/outputs/tier2_cache/tum_selfsup" \
      "${ROOT}/outputs/tier2_cache/bonn_selfsup" \
      "${ROOT}/outputs/tier2_cache/dynamic_replica_train" \
      "${ROOT}/outputs/tier2_cache/stereo4d_train")
    log "[STAGE 1] Training prototype Tier-2 Refiner on: ${PROTO_CACHE}"
    "${PY}" "${ROOT}/scripts/train_tier2_refiner.py" \
      --config "${ROOT}/configs/ablations/row6_asymstream_tier2.yaml" \
      --train-cache "${PROTO_CACHE}" \
      --val-cache "${ROOT}/outputs/tier2_cache/pointodyssey_val" \
      --save-dir "${ROOT}/checkpoints/tier2_ssm_val_proto" \
      --seq-len 256 --group-size 16 --epochs 20
  fi

  # Stage 2: Wait for PointOdyssey train extraction completion
  while [[ "$(count_pointodyssey_split train)" -eq 0 ]]; do
    log "[WAIT] Waiting for PointOdyssey train extraction to complete (polling every 120s)..."
    sleep 120
  done

  # Refresh optional datasets (e.g. if user dropped Dynamic Replica links.json) & PointOdyssey val/train
  cache_optional_datasets
  if [[ "$(count_pointodyssey_split val)" -gt 0 ]]; then
    wait_for_gpu_free
    "${PY}" "${ROOT}/scripts/cache_tier2_features.py" \
      --dataset pointodyssey --split val --max-frames 512 \
      --cache-dir "${ROOT}/outputs/tier2_cache/pointodyssey_val"
  fi

  wait_for_gpu_free
  log "[CACHE] Caching PointOdyssey train (max-frames=512) -> outputs/tier2_cache/pointodyssey_train"
  "${PY}" "${ROOT}/scripts/cache_tier2_features.py" \
    --dataset pointodyssey --split train --max-frames 512 \
    --cache-dir "${ROOT}/outputs/tier2_cache/pointodyssey_train"

  FULL_TRAIN_CACHE=$(join_existing_caches \
    "${ROOT}/outputs/tier2_cache/pointodyssey_train" \
    "${ROOT}/outputs/tier2_cache/tum_selfsup" \
    "${ROOT}/outputs/tier2_cache/bonn_selfsup" \
    "${ROOT}/outputs/tier2_cache/dynamic_replica_train" \
    "${ROOT}/outputs/tier2_cache/stereo4d_train")
  VAL_CACHE="${ROOT}/outputs/tier2_cache/pointodyssey_val"
  if [[ ! -d "${VAL_CACHE}" ]] || [[ $(find "${VAL_CACHE}" -maxdepth 1 -name "*.npz" | wc -l) -eq 0 ]]; then
    VAL_CACHE="${ROOT}/outputs/tier2_cache/pointodyssey_train"
  fi

  wait_for_gpu_free
  log "[STAGE 2] Training full Tier-2 Refiner on: ${FULL_TRAIN_CACHE} (val=${VAL_CACHE})"
  "${PY}" "${ROOT}/scripts/train_tier2_refiner.py" \
    --config "${ROOT}/configs/ablations/row6_asymstream_tier2.yaml" \
    --train-cache "${FULL_TRAIN_CACHE}" \
    --val-cache "${VAL_CACHE}" \
    --save-dir "${ROOT}/checkpoints/tier2_ssm" \
    --seq-len 256 --group-size 16 --epochs 30

  wait_for_gpu_free
  log "[EVAL] Running full 13-seq PointOdyssey test evaluation for row6_asymstream_tier2"
  "${PY}" "${ROOT}/scripts/run_eval.py" \
    --config "${ROOT}/configs/ablations/row6_asymstream_tier2.yaml" \
    --dataset pointodyssey --split test \
    --override "ssm_refiner.checkpoint=${ROOT}/checkpoints/tier2_ssm/best.pt"

  log "[REPORT] Rebuilding outputs/ablation_suite/ablation_pointodyssey_test_*"
  "${PY}" -c "
import json
from pathlib import Path
from asymstream_pi4.evaluation.reporting import format_markdown_table, save_eval_results

root = Path('${ROOT}')
rows = []
for name in [
    'row0_full_joint',
    'row1_stride',
    'row2_naive_chunk',
    'row3_masked_sim3',
    'row4_hybrid_window',
    'row5_asymstream_tier1',
    'row6_asymstream_tier2',
]:
    p = root / 'outputs/pointodyssey' / f'{name}_pointodyssey_test_results.json'
    if p.is_file():
        with p.open() as fh:
            rows.extend(json.load(fh)['summary'])
print(format_markdown_table(rows))
save_eval_results(root / 'outputs/ablation_suite', 'ablation_pointodyssey_test', rows, {'rows': rows})
"
  log "=== Auto Tier-2 Pipeline Completed Successfully ==="
}

main "$@"
