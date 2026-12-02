#!/usr/bin/env bash
# Light-compute post-Tier2 queue for RTX 3090 (~12-15 min total, zero multi-hour runs).
# Waits safely for active tier2_paired_20261201 / GPU jobs to finish before running.
set -euo pipefail

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

ROOT="/home/zbf/Desktop/codecode"
PY="/home/zbf/miniconda3/envs/pi4_stream/bin/python"
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

log() {
  printf "[%s] [3090-light] %s\n" "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

wait_for_gpu_free() {
  while true; do
    if pgrep -f "run_paired_refiner.py|cache_tier2_features.py|train_tier2_refiner.py|compare_tier2_validation.py|eval_pstudio_transfer.py|run_eval.py" >/dev/null 2>&1; then
      log "[WAIT] Active RTX 3090 job still running; sleeping 60s..."
      sleep 60
      continue
    fi
    used_mb="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo 0)"
    if [[ "${used_mb:-0}" -gt 2000 ]]; then
      log "[WAIT] GPU memory still in use (${used_mb} MiB); sleeping 60s..."
      sleep 60
      continue
    fi
    break
  done
}

cd "${ROOT}"
wait_for_gpu_free

log "=== Stage 1: Filling missing light ablation rows on Sintel (21) & Bonn (8) (~12 min total) ==="
LIGHT_JOBS=(
  "configs/ablations/row3_masked_sim3.yaml:sintel"
  "configs/ablations/row4_hybrid_window.yaml:sintel"
  "configs/ablations/row5g_mkgauge.yaml:sintel"
  "configs/ablations/row4_hybrid_window.yaml:bonn"
)

for job in "${LIGHT_JOBS[@]}"; do
  cfg="${job%%:*}"
  ds="${job#*:}"
  stem="$(basename "${cfg}" .yaml)"
  out_json="${ROOT}/outputs/${ds}/${stem}_${ds}_test_results.json"
  if [[ -f "${out_json}" ]]; then
    log "[SKIP] Already exists: ${out_json}"
    continue
  fi
  log "[START] ${stem} on ${ds}"
  "${PY}" -u scripts/run_eval.py --config "${cfg}" --dataset "${ds}" --split test
done

log "=== Stage 2: Merging results across RTX 3090, weidian-5090 (16T), and B200 ==="
MERGE_DIRS=("${ROOT}/outputs")
for d in /home/zbf/16t/f/zbf/shared_results/weidian-5090-gpu0 /home/zbf/16t/f/zbf/shared_results/weidian-5090-gpu1; do
  if [[ -d "${d}" ]]; then
    MERGE_DIRS+=("${d}")
  fi
done
"${PY}" -u experiments_benchmark/merge_multi_server_tables.py \
  --input-dirs "${MERGE_DIRS[@]}" \
  --out-dir "${ROOT}/outputs/paper_tables_merged"

log "=== RTX 3090 light-compute queue finished cleanly ==="
