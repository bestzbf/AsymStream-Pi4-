#!/usr/bin/env bash
# Zero-collision RTX 5090 GPU 0 Queue for Route A Diagnostics + Route B Latent Adapter Training/Eval.
# Strictly enforces <100 GiB local NVMe cap; all data, caches, checkpoints & outputs live on 5.2 TB NAS (/media/f/zbf).
set -euo pipefail

FAST="/mnt/zbf/AsymStream-Pi4-fast"
OLD="/mnt/zbf/AsymStream-Pi4"
DATA="/media/f/zbf/asymstream_pi4_data"
S0="/media/f/zbf/shared_results/weidian-5090-gpu0"
RB_DIR="/media/f/zbf/shared_results/route_b_latent_adapter_v1"
TRAIN_MARKER="${DATA}/pointodyssey/train/.subset24_ready"
WAIT_MINIVAL="${S0}/tapvid3d_pstudio_minival/row5g_po_static_visibility_tapvid3d_pstudio_minival_test_results.json"
WAIT_FULL156="${S0}/tapvid3d_pstudio/row5g_asymstream_pose_gcr_tapvid3d_pstudio_test_results.json"
PY="/home/v6-5090/.conda/envs/pi4_stream/bin/python"

export CUDA_VISIBLE_DEVICES=0
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_HOME="/media/f/zbf/.cache/huggingface"
export TORCH_HOME="/media/f/zbf/.cache/torch"
export XDG_CACHE_HOME="/media/f/zbf/.cache"
export PYTHONPATH="${FAST}/third_party/Pi4:${FAST}/third_party/flex_gemm:${FAST}"

check_nvme_budget() {
  local used_mib
  used_mib=$(du -sm /mnt/zbf /home/v6-5090/.conda/envs/pi4_stream /home/v6-5090/.cache/torch /home/v6-5090/.cache/huggingface /home/v6-5090/.triton 2>/dev/null | awk '{s+=$1} END {print s+0}')
  local used_gib=$(( (used_mib + 1023) / 1024 ))
  printf "[%s] [nvme-guard] Project local NVMe: %d GiB / 95 GiB soft cap\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${used_gib}"
  if (( used_gib > 95 )); then
    echo "ERROR: Local NVMe budget exceeded (${used_gib} GiB > 95 GiB). Aborting safely." >&2
    exit 1
  fi
}

run_eval_safe() {
  local cfg="$1"
  local ds="$2"
  local extra_override="${3:-}"
  local name
  name=$(basename "${cfg}" .yaml)
  local out_dir="${S0}/${ds}"
  local dst="${out_dir}/${name}_${ds}_test_results.json"
  mkdir -p "${out_dir}"
  if [[ -f "${dst}" ]]; then
    printf "[%s] [SKIP] Already completed: %s\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${dst}"
    return 0
  fi
  check_nvme_budget
  printf "[%s] [RUN] GPU0 %s on %s\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${name}" "${ds}"
  local cmd=(
    "${PY}" -u "${FAST}/scripts/run_eval.py"
    --config "${FAST}/${cfg}"
    --dataset "${ds}"
    --split test
    --data-root "${DATA}"
    --fast-tracker
    --override "weights_path=${FAST}/checkpoints/pi4/model.safetensors"
    --override "output_dir=${S0}"
  )
  if [[ -n "${extra_override}" ]]; then
    cmd+=(--override "${extra_override}")
  fi
  "${cmd[@]}"
}

# --- Phase 1: Wait for po_static_visibility minival-50 to finish on GPU 0 ---
while [[ ! -f "${WAIT_MINIVAL}" ]]; do
  printf "[%s] [route-ab-gpu0] Waiting for po_static_visibility minival-50 to finish on GPU 0...\n" "$(date "+%Y-%m-%d %H:%M:%S")"
  sleep 60
done

printf "[%s] [route-ab-gpu0] Phase 1: Running Route A Diagnostic Ablations (GCR OFF / AsymKV OFF / LoopPGO-only)\n" "$(date "+%Y-%m-%d %H:%M:%S")"
for cfg in \
  "configs/ablations/row5g_no_gcr.yaml" \
  "configs/ablations/row5g_no_asym_kv.yaml" \
  "configs/ablations/row5i_no_gcr_loop_pgo_only.yaml"; do
  for ds in tum_dynamics bonn pointodyssey; do
    run_eval_safe "${cfg}" "${ds}"
  done
done

# --- Phase 2: Wait for full-156 PStudio to free GPU 0 completely AND for 24-seq NAS train subset ---
WAIT_FULL156_LOCAL="${OLD}/outputs/worker_gpu0/tapvid3d_pstudio/row5g_asymstream_pose_gcr_tapvid3d_pstudio_test_results.json"
while { [[ ! -f "${WAIT_FULL156}" ]] && [[ ! -f "${WAIT_FULL156_LOCAL}" ]]; } || [[ ! -f "${TRAIN_MARKER}" ]]; do
  printf "[%s] [route-ab-gpu0] Waiting for full-156 PStudio (%s) and NAS train subset (%s)...\n" \
    "$(date "+%Y-%m-%d %H:%M:%S")" \
    "$([[ -f "${WAIT_FULL156}" || -f "${WAIT_FULL156_LOCAL}" ]] && echo READY || echo WAIT)" \
    "$([[ -f "${TRAIN_MARKER}" ]] && echo READY || echo WAIT)"
  sleep 60
done

# --- Phase 3: Train Route B O(1) LatentRecurrentCrossChunkAdapter on GPU 0 (all outputs on 5.2 TB NAS!) ---
mkdir -p "${RB_DIR}"
check_nvme_budget
if [[ ! -f "${RB_DIR}/best.pt" ]]; then
  printf "[%s] [route-ab-gpu0] Phase 3: Training Route B LatentRecurrentCrossChunkAdapter -> %s\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${RB_DIR}"
  "${PY}" -u "${FAST}/scripts/train_latent_adapter.py" \
    --config "${FAST}/configs/ablations/row7a_latent_adapter_no_gcr.yaml" \
    --data-root "${DATA}" \
    --save-dir "${RB_DIR}" \
    --override "weights_path=${FAST}/checkpoints/pi4/model.safetensors" \
    --epochs 8 \
    --steps-per-epoch 64 \
    --val-clips 12 \
    --num-chunks 3 \
    --chunk-new 24 \
    --overlap 8 \
    --depth-samples-per-chunk 4 \
    --max-size 384 \
    --lr 2e-4 \
    --grad-accum 4 \
    --resume
else
  printf "[%s] [route-ab-gpu0] Found existing Route B checkpoint: %s/best.pt\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${RB_DIR}"
fi

# --- Phase 4: Evaluate Route B Standalone (row7a) & Route A+B Combined (row7b) on held-out real & synthetic benchmarks ---
printf "[%s] [route-ab-gpu0] Phase 4: Evaluating Route B (row7a) & Route A+B (row7b)\n" "$(date "+%Y-%m-%d %H:%M:%S")"
for cfg in \
  "configs/ablations/row7a_latent_adapter_no_gcr.yaml" \
  "configs/ablations/row7b_latent_adapter_plus_row5i.yaml"; do
  for ds in tum_dynamics bonn pointodyssey; do
    run_eval_safe "${cfg}" "${ds}" "latent_adapter.checkpoint=${RB_DIR}/best.pt"
  done
done

printf "[%s] [route-ab-gpu0] ALL Route A Diagnostic + Route B Training & Eval tasks COMPLETED!\n" "$(date "+%Y-%m-%d %H:%M:%S")"
