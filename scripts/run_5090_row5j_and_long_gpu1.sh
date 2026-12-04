#!/usr/bin/env bash
# Zero-collision RTX 5090 GPU 1 Long-Horizon Queue:
#   1) Waits for GPU 1's active Row 5i PointOdyssey + full-156 PStudio to finish cleanly.
#   2) Evaluates Row 5j (3D-frustum-only GCR gate + Odometry-Radius & PCM cycle-consistent PGO)
#      on tum_dynamics, bonn, pointodyssey, and (once NAS download finishes) tum_long + Oxford CC05.
#   3) Once GPU 0 produces Route B checkpoint (best.pt), evaluates Row 7a & Row 7b on tum_long + Oxford CC05!
set -euo pipefail

FAST="/mnt/zbf/AsymStream-Pi4-fast"
OLD="/mnt/zbf/AsymStream-Pi4"
DATA="/media/f/zbf/asymstream_pi4_data"
S1="/media/f/zbf/shared_results/weidian-5090-gpu1"
RB_CKPT="/media/f/zbf/shared_results/route_b_latent_adapter_v1/best.pt"
PY="/home/v6-5090/.conda/envs/pi4_stream/bin/python"

WAIT_ROW5I_PO="${S1}/pointodyssey/row5i_long_horizon_loop_pgo_pointodyssey_test_results.json"
WAIT_FULL156_S1="${S1}/tapvid3d_pstudio/row5g_focal_surface_tapvid3d_pstudio_test_results.json"
WAIT_FULL156_LOC="${OLD}/outputs/worker_gpu1/tapvid3d_pstudio/row5g_focal_surface_tapvid3d_pstudio_test_results.json"

export CUDA_VISIBLE_DEVICES=1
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
  if (( used_gib > 95 )); then
    echo "ERROR: Local NVMe budget exceeded (${used_gib} GiB > 95 GiB). Aborting." >&2
    exit 1
  fi
}

run_std_eval() {
  local cfg="$1"
  local ds="$2"
  local extra_override="${3:-}"
  local name
  name=$(basename "${cfg}" .yaml)
  local dst="${S1}/${ds}/${name}_${ds}_test_results.json"
  mkdir -p "${S1}/${ds}"
  if [[ -f "${dst}" ]]; then
    printf "[%s] [SKIP] %s\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${dst}"
    return 0
  fi
  check_nvme_budget
  printf "[%s] [RUN] GPU1 %s on %s\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${name}" "${ds}"
  local cmd=(
    "${PY}" -u "${FAST}/scripts/run_eval.py"
    --config "${FAST}/${cfg}"
    --dataset "${ds}"
    --split test
    --data-root "${DATA}"
    --fast-tracker
    --override "weights_path=${FAST}/checkpoints/pi4/model.safetensors"
    --override "output_dir=${S1}"
  )
  if [[ -n "${extra_override}" ]]; then
    cmd+=(--override "${extra_override}")
  fi
  "${cmd[@]}"
}

run_oxford_eval() {
  local cfg="$1"
  local tag="$2"
  shift 2
  local out_json="${S1}/oxford_cc05/${tag}_cc05_results.json"
  mkdir -p "${S1}/oxford_cc05"
  if [[ -f "${out_json}" ]]; then
    printf "[%s] [SKIP] %s\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${out_json}"
    return 0
  fi
  check_nvme_budget
  printf "[%s] [RUN] GPU1 Oxford CC05 -> %s\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${tag}"
  local cmd=(
    "${PY}" -u "${FAST}/scripts/eval_oxford_cc05_local.py"
    --config "${FAST}/${cfg}"
    --raw-root "${DATA}/oxford_spires/raw_hf"
    --prep-dir "${DATA}/oxford_spires/prepared_cc05"
    --output-json "${out_json}"
    --override "weights_path=${FAST}/checkpoints/pi4/model.safetensors"
  )
  for ov in "$@"; do
    if [[ -n "${ov}" ]]; then
      cmd+=(--override "${ov}")
    fi
  done
  "${cmd[@]}"
}

# Wait for GPU 1's active Row 5i PointOdyssey + full-156 PStudio to free GPU 1 completely
while [[ ! -f "${WAIT_ROW5I_PO}" ]] || { [[ ! -f "${WAIT_FULL156_S1}" ]] && [[ ! -f "${WAIT_FULL156_LOC}" ]]; }; do
  printf "[%s] [row5j-gpu1] Waiting for Row5i-PO (%s) and full-156 PStudio (%s) on GPU 1...\n" \
    "$(date "+%Y-%m-%d %H:%M:%S")" \
    "$([[ -f "${WAIT_ROW5I_PO}" ]] && echo READY || echo WAIT)" \
    "$([[ -f "${WAIT_FULL156_S1}" || -f "${WAIT_FULL156_LOC}" ]] && echo READY || echo WAIT)"
  sleep 60
done

# Phase 1: Oxford CC05 FIRST (~17 min total on 5090!) — verify exact B200 5.33m match + test upgraded Row 5j
while [[ ! -f "${DATA}/oxford_spires/raw_hf/.cc05_ready" ]]; do
  printf "[%s] [row5j-gpu1] Waiting for Oxford CC05 NAS download (.cc05_ready)...\n" "$(date "+%Y-%m-%d %H:%M:%S")"
  sleep 60
done
run_oxford_eval "configs/ablations/row5i_long_horizon_loop_pgo.yaml" "row5i_stitch_only" "gcr.enabled=false" "sim3.enable_loop_subwindow_pgo=false"
run_oxford_eval "configs/ablations/row5j_3d_covis_pcm_pgo.yaml" "row5j_3d_covis_pcm_pgo"
run_oxford_eval "configs/ablations/row5j_3d_covis_pcm_pgo.yaml" "row5j_clean_stitch_only" "gcr.enabled=false" "sim3.enable_loop_subwindow_pgo=false"

# Phase 2: Full upgraded Row 5j (no_asym_kv + adaptive full-span 3D-covis GCR + PCM) on TUM Long, TUM Dyn, Bonn, PointOdyssey
while [[ ! -f "${DATA}/tum_long/.ready" ]]; do
  printf "[%s] [row5j-gpu1] Waiting for TUM Long NAS download (.ready)...\n" "$(date "+%Y-%m-%d %H:%M:%S")"
  sleep 60
done
run_std_eval "configs/ablations/row5g_no_gcr.yaml" "tum_long"
run_std_eval "configs/ablations/row5j_3d_covis_pcm_pgo.yaml" "tum_long"
run_std_eval "configs/ablations/row5j_3d_covis_pcm_pgo.yaml" "tum_dynamics"
run_std_eval "configs/ablations/row5j_3d_covis_pcm_pgo.yaml" "bonn"
run_std_eval "configs/ablations/row5j_3d_covis_pcm_pgo.yaml" "pointodyssey"

# Phase 4: Wait for Route B LatentAdapter checkpoint from GPU 0 and evaluate Row 7a & Row 7b on TUM Long & Oxford CC05!
while [[ ! -f "${RB_CKPT}" ]]; do
  printf "[%s] [row5j-gpu1] Waiting for Route B checkpoint (%s)...\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${RB_CKPT}"
  sleep 60
done
run_std_eval "configs/ablations/row7a_latent_adapter_no_gcr.yaml" "tum_long" "latent_adapter.checkpoint=${RB_CKPT}"
run_std_eval "configs/ablations/row7b_latent_adapter_plus_row5i.yaml" "tum_long" "latent_adapter.checkpoint=${RB_CKPT}"
run_oxford_eval "configs/ablations/row7a_latent_adapter_no_gcr.yaml" "row7a_route_b_only" "latent_adapter.checkpoint=${RB_CKPT}"
run_oxford_eval "configs/ablations/row5j_3d_covis_pcm_pgo.yaml" "row7b_route_b_plus_row5j" "latent_adapter.enabled=true" "latent_adapter.checkpoint=${RB_CKPT}"

printf "[%s] [row5j-gpu1] ALL Row 5j + Route B Oxford/TUM-Long evaluations COMPLETED!\n" "$(date "+%Y-%m-%d %H:%M:%S")"
