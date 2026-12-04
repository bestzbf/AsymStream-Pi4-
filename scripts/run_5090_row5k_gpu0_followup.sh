#!/usr/bin/env bash
# Zero-collision RTX 5090 GPU 0 follow-up queue for Row 5k (Odometry-Rotation + Chain-CoVis + PCM PGO).
# Waits until GPU 0's active Route B eval queue finishes, then evaluates Row 5k on Oxford CC05 FIRST (~10 min),
# followed by TUM Long, TUM Dynamics, Bonn, and PointOdyssey (plus Row 7b-5k = Route B + Row 5k on Oxford CC05).
set -euo pipefail

FAST="/mnt/zbf/AsymStream-Pi4-fast"
DATA="/media/f/zbf/asymstream_pi4_data"
S0="/media/f/zbf/shared_results/weidian-5090-gpu0"
S1="/media/f/zbf/shared_results/weidian-5090-gpu1"
RB_CKPT="/media/f/zbf/shared_results/route_b_latent_adapter_v1/best.pt"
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

# Wait cleanly for any active run_5090_route_ab_gpu0.sh to finish so zero GPU 0 collision occurs
while pgrep -f "[r]un_5090_route_ab_gpu0.sh" >/dev/null 2>&1; do
  printf "[%s] [row5k-gpu0] Waiting for GPU 0 Route B eval queue to complete...\n" "$(date "+%Y-%m-%d %H:%M:%S")"
  sleep 30
done

check_nvme_budget() {
  local used_mib
  used_mib=$(du -sm /mnt/zbf /home/v6-5090/.conda/envs/pi4_stream /home/v6-5090/.cache/torch /home/v6-5090/.cache/huggingface /home/v6-5090/.triton 2>/dev/null | awk '{s+=$1} END {print s+0}')
  local used_gib=$(( (used_mib + 1023) / 1024 ))
  if (( used_gib > 95 )); then
    echo "ERROR: Local NVMe budget exceeded (${used_gib} GiB > 95 GiB). Aborting." >&2
    exit 1
  fi
}

run_oxford() {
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
  printf "[%s] [RUN] GPU0 Oxford CC05 -> %s\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${tag}"
  local cmd=(
    "${PY}" -u "${FAST}/scripts/eval_oxford_cc05_local.py"
    --config "${FAST}/${cfg}"
    --raw-root "${DATA}/oxford_spires/raw_hf"
    --prep-dir "${DATA}/oxford_spires/prepared_cc05"
    --output-json "${out_json}"
    --override "weights_path=${FAST}/checkpoints/pi4/model.safetensors"
  )
  for ov in "$@"; do
    [[ -n "${ov}" ]] && cmd+=(--override "${ov}")
  done
  "${cmd[@]}"
}

run_std() {
  local cfg="$1"
  local ds="$2"
  local name
  name=$(basename "${cfg}" .yaml)
  local dst="${S0}/${ds}/${name}_${ds}_test_results.json"
  mkdir -p "${S0}/${ds}"
  if [[ -f "${dst}" ]]; then
    printf "[%s] [SKIP] %s\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${dst}"
    return 0
  fi
  check_nvme_budget
  printf "[%s] [RUN] GPU0 %s on %s\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${name}" "${ds}"
  "${PY}" -u "${FAST}/scripts/run_eval.py" \
    --config "${FAST}/${cfg}" \
    --dataset "${ds}" \
    --split test \
    --data-root "${DATA}" \
    --fast-tracker \
    --override "weights_path=${FAST}/checkpoints/pi4/model.safetensors" \
    --override "output_dir=${S0}"
}

# 1. Oxford CC05 FIRST (~10 min!) — test Row 5k standalone & Row 7b-5k (Route B + Row 5k)
run_oxford "configs/ablations/row5k_odom_rot_chain_pgo.yaml" "row5k_odom_rot_chain_pgo"
if [[ -f "${RB_CKPT}" ]]; then
  run_oxford "configs/ablations/row5k_odom_rot_chain_pgo.yaml" "row7b_route_b_plus_row5k" \
    "latent_adapter.enabled=true" "latent_adapter.checkpoint=${RB_CKPT}"
fi

# 2. Verify Row 5k keeps full 2x-7x indoor/dynamic gains across ALL 4 standard benchmarks
for ds in tum_long tum_dynamics bonn pointodyssey; do
  run_std "configs/ablations/row5k_odom_rot_chain_pgo.yaml" "${ds}"
done

printf "[%s] [row5k-gpu0] ALL Row 5k evaluations COMPLETED!\n" "$(date "+%Y-%m-%d %H:%M:%S")"
