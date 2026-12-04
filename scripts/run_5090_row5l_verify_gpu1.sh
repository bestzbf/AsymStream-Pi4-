#!/usr/bin/env bash
# End-to-end verification of Row 5l (Dual-Regime Workspace GCR + Arc-Scaled PCM Loop-Subwindow Sim(3) PGO)
# on RTX 5090 GPU 1: Oxford Christ Church-05 FIRST, then TUM Long, TUM Dynamics, Bonn, PointOdyssey.
set -euo pipefail

FAST="/mnt/zbf/AsymStream-Pi4-fast"
DATA="/media/f/zbf/asymstream_pi4_data"
S1="/media/f/zbf/shared_results/weidian-5090-gpu1"
PY="/home/v6-5090/.conda/envs/pi4_stream/bin/python"
CFG="configs/ablations/row5l_dual_regime_arc_pcm.yaml"

export CUDA_VISIBLE_DEVICES=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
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

# 1. Oxford Christ Church-05 (3,961 frames) FIRST!
mkdir -p "${S1}/oxford_cc05"
OX_OUT="${S1}/oxford_cc05/row5l_dual_regime_arc_pcm_cc05_results.json"
if [[ ! -f "${OX_OUT}" ]]; then
  check_nvme_budget
  printf "[%s] [RUN] GPU1 Oxford CC05 -> row5l_dual_regime_arc_pcm\n" "$(date "+%Y-%m-%d %H:%M:%S")"
  "${PY}" -u "${FAST}/scripts/eval_oxford_cc05_local.py" \
    --config "${FAST}/${CFG}" \
    --raw-root "${DATA}/oxford_spires/raw_hf" \
    --prep-dir "${DATA}/oxford_spires/prepared_cc05" \
    --output-json "${OX_OUT}" \
    --override "weights_path=${FAST}/checkpoints/pi4/model.safetensors"
fi

# 2. All 4 standard indoor/dynamic/long benchmarks to verify full 2.1x-7.2x gains preserved!
for ds in tum_long tum_dynamics bonn pointodyssey; do
  mkdir -p "${S1}/${ds}"
  DST="${S1}/${ds}/row5l_dual_regime_arc_pcm_${ds}_test_results.json"
  if [[ -f "${DST}" ]]; then
    printf "[%s] [SKIP] %s\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${DST}"
    continue
  fi
  check_nvme_budget
  printf "[%s] [RUN] GPU1 row5l_dual_regime_arc_pcm on %s\n" "$(date "+%Y-%m-%d %H:%M:%S")" "${ds}"
  "${PY}" -u "${FAST}/scripts/run_eval.py" \
    --config "${FAST}/${CFG}" \
    --dataset "${ds}" \
    --split test \
    --data-root "${DATA}" \
    --fast-tracker \
    --override "weights_path=${FAST}/checkpoints/pi4/model.safetensors" \
    --override "output_dir=${S1}"
done

printf "[%s] [row5l-gpu1] ALL Row 5l 5-benchmark verifications COMPLETED!\n" "$(date "+%Y-%m-%d %H:%M:%S")"
