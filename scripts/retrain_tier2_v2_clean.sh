#!/usr/bin/env bash
# Clean zero-overlap Tier-2 v2 caching + training + PointOdyssey test evaluation.
#
# Strict data hygiene:
#   - Generates Tier-1 features with row5g (Pose-Anchored GCR + cross-frame pose verifier)
#     and --use-propagated-zbuf (non-self-referential Z-buffer, dual un-merged anchors,
#     pre-Tier-2 raw_vis, and verified GT w2c/K for live 2D reprojection loss).
#   - Uses ONLY strictly disjoint supervised training splits:
#       pointodyssey/train, stereo4d/train (max 300), dynamic_replica/train (max 100)
#     and pointodyssey/val for validation.
#   - Strictly EXCLUDES tum_dynamics, bonn, sintel, pointodyssey/test, and tapvid3d.
set -euo pipefail

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

ROOT="/home/zbf/Desktop/codecode"
PY="/home/zbf/miniconda3/envs/pi4_stream/bin/python"
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

CACHE_ROOT="${ROOT}/outputs/tier2_cache_v2_row5g"
CKPT_DIR="${ROOT}/checkpoints/tier2_ssm_v2"
CFG_T1="${ROOT}/configs/ablations/row5g_asymstream_pose_gcr.yaml"
CFG_T2="${ROOT}/configs/ablations/row6e_asymstream_gcr_ssm_v2.yaml"
OUT_EVAL="${ROOT}/outputs/eval_final_v2"

log() {
  printf "[%s] %s\n" "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

cd "${ROOT}"
mkdir -p "${CACHE_ROOT}/train" "${CACHE_ROOT}/val" "${CKPT_DIR}" "${OUT_EVAL}"

log "=== Stage 1: Caching clean row5g Tier-2 v2 features (strictly zero eval overlap) ==="
log "1a) PointOdyssey val -> ${CACHE_ROOT}/val"
"${PY}" -u scripts/cache_tier2_features.py \
  --config "${CFG_T1}" \
  --dataset pointodyssey --split val \
  --cache-dir "${CACHE_ROOT}/val" \
  --use-propagated-zbuf

log "1b) PointOdyssey train -> ${CACHE_ROOT}/train"
"${PY}" -u scripts/cache_tier2_features.py \
  --config "${CFG_T1}" \
  --dataset pointodyssey --split train \
  --cache-dir "${CACHE_ROOT}/train" \
  --use-propagated-zbuf

log "1c) Stereo4D train (max 300) -> ${CACHE_ROOT}/train"
"${PY}" -u scripts/cache_tier2_features.py \
  --config "${CFG_T1}" \
  --dataset stereo4d --split train --max-seqs 300 \
  --cache-dir "${CACHE_ROOT}/train" \
  --use-propagated-zbuf

log "1d) DynamicReplica train (max 100) -> ${CACHE_ROOT}/train"
"${PY}" -u scripts/cache_tier2_features.py \
  --config "${CFG_T1}" \
  --dataset dynamic_replica --split train --max-seqs 100 \
  --cache-dir "${CACHE_ROOT}/train" \
  --use-propagated-zbuf

log "=== Stage 2: Training Tier-2 v2 SSM Refiner (2D reproj + propagated Z-buf + unified vis_prior) ==="
"${PY}" -u scripts/train_tier2_refiner.py \
  --config "${CFG_T2}" \
  --train-cache "${CACHE_ROOT}/train" \
  --val-cache "${CACHE_ROOT}/val" \
  --save-dir "${CKPT_DIR}" \
  --seq-len 256 --group-size 16 --epochs 30 \
  --augment-periodic-roll

log "=== Stage 3: Evaluating row6e_asymstream_gcr_ssm_v2 on PointOdyssey test (13 seqs) ==="
"${PY}" -u scripts/run_eval.py \
  --config "${CFG_T2}" \
  --dataset pointodyssey --split test \
  --out-dir "${OUT_EVAL}"

log "=== Stage 4: Rebuilding merged benchmark tables ==="
"${PY}" -u scripts/merge_multi_server_tables.py \
  --input-dirs "${ROOT}/outputs/eval" "${ROOT}/outputs/eval_stage2" "${ROOT}/outputs/eval_final_v2" \
  --out-dir "${ROOT}/outputs/paper_tables_merged"

log "=== Tier-2 v2 clean pipeline finished ==="
