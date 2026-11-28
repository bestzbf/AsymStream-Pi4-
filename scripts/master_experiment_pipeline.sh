#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

PY=/home/zbf/miniconda3/envs/pi4_stream/bin/python
ROOT=/home/zbf/Desktop/codecode
LOG_DIR="${ROOT}/logs"
FAIL_LOG="${LOG_DIR}/pipeline_failures.log"
mkdir -p "${LOG_DIR}" "${ROOT}/outputs/ablation_suite" "${ROOT}/outputs/tier2_cache" "${ROOT}/checkpoints"

exec 9>"${LOG_DIR}/.master_pipeline.lock"
if ! flock -n 9; then
  echo "[SKIP] Another master_experiment_pipeline.sh instance already holds .master_pipeline.lock"
  exit 0
fi

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

record_failure() {
  local msg="$*"
  log "[ERROR] ${msg}"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${msg}" >> "${FAIL_LOG}"
}

wait_for_gpu_free() {
  while pgrep -f "run_pointodyssey_test_suite.sh|run_eval.py|cache_tier2_features.py|train_tier2_refiner.py" >/dev/null 2>&1; do
    log "[WAIT] Active benchmark/GPU job still running on RTX 3090; waiting 60s..."
    sleep 60
  done
}

needs_eval() {
  local json_path="$1"
  local min_seqs="${2:-1}"
  "${PY}" - "$json_path" "$min_seqs" <<'PYEOF'
import json, sys
from pathlib import Path

p = Path(sys.argv[1])
min_s = int(sys.argv[2])
if not p.is_file():
    sys.exit(0)
try:
    data = json.loads(p.read_text(encoding="utf-8"))
    per_seq = data.get("per_sequence", {})
    if len(per_seq) < min_s:
        sys.exit(0)
except Exception:
    sys.exit(0)
sys.exit(1)
PYEOF
}

run_eval_if_needed() {
  local cfg_yaml="$1"
  local dataset="$2"
  local split="$3"
  local min_seqs="$4"
  shift 4

  if [[ ! -f "${cfg_yaml}" ]]; then
    record_failure "Missing config YAML: ${cfg_yaml}"
    return 0
  fi

  local name_override=""
  local max_seqs_val=""
  local override_args=()
  local tok
  for tok in "$@"; do
    if [[ "${tok}" == --max-seqs=* ]]; then
      max_seqs_val="${tok#--max-seqs=}"
    else
      override_args+=("${tok}")
      if [[ "${tok}" == name=* ]]; then
        name_override="${tok#name=}"
      fi
    fi
  done

  local cfg_name
  cfg_name=$(basename "${cfg_yaml}" .yaml)
  if [[ -n "${name_override}" ]]; then
    cfg_name="${name_override}"
  fi

  local out_json="${ROOT}/outputs/${dataset}/${cfg_name}_${dataset}_${split}_results.json"
  if needs_eval "${out_json}" "${min_seqs}"; then
    wait_for_gpu_free
    log "[EVAL] Running ${cfg_name} on ${dataset} (${split}) ..."
    local cmd=("${PY}" "${ROOT}/scripts/run_eval.py" --config "${cfg_yaml}" --dataset "${dataset}" --split "${split}")
    if [[ -n "${max_seqs_val}" ]]; then
      cmd+=(--max-seqs "${max_seqs_val}")
    fi
    if [[ ${#override_args[@]} -gt 0 ]]; then
      cmd+=(--override "${override_args[@]}")
    fi
    if ! "${cmd[@]}"; then
      record_failure "run_eval failed: ${cfg_name} on ${dataset} (${split})"
    fi
  else
    log "[SKIP] Already complete (>=${min_seqs} seqs): ${out_json}"
  fi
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

count_tapvid_pstudio() {
  local dir="${ROOT}/data/tapvid3d/pstudio"
  if [[ -d "${dir}" ]]; then
    find "${dir}" -maxdepth 2 -name "*.npz" | wc -l
  else
    echo 0
  fi
}

count_stereo4d_train() {
  local dir="${ROOT}/data/stereo4d/train"
  if [[ -d "${dir}" ]]; then
    find "${dir}" -maxdepth 2 -name "trajs_3d.npy" | wc -l
  else
    echo 0
  fi
}

count_dynamic_replica_train() {
  local dir="${ROOT}/data/dynamic_replica/train"
  if [[ -d "${dir}" ]]; then
    find "${dir}" -maxdepth 1 -mindepth 1 -type d ! -name "_*" | wc -l
  else
    echo 0
  fi
}

sintel_ready() {
  local dir="${ROOT}/data/sintel/training"
  [[ -d "${dir}/final" && -d "${dir}/depth" && -d "${dir}/camdata_left" ]]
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

cache_available_domains() {
  local po_split="$1"   # "" | val | train
  local s4d_max="$2"
  local dr_max="$3"
  local cfg="${ROOT}/configs/ablations/row5_asymstream_tier1.yaml"

  wait_for_gpu_free
  log "[CACHE] Caching TUM RGB-D Dynamics (real_selfsup) -> outputs/tier2_cache/tum_selfsup"
  if ! "${PY}" "${ROOT}/scripts/cache_tier2_features.py" \
    --config "${cfg}" --dataset tum --max-frames 512 \
    --cache-dir "${ROOT}/outputs/tier2_cache/tum_selfsup"; then
    record_failure "cache_tier2_features failed for tum"
  fi

  wait_for_gpu_free
  log "[CACHE] Caching Bonn RGB-D Dynamic (real_selfsup) -> outputs/tier2_cache/bonn_selfsup"
  if ! "${PY}" "${ROOT}/scripts/cache_tier2_features.py" \
    --config "${cfg}" --dataset bonn --max-frames 512 \
    --cache-dir "${ROOT}/outputs/tier2_cache/bonn_selfsup"; then
    record_failure "cache_tier2_features failed for bonn"
  fi

  if sintel_ready; then
    wait_for_gpu_free
    log "[CACHE] Caching MPI-Sintel (real_selfsup) -> outputs/tier2_cache/sintel_selfsup"
    if ! "${PY}" "${ROOT}/scripts/cache_tier2_features.py" \
      --config "${cfg}" --dataset sintel --max-frames 512 \
      --cache-dir "${ROOT}/outputs/tier2_cache/sintel_selfsup"; then
      record_failure "cache_tier2_features failed for sintel"
    fi
  fi

  if [[ "$(count_pointodyssey_split val)" -gt 0 ]]; then
    wait_for_gpu_free
    log "[CACHE] Caching PointOdyssey val -> outputs/tier2_cache/pointodyssey_val"
    if ! "${PY}" "${ROOT}/scripts/cache_tier2_features.py" \
      --config "${cfg}" --dataset pointodyssey --split val --max-frames 512 \
      --cache-dir "${ROOT}/outputs/tier2_cache/pointodyssey_val"; then
      record_failure "cache_tier2_features failed for pointodyssey val"
    fi
  fi

  if [[ -n "${po_split}" && "${po_split}" == "train" && "$(count_pointodyssey_split train)" -gt 0 ]]; then
    wait_for_gpu_free
    log "[CACHE] Caching PointOdyssey train -> outputs/tier2_cache/pointodyssey_train"
    if ! "${PY}" "${ROOT}/scripts/cache_tier2_features.py" \
      --config "${cfg}" --dataset pointodyssey --split train --max-frames 512 \
      --cache-dir "${ROOT}/outputs/tier2_cache/pointodyssey_train"; then
      record_failure "cache_tier2_features failed for pointodyssey train"
    fi
  fi

  if [[ "$(count_stereo4d_train)" -gt 0 ]]; then
    wait_for_gpu_free
    log "[CACHE] Caching Stereo4D train (max_seqs=${s4d_max}) -> outputs/tier2_cache/stereo4d_train"
    if ! "${PY}" "${ROOT}/scripts/cache_tier2_features.py" \
      --config "${cfg}" --dataset stereo4d --split train --max-frames 256 --max-seqs "${s4d_max}" \
      --cache-dir "${ROOT}/outputs/tier2_cache/stereo4d_train"; then
      record_failure "cache_tier2_features failed for stereo4d train"
    fi
  fi

  if [[ "$(count_dynamic_replica_train)" -gt 0 ]]; then
    wait_for_gpu_free
    log "[CACHE] Caching Dynamic Replica train (max_seqs=${dr_max}) -> outputs/tier2_cache/dynamic_replica_train"
    if ! "${PY}" "${ROOT}/scripts/cache_tier2_features.py" \
      --config "${cfg}" --dataset dynamic_replica --split train --max-frames 300 --max-seqs "${dr_max}" \
      --cache-dir "${ROOT}/outputs/tier2_cache/dynamic_replica_train"; then
      record_failure "cache_tier2_features failed for dynamic_replica train"
    fi
  fi
}

rebuild_tables() {
  if ! "${PY}" - <<'PYEOF'
import json
from pathlib import Path
from asymstream_pi4.evaluation.reporting import format_markdown_table, save_eval_results

root = Path("/home/zbf/Desktop/codecode")
specs = [
    ("ablation_tum_dynamics_test", "tum_dynamics", "test", [
        "row0_full_joint", "row1_stride", "row2_naive_chunk", "row3_masked_sim3",
        "row5_asymstream_tier1", "row5b_asymstream_gcr", "row5c_asymstream_gcr_trajbank",
        "row5d_asymstream_wave1_gcr_2pass", "row5e_asymstream_wave2_salad_fast",
        "row5f_asymstream_wave3_trackon2",
    ]),
    ("ablation_bonn_test", "bonn", "test", [
        "row2_naive_chunk", "row3_masked_sim3", "row5_asymstream_tier1",
        "row5b_asymstream_gcr", "row5c_asymstream_gcr_trajbank",
        "row5d_asymstream_wave1_gcr_2pass", "row5e_asymstream_wave2_salad_fast",
        "row5f_asymstream_wave3_trackon2",
    ]),
    ("ablation_pointodyssey_sample", "pointodyssey", "sample", [
        "row2_naive_chunk", "row3_masked_sim3", "row4_hybrid_window",
        "row5_asymstream_tier1", "row5b_asymstream_gcr", "row5c_asymstream_gcr_trajbank",
        "row5d_asymstream_wave1_gcr_2pass", "row5e_asymstream_wave2_salad_fast",
        "row5f_asymstream_wave3_trackon2", "row6_stage1_proto", "row6b_stage1_proto",
        "row6_asymstream_tier2",
    ]),
    ("ablation_pointodyssey_test", "pointodyssey", "test", [
        "row0_full_joint", "row1_stride", "row2_naive_chunk", "row3_masked_sim3",
        "row4_hybrid_window", "row5_asymstream_tier1", "row5b_asymstream_gcr",
        "row5c_asymstream_gcr_trajbank", "row5d_asymstream_wave1_gcr_2pass",
        "row5e_asymstream_wave2_salad_fast", "row5f_asymstream_wave3_trackon2",
        "row6_asymstream_tier2", "row6b_asymstream_tier2_deltanet",
        "row6c_asymstream_best_tier1_deltanet",
    ]),
    ("ablation_tapvid3d_pstudio16_test", "tapvid3d_pstudio", "test", [
        "row5_pstudio16", "row5b_pstudio16", "row5c_pstudio16",
        "row5d_pstudio16", "row5e_pstudio16", "row5f_pstudio16",
        "row6_stage1_pstudio16", "row6b_stage1_pstudio16",
    ]),
    ("ablation_tapvid3d_pstudio_test", "tapvid3d_pstudio", "test", [
        "row2_naive_chunk", "row5_asymstream_tier1", "row5b_asymstream_gcr",
        "row5c_asymstream_gcr_trajbank", "row5d_asymstream_wave1_gcr_2pass",
        "row5e_asymstream_wave2_salad_fast", "row5f_asymstream_wave3_trackon2",
        "row6_asymstream_tier2", "row6b_asymstream_tier2_deltanet",
        "row6c_asymstream_best_tier1_deltanet",
    ]),
    ("ablation_sintel_test", "sintel", "test", [
        "row2_naive_chunk", "row5_asymstream_tier1", "row5b_asymstream_gcr",
        "row5c_asymstream_gcr_trajbank", "row5d_asymstream_wave1_gcr_2pass",
        "row5e_asymstream_wave2_salad_fast", "row5f_asymstream_wave3_trackon2",
    ]),
]

for out_stem, ds, split, names in specs:
    rows = []
    for name in names:
        p = root / "outputs" / ds / f"{name}_{ds}_{split}_results.json"
        if p.is_file():
            with p.open() as fh:
                rows.extend(json.load(fh).get("summary", []))
    if rows:
        print(f"\n=== Combined {out_stem} ===")
        print(format_markdown_table(rows))
        save_eval_results(root / "outputs/ablation_suite", out_stem, rows, {"rows": rows})
PYEOF
  then
    record_failure "rebuild_tables failed"
  fi
}

main() {
  log "=== Unified Master Experiment & Multi-Domain Training Pipeline Started ==="
  wait_for_gpu_free

  # =========================================================================
  # PHASE 1: Fast Wave 1-3 Tier-1 Shootout + Bonn 8/8 Refresh
  # =========================================================================
  log "=== PHASE 1: Wave 1-3 Tier-1 Shootout (TUM 4 + Bonn 8/8 + PO-sample) ==="
  run_eval_if_needed "${ROOT}/configs/ablations/row2_naive_chunk.yaml" "bonn" "test" 8
  run_eval_if_needed "${ROOT}/configs/ablations/row3_masked_sim3.yaml" "bonn" "test" 8
  run_eval_if_needed "${ROOT}/configs/ablations/row5_asymstream_tier1.yaml" "bonn" "test" 8

  WAVE_CFGS=(
    "row5b_asymstream_gcr.yaml"
    "row5c_asymstream_gcr_trajbank.yaml"
    "row5d_asymstream_wave1_gcr_2pass.yaml"
    "row5e_asymstream_wave2_salad_fast.yaml"
    "row5f_asymstream_wave3_trackon2.yaml"
  )
  for yml in "${WAVE_CFGS[@]}"; do
    cfg_path="${ROOT}/configs/ablations/${yml}"
    run_eval_if_needed "${cfg_path}" "tum_dynamics" "test" 4
    run_eval_if_needed "${cfg_path}" "bonn" "test" 8
    run_eval_if_needed "${cfg_path}" "pointodyssey" "sample" 2 "max_frames=256"
  done

  rebuild_tables
  if ! "${PY}" "${ROOT}/scripts/select_best_tier1.py"; then
    record_failure "select_best_tier1.py failed; falling back to row5_asymstream_tier1.yaml"
  fi
  BEST_TIER1_YAML="row5_asymstream_tier1.yaml"
  if [[ -f "${ROOT}/outputs/ablation_suite/best_tier1_config.txt" ]]; then
    CAND_YAML=$(cat "${ROOT}/outputs/ablation_suite/best_tier1_config.txt" | tr -d '[:space:]')
    if [[ -n "${CAND_YAML}" && -f "${ROOT}/configs/ablations/${CAND_YAML}" ]]; then
      BEST_TIER1_YAML="${CAND_YAML}"
    fi
  fi
  BEST_TIER1_NAME="${BEST_TIER1_YAML%.yaml}"
  BEST_SHORT="${BEST_TIER1_NAME%%_*}"
  log "[PHASE 1 DONE] Winning Tier-1 config: ${BEST_TIER1_YAML}"

  # =========================================================================
  # PHASE 2: Stage-1 Multi-Domain Tier-2 Prototype Training & Quick Zero-Shot Eval
  # =========================================================================
  log "=== PHASE 2: Stage-1 Multi-Domain Tier-2 Prototype Caching & Training ==="
  cache_available_domains "val" 120 40

  STAGE1_CACHE=$(join_existing_caches \
    "${ROOT}/outputs/tier2_cache/pointodyssey_val" \
    "${ROOT}/outputs/tier2_cache/stereo4d_train" \
    "${ROOT}/outputs/tier2_cache/dynamic_replica_train" \
    "${ROOT}/outputs/tier2_cache/tum_selfsup" \
    "${ROOT}/outputs/tier2_cache/bonn_selfsup" \
    "${ROOT}/outputs/tier2_cache/sintel_selfsup")

  VAL_PROTO_CACHE="${ROOT}/outputs/tier2_cache/pointodyssey_val"
  if [[ ! -d "${VAL_PROTO_CACHE}" ]] || [[ $(find "${VAL_PROTO_CACHE}" -maxdepth 1 -name "*.npz" | wc -l) -eq 0 ]]; then
    VAL_PROTO_CACHE="${ROOT}/outputs/tier2_cache/stereo4d_train"
  fi

  if [[ -n "${STAGE1_CACHE}" ]]; then
    if [[ ! -f "${ROOT}/checkpoints/tier2_ssm_stage1/best.pt" ]]; then
      wait_for_gpu_free
      log "[STAGE 1] Training row6 SSM prototype on: ${STAGE1_CACHE}"
      if ! "${PY}" "${ROOT}/scripts/train_tier2_refiner.py" \
        --config "${ROOT}/configs/ablations/row6_asymstream_tier2.yaml" \
        --train-cache "${STAGE1_CACHE}" \
        --val-cache "${VAL_PROTO_CACHE}" \
        --save-dir "${ROOT}/checkpoints/tier2_ssm_stage1" \
        --seq-len 256 --group-size 16 --epochs 20 --lambda-selfsup 0.25; then
        record_failure "Stage-1 SSM training failed"
      fi
    fi

    if [[ ! -f "${ROOT}/checkpoints/tier2_deltanet_stage1/best.pt" ]]; then
      wait_for_gpu_free
      log "[STAGE 1] Training row6b GatedDeltaNet+EgoAllo+PeriodicRoll prototype on: ${STAGE1_CACHE}"
      if ! "${PY}" "${ROOT}/scripts/train_tier2_refiner.py" \
        --config "${ROOT}/configs/ablations/row6b_asymstream_tier2_deltanet.yaml" \
        --train-cache "${STAGE1_CACHE}" \
        --val-cache "${VAL_PROTO_CACHE}" \
        --save-dir "${ROOT}/checkpoints/tier2_deltanet_stage1" \
        --seq-len 256 --group-size 16 --epochs 20 --lambda-selfsup 0.25 --augment-periodic-roll; then
        record_failure "Stage-1 GatedDeltaNet training failed"
      fi
    fi

    if [[ -f "${ROOT}/checkpoints/tier2_ssm_stage1/best.pt" ]]; then
      run_eval_if_needed "${ROOT}/configs/ablations/row6_asymstream_tier2.yaml" "pointodyssey" "sample" 2 \
        "name=row6_stage1_proto" "max_frames=256" "ssm_refiner.checkpoint=${ROOT}/checkpoints/tier2_ssm_stage1/best.pt"
    fi
    if [[ -f "${ROOT}/checkpoints/tier2_deltanet_stage1/best.pt" ]]; then
      run_eval_if_needed "${ROOT}/configs/ablations/row6b_asymstream_tier2_deltanet.yaml" "pointodyssey" "sample" 2 \
        "name=row6b_stage1_proto" "max_frames=256" "ssm_refiner.checkpoint=${ROOT}/checkpoints/tier2_deltanet_stage1/best.pt"
    fi

    if [[ "$(count_tapvid_pstudio)" -ge 16 ]]; then
      run_eval_if_needed "${ROOT}/configs/ablations/row5_asymstream_tier1.yaml" "tapvid3d_pstudio" "test" 16 \
        "--max-seqs=16" "name=row5_pstudio16"
      if [[ "${BEST_TIER1_YAML}" != "row5_asymstream_tier1.yaml" ]]; then
        run_eval_if_needed "${ROOT}/configs/ablations/${BEST_TIER1_YAML}" "tapvid3d_pstudio" "test" 16 \
          "--max-seqs=16" "name=${BEST_SHORT}_pstudio16"
      fi
      if [[ -f "${ROOT}/checkpoints/tier2_ssm_stage1/best.pt" ]]; then
        run_eval_if_needed "${ROOT}/configs/ablations/row6_asymstream_tier2.yaml" "tapvid3d_pstudio" "test" 16 \
          "--max-seqs=16" "name=row6_stage1_pstudio16" "ssm_refiner.checkpoint=${ROOT}/checkpoints/tier2_ssm_stage1/best.pt"
      fi
      if [[ -f "${ROOT}/checkpoints/tier2_deltanet_stage1/best.pt" ]]; then
        run_eval_if_needed "${ROOT}/configs/ablations/row6b_asymstream_tier2_deltanet.yaml" "tapvid3d_pstudio" "test" 16 \
          "--max-seqs=16" "name=row6b_stage1_pstudio16" "ssm_refiner.checkpoint=${ROOT}/checkpoints/tier2_deltanet_stage1/best.pt"
      fi
    fi
    rebuild_tables
  fi

  # =========================================================================
  # PHASE 3: Evaluate GCR & Winning Tier-1 Config on Full 13-Seq PointOdyssey test
  # =========================================================================
  log "=== PHASE 3: Winning Tier-1 Evaluation on Full 13-Seq PointOdyssey test ==="
  run_eval_if_needed "${ROOT}/configs/ablations/row5b_asymstream_gcr.yaml" "pointodyssey" "test" 13
  if [[ "${BEST_TIER1_YAML}" != "row5_asymstream_tier1.yaml" && "${BEST_TIER1_YAML}" != "row5b_asymstream_gcr.yaml" ]]; then
    run_eval_if_needed "${ROOT}/configs/ablations/${BEST_TIER1_YAML}" "pointodyssey" "test" 13
  fi
  rebuild_tables

  # =========================================================================
  # PHASE 4: Full Multi-Domain Stage-2 Training & Final Held-Out Evaluations
  # =========================================================================
  log "=== PHASE 4: Waiting for PointOdyssey train extraction for Full Stage-2 Training ==="
  while [[ "$(count_pointodyssey_split train)" -eq 0 ]]; do
    log "[WAIT] PointOdyssey train still downloading/extracting; checking again in 120s..."
    sleep 120
  done

  cache_available_domains "train" 300 100

  # Strictly exclude pointodyssey_val, pointodyssey/test, and tapvid3d from training!
  FULL_TRAIN_CACHE=$(join_existing_caches \
    "${ROOT}/outputs/tier2_cache/pointodyssey_train" \
    "${ROOT}/outputs/tier2_cache/stereo4d_train" \
    "${ROOT}/outputs/tier2_cache/dynamic_replica_train" \
    "${ROOT}/outputs/tier2_cache/tum_selfsup" \
    "${ROOT}/outputs/tier2_cache/bonn_selfsup" \
    "${ROOT}/outputs/tier2_cache/sintel_selfsup")

  VAL_CACHE="${ROOT}/outputs/tier2_cache/pointodyssey_val"
  if [[ ! -d "${VAL_CACHE}" ]] || [[ $(find "${VAL_CACHE}" -maxdepth 1 -name "*.npz" | wc -l) -eq 0 ]]; then
    VAL_CACHE="${ROOT}/outputs/tier2_cache/pointodyssey_train"
  fi

  if [[ ! -f "${ROOT}/checkpoints/tier2_ssm/best.pt" && -n "${FULL_TRAIN_CACHE}" ]]; then
    wait_for_gpu_free
    log "[STAGE 2] Training full row6 SSM Refiner on: ${FULL_TRAIN_CACHE} (val=${VAL_CACHE})"
    if ! "${PY}" "${ROOT}/scripts/train_tier2_refiner.py" \
      --config "${ROOT}/configs/ablations/row6_asymstream_tier2.yaml" \
      --train-cache "${FULL_TRAIN_CACHE}" \
      --val-cache "${VAL_CACHE}" \
      --save-dir "${ROOT}/checkpoints/tier2_ssm" \
      --seq-len 256 --group-size 16 --epochs 30 --lambda-selfsup 0.25; then
      record_failure "Stage-2 full SSM training failed"
    fi
  fi

  if [[ ! -f "${ROOT}/checkpoints/tier2_deltanet/best.pt" && -n "${FULL_TRAIN_CACHE}" ]]; then
    wait_for_gpu_free
    log "[STAGE 2] Training full row6b GatedDeltaNet Refiner on: ${FULL_TRAIN_CACHE} (val=${VAL_CACHE})"
    if ! "${PY}" "${ROOT}/scripts/train_tier2_refiner.py" \
      --config "${ROOT}/configs/ablations/row6b_asymstream_tier2_deltanet.yaml" \
      --train-cache "${FULL_TRAIN_CACHE}" \
      --val-cache "${VAL_CACHE}" \
      --save-dir "${ROOT}/checkpoints/tier2_deltanet" \
      --seq-len 256 --group-size 16 --epochs 30 --lambda-selfsup 0.25 --augment-periodic-roll; then
      record_failure "Stage-2 full GatedDeltaNet training failed"
    fi
  fi

  # Final Held-Out PointOdyssey test (13 sequences)
  if [[ -f "${ROOT}/checkpoints/tier2_ssm/best.pt" ]]; then
    run_eval_if_needed "${ROOT}/configs/ablations/row6_asymstream_tier2.yaml" "pointodyssey" "test" 13 \
      "ssm_refiner.checkpoint=${ROOT}/checkpoints/tier2_ssm/best.pt"
  fi
  if [[ -f "${ROOT}/checkpoints/tier2_deltanet/best.pt" ]]; then
    run_eval_if_needed "${ROOT}/configs/ablations/row6b_asymstream_tier2_deltanet.yaml" "pointodyssey" "test" 13 \
      "ssm_refiner.checkpoint=${ROOT}/checkpoints/tier2_deltanet/best.pt"
    if [[ -f "${ROOT}/configs/ablations/row6c_asymstream_best_tier1_deltanet.yaml" ]]; then
      run_eval_if_needed "${ROOT}/configs/ablations/row6c_asymstream_best_tier1_deltanet.yaml" "pointodyssey" "test" 13 \
        "ssm_refiner.checkpoint=${ROOT}/checkpoints/tier2_deltanet/best.pt"
    fi
  fi

  # Final Held-Out Full Zero-Shot TAPVid-3D PStudio (156 sequences)
  if [[ "$(count_tapvid_pstudio)" -ge 150 ]]; then
    run_eval_if_needed "${ROOT}/configs/ablations/row2_naive_chunk.yaml" "tapvid3d_pstudio" "test" 150
    run_eval_if_needed "${ROOT}/configs/ablations/row5_asymstream_tier1.yaml" "tapvid3d_pstudio" "test" 150
    if [[ "${BEST_TIER1_YAML}" != "row5_asymstream_tier1.yaml" ]]; then
      run_eval_if_needed "${ROOT}/configs/ablations/${BEST_TIER1_YAML}" "tapvid3d_pstudio" "test" 150
    fi
    if [[ -f "${ROOT}/checkpoints/tier2_ssm/best.pt" ]]; then
      run_eval_if_needed "${ROOT}/configs/ablations/row6_asymstream_tier2.yaml" "tapvid3d_pstudio" "test" 150 \
        "ssm_refiner.checkpoint=${ROOT}/checkpoints/tier2_ssm/best.pt"
    fi
    if [[ -f "${ROOT}/checkpoints/tier2_deltanet/best.pt" ]]; then
      run_eval_if_needed "${ROOT}/configs/ablations/row6b_asymstream_tier2_deltanet.yaml" "tapvid3d_pstudio" "test" 150 \
        "ssm_refiner.checkpoint=${ROOT}/checkpoints/tier2_deltanet/best.pt"
      if [[ -f "${ROOT}/configs/ablations/row6c_asymstream_best_tier1_deltanet.yaml" ]]; then
        run_eval_if_needed "${ROOT}/configs/ablations/row6c_asymstream_best_tier1_deltanet.yaml" "tapvid3d_pstudio" "test" 150 \
          "ssm_refiner.checkpoint=${ROOT}/checkpoints/tier2_deltanet/best.pt"
      fi
    fi
  fi

  # Final MPI-Sintel benchmark if ready
  if sintel_ready; then
    run_eval_if_needed "${ROOT}/configs/ablations/row2_naive_chunk.yaml" "sintel" "test" 14
    run_eval_if_needed "${ROOT}/configs/ablations/row5_asymstream_tier1.yaml" "sintel" "test" 14
    if [[ "${BEST_TIER1_YAML}" != "row5_asymstream_tier1.yaml" ]]; then
      run_eval_if_needed "${ROOT}/configs/ablations/${BEST_TIER1_YAML}" "sintel" "test" 14
    fi
  fi

  rebuild_tables
  if [[ -f "${FAIL_LOG}" ]]; then
    log "=== Unified Master Experiment Pipeline Completed WITH recorded non-fatal errors (see ${FAIL_LOG}) ==="
  else
    log "=== Unified Master Experiment Pipeline Completed Successfully (0 errors) ==="
  fi
}

main "$@"
