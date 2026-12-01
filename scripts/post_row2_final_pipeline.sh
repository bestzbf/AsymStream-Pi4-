#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

PY=/home/zbf/miniconda3/envs/pi4_stream/bin/python
ROOT=/home/zbf/Desktop/codecode
LOG_DIR="${ROOT}/logs"
FAIL_LOG="${LOG_DIR}/post_row2_failures.log"
mkdir -p "${LOG_DIR}" "${ROOT}/outputs/ablation_suite" "${ROOT}/outputs/merged_paper_tables"

exec 9>"${LOG_DIR}/.post_row2_pipeline.lock"
if ! flock -n 9; then
  echo "[SKIP] Another post_row2_final_pipeline.sh instance already holds .post_row2_pipeline.lock"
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
    log "[WAIT] Active RTX 3090 job still running (e.g., row2 PStudio); checking again in 60s..."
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

  local cfg_name
  cfg_name=$(basename "${cfg_yaml}" .yaml)
  local tok
  for tok in "$@"; do
    if [[ "${tok}" == name=* ]]; then
      cfg_name="${tok#name=}"
    fi
  done
  local out_json="${ROOT}/outputs/${dataset}/${cfg_name}_${dataset}_${split}_results.json"

  if needs_eval "${out_json}" "${min_seqs}"; then
    wait_for_gpu_free
    log "[EVAL] Running ${cfg_name} on ${dataset} (${split}) ..."
    local cmd=("${PY}" "${ROOT}/scripts/run_eval.py" --config "${cfg_yaml}" --dataset "${dataset}" --split "${split}")
    if [[ $# -gt 0 ]]; then
      cmd+=(--override "$@")
    fi
    if ! "${cmd[@]}"; then
      record_failure "run_eval failed: ${cfg_name} on ${dataset} (${split})"
    fi
  else
    log "[SKIP] Already complete (>=${min_seqs} seqs): ${out_json}"
  fi
}

rebuild_all_tables() {
  log "[TABLES] Rebuilding ablation_suite and merged_paper_tables ..."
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
        "row5f_asymstream_wave3_trackon2", "row5g_asymstream_pose_gcr",
    ]),
    ("ablation_bonn_test", "bonn", "test", [
        "row2_naive_chunk", "row3_masked_sim3", "row5_asymstream_tier1",
        "row5b_asymstream_gcr", "row5c_asymstream_gcr_trajbank",
        "row5d_asymstream_wave1_gcr_2pass", "row5e_asymstream_wave2_salad_fast",
        "row5f_asymstream_wave3_trackon2", "row5g_asymstream_pose_gcr",
    ]),
    ("ablation_tum_long_test", "tum_long", "test", [
        "row5_asymstream_tier1", "row5g_asymstream_pose_gcr",
    ]),
    ("ablation_pointodyssey_test", "pointodyssey", "test", [
        "row0_full_joint", "row1_stride", "row2_naive_chunk", "row3_masked_sim3",
        "row4_hybrid_window", "row5_asymstream_tier1", "row5b_asymstream_gcr",
        "row5d_asymstream_wave1_gcr_2pass", "row5g_asymstream_pose_gcr",
        "row6_asymstream_tier2", "row6b_asymstream_tier2_deltanet",
        "row6c_asymstream_best_tier1_deltanet", "row6d_asymstream_gcr_ssm",
    ]),
    ("ablation_tapvid3d_pstudio_test", "tapvid3d_pstudio", "test", [
        "row2_naive_chunk", "row5_asymstream_tier1", "row6_asymstream_tier2",
        "row6d_asymstream_gcr_ssm",
    ]),
    ("ablation_sintel_test", "sintel", "test", [
        "row2_naive_chunk", "row5_asymstream_tier1", "row5_single_chunk",
        "row5b_asymstream_gcr", "row5d_asymstream_wave1_gcr_2pass",
        "row5g_asymstream_pose_gcr",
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
    record_failure "rebuild local ablation tables failed"
  fi

  if [[ -f "${ROOT}/experiments_benchmark/merge_multi_server_tables.py" ]]; then
    if ! "${PY}" "${ROOT}/experiments_benchmark/merge_multi_server_tables.py" \
      --input-dirs "${ROOT}/outputs" "${ROOT}/outputs_external" \
      --output-dir "${ROOT}/outputs/merged_paper_tables"; then
      record_failure "merge_multi_server_tables failed"
    fi
  fi
}

main() {
  log "=== Controlled Sintel + Row 5g Geometry Verification Pipeline Started (waiting for live row2 PStudio) ==="
  wait_for_gpu_free
  log "[INFO] Live row2 PStudio finished! Stage 1: Controlled Sintel single-chunk & Row 5g verification (~25 min)."

  # Stage 1 (~25 min): Clean controlled Sintel single-chunk ablation + Row 5g across Sintel/TUM/Bonn
  run_eval_if_needed "${ROOT}/configs/ablations/row2_naive_chunk.yaml" "sintel" "test" 21
  run_eval_if_needed "${ROOT}/configs/ablations/row5_asymstream_tier1.yaml" "sintel" "test" 21 \
    "name=row5_single_chunk" "window.single_chunk_if_fits=true"
  run_eval_if_needed "${ROOT}/configs/ablations/row5g_asymstream_pose_gcr.yaml" "sintel" "test" 21
  run_eval_if_needed "${ROOT}/configs/ablations/row5g_asymstream_pose_gcr.yaml" "tum_dynamics" "test" 4
  run_eval_if_needed "${ROOT}/configs/ablations/row5g_asymstream_pose_gcr.yaml" "bonn" "test" 8
  if [[ -d "${ROOT}/data/tum_long" ]]; then
    run_eval_if_needed "${ROOT}/configs/ablations/row5g_asymstream_pose_gcr.yaml" "tum_long" "test" 2
  fi
  rebuild_all_tables

  # Stage 2 (~3.5h): Full 13-seq PointOdyssey test for Row 5g (Pose + Depth + 3D Tracking)
  # Note: Intentionally pauses before old Tier-2 v1 PStudio-156 so RTX 3090 stays free for Tier-2 v2 retraining.
  run_eval_if_needed "${ROOT}/configs/ablations/row5g_asymstream_pose_gcr.yaml" "pointodyssey" "test" 13
  rebuild_all_tables

  if [[ -f "${FAIL_LOG}" ]]; then
    log "=== Stage 1+2 Row 5g Verification Completed WITH recorded errors (see ${FAIL_LOG}) ==="
  else
    log "=== Stage 1+2 Row 5g Verification Completed Successfully (0 errors) ==="
  fi
}

main "$@"
