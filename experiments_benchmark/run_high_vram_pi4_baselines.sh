#!/usr/bin/env bash
set -euo pipefail

# Run original Pi4 high-VRAM upper bounds + large-window baselines on >=80GB GPUs.
# Usage:
#   bash experiments_benchmark/run_high_vram_pi4_baselines.sh [--data-root ./data]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${ROOT_DIR}/data"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root)
      DATA_ROOT="${2:-}"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

export PYTHONUNBUFFERED=1

run_case() {
  local cfg="$1"
  local ds="$2"
  local split="$3"
  echo "============================================================"
  echo "[RUN] $(basename "${cfg}" .yaml) on ${ds} (${split})"
  echo "============================================================"
  if ! "${PY_BIN}" "${ROOT_DIR}/scripts/run_eval.py" \
    --config "${cfg}" \
    --dataset "${ds}" \
    --split "${split}" \
    --data-root "${DATA_ROOT}"; then
    echo "[WARN] Failed or OOM: $(basename "${cfg}" .yaml) on ${ds} (${split}); continuing..."
  fi
}

CFGS=(
  "${ROOT_DIR}/experiments_benchmark/configs_high_vram/row0_full_joint_highvram.yaml"
  "${ROOT_DIR}/experiments_benchmark/configs_high_vram/row1_stride_240f_highvram.yaml"
  "${ROOT_DIR}/experiments_benchmark/configs_high_vram/row2_naive_chunk_w128.yaml"
  "${ROOT_DIR}/experiments_benchmark/configs_high_vram/row2_naive_chunk_w256.yaml"
  "${ROOT_DIR}/experiments_benchmark/configs_high_vram/row5_asymstream_w128_highvram.yaml"
)

for cfg in "${CFGS[@]}"; do
  [[ -d "${DATA_ROOT}/tum_dynamics" ]] && run_case "${cfg}" "tum_dynamics" "test"
  [[ -d "${DATA_ROOT}/tum_long" ]] && run_case "${cfg}" "tum_long" "test"
  [[ -d "${DATA_ROOT}/bonn" ]] && run_case "${cfg}" "bonn" "test"
  [[ -d "${DATA_ROOT}/sintel" ]] && run_case "${cfg}" "sintel" "test"
  [[ -d "${DATA_ROOT}/tapvid3d/pstudio" ]] && run_case "${cfg}" "tapvid3d_pstudio" "test"
  [[ -d "${DATA_ROOT}/tapvid3d/adt" ]] && run_case "${cfg}" "tapvid3d_adt" "test"
  [[ -d "${DATA_ROOT}/tapvid3d/drivetrack" ]] && run_case "${cfg}" "tapvid3d_drivetrack" "test"
  [[ -d "${DATA_ROOT}/pointodyssey/test" ]] && run_case "${cfg}" "pointodyssey" "test"
done

echo "=== Merging Multi-Server Comparison Tables ==="
"${PY_BIN}" "${ROOT_DIR}/experiments_benchmark/merge_multi_server_tables.py"
echo "=== High-VRAM Baseline Suite Finished ==="
