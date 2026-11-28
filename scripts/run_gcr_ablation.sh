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
    log "[WAIT] Active benchmark still running on RTX 3090; waiting 60s before GCR ablation..."
    sleep 60
  done
}

main() {
  wait_for_gpu_free

  log "=== [1/5] TUM RGB-D Dynamics: row5b_asymstream_gcr ==="
  "${PY}" "${ROOT}/scripts/run_eval.py" \
    --config "${ROOT}/configs/ablations/row5b_asymstream_gcr.yaml" \
    --dataset tum_dynamics

  log "=== [2/5] TUM RGB-D Dynamics: row5c_asymstream_gcr_trajbank ==="
  "${PY}" "${ROOT}/scripts/run_eval.py" \
    --config "${ROOT}/configs/ablations/row5c_asymstream_gcr_trajbank.yaml" \
    --dataset tum_dynamics

  log "=== [3/5] Bonn RGB-D Dynamic: row5b_asymstream_gcr ==="
  "${PY}" "${ROOT}/scripts/run_eval.py" \
    --config "${ROOT}/configs/ablations/row5b_asymstream_gcr.yaml" \
    --dataset bonn

  log "=== [4/5] Bonn RGB-D Dynamic: row5c_asymstream_gcr_trajbank ==="
  "${PY}" "${ROOT}/scripts/run_eval.py" \
    --config "${ROOT}/configs/ablations/row5c_asymstream_gcr_trajbank.yaml" \
    --dataset bonn

  log "=== [5/5] PointOdyssey sample (256f) & full 13-seq test: row5b_asymstream_gcr ==="
  "${PY}" "${ROOT}/scripts/run_eval.py" \
    --config "${ROOT}/configs/ablations/row5b_asymstream_gcr.yaml" \
    --dataset pointodyssey --split sample --override max_frames=256

  "${PY}" "${ROOT}/scripts/run_eval.py" \
    --config "${ROOT}/configs/ablations/row5b_asymstream_gcr.yaml" \
    --dataset pointodyssey --split test

  log "=== Rebuilding Combined Ablation Tables ==="
  "${PY}" -c "
import json
from pathlib import Path
from asymstream_pi4.evaluation.reporting import format_markdown_table, save_eval_results

root = Path('${ROOT}')
for ds, split, names in [
    ('tum_dynamics', 'test', ['row0_full_joint', 'row1_stride', 'row2_naive_chunk', 'row3_masked_sim3', 'row5_asymstream_tier1', 'row5b_asymstream_gcr', 'row5c_asymstream_gcr_trajbank']),
    ('bonn', 'test', ['row2_naive_chunk', 'row3_masked_sim3', 'row5_asymstream_tier1', 'row5b_asymstream_gcr', 'row5c_asymstream_gcr_trajbank']),
    ('pointodyssey', 'test', ['row0_full_joint', 'row1_stride', 'row2_naive_chunk', 'row3_masked_sim3', 'row4_hybrid_window', 'row5_asymstream_tier1', 'row5b_asymstream_gcr']),
]:
    rows = []
    for name in names:
        p = root / 'outputs' / ds / f'{name}_{ds}_{split}_results.json'
        if p.is_file():
            with p.open() as fh:
                rows.extend(json.load(fh)['summary'])
    if rows:
        print(f'--- {ds} ({split}) ---')
        print(format_markdown_table(rows))
        save_eval_results(root / 'outputs/ablation_suite', f'ablation_{ds}_{split}', rows, {'rows': rows})
"
  log "=== GCR Ablation Suite Completed ==="
}

main "$@"
