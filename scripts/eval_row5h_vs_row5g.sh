#!/usr/bin/env bash
# Paired verification of row5h (multi-keyframe GCR gauge + motion/k-center keyframes) vs row5g.
# Safely waits for any running GPU job (e.g., tier2_paired_20261201) before starting.
set -euo pipefail

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

ROOT="/home/zbf/Desktop/codecode"
PY="/home/zbf/miniconda3/envs/pi4_stream/bin/python"
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

CFG_5H="${ROOT}/configs/ablations/row5h_asymstream_pose_gcr_v2.yaml"
WAIT_FOR_IDLE="${WAIT_FOR_IDLE:-1}"
RUN_POINTODYSSEY="${RUN_POINTODYSSEY:-1}"

log() {
  printf "[%s] %s\n" "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

wait_for_gpu_free() {
  while true; do
    if pgrep -f "run_paired_refiner.py|cache_tier2_features.py|train_tier2_refiner.py|compare_tier2_validation.py|eval_pstudio_transfer.py|run_eval.py" >/dev/null 2>&1; then
      log "[WAIT] Active GPU job detected; sleeping 60s..."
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
if [[ "${WAIT_FOR_IDLE}" == "1" ]]; then
  wait_for_gpu_free
fi

log "=== Stage 1: Evaluating row5h on Bonn (8), TUM Dynamics (4), Sintel (21) ==="
for ds in bonn tum_dynamics sintel; do
  log "Running row5h on ${ds}..."
  "${PY}" -u scripts/run_eval.py \
    --config "${CFG_5H}" \
    --dataset "${ds}" --split test
done

if [[ -d "${ROOT}/data/tum_long" ]]; then
  log "Running row5h on tum_long..."
  "${PY}" -u scripts/run_eval.py \
    --config "${CFG_5H}" \
    --dataset tum_long --split test
fi

if [[ "${RUN_POINTODYSSEY}" == "1" ]]; then
  log "=== Stage 2: Evaluating row5h on PointOdyssey test (13) ==="
  "${PY}" -u scripts/run_eval.py \
    --config "${CFG_5H}" \
    --dataset pointodyssey --split test
fi

log "=== Stage 3: Printing row5g vs row5h paired comparison ==="
"${PY}" - <<'EOF'
import json
from pathlib import Path

root = Path("/home/zbf/Desktop/codecode/outputs")
for ds in ["bonn", "tum_dynamics", "sintel", "pointodyssey"]:
    p5g = root / ds / f"row5g_asymstream_pose_gcr_{ds}_test_results.json"
    p5h = root / ds / f"row5h_asymstream_pose_gcr_v2_{ds}_test_results.json"
    if not (p5g.exists() and p5h.exists()):
        continue
    s5g = json.loads(p5g.read_text())["summary"]
    s5h = json.loads(p5h.read_text())["summary"]
    if isinstance(s5g, list): s5g = s5g[0]
    if isinstance(s5h, list): s5h = s5h[0]
    keys = [k for k in ("ate_rmse", "abs_rel", "delta_125", "rpe_trans", "aj_3d", "aj_3d_reapp", "survival_3d", "max_peak_vram_gib") if k in s5h]
    line = " | ".join(f"{k}: {s5g.get(k, 0):.4f}->{s5h.get(k, 0):.4f}" for k in keys)
    print(f"[{ds}] {line}")
EOF

log "=== row5h verification completed ==="
