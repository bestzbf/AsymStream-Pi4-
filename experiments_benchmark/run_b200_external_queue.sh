#!/usr/bin/env bash
set -euo pipefail

# Resumable prioritized single-GPU B200 external baseline & Pi4 upper-bound queue runner.
# Automatically exports frozen manifests from coverage.json and isolates per-job failures.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="${PYTHON_BIN:-python}"
TIER="p0"
GPU_ID="${CUDA_VISIBLE_DEVICES:-}"
DATA_ROOT="${ROOT_DIR}/data"
ASSET_ROOT=""
MVMC_ROOT=""
PI4_SOURCE=""
MANIFEST_DIR=""
OUTPUT_ROOT="${ROOT_DIR}/outputs_b200_external"
JOBS_JSON="${ROOT_DIR}/experiments_benchmark/results/b200_full_single_gpu_20261128/jobs_external_priority.json"
COVERAGE_JSON="${ROOT_DIR}/experiments_benchmark/results/b200_full_single_gpu_20261128/coverage.json"
DRY_RUN=0

usage() {
  cat <<EOF
Usage: bash experiments_benchmark/run_b200_external_queue.sh [options]
  --tier p0|p1|p2|all        Priority tier to run (default: p0)
  --gpu <id>                 Single GPU index for CUDA_VISIBLE_DEVICES (required unless --dry-run)
  --data-root <dir>          Dataset root containing tum_dynamics, bonn, tum_long, pointodyssey, tapvid3d
  --asset-root <dir>         External baseline sources & weights root
  --mvmc-root <dir>          MVMC tracker library root (optional; skips omega-* jobs if omitted)
  --pi4-source <dir>         Optional patched Pi4 checkout for --tracker-window-on-gpu
  --manifest-dir <dir>       Optional dir containing <group>.json manifests (auto-exported from coverage.json if omitted)
  --output-root <dir>        Output directory (default: ./outputs_b200_external)
  --jobs-json <path>         Priority queue JSON
  --dry-run                  Print resolved commands without running on GPU
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier) TIER="${2,,}"; shift 2 ;;
    --gpu) GPU_ID="${2:-}"; shift 2 ;;
    --data-root) DATA_ROOT="${2:-}"; shift 2 ;;
    --asset-root) ASSET_ROOT="${2:-}"; shift 2 ;;
    --mvmc-root) MVMC_ROOT="${2:-}"; shift 2 ;;
    --pi4-source) PI4_SOURCE="${2:-}"; shift 2 ;;
    --manifest-dir) MANIFEST_DIR="${2:-}"; shift 2 ;;
    --output-root) OUTPUT_ROOT="${2:-}"; shift 2 ;;
    --jobs-json) JOBS_JSON="${2:-}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

case "${TIER}" in
  p0|p1|p2|all) ;;
  *) echo "Invalid --tier '${TIER}'. Expected p0|p1|p2|all." >&2; exit 1 ;;
esac

if [[ "${DRY_RUN}" -eq 0 ]]; then
  if [[ -z "${GPU_ID}" ]]; then
    echo "Error: pass --gpu <id> (or set CUDA_VISIBLE_DEVICES to a single GPU)." >&2
    exit 1
  fi
  if [[ -z "${ASSET_ROOT}" ]]; then
    echo "Error: pass --asset-root <dir> pointing to external sources & weights." >&2
    exit 1
  fi
fi

mkdir -p "${OUTPUT_ROOT}"
if [[ -z "${MANIFEST_DIR}" ]]; then
  MANIFEST_DIR="${OUTPUT_ROOT}/_manifests"
fi
mkdir -p "${MANIFEST_DIR}"

# Export exact frozen manifests from coverage.json if not already present
"${PY_BIN}" - "${COVERAGE_JSON}" "${MANIFEST_DIR}" <<'PYEOF'
import json
import sys
from pathlib import Path

cov_path = Path(sys.argv[1])
man_dir = Path(sys.argv[2])
scopes = json.loads(cov_path.read_text(encoding="utf-8")).get("scopes", {})
for group, info in scopes.items():
    manifest = info.get("manifest")
    if not manifest:
        continue
    out = man_dir / f"{group}.json"
    if not out.exists():
        out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PYEOF

FAIL_LOG="${OUTPUT_ROOT}/failed_jobs.log"
export PYTHONUNBUFFERED=1

mapfile -t JOB_LINES < <("${PY_BIN}" - "${JOBS_JSON}" "${TIER}" <<'PYEOF'
import json
import sys

jobs_path, tier = sys.argv[1], sys.argv[2].lower()
jobs = json.load(open(jobs_path, encoding="utf-8"))["jobs"]
for job in jobs:
    prio = str(job["priority"]).lower()
    if tier == "all" or prio == tier:
        req = "1" if job.get("requires_mvmc") else "0"
        print(f"{job['priority']}\t{job['group']}\t{job['method']}\t{req}")
PYEOF
)

echo "=== B200 External Queue: tier=${TIER}, jobs=${#JOB_LINES[@]}, dry_run=${DRY_RUN} ==="

for line in "${JOB_LINES[@]}"; do
  IFS=$'\t' read -r prio group method req_mvmc <<< "${line}"
  manifest="${MANIFEST_DIR}/${group}.json"
  out_dir="${OUTPUT_ROOT}/${group}/${method}"
  res_json="${out_dir}/results.json"

  if [[ ! -f "${manifest}" ]]; then
    echo "[WARN] Missing manifest ${manifest}; skipping ${prio} ${group}/${method}"
    continue
  fi
  if [[ "${req_mvmc}" == "1" && -z "${MVMC_ROOT}" ]]; then
    echo "[SKIP] ${prio} ${group}/${method} requires --mvmc-root"
    continue
  fi

  is_done=$("${PY_BIN}" - "${manifest}" "${res_json}" <<'PYEOF'
import json, sys
from pathlib import Path
man = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
res_p = Path(sys.argv[2])
if not res_p.is_file():
    print("0")
    raise SystemExit
try:
    res = json.loads(res_p.read_text(encoding="utf-8"))
    done = int(res.get("num_scored", 0)) + int(res.get("num_oom", 0))
    print("1" if done == int(man["num_sequences"]) else "0")
except Exception:
    print("0")
PYEOF
)
  if [[ "${is_done}" == "1" ]]; then
    echo "[SKIP] Already finished: ${prio} ${group}/${method}"
    continue
  fi

  cmd=(
    "${PY_BIN}" "${ROOT_DIR}/experiments_benchmark/run_full_benchmark.py"
    --manifest "${manifest}"
    --method "${method}"
    --data-root "${DATA_ROOT}"
    --asset-root "${ASSET_ROOT}"
    --output "${out_dir}"
  )
  if [[ "${req_mvmc}" == "1" ]]; then
    cmd+=(--mvmc-root "${MVMC_ROOT}")
  fi
  if [[ "${method}" == "asymstream-tier1" ]]; then
    cmd+=(--tracker-window-on-gpu)
    if [[ -n "${PI4_SOURCE}" ]]; then
      cmd+=(--pi4-source "${PI4_SOURCE}")
    fi
  fi

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN][${prio}] CUDA_VISIBLE_DEVICES=${GPU_ID:-0} ${cmd[*]}"
  else
    echo "============================================================"
    echo "[RUN][${prio}] ${group} | ${method} -> ${out_dir}"
    echo "============================================================"
    if ! CUDA_VISIBLE_DEVICES="${GPU_ID}" "${cmd[@]}"; then
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAILED ${prio} ${group}/${method}" | tee -a "${FAIL_LOG}"
    fi
  fi
done

echo "=== B200 Queue Tier '${TIER}' Complete ==="
