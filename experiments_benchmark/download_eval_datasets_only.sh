#!/usr/bin/env bash
set -euo pipefail

# Download ONLY evaluation benchmarks (~38 GB total; skips 134 GB PointOdyssey train).
# Usage:
#   bash experiments_benchmark/download_eval_datasets_only.sh [--data-root ./data] [--official-hf] [--proxy http://host:port]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${ROOT_DIR}/data"
USE_MIRROR=1
PROXY_URL=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root)
      DATA_ROOT="${2:-}"
      shift 2
      ;;
    --official-hf)
      USE_MIRROR=0
      shift
      ;;
    --hf-mirror)
      USE_MIRROR=1
      shift
      ;;
    --proxy)
      PROXY_URL="${2:-}"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "${PROXY_URL}" ]]; then
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
  CURL_PROXY_ARGS=(--noproxy '*')
else
  CURL_PROXY_ARGS=(-x "${PROXY_URL}")
fi

if [[ "${USE_MIRROR}" -eq 1 ]]; then
  HF_HOST="https://hf-mirror.com"
else
  HF_HOST="https://huggingface.co"
fi

ARCHIVE_DIR="${DATA_ROOT}/_archives"
mkdir -p "${ARCHIVE_DIR}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

download_file() {
  local url="$1"
  local dest="$2"
  mkdir -p "$(dirname "${dest}")"

  local remote_size
  remote_size=$(curl "${CURL_PROXY_ARGS[@]}" --http1.1 -sIL --connect-timeout 20 "${url}" 2>/dev/null \
    | awk 'tolower($1)=="content-length:" {val=$2} END {gsub(/\r/,"",val); print val}' || true)
  local local_size=0
  if [[ -f "${dest}" ]]; then
    local_size=$(stat -c%s "${dest}" 2>/dev/null || echo 0)
  fi
  if [[ "${remote_size}" =~ ^[0-9]+$ ]] && [[ "${remote_size}" -gt 0 ]] && [[ "${local_size}" -ge "${remote_size}" ]]; then
    log "[SKIP] $(basename "${dest}") already complete"
    return 0
  fi

  log "Downloading $(basename "${dest}") from ${url} ..."
  local attempt rc
  for attempt in $(seq 1 1000); do
    rc=0
    curl "${CURL_PROXY_ARGS[@]}" --http1.1 -fL -C - --retry 0 \
      --connect-timeout 25 --speed-limit 2048 --speed-time 60 \
      --progress-bar -o "${dest}" "${url}" || rc=$?
    if [[ "${rc}" -eq 0 ]]; then
      return 0
    fi
    log "[WARN] $(basename "${dest}") interrupted (rc=${rc}, attempt=${attempt}/1000), resuming in 3s..."
    sleep 3
  done
  return 1
}

# 1. TUM RGB-D Dynamics (4 sequences, ~2.3 GB)
mkdir -p "${DATA_ROOT}/tum_dynamics"
for seq in rgbd_dataset_freiburg3_walking_xyz rgbd_dataset_freiburg3_walking_rpy rgbd_dataset_freiburg3_walking_halfsphere rgbd_dataset_freiburg3_walking_static; do
  if [[ -f "${DATA_ROOT}/tum_dynamics/${seq}/groundtruth.txt" ]]; then
    log "[SKIP] TUM ${seq}"
    continue
  fi
  arc="${ARCHIVE_DIR}/${seq}.tgz"
  download_file "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/${seq}.tgz" "${arc}"
  tar -xzf "${arc}" -C "${DATA_ROOT}/tum_dynamics"
  rm -f "${arc}"
done

# 2. Bonn RGB-D Dynamic (8 sequences, ~3.0 GB)
mkdir -p "${DATA_ROOT}/bonn"
for seq in rgbd_bonn_balloon rgbd_bonn_balloon2 rgbd_bonn_crowd rgbd_bonn_crowd2 rgbd_bonn_crowd3 rgbd_bonn_person_tracking rgbd_bonn_person_tracking2 rgbd_bonn_moving_nonobstructing_box; do
  if [[ -f "${DATA_ROOT}/bonn/${seq}/groundtruth.txt" ]]; then
    log "[SKIP] Bonn ${seq}"
    continue
  fi
  arc="${ARCHIVE_DIR}/${seq}.zip"
  download_file "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/${seq}.zip" "${arc}"
  unzip -q -o "${arc}" -d "${DATA_ROOT}/bonn"
  rm -f "${arc}"
done

# 3. MPI-Sintel (~2.0 GB)
mkdir -p "${DATA_ROOT}/sintel"
if [[ ! -d "${DATA_ROOT}/sintel/training/final" || ! -d "${DATA_ROOT}/sintel/training/depth" ]]; then
  s_img="${ARCHIVE_DIR}/MPI-Sintel-training_images.zip"
  s_dep="${ARCHIVE_DIR}/MPI-Sintel-depth-training-20150305.zip"
  download_file "http://files.is.tue.mpg.de/sintel/MPI-Sintel-training_images.zip" "${s_img}"
  unzip -q -o "${s_img}" -d "${DATA_ROOT}/sintel" && rm -f "${s_img}"
  download_file "http://files.is.tue.mpg.de/jwulff/sintel/MPI-Sintel-depth-training-20150305.zip" "${s_dep}"
  unzip -q -o "${s_dep}" -d "${DATA_ROOT}/sintel" && rm -f "${s_dep}"
else
  log "[SKIP] MPI-Sintel already extracted"
fi

# 4. PointOdyssey sample (3.32 GB) + test (26.52 GB)
mkdir -p "${DATA_ROOT}/pointodyssey"
for split in sample test; do
  if [[ -d "${DATA_ROOT}/pointodyssey/${split}" ]] && [[ $(find "${DATA_ROOT}/pointodyssey/${split}" -maxdepth 3 -name "anno.npz" | wc -l) -gt 0 ]]; then
    log "[SKIP] PointOdyssey ${split}"
    continue
  fi
  arc="${ARCHIVE_DIR}/pointodyssey_${split}.tar.gz"
  download_file "${HF_HOST}/datasets/aharley/pointodyssey/resolve/main/${split}.tar.gz" "${arc}"
  mkdir -p "${DATA_ROOT}/pointodyssey/${split}"
  first_entry=$(tar -tf "${arc}" | head -n 1 || true)
  if [[ "${first_entry}" == "${split}/"* || "${first_entry}" == "./${split}/"* ]]; then
    tar -xzf "${arc}" -C "${DATA_ROOT}/pointodyssey"
  else
    tar -xzf "${arc}" -C "${DATA_ROOT}/pointodyssey/${split}"
  fi
  rm -f "${arc}"
done

# 5. TAPVid-3D PStudio (3.64 GB, 156 sequences)
mkdir -p "${DATA_ROOT}/tapvid3d"
if [[ $(find "${DATA_ROOT}/tapvid3d/pstudio" -maxdepth 2 -name "*.npz" 2>/dev/null | wc -l) -ge 150 ]]; then
  log "[SKIP] TAPVid-3D pstudio"
else
  arc="${ARCHIVE_DIR}/pstudio.tar.gz"
  download_file "${HF_HOST}/datasets/ZhengGuangze/TAPVid-3D/resolve/main/pstudio.tar.gz" "${arc}"
  tar -xzf "${arc}" -C "${DATA_ROOT}/tapvid3d"
  rm -f "${arc}"
fi

log "=== All Evaluation Benchmarks Downloaded to ${DATA_ROOT} ==="
