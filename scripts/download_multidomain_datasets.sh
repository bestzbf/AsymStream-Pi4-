#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

ROOT_DIR="/home/zbf/Desktop/codecode"
DATA_STORAGE="/mnt/data/asymstream_pi4_data"
ARCHIVE_DIR="${DATA_STORAGE}/_archives/multidomain"
MARKER_DIR="${ARCHIVE_DIR}/.done"
mkdir -p "${ARCHIVE_DIR}" "${MARKER_DIR}" "${ROOT_DIR}/data" "${ROOT_DIR}/logs"

# Ensure data symlinks exist
for ds in stereo4d dynamic_replica tapvid3d; do
  mkdir -p "${DATA_STORAGE}/${ds}"
  if [[ ! -e "${ROOT_DIR}/data/${ds}" ]]; then
    ln -s "${DATA_STORAGE}/${ds}" "${ROOT_DIR}/data/${ds}"
  fi
done

exec 8>"${DATA_STORAGE}/_archives/.multidomain.lock"
if ! flock -n 8; then
  echo "[SKIP] Another multidomain downloader already holds .multidomain.lock"
  exit 0
fi

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

download_file() {
  local url="$1"
  local dest="$2"
  mkdir -p "$(dirname "${dest}")"

  local remote_size
  remote_size=$(curl --noproxy '*' --http1.1 -sIL --connect-timeout 20 "${url}" 2>/dev/null \
    | awk 'tolower($1)=="content-length:" {val=$2} END {gsub(/\r/,"",val); print val}' || true)

  local local_size=0
  if [[ -f "${dest}" ]]; then
    local_size=$(stat -c%s "${dest}" 2>/dev/null || echo 0)
  fi
  if [[ "${remote_size}" =~ ^[0-9]+$ ]] && [[ "${remote_size}" -gt 0 ]] && [[ "${local_size}" -ge "${remote_size}" ]]; then
    log "[SKIP] $(basename "${dest}") already complete (${local_size}/${remote_size} bytes)"
    return 0
  fi

  log "Downloading $(basename "${dest}") from ${url} [DIRECT (zero-proxy)]"
  local attempt rc
  for attempt in $(seq 1 2000); do
    rc=0
    curl --noproxy '*' --http1.1 -fL -C - --retry 0 \
      --connect-timeout 25 --speed-limit 2048 --speed-time 60 \
      --progress-bar -o "${dest}" "${url}" || rc=$?
    if [[ "${rc}" -eq 0 ]]; then
      return 0
    fi
    local_size=$(stat -c%s "${dest}" 2>/dev/null || echo 0)
    if [[ "${remote_size}" =~ ^[0-9]+$ ]] && [[ "${remote_size}" -gt 0 ]] && [[ "${local_size}" -ge "${remote_size}" ]]; then
      log "[OK] $(basename "${dest}") reached complete size (${local_size}/${remote_size} bytes)"
      return 0
    fi
    log "[WARN] $(basename "${dest}") interrupted (exit=${rc}, attempt=${attempt}/2000, bytes=${local_size}), resuming in 3s..."
    sleep 3
  done
  log "[ERROR] $(basename "${dest}") failed after 2000 attempts"
  return 1
}

wait_for_disk_headroom() {
  local extra_gb="$1"
  local po_train_done=0
  if [[ -d "${DATA_STORAGE}/pointodyssey/train" ]] && [[ $(find "${DATA_STORAGE}/pointodyssey/train" -maxdepth 3 -name "anno.npz" | wc -l) -gt 0 ]]; then
    po_train_done=1
  fi
  local base_min=230
  if [[ "${po_train_done}" -eq 1 ]]; then
    base_min=60
  fi
  local required_gb=$(( base_min > extra_gb ? base_min : extra_gb ))

  while true; do
    local avail_gb
    avail_gb=$(df -BG --output=avail /mnt/data | tail -n 1 | tr -dc '0-9')
    if [[ "${avail_gb}" -ge "${required_gb}" ]]; then
      return 0
    fi
    log "[WAIT-DISK] /mnt/data free=${avail_gb} GB < required=${required_gb} GB; checking again in 180s..."
    sleep 180
  done
}

log "=== Multi-Domain Zero-Proxy Dataset Downloader Started ==="

# 1. TAPVid-3D PStudio (3.64 GB, held-out zero-shot evaluation only!)
PSTUDIO_MARKER="${MARKER_DIR}/tapvid3d_pstudio.done"
if [[ -f "${PSTUDIO_MARKER}" ]] && [[ $(find "${DATA_STORAGE}/tapvid3d/pstudio" -maxdepth 2 -name "*.npz" 2>/dev/null | wc -l) -gt 0 ]]; then
  log "[SKIP] TAPVid-3D pstudio already ready"
else
  wait_for_disk_headroom 230
  P_ARC="${ARCHIVE_DIR}/pstudio.tar.gz"
  download_file "https://hf-mirror.com/datasets/ZhengGuangze/TAPVid-3D/resolve/main/pstudio.tar.gz" "${P_ARC}"
  mkdir -p "${DATA_STORAGE}/tapvid3d"
  tar -I pigz -xf "${P_ARC}" -C "${DATA_STORAGE}/tapvid3d"
  p_cnt=$(find "${DATA_STORAGE}/tapvid3d" -maxdepth 3 -name "*.npz" | wc -l)
  if [[ "${p_cnt}" -lt 1 ]]; then
    log "[ERROR] TAPVid-3D pstudio extracted 0 .npz files"
    exit 1
  fi
  rm -f "${P_ARC}"
  touch "${PSTUDIO_MARKER}"
  log "[OK] TAPVid-3D pstudio ready (${p_cnt} sequences)"
fi

# 2. Stereo4D VLBM (6 shards = 300 real-world dynamic 4D videos, ~16.8 GB total)
STEREO4D_SHARDS=(
  "stereo4d_00000_00049.tar.gz"
  "stereo4d_00050_00099.tar.gz"
  "stereo4d_00100_00149.tar.gz"
  "stereo4d_00150_00199.tar.gz"
  "stereo4d_00200_00249.tar.gz"
  "stereo4d_00250_00299.tar.gz"
)
mkdir -p "${DATA_STORAGE}/stereo4d/train"
for shard in "${STEREO4D_SHARDS[@]}"; do
  marker="${MARKER_DIR}/${shard}.done"
  if [[ -f "${marker}" ]]; then
    log "[SKIP] Stereo4D ${shard} already done"
    continue
  fi
  wait_for_disk_headroom 230
  arc="${ARCHIVE_DIR}/${shard}"
  download_file "https://hf-mirror.com/datasets/ZhengGuangze/Stereo4D_vlbm/resolve/main/${shard}" "${arc}"
  tar -I pigz -xf "${arc}" -C "${DATA_STORAGE}/stereo4d/train"
  s_cnt=$(find "${DATA_STORAGE}/stereo4d/train" -maxdepth 2 -name "trajs_3d.npy" | wc -l)
  if [[ "${s_cnt}" -lt 1 ]]; then
    log "[ERROR] No trajs_3d.npy found after extracting ${shard}"
    exit 1
  fi
  rm -f "${arc}"
  touch "${marker}"
  log "[OK] Stereo4D ${shard} extracted (total clips=${s_cnt})"
done

# 3. Dynamic Replica train (2 shards, ~38.7 GB compressed)
DR_SHARDS=("train_001.zip" "train_002.zip")
mkdir -p "${DATA_STORAGE}/dynamic_replica/train"
for shard in "${DR_SHARDS[@]}"; do
  marker="${MARKER_DIR}/dynamic_replica_${shard}.done"
  if [[ -f "${marker}" ]]; then
    log "[SKIP] Dynamic Replica ${shard} already done"
    continue
  fi
  # Peak unzip + archive needs generous headroom so it never collides with PointOdyssey train
  wait_for_disk_headroom 250
  arc="${ARCHIVE_DIR}/${shard}"
  download_file "https://hf-mirror.com/datasets/geyongtao/dynamic_replica/resolve/main/${shard}" "${arc}"
  unzip -q -o "${arc}" -d "${DATA_STORAGE}/dynamic_replica/train"
  # Deduplicate right stereo views when matching left view exists (~50% space savings)
  for rdir in "${DATA_STORAGE}/dynamic_replica/train/"*_right; do
    if [[ -d "${rdir}" ]]; then
      ldir="${rdir%_right}_left"
      if [[ -d "${ldir}" ]]; then
        rm -rf "${rdir}"
      fi
    fi
  done
  rm -f "${arc}"
  touch "${marker}"
  dr_cnt=$(find "${DATA_STORAGE}/dynamic_replica/train" -maxdepth 1 -mindepth 1 -type d | wc -l)
  log "[OK] Dynamic Replica ${shard} extracted (left sequences=${dr_cnt})"
done

log "=== Multi-Domain Zero-Proxy Dataset Downloader Finished ==="
