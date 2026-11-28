#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-}"
shift || true

PROXY_URL=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --proxy)
      PROXY_URL="${2:-}"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "${MODE}" ]] || [[ "${MODE}" != "eval_academic" && "${MODE}" != "pointodyssey_all" && "${MODE}" != "pointodyssey_train" ]]; then
  echo "Usage: $0 <eval_academic|pointodyssey_all|pointodyssey_train> [--proxy <url>]" >&2
  exit 1
fi

ROOT_DIR="/home/zbf/Desktop/codecode"
DATA_STORAGE="/mnt/data/asymstream_pi4_data"
ARCHIVE_DIR="${DATA_STORAGE}/_archives"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${ARCHIVE_DIR}" "${LOG_DIR}"

if [[ -z "${PROXY_URL}" ]]; then
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
  CURL_PROXY_ARGS=(--noproxy '*')
  MODE_DESC="DIRECT (zero-proxy)"
else
  CURL_PROXY_ARGS=(-x "${PROXY_URL}")
  MODE_DESC="EXPLICIT PROXY (${PROXY_URL})"
fi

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
    log "[SKIP] $(basename "${dest}") already complete (${local_size}/${remote_size} bytes)"
    return 0
  fi

  log "Downloading $(basename "${dest}") from ${url} [${MODE_DESC}]"
  local attempt rc
  for attempt in $(seq 1 2000); do
    rc=0
    curl "${CURL_PROXY_ARGS[@]}" --http1.1 -fL -C - --retry 0 \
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

extract_pointodyssey_tar() {
  local tar_path="$1"
  local split_name="$2"
  local po_root="$3"
  local target_split_dir="${po_root}/${split_name}"
  mkdir -p "${target_split_dir}"

  local first_entry
  first_entry=$(tar -I pigz -tf "${tar_path}" | head -n 1 || true)
  log "Extracting $(basename "${tar_path}") (first entry: ${first_entry}) -> ${target_split_dir}"
  if [[ "${first_entry}" == "${split_name}/"* || "${first_entry}" == "./${split_name}/"* ]]; then
    tar -I pigz -xf "${tar_path}" -C "${po_root}"
  else
    tar -I pigz -xf "${tar_path}" -C "${target_split_dir}"
  fi

  local anno_count
  anno_count=$(find "${target_split_dir}" -maxdepth 3 -name "anno.npz" | wc -l)
  if [[ "${anno_count}" -lt 1 ]]; then
    log "[ERROR] No anno.npz found under ${target_split_dir} after extracting ${tar_path}"
    exit 1
  fi
  log "[OK] Verified ${anno_count} sequences in ${target_split_dir}; removing archive ${tar_path}"
  rm -f "${tar_path}"
}

run_eval_academic() {
  local tum_dir="${DATA_STORAGE}/tum_dynamics"
  local bonn_dir="${DATA_STORAGE}/bonn"
  local sintel_dir="${DATA_STORAGE}/sintel"
  mkdir -p "${tum_dir}" "${bonn_dir}" "${sintel_dir}"

  # 1. TUM RGB-D Dynamics (4 sequences)
  local tum_seqs=(
    "rgbd_dataset_freiburg3_walking_xyz"
    "rgbd_dataset_freiburg3_walking_rpy"
    "rgbd_dataset_freiburg3_walking_halfsphere"
    "rgbd_dataset_freiburg3_walking_static"
  )
  for seq in "${tum_seqs[@]}"; do
    if [[ -f "${tum_dir}/${seq}/groundtruth.txt" ]]; then
      log "[SKIP] TUM ${seq} already extracted"
      continue
    fi
    local arc="${ARCHIVE_DIR}/${seq}.tgz"
    download_file "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/${seq}.tgz" "${arc}"
    tar -xzf "${arc}" -C "${tum_dir}"
    if [[ -f "${tum_dir}/${seq}/groundtruth.txt" ]]; then
      rm -f "${arc}"
      log "[OK] TUM ${seq} ready"
    else
      log "[ERROR] TUM ${seq} extraction failed"
      exit 1
    fi
  done

  # 2. Bonn RGB-D Dynamic (8 core dynamic sequences)
  local bonn_seqs=(
    "rgbd_bonn_balloon"
    "rgbd_bonn_balloon2"
    "rgbd_bonn_crowd"
    "rgbd_bonn_crowd2"
    "rgbd_bonn_crowd3"
    "rgbd_bonn_person_tracking"
    "rgbd_bonn_person_tracking2"
    "rgbd_bonn_moving_nonobstructing_box"
  )
  for seq in "${bonn_seqs[@]}"; do
    if [[ -f "${bonn_dir}/${seq}/groundtruth.txt" ]]; then
      log "[SKIP] Bonn ${seq} already extracted"
      continue
    fi
    local arc="${ARCHIVE_DIR}/${seq}.zip"
    download_file "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/${seq}.zip" "${arc}"
    unzip -q -o "${arc}" -d "${bonn_dir}"
    if [[ -f "${bonn_dir}/${seq}/groundtruth.txt" ]]; then
      rm -f "${arc}"
      log "[OK] Bonn ${seq} ready"
    else
      log "[ERROR] Bonn ${seq} extraction failed"
      exit 1
    fi
  done

  # 3. MPI Sintel Dynamic (images + depth + camdata_left)
  if [[ -d "${sintel_dir}/training/final" && -d "${sintel_dir}/training/depth" && -d "${sintel_dir}/training/camdata_left" ]]; then
    log "[SKIP] MPI Sintel already extracted"
  else
    local s_img="${ARCHIVE_DIR}/MPI-Sintel-training_images.zip"
    local s_dep="${ARCHIVE_DIR}/MPI-Sintel-depth-training-20150305.zip"
    download_file "http://files.is.tue.mpg.de/sintel/MPI-Sintel-training_images.zip" "${s_img}"
    unzip -q -o "${s_img}" -d "${sintel_dir}"
    rm -f "${s_img}"

    download_file "http://files.is.tue.mpg.de/jwulff/sintel/MPI-Sintel-depth-training-20150305.zip" "${s_dep}"
    unzip -q -o "${s_dep}" -d "${sintel_dir}"
    if [[ -d "${sintel_dir}/training/final" && -d "${sintel_dir}/training/depth" && -d "${sintel_dir}/training/camdata_left" ]]; then
      rm -f "${s_dep}"
      log "[OK] MPI Sintel ready"
    else
      log "[ERROR] MPI Sintel expected directories missing after unzip"
      exit 1
    fi
  fi
  log "[DONE] eval_academic completed!"
}

run_pointodyssey_train() {
  local po_root="${DATA_STORAGE}/pointodyssey"
  local po_arc_dir="${ARCHIVE_DIR}/pointodyssey"
  local hf_base="https://hf-mirror.com/datasets/aharley/pointodyssey/resolve/main"
  mkdir -p "${po_root}" "${po_arc_dir}"

  exec 9>"${po_arc_dir}/.train.lock"
  if ! flock -n 9; then
    log "[SKIP] Another PointOdyssey train download process already holds ${po_arc_dir}/.train.lock"
    return 0
  fi

  # 2. train (4 split parts = 134.33 GB compressed, needs >= 290 GB free for peak extraction)
  if [[ -d "${po_root}/train" ]] && [[ $(find "${po_root}/train" -maxdepth 3 -name "anno.npz" | wc -l) -gt 0 ]]; then
    log "[SKIP] PointOdyssey train already extracted"
    return 0
  fi

  local avail_gb
  avail_gb=$(df -BG --output=avail "${DATA_STORAGE}" | tail -n 1 | tr -dc '0-9')
  log "Free space on ${DATA_STORAGE}: ${avail_gb} GB (need >= 290 GB for PointOdyssey train)"
  if [[ "${avail_gb}" -lt 290 ]]; then
    log "[ERROR] Insufficient free space (${avail_gb} GB < 290 GB) for PointOdyssey train."
    exit 1
  fi

  local parts=("train.tar.gz.partaa" "train.tar.gz.partab" "train.tar.gz.partac" "train.tar.gz.partad")
  local min_sizes=(34000000000 34000000000 34000000000 31000000000)

  for i in "${!parts[@]}"; do
    local p="${parts[$i]}"
    local min_b="${min_sizes[$i]}"
    local dest="${po_arc_dir}/${p}"
    download_file "${hf_base}/${p}" "${dest}"
    local actual_b
    actual_b=$(stat -c%s "${dest}")
    if [[ "${actual_b}" -lt "${min_b}" ]]; then
      log "[ERROR] ${p} size ${actual_b} < expected ${min_b}"
      exit 1
    fi
    log "[OK] Verified ${p}: ${actual_b} bytes"
  done

  mkdir -p "${po_root}/train"
  local first_entry
  first_entry=$(cat "${po_arc_dir}/train.tar.gz.partaa" "${po_arc_dir}/train.tar.gz.partab" \
    "${po_arc_dir}/train.tar.gz.partac" "${po_arc_dir}/train.tar.gz.partad" | tar -I pigz -tf - | head -n 1 || true)
  log "Extracting PointOdyssey train (first entry: ${first_entry})"
  if [[ "${first_entry}" == "train/"* || "${first_entry}" == "./train/"* ]]; then
    cat "${po_arc_dir}/train.tar.gz.partaa" "${po_arc_dir}/train.tar.gz.partab" \
      "${po_arc_dir}/train.tar.gz.partac" "${po_arc_dir}/train.tar.gz.partad" | tar -I pigz -xf - -C "${po_root}"
  else
    cat "${po_arc_dir}/train.tar.gz.partaa" "${po_arc_dir}/train.tar.gz.partab" \
      "${po_arc_dir}/train.tar.gz.partac" "${po_arc_dir}/train.tar.gz.partad" | tar -I pigz -xf - -C "${po_root}/train"
  fi

  local train_count
  train_count=$(find "${po_root}/train" -maxdepth 3 -name "anno.npz" | wc -l)
  if [[ "${train_count}" -lt 1 ]]; then
    log "[ERROR] No anno.npz found in ${po_root}/train after extraction"
    exit 1
  fi
  log "[OK] Verified ${train_count} PointOdyssey train sequences; cleaning up .part* archives"
  rm -f "${po_arc_dir}"/train.tar.gz.part*
  log "[DONE] pointodyssey_train completed!"
}

run_pointodyssey_all() {
  local po_root="${DATA_STORAGE}/pointodyssey"
  local po_arc_dir="${ARCHIVE_DIR}/pointodyssey"
  local hf_base="https://hf-mirror.com/datasets/aharley/pointodyssey/resolve/main"
  mkdir -p "${po_root}" "${po_arc_dir}"

  # 1. sample (3.32 GB) -> test (26.52 GB) -> val (20.40 GB)
  for split in sample test val; do
    if [[ -d "${po_root}/${split}" ]] && [[ $(find "${po_root}/${split}" -maxdepth 3 -name "anno.npz" | wc -l) -gt 0 ]]; then
      log "[SKIP] PointOdyssey ${split} already extracted"
      continue
    fi
    local arc="${po_arc_dir}/${split}.tar.gz"
    download_file "${hf_base}/${split}.tar.gz" "${arc}"
    extract_pointodyssey_tar "${arc}" "${split}" "${po_root}"
  done

  run_pointodyssey_train
  log "[DONE] pointodyssey_all completed!"
}

case "${MODE}" in
  eval_academic)
    run_eval_academic 2>&1 | tee -a "${LOG_DIR}/download_eval_academic.log"
    ;;
  pointodyssey_all)
    run_pointodyssey_all 2>&1 | tee -a "${LOG_DIR}/download_pointodyssey.log"
    ;;
  pointodyssey_train)
    run_pointodyssey_train 2>&1 | tee -a "${LOG_DIR}/download_pointodyssey_train.log"
    ;;
esac
