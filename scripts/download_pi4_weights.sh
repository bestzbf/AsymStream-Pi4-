#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/zbf/Desktop/codecode"
CKPT_DIR="${ROOT_DIR}/checkpoints/pi4"
LOG_FILE="${ROOT_DIR}/logs/download_pi4.log"
TARGET_FILE="${CKPT_DIR}/model.safetensors"
MIN_BYTES=1995000000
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

mkdir -p "${CKPT_DIR}" "${ROOT_DIR}/logs"

if [[ -z "${PROXY_URL}" ]]; then
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
  URL="https://hf-mirror.com/yyfz233/Pi4/resolve/main/model.safetensors"
  CURL_PROXY_ARGS=(--noproxy '*')
  MODE_DESC="DIRECT (zero-proxy, hf-mirror.com)"
else
  URL="https://huggingface.co/yyfz233/Pi4/resolve/main/model.safetensors"
  CURL_PROXY_ARGS=(-x "${PROXY_URL}")
  MODE_DESC="EXPLICIT PROXY (${PROXY_URL})"
fi

{
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting resumable Pi4 download [${MODE_DESC}]"
  if [[ -f "${TARGET_FILE}" ]]; then
    CUR_SIZE=$(stat -c%s "${TARGET_FILE}")
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Existing file size: ${CUR_SIZE} bytes"
  fi

  curl "${CURL_PROXY_ARGS[@]}" -fL -C - --retry 20 --retry-delay 5 --connect-timeout 20 \
    --progress-bar -o "${TARGET_FILE}" "${URL}" 2>&1

  FINAL_SIZE=$(stat -c%s "${TARGET_FILE}")
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Download finished. Final size: ${FINAL_SIZE} bytes"
  if [[ "${FINAL_SIZE}" -lt "${MIN_BYTES}" ]]; then
    echo "[ERROR] Downloaded file too small (${FINAL_SIZE} < ${MIN_BYTES} bytes)"
    exit 1
  fi
  echo "[OK] Verified model.safetensors size >= ${MIN_BYTES} bytes."
} | tee -a "${LOG_FILE}"
