#!/usr/bin/env bash
set -euo pipefail

# Bootstrap upstream Pi4 + weights + editable AsymStream-Pi4 package on a new GPU server.
# Usage:
#   bash experiments_benchmark/setup_eval_server.sh [--official-hf] [--proxy http://host:port]

USE_MIRROR=1
PROXY_URL=""
while [[ $# -gt 0 ]]; do
  case "$1" in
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

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="${PYTHON_BIN:-python}"

echo "[1/4] Cloning upstream yyfz/Pi4 into ${ROOT_DIR}/third_party/Pi4 (if missing)..."
mkdir -p "${ROOT_DIR}/third_party" "${ROOT_DIR}/checkpoints/pi4"
if [[ ! -d "${ROOT_DIR}/third_party/Pi4/.git" ]]; then
  git clone https://github.com/yyfz/Pi4.git "${ROOT_DIR}/third_party/Pi4"
else
  echo "[SKIP] third_party/Pi4 already exists"
fi

echo "[2/4] Installing editable packages (third_party/Pi4 & asymstream-pi4)..."
"${PY_BIN}" -m pip install -e "${ROOT_DIR}/third_party/Pi4" --no-build-isolation --no-deps || \
  "${PY_BIN}" -m pip install -e "${ROOT_DIR}/third_party/Pi4"
"${PY_BIN}" -m pip install -e "${ROOT_DIR}" --no-deps

echo "[3/4] Downloading frozen Pi4 checkpoint -> checkpoints/pi4/model.safetensors..."
CKPT="${ROOT_DIR}/checkpoints/pi4/model.safetensors"
if [[ "${USE_MIRROR}" -eq 1 ]]; then
  URL="https://hf-mirror.com/yyfz/Pi4/resolve/main/model.safetensors"
else
  URL="https://huggingface.co/yyfz/Pi4/resolve/main/model.safetensors"
fi

if [[ -f "${CKPT}" ]] && [[ $(stat -c%s "${CKPT}") -ge 1500000000 ]]; then
  echo "[SKIP] ${CKPT} already downloaded"
else
  for attempt in $(seq 1 200); do
    rc=0
    curl "${CURL_PROXY_ARGS[@]}" --http1.1 -fL -C - --retry 0 \
      --connect-timeout 25 --speed-limit 2048 --speed-time 60 \
      --progress-bar -o "${CKPT}" "${URL}" || rc=$?
    if [[ "${rc}" -eq 0 ]]; then
      break
    fi
    echo "[WARN] model.safetensors interrupted (rc=${rc}, attempt=${attempt}/200), resuming in 3s..."
    sleep 3
  done
fi

echo "[4/4] Verifying installation..."
"${PY_BIN}" "${ROOT_DIR}/scripts/check_datasets.py"
echo "=== High-VRAM Evaluation Server Setup Completed ==="
