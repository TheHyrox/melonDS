#!/usr/bin/env bash
set -euo pipefail

# Google Colab setup helper for headless melonDS + Ollama.
# Usage: bash tools/melonds_mcp/training/colab_setup.sh [DRIVE_BIN_DIR]

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DRIVE_BIN_DIR="${1:-}"
BUILD_DIR="${REPO_ROOT}/build"
MELONDS_BIN="${BUILD_DIR}/melonDS"

mkdir -p "${BUILD_DIR}"

if [[ -n "${DRIVE_BIN_DIR}" && -f "${DRIVE_BIN_DIR}/melonDS" ]]; then
  echo "[colab_setup] Restoring cached melonDS binary from ${DRIVE_BIN_DIR}/melonDS"
  cp "${DRIVE_BIN_DIR}/melonDS" "${MELONDS_BIN}"
  chmod +x "${MELONDS_BIN}"
fi

if [[ ! -x "${MELONDS_BIN}" ]]; then
  echo "[colab_setup] Installing Linux build dependencies for headless melonDS..."
  sudo apt-get update -qq
  sudo apt-get install -y -qq \
    cmake ninja-build pkg-config git \
    qt6-base-dev qt6-multimedia-dev \
    libsdl2-dev libslirp-dev libarchive-dev libzstd-dev libenet-dev \
    libegl1-mesa-dev libgles2-mesa-dev

  echo "[colab_setup] Building melonDS (Release, Ninja)..."
  cmake -B "${BUILD_DIR}" -S "${REPO_ROOT}" -G Ninja -DCMAKE_BUILD_TYPE=Release
  cmake --build "${BUILD_DIR}" -j"$(nproc)"

  if [[ -n "${DRIVE_BIN_DIR}" && -x "${MELONDS_BIN}" ]]; then
    mkdir -p "${DRIVE_BIN_DIR}"
    cp "${MELONDS_BIN}" "${DRIVE_BIN_DIR}/melonDS"
    echo "[colab_setup] Cached melonDS binary to ${DRIVE_BIN_DIR}/melonDS"
  fi
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo "[colab_setup] Installing Ollama..."
  curl -fsSL https://ollama.com/install.sh | sh
fi

if ! pgrep -x ollama >/dev/null 2>&1; then
  echo "[colab_setup] Starting ollama serve in background..."
  nohup ollama serve >/tmp/ollama_serve.log 2>&1 &
  sleep 3
fi

echo "[colab_setup] Ready: MELONDS_BIN=${MELONDS_BIN}"
