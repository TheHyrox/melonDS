#!/usr/bin/env bash
set -euo pipefail
apt_retry() {
  local i
  for i in $(seq 1 30); do
    if sudo apt-get -o DPkg::Lock::Timeout=120 "$@"; then return 0; fi
    echo "[colab_setup] apt busy, retry $i..."; sleep 10
  done
  return 1
}

# Google Colab setup helper for headless melonDS + Ollama.
# Usage: bash tools/melonds_mcp/training/colab_setup.sh [DRIVE_BIN_DIR]

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DRIVE_BIN_DIR="${1:-}"
BUILD_DIR="${REPO_ROOT}/build"
MELONDS_BIN="${BUILD_DIR}/melonDS"

mkdir -p "${BUILD_DIR}"

MCP_HASH=$(cat "${REPO_ROOT}/src/frontend/qt_sdl/McpControlServer.h" "${REPO_ROOT}/src/frontend/qt_sdl/McpControlServer.cpp" | sha256sum | awk '{print $1}')

if [[ -n "${DRIVE_BIN_DIR}" && -f "${DRIVE_BIN_DIR}/melonDS" && -f "${DRIVE_BIN_DIR}/melonDS.mcp.sha256" && "$(cat "${DRIVE_BIN_DIR}/melonDS.mcp.sha256")" == "${MCP_HASH}" ]]; then
  echo "[colab_setup] Restoring cached melonDS binary (hash ${MCP_HASH:0:12}) from ${DRIVE_BIN_DIR}/melonDS"
  cp "${DRIVE_BIN_DIR}/melonDS" "${MELONDS_BIN}"
  chmod +x "${MELONDS_BIN}"
  if ldd "${MELONDS_BIN}" 2>/dev/null | grep -q "not found"; then
    echo "[colab_setup] Installing runtime shared libraries for cached melonDS..."
    apt_retry update -qq || true
    apt_retry install -y -qq \
      libqt6widgets6 libqt6multimedia6 libqt6openglwidgets6 libqt6network6 \
      libsdl2-2.0-0 libarchive13 libzstd1 libfaad2 libenet7
  fi
fi

if [[ ! -x "${MELONDS_BIN}" ]]; then
  echo "[colab_setup] Ensuring git submodules are initialized..."
  git -C "${REPO_ROOT}" submodule update --init --recursive

  echo "[colab_setup] Installing Linux build dependencies for headless melonDS..."
  apt_retry update -qq || true
  if apt-cache show qt6-svg-dev >/dev/null 2>&1; then
    QT_PKGS=(qt6-base-dev qt6-base-private-dev qt6-multimedia-dev qt6-svg-dev)
  else
    QT_PKGS=(qtbase6-dev qtbase6-private-dev qtmultimedia6-dev libqt6svg6-dev)
  fi
  apt_retry install -y -qq \
    cmake extra-cmake-modules ninja-build pkg-config git \
    "${QT_PKGS[@]}" \
    libcurl4-gnutls-dev libpcap0.8-dev libfaad-dev \
    libsdl2-dev libslirp-dev libarchive-dev libzstd-dev libenet-dev \
    libegl1-mesa-dev libgles2-mesa-dev

  echo "[colab_setup] Building melonDS (Release, Ninja)..."
  cmake -B "${BUILD_DIR}" -S "${REPO_ROOT}" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined"
  cmake --build "${BUILD_DIR}" -j"$(nproc)"

  if [[ -n "${DRIVE_BIN_DIR}" && -x "${MELONDS_BIN}" ]]; then
    mkdir -p "${DRIVE_BIN_DIR}"
    cp "${MELONDS_BIN}" "${DRIVE_BIN_DIR}/melonDS"
    echo "${MCP_HASH}" > "${DRIVE_BIN_DIR}/melonDS.mcp.sha256"
    echo "[colab_setup] Cached melonDS binary (hash ${MCP_HASH:0:12}) to ${DRIVE_BIN_DIR}/melonDS"
  fi
fi

if ! command -v zstd >/dev/null 2>&1; then
  echo "[colab_setup] Installing zstd for Ollama extraction..."
  apt_retry update -qq || true
  apt_retry install -y -qq zstd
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
