#!/usr/bin/env bash
set -euo pipefail

MUJOCO_VERSION="${MUJOCO_VERSION:-3.17.0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_BASE="${REPO_ROOT}/data/cache/mujoco"
EXTRACT_DIR="${TARGET_BASE}/mujoco-${MUJOCO_VERSION}"
ARCHIVE_NAME="mujoco-${MUJOCO_VERSION}-linux-x86_64.tar.gz"
ARCHIVE_PATH="${TARGET_BASE}/${ARCHIVE_NAME}"
DOWNLOAD_URL="https://github.com/google-deepmind/mujoco/releases/download/${MUJOCO_VERSION}/${ARCHIVE_NAME}"

mkdir -p "${TARGET_BASE}"

if [[ -f "${EXTRACT_DIR}/lib/libmujoco.so" ]]; then
  echo "MuJoCo ${MUJOCO_VERSION} already present at ${EXTRACT_DIR}/lib/libmujoco.so"
  exit 0
fi

echo "Downloading MuJoCo ${MUJOCO_VERSION} from ${DOWNLOAD_URL}..."
curl -fL --retry 3 --retry-delay 2 -o "${ARCHIVE_PATH}" "${DOWNLOAD_URL}"

echo "Extracting ${ARCHIVE_NAME} into ${TARGET_BASE}..."
tar -xzf "${ARCHIVE_PATH}" -C "${TARGET_BASE}"
rm -f "${ARCHIVE_PATH}"

if [[ ! -f "${EXTRACT_DIR}/lib/libmujoco.so" ]]; then
  echo "ERROR: Expected ${EXTRACT_DIR}/lib/libmujoco.so after extraction" >&2
  exit 1
fi

echo "MuJoCo ${MUJOCO_VERSION} ready."
echo "Export before building/running with --features mujoco:"
echo "  export MUJOCO_DYNAMIC_LINK_DIR=\"${EXTRACT_DIR}/lib\""
echo "  export LD_LIBRARY_PATH=\"${EXTRACT_DIR}/lib:\${LD_LIBRARY_PATH:-}\""
