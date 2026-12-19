#!/usr/bin/env bash
set -euo pipefail

MUJOCO_VERSION="${MUJOCO_VERSION:-3.17.0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_BASE="${REPO_ROOT}/data/cache/mujoco"
EXTRACT_DIR="${TARGET_BASE}/mujoco-${MUJOCO_VERSION}"
OS="$(uname -s)"

mkdir -p "${TARGET_BASE}"

if [[ "${OS}" == "Darwin" ]]; then
  ARCHIVE_NAME="mujoco-${MUJOCO_VERSION}-macos-universal2.dmg"
  ARCHIVE_PATH="${TARGET_BASE}/${ARCHIVE_NAME}"
  DOWNLOAD_URL="https://github.com/google-deepmind/mujoco/releases/download/${MUJOCO_VERSION}/${ARCHIVE_NAME}"
  MOUNT_DIR="${TARGET_BASE}/.mnt-mujoco"

  if [[ -d "${EXTRACT_DIR}/mujoco.framework" ]]; then
    echo "MuJoCo ${MUJOCO_VERSION} already present at ${EXTRACT_DIR}/mujoco.framework"
    exit 0
  fi

  echo "Downloading MuJoCo ${MUJOCO_VERSION} from ${DOWNLOAD_URL}..."
  curl -fL --retry 3 --retry-delay 2 -o "${ARCHIVE_PATH}" "${DOWNLOAD_URL}"

  mkdir -p "${EXTRACT_DIR}" "${MOUNT_DIR}"
  hdiutil attach -nobrowse -readonly -mountpoint "${MOUNT_DIR}" "${ARCHIVE_PATH}"
  cp -R "${MOUNT_DIR}/mujoco.framework" "${EXTRACT_DIR}/"
  hdiutil detach "${MOUNT_DIR}"
  rmdir "${MOUNT_DIR}"
  rm -f "${ARCHIVE_PATH}"

  if [[ ! -d "${EXTRACT_DIR}/mujoco.framework" ]]; then
    echo "ERROR: Expected ${EXTRACT_DIR}/mujoco.framework after extraction" >&2
    exit 1
  fi

  echo "MuJoCo ${MUJOCO_VERSION} ready."
  echo "Export before building/running with --features mujoco:"
  echo "  export MUJOCO_DYNAMIC_LINK_DIR=\"${EXTRACT_DIR}/mujoco.framework\""
  echo "  export DYLD_FRAMEWORK_PATH=\"${EXTRACT_DIR}:\${DYLD_FRAMEWORK_PATH:-}\""
  echo "  export DYLD_LIBRARY_PATH=\"${EXTRACT_DIR}/mujoco.framework:\${DYLD_LIBRARY_PATH:-}\""
  exit 0
fi

ARCHIVE_NAME="mujoco-${MUJOCO_VERSION}-linux-x86_64.tar.gz"
ARCHIVE_PATH="${TARGET_BASE}/${ARCHIVE_NAME}"
DOWNLOAD_URL="https://github.com/google-deepmind/mujoco/releases/download/${MUJOCO_VERSION}/${ARCHIVE_NAME}"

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
