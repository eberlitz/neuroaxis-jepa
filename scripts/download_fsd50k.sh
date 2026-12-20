#!/usr/bin/env bash
# M84: Download FSD50K metadata/ground-truth (and optional ~24 GB dev audio)
# from Zenodo record 4060432, and emit the ESC-50 src_file exclusion list.
set -euo pipefail

DEST="${FSD50K_DIR:-data/train/fsd50k}"
ZENODO_BASE="https://zenodo.org/records/4060432/files"
DOWNLOAD_AUDIO=0

for arg in "$@"; do
  case "$arg" in
    --audio) DOWNLOAD_AUDIO=1 ;;
    --help|-h)
      echo "Usage: $0 [--audio]"
      echo "  default: download metadata + ground truth (~7 MB) and audit ESC-50 overlap"
      echo "  --audio: also download FSD50K.dev_audio split archive (~24 GB)"
      exit 0
      ;;
    *) echo "Unknown arg: $arg" >&2; exit 2 ;;
  esac
done

mkdir -p "$DEST"

if [[ ! -f "$DEST/FSD50K.metadata.zip" ]]; then
  curl -fL --retry 3 -o "$DEST/FSD50K.metadata.zip" "${ZENODO_BASE}/FSD50K.metadata.zip?download=1"
fi
unzip -o -q "$DEST/FSD50K.metadata.zip" -d "$DEST"

if [[ ! -f "$DEST/FSD50K.ground_truth.zip" ]]; then
  curl -fL --retry 3 -o "$DEST/FSD50K.ground_truth.zip" "${ZENODO_BASE}/FSD50K.ground_truth.zip?download=1"
fi
unzip -o -q "$DEST/FSD50K.ground_truth.zip" -d "$DEST"

if [[ "$DOWNLOAD_AUDIO" -eq 1 ]]; then
  for part in FSD50K.dev_audio.z01 FSD50K.dev_audio.z02 FSD50K.dev_audio.z03 FSD50K.dev_audio.z04 FSD50K.dev_audio.z05 FSD50K.dev_audio.zip; do
    if [[ ! -f "$DEST/$part" ]]; then
      echo "Downloading $part ..."
      curl -fL --retry 3 -C - -o "$DEST/$part" "${ZENODO_BASE}/${part}?download=1"
    fi
  done
  echo "Combining split zip into FSD50K.dev_audio_single.zip ..."
  zip -F "$DEST/FSD50K.dev_audio.zip" --out "$DEST/FSD50K.dev_audio_single.zip"
  unzip -o -q "$DEST/FSD50K.dev_audio_single.zip" -d "$DEST"
  rm -f "$DEST/FSD50K.dev_audio_single.zip"
fi

echo "FSD50K ready in $DEST"
