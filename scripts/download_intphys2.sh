#!/usr/bin/env bash
# M91: Download the IntPhys 2 benchmark (facebook/IntPhys2, CC BY-NC 4.0, evaluation-only use)
# into the physically separated eval tree. Never point a trainer at this directory (invariant 7).
set -euo pipefail

DEST="${INTPHYS2_DIR:-data/eval/intphys2}"
HF_BASE="https://huggingface.co/datasets/facebook/IntPhys2/resolve/main"
SPLITS=(Main)

for arg in "$@"; do
  case "$arg" in
    --debug) SPLITS+=(Debug) ;;
    --help|-h)
      echo "Usage: $0 [--debug]"
      echo "  default: Main split (253 scenes / 1,012 MP4s, ~1.4 GB)"
      echo "  --debug: also the Debug split (60 videos, ~39 MB)"
      exit 0
      ;;
    *) echo "Unknown arg: $arg" >&2; exit 2 ;;
  esac
done

for split in "${SPLITS[@]}"; do
  mkdir -p "$DEST/$split/Videos"
  curl -fL --retry 3 -o "$DEST/$split/metadata.csv" "$HF_BASE/$split/metadata.csv"
  # file_name is the 3rd CSV column (e.g. Videos/<sha256>.mp4); names are hex hashes, no quoting.
  tail -n +2 "$DEST/$split/metadata.csv" | cut -d, -f3 | while read -r rel; do
    [[ -z "$rel" || "$rel" != Videos/*.mp4 ]] && continue
    if [[ ! -s "$DEST/$split/$rel" ]]; then
      curl -fsSL --retry 3 -o "$DEST/$split/$rel" "$HF_BASE/$split/$rel"
    fi
  done
  echo "$split: $(find "$DEST/$split/Videos" -name '*.mp4' | wc -l | tr -d ' ') videos in $DEST/$split"
done
