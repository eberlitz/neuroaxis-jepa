#!/usr/bin/env bash
set -euo pipefail

# M87 (AUDIO-3): Download permissive-tier multi-sentence 16 kHz read speech.
# Default: OpenSLR-12 LibriSpeech dev-clean (train, CC BY 4.0, 40 speakers)
#          and test-clean (eval, CC BY 4.0, 40 disjoint speakers).
# Optional:
#   --librispeech-100         Also download train-clean-100 (CC BY 4.0, ~6.3 GB).
#   --common-voice <dir>      Resample local Common Voice MP3/FLAC/WAV clips (48 kHz -> 16 kHz mono WAV).
#   --esd-dir <dir>           Documented research-tier opt-in note for ESD (no auto-download).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_ROOT="${REPO_ROOT}/data/train/librispeech"
EVAL_ROOT="${REPO_ROOT}/data/eval/librispeech"
OPENSLR_BASE="https://www.openslr.org/resources/12"
WITH_100=0
COMMON_VOICE_DIR=""
ESD_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --librispeech-100)
      WITH_100=1
      shift
      ;;
    --common-voice)
      COMMON_VOICE_DIR="${2:-}"
      shift 2
      ;;
    --esd-dir)
      ESD_DIR="${2:-}"
      shift 2
      ;;
    -h|--help)
      sed -n '3,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

command -v curl >/dev/null 2>&1 || { echo "curl is required" >&2; exit 1; }
command -v tar >/dev/null 2>&1 || { echo "tar is required" >&2; exit 1; }
command -v ffmpeg >/dev/null 2>&1 || { echo "ffmpeg is required" >&2; exit 1; }

convert_flac_tree() {
  local dir="$1"
  local count
  count=$(find "$dir" -type f -name '*.flac' | wc -l)
  if [[ "$count" -eq 0 ]]; then
    echo "[M87] No .flac files remaining in $dir"
    return 0
  fi
  echo "[M87] Converting $count .flac files in $dir to 16 kHz mono s16 .wav (8 workers)..."
  find "$dir" -type f -name '*.flac' -print0 \
    | xargs -0 -P 8 -I {} bash -c '
        src="$1"
        dst="${src%.flac}.wav"
        if [[ ! -s "$dst" ]]; then
          ffmpeg -loglevel error -y -i "$src" -ar 16000 -ac 1 -sample_fmt s16 "$dst"
        fi
      ' _ {}
}

download_and_extract() {
  local archive="$1"
  local dest_root="$2"
  local split_name="$3"
  local target_dir="${dest_root}/LibriSpeech/${split_name}"
  mkdir -p "$dest_root"
  if [[ -d "$target_dir" ]] && [[ $(find "$target_dir" -type f -name '*.wav' | wc -l) -gt 100 ]]; then
    echo "[M87] ${split_name} already extracted and converted at ${target_dir}"
    return 0
  fi
  local tar_path="${dest_root}/${archive}"
  if [[ ! -s "$tar_path" ]]; then
    echo "[M87] Downloading ${OPENSLR_BASE}/${archive} -> ${tar_path} ..."
    curl -fSL --retry 3 --retry-delay 3 -o "$tar_path" "${OPENSLR_BASE}/${archive}"
  else
    echo "[M87] Using cached ${tar_path}"
  fi
  if [[ ! -d "$target_dir" ]]; then
    echo "[M87] Extracting ${tar_path} -> ${dest_root} ..."
    tar -xzf "$tar_path" -C "$dest_root"
  fi
  convert_flac_tree "$target_dir"
  rm -f "$tar_path"
  echo "[M87] Done: $(find "$target_dir" -type f -name '*.wav' | wc -l) WAV files in ${target_dir}"
}

download_and_extract "dev-clean.tar.gz" "$TRAIN_ROOT" "dev-clean"
download_and_extract "test-clean.tar.gz" "$EVAL_ROOT" "test-clean"

if [[ "$WITH_100" -eq 1 ]]; then
  download_and_extract "train-clean-100.tar.gz" "$TRAIN_ROOT" "train-clean-100"
fi

if [[ -n "$COMMON_VOICE_DIR" ]]; then
  out_cv="${REPO_ROOT}/data/train/common_voice_16k"
  mkdir -p "$out_cv"
  echo "[M87] Resampling Common Voice clips from ${COMMON_VOICE_DIR} -> ${out_cv} (16 kHz mono s16)..."
  find "$COMMON_VOICE_DIR" -type f \( -name '*.mp3' -o -name '*.flac' -o -name '*.wav' \) -print0 \
    | xargs -0 -P 8 -I {} bash -c '
        src="$1"; out_dir="$2"
        base="$(basename "${src%.*}").wav"
        dst="${out_dir}/${base}"
        if [[ ! -s "$dst" ]]; then
          ffmpeg -loglevel error -y -i "$src" -ar 16000 -ac 1 -sample_fmt s16 "$dst"
        fi
      ' _ {} "$out_cv"
fi

if [[ -n "$ESD_DIR" ]]; then
  echo "[M87] NOTE: ESD (Emotional Speech Database) is non-commercial research-tier only (D-066)."
  echo "[M87] Provided path: ${ESD_DIR} (not auto-downloaded; never include in permissive-pack weights)."
fi

echo "[M87] Read-speech setup complete."
