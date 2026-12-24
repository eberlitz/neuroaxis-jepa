#!/usr/bin/env bash
set -euo pipefail

# Permissive-only helper for COCO 2017 val (eval-only) and Google Speech Commands v2 (CC BY 4.0).
# Non-permissive / share-alike datasets (TinyStories, ESC-50 train, SimpleWiki/ptwiki/eswiki/dewiki,
# omw-data wn-data-por.tab, ConceptNet 5, Flickr30k) were permanently removed in H5.
# For M122 permissive corpora, use `cargo xtask fetch-m122-all`.

INCLUDE_SPEECH=0
for arg in "$@"; do
    case "${arg}" in
        --speech|--m28|--all) INCLUDE_SPEECH=1 ;;
    esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASETS_DIR="${ROOT_DIR}/data/cache/datasets"
ARCHIVE_DIR="${DATASETS_DIR}/archives"
COCO_DIR="${ROOT_DIR}/data/eval/coco2017"
SPEECH_CMD_DIR="${DATASETS_DIR}/speech_commands_v2"
mkdir -p "${ARCHIVE_DIR}" "${COCO_DIR}"

download_atomic() {
    local url="$1"
    local dest="$2"
    if [[ -f "${dest}" && -s "${dest}" ]]; then
        echo "[skip] Already downloaded: ${dest}"
        return 0
    fi
    local part="${dest}.part"
    echo "[dl] Fetching ${url} -> ${dest}"
    curl -fSL -C - --retry 5 --retry-delay 5 --connect-timeout 30 --max-time 0 -o "${part}" "${url}"
    mv -f "${part}" "${dest}"
    echo "[ok] Saved ${dest} ($(du -h "${dest}" | cut -f1))"
}

# 1. COCO 2017 val2017 (eval-only; never placed under data/train/)
COCO_ANN_ZIP="${ARCHIVE_DIR}/annotations_trainval2017.zip"
if [[ -f "${COCO_DIR}/annotations/captions_val2017.json" && -f "${COCO_DIR}/annotations/instances_val2017.json" ]]; then
    echo "[skip] COCO 2017 val annotations already present at ${COCO_DIR}/annotations"
else
    download_atomic \
        "http://images.cocodataset.org/annotations/annotations_trainval2017.zip" \
        "${COCO_ANN_ZIP}"
    unzip -q -o "${COCO_ANN_ZIP}" "annotations/captions_val2017.json" "annotations/instances_val2017.json" -d "${COCO_DIR}"
fi

COCO_VAL_ZIP="${ARCHIVE_DIR}/val2017.zip"
if [[ -d "${COCO_DIR}/val2017" ]] && [[ $(ls -1 "${COCO_DIR}/val2017"/*.jpg 2>/dev/null | wc -l) -ge 4900 ]]; then
    echo "[skip] COCO 2017 val2017 images already present"
else
    download_atomic \
        "http://images.cocodataset.org/zips/val2017.zip" \
        "${COCO_VAL_ZIP}"
    unzip -q -o "${COCO_VAL_ZIP}" "val2017/*.jpg" -d "${COCO_DIR}"
fi

# 2. Google Speech Commands v2 (CC BY 4.0)
if [[ "${INCLUDE_SPEECH}" == "1" ]]; then
    mkdir -p "${SPEECH_CMD_DIR}"
    SPEECH_TGZ="${ARCHIVE_DIR}/speech_commands_v0.02.tar.gz"
    if [[ -f "${SPEECH_CMD_DIR}/validation_list.txt" && -f "${SPEECH_CMD_DIR}/testing_list.txt" ]]; then
        echo "[skip] Speech Commands v2 already extracted at ${SPEECH_CMD_DIR}"
    else
        download_atomic \
            "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz" \
            "${SPEECH_TGZ}"
        tar -xzf "${SPEECH_TGZ}" -C "${SPEECH_CMD_DIR}"
    fi
fi

echo "=== Done ==="
