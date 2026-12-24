#!/usr/bin/env bash
# Materializes strict PERMISSIVE TRAINING-ONLY datasets under `<data_root>/train/`:
#   - Visual Genome scene graphs ONLY (CC BY 4.0 JSONs; zero raw images)
#   - ATOMIC 2020 `train.tsv` ONLY (CC BY 4.0; validation/test excluded)
#   - Speech Commands v2 training WAVs ONLY (CC BY 4.0; excluding testing_list.txt & validation_list.txt)
#
# All share-alike / non-commercial / restricted sources (Flickr30k, ESC-50 train, ConceptNet 5,
# SimpleWiki/ptwiki/eswiki/dewiki, TinyStories, SciQ, OpenBookQA, CC3M, omw-data) were permanently
# removed in H5. For M122 permissive corpora, use `cargo xtask fetch-m122-all`.
#
# Usage:
#   bash scripts/download_train_data.sh [--atomic2020-only] [--vg-triples-only] [--data-root data]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_ROOT="${REPO_ROOT}/data"
ATOMIC2020_ONLY=0
VG_TRIPLES_ONLY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --atomic2020-only)
            ATOMIC2020_ONLY=1
            shift
            ;;
        --vg-triples-only)
            VG_TRIPLES_ONLY=1
            shift
            ;;
        --data-root)
            DATA_ROOT="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

TRAIN_DIR="${DATA_ROOT}/train"
mkdir -p "${TRAIN_DIR}"

# Guardrail: training root must NEVER contain COCO.
if [[ -e "${TRAIN_DIR}/coco2017" ]]; then
    rm -rf "${TRAIN_DIR}/coco2017"
fi

fetch_vg_triples() {
    local vg_dir="${TRAIN_DIR}/visual_genome"
    mkdir -p "${vg_dir}"
    for base in image_data.json relationships.json attributes.json region_descriptions.json; do
        local json_path="${vg_dir}/${base}"
        local zip_path="${vg_dir}/${base}.zip"
        if [[ -s "${json_path}" ]]; then
            echo "[train] visual_genome/${base}: already present"
            continue
        fi
        curl -fL "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/${base}.zip" -o "${zip_path}.part" \
            && mv "${zip_path}.part" "${zip_path}"
        unzip -o -q "${zip_path}" -d "${vg_dir}"
        rm -f "${zip_path}"
        echo "[train] visual_genome/${base}: extracted (zip removed)"
    done
}

fetch_atomic2020() {
    local atomic_dir="${TRAIN_DIR}/atomic2020"
    local atomic_train="${atomic_dir}/train.tsv"
    mkdir -p "${atomic_dir}"
    if [[ -s "${atomic_train}" ]]; then
        echo "[train] atomic2020/train.tsv: already present"
        return 0
    fi
    local tmp_pq="/tmp/atomic2020_train.parquet"
    curl -fL "https://huggingface.co/datasets/Estwld/atomic2020-origin/resolve/main/data/train-00000-of-00001-1ca58cdaff3335a9.parquet" -o "${tmp_pq}.part" \
        && mv "${tmp_pq}.part" "${tmp_pq}"
    uvx --from pyarrow python - "${tmp_pq}" "${atomic_train}" <<'PY'
import sys
from pathlib import Path
import pyarrow.parquet as pq

pq_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])
table = pq.read_table(pq_path)
cols = set(table.column_names)
head_col = "event" if "event" in cols else "head"
heads = table[head_col].to_pylist()
rels = table["relation"].to_pylist()
tails = table["tail"].to_pylist()
tmp_out = out_path.with_suffix(".tsv.tmp")
rows = 0
with tmp_out.open("w", encoding="utf-8") as fout:
    fout.write("head\trelation\ttail\n")
    for h, r, t in zip(heads, rels, tails):
        if h is None or r is None or t is None:
            continue
        hs = str(h).replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()
        rs = str(r).replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()
        ts = str(t).replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()
        if not hs or not rs or not ts:
            continue
        fout.write(f"{hs}\t{rs}\t{ts}\n")
        rows += 1
tmp_out.replace(out_path)
print(f"[train] atomic2020/train.tsv: {rows} rows (validation/test excluded)")
PY
    rm -f "${tmp_pq}"
}

if [[ "${VG_TRIPLES_ONLY}" -eq 1 ]]; then
    fetch_vg_triples
    exit 0
fi

if [[ "${ATOMIC2020_ONLY}" -eq 1 ]]; then
    fetch_atomic2020
    exit 0
fi

fetch_vg_triples
fetch_atomic2020
echo "=== Permissive training data ready at ${TRAIN_DIR} ==="
