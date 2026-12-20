#!/usr/bin/env bash
# Materializes strict TRAINING-ONLY datasets under `<data_root>/train/`:
#   - Flickr30k `train` split ONLY (`split == "train"`, zero val/test, ZERO coco2017)
#   - ESC-50 Folds 1-4 ONLY (`fold != 5`, zero Fold 5)
#   - Speech Commands v2 training WAVs ONLY (strictly excluding `testing_list.txt` & `validation_list.txt`)
#   - ConceptNet 5.7, WordNet-PT, TinyStories valid
#   - 80% (`idx % 5 != 0`) train-only Wikipedia JSONL shards (ZERO `*_eval.jsonl`)
#
# Usage:
#   bash scripts/download_train_data.sh [--migrate-from-cache] [--data-root data] [--lang en|pt|es|de]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_ROOT="${REPO_ROOT}/data"
MIGRATE_FROM_CACHE=0
LANG_FILTER=""
ATOMIC2020_ONLY=0
VG_TRIPLES_ONLY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --migrate-from-cache)
            MIGRATE_FROM_CACHE=1
            shift
            ;;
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
        --lang)
            LANG_FILTER="$2"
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

CACHE_DS="${DATA_ROOT}/cache/datasets"
TRAIN_DIR="${DATA_ROOT}/train"

if [[ "${VG_TRIPLES_ONLY}" -eq 1 ]]; then
    VG_DIR="${TRAIN_DIR}/visual_genome"
    mkdir -p "${VG_DIR}"
    for base in image_data.json relationships.json attributes.json; do
        json_path="${VG_DIR}/${base}"
        zip_path="${VG_DIR}/${base}.zip"
        if [[ -s "${json_path}" ]]; then
            echo "[train] visual_genome/${base}: already present"
            continue
        fi
        if [[ ! -s "${zip_path}" ]]; then
            curl -fL "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/${base}.zip" -o "${zip_path}.part" \
                && mv "${zip_path}.part" "${zip_path}"
            echo "[train] visual_genome/${base}.zip: downloaded"
        fi
        unzip -o -q "${zip_path}" -d "${VG_DIR}"
        echo "[train] visual_genome/${base}: extracted"
    done
    exit 0
fi

if [[ "${ATOMIC2020_ONLY}" -eq 1 ]]; then
    ATOMIC_DIR="${TRAIN_DIR}/atomic2020"
    ATOMIC_TRAIN="${ATOMIC_DIR}/train.tsv"
    mkdir -p "${ATOMIC_DIR}"
    if [[ -s "${ATOMIC_TRAIN}" ]]; then
        echo "[train] atomic2020/train.tsv: already present"
    else
        tmp_pq="/tmp/atomic2020_train.parquet"
        curl -fL "https://huggingface.co/datasets/Estwld/atomic2020-origin/resolve/main/data/train-00000-of-00001-1ca58cdaff3335a9.parquet" -o "${tmp_pq}.part" \
            && mv "${tmp_pq}.part" "${tmp_pq}"
        uvx --from pyarrow python - "${tmp_pq}" "${ATOMIC_TRAIN}" <<'PY'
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
    fi
    exit 0
fi

if [[ "${MIGRATE_FROM_CACHE}" -eq 0 ]] && [[ ! -d "${CACHE_DS}" ]]; then
    echo "Cache datasets directory '${CACHE_DS}' not found; running scripts/download_datasets.sh..."
    bash "${SCRIPT_DIR}/download_datasets.sh" --data-root "${DATA_ROOT}"
fi

if [[ ! -d "${CACHE_DS}" ]]; then
    echo "ERROR: Missing source cache directory '${CACHE_DS}'" >&2
    exit 1
fi

uv run python - "${CACHE_DS}" "${TRAIN_DIR}" "${LANG_FILTER}" <<'PY'
import csv
import os
import shutil
import sys
from pathlib import Path

cache_ds = Path(sys.argv[1])
train_dir = Path(sys.argv[2])
lang_filter = sys.argv[3].strip().lower()

train_dir.mkdir(parents=True, exist_ok=True)

# Guardrail: training root must NEVER contain COCO or eval text shards.
coco_leftover = train_dir / "coco2017"
if coco_leftover.exists():
    shutil.rmtree(coco_leftover)

def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)

# 1. Flickr30k (train split ONLY)
src_flickr = cache_ds / "flickr30k"
if src_flickr.is_dir() and (src_flickr / "flickr_annotations_30k.csv").is_file():
    dst_flickr = train_dir / "flickr30k"
    dst_imgs = dst_flickr / "images"
    dst_imgs.mkdir(parents=True, exist_ok=True)
    kept_rows = 0
    seen_imgs = set()
    tmp_csv = dst_flickr / "flickr_annotations_30k.csv.tmp"
    with (src_flickr / "flickr_annotations_30k.csv").open("r", encoding="utf-8", errors="replace", newline="") as fin, \
         tmp_csv.open("w", encoding="utf-8", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        header = next(reader, None)
        if header is not None:
            writer.writerow(header)
        for row in reader:
            if len(row) < 4:
                continue
            split = row[2].strip().lower()
            fname = row[3].strip()
            if split != "train":
                continue
            img_src = src_flickr / "images" / fname
            if not img_src.is_file():
                continue
            writer.writerow(row)
            kept_rows += 1
            if fname not in seen_imgs:
                seen_imgs.add(fname)
                link_or_copy(img_src, dst_imgs / fname)
    os.replace(tmp_csv, dst_flickr / "flickr_annotations_30k.csv")
    print(f"[train] flickr30k: {kept_rows} train rows, {len(seen_imgs)} unique images")

# 2. ESC-50 (Folds 1-4 ONLY, strictly zero Fold 5)
src_esc = cache_ds / "esc50"
src_esc_csv = src_esc / "meta" / "esc50.csv"
if src_esc_csv.is_file():
    dst_esc = train_dir / "esc50"
    (dst_esc / "meta").mkdir(parents=True, exist_ok=True)
    (dst_esc / "audio").mkdir(parents=True, exist_ok=True)
    kept_esc = 0
    tmp_esc = dst_esc / "meta" / "esc50.csv.tmp"
    with src_esc_csv.open("r", encoding="utf-8", errors="replace") as fin, \
         tmp_esc.open("w", encoding="utf-8") as fout:
        header = fin.readline()
        if header:
            fout.write(header)
        for line in fin:
            cols = line.split(",")
            if len(cols) < 4:
                continue
            fname = cols[0].strip()
            try:
                fold = int(cols[1].strip())
            except ValueError:
                continue
            if fold == 5:
                continue
            wav_src = src_esc / "audio" / fname
            if not wav_src.is_file():
                continue
            fout.write(line)
            link_or_copy(wav_src, dst_esc / "audio" / fname)
            kept_esc += 1
    os.replace(tmp_esc, dst_esc / "meta" / "esc50.csv")
    print(f"[train] esc50: {kept_esc} clips (Folds 1-4 only; Fold 5 excluded)")

# 3. Speech Commands v2 (train split ONLY: exclude testing_list.txt & validation_list.txt)
src_sc = cache_ds / "speech_commands_v2"
if src_sc.is_dir():
    dst_sc = train_dir / "speech_commands_v2"
    dst_sc.mkdir(parents=True, exist_ok=True)
    excluded = set()
    for list_name in ("testing_list.txt", "validation_list.txt"):
        lp = src_sc / list_name
        if lp.is_file():
            shutil.copy2(lp, dst_sc / list_name)
            for raw in lp.read_text(encoding="utf-8", errors="replace").splitlines():
                rel = raw.strip()
                if rel:
                    excluded.add(rel)
    kept_sc = 0
    for cat_dir in sorted(src_sc.iterdir()):
        if not cat_dir.is_dir():
            continue
        cat_name = cat_dir.name
        if cat_name == "_background_noise_":
            for wav in cat_dir.iterdir():
                if wav.is_file() and wav.suffix == ".wav":
                    link_or_copy(wav, dst_sc / cat_name / wav.name)
            continue
        for wav in cat_dir.iterdir():
            if not wav.is_file() or wav.suffix != ".wav":
                continue
            rel = f"{cat_name}/{wav.name}"
            if rel in excluded:
                continue
            link_or_copy(wav, dst_sc / cat_name / wav.name)
            kept_sc += 1
    print(f"[train] speech_commands_v2: {kept_sc} train clips ({len(excluded)} val/test excluded)")

# 4. ConceptNet & WordNet-PT
cn_src = cache_ds / "conceptnet" / "conceptnet-assertions-5.7.0.csv.gz"
if cn_src.is_file():
    link_or_copy(cn_src, train_dir / "conceptnet" / cn_src.name)
    print(f"[train] conceptnet: linked {cn_src.name}")

wn_src = cache_ds / "wordnet_pt" / "wn-data-por.tab"
if wn_src.is_file():
    link_or_copy(wn_src, train_dir / "wordnet_pt" / wn_src.name)
    print(f"[train] wordnet_pt: linked {wn_src.name}")

# 5. Text corpora (TinyStories + 80% idx % 5 != 0 Wikipedia train shards)
src_text = cache_ds / "text"
if src_text.is_dir():
    dst_text = train_dir / "text"
    dst_text.mkdir(parents=True, exist_ok=True)
    # Remove any accidental eval shard in train dir
    for p in dst_text.glob("*_eval.jsonl"):
        p.unlink()
    ts_src = src_text / "tinystories_valid.txt"
    if ts_src.is_file() and not lang_filter:
        link_or_copy(ts_src, dst_text / ts_src.name)
        print(f"[train] text: linked {ts_src.name}")
    for jsonl in sorted(src_text.glob("*.jsonl")):
        if jsonl.name.endswith("_eval.jsonl"):
            continue
        stem = jsonl.stem
        lang_code = stem.rsplit("_", 1)[-1].lower()
        if lang_filter and lang_code != lang_filter:
            continue
        dst_jsonl = dst_text / jsonl.name
        tmp_jsonl = dst_text / f"{jsonl.name}.tmp"
        kept_art = 0
        dropped_eval = 0
        with jsonl.open("r", encoding="utf-8", errors="replace") as fin, \
             tmp_jsonl.open("w", encoding="utf-8") as fout:
            for idx, line in enumerate(fin):
                if idx % 5 == 0:
                    dropped_eval += 1
                    continue
                fout.write(line)
                kept_art += 1
        os.replace(tmp_jsonl, dst_jsonl)
        print(f"[train] text/{jsonl.name}: {kept_art} train articles ({dropped_eval} eval articles held out)")
PY

# 6. Science QA training splits (SciQ + OpenBookQA, strictly train splits, zero ARC/CSQA overlap)
if [[ -z "${LANG_FILTER}" || "${LANG_FILTER}" == "en" ]]; then
    mkdir -p "${TRAIN_DIR}/text"
    for spec in \
        "sciq_train.jsonl|https://huggingface.co/datasets/allenai/sciq/resolve/main/data/train-00000-of-00001.parquet" \
        "openbookqa_train.jsonl|https://huggingface.co/datasets/allenai/openbookqa/resolve/main/additional/train-00000-of-00001.parquet"
    do
        out_name="${spec%%|*}"
        url="${spec#*|}"
        out_path="${TRAIN_DIR}/text/${out_name}"
        if [[ -s "${out_path}" ]]; then
            echo "[train] text/${out_name}: already present"
        else
            tmp_pq="/tmp/${out_name}.parquet"
            curl -fL "${url}" -o "${tmp_pq}"
            uvx --from pyarrow python -c "
import pyarrow.parquet as pq, json
t = pq.read_table('${tmp_pq}').to_pylist()
with open('${out_path}', 'w') as f:
    for r in t:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f'[train] text/${out_name}: {len(t)} rows')
"
            rm -f "${tmp_pq}"
        fi
    done
fi

# 7. Conceptual Captions 3M subset (`pixparse/cc3m-wds`, first 10 shards ~= 100k pairs)
CC3M_DIR="${TRAIN_DIR}/cc3m"
mkdir -p "${CC3M_DIR}"
for i in $(seq -w 0 9); do
    shard="cc3m-train-000${i}.tar"
    shard_path="${CC3M_DIR}/${shard}"
    if [[ -s "${shard_path}" ]]; then
        echo "[train] cc3m/${shard}: already present"
    else
        curl -fL "https://huggingface.co/datasets/pixparse/cc3m-wds/resolve/main/${shard}" -o "${shard_path}.part" \
            && mv "${shard_path}.part" "${shard_path}"
        echo "[train] cc3m/${shard}: downloaded"
    fi
done

# 8. Visual Genome (`VG_100K` images + `region_descriptions.json`)
VG_DIR="${TRAIN_DIR}/visual_genome"
mkdir -p "${VG_DIR}"
for spec in \
    "region_descriptions.json.zip|https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/region_descriptions.json.zip" \
    "images.zip|https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip" \
    "images2.zip|https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip"
do
    fname="${spec%%|*}"
    url="${spec#*|}"
    fpath="${VG_DIR}/${fname}"
    if [[ -s "${fpath}" ]]; then
        echo "[train] visual_genome/${fname}: already present"
    else
        curl -fL "${url}" -o "${fpath}.part" && mv "${fpath}.part" "${fpath}"
        echo "[train] visual_genome/${fname}: downloaded"
    fi
done

# 9. ATOMIC2020 (`R-180`, CC BY 4.0 — train.tsv ONLY, strictly excluding dev.tsv & test.tsv)
if [[ -z "${LANG_FILTER}" || "${LANG_FILTER}" == "en" ]]; then
    ATOMIC_DIR="${TRAIN_DIR}/atomic2020"
    ATOMIC_TRAIN="${ATOMIC_DIR}/train.tsv"
    mkdir -p "${ATOMIC_DIR}"
    if [[ -s "${ATOMIC_TRAIN}" ]]; then
        echo "[train] atomic2020/train.tsv: already present"
    else
        tmp_pq="/tmp/atomic2020_train.parquet"
        curl -fL "https://huggingface.co/datasets/Estwld/atomic2020-origin/resolve/main/data/train-00000-of-00001-1ca58cdaff3335a9.parquet" -o "${tmp_pq}.part" \
            && mv "${tmp_pq}.part" "${tmp_pq}"
        uvx --from pyarrow python - "${tmp_pq}" "${ATOMIC_TRAIN}" <<'PY'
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
    fi
fi

echo "=== Training data ready at ${TRAIN_DIR} ==="
