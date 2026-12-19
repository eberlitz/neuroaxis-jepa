#!/usr/bin/env bash
# Materializes strict HELD-OUT EVALUATION benchmarks & splits under `<data_root>/eval/`:
#   - COCO val2017 (`val2017/` + `annotations/captions_val2017.json`)
#   - ESC-50 Fold 5 ONLY (`fold == 5`, 400 clips across all 50 categories)
#   - Speech Commands v2 `testing_list.txt` test WAVs ONLY
#   - 20% (`idx % 5 == 0`) held-out Wikipedia eval shards (`text/wiki_<lang>_eval.jsonl`)
#   - Suite G/I/J benchmarks (`arc`, `babi`, `csqa`, `longmemeval`, `piqa`, `simlex999`, `sugarcrepe`, `wic`, `winogrande`)
#
# Usage:
#   bash scripts/download_eval_data.sh [--migrate-from-cache] [--data-root data]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_ROOT="${REPO_ROOT}/data"
MIGRATE_FROM_CACHE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --migrate-from-cache)
            MIGRATE_FROM_CACHE=1
            shift
            ;;
        --data-root)
            DATA_ROOT="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,11p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

CACHE_DS="${DATA_ROOT}/cache/datasets"
CACHE_BENCH="${DATA_ROOT}/cache/benchmarks"
EVAL_DIR="${DATA_ROOT}/eval"

if [[ "${MIGRATE_FROM_CACHE}" -eq 0 ]]; then
    if [[ ! -d "${CACHE_DS}" ]]; then
        bash "${SCRIPT_DIR}/download_datasets.sh" --data-root "${DATA_ROOT}"
    fi
    if [[ ! -d "${CACHE_BENCH}" ]]; then
        bash "${SCRIPT_DIR}/download_eval_benchmarks.sh" --data-root "${DATA_ROOT}"
    fi
fi

uv run python - "${CACHE_DS}" "${CACHE_BENCH}" "${EVAL_DIR}" <<'PY'
import os
import shutil
import sys
from pathlib import Path

cache_ds = Path(sys.argv[1])
cache_bench = Path(sys.argv[2])
eval_dir = Path(sys.argv[3])
eval_dir.mkdir(parents=True, exist_ok=True)

def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)

def mirror_tree(src_dir: Path, dst_dir: Path) -> int:
    count = 0
    for root, _, files in os.walk(src_dir):
        rel = Path(root).relative_to(src_dir)
        for fn in files:
            link_or_copy(Path(root) / fn, dst_dir / rel / fn)
            count += 1
    return count

# 1. COCO val2017 (eval-only vision + SugarCrepe images)
src_coco = cache_ds / "coco2017"
if src_coco.is_dir():
    n = mirror_tree(src_coco, eval_dir / "coco2017")
    print(f"[eval] coco2017: {n} files linked")

# 2. ESC-50 Fold 5 ONLY
src_esc = cache_ds / "esc50"
src_esc_csv = src_esc / "meta" / "esc50.csv"
if src_esc_csv.is_file():
    dst_esc = eval_dir / "esc50"
    (dst_esc / "meta").mkdir(parents=True, exist_ok=True)
    (dst_esc / "audio").mkdir(parents=True, exist_ok=True)
    kept = 0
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
            if fold != 5:
                continue
            wav_src = src_esc / "audio" / fname
            if not wav_src.is_file():
                continue
            fout.write(line)
            link_or_copy(wav_src, dst_esc / "audio" / fname)
            kept += 1
    os.replace(tmp_esc, dst_esc / "meta" / "esc50.csv")
    print(f"[eval] esc50: {kept} Fold-5 test clips linked")

# 3. Speech Commands v2 testing_list.txt ONLY
src_sc = cache_ds / "speech_commands_v2"
test_list = src_sc / "testing_list.txt"
if src_sc.is_dir() and test_list.is_file():
    dst_sc = eval_dir / "speech_commands_v2"
    dst_sc.mkdir(parents=True, exist_ok=True)
    shutil.copy2(test_list, dst_sc / "testing_list.txt")
    kept_sc = 0
    for raw in test_list.read_text(encoding="utf-8", errors="replace").splitlines():
        rel = raw.strip()
        if not rel:
            continue
        wav_src = src_sc / rel
        if wav_src.is_file():
            link_or_copy(wav_src, dst_sc / rel)
            kept_sc += 1
    print(f"[eval] speech_commands_v2: {kept_sc} held-out test clips linked")

# 4. 20% held-out Wikipedia eval shards (idx % 5 == 0 -> text/wiki_<lang>_eval.jsonl)
src_text = cache_ds / "text"
if src_text.is_dir():
    dst_text = eval_dir / "text"
    dst_text.mkdir(parents=True, exist_ok=True)
    for jsonl in sorted(src_text.glob("*.jsonl")):
        if jsonl.name.endswith("_eval.jsonl"):
            continue
        stem = jsonl.stem
        lang_code = stem.rsplit("_", 1)[-1].lower()
        dst_eval = dst_text / f"wiki_{lang_code}_eval.jsonl"
        tmp_eval = dst_text / f"wiki_{lang_code}_eval.jsonl.tmp"
        kept_art = 0
        with jsonl.open("r", encoding="utf-8", errors="replace") as fin, \
             tmp_eval.open("w", encoding="utf-8") as fout:
            for idx, line in enumerate(fin):
                if idx % 5 != 0:
                    continue
                fout.write(line)
                kept_art += 1
        os.replace(tmp_eval, dst_eval)
        print(f"[eval] text/wiki_{lang_code}_eval.jsonl: {kept_art} held-out eval articles")

# 5. Suite G/I/J Benchmarks (exclude tar/zip archives)
if cache_bench.is_dir():
    for entry in sorted(cache_bench.iterdir()):
        if entry.name == "archives":
            continue
        dst = eval_dir / entry.name
        if entry.is_dir():
            n = mirror_tree(entry, dst)
            print(f"[eval] benchmark/{entry.name}: {n} files linked")
        elif entry.is_file():
            link_or_copy(entry, dst)
PY

mkdir -p "${EVAL_DIR}/mmlu_pro"
if [[ ! -s "${EVAL_DIR}/mmlu_pro/mmlu_pro_test.jsonl" ]]; then
    curl -fL "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/main/data/test-00000-of-00001.parquet" -o /tmp/mmlu_pro_test.parquet
    uvx --from pyarrow python -c "
import pyarrow.parquet as pq, json
t = pq.read_table('/tmp/mmlu_pro_test.parquet').to_pylist()
with open('${EVAL_DIR}/mmlu_pro/mmlu_pro_test.jsonl', 'w') as f:
    for r in t:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f'[eval] mmlu_pro: {len(t)} test rows')
"
    rm -f /tmp/mmlu_pro_test.parquet
fi

echo "=== Evaluation data ready at ${EVAL_DIR} ==="
