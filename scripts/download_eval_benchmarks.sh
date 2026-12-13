#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_DIR="${ROOT_DIR}/data/cache/benchmarks"
ARCHIVE_DIR="${BENCH_DIR}/archives"
SIMLEX_DIR="${BENCH_DIR}/simlex999"
WIC_DIR="${BENCH_DIR}/wic"
SUGAR_DIR="${BENCH_DIR}/sugarcrepe"
BABI_DIR="${BENCH_DIR}/babi"
PIQA_DIR="${BENCH_DIR}/piqa"
CSQA_DIR="${BENCH_DIR}/csqa"
WINO_DIR="${BENCH_DIR}/winogrande"
ARC_DIR="${BENCH_DIR}/arc"
LME_DIR="${BENCH_DIR}/longmemeval"
MANIFEST_FILE="${BENCH_DIR}/MANIFEST.json"

mkdir -p "${ARCHIVE_DIR}" "${SIMLEX_DIR}" "${WIC_DIR}" "${SUGAR_DIR}" "${BABI_DIR}" \
         "${PIQA_DIR}" "${CSQA_DIR}" "${WINO_DIR}" "${ARC_DIR}" "${LME_DIR}"

download_atomic() {
    local url="$1"
    local dest="$2"
    if [[ -f "${dest}" && -s "${dest}" ]]; then
        echo "[skip] Already downloaded: ${dest}"
        return 0
    fi
    local part="${dest}.part"
    echo "[dl] Fetching ${url} -> ${dest}"
    curl -fSL -C - --retry 5 --retry-delay 3 --connect-timeout 30 -o "${part}" "${url}"
    mv -f "${part}" "${dest}"
    echo "[ok] Saved ${dest} ($(du -h "${dest}" | cut -f1))"
}

# 1. SimLex-999 (English)
if [[ -f "${SIMLEX_DIR}/SimLex-999.txt" && -s "${SIMLEX_DIR}/SimLex-999.txt" ]]; then
    echo "[skip] SimLex-999.txt already extracted"
else
    SIMLEX_ZIP="${ARCHIVE_DIR}/SimLex-999.zip"
    download_atomic "https://fh295.github.io/SimLex-999.zip" "${SIMLEX_ZIP}"
    TMP_SL="${BENCH_DIR}/.tmp_simlex"
    rm -rf "${TMP_SL}"
    mkdir -p "${TMP_SL}"
    unzip -q -o "${SIMLEX_ZIP}" -d "${TMP_SL}"
    cp -f "${TMP_SL}/SimLex-999/SimLex-999.txt" "${SIMLEX_DIR}/SimLex-999.txt"
    rm -rf "${TMP_SL}"
    echo "[ok] Extracted ${SIMLEX_DIR}/SimLex-999.txt ($(wc -l < "${SIMLEX_DIR}/SimLex-999.txt") lines)"
fi

# 2. PT-SimLex-999 (Portuguese, Multilingual_Wordpairs)
download_atomic \
    "https://raw.githubusercontent.com/siabar/Multilingual_Wordpairs/master/Gold_Standards/pt-simlex.dataset" \
    "${SIMLEX_DIR}/pt-simlex.dataset"

# 3. WiC (Word-in-Context English dev split)
if [[ -f "${WIC_DIR}/dev.data.txt" && -f "${WIC_DIR}/dev.gold.txt" ]]; then
    echo "[skip] WiC dev split already extracted"
else
    WIC_ZIP="${ARCHIVE_DIR}/WiC_dataset.zip"
    download_atomic "https://pilehvar.github.io/wic/package/WiC_dataset.zip" "${WIC_ZIP}"
    TMP_WIC="${BENCH_DIR}/.tmp_wic"
    rm -rf "${TMP_WIC}"
    mkdir -p "${TMP_WIC}"
    unzip -q -o "${WIC_ZIP}" "dev/dev.data.txt" "dev/dev.gold.txt" -d "${TMP_WIC}"
    cp -f "${TMP_WIC}/dev/dev.data.txt" "${WIC_DIR}/dev.data.txt"
    cp -f "${TMP_WIC}/dev/dev.gold.txt" "${WIC_DIR}/dev.gold.txt"
    rm -rf "${TMP_WIC}"
    echo "[ok] Extracted WiC dev ($(wc -l < "${WIC_DIR}/dev.data.txt") pairs)"
fi

# 4. SugarCrepe (7 compositional subsets over COCO val2017)
for subset in replace_obj replace_att replace_rel swap_obj swap_att add_obj add_att; do
    download_atomic \
        "https://raw.githubusercontent.com/RAIVNLab/sugar-crepe/main/data/${subset}.json" \
        "${SUGAR_DIR}/${subset}.json"
done

# 5. FAIR bAbI (tasks_1-20_v1-2 EN test files for Tasks 1, 2, 11, 14)
if [[ -f "${BABI_DIR}/qa1_single-supporting-fact_test.txt" \
   && -f "${BABI_DIR}/qa2_two-supporting-facts_test.txt" \
   && -f "${BABI_DIR}/qa11_basic-coreference_test.txt" \
   && -f "${BABI_DIR}/qa14_time-reasoning_test.txt" ]]; then
    echo "[skip] bAbI test tasks already extracted"
else
    BABI_TGZ="${ARCHIVE_DIR}/babi_tasks_1-20_v1-2.tar.gz"
    download_atomic "https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz" "${BABI_TGZ}"
    TMP_BABI="${BENCH_DIR}/.tmp_babi"
    rm -rf "${TMP_BABI}"
    mkdir -p "${TMP_BABI}"
    tar -xzf "${BABI_TGZ}" -C "${TMP_BABI}" \
        "tasks_1-20_v1-2/en/qa1_single-supporting-fact_test.txt" \
        "tasks_1-20_v1-2/en/qa2_two-supporting-facts_test.txt" \
        "tasks_1-20_v1-2/en/qa11_basic-coreference_test.txt" \
        "tasks_1-20_v1-2/en/qa14_time-reasoning_test.txt"
    cp -f "${TMP_BABI}/tasks_1-20_v1-2/en/"qa*_test.txt "${BABI_DIR}/"
    rm -rf "${TMP_BABI}"
    echo "[ok] Extracted bAbI test tasks (qa1, qa2, qa11, qa14)"
fi

# 6. Suite J — PIQA (Physical Interaction QA, valid split)
if [[ -f "${PIQA_DIR}/valid.jsonl" && -f "${PIQA_DIR}/valid-labels.lst" ]]; then
    echo "[skip] PIQA valid split already extracted"
else
    PIQA_ZIP="${ARCHIVE_DIR}/physicaliqa-train-dev.zip"
    download_atomic "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip" "${PIQA_ZIP}"
    TMP_PIQA="${BENCH_DIR}/.tmp_piqa"
    rm -rf "${TMP_PIQA}"
    mkdir -p "${TMP_PIQA}"
    unzip -q -o "${PIQA_ZIP}" -d "${TMP_PIQA}"
    PIQA_VALID="$(find "${TMP_PIQA}" -name 'dev.jsonl' -o -name 'valid.jsonl' | head -n 1)"
    PIQA_LABELS="$(find "${TMP_PIQA}" -name 'dev-labels.lst' -o -name 'valid-labels.lst' | head -n 1)"
    if [[ -z "${PIQA_VALID}" || -z "${PIQA_LABELS}" ]]; then
        echo "[err] Could not locate PIQA dev/valid files inside ${PIQA_ZIP}" >&2
        exit 1
    fi
    cp -f "${PIQA_VALID}" "${PIQA_DIR}/valid.jsonl"
    cp -f "${PIQA_LABELS}" "${PIQA_DIR}/valid-labels.lst"
    rm -rf "${TMP_PIQA}"
    echo "[ok] Extracted PIQA valid ($(wc -l < "${PIQA_DIR}/valid.jsonl") items)"
fi

# 7. Suite J — CommonsenseQA (dev_rand_split.jsonl, ConceptNet-derived)
download_atomic \
    "https://s3.amazonaws.com/commensenseqa/dev_rand_split.jsonl" \
    "${CSQA_DIR}/dev_rand_split.jsonl"

# 8. Suite J — WinoGrande (dev.jsonl)
if [[ -f "${WINO_DIR}/dev.jsonl" && -s "${WINO_DIR}/dev.jsonl" ]]; then
    echo "[skip] WinoGrande dev.jsonl already extracted"
else
    WINO_ZIP="${ARCHIVE_DIR}/winogrande_1.1.zip"
    download_atomic "https://storage.googleapis.com/ai2-mosaic/public/winogrande/winogrande_1.1.zip" "${WINO_ZIP}"
    TMP_WINO="${BENCH_DIR}/.tmp_wino"
    rm -rf "${TMP_WINO}"
    mkdir -p "${TMP_WINO}"
    unzip -q -o "${WINO_ZIP}" -d "${TMP_WINO}"
    WINO_DEV="$(find "${TMP_WINO}" -name 'dev.jsonl' | head -n 1)"
    if [[ -z "${WINO_DEV}" ]]; then
        echo "[err] Could not locate dev.jsonl inside ${WINO_ZIP}" >&2
        exit 1
    fi
    cp -f "${WINO_DEV}" "${WINO_DIR}/dev.jsonl"
    rm -rf "${TMP_WINO}"
    echo "[ok] Extracted WinoGrande dev ($(wc -l < "${WINO_DIR}/dev.jsonl") items)"
fi

# 9. Suite J — AI2 ARC-Easy & ARC-Challenge (test splits via lightweight HuggingFace JSON API)
fetch_arc_split() {
    local cfg="$1"
    local out_file="$2"
    if [[ -f "${out_file}" && -s "${out_file}" ]]; then
        echo "[skip] ARC ${cfg} already downloaded: ${out_file}"
        return 0
    fi
    echo "[dl] Fetching allenai/ai2_arc ${cfg} test -> ${out_file}"
    python3 - "${cfg}" "${out_file}" <<'PYEOF'
import json
import os
import sys
import time
import urllib.error
import urllib.request

cfg, out_file = sys.argv[1], sys.argv[2]
part = out_file + ".part"
offset = 0
length = 100
rows_written = 0

with open(part, "w", encoding="utf-8") as out:
    while True:
        url = f"https://datasets-server.huggingface.co/rows?dataset=allenai/ai2_arc&config={cfg}&split=test&offset={offset}&length={length}"
        data = None
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
            except Exception:
                if attempt < 5:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        batch = data.get("rows", []) if data else []
        if not batch:
            break
        for entry in batch:
            row = entry.get("row", entry)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows_written += 1
        total = data.get("num_rows_total", 0)
        offset += len(batch)
        if offset >= total:
            break

os.replace(part, out_file)
print(f"[ok] Saved {out_file} ({rows_written} rows)")
PYEOF
}

fetch_arc_split "ARC-Easy" "${ARC_DIR}/arc_easy_test.jsonl"
fetch_arc_split "ARC-Challenge" "${ARC_DIR}/arc_challenge_test.jsonl"

# 10. Suite J — LongMemEval (ICLR 2025, oracle cleaned 500-question multi-track benchmark)
download_atomic \
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json" \
    "${LME_DIR}/longmemeval_oracle.json"

# 11. Write MANIFEST.json
python3 - "${BENCH_DIR}" "${MANIFEST_FILE}" <<'PYEOF'
import json
import os
import sys
from datetime import datetime, timezone

bench_dir, manifest_path = sys.argv[1], sys.argv[2]

def line_count(rel):
    p = os.path.join(bench_dir, rel)
    if not os.path.isfile(p):
        return 0
    with open(p, "rb") as f:
        return sum(1 for _ in f)

def json_len(rel):
    p = os.path.join(bench_dir, rel)
    if not os.path.isfile(p):
        return 0
    with open(p, "r", encoding="utf-8") as f:
        return len(json.load(f))

sugar_counts = {}
for subset in ["replace_obj", "replace_att", "replace_rel", "swap_obj", "swap_att", "add_obj", "add_att"]:
    p = os.path.join(bench_dir, "sugarcrepe", f"{subset}.json")
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f:
            sugar_counts[subset] = len(json.load(f))

manifest = {
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "simlex999_en_lines": line_count("simlex999/SimLex-999.txt"),
    "simlex999_pt_lines": line_count("simlex999/pt-simlex.dataset"),
    "wic_dev_pairs": line_count("wic/dev.data.txt"),
    "sugarcrepe_subsets": sugar_counts,
    "babi_lines": {
        "qa1": line_count("babi/qa1_single-supporting-fact_test.txt"),
        "qa2": line_count("babi/qa2_two-supporting-facts_test.txt"),
        "qa11": line_count("babi/qa11_basic-coreference_test.txt"),
        "qa14": line_count("babi/qa14_time-reasoning_test.txt"),
    },
    "frontier": {
        "piqa_valid": line_count("piqa/valid.jsonl"),
        "csqa_dev": line_count("csqa/dev_rand_split.jsonl"),
        "winogrande_dev": line_count("winogrande/dev.jsonl"),
        "arc_easy_test": line_count("arc/arc_easy_test.jsonl"),
        "arc_challenge_test": line_count("arc/arc_challenge_test.jsonl"),
        "longmemeval_oracle": json_len("longmemeval/longmemeval_oracle.json"),
    },
}
with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
print(json.dumps(manifest, indent=2))
PYEOF
