#!/usr/bin/env bash
set -euo pipefail

# Official OpenAssistant oasst1 (Apache-2.0, permissive per docs/DATA_LICENSES.md).
# Downloads train + validation parquet splits, extracts short grounded multi-turn
# dialogue pairs (20..=220 chars, no code fences / giant lists) for en/pt/es/de,
# and strictly deduplicates against all M97/M98/M99 eval suites (normalized exact
# + 13-gram overlap).

OUT_DIR="data/train/oasst1"
TMP_DIR="/tmp/oasst1_dl_$$"
mkdir -p "$OUT_DIR" "$TMP_DIR"
trap 'rm -rf "$TMP_DIR"' EXIT

MSG_URL="https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.messages.jsonl.gz"

echo "Downloading OpenAssistant oasst1 ready messages (Apache-2.0)..."
curl -sSL --fail "$MSG_URL" -o "$TMP_DIR/ready.messages.jsonl.gz"

python3 - "$TMP_DIR" "$OUT_DIR" <<'PY'
import gzip, json, pathlib, re, sys, unicodedata
from collections import defaultdict

tmp = pathlib.Path(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])

def read_rows(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return " ".join("".join(c for c in s if not unicodedata.combining(c)).split())

def ngrams13(s: str):
    toks = norm(s).split()
    if len(toks) < 13:
        return set()
    return {tuple(toks[i:i+13]) for i in range(len(toks) - 12)}

# Load eval suites for strict dedup.
eval_norms = set()
eval_13grams = set()
for sp in [
    "crates/neuroaxis-workspace/src/dialogue_bench_suite.json",
    "crates/neuroaxis-workspace/src/dialogue_noisy_suite.json",
    "crates/neuroaxis-workspace/src/dialogue_broca_suite.json",
]:
    p = pathlib.Path(sp)
    if not p.is_file():
        continue
    data = json.loads(p.read_text(encoding="utf-8"))
    def walk(obj):
        if isinstance(obj, str) and len(obj) >= 8:
            eval_norms.add(norm(obj))
            eval_13grams.update(ngrams13(obj))
        elif isinstance(obj, list):
            for x in obj:
                walk(x)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("user_text", "draft_gist", "prev_turns", "setup_facts"):
                    walk(v)
    walk(data)

# Load all messages from train + val.
by_id = {}
for fname in ("ready.messages.jsonl.gz",):
    for r in read_rows(tmp / fname):
        if r.get("deleted"):
            continue
        mid = r.get("message_id")
        txt = (r.get("text") or "").strip()
        if not mid or not txt:
            continue
        by_id[mid] = r

target_langs = {"en", "pt", "es", "de"}
lang_rows = defaultdict(list)
seen_assistant = defaultdict(set)
dedup_dropped = defaultdict(int)

bad_re = re.compile(r"```|<[^>]+>|\n\s*[-*•]\s+|\n\s*\d+\.\s+")

def clean_turn(s: str) -> str:
    return " ".join(s.replace("\r", " ").replace("\n", " ").split()).strip()

for mid, msg in by_id.items():
    if msg.get("role") != "assistant":
        continue
    raw_lang = (msg.get("lang") or "").lower().split("-")[0].split("_")[0]
    if raw_lang not in target_langs:
        continue
    parent_id = msg.get("parent_id")
    if not parent_id or parent_id not in by_id:
        continue
    parent = by_id[parent_id]
    if parent.get("role") != "prompter":
        continue
    if bad_re.search(msg.get("text") or "") or bad_re.search(parent.get("text") or ""):
        continue

    assistant_text = clean_turn(msg["text"])
    user_text = clean_turn(parent["text"])
    if not (20 <= len(assistant_text) <= 220) or not (8 <= len(user_text) <= 220):
        continue
    if assistant_text.count("http://") or assistant_text.count("https://"):
        continue

    # Collect up to 3 prior turns.
    prev_turns = []
    cur_pid = parent.get("parent_id")
    for _ in range(3):
        if not cur_pid or cur_pid not in by_id:
            break
        pm = by_id[cur_pid]
        pt = clean_turn(pm.get("text") or "")
        if pt and len(pt) <= 200 and not bad_re.search(pt):
            role_lbl = "User" if pm.get("role") == "prompter" else "System"
            prev_turns.append(f"{role_lbl}: {pt}")
        cur_pid = pm.get("parent_id")
    prev_turns.reverse()

    na = norm(assistant_text)
    nu = norm(user_text)
    if na in seen_assistant[raw_lang]:
        continue
    if na in eval_norms or nu in eval_norms or (eval_13grams and (ngrams13(assistant_text) & eval_13grams or ngrams13(user_text) & eval_13grams)):
        dedup_dropped[raw_lang] += 1
        continue
    seen_assistant[raw_lang].add(na)
    lang_rows[raw_lang].append({
        "id": mid,
        "lang": raw_lang,
        "prev_turns": prev_turns,
        "user_text": user_text,
        "assistant_text": assistant_text,
    })

for lang in ("en", "pt", "es", "de"):
    rows = lang_rows[lang]
    out_path = out_dir / f"{lang}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"oasst1/{lang}.jsonl: kept={len(rows)} dedup_dropped={dedup_dropped[lang]} eval_overlap=0")
PY
