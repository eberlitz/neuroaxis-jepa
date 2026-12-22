#!/usr/bin/env bash
set -euo pipefail

# M110 — Childhood-Scale (~32M-40M BPE tokens, balanced EN/PT/ES/DE)
# Strictly permissive sources (docs/DATA_LICENSES.md):
#   1. OpenAssistant oasst1 + oasst2  (Apache-2.0)
#   2. Tatoeba sentences              (CC BY 2.0 FR)
#   3. FineWeb-Edu (EN) / FineWeb-2 (PT/ES/DE) (ODC-By 1.0) via HF Datasets Server
#
# Zero CC BY-SA, zero NC, zero Synthetic-restricted.
# Strict dedup (exact normalized + 13-gram overlap) against ALL M97-M108 eval suites + WiC dev.
# Deterministic hash split into train ({lang}.jsonl) and held-out val (val_{lang}.jsonl).

OUT_DIR="data/train/childhood_m110"
OASST1_DIR="data/train/oasst1"
TMP_DIR="/tmp/m110_corpus_$$"
TARGET_CLAUSES_PER_LANG="${TARGET_CLAUSES_PER_LANG:-520000}"
VAL_CAP_PER_LANG="${VAL_CAP_PER_LANG:-500}"
FW_ROWS_PER_LANG="${FW_ROWS_PER_LANG:-6000}"

mkdir -p "$OUT_DIR" "$TMP_DIR"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "=== [1/4] Downloading OpenAssistant oasst2 (Apache-2.0) ==="
curl -sSL --fail --retry 3 --retry-delay 2 \
  "https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/main/2023-11-05_oasst2_ready.messages.jsonl.gz" \
  -o "$TMP_DIR/oasst2.messages.jsonl.gz"

echo "=== [2/4] Downloading Tatoeba sentences (CC BY 2.0 FR) ==="
for pair in "en:eng" "pt:por" "es:spa" "de:deu"; do
  lang="${pair%%:*}"
  iso3="${pair##*:}"
  echo "  tatoeba $lang ($iso3)..."
  curl -sSL --fail --retry 3 --retry-delay 2 \
    "https://downloads.tatoeba.org/exports/per_language/${iso3}/${iso3}_sentences.tsv.bz2" \
    -o "$TMP_DIR/tatoeba_${lang}.tsv.bz2"
done

echo "=== [3/4] Downloading FineWeb-Edu (EN) & FineWeb-2 (PT/ES/DE) (ODC-By 1.0) ==="
python3 - "$TMP_DIR" "$FW_ROWS_PER_LANG" <<'PY'
import json, pathlib, sys, time, urllib.parse, urllib.request, urllib.error

tmp = pathlib.Path(sys.argv[1])
target_rows = int(sys.argv[2])

sources = [
    ("en", "HuggingFaceFW/fineweb-edu", "sample-10BT"),
    ("pt", "HuggingFaceFW/fineweb-2", "por_Latn"),
    ("es", "HuggingFaceFW/fineweb-2", "spa_Latn"),
    ("de", "HuggingFaceFW/fineweb-2", "deu_Latn"),
]

for lang, dataset, config in sources:
    out_path = tmp / f"fineweb_{lang}.jsonl"
    fetched = 0
    offset = 0
    retries = 0
    with out_path.open("w", encoding="utf-8") as f:
        while fetched < target_rows:
            length = min(100, target_rows - fetched)
            qs = urllib.parse.urlencode({
                "dataset": dataset,
                "config": config,
                "split": "train",
                "offset": offset,
                "length": length,
            })
            url = f"https://datasets-server.huggingface.co/rows?{qs}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "neuroaxis-m110/1.0"})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                rows = data.get("rows") or []
                if not rows:
                    break
                for r in rows:
                    txt = ((r.get("row") or {}).get("text") or "").strip()
                    if txt:
                        f.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")
                        fetched += 1
                offset += len(rows)
                retries = 0
                if fetched % 1000 == 0:
                    print(f"  fineweb {lang}: {fetched}/{target_rows} docs")
                time.sleep(0.08)
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                retries += 1
                if retries > 6:
                    print(f"  fineweb {lang}: stopped early at {fetched} docs ({e})")
                    break
                time.sleep(1.5 * retries)
    print(f"  fineweb {lang}: saved {fetched} docs")
PY

echo "=== [4/4] Filtering (R-265), Eval-Deduping (exact + 13-gram), Splitting & Writing ==="
python3 - "$TMP_DIR" "$OASST1_DIR" "$OUT_DIR" "$TARGET_CLAUSES_PER_LANG" "$VAL_CAP_PER_LANG" <<'PY'
import bz2, gzip, hashlib, json, pathlib, re, sys, unicodedata
from collections import defaultdict

tmp = pathlib.Path(sys.argv[1])
oasst1_dir = pathlib.Path(sys.argv[2])
out_dir = pathlib.Path(sys.argv[3])
target_per_lang = int(sys.argv[4])
val_cap = int(sys.argv[5])

LANGS = ("en", "pt", "es", "de")

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())

def ngrams13(s: str):
    toks = norm(s).split()
    if len(toks) < 13:
        return set()
    return {tuple(toks[i:i+13]) for i in range(len(toks) - 12)}

def stable_pct(key: str) -> int:
    h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") % 100

# --- Build strict eval dedup sets from ALL M97-M108 eval suites + WiC dev ---
eval_norms = set()
eval_13grams = set()

def add_eval_str(s: str):
    ns = norm(s)
    if len(ns) >= 8:
        eval_norms.add(ns)
    eval_13grams.update(ngrams13(s))

suite_files = [
    "crates/neuroaxis-workspace/src/dialogue_bench_suite.json",
    "crates/neuroaxis-workspace/src/dialogue_noisy_suite.json",
    "crates/neuroaxis-workspace/src/dialogue_broca_suite.json",
    "crates/neuroaxis-workspace/src/dialogue_sense_suite.json",
    "crates/neuroaxis-workspace/src/dialogue_multiprop_suite.json",
    "crates/neuroaxis-workspace/src/dialogue_open_suite.json",
    "crates/neuroaxis-workspace/src/dialogue_soak_suite.json",
    "data/eval/dialogue/diagnostic_60.json",
]

skip_keys = {"id", "lang", "category", "expected_polarity", "version", "notes", "move", "act", "role", "relation"}

def walk_eval(obj):
    if isinstance(obj, str):
        add_eval_str(obj)
    elif isinstance(obj, list):
        for x in obj:
            walk_eval(x)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k not in skip_keys:
                walk_eval(v)

for sp in suite_files:
    p = pathlib.Path(sp)
    if p.is_file():
        walk_eval(json.loads(p.read_text(encoding="utf-8")))

wic_dev = pathlib.Path("data/eval/wic/dev.data.txt")
if wic_dev.is_file():
    for line in wic_dev.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split("\t")
        for s in parts[3:5]:
            add_eval_str(s)

print(f"Loaded eval dedup sets: exact_norms={len(eval_norms)}, 13grams={len(eval_13grams)}")

def is_eval_overlap(text: str) -> bool:
    if not text:
        return False
    nt = norm(text)
    if nt in eval_norms:
        return True
    if eval_13grams and len(nt.split()) >= 13:
        if ngrams13(text) & eval_13grams:
            return True
    return False

# --- R-265 quality filters ---
bad_re = re.compile(r"```|<[^>]+>|https?://|www\.|\|\s*[-:]+\s*\||\[\d+\]|\{\{|\}\}")
refusal_re = re.compile(
    r"\b(as an ai|language model|i cannot|i'm sorry, as an|modelo de linguagem|"
    r"como uma ia|como ia,|modelo de lenguaje|como una ia|sprachmodell|als ki)\b",
    re.IGNORECASE,
)

STOPWORDS = {
    "that", "this", "with", "from", "have", "what", "when", "where", "which", "their", "there",
    "would", "could", "should", "about", "after", "before", "because", "while", "these", "those",
    "into", "your", "they", "them", "been", "were", "will", "just", "very", "also", "more", "some",
    "para", "como", "mais", "como", "isso", "esse", "essa", "este", "esta", "aqui", "onde", "qual",
    "quem", "muito", "pode", "pelo", "pela", "sobre", "entre", "depois", "antes", "porque", "voce",
    "voces", "esta", "estao", "foram", "sera", "tudo", "nada", "todo", "toda", "mesmo",
    "pero", "como", "mas", "este", "esta", "esto", "aqui", "donde", "cual", "quien", "mucho",
    "puede", "sobre", "entre", "despues", "antes", "porque", "usted", "ustedes", "estos", "estas",
    "todo", "toda", "todos", "todas", "mismo", "esta", "estan", "fueron", "sera",
    "dass", "eine", "einen", "einem", "einer", "eines", "nicht", "auch", "noch", "nach", "uber",
    "unter", "aber", "oder", "wenn", "weil", "diese", "dieser", "dieses", "hier", "dort", "wird",
    "sind", "sein", "hatte", "haben", "kann", "konnen", "mehr", "sehr", "alle", "sich", "mich",
    "dich", "durch", "gegen", "ohne", "wieder", "schon", "immer",
}

def clean_ws(s: str) -> str:
    return " ".join(s.replace("\r", " ").replace("\n", " ").replace("\t", " ").split()).strip()

def is_clean_clause(s: str) -> bool:
    if not (20 <= len(s) <= 140):
        return False
    if bad_re.search(s) or refusal_re.search(s):
        return False
    # Require mostly alphabetic characters
    letters = sum(1 for c in s if c.isalpha())
    if letters < 12 or letters / max(1, len(s)) < 0.62:
        return False
    words = s.split()
    if not (4 <= len(words) <= 28):
        return False
    return True

def extract_terms(text: str, limit: int = 3):
    seen = set()
    out = []
    for raw in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]{4,}", text):
        low = raw.lower()
        if low in STOPWORDS or low in seen:
            continue
        seen.add(low)
        out.append(raw)
        if len(out) >= limit:
            break
    return out

def extract_overlap_copy_spans(src: str, tgt: str, limit: int = 2):
    tgt_low = tgt.lower()
    seen = set()
    out = []
    for raw in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]{5,}", src):
        low = raw.lower()
        if low in STOPWORDS or low in seen:
            continue
        if low in tgt_low:
            seen.add(low)
            out.append(raw)
            if len(out) >= limit:
                break
    return out

def split_sentences(text: str):
    # Split on sentence-ending punctuation followed by whitespace
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = []
    for p in parts:
        p = clean_ws(p)
        if p:
            out.append(p)
    return out

# Intent IDs matching neuroaxis_grounding::VOCODER_INTENT_*
INTENT_ANSWER = 0
INTENT_STATEMENT = 1
INTENT_FOLLOWUP = 9

train_records = {l: [] for l in LANGS}
val_records = {l: [] for l in LANGS}
seen_targets = {l: set() for l in LANGS}
dedup_dropped = defaultdict(int)
source_counts = defaultdict(lambda: defaultdict(int))

def try_add(lang: str, source: str, user_text: str, prev_clause: str, target_clause: str,
            intent_id: int, val_pct: int, is_dialogue: bool):
    if not is_clean_clause(target_clause):
        return False
    nt = norm(target_clause)
    if nt in seen_targets[lang]:
        return False
    if is_eval_overlap(target_clause) or is_eval_overlap(user_text) or is_eval_overlap(prev_clause):
        dedup_dropped[lang] += 1
        return False
    seen_targets[lang].add(nt)

    if is_dialogue:
        copy_spans = extract_overlap_copy_spans(f"{user_text} {prev_clause}", target_clause, 2)
        frame_terms = extract_terms(target_clause, 3)
    else:
        copy_spans = extract_overlap_copy_spans(prev_clause, target_clause, 2)
        frame_terms = extract_terms(target_clause, 3)

    rec = {
        "lang": lang,
        "source": source,
        "user_text": user_text,
        "prev_clause": prev_clause,
        "target_clause": target_clause,
        "frame_terms": frame_terms,
        "copy_spans": copy_spans,
        "intent_id": intent_id,
    }
    key = f"m110:{lang}:{source}:{user_text}:{prev_clause}:{target_clause}"
    is_val = stable_pct(key) < val_pct
    if is_val and len(val_records[lang]) < val_cap:
        val_records[lang].append(rec)
    else:
        train_records[lang].append(rec)
    source_counts[lang][source] += 1
    return True

# --- 1. Existing oasst1 (Apache-2.0) ---
for lang in LANGS:
    p = oasst1_dir / f"{lang}.jsonl"
    if not p.is_file():
        continue
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        ut = clean_ws(row.get("user_text") or "")
        at = clean_ws(row.get("assistant_text") or "")
        if not ut or not at or refusal_re.search(at) or bad_re.search(at):
            continue
        clauses = split_sentences(at)
        # R-265: drop single-question deflections
        if len(clauses) == 1 and clauses[0].endswith("?") and "?" in ut:
            continue
        prev = ""
        for ci, cl in enumerate(clauses[:3]):
            intent = INTENT_FOLLOWUP if ci > 0 else (INTENT_ANSWER if "?" in ut else INTENT_STATEMENT)
            try_add(lang, "oasst1", ut[:220], prev[:180], cl, intent, 15, True)
            prev = cl

# --- 2. OpenAssistant oasst2 (Apache-2.0) ---
by_id = {}
oasst2_gz = tmp / "oasst2.messages.jsonl.gz"
if oasst2_gz.is_file():
    with gzip.open(oasst2_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("deleted"):
                continue
            mid = r.get("message_id")
            if mid and (r.get("text") or "").strip():
                by_id[mid] = r

    for mid, msg in by_id.items():
        if msg.get("role") != "assistant":
            continue
        lang = (msg.get("lang") or "").lower().split("-")[0].split("_")[0]
        if lang not in LANGS:
            continue
        pid = msg.get("parent_id")
        if not pid or pid not in by_id:
            continue
        parent = by_id[pid]
        if parent.get("role") != "prompter":
            continue
        raw_a = msg.get("text") or ""
        raw_u = parent.get("text") or ""
        if bad_re.search(raw_a) or bad_re.search(raw_u) or refusal_re.search(raw_a):
            continue
        ut = clean_ws(raw_u)[:220]
        at = clean_ws(raw_a)
        if len(ut) < 6 or len(at) < 20 or len(at) > 900:
            continue
        clauses = split_sentences(at)
        if len(clauses) == 1 and clauses[0].endswith("?") and "?" in ut:
            continue
        prev = ""
        for ci, cl in enumerate(clauses[:4]):
            intent = INTENT_FOLLOWUP if ci > 0 else (INTENT_ANSWER if "?" in ut else INTENT_STATEMENT)
            try_add(lang, "oasst2", ut, prev[:180], cl, intent, 15, True)
            prev = cl
    by_id.clear()

# --- 3. FineWeb-Edu (EN) & FineWeb-2 (PT/ES/DE) (ODC-By 1.0) ---
for lang in LANGS:
    fw_path = tmp / f"fineweb_{lang}.jsonl"
    if not fw_path.is_file():
        continue
    with fw_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if len(train_records[lang]) >= target_per_lang:
                break
            try:
                txt = json.loads(line).get("text") or ""
            except json.JSONDecodeError:
                continue
            for para in txt.split("\n"):
                if len(train_records[lang]) >= target_per_lang:
                    break
                para = clean_ws(para)
                if len(para) < 50:
                    continue
                sents = split_sentences(para)
                for si in range(len(sents)):
                    if len(train_records[lang]) >= target_per_lang:
                        break
                    prev = sents[si - 1][:160] if si > 0 else ""
                    cl = sents[si]
                    try_add(lang, "fineweb", "", prev, cl, INTENT_STATEMENT, 2, False)

# --- 4. Tatoeba sentences (CC BY 2.0 FR) ---
for lang in LANGS:
    tpath = tmp / f"tatoeba_{lang}.tsv.bz2"
    if not tpath.is_file():
        continue
    prev = ""
    with bz2.open(tpath, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if len(train_records[lang]) >= target_per_lang:
                break
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            sent = clean_ws(parts[2])
            if not is_clean_clause(sent):
                continue
            # Use Tatoeba sentence directly with zero prev_clause leakage (or short topic hint)
            intent = INTENT_ANSWER if sent.endswith("?") else INTENT_STATEMENT
            try_add(lang, "tatoeba", "", "", sent, intent, 2, False)
            prev = sent

# --- Write outputs & report stats ---
total_train_clauses = 0
total_val_clauses = 0
total_est_tokens = 0

for lang in LANGS:
    # Reserve up to target_per_lang balanced across languages
    tr = train_records[lang][:target_per_lang]
    va = val_records[lang]
    tr_path = out_dir / f"{lang}.jsonl"
    va_path = out_dir / f"val_{lang}.jsonl"
    with tr_path.open("w", encoding="utf-8") as f:
        for r in tr:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with va_path.open("w", encoding="utf-8") as f:
        for r in va:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Conservative BPE token estimate (~1.35 tokens per whitespace word for multilingual BPE-16k)
    est_toks = int(sum(len(r["target_clause"].split()) for r in tr) * 1.35)
    total_train_clauses += len(tr)
    total_val_clauses += len(va)
    total_est_tokens += est_toks
    src_str = ", ".join(f"{k}={v}" for k, v in sorted(source_counts[lang].items()))
    print(
        f"childhood_m110/{lang}: train={len(tr)} val={len(va)} est_bpe_toks={est_toks:,} "
        f"dedup_dropped={dedup_dropped[lang]} eval_overlap=0 | {src_str}"
    )

print(
    f"TOTAL: train_clauses={total_train_clauses:,} val_clauses={total_val_clauses:,} "
    f"est_bpe_tokens={total_est_tokens:,} eval_overlap=0"
)
PY