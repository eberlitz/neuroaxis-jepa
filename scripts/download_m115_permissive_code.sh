#!/usr/bin/env bash
set -euo pipefail

# M115 (CODE-4) — Permissive Code Corpus Builder (~35M–50M est. BPE tokens)
# Strictly permissive license-filtered subset of bigcode/the-stack-smol-xl
# (MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Unlicense, CC0-1.0, 0BSD, Zlib).
# Zero GPL/AGPL/LGPL/GFDL/CC-BY-SA/CC-BY-NC/unclear licenses.
# Zero Rosetta Code GFDL-1.2.
# Strict eval dedup (normalized name + exact normalized body + 13-gram) against
# HumanEval/MultiPL-E + all 210 M85 tasks + all 35 M115 tasks.

OUT_DIR="${OUT_DIR:-data/train/permissive_code_m115}"
TMP_DIR="${TMP_DIR:-/tmp/m115_stack_dl}"
DEDUP_JSON="${DEDUP_JSON:-/tmp/m115_eval_dedup.json}"
TARGET_TOKENS_PER_LANG="${TARGET_TOKENS_PER_LANG:-6500000}"
VAL_DOCS_PER_LANG="${VAL_DOCS_PER_LANG:-200}"
MAX_DOCS_PER_LANG="${MAX_DOCS_PER_LANG:-65000}"
KEEP_RAW="${KEEP_RAW:-0}"

mkdir -p "$OUT_DIR" "$TMP_DIR"

if [[ ! -f "$DEDUP_JSON" ]]; then
  echo "Generating M85+M115 eval dedup index at $DEDUP_JSON ..."
  cargo run --release --offline -p neuroaxis-cli -- bench m115 --dump-dedup "$DEDUP_JSON"
fi

echo "=== [1/2] Downloading ungated bigcode/the-stack-smol-xl JSONL for 7 languages ==="
for lang in rust python go typescript javascript html css; do
  dst="$TMP_DIR/${lang}.json"
  if [[ -s "$dst" ]]; then
    echo "  [$lang] cached at $dst ($(du -h "$dst" | cut -f1))"
  else
    echo "  [$lang] downloading..."
    curl -sSL --fail --retry 3 --retry-delay 2 \
      "https://huggingface.co/datasets/bigcode/the-stack-smol-xl/resolve/main/data/${lang}/data.json" \
      -o "$dst"
    echo "  [$lang] saved $(du -h "$dst" | cut -f1)"
  fi
done

echo "=== [2/2] Strict permissive license filter, chunking, eval dedup & balanced split ==="
python3 - "$TMP_DIR" "$OUT_DIR" "$DEDUP_JSON" "$TARGET_TOKENS_PER_LANG" "$VAL_DOCS_PER_LANG" "$MAX_DOCS_PER_LANG" <<'PY'
import hashlib, json, pathlib, re, sys
from collections import Counter

tmp_dir = pathlib.Path(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])
dedup_path = pathlib.Path(sys.argv[3])
target_tok_per_lang = int(sys.argv[4])
val_cap = int(sys.argv[5])
max_docs_per_lang = int(sys.argv[6])

ALLOWED_LICENSES = {
    "mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause",
    "isc", "unlicense", "cc0-1.0", "0bsd", "zlib",
}
FORBIDDEN_SUBSTRINGS = (
    "gpl", "agpl", "lgpl", "gfdl", "nc", "-sa", "by-sa",
    "sspl", "bsl", "mpl", "epl", "cddl", "cpl", "proprietary",
    "commons-clause", "non-commercial",
)

def norm_name(s: str) -> str:
    return "".join(c.lower() for c in s if c.isalnum())

def norm_text(s: str) -> str:
    return "".join(c.lower() for c in s if not c.isspace())

def fnv1a_64(data: bytes) -> int:
    h = 0xcbf29ce484222325
    for b in data:
        h ^= b
        h = (h * 0x0100000001b3) & 0xffffffffffffffff
    return h

def collect_13grams(text: str) -> set[int]:
    toks = [t for t in re.split(r"[^A-Za-z0-9_]+", text.lower()) if t]
    if len(toks) < 13:
        return set()
    out = set()
    for i in range(len(toks) - 12):
        h = 0xcbf29ce484222325
        for j in range(13):
            if j > 0:
                h ^= 0x20
                h = (h * 0x0100000001b3) & 0xffffffffffffffff
            for b in toks[i + j].encode("utf-8"):
                h ^= b
                h = (h * 0x0100000001b3) & 0xffffffffffffffff
        out.add(h)
    return out

dedup_raw = json.loads(dedup_path.read_text(encoding="utf-8"))
blocked_names = set(dedup_raw["blocked_names"])
blocked_hashes = {fnv1a_64(norm_text(t).encode("utf-8")) for t in dedup_raw["blocked_texts"]}
blocked_13grams = set()
for t in dedup_raw["blocked_texts"]:
    blocked_13grams.update(collect_13grams(t))

print(f"Loaded dedup index: names={len(blocked_names)}, body_hashes={len(blocked_hashes)}, 13grams={len(blocked_13grams)}")

IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,31}\b")
STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "from", "return", "pub", "let", "mut",
    "const", "var", "def", "class", "function", "export", "import", "true", "false",
    "none", "null", "void", "self", "super", "async", "await", "match", "else", "elif",
    "while", "break", "continue", "struct", "enum", "impl", "trait", "where", "type",
    "interface", "func", "package", "main", "new", "try", "catch", "finally", "throw",
    "div", "span", "class", "style", "http", "https", "www", "com", "org", "html", "css",
    "int", "float", "str", "bool", "string", "number", "boolean", "i32", "i64", "u32",
    "u64", "f32", "f64", "usize", "isize", "auto", "solid", "color", "display", "width",
    "height", "margin", "padding", "flex", "grid", "block", "hidden", "relative", "absolute",
}

def license_ok(lics) -> tuple[bool, str]:
    if not lics or not isinstance(lics, list):
        return False, ""
    lowered = [str(x).strip().lower() for x in lics if str(x).strip()]
    if not lowered:
        return False, ""
    for l in lowered:
        if any(bad in l for bad in FORBIDDEN_SUBSTRINGS):
            return False, ""
    for l in lowered:
        if l in ALLOWED_LICENSES:
            return True, l
    return False, ""

def est_tokens(text: str) -> int:
    # Conservative code BPE estimate (~3.5 chars/token at 16k vocab)
    return max(1, (len(text) + 3) // 4)

def extract_symbols(code: str, limit: int = 12) -> list[str]:
    counts = Counter()
    for m in IDENT_RE.findall(code):
        ml = m.lower()
        if ml in STOP_WORDS or m.isupper():
            continue
        counts[m] += 1
    return [sym for sym, _ in counts.most_common(limit)]

def derive_goal(lang: str, code: str, repo_path: str) -> str:
    lines = [ln.strip() for ln in code.splitlines() if ln.strip()]
    comment = ""
    sig = ""
    for ln in lines[:6]:
        if not comment and (ln.startswith("//") or ln.startswith("#") or ln.startswith("/*") or ln.startswith("<!--")):
            cleaned = re.sub(r"^(//+|#+|/\*+|<!--+)\s*", "", ln)
            cleaned = re.sub(r"(\*+/|-->)\s*$", "", cleaned).strip()
            if 6 <= len(cleaned) <= 120:
                comment = cleaned
        if not sig and any(k in ln for k in ("fn ", "def ", "func ", "function ", "class ", "struct ", "<section", "<nav", "<header", "<article", "<footer", "<div", "{")):
            if len(ln) <= 120:
                sig = ln.rstrip("{").strip()
        if comment and sig:
            break
    if comment and sig:
        return f"{lang} {sig}: {comment}"[:160]
    if sig:
        return f"{lang} implement {sig}"[:160]
    if comment:
        return f"{lang} {comment}"[:160]
    stem = pathlib.PurePosixPath(repo_path or "module").name
    return f"{lang} code from {stem}"[:160]

def chunk_code(text: str) -> list[str]:
    lines = text.splitlines()
    chunks = []
    cur = []
    cur_len = 0
    for ln in lines:
        ln_len = len(ln) + 1
        if cur and cur_len + ln_len > 900:
            block = "\n".join(cur).strip()
            if 64 <= len(block) <= 1100:
                chunks.append(block)
            cur = []
            cur_len = 0
        if ln_len <= 180:
            cur.append(ln)
            cur_len += ln_len
        else:
            return []  # minified / long generated line
    if cur:
        block = "\n".join(cur).strip()
        if 64 <= len(block) <= 1100:
            chunks.append(block)
    return chunks

manifest = {
    "source": "bigcode/the-stack-smol-xl (ungated, permissive SPDX subset)",
    "allowed_licenses": sorted(ALLOWED_LICENSES),
    "zero_rosetta_gfdl": True,
    "eval_overlap": 0,
    "languages": {},
}
total_train_docs = 0
total_val_docs = 0
total_train_tokens = 0
total_dropped_dedup = 0
total_dropped_license = 0
total_dropped_quality = 0
license_counts = Counter()

for lang in ("rust", "python", "go", "typescript", "javascript", "html", "css"):
    src = tmp_dir / f"{lang}.json"
    train_path = out_dir / f"{lang}.jsonl"
    val_path = out_dir / f"val_{lang}.jsonl"
    train_docs = 0
    val_docs = 0
    train_toks = 0
    dropped_lic = 0
    dropped_qual = 0
    dropped_dedup = 0
    seen_hashes = set()

    with src.open("r", encoding="utf-8", errors="ignore") as fin, \
         train_path.open("w", encoding="utf-8") as ftr, \
         val_path.open("w", encoding="utf-8") as fva:
        for line in fin:
            if train_toks >= target_tok_per_lang and val_docs >= val_cap:
                break
            if train_docs >= max_docs_per_lang and val_docs >= val_cap:
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            ok, lic = license_ok(row.get("max_stars_repo_licenses"))
            if not ok:
                dropped_lic += 1
                continue
            content = row.get("content") or ""
            if len(content) < 64 or len(content) > 64000:
                dropped_qual += 1
                continue
            n_lines = max(1, content.count("\n") + 1)
            if (len(content) / n_lines) > 95:
                dropped_qual += 1
                continue
            alnum = sum(1 for c in content[:2000] if c.isalnum())
            if alnum / max(1, min(len(content), 2000)) < 0.25:
                dropped_qual += 1
                continue
            repo_path = str(row.get("max_stars_repo_path") or "")
            stem = norm_name(pathlib.PurePosixPath(repo_path).stem)
            if stem in blocked_names:
                dropped_dedup += 1
                continue
            chunks = chunk_code(content)
            if not chunks:
                dropped_qual += 1
                continue
            # Limit chunks per file to keep repo diversity high.
            for ch in chunks[:4]:
                if train_toks >= target_tok_per_lang and val_docs >= val_cap:
                    break
                ch_norm = norm_text(ch)
                ch_hash = fnv1a_64(ch_norm.encode("utf-8"))
                if ch_hash in seen_hashes:
                    continue
                if ch_hash in blocked_hashes:
                    dropped_dedup += 1
                    continue
                if blocked_13grams and (collect_13grams(ch) & blocked_13grams):
                    dropped_dedup += 1
                    continue
                # Also reject any identifier exact match against blocked M115/M85 task names.
                syms = extract_symbols(ch, 12)
                if any(norm_name(s) in blocked_names for s in syms[:3]):
                    dropped_dedup += 1
                    continue
                seen_hashes.add(ch_hash)
                license_counts[lic] += 1
                rec = {
                    "lang": lang,
                    "goal": derive_goal(lang, ch, repo_path),
                    "code": ch,
                    "symbols": syms,
                    "license": lic,
                }
                blob = json.dumps(rec, ensure_ascii=False) + "\n"
                h_bucket = int(hashlib.blake2b(ch_norm.encode("utf-8"), digest_size=4).hexdigest(), 16)
                if val_docs < val_cap and (h_bucket % 50 == 0):
                    fva.write(blob)
                    val_docs += 1
                elif train_toks < target_tok_per_lang and train_docs < max_docs_per_lang:
                    ftr.write(blob)
                    train_docs += 1
                    train_toks += est_tokens(ch)

    manifest["languages"][lang] = {
        "train_docs": train_docs,
        "val_docs": val_docs,
        "est_train_tokens": train_toks,
        "dropped_license": dropped_lic,
        "dropped_quality": dropped_qual,
        "dropped_dedup": dropped_dedup,
    }
    total_train_docs += train_docs
    total_val_docs += val_docs
    total_train_tokens += train_toks
    total_dropped_dedup += dropped_dedup
    total_dropped_license += dropped_lic
    total_dropped_quality += dropped_qual
    print(f"  [{lang:10s}] train={train_docs:6d} ({train_toks/1e6:5.2f}M tok) val={val_docs:3d} | drop lic={dropped_lic} qual={dropped_qual} dedup={dropped_dedup}")

manifest["total_train_docs"] = total_train_docs
manifest["total_val_docs"] = total_val_docs
manifest["total_est_train_tokens"] = total_train_tokens
manifest["total_dropped_license"] = total_dropped_license
manifest["total_dropped_quality"] = total_dropped_quality
manifest["total_dropped_dedup"] = total_dropped_dedup
manifest["license_counts"] = dict(license_counts)
(out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(f"TOTAL: train_docs={total_train_docs} val_docs={total_val_docs} est_tokens={total_train_tokens/1e6:.2f}M | licenses={dict(license_counts)}")
PY

cat > "$OUT_DIR/ATTRIBUTION.md" <<'MD'
# M115 Permissive Code Corpus Attribution

- **Source:** `bigcode/the-stack-smol-xl` (Hugging Face, ungated)
- **Languages:** `rust`, `python`, `go`, `typescript`, `javascript`, `html`, `css`
- **License Filter:** Strict SPDX allowlist (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Unlicense`, `CC0-1.0`, `0BSD`, `Zlib`). All `GPL`/`AGPL`/`LGPL`/`GFDL`/`CC-BY-SA`/`CC-BY-NC`/unclear repositories are excluded.
- **Rosetta Code (`GFDL-1.2`):** **EXCLUDED (0 rows).**
- **Evaluation Dedup:** Exact normalized name, exact normalized body FNV-1a hash, and normalized 13-gram overlap removed against HumanEval/MultiPL-E, all 210 `M85` tasks, and all 35 `M115` tasks.
MD

if [[ "$KEEP_RAW" != "1" ]]; then
  rm -rf "$TMP_DIR"
fi
echo "Done: $OUT_DIR/manifest.json"
