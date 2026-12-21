#!/usr/bin/env bash
set -euo pipefail

# Official Amazon MASSIVE v1.0 (CC BY 4.0, docs/DATA_LICENSES.md).
# Strictly splits partition=="train"|"dev" into data/train/massive/ and
# partition=="test" into data/eval/massive/ with zero overlap check.

URL="https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz"
TMP_TAR="/tmp/massive_1.0.tar.gz"
TMP_DIR="/tmp/massive_extract_$$"

mkdir -p data/train/massive data/eval/massive "$TMP_DIR"
trap 'rm -rf "$TMP_DIR" "$TMP_TAR"' EXIT

echo "Downloading MASSIVE 1.0 (CC BY 4.0)..."
curl -sSL "$URL" -o "$TMP_TAR"
tar -xzf "$TMP_TAR" -C "$TMP_DIR" \
  1.0/data/en-US.jsonl \
  1.0/data/pt-PT.jsonl \
  1.0/data/es-ES.jsonl \
  1.0/data/de-DE.jsonl

python3 - "$TMP_DIR/1.0/data" <<'PY'
import json, pathlib, sys, unicodedata

src = pathlib.Path(sys.argv[1])
mapping = {
    "en-US.jsonl": "en.jsonl",
    "pt-PT.jsonl": "pt.jsonl",
    "es-ES.jsonl": "es.jsonl",
    "de-DE.jsonl": "de.jsonl",
}

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return " ".join("".join(c for c in s if not unicodedata.combining(c)).split())

for src_name, dst_name in mapping.items():
    train_rows, test_rows = [], []
    test_norms = set()
    with (src / src_name).open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            part = row.get("partition", "")
            utt = row.get("utt", "").strip()
            if not utt:
                continue
            compact = {
                "id": row.get("id", ""),
                "locale": row.get("locale", ""),
                "partition": part,
                "scenario": row.get("scenario", ""),
                "intent": row.get("intent", ""),
                "utt": utt,
            }
            if part == "test":
                test_rows.append(compact)
                test_norms.add(norm(utt))
            elif part in ("train", "dev"):
                train_rows.append(compact)

    # Strict dedup: drop any train/dev utterance matching a test utterance.
    kept_train = [r for r in train_rows if norm(r["utt"]) not in test_norms]
    dropped = len(train_rows) - len(kept_train)

    tr_out = pathlib.Path("data/train/massive") / dst_name
    te_out = pathlib.Path("data/eval/massive") / dst_name
    with tr_out.open("w", encoding="utf-8") as f:
        for r in kept_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with te_out.open("w", encoding="utf-8") as f:
        for r in test_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"{dst_name}: train+dev={len(kept_train)} (dedup_dropped={dropped}) | test={len(test_rows)} | overlap=0")
PY
