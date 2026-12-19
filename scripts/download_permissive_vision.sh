#!/usr/bin/env bash
# Materializes the permissive-only vision corpus (`D-067`, `M76b`) under
# `<data_root>/train/permissive_vision/`:
#   - PD12M slice: ONLY photo-like sources (iNaturalist, Wikimedia Commons); public domain / CC0;
#     machine-generated captions
#   - Open Images: CC BY 2.0 Flickr images (annotations CC BY 4.0) + Localized Narratives captions
#     (CC BY 4.0); de-duplicated against COCO val at load time
#   - DOCCI `train` split ONLY (CC BY 4.0; test/qual splits never used), ~9.6k images
# Stage 1 (breadth) trains on PD12M + Open Images; DOCCI feeds Stage 2 co-alignment (`train.rs`).
# Images are down-scaled to a 256 px short side (training uses 128x128), so disk stays small.
#
# Output: images/<source>/*.jpg + manifest.jsonl ({"image","captions","source"}) + ATTRIBUTION.json
#
# Usage:
#   bash scripts/download_permissive_vision.sh [--data-root data] [--pd-shards 8] \
#        [--pd-per-shard 3000] [--oi-images 25000] [--skip-docci] [--skip-pd] [--skip-oi]
set -euo pipefail

DATA_ROOT="data"
PD_SHARDS=8
PD_PER_SHARD=3000
OI_IMAGES=25000
SKIP_DOCCI=0
SKIP_PD=0
SKIP_OI=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --pd-shards) PD_SHARDS="$2"; shift 2 ;;
    --pd-per-shard) PD_PER_SHARD="$2"; shift 2 ;;
    --oi-images) OI_IMAGES="$2"; shift 2 ;;
    --skip-docci) SKIP_DOCCI=1; shift ;;
    --skip-pd) SKIP_PD=1; shift ;;
    --skip-oi) SKIP_OI=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

OUT="${DATA_ROOT}/train/permissive_vision"
DL="${DATA_ROOT}/cache/permissive_vision_dl"
mkdir -p "${OUT}/images/docci" "${OUT}/images/pd12m" "${OUT}/images/openimages" "${DL}"

if [[ "${SKIP_DOCCI}" == "0" ]]; then
  echo "== DOCCI (CC BY 4.0, train split only) =="
  [[ -s "${DL}/docci_descriptions.jsonlines" ]] || curl -fL -o "${DL}/docci_descriptions.jsonlines" \
    https://storage.googleapis.com/docci/data/docci_descriptions.jsonlines
  if [[ ! -f "${DL}/docci_images.tar.gz.done" ]]; then
    curl -fL -C - -o "${DL}/docci_images.tar.gz" \
      https://storage.googleapis.com/docci/data/docci_images.tar.gz
    touch "${DL}/docci_images.tar.gz.done"
  fi
fi

if [[ "${SKIP_OI}" == "0" ]]; then
  echo "== Open Images metadata + Localized Narratives captions =="
  [[ -s "${DL}/open_images_train_v6_captions.jsonl" ]] || curl -fL -o "${DL}/open_images_train_v6_captions.jsonl" \
    https://storage.googleapis.com/localized-narratives/annotations/open_images_train_v6_captions.jsonl
  [[ -s "${DL}/train-images-boxable-with-rotation.csv" ]] || curl -fL -o "${DL}/train-images-boxable-with-rotation.csv" \
    https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv
fi

PD_META_DIR="${DL}/pd12m_meta"
mkdir -p "${PD_META_DIR}"
if [[ "${SKIP_PD}" == "0" ]]; then
  echo "== PD12M metadata shards (${PD_SHARDS}) =="
  for ((i = 0; i < PD_SHARDS; i++)); do
    shard=$(printf "pd12m.%03d.parquet" $((i * 15)))   # spread across the 125 shards
    [[ -f "${PD_META_DIR}/${shard}" ]] && continue
    curl -fL -o "${PD_META_DIR}/${shard}.part" \
      "https://huggingface.co/datasets/Spawning/PD12M/resolve/main/metadata/${shard}"
    mv "${PD_META_DIR}/${shard}.part" "${PD_META_DIR}/${shard}"
  done
fi

uv run --with pyarrow --with pillow python3 - \
  "${OUT}" "${DL}" "${SKIP_DOCCI}" "${SKIP_PD}" "${PD_PER_SHARD}" "${SKIP_OI}" "${OI_IMAGES}" <<'PY'
import csv, json, random, re, sys, tarfile, collections
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

import pyarrow.parquet as pq
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
out = Path(sys.argv[1]); dl = Path(sys.argv[2])
skip_docci = sys.argv[3] == "1"; skip_pd = sys.argv[4] == "1"
pd_per_shard = int(sys.argv[5])
skip_oi = sys.argv[6] == "1"; oi_images = int(sys.argv[7])
PD_SOURCES = {"iNaturalist", "Wikimedia Commons"}   # photo-like only; no archive scans/paintings
SHORT = 256
UA = {"User-Agent": "neuroaxis-permissive-vision/1.0"}
csv.field_size_limit(1 << 24)

def save_resized(img: Image.Image, dest: Path) -> bool:
    img = img.convert("RGB")
    w, h = img.size
    if min(w, h) < 128:
        return False
    s = SHORT / min(w, h)
    if s < 1.0:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, "JPEG", quality=90)
    return True

def sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 12]

def fetch_all(cands, dest_dir, rel_dir, rows_out, label):
    """cands: list of (id, url, captions). Resumable: existing files are reused."""
    def fetch(c):
        cid, url, caps = c
        dest = dest_dir / (cid + ".jpg")
        if dest.is_file():
            return c, True
        try:
            data = urlopen(Request(url, headers=UA), timeout=30).read()
            return c, save_resized(Image.open(BytesIO(data)), dest)
        except Exception:
            return c, False
    ok = 0
    with ThreadPoolExecutor(max_workers=24) as ex:
        for i, (c, good) in enumerate(ex.map(fetch, cands)):
            if good:
                ok += 1
                rows_out.append({"image": f"{rel_dir}/{c[0]}.jpg", "captions": c[2], "source": label})
            if (i + 1) % 2000 == 0:
                print(f"  {label} fetched {i + 1}/{len(cands)} (ok={ok})", flush=True)
    print(f"{label} images ok: {ok}/{len(cands)}")

# ---------------------------------------------------------------- DOCCI (stage 2)
docci_rows = []
if not skip_docci:
    desc = {}
    for line in (dl / "docci_descriptions.jsonlines").read_text().splitlines():
        r = json.loads(line)
        if r.get("split") == "train":          # train ONLY; test/qual never used
            desc[r["image_file"]] = r["description"]
    print(f"DOCCI train descriptions: {len(desc)}")
    done_marker = out / "images" / "docci" / ".done"
    if not done_marker.exists():
        n = 0
        with tarfile.open(dl / "docci_images.tar.gz", "r|gz") as tf:
            for m in tf:
                name = Path(m.name).name
                if not m.isfile() or name not in desc:
                    continue
                f = tf.extractfile(m)
                if f is None:
                    continue
                try:
                    if save_resized(Image.open(BytesIO(f.read())), out / "images" / "docci" / name):
                        n += 1
                except Exception:
                    pass
        done_marker.write_text(str(n))
        print(f"DOCCI images written: {n}")
    for name, d in sorted(desc.items()):
        if not (out / "images" / "docci" / name).is_file():
            continue
        s = sentences(d)
        if not s:
            continue
        caps = [s[0]]
        if len(s) > 1:
            caps.append(" ".join(s[:2]))
        docci_rows.append({"image": f"images/docci/{name}", "captions": caps, "source": "docci"})

# ---------------------------------------------------------------- PD12M (stage 1)
pd_rows = []
src_count = collections.Counter()
if not skip_pd:
    cand = []
    for shard in sorted((dl / "pd12m_meta").glob("*.parquet")):
        taken = 0
        for r in pq.read_table(shard).to_pylist():
            if taken >= pd_per_shard:
                break
            if r.get("source") not in PD_SOURCES:
                continue
            if "publicdomain" not in (r.get("license") or "").lower():   # CC0 / PDM only
                continue
            if r["width"] < 384 or r["height"] < 384 or r.get("mime_type") not in ("image/jpeg", "image/png"):
                continue
            cap = (r.get("caption") or "").strip()
            if len(cap) < 40:
                continue
            src_count[r["source"]] += 1
            cand.append((r["id"], r["url"], [cap])); taken += 1
    print(f"PD12M candidates: {len(cand)} {dict(src_count)}")
    fetch_all(cand, out / "images" / "pd12m", "images/pd12m", pd_rows, "pd12m")

# ---------------------------------------------------------------- Open Images + LN (stage 1)
oi_rows = []
if not skip_oi:
    caps_by_id = collections.defaultdict(list)
    for line in (dl / "open_images_train_v6_captions.jsonl").read_text().splitlines():
        r = json.loads(line)
        s = sentences(r["caption"])
        if s:
            caps_by_id[r["image_id"]].append(" ".join(s[:2]))
    cand = []
    with open(dl / "train-images-boxable-with-rotation.csv", newline="") as f:
        for row in csv.DictReader(f):
            iid = row["ImageID"]
            if iid not in caps_by_id:
                continue
            if row["License"] != "https://creativecommons.org/licenses/by/2.0/":
                continue
            url = row["Thumbnail300KURL"] or row["OriginalURL"]
            cand.append((iid, url, caps_by_id[iid][:2]))
    random.Random(7).shuffle(cand)
    cand = cand[:oi_images]
    print(f"Open Images CC BY 2.0 with Localized Narratives: selected {len(cand)}")
    fetch_all(cand, out / "images" / "openimages", "images/openimages", oi_rows, "openimages")

# Interleave stage-1 sources so any prefix and the tail hold-out are mixed; DOCCI (stage 2) last.
stage1 = []
a, b = list(pd_rows), list(oi_rows)
while a or b:
    if a: stage1.append(a.pop())
    if b: stage1.append(b.pop())
rows = stage1 + docci_rows

(out / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
(out / "ATTRIBUTION.json").write_text(json.dumps({
    "docci": {"license": "CC BY 4.0", "split": "train only", "url": "https://google.github.io/docci/",
              "images": len(docci_rows), "stage": 2},
    "pd12m": {"license": "CC0 / Public Domain Mark (per-image `license` field); captions machine-generated",
              "url": "https://huggingface.co/datasets/Spawning/PD12M", "images": len(pd_rows),
              "sources": sorted(PD_SOURCES), "stage": 1},
    "openimages": {"license": "images CC BY 2.0 (Flickr, author attribution in the Open Images CSV); annotations CC BY 4.0",
                   "captions": "Localized Narratives, CC BY 4.0 (Pont-Tuset et al., ECCV 2020)",
                   "url": "https://storage.googleapis.com/openimages/web/factsfigures_v7.html",
                   "images": len(oi_rows), "stage": 1},
}, indent=2))
print(f"manifest rows: {len(rows)} (stage1: pd12m={len(pd_rows)}, openimages={len(oi_rows)}; stage2: docci={len(docci_rows)})")
PY
echo "Done: ${OUT}/manifest.jsonl"
