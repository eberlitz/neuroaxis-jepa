#!/usr/bin/env python3
"""Scale permissive_vision from 54.5k -> ~140k-150k images on Colab CPU/network.

Strictly permissive licenses ONLY:
  - Existing /content/permissive_vision/manifest.jsonl (54,543: DOCCI CC-BY-4.0, OpenImages CC-BY-2.0, PD12M CC0/PDM)
  - + OpenImages v7 train (STRICTLY License == CC BY 2.0, joined with Localized Narratives CC BY 4.0)
  - + Spawning/PD12M (optional, STRICTLY per-row license in CC0 / Public Domain Mark)

Deduplicates ALL newly fetched images against:
  - existing image IDs/paths
  - ALL COCO val2017 dHash64 hashes (Hamming distance <= 2 rejected!)

Pre-letterboxes every new image to 256x256 JPEG (q=88) for ultra-fast DataLoader throughput.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
import os
from pathlib import Path
import random
import time
import urllib.request
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image


def load_coco_dhash_ints(eval_coco_dir: Path, cache_path: Optional[Path] = None) -> np.ndarray:
    """Returns uint64 array of dHash64 values for ALL 5,000 COCO val2017 images."""
    vals: List[int] = []
    if cache_path and cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            s = line.strip().split()
            if s:
                try:
                    vals.append(int(s[0], 16))
                except ValueError:
                    pass
    val_dir = eval_coco_dir / "val2017"
    if len(vals) < 4000 and val_dir.is_dir():
        print(f"[dhash] hashing all COCO val2017 images in {val_dir}...", flush=True)
        paths = sorted(val_dir.glob("*.jpg"))
        def _h(p: Path) -> int:
            try:
                with Image.open(p) as im:
                    return dhash64_int(im)
            except Exception:
                return 0
        with ThreadPoolExecutor(max_workers=16) as ex:
            vals = [v for v in ex.map(_h, paths, chunksize=64) if v != 0]
    arr = np.unique(np.asarray(vals, dtype=np.uint64))
    print(f"[dhash] loaded {arr.shape[0]} unique COCO val2017 dHash64 refs", flush=True)
    return arr


def dhash64_int(im: Image.Image) -> int:
    g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = (arr[:, 1:] > arr[:, :-1]).flatten()
    bits = 0
    for b in diff:
        bits = (bits << 1) | int(b)
    return bits


def is_near_coco(h: int, coco_arr: np.ndarray, max_hamming: int = 2) -> bool:
    if coco_arr.size == 0:
        return False
    x = np.bitwise_xor(coco_arr, np.uint64(h))
    # Fast vectorized popcount via uint8 view LUT
    bytes_v = x.view(np.uint8).reshape(-1, 8)
    dist = _POPCOUNT_LUT[bytes_v].sum(axis=1)
    return bool(np.any(dist <= max_hamming))


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def letterbox_256(im: Image.Image, size: int = 256) -> Image.Image:
    im = im.convert("RGB")
    w, h = im.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (size, size), (128, 128, 128))
    scale = min(size / w, size / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    rs = im.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (128, 128, 128))
    canvas.paste(rs, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def download_file(url: str, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size > 1024:
        print(f"[cache] {dst} already exists ({dst.stat().st_size/1024**2:.1f} MiB)", flush=True)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    print(f"[dl] {url} -> {dst}...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "neuroaxis-permissive-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:
        while True:
            buf = r.read(1 << 20)
            if not buf:
                break
            f.write(buf)
    os.replace(tmp, dst)
    print(f"[dl] done {dst} ({dst.stat().st_size/1024**2:.1f} MiB)", flush=True)


def fetch_openimages_extra(
    target_new: int,
    existing_ids: Set[str],
    out_img_dir: Path,
    cache_dir: Path,
    coco_hashes: np.ndarray,
    workers: int = 64,
    seed: int = 1462,
) -> List[Dict]:
    csv_path = cache_dir / "openimages_train.csv"
    cap_path = cache_dir / "openimages_captions.jsonl"
    download_file(
        "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
        csv_path,
    )
    download_file(
        "https://storage.googleapis.com/localized-narratives/annotations/open_images_train_v6_captions.jsonl",
        cap_path,
    )

    print("[oi] loading Localized Narratives captions...", flush=True)
    id_to_cap: Dict[str, str] = {}
    with cap_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            iid = str(obj.get("image_id", "")).strip()
            cap = " ".join(str(obj.get("caption", "")).strip().split())
            if iid and len(cap) >= 20 and iid not in existing_ids:
                id_to_cap[iid] = cap
    print(f"[oi] candidate narrated IDs (excluding existing): {len(id_to_cap):,}", flush=True)

    cands: List[Tuple[str, str, str]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            iid = row.get("ImageID", "").strip()
            if iid not in id_to_cap:
                continue
            lic = row.get("License", "").strip().lower()
            if "creativecommons.org/licenses/by/2.0" not in lic:
                continue
            url = (row.get("Thumbnail300KURL") or row.get("OriginalURL") or "").strip()
            if not url.startswith("http"):
                continue
            cands.append((iid, url, id_to_cap[iid]))

    rng = random.Random(seed)
    rng.shuffle(cands)
    print(f"[oi] CC-BY-2.0 narrated URL candidates: {len(cands):,} | target_new={target_new:,}", flush=True)
    out_img_dir.mkdir(parents=True, exist_ok=True)

    def _dl_one(item: Tuple[str, str, str]) -> Optional[Dict]:
        iid, url, cap = item
        dst = out_img_dir / f"{iid}.jpg"
        if dst.is_file() and dst.stat().st_size > 1000:
            return {"image": f"images/openimages_extra/{iid}.jpg", "captions": [cap], "source": "openimages_ccby2"}
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "neuroaxis-permissive-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=12) as r:
                raw = r.read()
            if len(raw) < 2048:
                return None
            with Image.open(io.BytesIO(raw)) as im:
                im = im.convert("RGB")
                if min(im.size) < 128:
                    return None
                dh = dhash64_int(im)
                if is_near_coco(dh, coco_hashes, max_hamming=2):
                    return None
                lb = letterbox_256(im, 256)
                lb.save(dst, format="JPEG", quality=88)
            return {"image": f"images/openimages_extra/{iid}.jpg", "captions": [cap], "source": "openimages_ccby2"}
        except Exception:
            return None

    kept: List[Dict] = []
    tried = 0
    t0 = time.time()
    # Oversample candidates by 1.35x in chunks to handle 404/deleted Flickr URLs cleanly
    chunk_sz = 2000
    for st in range(0, len(cands), chunk_sz):
        if len(kept) >= target_new:
            break
        batch = cands[st : st + chunk_sz]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_dl_one, it) for it in batch]
            for fut in as_completed(futs):
                tried += 1
                res = fut.result()
                if res is not None:
                    kept.append(res)
                    if len(kept) % 5000 == 0:
                        dt = max(1e-3, time.time() - t0)
                        print(f"[oi] kept={len(kept):,}/{target_new:,} (tried={tried:,}, {len(kept)/dt:.1f} img/s)", flush=True)
                    if len(kept) >= target_new:
                        break
    print(f"[oi] DONE kept={len(kept):,} (tried={tried:,}) in {time.time()-t0:.1f}s", flush=True)
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", type=Path, default=Path("/content/permissive_vision"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/permissive_vision_140k"))
    ap.add_argument("--eval-coco-dir", type=Path, default=Path("/content/m146_eval_vision/data/eval/coco2017"))
    ap.add_argument("--coco-dhash", type=Path, default=Path("/content/m146_eval_vision/data/cache/coco_val2017_dhash64_128.txt"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/pv_scale_cache"))
    ap.add_argument("--target-total", type=int, default=145000)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1462)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base_manifest = args.base_dir / "manifest.jsonl"
    merged_rows: List[Dict] = []
    existing_oi_ids: Set[str] = set()
    with base_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rel = row["image"]
            abs_p = args.base_dir / rel
            if not abs_p.is_file():
                continue
            if "openimages/" in rel:
                existing_oi_ids.add(Path(rel).stem)
            # Store absolute path OR symlinked images/ dir!
            merged_rows.append(row)
    print(f"[base] loaded {len(merged_rows):,} existing permissive items (existing OI={len(existing_oi_ids):,})", flush=True)

    # Symlink existing images dir into out_dir/images for zero-copy merge!
    out_images = args.out_dir / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    for sub in ("docci", "openimages", "pd12m"):
        src_sub = args.base_dir / "images" / sub
        dst_sub = out_images / sub
        if src_sub.is_dir() and not dst_sub.exists():
            os.symlink(src_sub, dst_sub)

    need_new = max(0, args.target_total - len(merged_rows))
    if need_new > 0:
        coco_hashes = load_coco_dhash_ints(args.eval_coco_dir, args.coco_dhash)
        extra_oi = fetch_openimages_extra(
            target_new=need_new,
            existing_ids=existing_oi_ids,
            out_img_dir=out_images / "openimages_extra",
            cache_dir=args.cache_dir,
            coco_hashes=coco_hashes,
            workers=args.workers,
            seed=args.seed,
        )
        merged_rows.extend(extra_oi)

    manifest_out = args.out_dir / "manifest.jsonl"
    with manifest_out.open("w", encoding="utf-8") as f:
        for r in merged_rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(f"[DONE] wrote {manifest_out} with {len(merged_rows):,} total permissive items in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
