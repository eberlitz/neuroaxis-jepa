#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROBOTICS_DIR="${ROOT_DIR}/data/cache/robotics"
LIBERO_DIR="${ROBOTICS_DIR}/libero"
TACTILE_DIR="${ROBOTICS_DIR}/lerobot_tactile"
MANIFEST_FILE="${ROBOTICS_DIR}/MANIFEST.json"

LIBERO_EPISODES="${LIBERO_EPISODES:-100}"
TACTILE_EPISODES="${TACTILE_EPISODES:-80}"

mkdir -p "${LIBERO_DIR}" "${TACTILE_DIR}"

if ! command -v uv >/dev/null 2>&1; then
    echo "error: 'uv' is required for direct Parquet staging (not found in PATH)." >&2
    exit 1
fi

uv run --with pyarrow --with pillow python3 - "${ROBOTICS_DIR}" "${LIBERO_EPISODES}" "${TACTILE_EPISODES}" <<'PY'
import io
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

root = Path(sys.argv[1])
libero_target_eps = int(sys.argv[2])
tactile_target_eps = int(sys.argv[3])

libero_dir = root / "libero"
tactile_dir = root / "lerobot_tactile"
manifest_path = root / "MANIFEST.json"
libero_dir.mkdir(parents=True, exist_ok=True)
tactile_dir.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "neuroaxis-m51f-robotics-downloader/2.0"}


def count_staged(ds_dir: Path) -> dict:
    eps = sorted(ds_dir.glob("ep_*/episode.jsonl"))
    total_frames = 0
    train_eps = 0
    eval_eps = 0
    tasks = set()
    for p in eps:
        ep_num = int(p.parent.name.split("_")[-1])
        if ep_num % 5 == 0:
            eval_eps += 1
        else:
            train_eps += 1
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                total_frames += 1
                if total_frames <= 1 or len(tasks) < 100:
                    try:
                        lang = json.loads(line).get("language")
                        if lang:
                            tasks.add(lang)
                    except Exception:
                        pass
    return {
        "episodes": len(eps),
        "train_episodes": train_eps,
        "eval_episodes": eval_eps,
        "frames": total_frames,
        "unique_tasks": len(tasks),
    }


# Intelligent manifest check: skip only when targets are already met
if manifest_path.is_file() and manifest_path.stat().st_size > 0:
    try:
        cur = json.loads(manifest_path.read_text(encoding="utf-8"))
        cur_lib = int(cur.get("datasets", {}).get("libero", {}).get("episodes", 0))
        cur_tac = int(cur.get("datasets", {}).get("lerobot_tactile", {}).get("episodes", 0))
        if cur_lib >= libero_target_eps and cur_tac >= tactile_target_eps:
            print(
                f"[skip] Robotics datasets already meet targets "
                f"(libero={cur_lib}>={libero_target_eps}, tactile={cur_tac}>={tactile_target_eps}): {manifest_path}"
            )
            sys.exit(0)
    except Exception:
        pass


def fetch_bytes(url: str, retries: int = 6, timeout: int = 60) -> bytes:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            last_err = e
            wait_s = min(60.0, 4.0 * (attempt + 1))
            print(f"  [http {e.code}] sleeping {wait_s:.0f}s before retry {attempt + 1}/{retries}...")
            time.sleep(wait_s)
        except Exception as e:
            last_err = e
            time.sleep(min(20.0, 2.0 * (attempt + 1)))
    raise RuntimeError(f"failed fetching {url}: {last_err}")


def download_to_file(url: str, dst: Path, retries: int = 6, timeout: int = 120) -> None:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp, dst.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            return
        except Exception as e:
            last_err = e
            if dst.exists():
                dst.unlink()
            time.sleep(min(25.0, 3.0 * (attempt + 1)))
    raise RuntimeError(f"failed downloading {url}: {last_err}")


def fetch_json(url: str):
    return json.loads(fetch_bytes(url).decode("utf-8"))


# 1. Fetch LIBERO language task instructions (40 real Franka Panda household manipulation tasks)
tasks_map = {}
tasks_url = "https://huggingface.co/datasets/physical-intelligence/libero/resolve/main/meta/tasks.jsonl"
for line in fetch_bytes(tasks_url).decode("utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    obj = json.loads(line)
    tasks_map[int(obj["task_index"])] = str(obj["task"])
print(f"[ok] Loaded {len(tasks_map)} LIBERO task instructions")

tmp_dl_dir = Path(tempfile.gettempdir()) / "neuroaxis_robotics_dl"
tmp_dl_dir.mkdir(parents=True, exist_ok=True)


def stage_libero() -> dict:
    cur_stats = count_staged(libero_dir)
    min_eval_eps = max(18, libero_target_eps // 6)
    if cur_stats["episodes"] >= libero_target_eps and cur_stats["eval_episodes"] >= min_eval_eps:
        print(f"[skip] LIBERO already has {cur_stats['episodes']} episodes ({cur_stats['eval_episodes']} eval)")
        return cur_stats

    tree = fetch_json("https://huggingface.co/api/datasets/HuggingFaceVLA/libero/tree/main/data/chunk-000")
    parquet_files = sorted(
        d["path"].split("/")[-1]
        for d in tree
        if d.get("path", "").endswith(".parquet")
    )
    total_shards = len(parquet_files)
    print(f"[libero] Found {total_shards} parquet shards; selecting evenly spaced shards for task diversity...")

    # Always include file-000 & file-001, then stride across all 377 shards for ~35-40 unique tasks
    n_shards = min(total_shards, max(36, int(libero_target_eps / 3.0) + 10))
    chosen_indices = [0, 1]
    for k in range(n_shards):
        idx = int(k * (total_shards - 1) / max(1, n_shards - 1))
        if idx not in chosen_indices:
            chosen_indices.append(idx)
    # Add extra fallback indices in case some boundary episodes are partial
    for idx in range(2, total_shards, 5):
        if idx not in chosen_indices:
            chosen_indices.append(idx)

    needed_cols = [
        "episode_index",
        "frame_index",
        "timestamp",
        "task_index",
        "observation.state",
        "action",
        "observation.images.image",
    ]

    staged_set = {int(p.parent.name.split("_")[-1]) for p in libero_dir.glob("ep_*/episode.jsonl")}
    staged_eval = sum(1 for e in staged_set if e % 5 == 0)

    for s_i, shard_idx in enumerate(chosen_indices):
        if len(staged_set) >= libero_target_eps and staged_eval >= min_eval_eps:
            break
        fname = parquet_files[shard_idx]
        url = f"https://huggingface.co/datasets/HuggingFaceVLA/libero/resolve/main/data/chunk-000/{fname}"
        tmp_pq = tmp_dl_dir / f"libero_{fname}"
        try:
            download_to_file(url, tmp_pq)
            tbl = pq.read_table(tmp_pq, columns=needed_cols)
        finally:
            if tmp_pq.exists():
                tmp_pq.unlink()

        col_ep = tbl["episode_index"].to_pylist()
        col_fi = tbl["frame_index"].to_pylist()
        col_ts = tbl["timestamp"].to_pylist()
        col_tk = tbl["task_index"].to_pylist()
        col_st = tbl["observation.state"].to_pylist()
        col_ac = tbl["action"].to_pylist()
        col_im = tbl["observation.images.image"].to_pylist()

        # Group by episode_index
        by_ep = {}
        ep_min_fi = {}
        for i in range(len(col_ep)):
            ep_idx = int(col_ep[i])
            if ep_idx in staged_set:
                continue
            fi = int(col_fi[i])
            if ep_idx not in ep_min_fi or fi < ep_min_fi[ep_idx]:
                ep_min_fi[ep_idx] = fi
            if fi % 4 != 0:
                continue
            by_ep.setdefault(ep_idx, []).append(i)

        newly_written = 0
        for ep_idx in sorted(by_ep.keys()):
            if len(staged_set) >= libero_target_eps and staged_eval >= min_eval_eps:
                break
            row_idxs = by_ep[ep_idx]
            if ep_min_fi.get(ep_idx, 999) > 4 or len(row_idxs) < 12:
                continue
            row_idxs.sort(key=lambda r_i: int(col_fi[r_i]))

            ep_path = libero_dir / f"ep_{ep_idx:04d}"
            frames_dir = ep_path / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            jsonl_path = ep_path / "episode.jsonl"

            records = []
            for out_i, r_i in enumerate(row_idxs):
                img_val = col_im[r_i]
                img_bytes = None
                if isinstance(img_val, dict):
                    img_bytes = img_val.get("bytes")
                elif isinstance(img_val, (bytes, bytearray)):
                    img_bytes = bytes(img_val)

                img_rel = None
                if img_bytes:
                    png_name = f"f_{out_i:04d}.png"
                    png_path = frames_dir / png_name
                    if not png_path.is_file():
                        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                        im = im.resize((128, 128), Image.BILINEAR)
                        im.save(png_path, format="PNG")
                    img_rel = f"frames/{png_name}"

                task_idx = int(col_tk[r_i]) if col_tk[r_i] is not None else 0
                lang = tasks_map.get(task_idx, "manipulate object on table")
                st_vec = col_st[r_i] or []
                ac_vec = col_ac[r_i] or []
                records.append(
                    {
                        "dataset": "libero",
                        "episode_index": ep_idx,
                        "frame_index": int(col_fi[r_i]),
                        "timestamp": float(col_ts[r_i]) if col_ts[r_i] is not None else out_i * 0.4,
                        "language": lang,
                        "state": [float(v) for v in st_vec],
                        "action": [float(v) for v in ac_vec],
                        "tactile": None,
                        "tactile_rows": 0,
                        "tactile_cols": 0,
                        "image_path": img_rel,
                        "audio_path": None,
                    }
                )

            tmp_jsonl = jsonl_path.with_suffix(".jsonl.part")
            with tmp_jsonl.open("w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec) + "\n")
            tmp_jsonl.replace(jsonl_path)
            staged_set.add(ep_idx)
            if ep_idx % 5 == 0:
                staged_eval += 1
            newly_written += 1

        print(
            f"  [libero] shard {s_i + 1} ({fname}): +{newly_written} eps "
            f"-> total={len(staged_set)}/{libero_target_eps} (eval={staged_eval})"
        )

    return count_staged(libero_dir)


def stage_lerobot_tactile() -> dict:
    cur_stats = count_staged(tactile_dir)
    if cur_stats["episodes"] >= tactile_target_eps:
        print(f"[skip] lerobot_tactile already has {cur_stats['episodes']} episodes")
        return cur_stats

    tree = fetch_json("https://huggingface.co/api/datasets/WT-MM/lerobot_tactile/tree/main/data/chunk-000")
    parquet_files = sorted(
        d["path"].split("/")[-1]
        for d in tree
        if d.get("path", "").endswith(".parquet")
    )
    print(f"[lerobot_tactile] Downloading all {len(parquet_files)} compact parquet shards (~12 MB total)...")

    needed_cols = [
        "episode_index",
        "frame_index",
        "timestamp",
        "observation.state",
        "action",
        "observation.tactile.primary",
    ]
    staged_set = {int(p.parent.name.split("_")[-1]) for p in tactile_dir.glob("ep_*/episode.jsonl")}
    ep_records = {}

    for fname in parquet_files:
        url = f"https://huggingface.co/datasets/WT-MM/lerobot_tactile/resolve/main/data/chunk-000/{fname}"
        tmp_pq = tmp_dl_dir / f"tactile_{fname}"
        try:
            download_to_file(url, tmp_pq)
            tbl = pq.read_table(tmp_pq, columns=needed_cols)
        finally:
            if tmp_pq.exists():
                tmp_pq.unlink()

        col_ep = tbl["episode_index"].to_pylist()
        col_fi = tbl["frame_index"].to_pylist()
        col_ts = tbl["timestamp"].to_pylist()
        col_st = tbl["observation.state"].to_pylist()
        col_ac = tbl["action"].to_pylist()
        col_tc = tbl["observation.tactile.primary"].to_pylist()

        for i in range(len(col_ep)):
            ep_idx = int(col_ep[i])
            if ep_idx in staged_set:
                continue
            fi = int(col_fi[i])
            if fi % 4 != 0:
                continue
            bucket = ep_records.setdefault(ep_idx, [])
            if len(bucket) >= 120:
                continue
            bucket.append((fi, col_ts[i], col_st[i], col_ac[i], col_tc[i]))

    written = 0
    for ep_idx in sorted(ep_records.keys()):
        if len(staged_set) >= max(tactile_target_eps, 86):
            break
        rows_list = sorted(ep_records[ep_idx], key=lambda x: x[0])
        if len(rows_list) < 6:
            continue
        ep_path = tactile_dir / f"ep_{ep_idx:04d}"
        ep_path.mkdir(parents=True, exist_ok=True)
        jsonl_path = ep_path / "episode.jsonl"
        records = []
        for out_i, (fi, ts, st_vec, ac_vec, tac_raw) in enumerate(rows_list):
            tac_flat = []
            t_rows = 0
            t_cols = 0
            if isinstance(tac_raw, list) and tac_raw:
                if isinstance(tac_raw[0], list):
                    t_rows = len(tac_raw)
                    t_cols = len(tac_raw[0])
                    for row_vals in tac_raw:
                        tac_flat.extend(float(v) for v in row_vals)
                else:
                    t_rows = 1
                    t_cols = len(tac_raw)
                    tac_flat = [float(v) for v in tac_raw]
            peak_force = max(tac_flat) if tac_flat else 0.0
            if peak_force > 5.0:
                lang = "firm tactile grasp holding object with pressure"
            elif peak_force > 0.2:
                lang = "light tactile contact touching object surface"
            else:
                lang = "move robotic gripper arm in free space"
            records.append(
                {
                    "dataset": "lerobot_tactile",
                    "episode_index": ep_idx,
                    "frame_index": fi,
                    "timestamp": float(ts) if ts is not None else out_i * 0.133,
                    "language": lang,
                    "state": [float(v) for v in (st_vec or [])],
                    "action": [float(v) for v in (ac_vec or [])],
                    "tactile": tac_flat if tac_flat else None,
                    "tactile_rows": t_rows,
                    "tactile_cols": t_cols,
                    "image_path": None,
                    "audio_path": None,
                }
            )
        tmp_jsonl = jsonl_path.with_suffix(".jsonl.part")
        with tmp_jsonl.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec) + "\n")
        tmp_jsonl.replace(jsonl_path)
        staged_set.add(ep_idx)
        written += 1

    print(f"  [lerobot_tactile] newly staged {written} eps -> total={len(staged_set)}")
    return count_staged(tactile_dir)


libero_stats = stage_libero()
tactile_stats = stage_lerobot_tactile()

manifest = {
    "schema_version": 2,
    "split_rule": "eval iff episode_index % 5 == 0 (strictly disjoint 80/20 train/eval)",
    "datasets": {
        "libero": {
            "source": "HuggingFaceVLA/libero + physical-intelligence/libero",
            **libero_stats,
        },
        "lerobot_tactile": {
            "source": "WT-MM/lerobot_tactile",
            **tactile_stats,
        },
    },
}
tmp_m = manifest_path.with_suffix(".json.part")
tmp_m.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
tmp_m.replace(manifest_path)
print(f"[ok] Wrote {manifest_path}")
PY
