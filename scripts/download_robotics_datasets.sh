#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROBOTICS_DIR="${ROOT_DIR}/data/cache/robotics"
LIBERO_DIR="${ROBOTICS_DIR}/libero"
TACTILE_DIR="${ROBOTICS_DIR}/lerobot_tactile"
MANIFEST_FILE="${ROBOTICS_DIR}/MANIFEST.json"

LIBERO_EPISODES="${LIBERO_EPISODES:-10}"
TACTILE_EPISODES="${TACTILE_EPISODES:-10}"

mkdir -p "${LIBERO_DIR}" "${TACTILE_DIR}"

if [[ -f "${MANIFEST_FILE}" && -s "${MANIFEST_FILE}" ]]; then
    echo "[skip] Robotics datasets already staged: ${MANIFEST_FILE}"
    exit 0
fi

python3 - "${ROBOTICS_DIR}" "${LIBERO_EPISODES}" "${TACTILE_EPISODES}" <<'PY'
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from PIL import Image

root = Path(sys.argv[1])
libero_target_eps = int(sys.argv[2])
tactile_target_eps = int(sys.argv[3])

libero_dir = root / "libero"
tactile_dir = root / "lerobot_tactile"
libero_dir.mkdir(parents=True, exist_ok=True)
tactile_dir.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "noema-m51-robotics-downloader/1.0"}


def fetch_bytes(url: str, retries: int = 7, timeout: int = 30) -> bytes:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 429:
                retry_after = e.headers.get("Retry-After")
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else 20.0 * (attempt + 1)
                wait_s = min(90.0, max(15.0, wait_s))
                print(f"  [rate-limit 429] sleeping {wait_s:.0f}s before retry {attempt + 1}/{retries}...")
                time.sleep(wait_s)
            else:
                time.sleep(min(15.0, 2.0 * (attempt + 1)))
        except Exception as e:
            last_err = e
            time.sleep(min(15.0, 2.0 * (attempt + 1)))
    raise RuntimeError(f"failed fetching {url}: {last_err}")


def fetch_json(url: str) -> dict:
    return json.loads(fetch_bytes(url).decode("utf-8"))


# 1. Fetch LIBERO language task instructions (40 real Franka Panda household manipulation tasks)
tasks_map = {}
tasks_url = "https://huggingface.co/datasets/physical-intelligence/libero/resolve/main/meta/tasks.jsonl"
tasks_raw = fetch_bytes(tasks_url).decode("utf-8")
for line in tasks_raw.splitlines():
    line = line.strip()
    if not line:
        continue
    obj = json.loads(line)
    tasks_map[int(obj["task_index"])] = str(obj["task"])
print(f"[ok] Loaded {len(tasks_map)} LIBERO task instructions")


def stage_libero() -> dict:
    existing_eps = sorted(libero_dir.glob("ep_*/episode.jsonl"))
    if len(existing_eps) >= libero_target_eps:
        print(f"[skip] LIBERO already has {len(existing_eps)} episodes")
        total_frames = sum(sum(1 for _ in p.open()) for p in existing_eps)
        return {"episodes": len(existing_eps), "frames": total_frames}

    # Stream pages from datasets-server.huggingface.co until we collect `libero_target_eps` complete episodes
    ep_rows = {}
    offset = 0
    page_len = 100
    max_offset = 12000
    while offset < max_offset:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=HuggingFaceVLA/libero&config=default&split=train&offset={offset}&length={page_len}"
        )
        data = fetch_json(url)
        rows = data.get("rows", [])
        if not rows:
            break
        max_ep_seen = -1
        for item in rows:
            r = item["row"]
            ep_idx = int(r["episode_index"])
            max_ep_seen = max(max_ep_seen, ep_idx)
            if ep_idx >= libero_target_eps:
                continue
            f_idx = int(r["frame_index"])
            if f_idx % 4 != 0:
                continue  # stride by 4 -> 2.5 Hz compact full trajectories (~400 RGB keyframes)
            ep_rows.setdefault(ep_idx, []).append(r)
        offset += page_len
        if max_ep_seen >= libero_target_eps and len(ep_rows) >= libero_target_eps:
            break
        time.sleep(0.8)

    total_frames = 0
    written_eps = 0
    for ep_idx in sorted(ep_rows.keys()):
        rows_list = sorted(ep_rows[ep_idx], key=lambda x: int(x["frame_index"]))
        if len(rows_list) < 6:
            continue
        ep_path = libero_dir / f"ep_{ep_idx:04d}"
        frames_dir = ep_path / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = ep_path / "episode.jsonl"
        records = []
        for out_i, r in enumerate(rows_list):
            img_rel = None
            img_info = r.get("observation.images.image")
            if isinstance(img_info, dict) and img_info.get("src"):
                png_name = f"f_{out_i:04d}.png"
                png_path = frames_dir / png_name
                if not png_path.is_file():
                    raw_img = fetch_bytes(img_info["src"])
                    im = Image.open(io.BytesIO(raw_img)).convert("RGB")
                    im = im.resize((128, 128), Image.BILINEAR)
                    im.save(png_path, format="PNG")
                    time.sleep(0.15)
                img_rel = f"frames/{png_name}"
            task_idx = int(r.get("task_index", 0))
            lang = tasks_map.get(task_idx, "manipulate object on table")
            records.append(
                {
                    "dataset": "libero",
                    "episode_index": ep_idx,
                    "frame_index": int(r["frame_index"]),
                    "timestamp": float(r.get("timestamp", out_i * 0.2)),
                    "language": lang,
                    "state": [float(v) for v in r.get("observation.state", [])],
                    "action": [float(v) for v in r.get("action", [])],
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
        written_eps += 1
        total_frames += len(records)
        if written_eps % 5 == 0 or written_eps == len(ep_rows):
            print(f"  [libero] staged {written_eps}/{len(ep_rows)} episodes ({total_frames} frames)")

    return {"episodes": written_eps, "frames": total_frames}


def stage_lerobot_tactile() -> dict:
    existing_eps = sorted(tactile_dir.glob("ep_*/episode.jsonl"))
    if len(existing_eps) >= tactile_target_eps:
        print(f"[skip] lerobot_tactile already has {len(existing_eps)} episodes")
        total_frames = sum(sum(1 for _ in p.open()) for p in existing_eps)
        return {"episodes": len(existing_eps), "frames": total_frames}

    # Jump across `tactile_target_eps` episode offsets (~1,250 frames apart, 200 rows each -> ~20 pages total)
    ep_rows = {}
    page_len = 100
    for k in range(tactile_target_eps):
        base_offset = k * 1250
        for p_off in (0, page_len):
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=WT-MM/lerobot_tactile&config=default&split=train&offset={base_offset + p_off}&length={page_len}"
            )
            data = fetch_json(url)
            rows = data.get("rows", [])
            if not rows:
                break
            for item in rows:
                r = item["row"]
                ep_idx = int(r["episode_index"])
                f_idx = int(r["frame_index"])
                if f_idx % 2 != 0:
                    continue
                ep_rows.setdefault(ep_idx, []).append(r)
            time.sleep(0.8)

    total_frames = 0
    written_eps = 0
    for ep_idx in sorted(ep_rows.keys()):
        rows_list = sorted(ep_rows[ep_idx], key=lambda x: int(x["frame_index"]))
        if len(rows_list) < 6:
            continue
        ep_path = tactile_dir / f"ep_{ep_idx:04d}"
        ep_path.mkdir(parents=True, exist_ok=True)
        jsonl_path = ep_path / "episode.jsonl"
        records = []
        for out_i, r in enumerate(rows_list):
            tac_raw = r.get("observation.tactile.primary")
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
                    "frame_index": int(r["frame_index"]),
                    "timestamp": float(r.get("timestamp", out_i * 0.2)),
                    "language": lang,
                    "state": [float(v) for v in r.get("observation.state", [])],
                    "action": [float(v) for v in r.get("action", [])],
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
        written_eps += 1
        total_frames += len(records)
        if written_eps % 5 == 0 or written_eps == len(ep_rows):
            print(f"  [lerobot_tactile] staged {written_eps}/{len(ep_rows)} episodes ({total_frames} frames)")

    return {"episodes": written_eps, "frames": total_frames}


libero_stats = stage_libero()
tactile_stats = stage_lerobot_tactile()

manifest = {
    "schema_version": 1,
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
manifest_path = root / "MANIFEST.json"
tmp_m = manifest_path.with_suffix(".json.part")
tmp_m.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
tmp_m.replace(manifest_path)
print(f"[ok] Wrote {manifest_path}")
PY
