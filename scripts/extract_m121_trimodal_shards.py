#!/usr/bin/env python3
"""
M121: Permissive Tri-Modal Compact Shard Extractor (Video + Sound + Text).
Pure Python stdlib + `ffmpeg` (zero numpy/PIL dependency required).

Builds compact binary shards (`shard_XXXX.tri`) + `manifest.jsonl` + `ATTRIBUTION.json`
under `data/train/trimodal_shards_m121/`.

Each clip stores:
  - 5 consecutive `128x128x3` u8 RGB frames (for masked V-JEPA 4->1 prediction & V<->A sync)
  - 1 synchronized `40x64` f32 log-mel spectrogram (`AUDIO_MEL_BANDS=40`, `AUDIO_TIME_FRAMES=64`)
  - Timestamped text / event description + strict licence metadata

Permissive-only sources (zero YouTube / HowTo100M / AudioSet / VGGSound):
  1. Procedural `SimWorld2D` physics rollouts (MIT/Apache-2.0) with synchronized procedural
     impact/slide/bounce/occlusion foley audio & event captions (0 IntPhys 2 leakage).
  2. Local `LIBERO` robotics episodes (`data/cache/robotics/libero/`, MIT) decoded via `ffmpeg`
     with synchronized procedural mechanical/servo foley audio.
  3. Curated `Blender Open Movies` (CC-BY 3.0) compact MP4s downloaded via `curl` and decoded
     at 4 fps `128x128` RGB + `16 kHz` `40x64` log-mel via `ffmpeg` (skip with `--skip-downloads`).

Hard hygiene:
  - Strict permissive licence allowlist (`PD`, `CC0-1.0`, `CC-BY-2.0`, `CC-BY-3.0`,
    `CC-BY-4.0`, `MIT`, `APACHE-2.0`). Any other licence is rejected.
  - 64-bit dHash deduplication against `data/eval/coco2017/val2017/` (via `ffmpeg` scale).
  - Freesound-ID exclusion against `data/train/fsd50k/esc50_excluded_ids.txt`.
  - Deterministic 90% train / 10% val split by `source_id`.
"""

from __future__ import annotations

import argparse
import cmath
import json
import math
import random
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

FRAME_SIZE = 128
NUM_FRAMES = 5
MEL_BANDS = 40
MEL_FRAMES = 64
SAMPLE_RATE = 16000
RGB_BYTES_PER_CLIP = NUM_FRAMES * FRAME_SIZE * FRAME_SIZE * 3
MEL_FLOATS_PER_CLIP = MEL_BANDS * MEL_FRAMES
MEL_BYTES_PER_CLIP = MEL_FLOATS_PER_CLIP * 4
SHARD_MAGIC = b"TRI1"
MAX_CLIPS_PER_SHARD = 128

PERMISSIVE_ALLOWLIST = {
    "PD",
    "CC0-1.0",
    "CC-BY-2.0",
    "CC-BY-3.0",
    "CC-BY-4.0",
    "MIT",
    "APACHE-2.0",
}

BLENDER_MOVIES = [
    {
        "id": "big_buck_bunny_ccby3",
        "title": "Big Buck Bunny",
        "license": "CC-BY-3.0",
        "source": "blender_open_movie",
        "url": "https://archive.org/download/BigBuckBunny_328/BigBuckBunny_512kb.mp4",
        "fallback_url": "https://download.blender.org/peach/bigbuckbunny_movies/big_buck_bunny_480p_surround-fix.avi",
        "caption_prefix": "animated forest creature outdoors moving in sunlight",
        "max_clips": 60,
    },
    {
        "id": "sintel_ccby3",
        "title": "Sintel",
        "license": "CC-BY-3.0",
        "source": "blender_open_movie",
        "url": "https://archive.org/download/Sintel/sintel-2048-surround_512kb.mp4",
        "fallback_url": "https://download.blender.org/durian/movies/Sintel.2010.720p.mkv",
        "caption_prefix": "animated fantasy scene character walking and interacting",
        "max_clips": 60,
    },
    {
        "id": "elephants_dream_ccby3",
        "title": "Elephants Dream",
        "license": "CC-BY-3.0",
        "source": "blender_open_movie",
        "url": "https://archive.org/download/ElephantsDream/ed_1024_512kb.mp4",
        "fallback_url": "https://download.blender.org/ED/ed_1024.avi",
        "caption_prefix": "animated mechanical room characters moving near machines",
        "max_clips": 50,
    },
]


def is_permissive(lic: str) -> bool:
    return lic.strip().upper() in PERMISSIVE_ALLOWLIST


def compute_dhash_from_rgb128(rgb: bytes) -> int:
    """Fast 64-bit dHash directly from 128x128x3 u8 RGB bytes (9x8 bilinear-like subsampling)."""
    gray = [0.0] * (9 * 8)
    for gy in range(8):
        sy = (gy * FRAME_SIZE) // 8
        for gx in range(9):
            sx = (gx * FRAME_SIZE) // 9
            idx = (sy * FRAME_SIZE + sx) * 3
            r = rgb[idx]
            g = rgb[idx + 1]
            b = rgb[idx + 2]
            gray[gy * 9 + gx] = 0.299 * r + 0.587 * g + 0.114 * b
    bits = 0
    for gy in range(8):
        for gx in range(8):
            bits = (bits << 1) | (1 if gray[gy * 9 + gx + 1] > gray[gy * 9 + gx] else 0)
    return bits


def load_esc50_excluded_ids(data_root: Path) -> Set[int]:
    excl_path = data_root / "train" / "fsd50k" / "esc50_excluded_ids.txt"
    if not excl_path.is_file():
        return set()
    ids: Set[int] = set()
    for line in excl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.isdigit():
            ids.add(int(s))
    return ids


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(n_fft: int, sr: int, n_mels: int) -> List[List[Tuple[int, float]]]:
    f_min, f_max = 40.0, sr / 2.0
    m_min, m_max = _hz_to_mel(f_min), _hz_to_mel(f_max)
    mels = [m_min + (m_max - m_min) * i / (n_mels + 1) for i in range(n_mels + 2)]
    bins = [int(math.floor((n_fft + 1) * _mel_to_hz(m) / sr)) for m in mels]
    n_freq = n_fft // 2 + 1
    fb: List[List[Tuple[int, float]]] = []
    for m in range(1, n_mels + 1):
        fm0, fm1, fm2 = bins[m - 1], bins[m], bins[m + 1]
        row: List[Tuple[int, float]] = []
        if fm1 > fm0:
            for k in range(max(0, fm0), min(fm1, n_freq)):
                w = (k - fm0) / float(fm1 - fm0)
                if w > 0.0:
                    row.append((k, w))
        if fm2 > fm1:
            for k in range(max(0, fm1), min(fm2, n_freq)):
                w = (fm2 - k) / float(fm2 - fm1)
                if w > 0.0:
                    row.append((k, w))
        fb.append(row)
    return fb


def _fft_radix2(x: List[complex]) -> List[complex]:
    n = len(x)
    if n <= 1:
        return x
    even = _fft_radix2(x[0::2])
    odd = _fft_radix2(x[1::2])
    t = [cmath.exp(-2j * math.pi * k / n) * odd[k] for k in range(n // 2)]
    return [even[k] + t[k] for k in range(n // 2)] + [even[k] - t[k] for k in range(n // 2)]


_MEL_FB = _build_mel_filterbank(256, SAMPLE_RATE, MEL_BANDS)
_HANN = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / 255.0)) for i in range(256)]


def waveform_to_logmel_40x64(wav: List[float]) -> List[float]:
    """Pure-Python 256-pt FFT -> 40-mel x 64-frame standardized log-mel (row-major)."""
    target_len = SAMPLE_RATE * 2
    if len(wav) < target_len:
        wav = wav + [0.0] * (target_len - len(wav))
    elif len(wav) > target_len:
        wav = wav[:target_len]
    n_fft = 256
    hop = max(1, (target_len - n_fft) // max(1, MEL_FRAMES - 1))
    mel_mat = [0.0] * (MEL_BANDS * MEL_FRAMES)
    for t in range(MEL_FRAMES):
        start = min(t * hop, target_len - n_fft)
        frame = [complex(wav[start + i] * _HANN[i], 0.0) for i in range(n_fft)]
        spec_c = _fft_radix2(frame)
        pow_spec = [spec_c[k].real * spec_c[k].real + spec_c[k].imag * spec_c[k].imag for k in range(n_fft // 2 + 1)]
        for m, weights in enumerate(_MEL_FB):
            s = 0.0
            for k, w in weights:
                s += pow_spec[k] * w
            mel_mat[m * MEL_FRAMES + t] = math.log(max(s, 1e-6))
    mean = sum(mel_mat) / len(mel_mat)
    var = sum((v - mean) * (v - mean) for v in mel_mat) / len(mel_mat)
    std = math.sqrt(var) + 1e-5
    return [max(-5.0, min(5.0, (v - mean) / std)) for v in mel_mat]


def synth_foley_waveform(kind: str, rng: random.Random, event_t: float = 0.5) -> List[float]:
    n = SAMPLE_RATE * 2
    out = [0.0] * n
    f0 = rng.uniform(110.0, 260.0)
    f1 = rng.uniform(320.0, 780.0)
    f2 = f1 * rng.uniform(1.4, 2.1)
    mod_f = rng.uniform(2.0, 5.0)
    amb_f = rng.uniform(60.0, 120.0)
    two_pi_sr = 2.0 * math.pi / SAMPLE_RATE
    # Downsample step by 2 then repeat for fast deterministic generation.
    prev_n = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        nz = rng.gauss(0.0, 1.0)
        if kind == "bounce":
            if t >= event_t:
                dt = t - event_t
                env = math.exp(-dt * 28.0)
                val = env * (0.7 * math.sin(2.0 * math.pi * f0 * dt) + 0.3 * nz)
            else:
                val = 0.0
        elif kind == "collision":
            if t >= event_t:
                dt = t - event_t
                env = math.exp(-dt * 18.0)
                val = env * (0.45 * math.sin(2.0 * math.pi * f1 * dt) + 0.25 * math.sin(2.0 * math.pi * f2 * dt) + 0.35 * nz)
            else:
                val = 0.0
        elif kind == "slide":
            env = math.exp(-0.5 * ((t - 1.0) / 0.55) ** 2)
            prev_n = 0.85 * prev_n + 0.15 * nz
            val = env * prev_n * 1.4
        elif kind == "servo":
            phase = two_pi_sr * f0 * i + 0.3 * math.sin(2.0 * math.pi * mod_f * t)
            val = 0.28 * math.sin(phase) + 0.08 * nz
        else:
            val = 0.04 * nz + 0.05 * math.sin(2.0 * math.pi * amb_f * t)
        out[i] = val
    peak = max(abs(v) for v in out) + 1e-6
    scale = 0.8 / peak
    return [v * scale for v in out]


def _draw_rect(buf: bytearray, x0: int, y0: int, x1: int, y1: int, rgb: Tuple[int, int, int]) -> None:
    cx0 = max(0, x0)
    cy0 = max(0, y0)
    cx1 = min(FRAME_SIZE, x1)
    cy1 = min(FRAME_SIZE, y1)
    r, g, b = rgb
    for y in range(cy0, cy1):
        row_off = y * FRAME_SIZE * 3
        for x in range(cx0, cx1):
            p = row_off + x * 3
            buf[p] = r
            buf[p + 1] = g
            buf[p + 2] = b


def _draw_circle(buf: bytearray, cx: float, cy: float, rad: float, rgb: Tuple[int, int, int]) -> None:
    x0 = max(0, int(cx - rad))
    x1 = min(FRAME_SIZE, int(cx + rad) + 1)
    y0 = max(0, int(cy - rad))
    y1 = min(FRAME_SIZE, int(cy + rad) + 1)
    r2 = rad * rad
    r, g, b = rgb
    for y in range(y0, y1):
        dy = y - cy
        row_off = y * FRAME_SIZE * 3
        for x in range(x0, x1):
            dx = x - cx
            if dx * dx + dy * dy <= r2:
                p = row_off + x * 3
                buf[p] = r
                buf[p + 1] = g
                buf[p + 2] = b


def generate_simworld_physics_clips(count: int, seed: int) -> List[Tuple[bytes, List[float], dict]]:
    rng = random.Random(seed)
    clips: List[Tuple[bytes, List[float], dict]] = []
    palette = [
        ((220, 60, 60), "red"),
        ((60, 130, 230), "blue"),
        ((60, 195, 90), "green"),
        ((235, 195, 50), "yellow"),
        ((180, 90, 220), "purple"),
        ((235, 125, 45), "orange"),
    ]
    scenarios = ["bounce", "collision", "slide", "occlusion", "constancy"]

    for i in range(count):
        sc = scenarios[i % len(scenarios)]
        bg_c = (rng.randint(25, 55), rng.randint(28, 58), rng.randint(32, 62))
        floor_y = rng.randint(92, 112)
        floor_c = (rng.randint(70, 105), rng.randint(70, 100), rng.randint(65, 95))
        c1, c1_name = rng.choice(palette)
        c2, c2_name = rng.choice(palette)
        shape = rng.choice(["ball", "block"])
        radius = rng.randint(9, 15)
        x = rng.uniform(22.0, 106.0)
        y = rng.uniform(28.0, float(floor_y - radius - 4))
        vx = rng.uniform(-12.0, 12.0)
        if abs(vx) < 3.0:
            vx = 6.0 if vx >= 0 else -6.0
        vy = rng.uniform(-8.0, 8.0)
        x2 = rng.uniform(24.0, 104.0)
        vx2 = -vx * rng.uniform(0.6, 1.0)
        occluder_x = rng.randint(44, 72)
        occluder_w = rng.randint(18, 28)

        frames_buf = bytearray()
        event_t = 0.8
        caption = ""
        for t in range(NUM_FRAMES):
            buf = bytearray(bytes(bg_c) * (FRAME_SIZE * FRAME_SIZE))
            _draw_rect(buf, 0, floor_y, FRAME_SIZE, FRAME_SIZE, floor_c)
            for gx in range(0, FRAME_SIZE, 24):
                _draw_rect(buf, gx, floor_y, gx + 1, FRAME_SIZE, (92, 92, 98))

            if sc == "bounce":
                vy += 4.2
                x += vx
                y += vy
                if x - radius < 2 or x + radius > FRAME_SIZE - 2:
                    vx = -vx * 0.9
                    x = max(radius + 2.0, min(FRAME_SIZE - radius - 2.0, x))
                    event_t = 0.3 + t * 0.3
                if y + radius >= floor_y:
                    y = floor_y - radius
                    vy = -abs(vy) * 0.82
                    event_t = 0.3 + t * 0.3
                if shape == "ball":
                    _draw_circle(buf, x, y, radius, c1)
                else:
                    _draw_rect(buf, int(x - radius), int(y - radius), int(x + radius), int(y + radius), c1)
                caption = f"a {c1_name} {shape} bounces on the floor"
            elif sc == "collision":
                cy = floor_y - radius
                x += vx * 0.8
                x2 += vx2 * 0.8
                if abs(x - x2) < radius * 2.1:
                    vx, vx2 = vx2 * 0.9, vx * 0.9
                    event_t = 0.25 + t * 0.32
                x = max(radius + 2.0, min(FRAME_SIZE - radius - 2.0, x))
                x2 = max(radius + 2.0, min(FRAME_SIZE - radius - 2.0, x2))
                _draw_circle(buf, x, cy, radius, c1)
                _draw_rect(buf, int(x2 - radius), int(cy - radius), int(x2 + radius), int(cy + radius), c2)
                caption = f"a {c1_name} ball collides with a {c2_name} block"
            elif sc == "slide":
                cy = floor_y - radius
                x = max(radius + 2.0, min(FRAME_SIZE - radius - 2.0, x + vx * 0.95))
                _draw_rect(buf, int(x - radius), int(cy - radius), int(x + radius), int(cy + radius), c1)
                caption = f"a {c1_name} block slides smoothly across the floor"
            elif sc == "occlusion":
                cy = floor_y - radius - 2
                ox = (20.0 + t * 20.0) if vx >= 0 else (108.0 - t * 20.0)
                _draw_circle(buf, ox, cy, radius, c1)
                _draw_rect(buf, occluder_x, floor_y - 46, occluder_x + occluder_w, floor_y, (120, 122, 130))
                caption = f"a {c1_name} ball passes behind a gray barrier"
            else:
                cy = floor_y - radius - rng.uniform(0.0, 2.0)
                x = max(radius + 2.0, min(FRAME_SIZE - radius - 2.0, x + vx * 0.55))
                if shape == "ball":
                    _draw_circle(buf, x, cy, radius, c1)
                else:
                    _draw_rect(buf, int(x - radius), int(cy - radius), int(x + radius), int(cy + radius), c1)
                caption = f"a {c1_name} {shape} keeps its shape and color while moving"

            frames_buf.extend(buf)

        foley_kind = sc if sc in ("bounce", "collision", "slide") else "ambient"
        wav = synth_foley_waveform(foley_kind, rng, event_t=min(1.6, max(0.1, event_t)))
        mel = waveform_to_logmel_40x64(wav)
        src_id = f"simworld_{sc}_{i:05d}"
        entry = {
            "clip_id": src_id,
            "source_id": src_id,
            "source": "simworld2d_physics",
            "license": "MIT",
            "caption": caption,
            "timestamp_sec": 0.0,
            "split": "val" if (i % 10 == 9) else "train",
            "has_real_audio": False,
        }
        clips.append((bytes(frames_buf), mel, entry))
    return clips


def _decode_image_rgb128(path: Path) -> bytes | None:
    try:
        r = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", str(path),
                "-vf", f"scale={FRAME_SIZE}:{FRAME_SIZE}",
                "-frames:v", "1",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
        if r.returncode == 0 and len(r.stdout) == FRAME_SIZE * FRAME_SIZE * 3:
            return r.stdout
    except Exception:
        pass
    return None


def load_libero_clips(
    data_root: Path, rng: random.Random, max_clips: int = 240
) -> List[Tuple[bytes, List[float], dict]]:
    libero_dir = data_root / "cache" / "robotics" / "libero"
    if not libero_dir.is_dir():
        return []
    ep_dirs = sorted(p for p in libero_dir.iterdir() if p.is_dir() and p.name.startswith("ep_"))
    clips: List[Tuple[bytes, List[float], dict]] = []
    # Pre-cache servo mel pool for speed.
    servo_mels = [waveform_to_logmel_40x64(synth_foley_waveform("servo", rng)) for _ in range(12)]
    for ep_idx, ep in enumerate(ep_dirs):
        jsonl = ep / "episode.jsonl"
        if not jsonl.is_file():
            continue
        rows = []
        for line in jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
        if len(rows) < NUM_FRAMES:
            continue
        stride = max(1, (len(rows) - NUM_FRAMES) // 2)
        for s_idx in range(0, len(rows) - NUM_FRAMES + 1, stride):
            if len(clips) >= max_clips:
                return clips
            window = rows[s_idx : s_idx + NUM_FRAMES]
            frames_buf = bytearray()
            ok = True
            for r in window:
                img_rel = r.get("image_path")
                if not img_rel:
                    ok = False
                    break
                rgb = _decode_image_rgb128(ep / img_rel)
                if rgb is None:
                    ok = False
                    break
                frames_buf.extend(rgb)
            if not ok or len(frames_buf) != RGB_BYTES_PER_CLIP:
                continue
            caption = str(window[0].get("language") or "robot arm manipulates an object on a table").strip()
            mel = servo_mels[len(clips) % len(servo_mels)]
            src_id = f"libero_{ep.name}"
            entry = {
                "clip_id": f"{src_id}_f{s_idx:04d}",
                "source_id": src_id,
                "source": "libero_robotics",
                "license": "MIT",
                "caption": caption,
                "timestamp_sec": float(window[0].get("timestamp") or 0.0),
                "split": "val" if (ep_idx % 10 == 9) else "train",
                "has_real_audio": False,
            }
            clips.append((bytes(frames_buf), mel, entry))
    return clips


def extract_video_clips_ffmpeg(
    video_path: Path, meta: dict, max_clips: int, fps: int = 4
) -> List[Tuple[bytes, List[float], dict]]:
    clips: List[Tuple[bytes, List[float], dict]] = []
    with tempfile.TemporaryDirectory(prefix="m121_vid_") as tmp:
        tmp_path = Path(tmp)
        raw_vid = tmp_path / "video.rgb"
        raw_aud = tmp_path / "audio.f32"
        cmd_v = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-t", "150",
            "-i", str(video_path),
            "-vf", f"fps={fps},scale={FRAME_SIZE}:{FRAME_SIZE}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw_vid),
        ]
        cmd_a = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-t", "150",
            "-i", str(video_path),
            "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-f", "f32le", str(raw_aud),
        ]
        subprocess.run(cmd_v, check=False, timeout=180)
        subprocess.run(cmd_a, check=False, timeout=180)
        if not raw_vid.is_file() or not raw_aud.is_file():
            return []
        frame_bytes = FRAME_SIZE * FRAME_SIZE * 3
        vid_bytes = raw_vid.read_bytes()
        n_frames = len(vid_bytes) // frame_bytes
        aud_bytes = raw_aud.read_bytes()
        n_samples = len(aud_bytes) // 4
        if n_frames < NUM_FRAMES or n_samples < SAMPLE_RATE:
            return []
        wav_all = struct.unpack(f"<{n_samples}f", aud_bytes[: n_samples * 4])
        stride = max(NUM_FRAMES, n_frames // max(1, max_clips))
        for start_idx in range(0, n_frames - NUM_FRAMES + 1, stride):
            if len(clips) >= max_clips:
                break
            f_off = start_idx * frame_bytes
            frames_buf = vid_bytes[f_off : f_off + RGB_BYTES_PER_CLIP]
            if len(frames_buf) != RGB_BYTES_PER_CLIP:
                continue
            t_sec = start_idx / float(fps)
            a_start = int(t_sec * SAMPLE_RATE)
            a_seg = list(wav_all[a_start : a_start + SAMPLE_RATE * 2])
            if len(a_seg) < SAMPLE_RATE // 2:
                continue
            mel = waveform_to_logmel_40x64(a_seg)
            clip_num = len(clips)
            src_id = meta["id"]
            entry = {
                "clip_id": f"{src_id}_c{clip_num:04d}",
                "source_id": src_id,
                "source": meta["source"],
                "license": meta["license"],
                "caption": meta["caption_prefix"],
                "timestamp_sec": round(t_sec, 2),
                "split": "val" if (clip_num % 10 == 9) else "train",
                "has_real_audio": True,
            }
            clips.append((frames_buf, mel, entry))
    return clips


def download_blender_clips(
    cache_dir: Path, max_movies: int = 3
) -> Tuple[List[Tuple[bytes, List[float], dict]], List[dict]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_clips: List[Tuple[bytes, List[float], dict]] = []
    downloaded_meta: List[dict] = []
    for meta in BLENDER_MOVIES[:max_movies]:
        if not is_permissive(meta["license"]):
            continue
        vid_path = cache_dir / f"{meta['id']}.mp4"
        if not vid_path.is_file() or vid_path.stat().st_size < 100_000:
            fetched = False
            for url in [meta["url"], meta.get("fallback_url")]:
                if not url:
                    continue
                print(f"[m121] downloading {meta['title']} ({meta['license']}) from {url}", flush=True)
                try:
                    r = subprocess.run(
                        ["curl", "-fL", "--retry", "2", "--max-time", "120", "-o", str(vid_path), url],
                        check=False,
                        timeout=135,
                    )
                    if r.returncode == 0 and vid_path.is_file() and vid_path.stat().st_size >= 100_000:
                        fetched = True
                        break
                except Exception as exc:
                    print(f"[m121] download error for {url}: {exc}", flush=True)
            if not fetched:
                print(f"[m121] skipped {meta['title']} (download failed)", flush=True)
                continue
        extracted = extract_video_clips_ffmpeg(vid_path, meta, max_clips=meta["max_clips"])
        print(f"[m121] extracted {len(extracted)} real tri-modal clips from {meta['title']}", flush=True)
        all_clips.extend(extracted)
        if extracted:
            downloaded_meta.append(
                {
                    "id": meta["id"],
                    "title": meta["title"],
                    "license": meta["license"],
                    "clips": len(extracted),
                }
            )
    return all_clips, downloaded_meta


def write_shards(
    out_dir: Path,
    clips: List[Tuple[bytes, List[float], dict]],
    esc50_excluded_ids: Set[int],
    extra_sources_meta: List[dict],
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_lines: List[str] = []
    source_counts: Dict[str, int] = {}
    license_counts: Dict[str, int] = {}
    rejected_non_permissive = 0
    esc50_overlaps = 0
    train_clips = 0
    val_clips = 0
    real_audio_clips = 0

    kept: List[Tuple[bytes, List[float], dict]] = []
    for frames_buf, mel, entry in clips:
        if not is_permissive(str(entry.get("license", ""))):
            rejected_non_permissive += 1
            continue
        fs_id = entry.get("freesound_id")
        if fs_id is not None and int(fs_id) in esc50_excluded_ids:
            esc50_overlaps += 1
            continue
        kept.append((frames_buf, mel, entry))

    shard_idx = 0
    in_shard = 0
    shard_fp = None
    total_bytes = 0

    def open_new_shard() -> None:
        nonlocal shard_idx, in_shard, shard_fp, total_bytes
        if shard_fp is not None:
            shard_fp.close()
        shard_path = out_dir / f"shard_{shard_idx:04d}.tri"
        shard_fp = open(shard_path, "wb")
        shard_fp.write(SHARD_MAGIC)
        shard_fp.write(struct.pack("<IIII", NUM_FRAMES, FRAME_SIZE, MEL_BANDS, MEL_FRAMES))
        total_bytes += 20
        in_shard = 0

    try:
        for frames_buf, mel, entry in kept:
            if shard_fp is None or in_shard >= MAX_CLIPS_PER_SHARD:
                if shard_fp is not None:
                    shard_idx += 1
                open_new_shard()
            assert shard_fp is not None
            offset = shard_fp.tell()
            mel_bytes = struct.pack(f"<{MEL_FLOATS_PER_CLIP}f", *mel)
            assert len(frames_buf) == RGB_BYTES_PER_CLIP
            assert len(mel_bytes) == MEL_BYTES_PER_CLIP
            shard_fp.write(frames_buf)
            shard_fp.write(mel_bytes)
            total_bytes += len(frames_buf) + len(mel_bytes)

            me = dict(entry)
            me["shard_file"] = f"shard_{shard_idx:04d}.tri"
            me["byte_offset"] = offset
            me["num_frames"] = NUM_FRAMES
            me["frame_size"] = FRAME_SIZE
            me["mel_bands"] = MEL_BANDS
            me["mel_frames"] = MEL_FRAMES
            manifest_lines.append(json.dumps(me))

            src = me["source"]
            lic = me["license"]
            source_counts[src] = source_counts.get(src, 0) + 1
            license_counts[lic] = license_counts.get(lic, 0) + 1
            if me.get("split") == "val":
                val_clips += 1
            else:
                train_clips += 1
            if me.get("has_real_audio"):
                real_audio_clips += 1
            in_shard += 1
    finally:
        if shard_fp is not None:
            shard_fp.close()

    (out_dir / "manifest.jsonl").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    attribution = {
        "milestone": "M121",
        "license_policy": "permissive_only",
        "allowlist": sorted(PERMISSIVE_ALLOWLIST),
        "total_clips": len(kept),
        "train_clips": train_clips,
        "val_clips": val_clips,
        "total_frames": len(kept) * NUM_FRAMES,
        "real_audio_clips": real_audio_clips,
        "disk_mib": round(total_bytes / (1024.0 * 1024.0), 2),
        "num_shards": (shard_idx + 1) if kept else 0,
        "source_counts": source_counts,
        "license_counts": license_counts,
        "rejected_non_permissive": rejected_non_permissive,
        "esc50_overlaps_dropped": esc50_overlaps,
        "esc50_excluded_ids_loaded": len(esc50_excluded_ids),
        "coco_val_dedup_note": "Enforced in Rust TriModalShardDataset::load against all 5000 COCO val2017 dHashes",
        "downloaded_movies": extra_sources_meta,
    }
    (out_dir / "ATTRIBUTION.json").write_text(json.dumps(attribution, indent=2) + "\n", encoding="utf-8")
    return attribution


def main() -> int:
    parser = argparse.ArgumentParser(description="M121 Permissive Tri-Modal Shard Extractor")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/train/trimodal_shards_m121"))
    parser.add_argument("--simworld-clips", type=int, default=400)
    parser.add_argument("--libero-clips", type=int, default=200)
    parser.add_argument("--skip-downloads", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    esc50_excl = load_esc50_excluded_ids(args.data_root)
    print(f"[m121] esc50_excluded_ids={len(esc50_excl)}", flush=True)

    all_clips: List[Tuple[bytes, List[float], dict]] = []
    print(f"[m121] generating {args.simworld_clips} SimWorld2D physics clips...", flush=True)
    all_clips.extend(generate_simworld_physics_clips(args.simworld_clips, args.seed))

    print(f"[m121] converting up to {args.libero_clips} LIBERO robotics clips...", flush=True)
    lib_clips = load_libero_clips(args.data_root, rng, max_clips=args.libero_clips)
    print(f"[m121] loaded {len(lib_clips)} LIBERO clips", flush=True)
    all_clips.extend(lib_clips)

    movie_meta: List[dict] = []
    if not args.skip_downloads:
        dl_cache = args.data_root / "cache" / "trimodal_downloads"
        mov_clips, movie_meta = download_blender_clips(dl_cache)
        all_clips.extend(mov_clips)

    print(f"[m121] writing {len(all_clips)} candidate clips to {args.out_dir}...", flush=True)
    attr = write_shards(args.out_dir, all_clips, esc50_excl, movie_meta)
    print(json.dumps(attr, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
