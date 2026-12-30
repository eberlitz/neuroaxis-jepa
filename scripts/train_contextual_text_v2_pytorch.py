#!/usr/bin/env python3
"""M146-1: ContextualTextEncoder v2 (6L 16,384-BPE 1D-RoPE SwiGLU, ~21.04M params).

Permissive-only clean break replacing the legacy 16,384-hash 3L contextual text encoder
and standalone SenseHead:
- Architecture: vocab=16384 (exact Rust RealizerBpeTokenizer port), d_model=384,
  n_layers=6, n_heads=6, head_dim=64, d_ff=1536, dim=512, max_seq_len=256,
  Pre-RMSNorm (F32 variance), split-half 1D-RoPE, bidirectional SDPA, SwiGLU,
  and 3 bias-free projection heads (sent_proj, tok_proj, vis_proj).
- Zero CC BY-SA Wikipedia: strictly childhood_m110 + common_pile_m122 (non-SA) +
  cosmopedia_m122 (Apache-2.0 disclosed) + WordNet 3.0 + OpenWordNet-PT (CC-BY-4.0).
- Fail-closed eval dedup: 6-gram & exact normalized sentence exclusion against WiC dev
  and read-only held-out monitoring on WiC dev + SimLex-999 EN/PT (never trained on,
  never used to tune thresholds or fit ABTT).
- Stage 1: Multilingual span-MLM pretraining (BF16).
- Stage 2: Contextual word-sense + antonym-repelled taxonomic similarity specialization
  with disjoint 90/10 lemma split for internal wic_same_threshold calibration.
- Post-Stage-2: Unsupervised ABTT (K=2) fitted strictly on val_{en,pt,es,de}.jsonl,
  vis_proj <- sent_proj init, and canonical NRFP32\\0\\x01 + .meta.json export.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

# ---------------------------------------------------------------------------
# Exact Rust RealizerBpeTokenizer port (crates/neuroaxis-grounding/src/prefix_realizer.rs)
# ---------------------------------------------------------------------------

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
MASK_ID = 8  # Dedicated unused special token inside 8..15 reserved range.
BYTE_BASE_ID = 16
MERGES_BASE_ID = 272
VOCAB_SIZE = 16_384
MAX_SEQ_LEN = 256
NRFP32_MAGIC = b"NRFP32\x00\x01"

CODE_OP_BYTES = set(b":=-><!&|+*%/~^?")


def pretokenize_polyglot_text_code(text: str) -> List[bytes]:
    if not text:
        return []
    data = text.encode("utf-8")
    n = len(data)
    chunks: List[bytes] = []
    i = 0
    while i < n:
        start = i
        b = data[i]
        # ASCII alphabetic, non-ASCII UTF-8 lead/cont, or underscore.
        if (65 <= b <= 90) or (97 <= b <= 122) or b >= 0x80 or b == 95:
            while i < n:
                c = data[i]
                if (65 <= c <= 90) or (97 <= c <= 122) or (48 <= c <= 57) or c >= 0x80 or c == 95:
                    i += 1
                else:
                    break
        elif 48 <= b <= 57:
            while i < n and (48 <= data[i] <= 57) and (i - start) < 4:
                i += 1
        elif b == 32 or b == 9:
            while i < n and (data[i] == 32 or data[i] == 9) and (i - start) < 16:
                i += 1
        elif b in CODE_OP_BYTES:
            while i < n and data[i] in CODE_OP_BYTES and (i - start) < 4:
                i += 1
        else:
            i += 1
        if i > start:
            chunks.append(data[start:i])
        else:
            i += 1
    return chunks


class RealizerBpeTokenizer:
    def __init__(self, json_path: Path):
        obj = json.loads(json_path.read_text(encoding="utf-8"))
        self.vocab_size = int(obj["vocab_size"])
        merges_raw = obj["merges"]
        self.merges: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in merges_raw]
        self.merge_rank: Dict[Tuple[int, int], int] = {}
        self.id_to_bytes: List[bytes] = [b""] * self.vocab_size
        for b in range(256):
            self.id_to_bytes[BYTE_BASE_ID + b] = bytes([b])
        for idx, (a, b) in enumerate(self.merges):
            new_id = MERGES_BASE_ID + idx
            if new_id >= self.vocab_size:
                break
            self.merge_rank[(a, b)] = new_id
            self.id_to_bytes[new_id] = self.id_to_bytes[a] + self.id_to_bytes[b]
        self._chunk_cache: Dict[bytes, List[int]] = {}

    def _encode_chunk(self, chunk: bytes) -> List[int]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached
        ids = [BYTE_BASE_ID + b for b in chunk]
        if len(ids) >= 2:
            mr = self.merge_rank
            while len(ids) >= 2:
                best_rank = 1_000_000
                best_a = -1
                best_b = -1
                for k in range(len(ids) - 1):
                    r = mr.get((ids[k], ids[k + 1]))
                    if r is not None and r < best_rank:
                        best_rank = r
                        best_a = ids[k]
                        best_b = ids[k + 1]
                if best_a < 0:
                    break
                nxt: List[int] = []
                j = 0
                ln = len(ids)
                while j < ln:
                    if j + 1 < ln and ids[j] == best_a and ids[j + 1] == best_b:
                        nxt.append(best_rank)
                        j += 2
                    else:
                        nxt.append(ids[j])
                        j += 1
                ids = nxt
        if len(self._chunk_cache) < 250_000:
            self._chunk_cache[chunk] = ids
        return ids

    def encode(self, text: str) -> List[int]:
        out: List[int] = []
        for ch in pretokenize_polyglot_text_code(text):
            out.extend(self._encode_chunk(ch))
        return out

    def decode(self, ids: Sequence[int]) -> str:
        buf = bytearray()
        for tid in ids:
            if BYTE_BASE_ID <= tid < self.vocab_size:
                buf.extend(self.id_to_bytes[tid])
        return buf.decode("utf-8", errors="replace")

    def encode_with_word_spans(
        self, words: Sequence[str], max_len: int = MAX_SEQ_LEN
    ) -> Tuple[List[int], List[Tuple[int, int]]]:
        """Encodes whitespace-separated words with leading <bos> and returns (ids, per_word_token_spans)."""
        ids: List[int] = [BOS_ID]
        spans: List[Tuple[int, int]] = []
        for wi, w in enumerate(words):
            piece = w if wi == 0 else (" " + w)
            toks = self.encode(piece)
            if not toks:
                spans.append((0, 0))
                continue
            # Exclude leading space token from target word span when present.
            if wi > 0 and len(toks) >= 2 and self.id_to_bytes[toks[0]] == b" ":
                sp_start_off = 1
            else:
                sp_start_off = 0
            if len(ids) + len(toks) >= max_len:
                spans.append((0, 0))
                continue
            s = len(ids) + sp_start_off
            ids.extend(toks)
            e = len(ids)
            spans.append((s, max(s + 1, e)))
        if len(ids) < max_len:
            ids.append(EOS_ID)
        return ids[:max_len], spans

    def self_test(self) -> None:
        samples = [
            "Hello, world! The cat sat on the bank (2026-12-30).",
            "Olá, coração! A ação foi concluída com sucesso.",
            "¡Hola! El niño está en la estación con café.",
            "Größe, Straße und Wärme: ein Säugetier schläft.",
            "fn merge_knots_ties(a: &f64) -> Result<(), Error> { x != y }",
        ]
        for s in samples:
            enc = self.encode(s)
            dec = self.decode(enc)
            assert dec == s, f"BPE round-trip mismatch: {s!r} != {dec!r}"
        print(f"[bpe] self-test OK (vocab={self.vocab_size}, merges={len(self.merges)})", flush=True)


# ---------------------------------------------------------------------------
# ContextualTextEncoderV2 (6L, d=384, h=6, d_ff=1536, 1D-RoPE, SwiGLU -> 512d)
# ---------------------------------------------------------------------------

class RmsNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        out = xf * torch.rsqrt(var + self.eps)
        return (out * self.weight.float()).to(x.dtype)


def build_rope_cache(max_seq_len: int, head_dim: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().view(1, 1, max_seq_len, half)
    sin = freqs.sin().view(1, 1, max_seq_len, half)
    return cos, sin


def apply_split_half_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, D]
    l = x.shape[2]
    half = x.shape[3] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos[:, :, :l, :].to(x.dtype)
    s = sin[:, :, :l, :].to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class BiTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, rms_eps: float = 1e-5):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attn_norm = RmsNorm(d_model, rms_eps)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.ffn_norm = RmsNorm(d_model, rms_eps)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        b, l, d = h.shape
        xn = self.attn_norm(h)
        q = self.q_proj(xn).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(xn).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(xn).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_split_half_rope(q, cos, sin)
        k = apply_split_half_rope(k, cos, sin)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        ctx = ctx.transpose(1, 2).contiguous().view(b, l, d)
        h = h + self.o_proj(ctx)
        fn = self.ffn_norm(h)
        h = h + self.down_proj(F.silu(self.gate_proj(fn)) * self.up_proj(fn))
        return h


class ContextualTextEncoderV2(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        d_ff: int = 1536,
        dim: int = 512,
        max_seq_len: int = MAX_SEQ_LEN,
        rms_eps: float = 1e-5,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.rms_eps = rms_eps
        self.rope_theta = rope_theta

        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.layers = nn.ModuleList(
            [BiTransformerBlock(d_model, n_heads, d_ff, rms_eps) for _ in range(n_layers)]
        )
        self.final_norm = RmsNorm(d_model, rms_eps)
        self.sent_proj = nn.Linear(d_model, dim, bias=False)
        self.tok_proj = nn.Linear(d_model, dim, bias=False)
        self.vis_proj = nn.Linear(d_model, dim, bias=False)

        cos, sin = build_rope_cache(max_seq_len, self.head_dim, rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Embedding) and m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()

    def forward_hidden(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # input_ids: [B, L]
        pad_valid = input_ids.ne(PAD_ID)  # [B, L] bool (True = keep)
        # SDPA bool mask: True = attend, broadcast [B, 1, 1, L].
        attn_mask = pad_valid[:, None, None, :]
        h = self.token_embed(input_ids)
        for layer in self.layers:
            h = layer(h, self.rope_cos, self.rope_sin, attn_mask)
        h = self.final_norm(h)
        return h, pad_valid

    def forward_mlm_loss(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h, _ = self.forward_hidden(input_ids)
        mask = labels.ne(-100)
        if not mask.any():
            return h.sum() * 0.0
        hm = h[mask]  # [M, d_model]
        ym = labels[mask]  # [M]
        logits = F.linear(hm, self.token_embed.weight)
        return F.cross_entropy(logits.float(), ym)

    def encode_sent_raw(self, input_ids: torch.Tensor) -> torch.Tensor:
        h, pad_valid = self.forward_hidden(input_ids)
        # Mean pool over content tokens (positions 1..L, fallback to pos 0).
        content_mask = pad_valid.clone()
        content_mask[:, 0] = False
        empty_row = ~content_mask.any(dim=1)
        if empty_row.any():
            content_mask[empty_row, 0] = True
        denom = content_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (h.float() * content_mask.unsqueeze(-1).float()).sum(dim=1) / denom
        return F.normalize(self.sent_proj(pooled.to(h.dtype)).float(), dim=-1, eps=1e-6)

    def encode_tok_spans_raw(
        self, input_ids: torch.Tensor, spans: torch.Tensor
    ) -> torch.Tensor:
        # spans: [B, 2] inclusive-exclusive [start, end)
        h, _ = self.forward_hidden(input_ids)
        b, l, _ = h.shape
        pos = torch.arange(l, device=h.device).view(1, l)
        s = spans[:, 0:1]
        e = spans[:, 1:2]
        mask = (pos >= s) & (pos < e)
        empty = ~mask.any(dim=1)
        if empty.any():
            mask[empty, 0] = True
        denom = mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (h.float() * mask.unsqueeze(-1).float()).sum(dim=1) / denom
        return F.normalize(self.tok_proj(pooled.to(h.dtype)).float(), dim=-1, eps=1e-6)

    def encode_sent_and_tok(
        self, input_ids: torch.Tensor, spans: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, pad_valid = self.forward_hidden(input_ids)
        b, l, _ = h.shape
        content_mask = pad_valid.clone()
        content_mask[:, 0] = False
        empty_row = ~content_mask.any(dim=1)
        if empty_row.any():
            content_mask[empty_row, 0] = True
        c_den = content_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        s_pool = (h.float() * content_mask.unsqueeze(-1).float()).sum(dim=1) / c_den
        sent_z = F.normalize(self.sent_proj(s_pool.to(h.dtype)).float(), dim=-1, eps=1e-6)

        pos = torch.arange(l, device=h.device).view(1, l)
        t_mask = (pos >= spans[:, 0:1]) & (pos < spans[:, 1:2])
        t_empty = ~t_mask.any(dim=1)
        if t_empty.any():
            t_mask[t_empty, 0] = True
        t_den = t_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        t_pool = (h.float() * t_mask.unsqueeze(-1).float()).sum(dim=1) / t_den
        tok_z = F.normalize(self.tok_proj(t_pool.to(h.dtype)).float(), dim=-1, eps=1e-6)
        return sent_z, tok_z

    def export_nrfp32(self, out_path: Path) -> int:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tensors: List[Tuple[str, np.ndarray]] = []
        sd = self.state_dict()
        for k, v in sd.items():
            if k in ("rope_cos", "rope_sin"):
                continue
            arr = v.detach().float().cpu().contiguous().numpy()
            tensors.append((k, arr))
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        with open(tmp, "wb") as f:
            f.write(NRFP32_MAGIC)
            f.write(struct.pack("<I", len(tensors)))
            for name, arr in tensors:
                nb = name.encode("utf-8")
                f.write(struct.pack("<I", len(nb)))
                f.write(nb)
                f.write(struct.pack("<I", arr.ndim))
                for d in arr.shape:
                    f.write(struct.pack("<Q", int(d)))
                f.write(np.asarray(arr, dtype="<f4").tobytes())
        os.replace(tmp, out_path)
        return sum(int(a.size) for _, a in tensors)


# ---------------------------------------------------------------------------
# Fail-closed text normalization & 6-gram eval dedup
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+")


def norm_sent(s: str) -> str:
    return " ".join(_WORD_RE.findall(s.lower()))


def sixgrams(s: str) -> List[str]:
    toks = _WORD_RE.findall(s.lower())
    if len(toks) < 6:
        return []
    return [" ".join(toks[i : i + 6]) for i in range(len(toks) - 5)]


def load_wic_dev(wic_dir: Path) -> List[Dict]:
    data_lines = (wic_dir / "dev.data.txt").read_text(encoding="utf-8").splitlines()
    gold_lines = (wic_dir / "dev.gold.txt").read_text(encoding="utf-8").splitlines()
    rows = []
    for dl, gl in zip(data_lines, gold_lines):
        cols = dl.split("\t")
        g = gl.strip()
        if len(cols) < 5 or g not in ("T", "F"):
            continue
        i1, i2 = cols[2].strip().split("-")
        rows.append(
            {
                "target": cols[0].strip().lower(),
                "pos": cols[1].strip(),
                "idx1": int(i1),
                "idx2": int(i2),
                "toks1": cols[3].strip().split(),
                "toks2": cols[4].strip().split(),
                "s1": cols[3].strip(),
                "s2": cols[4].strip(),
                "gold": g == "T",
            }
        )
    return rows


def build_wic_dedup_sets(wic_rows: Sequence[Dict]) -> Tuple[set, set]:
    exact = set()
    grams = set()
    for r in wic_rows:
        for s in (r["s1"], r["s2"]):
            ns = norm_sent(s)
            if ns:
                exact.add(ns)
            for g in sixgrams(s):
                grams.add(g)
    return exact, grams


def load_simlex_en(path: Path) -> List[Tuple[str, str, str, float]]:
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        if i == 0 or not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) >= 4:
            out.append((cols[0].strip().lower(), cols[1].strip().lower(), cols[2].strip(), float(cols[3])))
    return out


def load_simlex_pt(path: Path) -> List[Tuple[str, str, float]]:
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        t = line.strip()
        if not t or t.startswith("#"):
            continue
        cols = t.split(";")
        if len(cols) >= 4:
            out.append((cols[1].strip().lower(), cols[2].strip().lower(), float(cols[3])))
    return out


# ---------------------------------------------------------------------------
# Stage 1: Multilingual permissive corpus tokenization & uint16 binary cache
# ---------------------------------------------------------------------------

def iter_jsonl_texts(path: Path, max_mb: Optional[float] = None):
    if not path.is_file():
        return
    limit_bytes = int(max_mb * 1024 * 1024) if max_mb is not None else None
    read_bytes = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            read_bytes += len(line)
            if limit_bytes is not None and read_bytes > limit_bytes:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            txt = obj.get("text") or obj.get("content")
            if isinstance(txt, str) and len(txt) >= 24:
                yield txt
                continue
            parts = []
            for k in ("user_text", "prev_clause", "target_clause"):
                v = obj.get(k)
                if isinstance(v, str) and v.strip():
                    parts.append(v.strip())
            if parts:
                joined = " ".join(parts)
                if len(joined) >= 24:
                    yield joined


def build_or_load_mlm_cache(
    data_root: Path,
    cache_dir: Path,
    tok: RealizerBpeTokenizer,
    max_tokens_per_lang: int,
    max_en_extra_tokens: int,
) -> Tuple[Path, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_path = cache_dir / "mlm_train.bin"
    va_path = cache_dir / "mlm_val.bin"
    if tr_path.is_file() and va_path.is_file() and tr_path.stat().st_size > 1_000_000 and va_path.stat().st_size > 10_000:
        print(
            f"[mlm-cache] reusing {tr_path} ({tr_path.stat().st_size/2e6:.1f}M toks) & "
            f"{va_path} ({va_path.stat().st_size/2e6:.2f}M toks)",
            flush=True,
        )
        return tr_path, va_path

    # Fail-closed Wikipedia check.
    for p in data_root.rglob("*"):
        nm = p.name.lower()
        if p.is_file() and ("wikipedia" in nm or "simplewiki" in nm):
            raise RuntimeError(f"CC BY-SA Wikipedia file forbidden in M146-1: {p}")

    t0 = time.time()
    all_train: List[np.ndarray] = []

    def pack_source(name: str, paths: Sequence[Path], cap_toks: int) -> int:
        buf: List[int] = []
        for p in paths:
            if not p.is_file():
                continue
            for txt in iter_jsonl_texts(p):
                ids = tok.encode(txt)
                if len(ids) < 8:
                    continue
                buf.extend(ids)
                buf.append(EOS_ID)
                if len(buf) >= cap_toks:
                    break
            if len(buf) >= cap_toks:
                break
        if buf:
            arr = np.asarray(buf[:cap_toks], dtype=np.uint16)
            all_train.append(arr)
            print(f"[mlm-cache] {name}: {len(arr)/1e6:.2f}M tokens", flush=True)
            return int(len(arr))
        print(f"[mlm-cache] {name}: 0 tokens (missing)", flush=True)
        return 0

    ch = data_root / "childhood_m110"
    cp = data_root / "common_pile_m122"
    co = data_root / "cosmopedia_m122"

    for lang in ("en", "pt", "es", "de"):
        pack_source(f"childhood_{lang}", [ch / f"{lang}.jsonl"], max_tokens_per_lang)

    pack_source(
        "common_pile_non_sa",
        [cp / "libretexts.jsonl", cp / "pressbooks.jsonl", cp / "oercommons.jsonl", cp / "peps.jsonl", cp / "dpi.jsonl"],
        max_en_extra_tokens,
    )
    pack_source(
        "cosmopedia_apache2",
        [co / "khanacademy.jsonl", co / "openstax.jsonl", co / "stories.jsonl", co / "wikihow.jsonl"],
        max_en_extra_tokens // 2,
    )

    # Interleave fixed chunks so random window sampling sees balanced EN/PT/ES/DE.
    chunk_sz = 16_384
    chunks: List[np.ndarray] = []
    for arr in all_train:
        n_ch = len(arr) // chunk_sz
        for i in range(n_ch):
            chunks.append(arr[i * chunk_sz : (i + 1) * chunk_sz])
    rng = random.Random(1461)
    rng.shuffle(chunks)
    tr_arr = np.concatenate(chunks, axis=0) if chunks else np.concatenate(all_train, axis=0)
    tr_arr.tofile(tr_path)

    val_buf: List[int] = []
    for lang in ("en", "pt", "es", "de"):
        vp = ch / f"val_{lang}.jsonl"
        for txt in iter_jsonl_texts(vp):
            ids = tok.encode(txt)
            if len(ids) >= 8:
                val_buf.extend(ids)
                val_buf.append(EOS_ID)
    va_arr = np.asarray(val_buf, dtype=np.uint16)
    assert va_arr.size >= 10_000, f"mlm_val cache unexpectedly small: {va_arr.size} tokens"
    va_arr.tofile(va_path)

    print(
        f"[mlm-cache] built train={len(tr_arr)/1e6:.2f}M toks, val={len(va_arr)/1e6:.2f}M toks in {time.time()-t0:.1f}s",
        flush=True,
    )
    return tr_path, va_path


def sample_mlm_batch(
    data: np.memmap,
    batch_size: int,
    seq_len: int,
    mask_prob: float,
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    content_len = seq_len - 1
    max_start = len(data) - content_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.empty((batch_size, seq_len), dtype=np.int64)
    x[:, 0] = BOS_ID
    for i, st in enumerate(starts):
        x[i, 1:] = data[st : st + content_len]

    labels = np.full((batch_size, seq_len), -100, dtype=np.int64)
    # 1..3 token span masking.
    for i in range(batch_size):
        pos = 1
        while pos < seq_len:
            if rng.random() < mask_prob / 1.9:
                span_len = int(rng.integers(1, 4))
                end = min(seq_len, pos + span_len)
                for p in range(pos, end):
                    t = x[i, p]
                    if t in (PAD_ID, BOS_ID, EOS_ID):
                        continue
                    labels[i, p] = t
                    r = rng.random()
                    if r < 0.80:
                        x[i, p] = MASK_ID
                    elif r < 0.90:
                        x[i, p] = int(rng.integers(BYTE_BASE_ID, VOCAB_SIZE))
                pos = end + 1
            else:
                pos += 1
        # Ensure at least one masked token per sequence.
        if (labels[i] != -100).sum() == 0:
            p = int(rng.integers(1, seq_len))
            labels[i, p] = x[i, p]
            x[i, p] = MASK_ID

    return (
        torch.from_numpy(x).to(device, non_blocking=True),
        torch.from_numpy(labels).to(device, non_blocking=True),
    )


# ---------------------------------------------------------------------------
# Stage 2: WordNet 3.0 + OpenWordNet-PT parser & zero-leak split
# ---------------------------------------------------------------------------

def parse_wordnet30_and_pt(
    wn_dir: Path,
    pt_tab: Path,
    wic_exact: set,
    wic_grams: set,
) -> Dict:
    synsets: Dict[str, Dict] = {}
    lemma_to_synsets: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    pos_map = {"noun": "n", "verb": "v", "adj": "a", "adv": "r"}
    excluded_examples = 0
    kept_examples = 0

    for pname, pcode in pos_map.items():
        fp = wn_dir / f"data.{pname}"
        if not fp.is_file():
            raise FileNotFoundError(f"missing WordNet file: {fp}")
        for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line or line.startswith(" "):
                continue
            head, _, gloss_raw = line.partition(" | ")
            parts = head.split()
            if len(parts) < 5:
                continue
            offset = parts[0]
            syn_id = f"{offset}-{pcode}"
            if pcode == "a":
                syn_id_alt = f"{offset}-s"
            else:
                syn_id_alt = syn_id
            w_cnt = int(parts[3], 16)
            words = []
            idx = 4
            for _ in range(w_cnt):
                w = parts[idx].replace("_", " ")
                words.append(w)
                idx += 2
            p_cnt = int(parts[idx])
            idx += 1
            hypers = []
            hypos = []
            ants = []
            for _ in range(p_cnt):
                sym = parts[idx]
                t_off = parts[idx + 1]
                t_pos = parts[idx + 2]
                if t_pos == "s":
                    t_pos = "a"
                t_id = f"{t_off}-{t_pos}"
                if sym in ("@", "@i"):
                    hypers.append(t_id)
                elif sym in ("~", "~i"):
                    hypos.append(t_id)
                elif sym == "!":
                    ants.append(t_id)
                idx += 4

            # Separate definition gloss from quoted example sentences.
            segs = [s.strip() for s in gloss_raw.split(";")]
            def_parts = []
            raw_exs = []
            for sg in segs:
                if sg.startswith('"') and sg.endswith('"') and len(sg) >= 5:
                    raw_exs.append(sg[1:-1].strip())
                elif sg:
                    def_parts.append(sg)
            gloss = "; ".join(def_parts).strip()

            clean_exs = []
            for ex in raw_exs:
                ns = norm_sent(ex)
                if not ns:
                    continue
                if ns in wic_exact or any(g in wic_grams for g in sixgrams(ex)):
                    excluded_examples += 1
                    continue
                clean_exs.append(ex)
                kept_examples += 1

            synsets[syn_id] = {
                "id": syn_id,
                "alt_id": syn_id_alt,
                "pos": pcode,
                "en_words": words,
                "pt_words": [],
                "gloss": gloss,
                "examples": clean_exs,
                "hypers": hypers,
                "hypos": hypos,
                "ants": ants,
            }
            for w in words:
                lemma_to_synsets[(w.lower(), pcode)].append(syn_id)

    # Link OpenWordNet-PT (CC-BY-4.0) by PWN30 offset.
    pt_linked = 0
    if pt_tab.is_file():
        for line in pt_tab.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 3 or cols[1].strip() != "lemma":
                continue
            raw_id = cols[0].strip()
            off, _, pc = raw_id.partition("-")
            if pc == "s":
                pc = "a"
            sid = f"{off}-{pc}"
            if sid in synsets:
                w = cols[2].strip().replace("_", " ")
                if w and len(w) >= 2 and not w.isdigit():
                    synsets[sid]["pt_words"].append(w)
                    pt_linked += 1

    # Verify post-filter ZERO WiC overlap!
    post_overlap = 0
    for rec in synsets.values():
        for ex in rec["examples"]:
            if norm_sent(ex) in wic_exact or any(g in wic_grams for g in sixgrams(ex)):
                post_overlap += 1
    assert post_overlap == 0, f"FAIL-CLOSED: {post_overlap} WiC overlap examples remained!"

    # Deterministic 90/10 lemma-disjoint split for internal WiC threshold calibration.
    def is_internal_val_lemma(lemma: str) -> bool:
        h = int(hashlib.blake2b(lemma.encode("utf-8"), digest_size=4).hexdigest(), 16)
        return (h % 10) == 0

    def find_target_span_in_example(ex: str, lemma: str) -> Optional[Tuple[List[str], int]]:
        toks = ex.split()
        low_lem = lemma.lower()
        stem = low_lem.split()[0]
        if len(stem) < 2:
            return None
        for idx, t in enumerate(toks):
            clean = re.sub(r"[^a-zA-Z]", "", t).lower()
            if clean == stem or (len(stem) >= 4 and clean.startswith(stem[: max(4, len(stem) - 1)])):
                return toks, idx
        return None

    # Build polysemous sense groups: (lemma, pos) -> {syn_id: [(toks, idx), ...]}
    poly_train: Dict[Tuple[str, str], Dict[str, List[Tuple[List[str], int]]]] = {}
    poly_val: Dict[Tuple[str, str], Dict[str, List[Tuple[List[str], int]]]] = {}
    sense_gloss_train: List[Tuple[str, List[str], int, str]] = []  # (syn_id, toks, idx, gloss)
    sense_gloss_val: List[Tuple[str, List[str], int, str]] = []

    for (lem, pcode), sids in lemma_to_synsets.items():
        if " " in lem or len(lem) < 2:
            continue
        is_val = is_internal_val_lemma(lem)
        per_syn_occ: Dict[str, List[Tuple[List[str], int]]] = {}
        for sid in sids:
            rec = synsets[sid]
            for ex in rec["examples"]:
                hit = find_target_span_in_example(ex, lem)
                if hit is not None:
                    per_syn_occ.setdefault(sid, []).append(hit)
                    if is_val:
                        sense_gloss_val.append((sid, hit[0], hit[1], rec["gloss"]))
                    else:
                        sense_gloss_train.append((sid, hit[0], hit[1], rec["gloss"]))
        if len(per_syn_occ) >= 2:
            if is_val:
                poly_val[(lem, pcode)] = per_syn_occ
            else:
                poly_train[(lem, pcode)] = per_syn_occ

    # Build taxonomic/lexical lists.
    syn_en_pairs: List[Tuple[str, str]] = []
    syn_pt_pairs: List[Tuple[str, str]] = []
    cross_en_pt: List[Tuple[str, str]] = []
    lemma_gloss_pairs: List[Tuple[str, str]] = []
    ant_pairs: List[Tuple[str, str]] = []
    hyper_pairs: List[Tuple[str, str]] = []
    cohyp_pairs: List[Tuple[str, str]] = []

    for sid, rec in synsets.items():
        en_w = [w for w in rec["en_words"] if len(w) >= 2]
        pt_w = [w for w in rec["pt_words"] if len(w) >= 2]
        if en_w and rec["gloss"]:
            lemma_gloss_pairs.append((en_w[0], rec["gloss"][:220]))
        if len(en_w) >= 2:
            for j in range(1, min(len(en_w), 4)):
                syn_en_pairs.append((en_w[0], en_w[j]))
        if len(pt_w) >= 2:
            for j in range(1, min(len(pt_w), 4)):
                syn_pt_pairs.append((pt_w[0], pt_w[j]))
        if en_w and pt_w:
            for pw in pt_w[:2]:
                cross_en_pt.append((en_w[0], pw))
        for aid in rec["ants"]:
            arec = synsets.get(aid)
            if arec and en_w and arec["en_words"]:
                ant_pairs.append((en_w[0], arec["en_words"][0]))
                if pt_w and arec["pt_words"]:
                    ant_pairs.append((pt_w[0], arec["pt_words"][0]))
        for hid in rec["hypers"]:
            hrec = synsets.get(hid)
            if hrec and en_w and hrec["en_words"]:
                hyper_pairs.append((en_w[0], hrec["en_words"][0]))
        if len(rec["hypos"]) >= 2:
            hlist = [synsets[h]["en_words"][0] for h in rec["hypos"][:6] if h in synsets and synsets[h]["en_words"]]
            if len(hlist) >= 2:
                cohyp_pairs.append((hlist[0], hlist[1]))

    print(
        f"[wordnet] synsets={len(synsets)} pt_linked={pt_linked} | "
        f"examples kept={kept_examples} wic_excluded={excluded_examples} post_overlap={post_overlap}",
        flush=True,
    )
    print(
        f"[wordnet] sense_gloss tr={len(sense_gloss_train)} val={len(sense_gloss_val)} | "
        f"poly_lemmas tr={len(poly_train)} val={len(poly_val)} | "
        f"syn_en={len(syn_en_pairs)} syn_pt={len(syn_pt_pairs)} en_pt={len(cross_en_pt)} "
        f"ant={len(ant_pairs)} hyper={len(hyper_pairs)} cohyp={len(cohyp_pairs)}",
        flush=True,
    )
    return {
        "synsets": synsets,
        "poly_train": list(poly_train.values()),
        "poly_val": list(poly_val.values()),
        "sense_gloss_train": sense_gloss_train,
        "sense_gloss_val": sense_gloss_val,
        "syn_en": syn_en_pairs,
        "syn_pt": syn_pt_pairs,
        "cross_en_pt": cross_en_pt,
        "lemma_gloss": lemma_gloss_pairs,
        "ants": ant_pairs,
        "hypers": hyper_pairs,
        "cohyps": cohyp_pairs,
        "wic_excluded": excluded_examples,
        "post_overlap": post_overlap,
    }


# ---------------------------------------------------------------------------
# Batching helpers for evaluation & ABTT
# ---------------------------------------------------------------------------

def pad_batch_ids(seqs: Sequence[Sequence[int]], max_len: int = MAX_SEQ_LEN) -> np.ndarray:
    l = min(max_len, max((len(s) for s in seqs), default=2))
    out = np.full((len(seqs), l), PAD_ID, dtype=np.int64)
    for i, s in enumerate(seqs):
        n = min(l, len(s))
        out[i, :n] = s[:n]
    return out


def apply_abtt_np(vecs: np.ndarray, mean: Optional[np.ndarray], pcs: Optional[np.ndarray]) -> np.ndarray:
    x = vecs.astype(np.float32)
    if mean is not None:
        x = x - mean[None, :]
    if pcs is not None and pcs.shape[0] > 0:
        proj = (x @ pcs.T) @ pcs
        x = x - proj
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-6)


@torch.no_grad()
def fit_abtt(
    model: ContextualTextEncoderV2,
    tok: RealizerBpeTokenizer,
    val_texts: Sequence[str],
    device: torch.device,
    k: int = 2,
) -> Dict:
    model.eval()
    sent_vecs = []
    tok_vecs = []
    bs = 128
    for i in range(0, min(len(val_texts), 1024), bs):
        batch_t = val_texts[i : i + bs]
        enc = [([BOS_ID] + tok.encode(t)[: MAX_SEQ_LEN - 2] + [EOS_ID]) for t in batch_t]
        x = torch.from_numpy(pad_batch_ids(enc)).to(device)
        h, valid = model.forward_hidden(x)
        c_mask = valid.clone()
        c_mask[:, 0] = False
        den = c_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        sp = (h.float() * c_mask.unsqueeze(-1).float()).sum(dim=1) / den
        sz = F.normalize(model.sent_proj(sp.to(h.dtype)).float(), dim=-1, eps=1e-6)
        sent_vecs.append(sz.cpu().numpy())

        # Sample middle content token per sentence for tok_proj isotropy.
        lens = valid.sum(dim=1)
        mids = (lens // 2).clamp(min=0, max=x.shape[1] - 1)
        idx_t = torch.arange(x.shape[0], device=device)
        tp = h[idx_t, mids]
        tz = F.normalize(model.tok_proj(tp).float(), dim=-1, eps=1e-6)
        tok_vecs.append(tz.cpu().numpy())

    def top_pcs(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu = mat.mean(axis=0)
        xc = mat - mu[None, :]
        _, _, vt = np.linalg.svd(xc, full_matrices=False)
        return mu.astype(np.float32), vt[:k].astype(np.float32)

    s_mu, s_pcs = top_pcs(np.concatenate(sent_vecs, axis=0))
    t_mu, t_pcs = top_pcs(np.concatenate(tok_vecs, axis=0))
    return {
        "sent_mean": s_mu,
        "sent_pcs": s_pcs,
        "tok_mean": t_mu,
        "tok_pcs": t_pcs,
    }


@torch.no_grad()
def eval_mlm_val_ppl(
    model: ContextualTextEncoderV2,
    val_data: np.memmap,
    device: torch.device,
    use_bf16: bool,
    n_batches: int = 16,
    bs: int = 128,
) -> float:
    model.eval()
    rng = np.random.default_rng(77)
    tot = 0.0
    for _ in range(n_batches):
        x, y = sample_mlm_batch(val_data, bs, MAX_SEQ_LEN, 0.20, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = model.forward_mlm_loss(x, y)
        tot += float(loss.item())
    mean_loss = tot / n_batches
    return float(math.exp(min(mean_loss, 20.0)))


@torch.no_grad()
def calibrate_wic_threshold_internal(
    model: ContextualTextEncoderV2,
    tok: RealizerBpeTokenizer,
    wn: Dict,
    device: torch.device,
    abtt: Optional[Dict] = None,
    max_pairs: int = 1200,
) -> Tuple[float, float]:
    """Calibrates WiC cosine threshold strictly on lemma-disjoint WordNet internal val."""
    model.eval()
    rng = random.Random(2026)
    pos_items = []
    neg_items = []
    for per_syn in wn["poly_val"]:
        sids = list(per_syn.keys())
        for sid in sids:
            occs = per_syn[sid]
            if len(occs) >= 2:
                a, b = rng.sample(occs, 2)
                pos_items.append((a, b))
        if len(sids) >= 2:
            s1, s2 = rng.sample(sids, 2)
            neg_items.append((rng.choice(per_syn[s1]), rng.choice(per_syn[s2])))
    # Also add single-occ positives with gloss comparison proxy skipped; balance sets.
    rng.shuffle(pos_items)
    rng.shuffle(neg_items)
    n = min(max_pairs // 2, len(pos_items), len(neg_items))
    if n < 20:
        return 0.50, 0.50
    pairs = [(a, b, True) for a, b in pos_items[:n]] + [(a, b, False) for a, b in neg_items[:n]]

    seqs, spans = [], []
    for (t1, i1), (t2, i2), _ in pairs:
        id1, sp1 = tok.encode_with_word_spans(t1)
        id2, sp2 = tok.encode_with_word_spans(t2)
        seqs.extend([id1, id2])
        spans.extend([sp1[min(i1, len(sp1) - 1)], sp2[min(i2, len(sp2) - 1)]])
    vecs = []
    for i in range(0, len(seqs), 256):
        x = torch.from_numpy(pad_batch_ids(seqs[i : i + 256])).to(device)
        sp = torch.tensor(spans[i : i + 256], dtype=torch.long, device=device)
        vecs.append(model.encode_tok_spans_raw(x, sp).cpu().numpy())
    v = np.concatenate(vecs, axis=0)
    if abtt is not None:
        v = apply_abtt_np(v, abtt["tok_mean"], abtt["tok_pcs"])
    cos = (v[0::2] * v[1::2]).sum(axis=1)
    y = np.asarray([1 if g else 0 for _, _, g in pairs], dtype=np.int32)
    best_thr, best_acc = 0.5, 0.0
    for thr in np.linspace(0.05, 0.90, 171):
        acc = float(((cos >= thr).astype(np.int32) == y).mean())
        if acc > best_acc:
            best_acc = acc
            best_thr = float(thr)
    return best_thr, best_acc


@torch.no_grad()
def eval_readonly_benchmarks(
    model: ContextualTextEncoderV2,
    tok: RealizerBpeTokenizer,
    wic_rows: Sequence[Dict],
    simlex_en: Sequence[Tuple[str, str, str, float]],
    simlex_pt: Sequence[Tuple[str, str, float]],
    device: torch.device,
    abtt: Optional[Dict] = None,
    fixed_thr: Optional[float] = None,
) -> Dict:
    """Strictly read-only held-out evaluation on WiC dev and SimLex-999 EN/PT."""
    model.eval()
    # WiC dev
    w_seqs, w_spans = [], []
    for r in wic_rows:
        id1, sp1 = tok.encode_with_word_spans(r["toks1"])
        id2, sp2 = tok.encode_with_word_spans(r["toks2"])
        w_seqs.extend([id1, id2])
        w_spans.extend([sp1[min(r["idx1"], len(sp1) - 1)], sp2[min(r["idx2"], len(sp2) - 1)]])
    w_vecs = []
    for i in range(0, len(w_seqs), 256):
        x = torch.from_numpy(pad_batch_ids(w_seqs[i : i + 256])).to(device)
        sp = torch.tensor(w_spans[i : i + 256], dtype=torch.long, device=device)
        w_vecs.append(model.encode_tok_spans_raw(x, sp).cpu().numpy())
    wv = np.concatenate(w_vecs, axis=0)
    if abtt is not None:
        wv = apply_abtt_np(wv, abtt["tok_mean"], abtt["tok_pcs"])
    cos = (wv[0::2] * wv[1::2]).sum(axis=1)
    y = np.asarray([1 if r["gold"] else 0 for r in wic_rows], dtype=np.int32)
    thr = fixed_thr if fixed_thr is not None else float(np.median(cos))
    wic_acc = float(((cos >= thr).astype(np.int32) == y).mean())
    oracle_acc = max(
        float(((cos >= t).astype(np.int32) == y).mean()) for t in np.linspace(0.0, 0.95, 96)
    )
    wic_pos_mean = float(cos[y == 1].mean())
    wic_neg_mean = float(cos[y == 0].mean())

    # SimLex-999 EN & PT (word-only contextual sent_proj)
    def eval_sl_words(pairs_list):
        uniq = sorted({w for p in pairs_list for w in (p[0], p[1])})
        w2i = {w: i for i, w in enumerate(uniq)}
        seqs = [([BOS_ID] + tok.encode(w)[:60] + [EOS_ID]) for w in uniq]
        outs = []
        for i in range(0, len(seqs), 256):
            x = torch.from_numpy(pad_batch_ids(seqs[i : i + 256])).to(device)
            outs.append(model.encode_sent_raw(x).cpu().numpy())
        emb = np.concatenate(outs, axis=0)
        if abtt is not None:
            emb = apply_abtt_np(emb, abtt["sent_mean"], abtt["sent_pcs"])
        ms = [float(np.dot(emb[w2i[p[0]]], emb[w2i[p[1]]])) for p in pairs_list]
        hs = [float(p[-1]) for p in pairs_list]
        return float(spearmanr(ms, hs).statistic)

    sl_en_rho = eval_sl_words(simlex_en)
    sl_pt_rho = eval_sl_words(simlex_pt)
    return {
        "wic_acc": wic_acc,
        "wic_oracle_acc": oracle_acc,
        "wic_thr": thr,
        "wic_pos_mean": wic_pos_mean,
        "wic_neg_mean": wic_neg_mean,
        "simlex_en_rho": sl_en_rho,
        "simlex_pt_rho": sl_pt_rho,
    }


# ---------------------------------------------------------------------------
# Stage 2 batch builders & loss
# ---------------------------------------------------------------------------

def infonce_sym(a: torch.Tensor, b: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    logits = (a.float() @ b.float().T) / tau
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def make_masked_span_ids(
    tok: RealizerBpeTokenizer,
    toks: Sequence[str],
    word_idx: int,
    mask_prob: float,
    rng: random.Random,
) -> Tuple[List[int], Tuple[int, int]]:
    ids, spans = tok.encode_with_word_spans(toks)
    sp = spans[min(word_idx, len(spans) - 1)]
    if rng.random() < mask_prob and sp[1] > sp[0]:
        for p in range(sp[0], min(sp[1], len(ids))):
            ids[p] = MASK_ID
    return ids, sp


def build_stage2_sense_gloss_batch(
    tok: RealizerBpeTokenizer,
    wn: Dict,
    bs: int,
    rng: random.Random,
    device: torch.device,
):
    items = wn["sense_gloss_train"]
    batch = [items[rng.randrange(len(items))] for _ in range(bs)]
    ex_seqs, ex_spans, gl_seqs = [], [], []
    for _, toks, idx, gloss in batch:
        ids, sp = make_masked_span_ids(tok, toks, idx, 0.40, rng)
        ex_seqs.append(ids)
        ex_spans.append(sp)
        gl_seqs.append([BOS_ID] + tok.encode(gloss[:220])[:120] + [EOS_ID])
    return (
        torch.from_numpy(pad_batch_ids(ex_seqs)).to(device, non_blocking=True),
        torch.tensor(ex_spans, dtype=torch.long, device=device),
        torch.from_numpy(pad_batch_ids(gl_seqs)).to(device, non_blocking=True),
    )


def build_stage2_sense_pair_batch(
    tok: RealizerBpeTokenizer,
    wn: Dict,
    bs: int,
    rng: random.Random,
    device: torch.device,
):
    # Each element emits (same_a, same_b, diff_neg) for same-lemma hard-negative contrastive learning.
    polys = wn["poly_train"]
    q_seqs, q_spans = [], []
    p_seqs, p_spans = [], []
    n_seqs, n_spans = [], []
    attempts = 0
    while len(q_seqs) < bs and attempts < bs * 10:
        attempts += 1
        per_syn = polys[rng.randrange(len(polys))]
        sids = list(per_syn.keys())
        pos_sids = [s for s in sids if len(per_syn[s]) >= 2]
        if not pos_sids or len(sids) < 2:
            continue
        ps = rng.choice(pos_sids)
        ns = rng.choice([s for s in sids if s != ps])
        (t1, i1), (t2, i2) = rng.sample(per_syn[ps], 2)
        (t3, i3) = rng.choice(per_syn[ns])
        id1, sp1 = make_masked_span_ids(tok, t1, i1, 0.25, rng)
        id2, sp2 = make_masked_span_ids(tok, t2, i2, 0.25, rng)
        id3, sp3 = make_masked_span_ids(tok, t3, i3, 0.25, rng)
        q_seqs.append(id1); q_spans.append(sp1)
        p_seqs.append(id2); p_spans.append(sp2)
        n_seqs.append(id3); n_spans.append(sp3)
    return (
        torch.from_numpy(pad_batch_ids(q_seqs)).to(device, non_blocking=True),
        torch.tensor(q_spans, dtype=torch.long, device=device),
        torch.from_numpy(pad_batch_ids(p_seqs)).to(device, non_blocking=True),
        torch.tensor(p_spans, dtype=torch.long, device=device),
        torch.from_numpy(pad_batch_ids(n_seqs)).to(device, non_blocking=True),
        torch.tensor(n_spans, dtype=torch.long, device=device),
    )


def build_pair_tensors(
    tok: RealizerBpeTokenizer,
    pool: Sequence[Tuple[str, str]],
    n: int,
    rng: random.Random,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    chosen = [pool[rng.randrange(len(pool))] for _ in range(n)]
    a = [([BOS_ID] + tok.encode(x)[:64] + [EOS_ID]) for x, _ in chosen]
    b = [([BOS_ID] + tok.encode(y)[:64] + [EOS_ID]) for _, y in chosen]
    return (
        torch.from_numpy(pad_batch_ids(a)).to(device, non_blocking=True),
        torch.from_numpy(pad_batch_ids(b)).to(device, non_blocking=True),
    )


def mirror_file(src: Path, dst_dir: Optional[Path]) -> None:
    if dst_dir is None or not src.is_file():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp = dst_dir / (src.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst_dir / src.name)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/content/m146_data"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/m146_cache"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/out_m146_text_v2"))
    ap.add_argument("--drive-dir", type=Path, default=None)
    ap.add_argument("--bpe-json", type=Path, default=Path("/content/m146_data/data/checkpoints/thought_realizer_bpe.json"))
    ap.add_argument("--stage1-steps", type=int, default=25000)
    ap.add_argument("--stage2-steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--stage2-batch-size", type=int, default=128)
    ap.add_argument("--max-tokens-per-lang", type=int, default=32_000_000)
    ap.add_argument("--max-en-extra-tokens", type=int, default=40_000_000)
    ap.add_argument("--stage1-lr", type=float, default=6e-4)
    ap.add_argument("--stage2-lr", type=float, default=1.5e-4)
    ap.add_argument("--amp", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--resume-stage1", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=1461)
    args = ap.parse_args()

    if args.smoke_only:
        args.stage1_steps = 100
        args.stage2_steps = 50
        args.max_tokens_per_lang = 2_000_000
        args.max_en_extra_tokens = 2_000_000

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (args.amp == "bf16") and device.type == "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tokenizer + self-test
    tok = RealizerBpeTokenizer(args.bpe_json)
    tok.self_test()

    # 2. Eval sets (STRICTLY read-only monitoring + 6-gram dedup exclusion)
    eval_root = args.data_root / "data" / "eval"
    wic_rows = load_wic_dev(eval_root / "wic")
    wic_exact, wic_grams = build_wic_dedup_sets(wic_rows)
    simlex_en = load_simlex_en(eval_root / "simlex999" / "SimLex-999.txt")
    simlex_pt = load_simlex_pt(eval_root / "simlex999" / "pt-simlex.dataset")
    print(
        f"[eval-load] wic_dev={len(wic_rows)} simlex_en={len(simlex_en)} simlex_pt={len(simlex_pt)} "
        f"(dedup exact={len(wic_exact)}, 6grams={len(wic_grams)})",
        flush=True,
    )

    # 3. Parse WordNet 3.0 + OpenWordNet-PT with fail-closed zero-overlap assertion.
    wn_dir = args.data_root / "data" / "cache" / "wordnet30"
    pt_tab = args.data_root / "data" / "train" / "wordnet_pt" / "wn-data-por.tab"
    wn = parse_wordnet30_and_pt(wn_dir, pt_tab, wic_exact, wic_grams)

    # 4. Build/load multilingual MLM token cache.
    tr_bin, va_bin = build_or_load_mlm_cache(
        args.data_root, args.cache_dir, tok, args.max_tokens_per_lang, args.max_en_extra_tokens
    )
    tr_data = np.memmap(tr_bin, dtype=np.uint16, mode="r")
    va_data = np.memmap(va_bin, dtype=np.uint16, mode="r")

    val_texts = []
    for lang in ("en", "pt", "es", "de"):
        vp = args.data_root / "childhood_m110" / f"val_{lang}.jsonl"
        for txt in iter_jsonl_texts(vp):
            val_texts.append(txt[:512])
            if len(val_texts) >= 1024:
                break
        if len(val_texts) >= 1024:
            break

    # 5. Model init
    model = ContextualTextEncoderV2().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[model] ContextualTextEncoderV2 params={n_params:,} ({n_params*4/1024**2:.2f} MiB FP32) "
        f"device={device} amp={'bf16' if use_bf16 else 'fp32'} compile={args.compile}",
        flush=True,
    )

    if args.resume_stage1 is not None and args.resume_stage1.is_file():
        ck = torch.load(args.resume_stage1, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        print(f"[resume] loaded stage1 weights from {args.resume_stage1} (step={ck.get('step')})", flush=True)

    raw_model = model
    fwd_model = torch.compile(model) if (args.compile and device.type == "cuda" and not args.smoke_only) else model

    rng_np = np.random.default_rng(args.seed)
    rng_py = random.Random(args.seed)

    # ---------------- STAGE 1: Multilingual Span-MLM ----------------
    if args.stage1_steps > 0 and args.resume_stage1 is None:
        opt1 = torch.optim.AdamW(raw_model.parameters(), lr=args.stage1_lr, betas=(0.9, 0.98), weight_decay=0.01)
        warmup1 = min(1000, max(10, args.stage1_steps // 10))
        min_lr1 = args.stage1_lr * 0.05
        t_s1 = time.time()
        running_loss = 0.0
        log_every = 25 if args.smoke_only else 250
        eval_every = 5000 if not args.smoke_only else args.stage1_steps

        print(f"[stage1] start steps={args.stage1_steps} bs={args.batch_size} lr={args.stage1_lr}->{min_lr1}", flush=True)
        for step in range(1, args.stage1_steps + 1):
            if step <= warmup1:
                lr = args.stage1_lr * step / warmup1
            else:
                prog = (step - warmup1) / max(1, args.stage1_steps - warmup1)
                lr = min_lr1 + 0.5 * (args.stage1_lr - min_lr1) * (1.0 + math.cos(math.pi * prog))
            for pg in opt1.param_groups:
                pg["lr"] = lr

            raw_model.train()
            x, y = sample_mlm_batch(tr_data, args.batch_size, MAX_SEQ_LEN, 0.20, rng_np, device)
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = fwd_model.forward_mlm_loss(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt1.step()
            running_loss += float(loss.item())

            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"NaN/Inf in Stage 1 at step {step}")

            if step % log_every == 0 or step == args.stage1_steps:
                dt = time.time() - t_s1
                tok_s = (step * args.batch_size * MAX_SEQ_LEN) / max(dt, 1e-3)
                mem_gb = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
                avg = running_loss / (log_every if step % log_every == 0 else (step % log_every))
                running_loss = 0.0
                print(
                    f"[stage1] step {step}/{args.stage1_steps} loss={avg:.4f} lr={lr:.2e} "
                    f"tok/s={tok_s/1e3:.1f}k vram={mem_gb:.2f}GiB elapsed={dt:.1f}s",
                    flush=True,
                )

            if step % eval_every == 0 or step == args.stage1_steps:
                vppl = eval_mlm_val_ppl(raw_model, va_data, device, use_bf16)
                ev = eval_readonly_benchmarks(raw_model, tok, wic_rows, simlex_en, simlex_pt, device)
                print(
                    f"[stage1-eval] step={step} val_ppl={vppl:.2f} | "
                    f"RO_WiC={ev['wic_acc']*100:.2f}% (oracle={ev['wic_oracle_acc']*100:.2f}%) | "
                    f"RO_SL_EN={ev['simlex_en_rho']:.4f} RO_SL_PT={ev['simlex_pt_rho']:.4f}",
                    flush=True,
                )
                ckpt_p = args.out_dir / "stage1_mlm_latest.pt"
                torch.save({"step": step, "model": raw_model.state_dict()}, ckpt_p)
                if not args.smoke_only:
                    mirror_file(ckpt_p, args.drive_dir)

    # ---------------- STAGE 2: Sense + Antonym-Repelled Taxonomic Sim ----------------
    if args.stage2_steps > 0:
        opt2 = torch.optim.AdamW(raw_model.parameters(), lr=args.stage2_lr, betas=(0.9, 0.98), weight_decay=0.01)
        warmup2 = min(300, max(5, args.stage2_steps // 10))
        min_lr2 = args.stage2_lr * 0.06
        s2_bs = args.stage2_batch_size
        t_s2 = time.time()
        log_every = 25 if args.smoke_only else 200
        eval_every = 1500 if not args.smoke_only else args.stage2_steps
        sums = defaultdict(float)
        cnt = 0

        print(f"[stage2] start steps={args.stage2_steps} bs={s2_bs} lr={args.stage2_lr}->{min_lr2}", flush=True)
        for step in range(1, args.stage2_steps + 1):
            if step <= warmup2:
                lr = args.stage2_lr * step / warmup2
            else:
                prog = (step - warmup2) / max(1, args.stage2_steps - warmup2)
                lr = min_lr2 + 0.5 * (args.stage2_lr - min_lr2) * (1.0 + math.cos(math.pi * prog))
            for pg in opt2.param_groups:
                pg["lr"] = lr

            raw_model.train()
            opt2.zero_grad(set_to_none=True)

            # 1. Contextual target span <-> gloss (40% target-span masked)
            ex_x, ex_sp, gl_x = build_stage2_sense_gloss_batch(tok, wn, s2_bs, rng_py, device)
            # 2. Polysemous same-sense vs different-sense hard-neg triples
            q_x, q_sp, p_x, p_sp, n_x, n_sp = build_stage2_sense_pair_batch(tok, wn, max(32, s2_bs // 2), rng_py, device)
            # 3. Lexical / taxonomic / antonym pools
            half_bs = max(32, s2_bs // 2)
            se_a, se_b = build_pair_tensors(tok, wn["syn_en"], half_bs, rng_py, device)
            sp_a, sp_b = build_pair_tensors(tok, wn["syn_pt"], half_bs, rng_py, device)
            ce_a, ce_b = build_pair_tensors(tok, wn["cross_en_pt"], half_bs, rng_py, device)
            lg_a, lg_b = build_pair_tensors(tok, wn["lemma_gloss"], half_bs, rng_py, device)
            an_a, an_b = build_pair_tensors(tok, wn["ants"], half_bs, rng_py, device)
            hy_a, hy_b = build_pair_tensors(tok, wn["hypers"], half_bs, rng_py, device)
            ch_a, ch_b = build_pair_tensors(tok, wn["cohyps"], half_bs, rng_py, device)
            # 4. Multilingual MLM replay
            mx, my = sample_mlm_batch(tr_data, max(32, s2_bs // 2), MAX_SEQ_LEN, 0.20, rng_np, device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                # Loss 1: sense <-> gloss
                z_ex = raw_model.encode_tok_spans_raw(ex_x, ex_sp)
                z_gl = raw_model.encode_sent_raw(gl_x)
                l_sg = infonce_sym(z_ex, z_gl, tau=0.07)

                # Loss 2: same-lemma polysemous pair InfoNCE (positive + hard neg + in-batch negs)
                z_q = raw_model.encode_tok_spans_raw(q_x, q_sp)
                z_p = raw_model.encode_tok_spans_raw(p_x, p_sp)
                z_n = raw_model.encode_tok_spans_raw(n_x, n_sp)
                cand_pn = torch.cat([z_p, z_n], dim=0)  # [2K, D]
                logits_pn = (z_q @ cand_pn.T) / 0.08
                labels_pn = torch.arange(z_q.shape[0], device=device)
                l_sp = F.cross_entropy(logits_pn, labels_pn)

                # Loss 3: SimLex / antonym repulsion / taxonomic margin
                za_se, zb_se = raw_model.encode_sent_raw(se_a), raw_model.encode_sent_raw(se_b)
                za_sp, zb_sp = raw_model.encode_sent_raw(sp_a), raw_model.encode_sent_raw(sp_b)
                za_ce, zb_ce = raw_model.encode_sent_raw(ce_a), raw_model.encode_sent_raw(zb_ce := ce_b)
                za_lg, zb_lg = raw_model.encode_sent_raw(lg_a), raw_model.encode_sent_raw(lg_b)
                za_an, zb_an = raw_model.encode_sent_raw(an_a), raw_model.encode_sent_raw(an_b)
                za_hy, zb_hy = raw_model.encode_sent_raw(hy_a), raw_model.encode_sent_raw(hy_b)
                za_ch, zb_ch = raw_model.encode_sent_raw(ch_a), raw_model.encode_sent_raw(ch_b)

                l_syn = 0.25 * (
                    infonce_sym(za_se, zb_se, 0.07)
                    + infonce_sym(za_sp, zb_sp, 0.07)
                    + infonce_sym(za_ce, zb_ce, 0.07)
                    + infonce_sym(za_lg, zb_lg, 0.07)
                )
                cos_se = (za_se * zb_se).sum(dim=-1)
                cos_an = (za_an * zb_an).sum(dim=-1)
                cos_hy = (za_hy * zb_hy).sum(dim=-1)
                cos_ch = (za_ch * zb_ch).sum(dim=-1)
                l_ant = F.relu(cos_an - 0.05).pow(2).mean() * 4.0
                l_tax_m = (
                    F.relu(0.12 - (cos_se - cos_hy)).mean()
                    + F.relu(0.08 - (cos_hy - cos_ch)).mean()
                )
                l_sim = l_syn + l_ant + l_tax_m

                # Loss 4: multilingual MLM replay
                l_mlm = raw_model.forward_mlm_loss(mx, my)

                loss = 1.0 * l_sg + 1.0 * l_sp + 1.2 * l_sim + 0.25 * l_mlm

            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"NaN/Inf in Stage 2 at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt2.step()

            sums["loss"] += float(loss.item())
            sums["sg"] += float(l_sg.item())
            sums["sp"] += float(l_sp.item())
            sums["sim"] += float(l_sim.item())
            sums["ant"] += float(l_ant.item())
            sums["mlm"] += float(l_mlm.item())
            cnt += 1

            if step % log_every == 0 or step == args.stage2_steps:
                dt = time.time() - t_s2
                print(
                    f"[stage2] step {step}/{args.stage2_steps} loss={sums['loss']/cnt:.4f} "
                    f"(sg={sums['sg']/cnt:.3f} sp={sums['sp']/cnt:.3f} sim={sums['sim']/cnt:.3f} "
                    f"ant={sums['ant']/cnt:.3f} mlm={sums['mlm']/cnt:.3f}) lr={lr:.2e} elapsed={dt:.1f}s",
                    flush=True,
                )
                sums.clear()
                cnt = 0

            if step % eval_every == 0 or step == args.stage2_steps:
                thr_int, acc_int = calibrate_wic_threshold_internal(raw_model, tok, wn, device, abtt=None)
                ev = eval_readonly_benchmarks(
                    raw_model, tok, wic_rows, simlex_en, simlex_pt, device, abtt=None, fixed_thr=thr_int
                )
                print(
                    f"[stage2-eval] step={step} int_val_acc={acc_int*100:.2f}%(thr={thr_int:.3f}) | "
                    f"RO_WiC={ev['wic_acc']*100:.2f}%(oracle={ev['wic_oracle_acc']*100:.2f}%) | "
                    f"RO_SL_EN={ev['simlex_en_rho']:.4f} RO_SL_PT={ev['simlex_pt_rho']:.4f}",
                    flush=True,
                )

    # Copy sent_proj -> vis_proj so M146-2 starts cleanly aligned.
    with torch.no_grad():
        raw_model.vis_proj.weight.copy_(raw_model.sent_proj.weight)

    # Fit unsupervised ABTT (K=2) strictly on val_{en,pt,es,de}.jsonl.
    abtt = fit_abtt(raw_model, tok, val_texts, device, k=2)
    thr_raw, acc_int_raw = calibrate_wic_threshold_internal(raw_model, tok, wn, device, abtt=None)
    ev_raw = eval_readonly_benchmarks(raw_model, tok, wic_rows, simlex_en, simlex_pt, device, abtt=None, fixed_thr=thr_raw)
    thr_abtt, acc_int_abtt = calibrate_wic_threshold_internal(raw_model, tok, wn, device, abtt=abtt)
    ev_abtt = eval_readonly_benchmarks(raw_model, tok, wic_rows, simlex_en, simlex_pt, device, abtt=abtt, fixed_thr=thr_abtt)
    print(
        f"[final-raw]  int_val={acc_int_raw*100:.2f}%(thr={thr_raw:.3f}) | "
        f"RO_WiC={ev_raw['wic_acc']*100:.2f}%(oracle={ev_raw['wic_oracle_acc']*100:.2f}%) | "
        f"RO_SL_EN={ev_raw['simlex_en_rho']:.4f} RO_SL_PT={ev_raw['simlex_pt_rho']:.4f}",
        flush=True,
    )
    print(
        f"[final-abtt] int_val={acc_int_abtt*100:.2f}%(thr={thr_abtt:.3f}) | "
        f"RO_WiC={ev_abtt['wic_acc']*100:.2f}%(oracle={ev_abtt['wic_oracle_acc']*100:.2f}%) | "
        f"RO_SL_EN={ev_abtt['simlex_en_rho']:.4f} RO_SL_PT={ev_abtt['simlex_pt_rho']:.4f}",
        flush=True,
    )

    # Export canonical NRFP32 + .meta.json + PyTorch checkpoint
    pt_out = args.out_dir / "contextual_text_v2_512d.pt"
    nrfp_out = args.out_dir / "contextual_text_v2_512d.nrfp32"
    meta_out = args.out_dir / "contextual_text_v2_512d.meta.json"
    torch.save({"model": raw_model.state_dict(), "params": n_params}, pt_out)
    exported_numel = raw_model.export_nrfp32(nrfp_out)
    assert exported_numel == n_params, f"export numel {exported_numel} != {n_params}"

    meta = {
        "milestone": "M146-1",
        "version": 2,
        "arch": {
            "vocab_size": raw_model.vocab_size,
            "d_model": raw_model.d_model,
            "n_layers": raw_model.n_layers,
            "n_heads": raw_model.n_heads,
            "head_dim": raw_model.head_dim,
            "d_ff": raw_model.d_ff,
            "dim": raw_model.dim,
            "max_seq_len": raw_model.max_seq_len,
            "rms_eps": raw_model.rms_eps,
            "rope_theta": raw_model.rope_theta,
            "mask_id": MASK_ID,
            "bos_id": BOS_ID,
            "eos_id": EOS_ID,
            "pad_id": PAD_ID,
        },
        "params": n_params,
        "bpe_sha256": hashlib.sha256(args.bpe_json.read_bytes()).hexdigest(),
        "nrfp32_sha256": hashlib.sha256(nrfp_out.read_bytes()).hexdigest(),
        "wic_excluded_examples": wn["wic_excluded"],
        "post_filter_wic_overlap": wn["post_overlap"],
        "internal_val_wic_thr_raw": thr_raw,
        "internal_val_wic_thr_abtt": thr_abtt,
        "readonly_eval_raw": ev_raw,
        "readonly_eval_abtt": ev_abtt,
        "abtt_k": 2,
        "abtt_sent_mean": abtt["sent_mean"].tolist(),
        "abtt_sent_pcs": abtt["sent_pcs"].tolist(),
        "abtt_tok_mean": abtt["tok_mean"].tolist(),
        "abtt_tok_pcs": abtt["tok_pcs"].tolist(),
        "licenses": "permissive_only_zero_cc_by_sa_wikipedia",
    }
    meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[export] wrote {nrfp_out} ({nrfp_out.stat().st_size/1024**2:.2f} MiB, sha256={meta['nrfp32_sha256'][:12]}...)", flush=True)
    if not args.smoke_only:
        mirror_file(pt_out, args.drive_dir)
        mirror_file(nrfp_out, args.drive_dir)
        mirror_file(meta_out, args.drive_dir)
        print(f"[mirror] synced outputs to {args.drive_dir}", flush=True)
    print("[DONE] M146-1 ContextualTextEncoderV2 complete.", flush=True)


if __name__ == "__main__":
    main()
