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
            while e - s > 1:
                ch_s = self.id_to_bytes[ids[s]].decode("utf-8", errors="ignore")
                if any(c.isalnum() for c in ch_s):
                    break
                s += 1
            while e - s > 1:
                ch_e = self.id_to_bytes[ids[e - 1]].decode("utf-8", errors="ignore")
                if any(c.isalnum() for c in ch_e):
                    break
                e -= 1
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
        self.dropout = 0.0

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
        attn_out = F.dropout(self.o_proj(ctx), p=self.dropout, training=self.training)
        h = h + attn_out
        fn = self.ffn_norm(h)
        ffn_out = self.down_proj(F.silu(self.gate_proj(fn)) * self.up_proj(fn))
        h = h + F.dropout(ffn_out, p=self.dropout, training=self.training)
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

    def set_dropout(self, p: float) -> None:
        for layer in self.layers:
            layer.dropout = float(p)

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
        content_mask = pad_valid & input_ids.ne(BOS_ID) & input_ids.ne(EOS_ID)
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
        content_mask = pad_valid & input_ids.ne(BOS_ID) & input_ids.ne(EOS_ID)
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
# Stage 2: WordNet 3.0 + OpenWordNet-PT parser & zero-leak split (M146-1 v2)
# ---------------------------------------------------------------------------

IRREG_FORMS: Dict[str, set] = {
    "be": {"am", "is", "are", "was", "were", "been", "being"},
    "have": {"has", "had", "having"},
    "do": {"does", "did", "done", "doing"},
    "go": {"goes", "went", "gone", "going"},
    "make": {"makes", "made", "making"},
    "take": {"takes", "took", "taken", "taking"},
    "come": {"comes", "came", "coming"},
    "see": {"sees", "saw", "seen", "seeing"},
    "get": {"gets", "got", "gotten", "getting"},
    "give": {"gives", "gave", "given", "giving"},
    "find": {"finds", "found", "finding"},
    "think": {"thinks", "thought", "thinking"},
    "tell": {"tells", "told", "telling"},
    "become": {"becomes", "became", "becoming"},
    "show": {"shows", "showed", "shown", "showing"},
    "leave": {"leaves", "left", "leaving"},
    "feel": {"feels", "felt", "feeling"},
    "put": {"puts", "putting"},
    "bring": {"brings", "brought", "bringing"},
    "begin": {"begins", "began", "begun", "beginning"},
    "keep": {"keeps", "kept", "keeping"},
    "hold": {"holds", "held", "holding"},
    "write": {"writes", "wrote", "written", "writing"},
    "stand": {"stands", "stood", "standing"},
    "hear": {"hears", "heard", "hearing"},
    "let": {"lets", "letting"},
    "mean": {"means", "meant", "meaning"},
    "set": {"sets", "setting"},
    "meet": {"meets", "met", "meeting"},
    "run": {"runs", "ran", "running"},
    "pay": {"pays", "paid", "paying"},
    "sit": {"sits", "sat", "sitting"},
    "speak": {"speaks", "spoke", "spoken", "speaking"},
    "lie": {"lies", "lay", "lain", "lying"},
    "lead": {"leads", "led", "leading"},
    "read": {"reads", "reading"},
    "grow": {"grows", "grew", "grown", "growing"},
    "lose": {"loses", "lost", "losing"},
    "fall": {"falls", "fell", "fallen", "falling"},
    "send": {"sends", "sent", "sending"},
    "build": {"builds", "built", "building"},
    "understand": {"understands", "understood", "understanding"},
    "draw": {"draws", "drew", "drawn", "drawing"},
    "break": {"breaks", "broke", "broken", "breaking"},
    "spend": {"spends", "spent", "spending"},
    "cut": {"cuts", "cutting"},
    "rise": {"rises", "rose", "risen", "rising"},
    "drive": {"drives", "drove", "driven", "driving"},
    "buy": {"buys", "bought", "buying"},
    "wear": {"wears", "wore", "worn", "wearing"},
    "choose": {"chooses", "chose", "chosen", "choosing"},
    "seek": {"seeks", "sought", "seeking"},
    "throw": {"throws", "threw", "thrown", "throwing"},
    "catch": {"catches", "caught", "catching"},
    "deal": {"deals", "dealt", "dealing"},
    "win": {"wins", "won", "winning"},
    "forget": {"forgots", "forgot", "forgotten", "forgetting"},
    "sell": {"sells", "sold", "selling"},
    "strike": {"strikes", "struck", "stricken", "striking"},
    "fly": {"flies", "flew", "flown", "flying"},
    "sing": {"sings", "sang", "sung", "singing"},
    "swim": {"swims", "swam", "swum", "swimming"},
    "drink": {"drinks", "drank", "drunk", "drinking"},
    "eat": {"eats", "ate", "eaten", "eating"},
    "sleep": {"sleeps", "slept", "sleeping"},
    "bear": {"bears", "bore", "borne", "born", "bearing"},
    "hang": {"hangs", "hung", "hanged", "hanging"},
    "bite": {"bites", "bit", "bitten", "biting"},
    "tear": {"tears", "tore", "torn", "tearing"},
    "stick": {"sticks", "stuck", "sticking"},
    "beat": {"beats", "beaten", "beating"},
    "blow": {"blows", "blew", "blown", "blowing"},
    "ride": {"rides", "rode", "ridden", "riding"},
    "hide": {"hides", "hid", "hidden", "hiding"},
    "shake": {"shakes", "shook", "shaken", "shaking"},
    "wake": {"wakes", "woke", "woken", "waking"},
    "steal": {"steals", "stole", "stolen", "stealing"},
    "shoot": {"shoots", "shot", "shooting"},
    "shut": {"shuts", "shutting"},
    "hit": {"hits", "hitting"},
    "spread": {"spreads", "spreading"},
    "feed": {"feeds", "fed", "feeding"},
    "bind": {"binds", "bound", "binding"},
    "bend": {"bends", "bent", "bending"},
    "lend": {"lends", "lent", "lending"},
    "fight": {"fights", "fought", "fighting"},
    "teach": {"teaches", "taught", "teaching"},
    "sweep": {"sweeps", "swept", "sweeping"},
    "wind": {"winds", "wound", "winding"},
    "man": {"men"},
    "woman": {"women"},
    "child": {"children"},
    "foot": {"feet"},
    "tooth": {"teeth"},
    "mouse": {"mice"},
    "leaf": {"leaves"},
    "knife": {"knives"},
    "life": {"lives"},
    "wife": {"wives"},
    "wolf": {"wolves"},
    "half": {"halves"},
    "self": {"selves"},
}

PROSE_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "were", "been",
    "they", "them", "their", "what", "when", "where", "which", "while", "will",
    "would", "could", "should", "there", "here", "into", "onto", "over", "under",
    "after", "before", "about", "because", "through", "between", "during", "only",
    "other", "some", "such", "more", "most", "very", "just", "also", "than", "then",
    "does", "did", "done", "being", "para", "como", "mais", "com", "uma", "por",
    "que", "nao", "dos", "das", "sobre", "entre", "oder", "eine", "einer", "einem",
    "nicht", "auch", "sind", "wird", "aber", "nach", "noch", "durch", "pero", "este",
    "esta", "muy", "sus", "los", "las", "del",
}


def lemma_inflections(lemma: str) -> set:
    w = lemma.lower()
    forms = {w, w + "s", w + "es", w + "ed", w + "d", w + "ing", w + "er", w + "est"}
    if w in IRREG_FORMS:
        forms.update(IRREG_FORMS[w])
    if len(w) >= 3 and w.endswith("e"):
        stem = w[:-1]
        forms.update({stem + "ing", stem + "ed", stem + "er", stem + "est", w + "r", w + "st"})
    if len(w) >= 3 and w.endswith("y") and w[-2] not in "aeiou":
        stem = w[:-1]
        forms.update({stem + "ies", stem + "ied", stem + "ier", stem + "iest"})
    if (
        len(w) >= 3
        and w[-1] not in "aeiouwxy"
        and w[-2] in "aeiou"
        and w[-3] not in "aeiou"
    ):
        dbl = w + w[-1]
        forms.update({dbl + "ing", dbl + "ed", dbl + "er", dbl + "est"})
    return forms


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
    mero_syms = {"#m", "#s", "#p", "%m", "%s", "%p"}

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
            w_cnt = int(parts[3], 16)
            words = []
            idx = 4
            for _ in range(w_cnt):
                w = parts[idx].replace("_", " ")
                words.append(w)
                idx += 2
            p_cnt = int(parts[idx])
            idx += 1
            hypers, hypos, ants, sims, meros = [], [], [], [], []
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
                elif sym in ("&", "$"):
                    sims.append(t_id)
                elif sym in mero_syms:
                    meros.append(t_id)
                idx += 4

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
                "pos": pcode,
                "en_words": words,
                "pt_words": [],
                "pt_gloss": "",
                "gloss": gloss,
                "examples": clean_exs,
                "hypers": hypers,
                "hypos": hypos,
                "ants": ants,
                "sims": sims,
                "meros": meros,
            }
            for w in words:
                lemma_to_synsets[(w.lower(), pcode)].append(syn_id)

    # Link OpenWordNet-PT (CC-BY-4.0) lemmas AND native PT definitions by PWN30 offset.
    pt_linked = 0
    pt_defs = 0
    if pt_tab.is_file():
        for line in pt_tab.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 3:
                continue
            kind = cols[1].strip()
            raw_id = cols[0].strip()
            off, _, pc = raw_id.partition("-")
            if pc == "s":
                pc = "a"
            sid = f"{off}-{pc}"
            rec = synsets.get(sid)
            if rec is None:
                continue
            val = cols[2].strip()
            if kind == "lemma":
                w = val.replace("_", " ")
                if w and len(w) >= 2 and not w.isdigit():
                    rec["pt_words"].append(w)
                    pt_linked += 1
            elif kind == "def" and val and not rec["pt_gloss"]:
                rec["pt_gloss"] = val[:220]
                pt_defs += 1

    # Strict inflection-based target word matching (zero derivational false hits).
    inflection_cache: Dict[str, set] = {}

    def find_target_span_exact(ex: str, lemma: str) -> Optional[Tuple[List[str], int]]:
        low_lem = lemma.lower()
        if " " in low_lem or len(low_lem) < 2:
            return None
        forms = inflection_cache.get(low_lem)
        if forms is None:
            forms = lemma_inflections(low_lem)
            inflection_cache[low_lem] = forms
        toks = ex.split()
        for idx, t in enumerate(toks):
            clean = re.sub(r"[^a-zA-Z]", "", t).lower()
            if clean in forms:
                return toks, idx
        return None

    def is_internal_val_lemma(lemma: str) -> bool:
        h = int(hashlib.blake2b(lemma.encode("utf-8"), digest_size=4).hexdigest(), 16)
        return (h % 10) == 0

    sub_examples_kept = 0
    poly_train: List[Dict[str, List[Tuple[List[str], int, str]]]] = []
    val_unseen_nv: Dict[Tuple[str, str], Dict[str, List[Tuple[List[str], int]]]] = {}
    val_seen_nv: Dict[Tuple[str, str], Dict[str, List[Tuple[List[str], int]]]] = {}

    for (lem, pcode), sids in lemma_to_synsets.items():
        if pcode not in ("n", "v") or " " in lem or len(lem) < 2 or len(sids) < 2:
            continue
        is_val = is_internal_val_lemma(lem)
        per_syn_nat: Dict[str, List[Tuple[List[str], int]]] = {}
        per_syn_all: Dict[str, List[Tuple[List[str], int, str]]] = {}

        for sid in sids:
            rec = synsets[sid]
            gloss_txt = rec["gloss"][:220]
            if not gloss_txt:
                continue
            nat_hits: List[Tuple[List[str], int]] = []
            for ex in rec["examples"]:
                hit = find_target_span_exact(ex, lem)
                if hit is not None:
                    nat_hits.append(hit)
                else:
                    en_syns = [w for w in rec["en_words"] if w.lower() != lem and " " not in w and len(w) >= 3]
                    for sw in en_syns[:2]:
                        sh = find_target_span_exact(ex, sw)
                        if sh is not None:
                            s_toks, s_idx = sh
                            orig_tok = s_toks[s_idx]
                            lead = re.match(r"^[^a-zA-Z]*", orig_tok).group(0)
                            trail = re.search(r"[^a-zA-Z]*$", orig_tok).group(0)
                            core = re.sub(r"[^a-zA-Z]", "", orig_tok)
                            rep = lem.capitalize() if (core and core[0].isupper()) else lem
                            new_toks = list(s_toks)
                            new_toks[s_idx] = lead + rep + trail
                            new_sent = " ".join(new_toks)
                            ns = norm_sent(new_sent)
                            if ns and ns not in wic_exact and not any(g in wic_grams for g in sixgrams(new_sent)):
                                per_syn_all.setdefault(sid, []).append((new_toks, s_idx, gloss_txt))
                                sub_examples_kept += 1
                                break
            if nat_hits:
                per_syn_nat[sid] = nat_hits
                for nt, ni in nat_hits:
                    per_syn_all.setdefault(sid, []).append((nt, ni, gloss_txt))

            # Gloss-as-context view for EVERY synset of polysemous N/V lemmas (fail-closed deduped).
            g_toks = [lem, ":"] + gloss_txt.split()[:64]
            g_txt = " ".join(g_toks)
            g_ns = norm_sent(g_txt)
            if g_ns and g_ns not in wic_exact and not any(g in wic_grams for g in sixgrams(g_txt)):
                per_syn_all.setdefault(sid, []).append((g_toks, 0, gloss_txt))

        if len(per_syn_all) < 2:
            continue

        if is_val:
            if len(per_syn_nat) >= 2:
                val_unseen_nv[(lem, pcode)] = per_syn_nat
        else:
            if len(per_syn_nat) >= 2 and any(len(v) >= 3 for v in per_syn_nat.values()):
                held_nat: Dict[str, List[Tuple[List[str], int]]] = {}
                trimmed_all: Dict[str, List[Tuple[List[str], int, str]]] = {}
                for sid, entries in per_syn_all.items():
                    nat_list = per_syn_nat.get(sid, [])
                    if len(nat_list) >= 3:
                        held = nat_list[-1]
                        held_nat[sid] = [held]
                        held_s = " ".join(held[0])
                        kept_e = [e for e in entries if " ".join(e[0]) != held_s]
                        if kept_e:
                            trimmed_all[sid] = kept_e
                    else:
                        trimmed_all[sid] = entries
                if len(held_nat) >= 1 and len(trimmed_all) >= 2:
                    for sid, nlist in per_syn_nat.items():
                        if sid not in held_nat and nlist:
                            held_nat[sid] = [nlist[0]]
                            break
                    if len(held_nat) >= 2:
                        val_seen_nv[(lem, pcode)] = held_nat
                poly_train.append(trimmed_all)
            else:
                poly_train.append(per_syn_all)

    # Verify post-filter ZERO WiC overlap across ALL natural AND substituted training sentences!
    post_overlap = 0
    for rec in synsets.values():
        for ex in rec["examples"]:
            if norm_sent(ex) in wic_exact or any(g in wic_grams for g in sixgrams(ex)):
                post_overlap += 1
    for group in poly_train:
        for entries in group.values():
            for toks, _, _ in entries:
                s_txt = " ".join(toks)
                if norm_sent(s_txt) in wic_exact or any(g in wic_grams for g in sixgrams(s_txt)):
                    post_overlap += 1
    assert post_overlap == 0, f"FAIL-CLOSED: {post_overlap} WiC overlap examples remained!"

    # Build rich multilingual lexical, indirect-antonym (&-cluster), meronym, and anchored taxonomy pools.
    syn_en: List[Tuple[str, str]] = []
    syn_pt: List[Tuple[str, str]] = []
    sim_en_pt: List[Tuple[str, str]] = []
    cross_en_pt: List[Tuple[str, str]] = []
    lemma_gloss_en: List[Tuple[str, str]] = []
    lemma_gloss_pt: List[Tuple[str, str]] = []
    ant_en: List[Tuple[str, str]] = []
    ant_pt: List[Tuple[str, str]] = []
    mero_en_pt: List[Tuple[str, str]] = []
    tax_en: List[Tuple[str, str, str, str]] = []
    tax_pt: List[Tuple[str, str, str, str]] = []
    close_rel_set: set = set()

    def add_close(a: str, b: str) -> None:
        la, lb = a.lower(), b.lower()
        if la != lb:
            close_rel_set.add((la, lb))
            close_rel_set.add((lb, la))

    adj_sim_nbrs: Dict[str, set] = defaultdict(set)
    for sid, rec in synsets.items():
        if rec["pos"] == "a":
            for tid in rec["sims"]:
                if tid in synsets:
                    adj_sim_nbrs[sid].add(tid)
                    adj_sim_nbrs[tid].add(sid)

    for sid, rec in synsets.items():
        en_w = [w for w in rec["en_words"] if len(w) >= 2][:4]
        pt_w = [w for w in rec["pt_words"] if len(w) >= 2][:4]
        gloss = rec["gloss"][:220]
        pt_gloss = rec["pt_gloss"] or gloss

        if gloss:
            for ew in en_w[:2]:
                lemma_gloss_en.append((ew, gloss))
        if pt_gloss:
            for pw in pt_w[:2]:
                lemma_gloss_pt.append((pw, pt_gloss))

        for i in range(len(en_w)):
            for j in range(i + 1, len(en_w)):
                syn_en.append((en_w[i], en_w[j]))
                add_close(en_w[i], en_w[j])
        for i in range(len(pt_w)):
            for j in range(i + 1, len(pt_w)):
                syn_pt.append((pt_w[i], pt_w[j]))
                add_close(pt_w[i], pt_w[j])
        if en_w and pt_w:
            for ew in en_w[:2]:
                for pw in pt_w[:2]:
                    cross_en_pt.append((ew, pw))

        sim_en_cands: List[str] = []
        sim_pt_cands: List[str] = []
        for tid in rec["sims"]:
            trec = synsets.get(tid)
            if trec is None:
                continue
            for tw in trec["en_words"][:2]:
                if len(tw) >= 2:
                    sim_en_cands.append(tw)
                    for ew in en_w[:2]:
                        if ew.lower() != tw.lower():
                            sim_en_pt.append((ew, tw))
                            add_close(ew, tw)
            for tw in trec["pt_words"][:2]:
                if len(tw) >= 2:
                    sim_pt_cands.append(tw)
                    for pw in pt_w[:2]:
                        if pw.lower() != tw.lower():
                            sim_en_pt.append((pw, tw))
                            add_close(pw, tw)

        ant_targets = set(rec["ants"])
        if rec["pos"] == "a":
            for nbr_id in adj_sim_nbrs.get(sid, ()):
                ant_targets.update(synsets[nbr_id]["ants"])
        for aid in list(ant_targets)[:6]:
            arec = synsets.get(aid)
            if arec is None:
                continue
            a_en = [w for w in arec["en_words"] if len(w) >= 2][:3]
            a_pt = [w for w in arec["pt_words"] if len(w) >= 2][:3]
            for ew in en_w[:3]:
                for aw in a_en:
                    if ew.lower() != aw.lower():
                        ant_en.append((ew, aw))
            for pw in pt_w[:2]:
                for aw in a_pt[:2]:
                    if pw.lower() != aw.lower():
                        ant_pt.append((pw, aw))
            if rec["pos"] == "a":
                for nbr_id in list(adj_sim_nbrs.get(aid, ()))[:3]:
                    nrec = synsets.get(nbr_id)
                    if nrec is None:
                        continue
                    for ew in en_w[:2]:
                        for aw in nrec["en_words"][:2]:
                            if len(aw) >= 2 and ew.lower() != aw.lower():
                                ant_en.append((ew, aw))

        for mid in rec["meros"][:4]:
            mrec = synsets.get(mid)
            if mrec is None:
                continue
            for ew in en_w[:2]:
                for mw in mrec["en_words"][:2]:
                    if len(mw) >= 2 and ew.lower() != mw.lower():
                        mero_en_pt.append((ew, mw))
            for pw in pt_w[:2]:
                for mw in mrec["pt_words"][:2]:
                    if len(mw) >= 2 and pw.lower() != mw.lower():
                        mero_en_pt.append((pw, mw))

        hyp_en = [w for hid in rec["hypers"][:2] if hid in synsets for w in synsets[hid]["en_words"][:2] if len(w) >= 2]
        hyp_pt = [w for hid in rec["hypers"][:2] if hid in synsets for w in synsets[hid]["pt_words"][:2] if len(w) >= 2]
        for hw in hyp_en:
            for ew in en_w[:2]:
                add_close(ew, hw)
        for hw in hyp_pt:
            for pw in pt_w[:2]:
                add_close(pw, hw)
        if en_w and hyp_en and len(rec["hypers"]) >= 1:
            p_rec = synsets.get(rec["hypers"][0])
            co_en = []
            if p_rec is not None:
                for chid in p_rec["hypos"][:8]:
                    if chid != sid and chid in synsets:
                        co_en.extend([w for w in synsets[chid]["en_words"][:1] if len(w) >= 2])
            syn_cands_en = [w for w in en_w[1:] + sim_en_cands if w.lower() != en_w[0].lower()]
            if syn_cands_en and co_en:
                tax_en.append((en_w[0], syn_cands_en[0], hyp_en[0], co_en[0]))
        if pt_w and hyp_pt and len(rec["hypers"]) >= 1:
            p_rec = synsets.get(rec["hypers"][0])
            co_pt = []
            if p_rec is not None:
                for chid in p_rec["hypos"][:8]:
                    if chid != sid and chid in synsets:
                        co_pt.extend([w for w in synsets[chid]["pt_words"][:1] if len(w) >= 2])
            syn_cands_pt = [w for w in pt_w[1:] + sim_pt_cands if w.lower() != pt_w[0].lower()]
            if syn_cands_pt and co_pt:
                tax_pt.append((pt_w[0], syn_cands_pt[0], hyp_pt[0], co_pt[0]))

    print(
        f"[wordnet-v2] synsets={len(synsets)} pt_linked={pt_linked} pt_defs={pt_defs} | "
        f"nat_kept={kept_examples} sub_kept={sub_examples_kept} wic_excluded={excluded_examples} post_overlap={post_overlap}",
        flush=True,
    )
    print(
        f"[wordnet-v2] poly_nv_tr={len(poly_train)} val_unseen_nv={len(val_unseen_nv)} val_seen_nv={len(val_seen_nv)} | "
        f"syn_en={len(syn_en)} syn_pt={len(syn_pt)} sim={len(sim_en_pt)} en_pt={len(cross_en_pt)} "
        f"gl_en={len(lemma_gloss_en)} gl_pt={len(lemma_gloss_pt)} ant_en={len(ant_en)} ant_pt={len(ant_pt)} "
        f"mero={len(mero_en_pt)} tax_en={len(tax_en)} tax_pt={len(tax_pt)}",
        flush=True,
    )
    return {
        "synsets": synsets,
        "poly_train": poly_train,
        "val_unseen_nv": list(val_unseen_nv.values()),
        "val_seen_nv": list(val_seen_nv.values()),
        "syn_en": syn_en,
        "syn_pt": syn_pt,
        "sim_en_pt": sim_en_pt,
        "cross_en_pt": cross_en_pt,
        "lemma_gloss_en": lemma_gloss_en,
        "lemma_gloss_pt": lemma_gloss_pt,
        "ant_en": ant_en,
        "ant_pt": ant_pt,
        "mero_en_pt": mero_en_pt,
        "tax_en": tax_en,
        "tax_pt": tax_pt,
        "close_rel_set": close_rel_set,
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
        c_mask = valid & x.ne(BOS_ID) & x.ne(EOS_ID)
        empty_row = ~c_mask.any(dim=1)
        if empty_row.any():
            c_mask[empty_row, 0] = True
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


def make_single_mask_span_ids(
    tok: RealizerBpeTokenizer,
    toks: Sequence[str],
    word_idx: int,
) -> Tuple[List[int], Tuple[int, int]]:
    """Replaces the target word span [s, e) with a single [MASK_ID] token (no length leak)."""
    ids, spans = tok.encode_with_word_spans(toks)
    s, e = spans[min(word_idx, len(spans) - 1)]
    if e > s and s < len(ids):
        new_ids = ids[:s] + [MASK_ID] + ids[e:]
        return new_ids[:MAX_SEQ_LEN], (s, min(s + 1, MAX_SEQ_LEN))
    return ids, (s, e)


@torch.no_grad()
def encode_wic_blended(
    model: ContextualTextEncoderV2,
    tok: RealizerBpeTokenizer,
    items: Sequence[Tuple[Sequence[str], int]],
    device: torch.device,
    mask_blend: float = 0.35,
    abtt: Optional[Dict] = None,
) -> np.ndarray:
    """Encodes word spans as L2-norm((1 - alpha) * z_unmasked + alpha * z_single_mask)."""
    unm_seqs, unm_spans = [], []
    msk_seqs, msk_spans = [], []
    for words, widx in items:
        id_u, sp_u = tok.encode_with_word_spans(words)
        unm_seqs.append(id_u)
        unm_spans.append(sp_u[min(widx, len(sp_u) - 1)])
        if mask_blend > 0.0:
            id_m, sp_m = make_single_mask_span_ids(tok, words, widx)
            msk_seqs.append(id_m)
            msk_spans.append(sp_m)

    def _run(seqs, spans):
        outs = []
        for i in range(0, len(seqs), 256):
            x = torch.from_numpy(pad_batch_ids(seqs[i : i + 256])).to(device)
            sp = torch.tensor(spans[i : i + 256], dtype=torch.long, device=device)
            outs.append(model.encode_tok_spans_raw(x, sp).cpu().numpy())
        return np.concatenate(outs, axis=0)

    z_u = _run(unm_seqs, unm_spans)
    if mask_blend <= 0.0:
        z = z_u
    else:
        z_m = _run(msk_seqs, msk_spans)
        comb = (1.0 - mask_blend) * z_u + mask_blend * z_m
        norms = np.linalg.norm(comb, axis=-1, keepdims=True)
        z = comb / np.maximum(norms, 1e-6)
    if abtt is not None:
        z = apply_abtt_np(z, abtt["tok_mean"], abtt["tok_pcs"])
    return z


@torch.no_grad()
def calibrate_wic_threshold_internal(
    model: ContextualTextEncoderV2,
    tok: RealizerBpeTokenizer,
    wn: Dict,
    device: torch.device,
    abtt: Optional[Dict] = None,
    mask_blend: float = 0.35,
    max_pairs: int = 2400,
) -> Tuple[float, float]:
    """Calibrates WiC threshold on balanced 50% seen / 50% unseen N/V (max 1 pos + 1 neg/lemma)
    using the variance-weighted Gaussian midpoint."""
    model.eval()
    rng = random.Random(2026)

    def _collect(pool):
        pos_l, neg_l = [], []
        for per_syn in pool:
            sids = list(per_syn.keys())
            pos_sids = [s for s in sids if len(per_syn[s]) >= 2]
            if pos_sids:
                ps = rng.choice(pos_sids)
                a, b = rng.sample(per_syn[ps], 2)
                pos_l.append((a, b))
            if len(sids) >= 2:
                s1, s2 = rng.sample(sids, 2)
                neg_l.append((rng.choice(per_syn[s1]), rng.choice(per_syn[s2])))
        return pos_l, neg_l

    pos_u, neg_u = _collect(wn["val_unseen_nv"])
    pos_s, neg_s = _collect(wn["val_seen_nv"])
    rng.shuffle(pos_u); rng.shuffle(neg_u)
    rng.shuffle(pos_s); rng.shuffle(neg_s)

    half_target = max_pairs // 4
    n_u = min(half_target, len(pos_u), len(neg_u))
    n_s = min(half_target, len(pos_s), len(neg_s))
    if n_u + n_s < 20:
        return 0.50, 0.50

    pairs = (
        [(a, b, True) for a, b in pos_u[:n_u]]
        + [(a, b, False) for a, b in neg_u[:n_u]]
        + [(a, b, True) for a, b in pos_s[:n_s]]
        + [(a, b, False) for a, b in neg_s[:n_s]]
    )
    items = [item for a, b, _ in pairs for item in (a, b)]
    v = encode_wic_blended(model, tok, items, device, mask_blend=mask_blend, abtt=abtt)
    cos = (v[0::2] * v[1::2]).sum(axis=1)
    y = np.asarray([1 if g else 0 for _, _, g in pairs], dtype=np.int32)

    pos_c = cos[y == 1]
    neg_c = cos[y == 0]
    mu_p, sd_p = float(pos_c.mean()), max(float(pos_c.std()), 1e-4)
    mu_n, sd_n = float(neg_c.mean()), max(float(neg_c.std()), 1e-4)
    mid_thr = float((mu_p * sd_n + mu_n * sd_p) / (sd_p + sd_n))
    mid_acc = float(((cos >= mid_thr).astype(np.int32) == y).mean())
    return mid_thr, mid_acc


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
    mask_blend: float = 0.35,
) -> Dict:
    """Strictly read-only held-out evaluation on WiC dev and SimLex-999 EN/PT."""
    model.eval()
    items = [item for r in wic_rows for item in ((r["toks1"], r["idx1"]), (r["toks2"], r["idx2"]))]
    wv = encode_wic_blended(model, tok, items, device, mask_blend=mask_blend, abtt=abtt)
    cos = (wv[0::2] * wv[1::2]).sum(axis=1)
    y = np.asarray([1 if r["gold"] else 0 for r in wic_rows], dtype=np.int32)
    thr = fixed_thr if fixed_thr is not None else float(np.median(cos))
    wic_acc = float(((cos >= thr).astype(np.int32) == y).mean())
    oracle_acc = max(
        float(((cos >= t).astype(np.int32) == y).mean()) for t in np.linspace(-0.1, 0.95, 106)
    )
    wic_pos_mean = float(cos[y == 1].mean())
    wic_neg_mean = float(cos[y == 0].mean())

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

def infonce_sym_tau(a: torch.Tensor, b: torch.Tensor, tau: float = 0.12) -> torch.Tensor:
    logits = (a.float() @ b.float().T) / tau
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def attract_hard_neg_loss(a: torch.Tensor, b: torch.Tensor, margin: float = 0.55) -> torch.Tensor:
    sim = a.float() @ b.float().T
    n = sim.shape[0]
    pos = sim.diag()
    mask_eye = torch.eye(n, dtype=torch.bool, device=sim.device)
    hardest_neg = sim.masked_fill(mask_eye, -1e4).max(dim=1).values
    return F.relu(margin + hardest_neg - pos).mean()


def repel_margin_loss(
    a: torch.Tensor,
    b: torch.Tensor,
    margin: float = 0.45,
    ceil: float = -0.20,
) -> torch.Tensor:
    sim = a.float() @ b.float().T
    n = sim.shape[0]
    neg_d = sim.diag()
    mask_eye = torch.eye(n, dtype=torch.bool, device=sim.device)
    # Closest unrelated in-batch word acts as reference anchor (Attract-Repel style).
    closest_inb = sim.masked_fill(mask_eye, -1e4).max(dim=1).values
    return F.relu(margin + neg_d - closest_inb).mean() + F.relu(neg_d - ceil).mean()


def multipos_supcon(z: torch.Tensor, sense_ids: torch.Tensor, tau: float = 0.08) -> torch.Tensor:
    sim = (z.float() @ z.float().T) / tau
    n = sim.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=sim.device)
    pos_mask = sense_ids[:, None].eq(sense_ids[None, :]) & (~eye)
    logits = sim.masked_fill(eye, -1e9)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos_cnt = pos_mask.float().sum(dim=1)
    valid = pos_cnt > 0
    if not valid.any():
        return z.sum() * 0.0
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_cnt.clamp_min(1.0)
    return -mean_log_pos[valid].mean()


def jitter_target_surface(toks: Sequence[str], idx: int, rng: random.Random) -> List[str]:
    if rng.random() >= 0.15 or idx >= len(toks):
        return list(toks)
    out = list(toks)
    w = out[idx]
    if w and w[0].islower() and rng.random() < 0.65:
        out[idx] = w[0].upper() + w[1:]
    elif w.isalpha() and len(w) >= 3 and w.islower():
        out[idx] = w + ("es" if w.endswith(("s", "x", "z", "ch", "sh")) else "s")
    return out


def build_stage2_grouped_wic_batch(
    tok: RealizerBpeTokenizer,
    wn: Dict,
    n_groups: int,
    rng: random.Random,
    device: torch.device,
):
    """Samples G polysemous N/V lemmas x 2 competing senses x 2 views (= 4*G rows)."""
    polys = wn["poly_train"]
    unm_seqs, unm_spans = [], []
    msk_seqs, msk_spans = [], []
    gl_seqs = []
    sense_ids = []
    next_sid = 0
    for _ in range(n_groups):
        per_syn = polys[rng.randrange(len(polys))]
        sids = list(per_syn.keys())
        s1, s2 = rng.sample(sids, 2)
        for sid in (s1, s2):
            entries = per_syn[sid]
            if len(entries) >= 2:
                chosen = rng.sample(entries, 2)
            else:
                chosen = [entries[0], entries[0]]
            gid = next_sid
            next_sid += 1
            for t_raw, idx, gloss in chosen:
                toks = jitter_target_surface(t_raw, idx, rng)
                id_u, sp_u = tok.encode_with_word_spans(toks)
                id_m, sp_m = make_single_mask_span_ids(tok, toks, idx)
                unm_seqs.append(id_u)
                unm_spans.append(sp_u[min(idx, len(sp_u) - 1)])
                msk_seqs.append(id_m)
                msk_spans.append(sp_m)
                gl_seqs.append([BOS_ID] + tok.encode(gloss[:220])[:100] + [EOS_ID])
                sense_ids.append(gid)
    return (
        torch.from_numpy(pad_batch_ids(unm_seqs)).to(device, non_blocking=True),
        torch.tensor(unm_spans, dtype=torch.long, device=device),
        torch.from_numpy(pad_batch_ids(msk_seqs)).to(device, non_blocking=True),
        torch.tensor(msk_spans, dtype=torch.long, device=device),
        torch.from_numpy(pad_batch_ids(gl_seqs)).to(device, non_blocking=True),
        torch.tensor(sense_ids, dtype=torch.long, device=device),
    )


def mine_prose_assoc_pairs(
    tok: RealizerBpeTokenizer,
    mx_cpu: np.ndarray,
    close_rel_set: set,
    n_pairs: int,
    rng: random.Random,
) -> List[Tuple[str, str]]:
    """Mines co-occurring content-word pairs from MLM replay that are NOT close WN relations."""
    out: List[Tuple[str, str]] = []
    n_rows = mx_cpu.shape[0]
    for r in range(n_rows):
        if len(out) >= n_pairs:
            break
        row = mx_cpu[r]
        txt = tok.decode([int(t) for t in row[:96] if t >= BYTE_BASE_ID])
        words = [
            w.lower()
            for w in re.findall(r"[A-Za-zÀ-ÿ]{4,18}", txt)
            if w.lower() not in PROSE_STOPWORDS
        ]
        uniq = list(dict.fromkeys(words))
        if len(uniq) < 2:
            continue
        w1, w2 = rng.sample(uniq, 2)
        if w1 != w2 and (w1, w2) not in close_rel_set:
            out.append((w1, w2))
    return out


def build_tax_tuples(
    tok: RealizerBpeTokenizer,
    pool: Sequence[Tuple[str, str, str, str]],
    n: int,
    rng: random.Random,
    device: torch.device,
):
    chosen = [pool[rng.randrange(len(pool))] for _ in range(n)]
    enc = lambda col: torch.from_numpy(
        pad_batch_ids([([BOS_ID] + tok.encode(row[col])[:48] + [EOS_ID]) for row in chosen])
    ).to(device, non_blocking=True)
    return enc(0), enc(1), enc(2), enc(3)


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
    ap.add_argument("--stage2-backbone-lr", type=float, default=6e-5)
    ap.add_argument("--stage2-head-lr", type=float, default=2e-4)
    ap.add_argument("--stage2-dropout", type=float, default=0.10)
    ap.add_argument("--wic-mask-blend", type=float, default=0.35)
    ap.add_argument("--abtt-k", type=int, default=0)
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
        lang_cnt = 0
        for txt in iter_jsonl_texts(vp):
            val_texts.append(txt[:512])
            lang_cnt += 1
            if lang_cnt >= 256:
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

    # ---------------- STAGE 2: Grouped Same-Lemma WiC + Attract-Repel ----------------
    if args.stage2_steps > 0:
        raw_model.set_dropout(args.stage2_dropout)
        backbone_decay, backbone_nodecay = [], []
        head_decay, head_nodecay = [], []
        for name, p in raw_model.named_parameters():
            if not p.requires_grad:
                continue
            is_head = (
                name.startswith("layers.4.")
                or name.startswith("layers.5.")
                or name.startswith("final_norm.")
                or name.startswith("sent_proj.")
                or name.startswith("tok_proj.")
                or name.startswith("vis_proj.")
            )
            is_decay = p.ndim >= 2
            if is_head:
                (head_decay if is_decay else head_nodecay).append(p)
            else:
                (backbone_decay if is_decay else backbone_nodecay).append(p)

        opt2 = torch.optim.AdamW(
            [
                {"params": backbone_decay, "lr": args.stage2_backbone_lr, "base_lr": args.stage2_backbone_lr, "weight_decay": 0.05},
                {"params": backbone_nodecay, "lr": args.stage2_backbone_lr, "base_lr": args.stage2_backbone_lr, "weight_decay": 0.0},
                {"params": head_decay, "lr": args.stage2_head_lr, "base_lr": args.stage2_head_lr, "weight_decay": 0.05},
                {"params": head_nodecay, "lr": args.stage2_head_lr, "base_lr": args.stage2_head_lr, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.98),
        )
        warmup2 = min(400, max(5, args.stage2_steps // 10))
        s2_bs = args.stage2_batch_size
        n_groups = max(8, s2_bs // 4)
        half_bs = max(32, s2_bs // 2)
        t_s2 = time.time()
        log_every = 25 if args.smoke_only else 200
        eval_every = 1000 if not args.smoke_only else args.stage2_steps
        sums = defaultdict(float)
        cnt = 0
        best_int_acc = -1.0
        best_step = 0
        best_state = None
        w_blend = float(args.wic_mask_blend)

        print(
            f"[stage2-v2] start steps={args.stage2_steps} G={n_groups} (4G={4*n_groups}) "
            f"lr_bb={args.stage2_backbone_lr} lr_hd={args.stage2_head_lr} drop={args.stage2_dropout} "
            f"wic_mask_blend={w_blend}",
            flush=True,
        )
        for step in range(1, args.stage2_steps + 1):
            if step <= warmup2:
                mult = step / warmup2
            else:
                prog = (step - warmup2) / max(1, args.stage2_steps - warmup2)
                mult = 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt2.param_groups:
                pg["lr"] = pg["base_lr"] * mult

            raw_model.train()
            opt2.zero_grad(set_to_none=True)

            # 1. Grouped same-lemma WiC batch: G x 2 senses x 2 views = 4G rows
            u_x, u_sp, m_x, m_sp, gl_x, sids = build_stage2_grouped_wic_batch(
                tok, wn, n_groups, rng_py, device
            )
            # 2. Multilingual Attract-Repel + same-anchor taxonomy + meronyms + MLM replay
            se_a, se_b = build_pair_tensors(tok, wn["syn_en"], half_bs, rng_py, device)
            sp_a, sp_b = build_pair_tensors(tok, wn["syn_pt"], half_bs, rng_py, device)
            sm_a, sm_b = build_pair_tensors(tok, wn["sim_en_pt"], half_bs, rng_py, device)
            ce_a, ce_b = build_pair_tensors(tok, wn["cross_en_pt"], half_bs, rng_py, device)
            lge_a, lge_b = build_pair_tensors(tok, wn["lemma_gloss_en"], half_bs, rng_py, device)
            lgp_a, lgp_b = build_pair_tensors(tok, wn["lemma_gloss_pt"], half_bs, rng_py, device)
            ant_pool_batch = [
                wn["ant_en"][rng_py.randrange(len(wn["ant_en"]))]
                for _ in range(max(16, half_bs * 3 // 4))
            ] + [
                wn["ant_pt"][rng_py.randrange(len(wn["ant_pt"]))]
                for _ in range(max(16, half_bs // 4))
            ]
            an_a, an_b = build_pair_tensors(tok, ant_pool_batch, len(ant_pool_batch), rng_py, device)

            # MLM replay + online prose de-association mining
            mx, my = sample_mlm_batch(tr_data, max(32, s2_bs // 2), MAX_SEQ_LEN, 0.20, rng_np, device)
            prose_assoc = mine_prose_assoc_pairs(tok, mx.cpu().numpy(), wn["close_rel_set"], max(16, half_bs // 2), rng_py)
            mero_pick = [wn["mero_en_pt"][rng_py.randrange(len(wn["mero_en_pt"]))] for _ in range(max(16, half_bs // 2))]
            assoc_pool = mero_pick + prose_assoc
            as_a, as_b = build_pair_tensors(tok, assoc_pool, len(assoc_pool), rng_py, device)

            tx_en = build_tax_tuples(tok, wn["tax_en"], max(16, half_bs // 2), rng_py, device)
            tx_pt = build_tax_tuples(tok, wn["tax_pt"], max(16, half_bs // 2), rng_py, device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                # --- WiC grouped multi-sense + cross-view invariance ---
                z_u = raw_model.encode_tok_spans_raw(u_x, u_sp)
                z_m = raw_model.encode_tok_spans_raw(m_x, m_sp)
                z_b = F.normalize((1.0 - w_blend) * z_u + w_blend * z_m, dim=-1, eps=1e-6)
                z_gl = raw_model.encode_sent_raw(gl_x)

                # Multi-positive span <-> gloss InfoNCE (competing sense of SAME lemma in denom!)
                l_sg = infonce_sym_tau(z_b, z_gl, tau=0.08)
                l_sup = multipos_supcon(z_b, sids, tau=0.08)
                # Explicit same-lemma pairwise margin over [G, 4, D]: (s1v0, s1v1, s2v0, s2v1)
                zg = z_b.view(n_groups, 4, -1)
                c_pos = 0.5 * ((zg[:, 0] * zg[:, 1]).sum(-1) + (zg[:, 2] * zg[:, 3]).sum(-1))
                c_neg = 0.25 * (
                    (zg[:, 0] * zg[:, 2]).sum(-1)
                    + (zg[:, 0] * zg[:, 3]).sum(-1)
                    + (zg[:, 1] * zg[:, 2]).sum(-1)
                    + (zg[:, 1] * zg[:, 3]).sum(-1)
                )
                l_wmar = (
                    F.relu(0.65 - c_pos).pow(2).mean()
                    + F.relu(c_neg - 0.15).pow(2).mean()
                    + F.softplus((c_neg - c_pos + 0.30) * 10.0).mean()
                )
                l_xview = (1.0 - (z_u * z_m).sum(dim=-1)).mean()
                l_wic = 0.7 * l_sg + 0.7 * l_sup + 0.8 * l_wmar + 0.3 * l_xview

                # --- Multilingual Attract-Repel + Same-Anchor Taxonomy + De-Association ---
                za_se, zb_se = raw_model.encode_sent_raw(se_a), raw_model.encode_sent_raw(se_b)
                za_sp, zb_sp = raw_model.encode_sent_raw(sp_a), raw_model.encode_sent_raw(sp_b)
                za_sm, zb_sm = raw_model.encode_sent_raw(sm_a), raw_model.encode_sent_raw(sm_b)
                za_ce, zb_ce = raw_model.encode_sent_raw(ce_a), raw_model.encode_sent_raw(ce_b)
                za_ge, zb_ge = raw_model.encode_sent_raw(lge_a), raw_model.encode_sent_raw(lge_b)
                za_gp, zb_gp = raw_model.encode_sent_raw(lgp_a), raw_model.encode_sent_raw(lgp_b)

                l_att = (
                    0.18 * (infonce_sym_tau(za_se, zb_se, 0.12) + attract_hard_neg_loss(za_se, zb_se, 0.55))
                    + 0.18 * (infonce_sym_tau(za_sp, zb_sp, 0.12) + attract_hard_neg_loss(za_sp, zb_sp, 0.55))
                    + 0.16 * (infonce_sym_tau(za_sm, zb_sm, 0.12) + attract_hard_neg_loss(za_sm, zb_sm, 0.50))
                    + 0.18 * infonce_sym_tau(za_ce, zb_ce, 0.12)
                    + 0.15 * infonce_sym_tau(za_ge, zb_ge, 0.10)
                    + 0.15 * infonce_sym_tau(za_gp, zb_gp, 0.10)
                )

                za_an, zb_an = raw_model.encode_sent_raw(an_a), raw_model.encode_sent_raw(an_b)
                l_ant = repel_margin_loss(za_an, zb_an, margin=0.45, ceil=-0.20)

                za_as, zb_as = raw_model.encode_sent_raw(as_a), raw_model.encode_sent_raw(as_b)
                l_assoc = repel_margin_loss(za_as, zb_as, margin=0.25, ceil=0.10)

                def _tax_loss(tup):
                    ta, ts, th, tc = tup
                    ea = raw_model.encode_sent_raw(ta)
                    es = raw_model.encode_sent_raw(ts)
                    eh = raw_model.encode_sent_raw(th)
                    ec = raw_model.encode_sent_raw(tc)
                    cs = (ea * es).sum(-1)
                    ch = (ea * eh).sum(-1)
                    cc = (ea * ec).sum(-1)
                    return F.relu(0.15 - (cs - ch)).mean() + F.relu(0.15 - (ch - cc)).mean()

                l_tax = 0.5 * (_tax_loss(tx_en) + _tax_loss(tx_pt))
                l_sim = 1.0 * l_att + 0.8 * l_ant + 0.4 * l_assoc + 0.6 * l_tax

                l_mlm = raw_model.forward_mlm_loss(mx, my)
                loss = 1.0 * l_wic + 1.2 * l_sim + 0.25 * l_mlm

            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"NaN/Inf in Stage 2 v2 at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt2.step()

            sums["loss"] += float(loss.item())
            sums["wic"] += float(l_wic.item())
            sums["wmar"] += float(l_wmar.item())
            sums["att"] += float(l_att.item())
            sums["ant"] += float(l_ant.item())
            sums["assoc"] += float(l_assoc.item())
            sums["tax"] += float(l_tax.item())
            sums["mlm"] += float(l_mlm.item())
            cnt += 1

            if step % log_every == 0 or step == args.stage2_steps:
                dt = time.time() - t_s2
                print(
                    f"[stage2-v2] step {step}/{args.stage2_steps} loss={sums['loss']/cnt:.4f} "
                    f"(wic={sums['wic']/cnt:.3f} wm={sums['wmar']/cnt:.3f} att={sums['att']/cnt:.3f} "
                    f"ant={sums['ant']/cnt:.3f} asc={sums['assoc']/cnt:.3f} tax={sums['tax']/cnt:.3f} "
                    f"mlm={sums['mlm']/cnt:.3f}) lr_m={mult:.3f} elapsed={dt:.1f}s",
                    flush=True,
                )
                sums.clear()
                cnt = 0

            if step % eval_every == 0 or step == args.stage2_steps:
                thr_int, acc_int = calibrate_wic_threshold_internal(
                    raw_model, tok, wn, device, abtt=None, mask_blend=w_blend
                )
                ev = eval_readonly_benchmarks(
                    raw_model, tok, wic_rows, simlex_en, simlex_pt, device,
                    abtt=None, fixed_thr=thr_int, mask_blend=w_blend,
                )
                print(
                    f"[stage2-eval] step={step} int_val_acc={acc_int*100:.2f}%(thr={thr_int:.3f}) | "
                    f"RO_WiC={ev['wic_acc']*100:.2f}%(oracle={ev['wic_oracle_acc']*100:.2f}%, "
                    f"pos={ev['wic_pos_mean']:.3f}, neg={ev['wic_neg_mean']:.3f}) | "
                    f"RO_SL_EN={ev['simlex_en_rho']:.4f} RO_SL_PT={ev['simlex_pt_rho']:.4f}",
                    flush=True,
                )
                # Strictly select best checkpoint using internal validation ONLY (never read-only evals).
                if acc_int >= best_int_acc:
                    best_int_acc = acc_int
                    best_step = step
                    best_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}

        raw_model.set_dropout(0.0)
        if best_state is not None and best_step != args.stage2_steps:
            raw_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            print(f"[stage2-v2] restored best int_val checkpoint from step={best_step} (int_val={best_int_acc*100:.2f}%)", flush=True)

    # Copy sent_proj -> vis_proj so M146-2 starts cleanly aligned.
    with torch.no_grad():
        raw_model.vis_proj.weight.copy_(raw_model.sent_proj.weight)

    w_blend = float(args.wic_mask_blend)
    thr_raw, acc_int_raw = calibrate_wic_threshold_internal(
        raw_model, tok, wn, device, abtt=None, mask_blend=w_blend
    )
    ev_raw = eval_readonly_benchmarks(
        raw_model, tok, wic_rows, simlex_en, simlex_pt, device,
        abtt=None, fixed_thr=thr_raw, mask_blend=w_blend,
    )
    print(
        f"[final-raw]  int_val={acc_int_raw*100:.2f}%(thr={thr_raw:.3f}) | "
        f"RO_WiC={ev_raw['wic_acc']*100:.2f}%(oracle={ev_raw['wic_oracle_acc']*100:.2f}%) | "
        f"RO_SL_EN={ev_raw['simlex_en_rho']:.4f} RO_SL_PT={ev_raw['simlex_pt_rho']:.4f}",
        flush=True,
    )

    abtt = None
    thr_abtt, acc_int_abtt, ev_abtt = thr_raw, acc_int_raw, ev_raw
    used_abtt_k = 0
    if args.abtt_k > 0:
        cand_abtt = fit_abtt(raw_model, tok, val_texts, device, k=args.abtt_k)
        cand_thr, cand_int = calibrate_wic_threshold_internal(
            raw_model, tok, wn, device, abtt=cand_abtt, mask_blend=w_blend
        )
        cand_ev = eval_readonly_benchmarks(
            raw_model, tok, wic_rows, simlex_en, simlex_pt, device,
            abtt=cand_abtt, fixed_thr=cand_thr, mask_blend=w_blend,
        )
        print(
            f"[final-abtt] k={args.abtt_k} int_val={cand_int*100:.2f}%(thr={cand_thr:.3f}) | "
            f"RO_WiC={cand_ev['wic_acc']*100:.2f}%(oracle={cand_ev['wic_oracle_acc']*100:.2f}%) | "
            f"RO_SL_EN={cand_ev['simlex_en_rho']:.4f} RO_SL_PT={cand_ev['simlex_pt_rho']:.4f}",
            flush=True,
        )
        if cand_int > acc_int_raw:
            abtt, thr_abtt, acc_int_abtt, ev_abtt = cand_abtt, cand_thr, cand_int, cand_ev
            used_abtt_k = args.abtt_k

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
        "variant": "s2fix_attract_repel_grouped_wic",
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
            "exclude_eos_from_sent_pool": True,
        },
        "params": n_params,
        "wic_mask_blend": w_blend,
        "bpe_sha256": hashlib.sha256(args.bpe_json.read_bytes()).hexdigest(),
        "nrfp32_sha256": hashlib.sha256(nrfp_out.read_bytes()).hexdigest(),
        "wic_excluded_examples": wn["wic_excluded"],
        "post_filter_wic_overlap": wn["post_overlap"],
        "internal_val_wic_thr_raw": thr_raw,
        "internal_val_wic_thr_abtt": thr_abtt,
        "readonly_eval_raw": ev_raw,
        "readonly_eval_abtt": ev_abtt,
        "abtt_k": used_abtt_k,
        "abtt_sent_mean": abtt["sent_mean"].tolist() if abtt is not None else [],
        "abtt_sent_pcs": abtt["sent_pcs"].tolist() if abtt is not None else [],
        "abtt_tok_mean": abtt["tok_mean"].tolist() if abtt is not None else [],
        "abtt_tok_pcs": abtt["tok_pcs"].tolist() if abtt is not None else [],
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
