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
        self.vis_proj = nn.Linear(d_model, dim, bias=False)
        # Stage-2 v4 (MirrorWiC arXiv:2109.09237): Top-4 layer average + RMSNorm + dropout + linear projection.
        # Keeps h_L6 directly anchored by l_mlm + l_sim while giving WSD lexical-syntactic diversity.
        self.tok_tap_norm = RmsNorm(d_model, rms_eps)
        self.tok_proj = nn.Linear(d_model, dim, bias=False)
        self.tok_dropout = 0.20

        cos, sin = build_rope_cache(max_seq_len, self.head_dim, rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def set_dropout(self, p: float) -> None:
        for layer in self.layers:
            layer.dropout = float(p)
        self.tok_dropout = float(max(0.0, min(0.4, p * 2.0)))

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Embedding) and m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()

    def forward_hidden_all(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # input_ids: [B, L] -> (h_final, h_tok_tap, pad_valid)
        pad_valid = input_ids.ne(PAD_ID)
        attn_mask = pad_valid[:, None, None, :]
        h = self.token_embed(input_ids)
        taps: List[torch.Tensor] = []
        n_l = len(self.layers)
        for li, layer in enumerate(self.layers):
            h = layer(h, self.rope_cos, self.rope_sin, attn_mask)
            if li >= n_l - 4:
                taps.append(h)
        h_final = self.final_norm(h)
        h_mix = (sum(t.float() for t in taps) / float(len(taps))).to(h.dtype)
        h_tok = self.tok_tap_norm(h_mix)
        return h_final, h_tok, pad_valid

    def forward_hidden(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_final, _, pad_valid = self.forward_hidden_all(input_ids)
        return h_final, pad_valid

    def project_tok_swiglu(self, pooled: torch.Tensor) -> torch.Tensor:
        if self.training and self.tok_dropout > 0.0:
            pooled = F.dropout(pooled, p=self.tok_dropout, training=True)
        out = self.tok_proj(pooled)
        return F.normalize(out.float(), dim=-1, eps=1e-6)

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
        # Mean pool over content tokens (positions 1..L, excluding BOS/EOS/PAD).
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
        _, h_tok, _ = self.forward_hidden_all(input_ids)
        b, l, _ = h_tok.shape
        pos = torch.arange(l, device=h_tok.device).view(1, l)
        s = spans[:, 0:1]
        e = spans[:, 1:2]
        mask = (pos >= s) & (pos < e)
        empty = ~mask.any(dim=1)
        if empty.any():
            mask[empty, 0] = True
        denom = mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (h_tok.float() * mask.unsqueeze(-1).float()).sum(dim=1) / denom
        return self.project_tok_swiglu(pooled.to(h_tok.dtype))

    def encode_sent_and_tok(
        self, input_ids: torch.Tensor, spans: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_final, h_tok, pad_valid = self.forward_hidden_all(input_ids)
        b, l, _ = h_final.shape
        content_mask = pad_valid & input_ids.ne(BOS_ID) & input_ids.ne(EOS_ID)
        empty_row = ~content_mask.any(dim=1)
        if empty_row.any():
            content_mask[empty_row, 0] = True
        c_den = content_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        s_pool = (h_final.float() * content_mask.unsqueeze(-1).float()).sum(dim=1) / c_den
        sent_z = F.normalize(self.sent_proj(s_pool.to(h_final.dtype)).float(), dim=-1, eps=1e-6)

        pos = torch.arange(l, device=h_tok.device).view(1, l)
        t_mask = (pos >= spans[:, 0:1]) & (pos < spans[:, 1:2])
        t_empty = ~t_mask.any(dim=1)
        if t_empty.any():
            t_mask[t_empty, 0] = True
        t_den = t_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        t_pool = (h_tok.float() * t_mask.unsqueeze(-1).float()).sum(dim=1) / t_den
        tok_z = self.project_tok_swiglu(t_pool.to(h_tok.dtype))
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
    "does", "did", "done", "being", "para", "como", "mais", "menos", "com", "uma",
    "por", "que", "nao", "não", "dos", "das", "sobre", "entre", "muito", "muita",
    "muitos", "muitas", "quando", "onde", "porque", "depois", "antes", "ainda",
    "mesmo", "mesma", "outro", "outra", "outros", "outras", "todos", "todas",
    "cada", "pode", "podem", "foram", "estava", "estão", "tinha", "tinham", "disse",
    "pelo", "pela", "pelos", "pelas", "isso", "esse", "essa", "esses", "essas",
    "este", "esta", "estes", "estas", "aqui", "então", "também", "sempre", "nunca",
    "oder", "eine", "einer", "einem", "nicht", "auch", "sind", "wird", "aber",
    "nach", "noch", "durch", "pero", "muy", "sus", "los", "las", "del",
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
                "lexfn": int(parts[1]),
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

    # Parse WordNet 3.0 index.{noun,verb,adj,adv} for official sense_rank & tagsense_cnt.
    sense_rank: Dict[Tuple[str, str, str], int] = {}
    tagsense_cnt: Dict[Tuple[str, str], int] = {}
    ordered_sids: Dict[Tuple[str, str], List[str]] = {}
    pos_prio = {"n": 4, "v": 3, "a": 2, "r": 1}
    for pname, pcode in pos_map.items():
        ip = wn_dir / f"index.{pname}"
        if not ip.is_file():
            raise FileNotFoundError(f"missing WordNet index file: {ip}")
        for line in ip.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line or line.startswith(" "):
                continue
            parts = line.split()
            if len(parts) < 6:
                continue
            lem = parts[0].replace("_", " ").lower()
            if parts[1] != pcode:
                continue
            try:
                syn_cnt = int(parts[2])
                p_cnt = int(parts[3])
                tsc_idx = 4 + p_cnt + 1
                tsc = int(parts[tsc_idx])
                offs = parts[tsc_idx + 1 : tsc_idx + 1 + syn_cnt]
            except (ValueError, IndexError):
                continue
            sids_ord = []
            for r_i, off in enumerate(offs):
                sid = f"{off}-{pcode}"
                if sid in synsets:
                    sense_rank[(lem, pcode, sid)] = r_i
                    sids_ord.append(sid)
            if sids_ord:
                tagsense_cnt[(lem, pcode)] = tsc
                ordered_sids[(lem, pcode)] = sids_ord

    # Dominant POS & deterministic primary synset per EN word (matching hydrate.rs).
    en_word_sids: Dict[str, List[Tuple[str, str, int, int]]] = defaultdict(list)
    for (lem, pcode), sids_ord in ordered_sids.items():
        if " " in lem or len(lem) < 2:
            continue
        tsc = tagsense_cnt.get((lem, pcode), 0)
        en_word_sids[lem].append((sids_ord[0], pcode, tsc, pos_prio.get(pcode, 0)))

    primary_sid_en: Dict[str, str] = {}
    dominant_pos_en: Dict[str, str] = {}
    for w, cands in en_word_sids.items():
        cands.sort(key=lambda t: (t[2], t[3]), reverse=True)
        primary_sid_en[w] = cands[0][0]
        dominant_pos_en[w] = cands[0][1]

    _pt_tok_re = re.compile(r"^[a-zA-ZÀ-ÿ-]+$")

    def valid_pt_lex(w: str) -> bool:
        pl = w.strip().lower()
        if not (2 <= len(pl) <= 28):
            return False
        toks = pl.split()
        if not (1 <= len(toks) <= 3):
            return False
        return all(len(t) >= 1 and bool(_pt_tok_re.match(t)) for t in toks)

    # True SemCor attestation per synset (fixes (head_tsc, -head_rk) hijacking).
    syn_att: Dict[str, Tuple[int, int, int]] = {}
    for sid, rec in synsets.items():
        pcode = rec["pos"]
        en_w = rec["en_words"]
        head_lem = en_w[0].lower() if en_w else ""
        head_rk = sense_rank.get((head_lem, pcode, sid), 99)
        head_tsc = tagsense_cnt.get((head_lem, pcode), 0)
        attested_en_cnt = sum(
            1 for ew in en_w if sense_rank.get((ew.lower(), pcode, sid), 99) < tagsense_cnt.get((ew.lower(), pcode), 0)
        )
        any_rk0_att = any(
            sense_rank.get((ew.lower(), pcode, sid), 99) == 0 and tagsense_cnt.get((ew.lower(), pcode), 0) > 0
            for ew in en_w
        )
        best_att = 3 if (head_rk == 0 and head_tsc > 0) else (2 if any_rk0_att else (1 if attested_en_cnt > 0 else 0))
        syn_att[sid] = (best_att, -head_rk, min(attested_en_cnt, 4))

    # Dominant synset per PT word ordered by true SemCor attestation.
    pt_word_cands: Dict[str, List[Tuple[int, int, int, int, int, int, str]]] = defaultdict(list)
    for sid, rec in synsets.items():
        pcode = rec["pos"]
        best_att, neg_head_rk, att_cnt = syn_att[sid]
        pr = pos_prio.get(pcode, 0)
        for pt_idx, pw in enumerate(rec["pt_words"]):
            pl = pw.strip().lower()
            if not valid_pt_lex(pl):
                continue
            pt_word_cands[pl].append((best_att, neg_head_rk, 1 if pt_idx == 0 else 0, att_cnt, pr, -pt_idx, sid))

    primary_sid_pt: Dict[str, str] = {}
    pt_rank_map: Dict[Tuple[str, str], int] = {}
    pt_best_att: Dict[str, int] = {}
    for pw, cands in pt_word_cands.items():
        cands.sort(reverse=True)
        seen_s = set()
        rk_i = 0
        for item in cands:
            s = item[6]
            if s in seen_s:
                continue
            seen_s.add(s)
            if rk_i == 0:
                primary_sid_pt[pw] = s
                pt_best_att[pw] = item[0]
            pt_rank_map[(pw, s)] = rk_i
            rk_i += 1

    def is_dominant_pt(w: str, sid: str) -> bool:
        pl = w.strip().lower()
        if not valid_pt_lex(pl):
            return False
        if pt_rank_map.get((pl, sid), 99) > 1:
            return False
        if syn_att[sid][0] == 0 and pt_best_att.get(pl, 0) >= 2:
            return False
        return True

    def is_dominant_en(w: str, sid: str, pcode: str) -> bool:
        wl = w.lower()
        if " " in wl or len(wl) < 2:
            return False
        rk = sense_rank.get((wl, pcode, sid), 99)
        if rk > 1:
            return False
        tsc = tagsense_cnt.get((wl, pcode), 0)
        dom_p = dominant_pos_en.get(wl)
        if dom_p is not None and pcode != dom_p and tsc == 0:
            return False
        # Reject tagged-0 minor-POS homographs if another POS exists with tagsense_cnt > 0.
        if tsc == 0 and any(tagsense_cnt.get((wl, op), 0) > 0 for op in ("n", "v", "a", "r") if op != pcode):
            return False
        return True

    def build_clean_profile(sid: str, exclude_word: Optional[str] = None, pt_mode: bool = False) -> str:
        rec = synsets[sid]
        excl = exclude_word.strip().lower() if exclude_word else None
        use_native_pt = bool(pt_mode and rec["pt_gloss"])
        raw_g = rec["pt_gloss"] if use_native_pt else rec["gloss"]
        clause = raw_g.split(";")[0].strip()[:150]
        if not clause:
            clause = raw_g[:150]
        pool_w = rec["pt_words"] if (pt_mode and rec["pt_words"]) else rec["en_words"]
        alts = []
        alts_low = set()
        for w in pool_w:
            wl = w.strip().lower()
            if excl and wl == excl:
                continue
            if wl not in alts_low:
                alts.append(w)
                alts_low.add(wl)
            if len(alts) >= 4:
                break
        hyps = []
        hyps_low = set()
        for hid in rec["hypers"][:3]:
            hrec = synsets.get(hid)
            if not hrec:
                continue
            hw_list = hrec["pt_words"] if (pt_mode and hrec["pt_words"]) else hrec["en_words"]
            if hw_list:
                hw = hw_list[0]
                hwl = hw.strip().lower()
                if hwl != excl and hwl not in hyps_low:
                    hyps.append(hw)
                    hyps_low.add(hwl)
        if not hyps:
            for tid in rec["sims"][:2]:
                trec = synsets.get(tid)
                if not trec:
                    continue
                tw_list = trec["pt_words"] if (pt_mode and trec["pt_words"]) else trec["en_words"]
                if tw_list:
                    tw = tw_list[0]
                    twl = tw.strip().lower()
                    if twl != excl and twl not in hyps_low:
                        hyps.append(tw)
                        hyps_low.add(twl)
        parts = [clause]
        syn_lbl = "sinônimos: " if use_native_pt else "synonyms: "
        hyp_lbl = "tipo de: " if use_native_pt else "type of: "
        if alts:
            parts.append(syn_lbl + ", ".join(alts))
        if hyps:
            parts.append(hyp_lbl + ", ".join(hyps))
        txt = "; ".join(parts)
        # Fail-closed guard against any accidental WiC dev 6-gram overlap.
        ns = norm_sent(txt)
        if ns in wic_exact or any(g in wic_grams for g in sixgrams(txt)):
            return clause
        return txt

    profile_en_cache: Dict[str, str] = {}
    profile_pt_cache: Dict[str, str] = {}
    for sid in synsets:
        profile_en_cache[sid] = build_clean_profile(sid, exclude_word=None, pt_mode=False)
        profile_pt_cache[sid] = build_clean_profile(sid, exclude_word=None, pt_mode=True)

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
    poly_train: List[Tuple[str, str, Dict[str, List[Tuple[List[str], int]]]]] = []
    val_unseen_nv: List[Tuple[str, str, Dict[str, List[Tuple[List[str], int]]]]] = []
    val_seen_nv: List[Tuple[str, str, Dict[str, List[Tuple[List[str], int]]]]] = []
    cands_nv: Dict[Tuple[str, str], List[str]] = {}
    bem_train: List[Tuple[str, str, str, List[str], int]] = []

    for (lem, pcode), sids_ord in ordered_sids.items():
        if pcode not in ("n", "v") or " " in lem or len(lem) < 2 or len(sids_ord) < 2:
            continue
        cands_nv[(lem, pcode)] = sids_ord
        is_val = is_internal_val_lemma(lem)
        per_syn_nat: Dict[str, List[Tuple[List[str], int]]] = {}
        seen_masked_train: set = set()

        for sid in sids_ord:
            rec = synsets[sid]
            nat_hits: List[Tuple[List[str], int]] = []
            seen_sents: set = set()
            for ex in rec["examples"]:
                hit = find_target_span_exact(ex, lem)
                if hit is not None:
                    s_txt = " ".join(hit[0])
                    if s_txt not in seen_sents:
                        seen_sents.add(s_txt)
                        nat_hits.append(hit)
                elif not is_val:
                    # NEVER apply cross-lemma synonym substitution into val_unseen_nv (prevents template leak!).
                    en_syns = [w for w in rec["en_words"] if w.lower() != lem and " " not in w and len(w) >= 3]
                    for sw in en_syns:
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
                            if (
                                ns
                                and new_sent not in seen_sents
                                and ns not in wic_exact
                                and not any(g in wic_grams for g in sixgrams(new_sent))
                            ):
                                seen_sents.add(new_sent)
                                nat_hits.append((new_toks, s_idx))
                                sub_examples_kept += 1
                                break
            if nat_hits:
                per_syn_nat[sid] = nat_hits

        if not per_syn_nat:
            continue

        if is_val:
            if len(per_syn_nat) >= 2:
                val_unseen_nv.append((lem, pcode, per_syn_nat))
        else:
            held_nat: Dict[str, List[Tuple[List[str], int]]] = {}
            trimmed_nat: Dict[str, List[Tuple[List[str], int]]] = {}
            for sid, nlist in per_syn_nat.items():
                if len(nlist) >= 4:
                    # Hold out 2 raw examples so val_seen_nv actually contributes positive pairs!
                    held_nat[sid] = nlist[-2:]
                    trimmed_nat[sid] = nlist[:-2]
                elif len(nlist) == 3:
                    held_nat[sid] = [nlist[-1]]
                    trimmed_nat[sid] = nlist[:-1]
                else:
                    trimmed_nat[sid] = nlist
            if len(per_syn_nat) >= 2 and any(len(v) >= 2 for v in held_nat.values()):
                for sid, nlist in per_syn_nat.items():
                    if sid not in held_nat and nlist:
                        held_nat[sid] = [nlist[0]]
                        break
                if len(held_nat) >= 2:
                    val_seen_nv.append((lem, pcode, held_nat))

            if len(trimmed_nat) >= 2:
                poly_train.append((lem, pcode, trimmed_nat))
            for sid, nlist in trimmed_nat.items():
                for toks, idx in nlist:
                    bem_train.append((lem, pcode, sid, toks, idx))
                    _ = seen_masked_train

    # --- Ingest permissive Princeton WordNet 3.0 Gloss Corpus (WordNet-3.0-glosstag) ---
    # 100% BSD-like Princeton license; ~330k manual + ~118k auto sense-tagged tokens!
    glosstag_dir = wn_dir.parent / "wordnet30_glosstag/WordNet-3.0/glosstag/merged"
    gt_added = 0
    gt_skipped_wic = 0
    gt_skipped_val = 0
    if glosstag_dir.is_dir():
        import xml.etree.ElementTree as ET
        sk_to_sid: Dict[str, str] = {}
        # Build lookup from (lemma, pos) -> synset dict merge map
        train_map: Dict[Tuple[str, str], Dict[str, List[Tuple[List[str], int]]]] = {
            (lem, pcode): dict(per_syn) for lem, pcode, per_syn in poly_train
        }
        val_unseen_lemmas = {(lem, pcode) for lem, pcode, _ in val_unseen_nv}
        # Track raw masked template signatures of val_unseen_nv to guarantee 0% template leak!
        val_masked_sigs: set = set()
        for _, _, psyn in val_unseen_nv:
            for entries in psyn.values():
                for toks, idx in entries:
                    sig_t = [t.lower() if i != idx else "<tgt>" for i, t in enumerate(toks)]
                    val_masked_sigs.add(" ".join(sig_t))

        for fname, default_p in (("noun.xml", "n"), ("verb.xml", "v")):
            fpath = glosstag_dir / fname
            if not fpath.is_file():
                continue
            for _ev, elem in ET.iterparse(str(fpath), events=("end",)):
                if elem.tag != "synset":
                    continue
                sid_xml = elem.attrib.get("id", "")
                p_xml = elem.attrib.get("pos", default_p)
                if not sid_xml or p_xml not in ("n", "v"):
                    elem.clear()
                    continue
                ofs = elem.attrib.get("ofs", "")
                canon_sid = f"{ofs}-{p_xml}" if ofs else sid_xml
                # Map sense keys inside this synset to canon_sid
                for sk_el in elem.findall("./keys/sk"):
                    if sk_el.text:
                        sk_to_sid[sk_el.text.strip()] = canon_sid
                elem.clear()

        for fname in ("noun.xml", "verb.xml", "adj.xml", "adv.xml"):
            fpath = glosstag_dir / fname
            if not fpath.is_file():
                continue
            for _ev, elem in ET.iterparse(str(fpath), events=("end",)):
                if elem.tag != "synset":
                    continue
                wsd_gloss = elem.find("./gloss[@desc='wsd']")
                if wsd_gloss is None:
                    elem.clear()
                    continue
                for seg in list(wsd_gloss):
                    if seg.tag not in ("def", "ex"):
                        continue
                    toks: List[str] = []
                    tagged: List[Tuple[int, str, str, str, str]] = []  # (idx, lem, pcode, sid, tag_kind)
                    for wf in seg.iter("wf"):
                        t_kind = wf.attrib.get("tag", "")
                        # Extract clean visible surface text (tail of child <id> or wf.text).
                        id_els = wf.findall("id")
                        if id_els:
                            raw_txt = (id_els[-1].tail or "").strip()
                        else:
                            raw_txt = (wf.text or "").strip()
                        if not raw_txt:
                            continue
                        w_idx = len(toks)
                        toks.append(raw_txt)
                        if t_kind in ("man", "auto") and len(id_els) == 1:
                            sk = id_els[0].attrib.get("sk", "").strip()
                            lem_raw = id_els[0].attrib.get("lemma", "").strip().lower().replace("_", " ")
                            if not sk or not lem_raw or " " in lem_raw or len(lem_raw) < 2:
                                continue
                            # Sense-key POS digit: 1=n, 2=v
                            sk_parts = sk.split("%")
                            if len(sk_parts) != 2 or not sk_parts[1]:
                                continue
                            p_dig = sk_parts[1][0]
                            pcode = "n" if p_dig == "1" else ("v" if p_dig == "2" else "")
                            if not pcode:
                                continue
                            target_sid = sk_to_sid.get(sk)
                            if not target_sid:
                                continue
                            if (lem_raw, pcode) in cands_nv:
                                tagged.append((w_idx, lem_raw, pcode, target_sid, t_kind))
                    if len(toks) < 4 or len(toks) > 64 or not tagged:
                        continue
                    s_txt = " ".join(toks)
                    ns = norm_sent(s_txt)
                    if not ns or ns in wic_exact or any(g in wic_grams for g in sixgrams(s_txt)):
                        gt_skipped_wic += 1
                        continue
                    for w_idx, lem_raw, pcode, target_sid, _t_kind in tagged:
                        if (lem_raw, pcode) in val_unseen_lemmas or is_internal_val_lemma(lem_raw):
                            gt_skipped_val += 1
                            continue
                        sig_t = [t.lower() if i != w_idx else "<tgt>" for i, t in enumerate(toks)]
                        if " ".join(sig_t) in val_masked_sigs:
                            gt_skipped_val += 1
                            continue
                        d_map = train_map.setdefault((lem_raw, pcode), {})
                        lst = d_map.setdefault(target_sid, [])
                        # Cap per-synset glosstag entries at 18 so ultra-common words don't dominate.
                        # 3-tuple marks glosstag gloss-tagged source for cross-style positive pairing.
                        if len(lst) < 18:
                            lst.append((toks, w_idx, True))
                            bem_train.append((lem_raw, pcode, target_sid, toks, w_idx))
                            gt_added += 1
                elem.clear()

        poly_train = [
            (lem, pcode, per_syn)
            for (lem, pcode), per_syn in train_map.items()
            if len(per_syn) >= 2
        ]
        print(
            f"[glosstag-v4] added={gt_added} skipped_wic={gt_skipped_wic} skipped_val={gt_skipped_val} "
            f"poly_train_merged={len(poly_train)} bem_train_merged={len(bem_train)}",
            flush=True,
        )

    # Track synsets with >= 1 positive training occurrence to eliminate BEM dead-negative cone!
    active_bem_sids: Dict[Tuple[str, str], List[str]] = {}
    for lem, pcode, per_syn in poly_train:
        active_bem_sids[(lem, pcode)] = sorted(per_syn.keys())

    # Scrub & assert 0% masked-template leak between poly_train/bem_train and val_unseen_nv!
    val_unseen_sigs: set = set()
    for _, _, psyn in val_unseen_nv:
        for entries in psyn.values():
            for toks, idx in entries:
                sig_t = [t.lower() if i != idx else "<tgt>" for i, t in enumerate(toks)]
                val_unseen_sigs.add(" ".join(sig_t))
    scrubbed_sub = 0
    clean_poly_train = []
    for lem, pcode, psyn in poly_train:
        new_psyn = {}
        for sid, entries in psyn.items():
            kept = []
            for entry in entries:
                toks, idx = entry[0], entry[1]
                sig_t = [t.lower() if i != idx else "<tgt>" for i, t in enumerate(toks)]
                if " ".join(sig_t) in val_unseen_sigs:
                    scrubbed_sub += 1
                else:
                    kept.append(entry)
            if kept:
                new_psyn[sid] = kept
        if len(new_psyn) >= 2:
            clean_poly_train.append((lem, pcode, new_psyn))
    poly_train = clean_poly_train
    bem_train = [
        item for item in bem_train
        if " ".join(t.lower() if i != item[4] else "<tgt>" for i, t in enumerate(item[3])) not in val_unseen_sigs
    ]
    tr_overlap = 0
    for _, _, psyn in poly_train:
        for entries in psyn.values():
            for entry in entries:
                toks, idx = entry[0], entry[1]
                sig_t = [t.lower() if i != idx else "<tgt>" for i, t in enumerate(toks)]
                if " ".join(sig_t) in val_unseen_sigs:
                    tr_overlap += 1
    assert tr_overlap == 0, f"FAIL-CLOSED: {tr_overlap} masked templates leaked into val_unseen_nv!"
    active_bem_sids = {
        (lem, pcode): sorted(per_syn.keys()) for lem, pcode, per_syn in poly_train
    }
    print(f"[val-scrub] scrubbed_sub_leaks={scrubbed_sub} post_val_template_overlap={tr_overlap}", flush=True)

    # Verify post-filter ZERO WiC overlap across ALL natural AND substituted training sentences!
    post_overlap = 0
    for rec in synsets.values():
        for ex in rec["examples"]:
            if norm_sent(ex) in wic_exact or any(g in wic_grams for g in sixgrams(ex)):
                post_overlap += 1
    for _, _, _, toks, _ in bem_train:
        s_txt = " ".join(toks)
        if norm_sent(s_txt) in wic_exact or any(g in wic_grams for g in sixgrams(s_txt)):
            post_overlap += 1
    assert post_overlap == 0, f"FAIL-CLOSED: {post_overlap} WiC overlap examples remained!"

    # Build CLEAN single-word dominant-sense lexical pools (zero MWE waste, zero minor-POS slang).
    syn_en: List[Tuple[str, str]] = []
    syn_pt: List[Tuple[str, str]] = []
    sim_en: List[Tuple[str, str]] = []
    sim_pt: List[Tuple[str, str]] = []
    cross_en_pt: List[Tuple[str, str]] = []
    cross_en_pt_by_pos: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    hyp_en_1: List[Tuple[str, str]] = []
    hyp_en_1_wup: List[float] = []
    hyp_pt_1: List[Tuple[str, str]] = []
    hyp_pt_1_wup: List[float] = []
    cohyp_en: List[Tuple[str, str]] = []
    cohyp_en_wup: List[float] = []
    cohyp_pt: List[Tuple[str, str]] = []
    cohyp_pt_wup: List[float] = []
    ant_en: List[Tuple[str, str]] = []
    ant_pt: List[Tuple[str, str]] = []
    mero_en: List[Tuple[str, str]] = []
    mero_pt: List[Tuple[str, str]] = []
    prof_syn_en: List[Tuple[str, str]] = []
    prof_hyp_en: List[Tuple[str, str]] = []
    tax_en: List[Tuple[str, str, str, str]] = []
    tax_pt: List[Tuple[str, str, str, str]] = []
    close_rel_set: set = set()

    # Fast cached ancestor-depth table for continuous Wu-Palmer similarity.
    _anc_cache: Dict[str, Dict[str, int]] = {}
    _depth_cache: Dict[str, int] = {}

    def _get_anc_depths(sid: str) -> Dict[str, int]:
        cached = _anc_cache.get(sid)
        if cached is not None:
            return cached
        dists: Dict[str, int] = {sid: 0}
        frontier = [sid]
        step = 0
        while frontier and step < 18:
            step += 1
            nxt = []
            for cur in frontier:
                crec = synsets.get(cur)
                if not crec:
                    continue
                for h in crec["hypers"][:2]:
                    if h in synsets and h not in dists:
                        dists[h] = step
                        nxt.append(h)
            frontier = nxt
        max_d = max(dists.values()) if dists else 0
        _anc_cache[sid] = dists
        _depth_cache[sid] = max_d + 1
        return dists

    def wup_sim(s1: str, s2: str) -> float:
        if s1 == s2:
            return 1.0
        a1 = _get_anc_depths(s1)
        a2 = _get_anc_depths(s2)
        d1 = _depth_cache[s1]
        d2 = _depth_cache[s2]
        common = set(a1.keys()) & set(a2.keys())
        if not common:
            return 0.0
        # Highest-depth LCS approximated by largest ancestor depth to root.
        best_lcs_d = 0
        for c in common:
            cd = _depth_cache.get(c)
            if cd is None:
                cd = max(_get_anc_depths(c).values()) + 1
            if cd > best_lcs_d:
                best_lcs_d = cd
        return min(1.0, (2.0 * best_lcs_d) / max(d1 + d2, 1))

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
        pcode = rec["pos"]
        en_dom = [w.lower() for w in rec["en_words"] if is_dominant_en(w, sid, pcode)][:4]
        pt_dom = [w.strip().lower() for w in rec["pt_words"] if is_dominant_pt(w, sid)][:4]
        pt_all = [w.strip().lower() for w in rec["pt_words"] if valid_pt_lex(w)][:4]
        # Clean single-word synonyms (dominant-sense filtered -> eliminates ('steal','buy')).
        for i in range(len(en_dom)):
            for j in range(i + 1, len(en_dom)):
                if en_dom[i] != en_dom[j]:
                    syn_en.append((en_dom[i], en_dom[j]))
                    add_close(en_dom[i], en_dom[j])
        for i in range(len(pt_dom)):
            for j in range(i + 1, len(pt_dom)):
                if pt_dom[i] != pt_dom[j]:
                    syn_pt.append((pt_dom[i], pt_dom[j]))
                    add_close(pt_dom[i], pt_dom[j])
        if en_dom and pt_dom:
            for ew in en_dom[:2]:
                for pw in pt_dom[:2]:
                    cross_en_pt.append((ew, pw))
                    cross_en_pt_by_pos[pcode].append((ew, pw, sid))

        # Similar-to (&/$)
        sim_en_cands: List[str] = []
        sim_pt_cands: List[str] = []
        for tid in rec["sims"]:
            trec = synsets.get(tid)
            if trec is None:
                continue
            for tw in trec["en_words"][:3]:
                if is_dominant_en(tw, tid, trec["pos"]):
                    tl = tw.lower()
                    sim_en_cands.append(tl)
                    for ew in en_dom[:2]:
                        if ew != tl:
                            sim_en.append((ew, tl))
                            add_close(ew, tl)
                    prof_syn_en.append((profile_en_cache[sid], profile_en_cache[tid]))
            for tw in trec["pt_words"][:2]:
                if is_dominant_pt(tw, tid):
                    tl = tw.strip().lower()
                    sim_pt_cands.append(tl)
                    for pw in pt_dom[:2]:
                        if pw != tl:
                            sim_pt.append((pw, tl))
                            add_close(pw, tl)

        # Antonyms (including indirect adj &-clusters; filter PT before slicing!)
        ant_targets = set(rec["ants"])
        if pcode == "a":
            for nbr_id in adj_sim_nbrs.get(sid, ()):
                ant_targets.update(synsets[nbr_id]["ants"])
        ant_targets_sorted = sorted(ant_targets)
        for aid in ant_targets_sorted[:6]:
            arec = synsets.get(aid)
            if arec is None:
                continue
            a_en = [w.lower() for w in arec["en_words"][:3] if is_dominant_en(w, aid, arec["pos"])]
            for ew in en_dom[:3]:
                for aw in a_en:
                    if ew != aw:
                        ant_en.append((ew, aw))
            if pcode == "a":
                for nbr_id in sorted(adj_sim_nbrs.get(aid, ()))[:3]:
                    nrec = synsets.get(nbr_id)
                    if nrec is None:
                        continue
                    for ew in en_dom[:2]:
                        for aw in nrec["en_words"][:2]:
                            if is_dominant_en(aw, nbr_id, nrec["pos"]) and ew != aw.lower():
                                ant_en.append((ew, aw.lower()))
        # Dedicated PT antonym loop: filter to PT-populated targets BEFORE slicing + indirect adj satellites.
        if pt_all:
            ant_targets_pt = [aid for aid in ant_targets_sorted if aid in synsets and synsets[aid]["pt_words"]][:8]
            for aid in ant_targets_pt:
                arec = synsets[aid]
                a_pt = [w.strip().lower() for w in arec["pt_words"][:3] if valid_pt_lex(w)]
                for pw in pt_all[:3]:
                    for aw in a_pt:
                        if pw != aw:
                            ant_pt.append((pw, aw))
                if pcode == "a":
                    nbrs_pt = [nid for nid in sorted(adj_sim_nbrs.get(aid, ())) if nid in synsets and synsets[nid]["pt_words"]][:4]
                    for nid in nbrs_pt:
                        nrec = synsets[nid]
                        n_pt = [w.strip().lower() for w in nrec["pt_words"][:3] if valid_pt_lex(w)]
                        for pw in pt_all[:3]:
                            for aw in n_pt:
                                if pw != aw:
                                    ant_pt.append((pw, aw))

        # Meronyms (relatedness != similarity!)
        for mid in rec["meros"][:4]:
            mrec = synsets.get(mid)
            if mrec is None:
                continue
            for ew in en_dom[:2]:
                for mw in mrec["en_words"][:2]:
                    if " " not in mw and len(mw) >= 2 and ew != mw.lower():
                        mero_en.append((ew, mw.lower()))
            for pw in pt_dom[:2]:
                for mw in mrec["pt_words"][:2]:
                    ml = mw.strip().lower()
                    if valid_pt_lex(ml) and pw != ml:
                        mero_pt.append((pw, ml))

        # Hypernyms & Co-hyponyms & Anchored Taxonomy tuples (with Wu-Palmer targets)
        hyp_en_items = [
            (w.lower(), hid)
            for hid in rec["hypers"][:2]
            if hid in synsets
            for w in synsets[hid]["en_words"][:2]
            if is_dominant_en(w, hid, synsets[hid]["pos"])
        ]
        hyp_pt_items = [
            (w.strip().lower(), hid)
            for hid in rec["hypers"][:2]
            if hid in synsets
            for w in synsets[hid]["pt_words"][:2]
            if is_dominant_pt(w, hid)
        ]
        hyp_en_w = [w for w, _ in hyp_en_items]
        hyp_pt_w = [w for w, _ in hyp_pt_items]
        for hid in rec["hypers"][:1]:
            if hid in synsets:
                prof_hyp_en.append((profile_en_cache[sid], profile_en_cache[hid]))
        for hw, hid in hyp_en_items:
            t_wup = max(0.38, min(0.72, 0.85 * wup_sim(sid, hid)))
            for ew in en_dom[:2]:
                if ew != hw:
                    hyp_en_1.append((ew, hw))
                    hyp_en_1_wup.append(t_wup)
                    add_close(ew, hw)
        for hw, hid in hyp_pt_items:
            t_wup = max(0.38, min(0.72, 0.85 * wup_sim(sid, hid)))
            for pw in pt_dom[:2]:
                if pw != hw:
                    hyp_pt_1.append((pw, hw))
                    hyp_pt_1_wup.append(t_wup)
                    add_close(pw, hw)
        if rec["hypers"]:
            p_rec = synsets.get(rec["hypers"][0])
            if p_rec is not None:
                co_en_list = []
                co_pt_list = []
                for chid in p_rec["hypos"][:8]:
                    if chid != sid and chid in synsets:
                        for cw in synsets[chid]["en_words"][:1]:
                            if is_dominant_en(cw, chid, synsets[chid]["pos"]):
                                co_en_list.append((cw.lower(), chid))
                        for cw in synsets[chid]["pt_words"][:1]:
                            if is_dominant_pt(cw, chid):
                                co_pt_list.append((cw.strip().lower(), chid))
                if en_dom and co_en_list:
                    cw0, chid0 = co_en_list[0]
                    if en_dom[0] != cw0:
                        cohyp_en.append((en_dom[0], cw0))
                        cohyp_en_wup.append(max(0.15, min(0.48, 0.85 * wup_sim(sid, chid0))))
                    syn_c = [w for w in en_dom[1:] + sim_en_cands if w != en_dom[0]]
                    if syn_c and hyp_en_w:
                        tax_en.append((en_dom[0], syn_c[0], hyp_en_w[0], cw0))
                if pt_dom and co_pt_list:
                    cw0, chid0 = co_pt_list[0]
                    if pt_dom[0] != cw0:
                        cohyp_pt.append((pt_dom[0], cw0))
                        cohyp_pt_wup.append(max(0.15, min(0.48, 0.85 * wup_sim(sid, chid0))))
                    syn_c = [w for w in pt_dom[1:] + sim_pt_cands if w != pt_dom[0]]
                    if syn_c and hyp_pt_w:
                        tax_pt.append((pt_dom[0], syn_c[0], hyp_pt_w[0], cw0))

    # Deduplicate and scrub antonym collisions across ALL positive/graded pools (EN & PT).
    def _pair_set(pairs):
        s = set()
        for a, b in pairs:
            s.add((a, b))
            s.add((b, a))
        return s

    ant_en_set = _pair_set(ant_en)
    ant_pt_set = _pair_set(ant_pt)
    syn_en = [p for p in syn_en if p not in ant_en_set]
    sim_en = [p for p in sim_en if p not in ant_en_set]
    hyp_en_keep = [(p, w) for p, w in zip(hyp_en_1, hyp_en_1_wup) if p not in ant_en_set]
    hyp_en_1 = [p for p, _ in hyp_en_keep]
    hyp_en_1_wup = [w for _, w in hyp_en_keep]
    cohyp_en_keep = [(p, w) for p, w in zip(cohyp_en, cohyp_en_wup) if p not in ant_en_set]
    cohyp_en = [p for p, _ in cohyp_en_keep]
    cohyp_en_wup = [w for _, w in cohyp_en_keep]

    syn_pt = [p for p in syn_pt if p not in ant_pt_set]
    sim_pt = [p for p in sim_pt if p not in ant_pt_set]
    hyp_pt_keep = [(p, w) for p, w in zip(hyp_pt_1, hyp_pt_1_wup) if p not in ant_pt_set]
    hyp_pt_1 = [p for p, _ in hyp_pt_keep]
    hyp_pt_1_wup = [w for _, w in hyp_pt_keep]
    cohyp_pt_keep = [(p, w) for p, w in zip(cohyp_pt, cohyp_pt_wup) if p not in ant_pt_set]
    cohyp_pt = [p for p, _ in cohyp_pt_keep]
    cohyp_pt_wup = [w for _, w in cohyp_pt_keep]

    assert ("steal", "buy") not in syn_en and ("buy", "steal") not in syn_en, (
        "FAIL-CLOSED: ('steal','buy') slang collision leaked into syn_en!"
    )
    assert all(p not in ant_en_set for pool in (syn_en, sim_en, hyp_en_1, cohyp_en) for p in pool), (
        "FAIL-CLOSED: EN antonym overlap remained after scrub!"
    )
    assert all(p not in ant_pt_set for pool in (syn_pt, sim_pt, hyp_pt_1, cohyp_pt) for p in pool), (
        "FAIL-CLOSED: PT antonym overlap remained after scrub!"
    )

    # Self-masked C2W profiles (zero query-word leakage) + detached-EN fallback flag for PT.
    c2w_en = [
        (w, primary_sid_en[w], build_clean_profile(primary_sid_en[w], exclude_word=w, pt_mode=False))
        for w in sorted(primary_sid_en.keys())
    ]
    c2w_pt = []
    pt_native_cnt = 0
    for w in sorted(primary_sid_pt.keys()):
        s = primary_sid_pt[w]
        is_nat = bool(synsets[s]["pt_gloss"])
        if is_nat:
            pt_native_cnt += 1
            pr = build_clean_profile(s, exclude_word=w, pt_mode=True)
        else:
            pr = build_clean_profile(s, exclude_word=None, pt_mode=False)
        c2w_pt.append((w, s, pr, is_nat))

    def _check_no_self_leak(entries, lbl_key):
        leaks = 0
        for item in entries:
            w, pr = item[0], item[2]
            is_nat = item[3] if len(item) >= 4 else True
            if not is_nat:
                continue
            if lbl_key in pr:
                sec = pr.split(lbl_key, 1)[1].split(";", 1)[0]
                toks = [t.strip().lower() for t in sec.split(",")]
                if w.lower() in toks:
                    leaks += 1
        return leaks

    en_leaks = _check_no_self_leak(c2w_en, "synonyms: ")
    pt_leaks = _check_no_self_leak(c2w_pt, "sinônimos: ")
    assert en_leaks == 0 and pt_leaks == 0, f"FAIL-CLOSED: c2w self-word leak en={en_leaks} pt={pt_leaks}"

    # PT productive-suffix buckets for morphological false-friend negatives.
    _prod_suffixes = (
        "ção", "ções", "mente", "idade", "amento", "imento", "izar", "ador",
        "adora", "ista", "oso", "osa", "ável", "ível", "ismo", "ência", "ância",
    )
    _suf_raw: Dict[str, List[str]] = defaultdict(list)
    for w in primary_sid_pt.keys():
        if " " in w or len(w) < 6:
            continue
        matched = False
        for sf in _prod_suffixes:
            if w.endswith(sf):
                _suf_raw[sf].append(w)
                matched = True
                break
        if not matched:
            _suf_raw[w[-3:]].append(w)
    pt_suffix_buckets: List[List[str]] = [ws for ws in _suf_raw.values() if len(ws) >= 8]

    def _uniq_undir(pairs):
        return len({(a, b) if a < b else (b, a) for a, b in pairs})

    pt_rk0_cnt = sum(1 for w, s in primary_sid_pt.items() if syn_att[s][1] == 0)
    pt_att2_cnt = sum(1 for w, s in primary_sid_pt.items() if syn_att[s][0] >= 2)
    print(
        f"[wordnet-v3] synsets={len(synsets)} pt_linked={pt_linked} pt_defs={pt_defs} | "
        f"nat_kept={kept_examples} sub_kept={sub_examples_kept} wic_excluded={excluded_examples} post_overlap={post_overlap}",
        flush=True,
    )
    print(
        f"[wordnet-v6-audit] c2w_en={len(c2w_en)} c2w_pt={len(c2w_pt)} "
        f"pt_native_gloss={100.0*pt_native_cnt/max(1,len(c2w_pt)):.1f}% "
        f"pt_head_rk0={100.0*pt_rk0_cnt/max(1,len(primary_sid_pt)):.1f}% "
        f"pt_att>=2={100.0*pt_att2_cnt/max(1,len(primary_sid_pt)):.1f}% "
        f"pt_suf_buckets={len(pt_suffix_buckets)} | "
        f"uniq_undir: syn_pt={_uniq_undir(syn_pt)} sim_pt={_uniq_undir(sim_pt)} "
        f"hyp_pt={_uniq_undir(hyp_pt_1)} cohyp_pt={_uniq_undir(cohyp_pt)} "
        f"ant_pt={_uniq_undir(ant_pt)} mero_pt={_uniq_undir(mero_pt)} "
        f"xling=(n:{len(cross_en_pt_by_pos['n'])},v:{len(cross_en_pt_by_pos['v'])},a:{len(cross_en_pt_by_pos['a'])}) "
        f"self_leaks=0 ant_overlaps=0",
        flush=True,
    )
    print(
        f"[wordnet-v3] poly_nat_tr={len(poly_train)} bem_tr={len(bem_train)} "
        f"val_unseen_nv={len(val_unseen_nv)} val_seen_nv={len(val_seen_nv)} | "
        f"c2w_en={len(c2w_en)} c2w_pt={len(c2w_pt)} syn_en={len(syn_en)} syn_pt={len(syn_pt)} "
        f"sim_en={len(sim_en)} sim_pt={len(sim_pt)} hyp_en={len(hyp_en_1)} hyp_pt={len(hyp_pt_1)} "
        f"cohyp_en={len(cohyp_en)} cohyp_pt={len(cohyp_pt)} en_pt={len(cross_en_pt)} "
        f"ant_en={len(ant_en)} ant_pt={len(ant_pt)} mero_en={len(mero_en)} mero_pt={len(mero_pt)} "
        f"tax_en={len(tax_en)} tax_pt={len(tax_pt)} prof_syn={len(prof_syn_en)} prof_hyp={len(prof_hyp_en)}",
        flush=True,
    )
    return {
        "synsets": synsets,
        "cands_nv": cands_nv,
        "active_bem_sids": active_bem_sids,
        "primary_sid_en": primary_sid_en,
        "primary_sid_pt": primary_sid_pt,
        "profile_en": profile_en_cache,
        "profile_pt": profile_pt_cache,
        "build_clean_profile": lambda sid, excl=None: build_clean_profile(sid, exclude_word=excl, pt_mode=False),
        "poly_train": poly_train,
        "bem_train": bem_train,
        "val_unseen_nv": val_unseen_nv,
        "val_seen_nv": val_seen_nv,
        "c2w_en": c2w_en,
        "c2w_pt": c2w_pt,
        "syn_en": syn_en,
        "syn_pt": syn_pt,
        "sim_en": sim_en,
        "sim_pt": sim_pt,
        "hyp_en_1": hyp_en_1,
        "hyp_en_1_wup": hyp_en_1_wup,
        "hyp_pt_1": hyp_pt_1,
        "hyp_pt_1_wup": hyp_pt_1_wup,
        "cohyp_en": cohyp_en,
        "cohyp_en_wup": cohyp_en_wup,
        "cohyp_pt": cohyp_pt,
        "cohyp_pt_wup": cohyp_pt_wup,
        "cross_en_pt": cross_en_pt,
        "cross_en_pt_by_pos": dict(cross_en_pt_by_pos),
        "pt_suffix_buckets": pt_suffix_buckets,
        "wup_sim": wup_sim,
        "ant_en": ant_en,
        "ant_pt": ant_pt,
        "mero_en": mero_en,
        "mero_pt": mero_pt,
        "prof_syn_en": prof_syn_en,
        "prof_hyp_en": prof_hyp_en,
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
        h, h_tok, valid = model.forward_hidden_all(x)
        c_mask = valid & x.ne(BOS_ID) & x.ne(EOS_ID)
        empty_row = ~c_mask.any(dim=1)
        if empty_row.any():
            c_mask[empty_row, 0] = True
        den = c_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        sp = (h.float() * c_mask.unsqueeze(-1).float()).sum(dim=1) / den
        sz = F.normalize(model.sent_proj(sp.to(h.dtype)).float(), dim=-1, eps=1e-6)
        sent_vecs.append(sz.cpu().numpy())

        # Sample middle content token per sentence for tok_head isotropy.
        lens = valid.sum(dim=1)
        mids = (lens // 2).clamp(min=0, max=x.shape[1] - 1)
        idx_t = torch.arange(x.shape[0], device=device)
        tp = h_tok[idx_t, mids]
        tz = model.project_tok_swiglu(tp)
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
def _score_wic_items_with_bienc(
    model: ContextualTextEncoderV2,
    tok: RealizerBpeTokenizer,
    wn: Dict,
    pair_specs: Sequence[Tuple[str, str, Sequence[str], int, Sequence[str], int, bool]],
    device: torch.device,
    mask_blend: float = 0.35,
    abtt: Optional[Dict] = None,
    bienc_beta: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (ctx_cos, sense_bienc_cos, y) matching eval.rs:score_wic_pair_components."""
    items = [item for _, _, t1, i1, t2, i2, _ in pair_specs for item in ((t1, i1), (t2, i2))]
    wv = encode_wic_blended(model, tok, items, device, mask_blend=mask_blend, abtt=abtt)
    v1, v2 = wv[0::2], wv[1::2]
    ctx_cos = (v1 * v2).sum(axis=1)
    y = np.asarray([1 if g else 0 for _, _, _, _, _, _, g in pair_specs], dtype=np.int32)

    # Deduplicate candidate profiles across all pairs and encode in one batched pass.
    cands_nv = wn["cands_nv"]
    build_prof = wn["build_clean_profile"]
    prof_key_to_idx: Dict[Tuple[str, str], int] = {}
    prof_seqs: List[List[int]] = []
    pair_cand_idxs: List[List[int]] = []
    for lem, pcode, _, _, _, _, _ in pair_specs:
        sids = cands_nv.get((lem.lower(), pcode.lower()), ())
        if len(sids) < 2:
            pair_cand_idxs.append([])
            continue
        idxs = []
        for sid in sids:
            pk = (sid, lem.lower())
            pi = prof_key_to_idx.get(pk)
            if pi is None:
                pi = len(prof_seqs)
                prof_key_to_idx[pk] = pi
                ptxt = build_prof(sid, lem.lower())
                prof_seqs.append([BOS_ID] + tok.encode(ptxt)[:96] + [EOS_ID])
            idxs.append(pi)
        pair_cand_idxs.append(idxs)

    sense_cos = ctx_cos.copy()
    if prof_seqs:
        outs = []
        for i in range(0, len(prof_seqs), 256):
            x = torch.from_numpy(pad_batch_ids(prof_seqs[i : i + 256])).to(device)
            outs.append(model.encode_sent_raw(x).cpu().numpy())
        pmat = np.concatenate(outs, axis=0)
        if abtt is not None:
            pmat = apply_abtt_np(pmat, abtt["sent_mean"], abtt["sent_pcs"])
        for i, idxs in enumerate(pair_cand_idxs):
            if len(idxs) < 2:
                continue
            g = pmat[idxs]  # [K, D]
            l1 = bienc_beta * (g @ v1[i])
            l2 = bienc_beta * (g @ v2[i])
            l1 = l1 - l1.max()
            l2 = l2 - l2.max()
            e1 = np.exp(l1)
            e2 = np.exp(l2)
            p1 = e1 / max(float(e1.sum()), 1e-8)
            p2 = e2 / max(float(e2.sum()), 1e-8)
            n1 = max(float(np.linalg.norm(p1)), 1e-8)
            n2 = max(float(np.linalg.norm(p2)), 1e-8)
            sense_cos[i] = float(np.dot(p1, p2) / (n1 * n2))
    return ctx_cos, sense_cos, y


@torch.no_grad()
def _score_wic_items_with_bienc_pre(
    model: ContextualTextEncoderV2,
    tok: RealizerBpeTokenizer,
    wn: Dict,
    pair_specs: Sequence[Tuple[str, str, Sequence[str], int, Sequence[str], int, bool]],
    v1: np.ndarray,
    v2: np.ndarray,
    device: torch.device,
    abtt: Optional[Dict] = None,
    bienc_beta: float = 10.0,
    pmat_cache: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes (ctx_cos, sense_bienc_cos, y) from pre-encoded target vectors."""
    ctx_cos = (v1 * v2).sum(axis=1)
    y = np.asarray([1 if g else 0 for _, _, _, _, _, _, g in pair_specs], dtype=np.int32)
    cands_nv = wn["cands_nv"]
    build_prof = wn["build_clean_profile"]
    if pmat_cache is not None and "pmat" in pmat_cache:
        pmat = pmat_cache["pmat"]
        pair_cand_idxs = pmat_cache["pair_cand_idxs"]
    else:
        prof_key_to_idx: Dict[Tuple[str, str], int] = {}
        prof_seqs: List[List[int]] = []
        pair_cand_idxs = []
        for lem, pcode, _, _, _, _, _ in pair_specs:
            sids = cands_nv.get((lem.lower(), pcode.lower()), ())
            if len(sids) < 2:
                pair_cand_idxs.append([])
                continue
            idxs = []
            for sid in sids:
                pk = (sid, lem.lower())
                pi = prof_key_to_idx.get(pk)
                if pi is None:
                    pi = len(prof_seqs)
                    prof_key_to_idx[pk] = pi
                    ptxt = build_prof(sid, lem.lower())
                    prof_seqs.append([BOS_ID] + tok.encode(ptxt)[:96] + [EOS_ID])
                idxs.append(pi)
            pair_cand_idxs.append(idxs)
        pmat = None
        if prof_seqs:
            outs = []
            for i in range(0, len(prof_seqs), 256):
                x = torch.from_numpy(pad_batch_ids(prof_seqs[i : i + 256])).to(device)
                outs.append(model.encode_sent_raw(x).cpu().numpy())
            pmat = np.concatenate(outs, axis=0)
            if abtt is not None:
                pmat = apply_abtt_np(pmat, abtt["sent_mean"], abtt["sent_pcs"])
        if pmat_cache is not None:
            pmat_cache["pmat"] = pmat
            pmat_cache["pair_cand_idxs"] = pair_cand_idxs

    sense_cos = ctx_cos.copy()
    if pmat is not None:
        for i, idxs in enumerate(pair_cand_idxs):
            if len(idxs) < 2:
                continue
            g = pmat[idxs]
            l1 = bienc_beta * (g @ v1[i])
            l2 = bienc_beta * (g @ v2[i])
            l1 = l1 - l1.max()
            l2 = l2 - l2.max()
            e1 = np.exp(l1)
            e2 = np.exp(l2)
            p1 = e1 / max(float(e1.sum()), 1e-8)
            p2 = e2 / max(float(e2.sum()), 1e-8)
            n1 = max(float(np.linalg.norm(p1)), 1e-8)
            n2 = max(float(np.linalg.norm(p2)), 1e-8)
            sense_cos[i] = float(np.dot(p1, p2) / (n1 * n2))
    return ctx_cos, sense_cos, y


@torch.no_grad()
def calibrate_wic_internal_v3(
    model: ContextualTextEncoderV2,
    tok: RealizerBpeTokenizer,
    wn: Dict,
    device: torch.device,
    abtt: Optional[Dict] = None,
    mask_blend: float = 0.35,
    max_pairs: int = 2400,
) -> Dict:
    """Calibrates (mask_blend, wc, ws, beta, thr) strictly on leak-free internal N/V split."""
    model.eval()
    rng = random.Random(2026)

    def _collect(pool):
        pos_l, neg_l = [], []
        for lem, pcode, per_syn in pool:
            sids = list(per_syn.keys())
            pos_sids = [s for s in sids if len(per_syn[s]) >= 2]
            if pos_sids:
                ps = rng.choice(pos_sids)
                a, b = rng.sample(per_syn[ps], 2)
                pos_l.append((lem, pcode, a[0], a[1], b[0], b[1], True))
            if len(sids) >= 2:
                s1, s2 = rng.sample(sids, 2)
                a = rng.choice(per_syn[s1])
                b = rng.choice(per_syn[s2])
                neg_l.append((lem, pcode, a[0], a[1], b[0], b[1], False))
        return pos_l, neg_l

    pos_u, neg_u = _collect(wn["val_unseen_nv"])
    pos_s, neg_s = _collect(wn["val_seen_nv"])
    rng.shuffle(pos_u); rng.shuffle(neg_u)
    rng.shuffle(pos_s); rng.shuffle(neg_s)

    half_target = max_pairs // 4
    n_u = min(half_target, len(pos_u), len(neg_u))
    n_s = min(half_target, len(pos_s), len(neg_s))
    if n_u + n_s < 20:
        return {
            "mask_blend": 0.0,
            "thr_raw": 0.50,
            "acc_raw": 0.50,
            "wc": 1.0,
            "ws": 0.0,
            "beta": 10.0,
            "thr_bienc": 0.50,
            "acc_bienc": 0.50,
            "n_pairs": 0,
        }

    pairs = pos_u[:n_u] + neg_u[:n_u] + pos_s[:n_s] + neg_s[:n_s]
    items = [item for _, _, t1, i1, t2, i2, _ in pairs for item in ((t1, i1), (t2, i2))]
    # Pre-encode z_u (mb=0.0) and z_m (mb=1.0) ONCE for fast exact sweep.
    z_u = encode_wic_blended(model, tok, items, device, mask_blend=0.0, abtt=None)
    z_m = encode_wic_blended(model, tok, items, device, mask_blend=1.0, abtt=None)
    pmat_cache: Dict = {}

    def _gauss_mid(scores, y):
        pc = scores[y == 1]
        nc = scores[y == 0]
        mu_p, sd_p = float(pc.mean()), max(float(pc.std()), 1e-4)
        mu_n, sd_n = float(nc.mean()), max(float(nc.std()), 1e-4)
        mid = float((mu_p * sd_n + mu_n * sd_p) / (sd_p + sd_n))
        return mid, float(((scores >= mid).astype(np.int32) == y).mean())

    best = {"mask_blend": 0.0, "wc": 1.0, "ws": 0.0, "beta": 10.0, "thr_bienc": 0.50, "acc_bienc": 0.0}
    thr_raw, acc_raw = 0.50, 0.0
    for mb in (0.0, 0.15, 0.25, 0.35):
        if mb <= 0.0:
            wv = z_u
        else:
            comb_v = (1.0 - mb) * z_u + mb * z_m
            wv = comb_v / np.maximum(np.linalg.norm(comb_v, axis=-1, keepdims=True), 1e-6)
        if abtt is not None:
            wv = apply_abtt_np(wv, abtt["tok_mean"], abtt["tok_pcs"])
        v1, v2 = wv[0::2], wv[1::2]
        for beta in (8.0, 10.0, 14.0):
            c_s, s_s, y = _score_wic_items_with_bienc_pre(
                model, tok, wn, pairs, v1, v2, device, abtt=abtt, bienc_beta=beta, pmat_cache=pmat_cache
            )
            if beta == 10.0:
                tr, ar = _gauss_mid(c_s, y)
                if ar > acc_raw:
                    thr_raw, acc_raw = tr, ar
            for ws in (0.0, 0.25, 0.40, 0.55, 0.70, 0.85, 1.0):
                wc = 1.0 - ws
                comb = wc * c_s + ws * s_s
                thr_c, acc_c = _gauss_mid(comb, y)
                if acc_c > best["acc_bienc"]:
                    best = {
                        "mask_blend": mb,
                        "wc": wc,
                        "ws": ws,
                        "beta": beta,
                        "thr_bienc": thr_c,
                        "acc_bienc": acc_c,
                    }
    best["thr_raw"] = thr_raw
    best["acc_raw"] = acc_raw
    best["n_pairs"] = len(pairs)
    return best


@torch.no_grad()
def eval_readonly_benchmarks(
    model: ContextualTextEncoderV2,
    tok: RealizerBpeTokenizer,
    wn: Dict,
    wic_rows: Sequence[Dict],
    simlex_en: Sequence[Tuple[str, str, str, float]],
    simlex_pt: Sequence[Tuple[str, str, float]],
    device: torch.device,
    abtt: Optional[Dict] = None,
    calib: Optional[Dict] = None,
    mask_blend: float = 0.35,
) -> Dict:
    """Strictly read-only held-out evaluation on WiC dev (raw + eval.rs bienc)
    and SimLex-999 EN/PT (isolated word + eval.rs primary-synset concept profile)."""
    model.eval()
    c_cfg = calib or {"thr_raw": 0.5, "wc": 0.5, "ws": 0.5, "beta": 10.0, "thr_bienc": 0.5}
    pair_specs = [
        (r["target"], r["pos"].lower(), r["toks1"], r["idx1"], r["toks2"], r["idx2"], r["gold"])
        for r in wic_rows
    ]
    c_s, s_s, y = _score_wic_items_with_bienc(
        model, tok, wn, pair_specs, device, mask_blend=mask_blend, abtt=abtt, bienc_beta=float(c_cfg["beta"])
    )
    thr_r = float(c_cfg["thr_raw"])
    wic_raw_acc = float(((c_s >= thr_r).astype(np.int32) == y).mean())
    wic_raw_oracle = max(
        float(((c_s >= t).astype(np.int32) == y).mean()) for t in np.linspace(-0.1, 0.95, 106)
    )
    comb = float(c_cfg["wc"]) * c_s + float(c_cfg["ws"]) * s_s
    thr_b = float(c_cfg["thr_bienc"])
    wic_bienc_acc = float(((comb >= thr_b).astype(np.int32) == y).mean())
    wic_bienc_oracle = max(
        float(((comb >= t).astype(np.int32) == y).mean()) for t in np.linspace(-0.1, 0.95, 106)
    )

    def eval_sl_mode(pairs_list, prim_map, prof_map):
        uniq = sorted({w for p in pairs_list for w in (p[0], p[1])})
        w2i = {w: i for i, w in enumerate(uniq)}
        w_seqs = [([BOS_ID] + tok.encode(w)[:60] + [EOS_ID]) for w in uniq]
        c_seqs = [
            ([BOS_ID] + tok.encode(prof_map[prim_map[w]])[:96] + [EOS_ID])
            if (w in prim_map and prim_map[w] in prof_map)
            else ([BOS_ID] + tok.encode(w)[:60] + [EOS_ID])
            for w in uniq
        ]

        def _enc(seqs):
            outs = []
            for i in range(0, len(seqs), 256):
                x = torch.from_numpy(pad_batch_ids(seqs[i : i + 256])).to(device)
                outs.append(model.encode_sent_raw(x).cpu().numpy())
            mat = np.concatenate(outs, axis=0)
            if abtt is not None:
                mat = apply_abtt_np(mat, abtt["sent_mean"], abtt["sent_pcs"])
            return mat

        ew = _enc(w_seqs)
        ec = _enc(c_seqs)
        ms_w = [float(np.dot(ew[w2i[p[0]]], ew[w2i[p[1]]])) for p in pairs_list]
        ms_c = [float(np.dot(ec[w2i[p[0]]], ec[w2i[p[1]]])) for p in pairs_list]
        hs = [float(p[-1]) for p in pairs_list]
        return float(spearmanr(ms_w, hs).statistic), float(spearmanr(ms_c, hs).statistic)

    sl_en_w, sl_en_c = eval_sl_mode(simlex_en, wn["primary_sid_en"], wn["profile_en"])
    sl_pt_w, sl_pt_c = eval_sl_mode(simlex_pt, wn["primary_sid_pt"], wn["profile_pt"])

    # Read-only PT POS-split & in-vocab diagnostics (SimLex-PT is row-aligned with SimLex-EN POS).
    pt_pos_rho = {}
    pt_invocab_rho = sl_pt_w
    try:
        uniq_pt = sorted({w for p in simlex_pt for w in (p[0], p[1])})
        w2i_pt = {w: i for i, w in enumerate(uniq_pt)}
        seqs_pt = [([BOS_ID] + tok.encode(w)[:60] + [EOS_ID]) for w in uniq_pt]
        outs_pt = []
        for i in range(0, len(seqs_pt), 256):
            x = torch.from_numpy(pad_batch_ids(seqs_pt[i : i + 256])).to(device)
            outs_pt.append(model.encode_sent_raw(x).cpu().numpy())
        ew_pt = np.concatenate(outs_pt, axis=0)
        if abtt is not None:
            ew_pt = apply_abtt_np(ew_pt, abtt["sent_mean"], abtt["sent_pcs"])
        prim_pt = wn["primary_sid_pt"]
        iv_m, iv_h = [], []
        by_pos_m = defaultdict(list)
        by_pos_h = defaultdict(list)
        for idx, p in enumerate(simlex_pt):
            sc = float(np.dot(ew_pt[w2i_pt[p[0]]], ew_pt[w2i_pt[p[1]]]))
            h = float(p[-1])
            if p[0] in prim_pt and p[1] in prim_pt:
                iv_m.append(sc); iv_h.append(h)
            if idx < len(simlex_en):
                pos_k = simlex_en[idx][2].upper()[:1]
                by_pos_m[pos_k].append(sc); by_pos_h[pos_k].append(h)
        if len(iv_m) >= 20:
            pt_invocab_rho = float(spearmanr(iv_m, iv_h).statistic)
        for pos_k in ("N", "V", "A"):
            if len(by_pos_m[pos_k]) >= 10:
                pt_pos_rho[pos_k] = float(spearmanr(by_pos_m[pos_k], by_pos_h[pos_k]).statistic)
    except Exception:
        pass

    return {
        "wic_acc": wic_raw_acc,
        "wic_oracle_acc": wic_raw_oracle,
        "wic_bienc_acc": wic_bienc_acc,
        "wic_bienc_oracle_acc": wic_bienc_oracle,
        "wic_thr": thr_r,
        "wic_bienc_thr": thr_b,
        "wic_pos_mean": float(c_s[y == 1].mean()),
        "wic_neg_mean": float(c_s[y == 0].mean()),
        "wic_s_pos_mean": float(s_s[y == 1].mean()),
        "wic_s_neg_mean": float(s_s[y == 0].mean()),
        "simlex_en_rho": sl_en_w,
        "simlex_pt_rho": sl_pt_w,
        "simlex_en_concept_rho": sl_en_c,
        "simlex_pt_concept_rho": sl_pt_c,
        "simlex_pt_invocab_rho": pt_invocab_rho,
        "simlex_pt_pos_rho": pt_pos_rho,
    }


# ---------------------------------------------------------------------------
# Stage 2 batch builders & loss
# ---------------------------------------------------------------------------

def infonce_sym_tau(a: torch.Tensor, b: torch.Tensor, tau: float = 0.12) -> torch.Tensor:
    logits = (a.float() @ b.float().T) / tau
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def infonce_sym_masked(
    a: torch.Tensor,
    b: torch.Tensor,
    pos_ignore_mask: torch.Tensor,
    tau: float = 0.09,
) -> torch.Tensor:
    """Symmetric InfoNCE masking off-diagonal false-negatives (same lemma/synset/close rel)."""
    sim = (a.float() @ b.float().T) / tau
    n = sim.shape[0]
    labels = torch.arange(n, device=sim.device)
    l1 = sim.masked_fill(pos_ignore_mask, -1e9)
    l2 = sim.T.masked_fill(pos_ignore_mask.T, -1e9)
    return 0.5 * (F.cross_entropy(l1, labels) + F.cross_entropy(l2, labels))


def attract_hard_neg_loss(
    a: torch.Tensor,
    b: torch.Tensor,
    collision_mask: Optional[torch.Tensor] = None,
    margin: float = 0.35,
) -> torch.Tensor:
    sim = a.float() @ b.float().T
    n = sim.shape[0]
    pos = sim.diag()
    mask = torch.eye(n, dtype=torch.bool, device=sim.device)
    if collision_mask is not None:
        mask = mask | collision_mask
    hardest_neg = sim.masked_fill(mask, -1e4).max(dim=1).values
    return F.relu(margin + hardest_neg - pos).mean()


def build_collision_mask(
    words_a: Sequence[str],
    words_b: Sequence[str],
    close_rel_set: set,
    device: torch.device,
) -> torch.Tensor:
    n = len(words_a)
    m = np.zeros((n, n), dtype=bool)
    for i in range(n):
        wa = words_a[i]
        for j in range(n):
            if i == j:
                continue
            wb = words_b[j]
            if wa == wb or (wa, wb) in close_rel_set:
                m[i, j] = True
    return torch.from_numpy(m).to(device, non_blocking=True)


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


def build_stage2_v3_wic_bem_batch(
    tok: RealizerBpeTokenizer,
    wn: Dict,
    n_groups: int,
    rng: random.Random,
    device: torch.device,
    max_cands_per_lemma: int = 10,
):
    """Samples G natural polysemous N/V lemmas x 2 competing senses x 2 views (= 4*G rows)
    PLUS deduplicated candidate sense profiles for BEM all-candidate cross-entropy (64 rows)."""
    polys = wn["poly_train"]
    synsets = wn["synsets"]
    cands_nv = wn.get("active_bem_sids", wn["cands_nv"])
    all_cands_nv = wn["cands_nv"]
    build_prof = wn["build_clean_profile"]

    unm_seqs, unm_spans = [], []
    msk_seqs, msk_spans = [], []
    sense_ids = []
    next_sid = 0

    bem_row_idxs: List[int] = []
    bem_targets: List[int] = []
    cand_same_lex: List[List[bool]] = []
    prof_key_to_idx: Dict[Tuple[str, str], int] = {}
    prof_seqs: List[List[int]] = []
    cand_groups: List[List[int]] = []

    for _ in range(n_groups):
        lem, pcode, per_syn = polys[rng.randrange(len(polys))]
        sids = list(per_syn.keys())
        s1, s2 = rng.sample(sids, 2)
        all_cands = cands_nv.get((lem, pcode), [s1, s2])
        for sid in (s1, s2):
            entries = per_syn[sid]
            if len(entries) >= 2:
                wn_exs = [e for e in entries if len(e) == 2]
                gt_exs = [e for e in entries if len(e) >= 3]
                if wn_exs and gt_exs and rng.random() < 0.35:
                    # Cross-style positive pair: WordNet example <-> glosstag gloss occurrence.
                    c0 = rng.choice(wn_exs)
                    c1 = rng.choice(gt_exs)
                else:
                    c0, c1 = rng.sample(entries, 2)
            else:
                # Never duplicate verbatim raw copies: jitter target surface + mask distinct view.
                t0, i0 = entries[0][0], entries[0][1]
                c0 = (t0, i0)
                c1 = (jitter_target_surface(t0, i0, rng, force=True), i0)
            gid = next_sid
            next_sid += 1
            first_row = len(unm_seqs)
            for vi, entry_t in enumerate((c0, c1)):
                t_raw, idx = entry_t[0], entry_t[1]
                toks_base = jitter_target_surface(t_raw, idx, rng) if vi == 0 else list(t_raw)
                # MirrorWiC (arXiv:2109.09237): independent 25% surrounding-span erasing
                # breaks exact-string memorization on both single-entry and multi-entry synsets!
                toks, idx_e = mirror_erase_context(toks_base, idx, rng, drop_prob=0.25)
                id_u, sp_u = tok.encode_with_word_spans(toks)
                id_m, sp_m = make_single_mask_span_ids(tok, toks, idx_e)
                unm_seqs.append(id_u)
                unm_spans.append(sp_u[min(idx_e, len(sp_u) - 1)])
                msk_seqs.append(id_m)
                msk_spans.append(sp_m)
                sense_ids.append(gid)

            # Build BEM candidate list (true sid + up to max_cands-1 competing senses of (lem, pos)).
            others = [c for c in all_cands if c != sid]
            if len(others) > max_cands_per_lemma - 1:
                others = rng.sample(others, max_cands_per_lemma - 1)
            chosen_cands = [sid] + others
            rng.shuffle(chosen_cands)
            y_pos = chosen_cands.index(sid)
            pidxs = []
            for cs in chosen_cands:
                pk = (cs, lem)
                pi = prof_key_to_idx.get(pk)
                if pi is None:
                    pi = len(prof_seqs)
                    prof_key_to_idx[pk] = pi
                    ptxt = build_prof(cs, lem)
                    prof_seqs.append([BOS_ID] + tok.encode(ptxt)[:96] + [EOS_ID])
                pidxs.append(pi)
            tgt_lex = int(synsets[sid]["lexfn"]) if sid in synsets else 0
            same_lx = [
                (int(synsets[cs]["lexfn"]) == tgt_lex) if cs in synsets else (cs == sid)
                for cs in chosen_cands
            ]
            # Supervise BOTH views reusing the exact same candidate profiles (zero extra profile encodes).
            for r_off in (0, 1):
                bem_row_idxs.append(first_row + r_off)
                cand_groups.append(pidxs)
                bem_targets.append(y_pos)
                cand_same_lex.append(same_lx)

    return (
        torch.from_numpy(pad_batch_ids(unm_seqs)).to(device, non_blocking=True),
        torch.tensor(unm_spans, dtype=torch.long, device=device),
        torch.from_numpy(pad_batch_ids(msk_seqs)).to(device, non_blocking=True),
        torch.tensor(msk_spans, dtype=torch.long, device=device),
        torch.tensor(sense_ids, dtype=torch.long, device=device),
        prof_seqs,
        bem_row_idxs,
        cand_groups,
        bem_targets,
        cand_same_lex,
    )


def mirror_erase_context(
    toks: Sequence[str],
    tgt_idx: int,
    rng: random.Random,
    drop_prob: float = 0.25,
) -> Tuple[List[str], int]:
    """MirrorWiC (arXiv:2109.09237) random surrounding-token/span erasing preserving target."""
    n = len(toks)
    if n <= 4 or tgt_idx >= n:
        return list(toks), tgt_idx
    keep = [True] * n
    # Occasionally drop one contiguous 2..4-token span away from target.
    if n >= 8 and rng.random() < 0.65:
        span_len = rng.randint(2, min(4, n // 3))
        st = rng.randrange(0, n - span_len + 1)
        for k in range(st, st + span_len):
            if k != tgt_idx:
                keep[k] = False
    for i in range(n):
        if i != tgt_idx and rng.random() < drop_prob:
            keep[i] = False
    # Always keep at least 3 surrounding tokens if possible.
    if sum(keep) < min(4, n):
        return list(toks), tgt_idx
    out: List[str] = []
    new_idx = 0
    for i, t in enumerate(toks):
        if keep[i]:
            if i == tgt_idx:
                new_idx = len(out)
            out.append(t)
    return out, new_idx


def build_mirror_wic_prose_batch(
    tok: RealizerBpeTokenizer,
    mlm_ids_np: np.ndarray,
    n_items: int,
    rng: random.Random,
    device: torch.device,
):
    """Self-supervised MirrorWiC (arXiv:2109.09237) over Stage-1 permissive prose:
    2 independently erased views of the same target word in natural prose."""
    seqs_a, spans_a = [], []
    seqs_b, spans_b = [], []
    b_tot = mlm_ids_np.shape[0]
    for _ in range(n_items * 3):
        if len(seqs_a) >= n_items:
            break
        row = mlm_ids_np[rng.randrange(b_tot)]
        # Decode a random natural window of ~14..26 tokens.
        ids = [int(x) for x in row if int(x) not in (PAD_ID, BOS_ID, EOS_ID, MASK_ID)]
        if len(ids) < 10:
            continue
        wlen = min(len(ids), rng.randint(12, 24))
        st = rng.randrange(0, max(1, len(ids) - wlen + 1))
        txt = tok.decode(ids[st : st + wlen])
        words = [w for w in txt.split() if w]
        if len(words) < 6:
            continue
        cands = [i for i, w in enumerate(words) if len(re.sub(r"[^a-zA-ZÀ-ÿ]", "", w)) >= 4]
        if not cands:
            continue
        idx = rng.choice(cands)
        ta, ia = mirror_erase_context(words, idx, rng, drop_prob=0.25)
        tb, ib = mirror_erase_context(words, idx, rng, drop_prob=0.25)
        ida, spa = tok.encode_with_word_spans(ta)
        idb, spb = tok.encode_with_word_spans(tb)
        seqs_a.append(ida)
        spans_a.append(spa[min(ia, len(spa) - 1)])
        seqs_b.append(idb)
        spans_b.append(spb[min(ib, len(spb) - 1)])
    if len(seqs_a) < 8:
        return None
    x_all = torch.from_numpy(pad_batch_ids(seqs_a + seqs_b)).to(device, non_blocking=True)
    sp_all = torch.tensor(spans_a + spans_b, dtype=torch.long, device=device)
    n = len(seqs_a)
    return x_all, sp_all, n


def build_mirror_wic_texts_batch(
    tok: RealizerBpeTokenizer,
    texts: Sequence[str],
    n_items: int,
    rng: random.Random,
    device: torch.device,
):
    """Self-supervised MirrorWiC over raw Portuguese prose lines (childhood_m110/pt.jsonl)."""
    if not texts:
        return None
    seqs_a, spans_a, seqs_b, spans_b = [], [], [], []
    n_tot = len(texts)
    for _ in range(n_items * 4):
        if len(seqs_a) >= n_items:
            break
        txt = texts[rng.randrange(n_tot)]
        words = [w for w in txt.split() if w][:32]
        if len(words) < 6:
            continue
        cands = [i for i, w in enumerate(words) if len(re.sub(r"[^a-zA-ZÀ-ÿ]", "", w)) >= 4]
        if not cands:
            continue
        idx = rng.choice(cands)
        ta, ia = mirror_erase_context(words, idx, rng, drop_prob=0.25)
        tb, ib = mirror_erase_context(words, idx, rng, drop_prob=0.25)
        ida, spa = tok.encode_with_word_spans(ta)
        idb, spb = tok.encode_with_word_spans(tb)
        seqs_a.append(ida)
        spans_a.append(spa[min(ia, len(spa) - 1)])
        seqs_b.append(idb)
        spans_b.append(spb[min(ib, len(spb) - 1)])
    if len(seqs_a) < 4:
        return None
    x_all = torch.from_numpy(pad_batch_ids(seqs_a + seqs_b)).to(device, non_blocking=True)
    sp_all = torch.tensor(spans_a + spans_b, dtype=torch.long, device=device)
    return x_all, sp_all, len(seqs_a)


def mine_prose_assoc_texts(
    texts: Sequence[str],
    close_rel_set: set,
    n_pairs: int,
    rng: random.Random,
) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    if not texts:
        return out
    n_tot = len(texts)
    for _ in range(n_pairs * 6):
        if len(out) >= n_pairs:
            break
        txt = texts[rng.randrange(n_tot)]
        words = [
            w.lower()
            for w in re.findall(r"[A-Za-zÀ-ÿ]{4,18}", txt[:260])
            if w.lower() not in PROSE_STOPWORDS
        ]
        uniq = list(dict.fromkeys(words))
        if len(uniq) < 2:
            continue
        w1, w2 = rng.sample(uniq, 2)
        if w1 != w2 and (w1, w2) not in close_rel_set:
            out.append((w1, w2))
    return out


def jitter_target_surface(toks: Sequence[str], idx: int, rng: random.Random, force: bool = False) -> List[str]:
    if (not force and rng.random() >= 0.15) or idx >= len(toks):
        return list(toks)
    out = list(toks)
    w = out[idx]
    if w and w[0].islower() and (rng.random() < 0.65 or force):
        out[idx] = w[0].upper() + w[1:]
    elif w.isalpha() and len(w) >= 3 and w.islower():
        out[idx] = w + ("es" if w.endswith(("s", "x", "z", "ch", "sh")) else "s")
    return out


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
    ap.add_argument("--stage2-lr-scale", type=float, default=1.0)
    ap.add_argument("--stage2-dropout", type=float, default=0.10)
    ap.add_argument("--wic-mask-blend", type=float, default=0.35)
    ap.add_argument("--abtt-k", type=int, default=0)
    ap.add_argument("--amp", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--stage2-only", action="store_true")
    ap.add_argument("--init-pt", type=Path, default=None)
    ap.add_argument("--resume-stage1", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=1461)
    args = ap.parse_args()

    if args.smoke_only:
        if not args.stage2_only:
            args.stage1_steps = 100
        args.stage2_steps = min(args.stage2_steps, 10) if args.stage2_only else 50
        args.max_tokens_per_lang = 2_000_000
        args.max_en_extra_tokens = 2_000_000
    if args.stage2_only:
        args.stage1_steps = 0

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

    if args.init_pt is not None and args.init_pt.is_file():
        ck = torch.load(args.init_pt, map_location=device, weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        res = model.load_state_dict(sd, strict=False)
        print(
            f"[init-pt] loaded weights from {args.init_pt} | "
            f"missing={list(res.missing_keys)} unexpected={list(res.unexpected_keys)}",
            flush=True,
        )
        assert not res.missing_keys and not res.unexpected_keys, (
            f"init-pt mismatch: missing={res.missing_keys} unexpected={res.unexpected_keys}"
        )
    elif args.resume_stage1 is not None and args.resume_stage1.is_file():
        ck = torch.load(args.resume_stage1, map_location=device, weights_only=True)
        res = model.load_state_dict(ck["model"], strict=False)
        print(
            f"[resume] loaded stage1 weights from {args.resume_stage1} (step={ck.get('step')}) | "
            f"missing={list(res.missing_keys)} unexpected={list(res.unexpected_keys)}",
            flush=True,
        )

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
                ev = eval_readonly_benchmarks(raw_model, tok, wn, wic_rows, simlex_en, simlex_pt, device)
                print(
                    f"[stage1-eval] step={step} val_ppl={vppl:.2f} | "
                    f"RO_WiC_raw={ev['wic_acc']*100:.2f}% RO_WiC_bienc={ev['wic_bienc_acc']*100:.2f}% | "
                    f"RO_SL_W={ev['simlex_en_rho']:.4f}/{ev['simlex_pt_rho']:.4f} "
                    f"RO_SL_C={ev['simlex_en_concept_rho']:.4f}/{ev['simlex_pt_concept_rho']:.4f}",
                    flush=True,
                )
                ckpt_p = args.out_dir / "stage1_mlm_latest.pt"
                torch.save({"step": step, "model": raw_model.state_dict()}, ckpt_p)
                if not args.smoke_only:
                    mirror_file(ckpt_p, args.drive_dir)

    # ---------------- STAGE 2 v6: Bi-Encoder Supersense + Cross-Lingual Gram + Clean PT ----------------
    if args.stage2_steps > 0:
        raw_model.set_dropout(args.stage2_dropout)
        emb_params = []
        low_decay, low_nodecay = [], []
        high_decay, high_nodecay = [], []
        for name, p in raw_model.named_parameters():
            if not p.requires_grad:
                continue
            if name == "token_embed.weight":
                emb_params.append(p)
                continue
            is_high = (
                name.startswith("layers.4.")
                or name.startswith("layers.5.")
                or name.startswith("final_norm.")
                or name.startswith("sent_proj.")
                or name.startswith("tok_")
                or name.startswith("vis_proj.")
            )
            is_decay = p.ndim >= 2
            if is_high:
                (high_decay if is_decay else high_nodecay).append(p)
            else:
                (low_decay if is_decay else low_nodecay).append(p)

        lr_sc = float(args.stage2_lr_scale)
        opt2 = torch.optim.AdamW(
            [
                {"params": emb_params, "lr": 2.0e-4 * lr_sc, "base_lr": 2.0e-4 * lr_sc, "weight_decay": 0.0},
                {"params": low_decay, "lr": 1.0e-4 * lr_sc, "base_lr": 1.0e-4 * lr_sc, "weight_decay": 0.02},
                {"params": low_nodecay, "lr": 1.0e-4 * lr_sc, "base_lr": 1.0e-4 * lr_sc, "weight_decay": 0.0},
                {"params": high_decay, "lr": 2.5e-4 * lr_sc, "base_lr": 2.5e-4 * lr_sc, "weight_decay": 0.03},
                {"params": high_nodecay, "lr": 2.5e-4 * lr_sc, "base_lr": 2.5e-4 * lr_sc, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.98),
        )
        warmup2 = min(250, max(3, args.stage2_steps // 10))
        s2_bs = args.stage2_batch_size
        n_groups = max(8, s2_bs // 4)
        half_bs = max(32, s2_bs // 2)
        t_s2 = time.time()
        log_every = 5 if args.smoke_only else 200
        eval_every = 500 if not args.smoke_only else args.stage2_steps
        sums = defaultdict(float)
        cnt = 0
        best_int_acc = -1.0
        best_xling_gram = -1.0
        best_step = 0
        best_state = None
        w_blend = float(args.wic_mask_blend)

        # Load up to 80k Portuguese prose lines for bilingual MirrorWiC & pure-PT prose_assoc.
        pt_prose_lines: List[str] = []
        for cand_pt in (
            args.data_root / "data" / "train" / "childhood_m110" / "pt.jsonl",
            args.data_root / "childhood_m110" / "pt.jsonl",
        ):
            if cand_pt.is_file():
                for txt in iter_jsonl_texts(cand_pt):
                    s = txt.strip()
                    if 24 <= len(s) <= 320:
                        pt_prose_lines.append(s)
                        if len(pt_prose_lines) >= 80_000:
                            break
                break
        print(f"[stage2-v6] loaded pt_prose_lines={len(pt_prose_lines)}", flush=True)

        # Pre-tokenize short word and profile lookup helpers for speed.
        tok_word_cache: Dict[str, List[int]] = {}
        tok_prof_cache: Dict[str, List[int]] = {}

        def _enc_word_ids(w: str) -> List[int]:
            ids = tok_word_cache.get(w)
            if ids is None:
                ids = [BOS_ID] + tok.encode(w)[:32] + [EOS_ID]
                if len(tok_word_cache) < 160_000:
                    tok_word_cache[w] = ids
            return ids

        def _enc_prof_ids(txt: str) -> List[int]:
            ids = tok_prof_cache.get(txt)
            if ids is None:
                ids = [BOS_ID] + tok.encode(txt)[:96] + [EOS_ID]
                if len(tok_prof_cache) < 160_000:
                    tok_prof_cache[txt] = ids
            return ids

        close_rel_set = wn["close_rel_set"]
        xling_by_pos = wn["cross_en_pt_by_pos"]
        pt_suf_buckets = wn["pt_suffix_buckets"]
        hyp_en_wup = wn["hyp_en_1_wup"]
        hyp_pt_wup = wn["hyp_pt_1_wup"]
        cohyp_en_wup = wn["cohyp_en_wup"]
        cohyp_pt_wup = wn["cohyp_pt_wup"]

        # Fixed 512-pair cross-lingual cone diagnostic slice (zero SimLex touch).
        _diag_rng = random.Random(1466)
        _diag_pool = list(xling_by_pos.get("n", []))[:20000] + list(xling_by_pos.get("v", []))[:10000] + list(xling_by_pos.get("a", []))[:10000]
        _diag_rng.shuffle(_diag_pool)
        xling_diag_pairs = _diag_pool[:512]

        @torch.no_grad()
        def _eval_xling_cone() -> Dict[str, float]:
            if len(xling_diag_pairs) < 32:
                return {"align_cos": 0.0, "rand_pt": 0.0, "rand_en": 0.0, "gram_rho": 0.0}
            raw_model.eval()
            en_seqs = [_enc_word_ids(a) for a, _, _ in xling_diag_pairs]
            pt_seqs = [_enc_word_ids(b) for _, b, _ in xling_diag_pairs]
            def _enc(ss):
                outs = []
                for i in range(0, len(ss), 256):
                    xx = torch.from_numpy(pad_batch_ids(ss[i : i + 256])).to(device)
                    outs.append(raw_model.encode_sent_raw(xx).cpu().numpy())
                return np.concatenate(outs, axis=0)
            ze = _enc(en_seqs)
            zp = _enc(pt_seqs)
            n = ze.shape[0]
            ge = ze @ ze.T
            gp = zp @ zp.T
            iu = np.triu_indices(n, k=1)
            return {
                "align_cos": float((ze * zp).sum(-1).mean()),
                "rand_en": float(ge[iu].mean()),
                "rand_pt": float(gp[iu].mean()),
                "gram_rho": float(spearmanr(gp[iu], ge[iu]).statistic),
            }

        def _fmt_pt_pos(ev_d: Dict) -> str:
            pr = ev_d.get("simlex_pt_pos_rho", {})
            return f"N={pr.get('N', 0.0):.3f}/V={pr.get('V', 0.0):.3f}/A={pr.get('A', 0.0):.3f}"

        # Step-0 warm-start verification & baseline cone diagnostic.
        raw_model.set_dropout(0.0)
        cal0 = calibrate_wic_internal_v3(raw_model, tok, wn, device, abtt=None, mask_blend=w_blend)
        mb0 = float(cal0.get("mask_blend", w_blend))
        ev0 = eval_readonly_benchmarks(
            raw_model, tok, wn, wic_rows, simlex_en, simlex_pt, device,
            abtt=None, calib=cal0, mask_blend=mb0,
        )
        xc0 = _eval_xling_cone()
        print(
            f"[stage2-eval] step=0 int_val={cal0['acc_bienc']*100:.2f}%(raw={cal0['acc_raw']*100:.2f}%,mb={mb0:.2f},ws={cal0['ws']:.2f},b={cal0['beta']:.0f}) | "
            f"RO_WiC_raw={ev0['wic_acc']*100:.2f}%(orc={ev0['wic_oracle_acc']*100:.2f}%) "
            f"RO_WiC_bienc={ev0['wic_bienc_acc']*100:.2f}%(orc={ev0['wic_bienc_oracle_acc']*100:.2f}%) | "
            f"RO_SL_W={ev0['simlex_en_rho']:.4f}/{ev0['simlex_pt_rho']:.4f}(iv={ev0['simlex_pt_invocab_rho']:.4f},{_fmt_pt_pos(ev0)}) "
            f"RO_SL_C={ev0['simlex_en_concept_rho']:.4f}/{ev0['simlex_pt_concept_rho']:.4f} | "
            f"xling=(aln={xc0['align_cos']:.3f},rEN={xc0['rand_en']:.3f},rPT={xc0['rand_pt']:.3f},gram={xc0['gram_rho']:.4f})",
            flush=True,
        )
        raw_model.set_dropout(args.stage2_dropout)

        print(
            f"[stage2-v6] start steps={args.stage2_steps} G={n_groups} (4G={4*n_groups}) "
            f"lr_scale={lr_sc:.2f} drop={args.stage2_dropout} "
            f"wic_mask_blend={w_blend} tok_head=top4_mean_lin_v4 bem_ss=end2end xling_gram=128",
            flush=True,
        )
        def _sample_xling_strat(n_tot: int = 128) -> List[Tuple[str, str, str]]:
            out_xl = []
            quotas = [("n", n_tot // 2), ("v", n_tot // 4), ("a", n_tot - n_tot // 2 - n_tot // 4)]
            for pk, qn in quotas:
                pl = xling_by_pos.get(pk, [])
                if pl:
                    for _ in range(qn):
                        out_xl.append(pl[rng_py.randrange(len(pl))])
            if len(out_xl) < n_tot and wn["cross_en_pt"]:
                while len(out_xl) < n_tot:
                    ew, pw = wn["cross_en_pt"][rng_py.randrange(len(wn["cross_en_pt"]))]
                    out_xl.append((ew, pw, ""))
            return out_xl

        def _sample_pt_suf_negs(n_pairs: int) -> List[Tuple[str, str]]:
            out_sf: List[Tuple[str, str]] = []
            if not pt_suf_buckets:
                return out_sf
            for _ in range(n_pairs * 4):
                if len(out_sf) >= n_pairs:
                    break
                bkt = pt_suf_buckets[rng_py.randrange(len(pt_suf_buckets))]
                a, b = rng_py.sample(bkt, 2)
                if a != b and (a, b) not in close_rel_set:
                    out_sf.append((a, b))
            return out_sf

        for step in range(1, args.stage2_steps + 1):
            if step <= warmup2:
                mult = step / warmup2
            else:
                prog = (step - warmup2) / max(1, args.stage2_steps - warmup2)
                mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt2.param_groups:
                pg["lr"] = pg["base_lr"] * mult

            raw_model.train()
            opt2.zero_grad(set_to_none=True)

            # 1. 100%-Natural grouped WiC + BOTH-VIEW BEM + end-to-end bi-encoder supersense batch
            (
                u_x, u_sp, m_x, m_sp, sids,
                bem_prof_seqs, bem_row_idxs, bem_cand_groups, bem_targets, bem_same_lex,
            ) = build_stage2_v3_wic_bem_batch(tok, wn, n_groups, rng_py, device)

            # 2. Pack ALL short single-word & clean-profile sequences into batched forward passes!
            flat_seqs: List[List[int]] = []
            def _push_seq_list(slist: List[List[int]]) -> Tuple[int, int]:
                st = len(flat_seqs)
                flat_seqs.extend(slist)
                return st, len(flat_seqs)

            def _sample_pairs(pool, n):
                return [pool[rng_py.randrange(len(pool))] for _ in range(n)]

            def _sample_pairs_wup(pool, wups, n):
                out = []
                for _ in range(n):
                    idx = rng_py.randrange(len(pool))
                    out.append((pool[idx][0], pool[idx][1], wups[idx]))
                return out

            sl_bem_prof = _push_seq_list(bem_prof_seqs)

            # Self-masked C2W self-distillation (64 EN + 64 PT bare words <-> clean profile; EN-fallback detached!)
            c2w_en_pick = _sample_pairs(wn["c2w_en"], half_bs)
            c2w_pt_pick = _sample_pairs(wn["c2w_pt"], half_bs)
            sl_c2w_ew = _push_seq_list([_enc_word_ids(w) for w, _, _ in c2w_en_pick])
            sl_c2w_ec = _push_seq_list([_enc_prof_ids(pr) for _, _, pr in c2w_en_pick])
            sl_c2w_pw = _push_seq_list([_enc_word_ids(w) for w, _, _, _ in c2w_pt_pick])
            sl_c2w_pc = _push_seq_list([_enc_prof_ids(pr) for _, _, pr, _ in c2w_pt_pick])
            pt_is_native_t = torch.tensor([bool(nat) for _, _, _, nat in c2w_pt_pick], dtype=torch.bool, device=device)

            # Clean single-word Attract-Repel pools + B=128 POS-stratified cross-lingual Gram bridge
            se_p = _sample_pairs(wn["syn_en"], half_bs)
            sp_p = _sample_pairs(wn["syn_pt"], half_bs)
            sme_p = _sample_pairs(wn["sim_en"], half_bs // 2)
            smp_p = _sample_pairs(wn["sim_pt"], half_bs // 2)
            ce_p = _sample_xling_strat(128)
            an_n = max(48, half_bs * 3 // 4)
            an_e_p = _sample_pairs(wn["ant_en"], an_n)
            an_p_p = _sample_pairs(wn["ant_pt"], an_n)
            prof_sy_p = _sample_pairs(wn["prof_syn_en"], half_bs // 2)
            prof_hy_p = _sample_pairs(wn["prof_hyp_en"], half_bs // 2)

            sl_se_a = _push_seq_list([_enc_word_ids(a) for a, _ in se_p])
            sl_se_b = _push_seq_list([_enc_word_ids(b) for _, b in se_p])
            sl_sp_a = _push_seq_list([_enc_word_ids(a) for a, _ in sp_p])
            sl_sp_b = _push_seq_list([_enc_word_ids(b) for _, b in sp_p])
            sl_sme_a = _push_seq_list([_enc_word_ids(a) for a, _ in sme_p])
            sl_sme_b = _push_seq_list([_enc_word_ids(b) for _, b in sme_p])
            sl_smp_a = _push_seq_list([_enc_word_ids(a) for a, _ in smp_p])
            sl_smp_b = _push_seq_list([_enc_word_ids(b) for _, b in smp_p])
            sl_ce_a = _push_seq_list([_enc_word_ids(a) for a, _, _ in ce_p])
            sl_ce_b = _push_seq_list([_enc_word_ids(b) for _, b, _ in ce_p])
            sl_ane_a = _push_seq_list([_enc_word_ids(a) for a, _ in an_e_p])
            sl_ane_b = _push_seq_list([_enc_word_ids(b) for _, b in an_e_p])
            sl_anp_a = _push_seq_list([_enc_word_ids(a) for a, _ in an_p_p])
            sl_anp_b = _push_seq_list([_enc_word_ids(b) for _, b in an_p_p])
            sl_ps_a = _push_seq_list([_enc_prof_ids(a) for a, _ in prof_sy_p])
            sl_ps_b = _push_seq_list([_enc_prof_ids(b) for _, b in prof_sy_p])
            sl_ph_a = _push_seq_list([_enc_prof_ids(a) for a, _ in prof_hy_p])
            sl_ph_b = _push_seq_list([_enc_prof_ids(b) for _, b in prof_hy_p])

            # Continuous Wu-Palmer graded similarity pairs (EN + PT + mero_pt + PT prose_assoc + PT suffix negs)
            g_n = 16
            mx, my = sample_mlm_batch(tr_data, max(32, s2_bs // 2), MAX_SEQ_LEN, 0.20, rng_np, device)
            mx_cpu = mx.cpu().numpy()
            prose_assoc_en = mine_prose_assoc_pairs(tok, mx_cpu, close_rel_set, g_n, rng_py)
            prose_assoc_pt = mine_prose_assoc_texts(pt_prose_lines, close_rel_set, g_n, rng_py) if pt_prose_lines else []
            pt_suf_negs = _sample_pt_suf_negs(g_n)
            graded_pairs: List[Tuple[str, str, float]] = []
            for a, b in _sample_pairs(wn["syn_en"], g_n): graded_pairs.append((a, b, 0.82))
            for a, b in _sample_pairs(wn["syn_pt"], g_n): graded_pairs.append((a, b, 0.82))
            for a, b in _sample_pairs(wn["sim_en"], g_n): graded_pairs.append((a, b, 0.72))
            for a, b in _sample_pairs(wn["sim_pt"], g_n): graded_pairs.append((a, b, 0.72))
            graded_pairs.extend(_sample_pairs_wup(wn["hyp_en_1"], hyp_en_wup, g_n))
            graded_pairs.extend(_sample_pairs_wup(wn["hyp_pt_1"], hyp_pt_wup, g_n))
            graded_pairs.extend(_sample_pairs_wup(wn["cohyp_en"], cohyp_en_wup, g_n))
            graded_pairs.extend(_sample_pairs_wup(wn["cohyp_pt"], cohyp_pt_wup, g_n))
            for a, b in _sample_pairs(wn["mero_en"], g_n): graded_pairs.append((a, b, 0.05))
            if wn["mero_pt"]:
                for a, b in _sample_pairs(wn["mero_pt"], g_n): graded_pairs.append((a, b, 0.05))
            for a, b in prose_assoc_en: graded_pairs.append((a, b, 0.05))
            for a, b in prose_assoc_pt: graded_pairs.append((a, b, 0.05))
            for a, b in pt_suf_negs: graded_pairs.append((a, b, 0.00))
            for a, b in _sample_pairs(wn["ant_en"], g_n): graded_pairs.append((a, b, -0.20))
            for a, b in _sample_pairs(wn["ant_pt"], g_n): graded_pairs.append((a, b, -0.20))
            sl_gr_a = _push_seq_list([_enc_word_ids(a) for a, _, _ in graded_pairs])
            sl_gr_b = _push_seq_list([_enc_word_ids(b) for _, b, _ in graded_pairs])
            gr_targs = torch.tensor([t for _, _, t in graded_pairs], dtype=torch.float32, device=device)

            prof_keys = (sl_bem_prof, sl_c2w_ec, sl_c2w_pc, sl_ps_a, sl_ps_b, sl_ph_a, sl_ph_b)
            word_keys = (
                sl_c2w_ew, sl_c2w_pw,
                sl_se_a, sl_se_b, sl_sp_a, sl_sp_b,
                sl_sme_a, sl_sme_b, sl_smp_a, sl_smp_b,
                sl_ce_a, sl_ce_b, sl_ane_a, sl_ane_b, sl_anp_a, sl_anp_b,
                sl_gr_a, sl_gr_b,
            )
            prof_cat = [s for sl in prof_keys for s in flat_seqs[sl[0]:sl[1]]]
            word_cat = [s for sl in word_keys for s in flat_seqs[sl[0]:sl[1]]]
            prof_x = torch.from_numpy(pad_batch_ids(prof_cat)).to(device, non_blocking=True)
            word_x = torch.from_numpy(pad_batch_ids(word_cat)).to(device, non_blocking=True)

            # Precompute collision masks on CPU while GPU runs forward.
            cm_se = build_collision_mask([a for a, _ in se_p], [b for _, b in se_p], close_rel_set, device)
            cm_sp = build_collision_mask([a for a, _ in sp_p], [b for _, b in sp_p], close_rel_set, device)
            cm_sme = build_collision_mask([a for a, _ in sme_p], [b for _, b in sme_p], close_rel_set, device)
            cm_smp = build_collision_mask([a for a, _ in smp_p], [b for _, b in smp_p], close_rel_set, device)
            cm_c2w_e = build_collision_mask([w for w, _, _ in c2w_en_pick], [w for w, _, _ in c2w_en_pick], close_rel_set, device)
            cm_c2w_p = build_collision_mask([w for w, _, _, _ in c2w_pt_pick], [w for w, _, _, _ in c2w_pt_pick], close_rel_set, device)
            sid_e = [s for _, s, _ in c2w_en_pick]
            sid_p = [s for _, s, _, _ in c2w_pt_pick]
            se_same = np.array([[sid_e[i] == sid_e[j] and i != j for j in range(len(sid_e))] for i in range(len(sid_e))], dtype=bool)
            sp_same = np.array([[sid_p[i] == sid_p[j] and i != j for j in range(len(sid_p))] for i in range(len(sid_p))], dtype=bool)
            cm_c2w_e = cm_c2w_e | torch.from_numpy(se_same).to(device, non_blocking=True)
            cm_c2w_p = cm_c2w_p | torch.from_numpy(sp_same).to(device, non_blocking=True)

            ce_ew = [a for a, _, _ in ce_p]
            ce_pw = [b for _, b, _ in ce_p]
            ce_sid = [s for _, _, s in ce_p]
            n_ce = len(ce_p)
            ce_mask_np = np.zeros((n_ce, n_ce), dtype=bool)
            for i in range(n_ce):
                ei, pi, si = ce_ew[i], ce_pw[i], ce_sid[i]
                for j in range(n_ce):
                    if i == j:
                        continue
                    if (si and si == ce_sid[j]) or ei == ce_ew[j] or pi == ce_pw[j] or (ei, ce_ew[j]) in close_rel_set or (pi, ce_pw[j]) in close_rel_set:
                        ce_mask_np[i, j] = True
            cm_ce = torch.from_numpy(ce_mask_np).to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                z_u = raw_model.encode_tok_spans_raw(u_x, u_sp)
                z_m = raw_model.encode_tok_spans_raw(m_x, m_sp)
                z_b = F.normalize((1.0 - w_blend) * z_u + w_blend * z_m, dim=-1, eps=1e-6)
                z_prof_all = raw_model.encode_sent_raw(prof_x)
                z_word_all = raw_model.encode_sent_raw(word_x)

                def _unpack(mat, keys):
                    out = []
                    off = 0
                    for a, b in keys:
                        ln = b - a
                        out.append(mat[off : off + ln])
                        off += ln
                    return out

                (z_bem_p, z_c2w_ec, z_c2w_pc, z_psa, z_psb, z_pha, z_phb) = _unpack(z_prof_all, prof_keys)
                (
                    z_c2w_ew, z_c2w_pw,
                    z_sea, z_seb, z_spa, z_spb,
                    z_smea, z_smeb, z_smpa, z_smpb,
                    z_cea, z_ceb, z_anea, z_aneb, z_anpa, z_anpb,
                    z_gra, z_grb,
                ) = _unpack(z_word_all, word_keys)

                # --- BOTH-VIEW BEM all-candidate sense CE + end-to-end bi-encoder supersense NLL ---
                max_k = max(len(g) for g in bem_cand_groups)
                n_bem = len(bem_row_idxs)
                idx_pad = np.zeros((n_bem, max_k), dtype=np.int64)
                k_mask = np.ones((n_bem, max_k), dtype=bool)
                same_lex_np = np.zeros((n_bem, max_k), dtype=bool)
                for bi, pidxs in enumerate(bem_cand_groups):
                    ln = len(pidxs)
                    idx_pad[bi, :ln] = pidxs
                    k_mask[bi, :ln] = False
                    same_lex_np[bi, :ln] = bem_same_lex[bi]
                idx_t = torch.from_numpy(idx_pad).to(device, non_blocking=True)
                mask_t = torch.from_numpy(k_mask).to(device, non_blocking=True)
                same_lex_t = torch.from_numpy(same_lex_np).to(device, non_blocking=True)
                row_t = torch.tensor(bem_row_idxs, dtype=torch.long, device=device)
                yt_t = torch.tensor(bem_targets, dtype=torch.long, device=device)
                g_mat = z_bem_p[idx_t]
                zb_q = z_b[row_t].unsqueeze(-1)
                zm_q = z_m[row_t].unsqueeze(-1)
                zu_q = z_u[row_t].unsqueeze(-1)
                dot_u = torch.bmm(g_mat, zu_q).squeeze(-1)
                dot_b = torch.bmm(g_mat, zb_q).squeeze(-1)
                dot_m = torch.bmm(g_mat, zm_q).squeeze(-1)

                def _masked_ce_ls(logits: torch.Tensor, target: torch.Tensor, m: torch.Tensor, ls: float = 0.05) -> torch.Tensor:
                    log_p = F.log_softmax(logits.float().masked_fill(m, -1e9), dim=-1)
                    nll = -log_p.gather(1, target.unsqueeze(1)).squeeze(1)
                    valid = (~m).float()
                    smooth = -(log_p.masked_fill(m, 0.0) * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0)
                    return ((1.0 - ls) * nll + ls * smooth).mean()

                def _bem_supersense_nll(logits: torch.Tensor, pad_m: torch.Tensor, same_lex_m: torch.Tensor) -> torch.Tensor:
                    log_p = F.log_softmax(logits.float().masked_fill(pad_m, -1e9), dim=-1)
                    has_other = (~pad_m & ~same_lex_m).any(dim=-1)
                    if not has_other.any():
                        return logits.sum() * 0.0
                    log_q_true = torch.logsumexp(log_p.masked_fill(~same_lex_m, -1e9), dim=-1)
                    return (-log_q_true[has_other]).mean()

                l_bem = (
                    0.50 * _masked_ce_ls(dot_u / 0.07, yt_t, mask_t, 0.05)
                    + 0.30 * _masked_ce_ls(dot_b / 0.07, yt_t, mask_t, 0.05)
                    + 0.20 * _masked_ce_ls(dot_m / 0.07, yt_t, mask_t, 0.05)
                )
                l_bem_ss = (
                    0.50 * _bem_supersense_nll(dot_u / 0.10, mask_t, same_lex_t)
                    + 0.30 * _bem_supersense_nll(dot_b / 0.10, mask_t, same_lex_t)
                    + 0.20 * _bem_supersense_nll(dot_m / 0.10, mask_t, same_lex_t)
                )

                # --- Bilingual MirrorWiC (16 EN + 16 PT) ---
                mw_en = build_mirror_wic_prose_batch(tok, mx_cpu, 16, rng_py, device)
                mw_pt = build_mirror_wic_texts_batch(tok, pt_prose_lines, 16, rng_py, device) if pt_prose_lines else None
                mw_terms = []
                if mw_en is not None:
                    mw_z = raw_model.encode_tok_spans_raw(mw_en[0], mw_en[1])
                    mw_terms.append(infonce_sym_tau(mw_z[: mw_en[2]], mw_z[mw_en[2] :], tau=0.07))
                if mw_pt is not None:
                    mw_zp = raw_model.encode_tok_spans_raw(mw_pt[0], mw_pt[1])
                    mw_terms.append(infonce_sym_tau(mw_zp[: mw_pt[2]], mw_zp[mw_pt[2] :], tau=0.07))
                l_mirror = sum(mw_terms) / len(mw_terms) if mw_terms else z_u.sum() * 0.0

                # --- 100%-Natural pairwise WiC ---
                l_sup = 0.5 * multipos_supcon(z_u, sids, tau=0.08) + 0.5 * multipos_supcon(z_b, sids, tau=0.08)
                zg = z_u.view(n_groups, 4, -1)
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
                l_wic = 1.3 * l_bem + 0.6 * l_bem_ss + 0.6 * l_sup + 0.7 * l_wmar + 0.5 * l_mirror

                # --- Self-Masked C2W (English-fallback profiles detached for PT!) ---
                z_c2w_pc_eff = torch.where(pt_is_native_t.unsqueeze(-1), z_c2w_pc, z_c2w_pc.detach())
                l_c2w_en = infonce_sym_masked(z_c2w_ew, z_c2w_ec, cm_c2w_e, tau=0.09) + (1.0 - (z_c2w_ew * z_c2w_ec).sum(-1)).mean()
                l_c2w_pt = infonce_sym_masked(z_c2w_pw, z_c2w_pc_eff, cm_c2w_p, tau=0.09) + (1.0 - (z_c2w_pw * z_c2w_pc_eff).sum(-1)).mean()
                l_c2w = 0.5 * (l_c2w_en + l_c2w_pt)

                # --- Detached-EN Cross-Lingual Alignment + Pairwise Relational Gram Distillation ---
                z_cea_sg = z_cea.detach()
                l_xling_align = (
                    infonce_sym_masked(z_cea_sg, z_ceb, cm_ce, tau=0.08)
                    + attract_hard_neg_loss(z_ceb, z_cea_sg, cm_ce, margin=0.35)
                    + (1.0 - (z_cea_sg * z_ceb).sum(-1)).mean()
                )
                g_en = z_cea_sg.float() @ z_cea_sg.float().T
                g_pt = z_ceb.float() @ z_ceb.float().T
                eye_ce = torch.eye(n_ce, dtype=torch.bool, device=device)
                l_xling_gram = F.smooth_l1_loss(g_pt[~eye_ce], g_en[~eye_ce], beta=0.06)

                # --- Collision-Masked Single-Word Attract-Repel + Profile Attract-Repel ---
                l_att = (
                    0.24 * (infonce_sym_masked(z_sea, z_seb, cm_se, 0.10) + attract_hard_neg_loss(z_sea, z_seb, cm_se, 0.35))
                    + 0.24 * (infonce_sym_masked(z_spa, z_spb, cm_sp, 0.10) + attract_hard_neg_loss(z_spa, z_spb, cm_sp, 0.35))
                    + 0.13 * (infonce_sym_masked(z_smea, z_smeb, cm_sme, 0.10) + attract_hard_neg_loss(z_smea, z_smeb, cm_sme, 0.35))
                    + 0.13 * (infonce_sym_masked(z_smpa, z_smpb, cm_smp, 0.10) + attract_hard_neg_loss(z_smpa, z_smpb, cm_smp, 0.35))
                    + 0.14 * infonce_sym_tau(z_psa, z_psb, 0.10)
                    + 0.12 * infonce_sym_tau(z_pha, z_phb, 0.10)
                )

                l_ant_en = repel_margin_loss(z_anea, z_aneb, margin=0.45, ceil=-0.20)
                l_ant_pt = repel_margin_loss(z_anpa, z_anpb, margin=0.45, ceil=-0.20)
                l_ant = 0.5 * (l_ant_en + l_ant_pt)

                # --- Continuous Wu-Palmer Graded Similarity (EN + PT + mero_pt + PT suffix negs) ---
                gr_cos = (z_gra * z_grb).sum(-1)
                l_grade = F.smooth_l1_loss(gr_cos, gr_targs, beta=0.08)

                l_sim = 0.9 * l_c2w + 0.8 * l_att + 0.8 * l_ant + 1.4 * l_grade + 0.45 * l_xling_align + 1.20 * l_xling_gram

                l_mlm = raw_model.forward_mlm_loss(mx, my)
                loss = 1.2 * l_wic + 1.3 * l_sim + 0.20 * l_mlm

            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"NaN/Inf in Stage 2 v6 at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt2.step()

            sums["loss"] += float(loss.item())
            sums["bem"] += float(l_bem.item())
            sums["bss"] += float(l_bem_ss.item())
            sums["wmar"] += float(l_wmar.item())
            sums["c2we"] += float(l_c2w_en.item())
            sums["c2wp"] += float(l_c2w_pt.item())
            sums["xal"] += float(l_xling_align.item())
            sums["xgr"] += float(l_xling_gram.item())
            sums["att"] += float(l_att.item())
            sums["ante"] += float(l_ant_en.item())
            sums["antp"] += float(l_ant_pt.item())
            sums["grd"] += float(l_grade.item())
            sums["mlm"] += float(l_mlm.item())
            cnt += 1

            if step % log_every == 0 or step == args.stage2_steps:
                dt = time.time() - t_s2
                print(
                    f"[stage2-v6] step {step}/{args.stage2_steps} loss={sums['loss']/cnt:.4f} "
                    f"(bem={sums['bem']/cnt:.3f} bss={sums['bss']/cnt:.3f} wm={sums['wmar']/cnt:.3f} "
                    f"c2w={sums['c2we']/cnt:.3f}/{sums['c2wp']/cnt:.3f} xal={sums['xal']/cnt:.3f} xgr={sums['xgr']/cnt:.3f} "
                    f"att={sums['att']/cnt:.3f} ant={sums['ante']/cnt:.3f}/{sums['antp']/cnt:.3f} grd={sums['grd']/cnt:.3f} "
                    f"mlm={sums['mlm']/cnt:.3f}) lr_m={mult:.3f} elapsed={dt:.1f}s",
                    flush=True,
                )
                sums.clear()
                cnt = 0

            if step % eval_every == 0 or step == args.stage2_steps:
                cal = calibrate_wic_internal_v3(raw_model, tok, wn, device, abtt=None, mask_blend=w_blend)
                mb_best = float(cal.get("mask_blend", w_blend))
                ev = eval_readonly_benchmarks(
                    raw_model, tok, wn, wic_rows, simlex_en, simlex_pt, device,
                    abtt=None, calib=cal, mask_blend=mb_best,
                )
                xc = _eval_xling_cone()
                print(
                    f"[stage2-eval] step={step} int_val={cal['acc_bienc']*100:.2f}%(raw={cal['acc_raw']*100:.2f}%,n={cal['n_pairs']},mb={mb_best:.2f},ws={cal['ws']:.2f},b={cal['beta']:.0f}) | "
                    f"RO_WiC_raw={ev['wic_acc']*100:.2f}%(orc={ev['wic_oracle_acc']*100:.2f}%) "
                    f"RO_WiC_bienc={ev['wic_bienc_acc']*100:.2f}%(orc={ev['wic_bienc_oracle_acc']*100:.2f}%) | "
                    f"RO_SL_W={ev['simlex_en_rho']:.4f}/{ev['simlex_pt_rho']:.4f}(iv={ev['simlex_pt_invocab_rho']:.4f},{_fmt_pt_pos(ev)}) "
                    f"RO_SL_C={ev['simlex_en_concept_rho']:.4f}/{ev['simlex_pt_concept_rho']:.4f} | "
                    f"xling=(aln={xc['align_cos']:.3f},rEN={xc['rand_en']:.3f},rPT={xc['rand_pt']:.3f},gram={xc['gram_rho']:.4f})",
                    flush=True,
                )
                if cal["acc_bienc"] >= best_int_acc:
                    best_int_acc = cal["acc_bienc"]
                    best_xling_gram = xc["gram_rho"]
                    best_step = step
                    best_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                if step == args.stage2_steps:
                    final_int_acc = cal["acc_bienc"]
                    final_xling_gram = xc["gram_rho"]

        raw_model.set_dropout(0.0)
        if (
            best_state is not None
            and best_step != args.stage2_steps
            and best_int_acc > final_int_acc + 0.008
            and best_xling_gram >= final_xling_gram - 0.015
        ):
            raw_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            print(
                f"[stage2-v6] restored best checkpoint from step={best_step} "
                f"(int_val={best_int_acc*100:.2f}% vs final={final_int_acc*100:.2f}%, gram={best_xling_gram:.4f})",
                flush=True,
            )
        else:
            print(
                f"[stage2-v6] kept final step={args.stage2_steps} checkpoint "
                f"(int_val={final_int_acc*100:.2f}%, best={best_int_acc*100:.2f}%@{best_step}, gram={final_xling_gram:.4f})",
                flush=True,
            )

    # Copy sent_proj -> vis_proj so M146-2 starts cleanly aligned.
    with torch.no_grad():
        raw_model.vis_proj.weight.copy_(raw_model.sent_proj.weight)

    w_blend = float(args.wic_mask_blend)
    cal_raw = calibrate_wic_internal_v3(raw_model, tok, wn, device, abtt=None, mask_blend=w_blend)
    mb_raw = float(cal_raw.get("mask_blend", w_blend))
    ev_raw = eval_readonly_benchmarks(
        raw_model, tok, wn, wic_rows, simlex_en, simlex_pt, device,
        abtt=None, calib=cal_raw, mask_blend=mb_raw,
    )
    print(
        f"[final-raw]  int_val_bienc={cal_raw['acc_bienc']*100:.2f}%(raw={cal_raw['acc_raw']*100:.2f}%,mb={mb_raw:.2f},wc={cal_raw['wc']:.2f},ws={cal_raw['ws']:.2f},beta={cal_raw['beta']:.0f},thr={cal_raw['thr_bienc']:.3f}) | "
        f"RO_WiC_raw={ev_raw['wic_acc']*100:.2f}%(orc={ev_raw['wic_oracle_acc']*100:.2f}%) "
        f"RO_WiC_bienc={ev_raw['wic_bienc_acc']*100:.2f}%(orc={ev_raw['wic_bienc_oracle_acc']*100:.2f}%) | "
        f"RO_SL_W={ev_raw['simlex_en_rho']:.4f}/{ev_raw['simlex_pt_rho']:.4f} "
        f"RO_SL_C={ev_raw['simlex_en_concept_rho']:.4f}/{ev_raw['simlex_pt_concept_rho']:.4f}",
        flush=True,
    )

    abtt = None
    cal_abtt, ev_abtt = cal_raw, ev_raw
    used_abtt_k = 0
    if args.abtt_k > 0:
        cand_abtt = fit_abtt(raw_model, tok, val_texts, device, k=args.abtt_k)
        cand_cal = calibrate_wic_internal_v3(raw_model, tok, wn, device, abtt=cand_abtt, mask_blend=w_blend)
        mb_cand = float(cand_cal.get("mask_blend", w_blend))
        cand_ev = eval_readonly_benchmarks(
            raw_model, tok, wn, wic_rows, simlex_en, simlex_pt, device,
            abtt=cand_abtt, calib=cand_cal, mask_blend=mb_cand,
        )
        if cand_cal["acc_bienc"] > cal_raw["acc_bienc"]:
            abtt, cal_abtt, ev_abtt = cand_abtt, cand_cal, cand_ev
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
        "variant": "s2v6_bem_ss_xling_gram_pt_clean",
        "tok_head": "top4_mean_lin_v4",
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
            "tok_head": "top4_mean_lin_v4",
            "mask_id": MASK_ID,
            "bos_id": BOS_ID,
            "eos_id": EOS_ID,
            "pad_id": PAD_ID,
            "exclude_eos_from_sent_pool": True,
        },
        "params": n_params,
        "wic_mask_blend": float(cal_abtt.get("mask_blend", w_blend)),
        "wic_ctx_weight": cal_abtt["wc"],
        "wic_sense_weight": cal_abtt["ws"],
        "wic_bienc_beta": cal_abtt["beta"],
        "wic_same_threshold": cal_abtt["thr_bienc"],
        "bpe_sha256": hashlib.sha256(args.bpe_json.read_bytes()).hexdigest(),
        "nrfp32_sha256": hashlib.sha256(nrfp_out.read_bytes()).hexdigest(),
        "wic_excluded_examples": wn["wic_excluded"],
        "post_filter_wic_overlap": wn["post_overlap"],
        "internal_calib_raw": cal_raw,
        "internal_calib_abtt": cal_abtt,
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
