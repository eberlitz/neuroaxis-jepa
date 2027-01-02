//! `M126` (`D-155`): Dedicated Serial `ThoughtIR -> Text` Prefix-LM Realizer (`ThoughtRealizerPrefixLM`).
//!
//! Pure-Rust `Burn` architecture designed for bidirectional comprehension of structured
//! `ThoughtIR` / `CodeEditIR` prefixes (`<bos> <ir> ... </ir>`) and crisp 1D causal serial
//! generation (`<out> ... <eos>`), with:
//! - Exact profiles: `Pilot65M` (`58,737,152` params) and `Primary136M` (`136,474,368` params)
//! - Fresh `16,384`-vocab invertible polyglot text + code UTF-8 `RealizerBpeTokenizer` (`0` `<unk>`)
//! - Pre-`RMSNorm` (`F32` variance accumulation), split-half 1D-`RoPE` (`max_seq_len = 2,048`)
//! - Grouped-Query Attention (`GQA`, `12Q/4KV` or `8Q/4KV`) + SwiGLU (`gate`/`up`/`down`, bias-free)
//! - Prefix-LM attention mask + GQA KV cache (`prefill_prefix` + `decode_step`)
//! - Optional `r = 8..16` LoRA language/code pack hook (`RealizerLoraPack`, zero trunk mutation)
//! - `Q8_0` CPU fallback (`ThoughtRealizerQ8Cpu`, `0` VRAM)
//! - Cross-framework canonical `FP32` weight loader/exporter (`NRFP32\0\x01`, `[out_dim, in_dim]`)
//!   alongside native Burn `.bpk` checkpoint + `.meta.json` persistence.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{FloatDType, Int, TensorData, activation};
use serde::{Deserialize, Serialize};

use crate::{GroundingError, load_module_checkpoint_cast, save_module_checkpoint_fp32};

// ---------------------------------------------------------------------------
// Fresh 16,384 Polyglot Text + Code Byte-Level BPE Tokenizer
// ---------------------------------------------------------------------------

pub const REALIZER_PAD_ID: u16 = 0;
pub const REALIZER_BOS_ID: u16 = 1;
pub const REALIZER_EOS_ID: u16 = 2;
pub const REALIZER_IR_OPEN_ID: u16 = 3;
pub const REALIZER_IR_CLOSE_ID: u16 = 4;
pub const REALIZER_OUT_ID: u16 = 5;
pub const REALIZER_CTX_OPEN_ID: u16 = 6;
pub const REALIZER_CTX_CLOSE_ID: u16 = 7;
pub const REALIZER_BYTE_BASE_ID: u16 = 16;
pub const REALIZER_MERGES_BASE_ID: u16 = REALIZER_BYTE_BASE_ID + 256; // 272
pub const REALIZER_DEFAULT_VOCAB_SIZE: usize = 16_384;

pub const REALIZER_CANONICAL_MAGIC: &[u8; 8] = b"NRFP32\0\x01";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RealizerBpeFile {
    version: u32,
    vocab_size: usize,
    special_tokens: Vec<String>,
    merges: Vec<(u16, u16)>,
}

/// Fresh invertible byte-level UTF-8 BPE tokenizer tailored for multilingual prose (`EN`/`PT`/`ES`/`DE`),
/// `ThoughtIR`/`CodeEditIR` S-expressions, and polyglot code indentation & multi-char operators.
#[derive(Debug, Clone)]
pub struct RealizerBpeTokenizer {
    vocab_size: usize,
    merges: Vec<(u16, u16)>,
    merge_rank: HashMap<(u16, u16), u16>,
    id_to_bytes: Vec<Vec<u8>>,
}

#[inline]
fn is_code_op_byte(b: u8) -> bool {
    matches!(
        b,
        b':' | b'=' | b'-' | b'>' | b'<' | b'!' | b'&' | b'|' | b'+' | b'*' | b'%' | b'/' | b'~' | b'^' | b'?'
    )
}

/// Lossless space-decoupled polyglot text + code pre-tokenizer:
/// 1. Pure word/UTF-8 identifier runs (NO leading space attached — guarantees 100% identical
///    token IDs inside `<ir>` quotes, `<out>` sentence starts, after spaces, and inside code delimiters)
/// 2. ASCII digit runs (max 4 digits)
/// 3. Horizontal indentation whitespace runs (`' '` / `'\t'`, max 16 bytes; single `' '` is standalone)
/// 4. Code operator runs (`:=-><!&|+*%/~^?`, max 4 bytes) so `::`, `->`, `=>`, `!==` merge
/// 5. Single punctuation/delimiter/newline byte (UTF-8 safe).
pub fn pretokenize_polyglot_text_code(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut chunks = Vec::new();
    let mut i = 0usize;

    while i < n {
        let chunk_start = i;
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b >= 0x80 || b == b'_' {
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] >= 0x80 || bytes[i] == b'_') {
                i += 1;
            }
        } else if b.is_ascii_digit() {
            let run_start = i;
            while i < n && bytes[i].is_ascii_digit() && (i - run_start) < 4 {
                i += 1;
            }
        } else if b == b' ' || b == b'\t' {
            let run_start = i;
            while i < n && (bytes[i] == b' ' || bytes[i] == b'\t') && (i - run_start) < 16 {
                i += 1;
            }
        } else if is_code_op_byte(b) {
            let run_start = i;
            while i < n && is_code_op_byte(bytes[i]) && (i - run_start) < 4 {
                i += 1;
            }
        } else {
            // Single ASCII delimiter / newline / punctuation byte.
            i += 1;
        }
        if i > chunk_start {
            chunks.push(&text[chunk_start..i]);
        } else {
            i += 1;
        }
    }
    chunks
}

impl RealizerBpeTokenizer {
    pub fn byte_only(vocab_size: usize) -> Self {
        Self::from_merges(vocab_size, Vec::new())
    }

    pub fn from_merges(vocab_size: usize, merges: Vec<(u16, u16)>) -> Self {
        let eff_vocab = vocab_size.max(REALIZER_MERGES_BASE_ID as usize);
        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); eff_vocab];
        for b in 0u16..256 {
            id_to_bytes[(REALIZER_BYTE_BASE_ID + b) as usize] = vec![b as u8];
        }
        let mut merge_rank: HashMap<(u16, u16), u16> = HashMap::with_capacity(merges.len());
        for (idx, &(a, b)) in merges.iter().enumerate() {
            let new_id = REALIZER_MERGES_BASE_ID + (idx as u16);
            if (new_id as usize) >= eff_vocab {
                break;
            }
            merge_rank.insert((a, b), new_id);
            let mut combined = Vec::new();
            if let Some(ba) = id_to_bytes.get(a as usize) {
                combined.extend_from_slice(ba);
            }
            if let Some(bb) = id_to_bytes.get(b as usize) {
                combined.extend_from_slice(bb);
            }
            id_to_bytes[new_id as usize] = combined;
        }
        Self {
            vocab_size: eff_vocab,
            merges,
            merge_rank,
            id_to_bytes,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    pub fn merges(&self) -> &[(u16, u16)] {
        &self.merges
    }

    pub fn token_bytes(&self, id: u16) -> Option<&[u8]> {
        self.id_to_bytes.get(id as usize).map(Vec::as_slice)
    }

    /// Trains a fresh polyglot text + code byte-level BPE tokenizer from `texts`.
    pub fn train_from_texts(texts: &[&str], target_vocab_size: usize) -> Self {
        let vocab_size = target_vocab_size.max(REALIZER_MERGES_BASE_ID as usize);
        let max_merges = vocab_size.saturating_sub(REALIZER_MERGES_BASE_ID as usize);
        if max_merges == 0 || texts.is_empty() {
            return Self::byte_only(vocab_size);
        }

        // Count unique pre-tokenized chunks.
        let mut chunk_counts: HashMap<&str, u64> = HashMap::new();
        for text in texts {
            for ch in pretokenize_polyglot_text_code(text) {
                if !ch.is_empty() {
                    *chunk_counts.entry(ch).or_insert(0) += 1;
                }
            }
        }

        let mut words: Vec<(Vec<u16>, u64)> = chunk_counts
            .into_iter()
            .filter(|(s, _)| s.len() >= 2)
            .map(|(s, cnt)| {
                let ids: Vec<u16> = s
                    .as_bytes()
                    .iter()
                    .map(|&b| REALIZER_BYTE_BASE_ID + b as u16)
                    .collect();
                (ids, cnt)
            })
            .collect();

        // Build pair frequencies and inverted index (pair -> word indices).
        let mut pair_counts: HashMap<(u16, u16), i64> = HashMap::new();
        let mut pair_words: HashMap<(u16, u16), HashSet<usize>> = HashMap::new();
        for (wi, (ids, cnt)) in words.iter().enumerate() {
            for w in ids.windows(2) {
                let p = (w[0], w[1]);
                *pair_counts.entry(p).or_insert(0) += *cnt as i64;
                pair_words.entry(p).or_default().insert(wi);
            }
        }

        let mut heap: BinaryHeap<(i64, Reverse<(u16, u16)>)> = BinaryHeap::new();
        for (&p, &c) in &pair_counts {
            if c >= 2 {
                heap.push((c, Reverse(p)));
            }
        }

        let mut merges: Vec<(u16, u16)> = Vec::with_capacity(max_merges);
        while merges.len() < max_merges {
            let best = loop {
                let Some((cnt, Reverse(pair))) = heap.pop() else {
                    break None;
                };
                let cur = pair_counts.get(&pair).copied().unwrap_or(0);
                if cur == cnt && cur >= 2 {
                    break Some(pair);
                }
            };
            let Some((a, b)) = best else {
                break;
            };
            let new_id = REALIZER_MERGES_BASE_ID + merges.len() as u16;
            merges.push((a, b));

            let Some(affected) = pair_words.remove(&(a, b)) else {
                pair_counts.remove(&(a, b));
                continue;
            };
            pair_counts.remove(&(a, b));

            let mut touched: HashSet<(u16, u16)> = HashSet::new();
            for wi in affected {
                let (ref mut ids, cnt) = words[wi];
                if ids.len() < 2 {
                    continue;
                }
                let mut contains_pair = false;
                for w in ids.windows(2) {
                    if w[0] == a && w[1] == b {
                        contains_pair = true;
                        break;
                    }
                }
                if !contains_pair {
                    continue;
                }
                let cnt_i = cnt as i64;
                // Subtract old pairs.
                for w in ids.windows(2) {
                    let p = (w[0], w[1]);
                    if let Some(v) = pair_counts.get_mut(&p) {
                        *v -= cnt_i;
                        touched.insert(p);
                    }
                }
                // Apply merge left-to-right.
                let mut next_ids = Vec::with_capacity(ids.len());
                let mut j = 0usize;
                while j < ids.len() {
                    if j + 1 < ids.len() && ids[j] == a && ids[j + 1] == b {
                        next_ids.push(new_id);
                        j += 2;
                    } else {
                        next_ids.push(ids[j]);
                        j += 1;
                    }
                }
                *ids = next_ids;
                // Add new pairs.
                for w in ids.windows(2) {
                    let p = (w[0], w[1]);
                    *pair_counts.entry(p).or_insert(0) += cnt_i;
                    pair_words.entry(p).or_default().insert(wi);
                    touched.insert(p);
                }
            }
            for p in touched {
                if let Some(&c) = pair_counts.get(&p) {
                    if c >= 2 {
                        heap.push((c, Reverse(p)));
                    }
                }
            }
        }

        Self::from_merges(vocab_size, merges)
    }

    fn encode_chunk(&self, chunk: &str, out: &mut Vec<u16>) {
        let bytes = chunk.as_bytes();
        if bytes.is_empty() {
            return;
        }
        let mut ids: Vec<u16> = bytes.iter().map(|&b| REALIZER_BYTE_BASE_ID + b as u16).collect();
        if ids.len() >= 2 && !self.merge_rank.is_empty() {
            loop {
                let mut best_rank = u16::MAX;
                let mut best_pair = (0u16, 0u16);
                for w in ids.windows(2) {
                    if let Some(&rank) = self.merge_rank.get(&(w[0], w[1])) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_pair = (w[0], w[1]);
                        }
                    }
                }
                if best_rank == u16::MAX {
                    break;
                }
                let mut next = Vec::with_capacity(ids.len());
                let mut j = 0usize;
                while j < ids.len() {
                    if j + 1 < ids.len() && ids[j] == best_pair.0 && ids[j + 1] == best_pair.1 {
                        next.push(best_rank);
                        j += 2;
                    } else {
                        next.push(ids[j]);
                        j += 1;
                    }
                }
                ids = next;
                if ids.len() < 2 {
                    break;
                }
            }
        }
        out.extend_from_slice(&ids);
    }

    /// Losslessly encodes arbitrary UTF-8 text or code into token IDs (`0` `<unk>`).
    pub fn encode(&self, text: &str) -> Vec<u16> {
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        for ch in pretokenize_polyglot_text_code(text) {
            self.encode_chunk(ch, &mut out);
        }
        out
    }

    /// Encodes a `ThoughtIR` / `CodeEditIR` prefix as `<bos> <ir> ... </ir>`.
    pub fn encode_ir_prefix(&self, ir_sexpr: &str) -> Vec<u16> {
        let mut out = Vec::with_capacity(ir_sexpr.len() / 2 + 4);
        out.push(REALIZER_BOS_ID);
        out.push(REALIZER_IR_OPEN_ID);
        for ch in pretokenize_polyglot_text_code(ir_sexpr) {
            self.encode_chunk(ch, &mut out);
        }
        out.push(REALIZER_IR_CLOSE_ID);
        out
    }

    /// Encodes an optional read-only `<ctx>...</ctx>` prefix followed by `<ir>...</ir>` (`M138`).
    /// When `ctx` is `None` or blank, matches [`Self::encode_ir_prefix`] token-for-token so
    /// context-free `EmitCodeEdit` (`M134`) weights and LoRAs stay 100% compatible.
    pub fn encode_ctx_and_ir_prefix(&self, ctx: Option<&str>, ir_sexpr: &str) -> Vec<u16> {
        let clean_ctx = ctx.map(str::trim).filter(|s| !s.is_empty());
        let Some(c) = clean_ctx else {
            return self.encode_ir_prefix(ir_sexpr);
        };
        let mut out = Vec::with_capacity((c.len() + ir_sexpr.len()) / 2 + 8);
        out.push(REALIZER_BOS_ID);
        out.push(REALIZER_CTX_OPEN_ID);
        for ch in pretokenize_polyglot_text_code(c) {
            self.encode_chunk(ch, &mut out);
        }
        out.push(REALIZER_CTX_CLOSE_ID);
        out.push(REALIZER_IR_OPEN_ID);
        for ch in pretokenize_polyglot_text_code(ir_sexpr) {
            self.encode_chunk(ch, &mut out);
        }
        out.push(REALIZER_IR_CLOSE_ID);
        out
    }

    /// Encodes `(ctx, ir_sexpr, out_text)` for `M138` Stage-2 SFT training.
    pub fn encode_ctx_pair(
        &self,
        ctx: Option<&str>,
        ir_sexpr: &str,
        out_text: &str,
    ) -> (Vec<u16>, usize) {
        let mut tokens = self.encode_ctx_and_ir_prefix(ctx, ir_sexpr);
        let prefix_len = tokens.len();
        tokens.push(REALIZER_OUT_ID);
        for ch in pretokenize_polyglot_text_code(out_text) {
            self.encode_chunk(ch, &mut tokens);
        }
        tokens.push(REALIZER_EOS_ID);
        (tokens, prefix_len)
    }

    /// Encodes `(ir_sexpr, out_text)` as:
    /// `([<bos>, <ir>, ..ir.., </ir>, <out>, ..out.., <eos>], prefix_len)`
    /// where `tokens[0..prefix_len]` is the bidirectional prefix and `tokens[prefix_len] == <out>`.
    pub fn encode_pair(&self, ir_sexpr: &str, out_text: &str) -> (Vec<u16>, usize) {
        let mut tokens = self.encode_ir_prefix(ir_sexpr);
        let prefix_len = tokens.len();
        tokens.push(REALIZER_OUT_ID);
        for ch in pretokenize_polyglot_text_code(out_text) {
            self.encode_chunk(ch, &mut tokens);
        }
        tokens.push(REALIZER_EOS_ID);
        (tokens, prefix_len)
    }

    /// Decodes token IDs back to UTF-8 text, skipping reserved special tokens (`0..16`).
    pub fn decode(&self, ids: &[u16]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            if id < REALIZER_BYTE_BASE_ID {
                continue;
            }
            if let Some(tok_bytes) = self.id_to_bytes.get(id as usize) {
                bytes.extend_from_slice(tok_bytes);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn save_json(&self, path: &Path) -> Result<(), GroundingError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| GroundingError::Store(e.to_string()))?;
            }
        }
        let file_data = RealizerBpeFile {
            version: 1,
            vocab_size: self.vocab_size,
            special_tokens: vec![
                "<pad>".into(),
                "<bos>".into(),
                "<eos>".into(),
                "<ir>".into(),
                "</ir>".into(),
                "<out>".into(),
                "<ctx>".into(),
                "</ctx>".into(),
            ],
            merges: self.merges.clone(),
        };
        let bytes = serde_json::to_vec(&file_data)
            .map_err(|e| GroundingError::Store(format!("serialize realizer bpe: {e}")))?;
        let mut f = File::create(path).map_err(|e| GroundingError::Store(e.to_string()))?;
        f.write_all(&bytes)
            .map_err(|e| GroundingError::Store(e.to_string()))?;
        Ok(())
    }

    pub fn load_json(path: &Path) -> Result<Self, GroundingError> {
        let raw = fs::read(path).map_err(|e| GroundingError::Store(format!("read bpe: {e}")))?;
        let parsed: RealizerBpeFile = serde_json::from_slice(&raw)
            .map_err(|e| GroundingError::Store(format!("parse realizer bpe: {e}")))?;
        Ok(Self::from_merges(parsed.vocab_size, parsed.merges))
    }
}

// ---------------------------------------------------------------------------
// Configuration & Profiles
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThoughtRealizerProfile {
    Pilot65M,
    Primary136M,
}

impl ThoughtRealizerProfile {
    pub fn parse_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pilot65m" | "pilot" | "65m" | "58m" => Some(Self::Pilot65M),
            "primary136m" | "primary" | "136m" | "136.5m" => Some(Self::Primary136M),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pilot65M => "pilot65m",
            Self::Primary136M => "primary136m",
        }
    }

    pub fn expected_param_count(&self) -> usize {
        match self {
            Self::Pilot65M => 58_737_152,
            Self::Primary136M => 136_474_368,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThoughtRealizerConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
}

impl ThoughtRealizerConfig {
    pub fn for_profile(profile: ThoughtRealizerProfile) -> Self {
        match profile {
            ThoughtRealizerProfile::Pilot65M => Self {
                vocab_size: REALIZER_DEFAULT_VOCAB_SIZE,
                d_model: 512,
                n_layers: 16,
                n_heads: 8,
                n_kv_heads: 4,
                head_dim: 64,
                d_ff: 1_536,
                max_seq_len: 2_048,
                rope_theta: 10_000.0,
                rms_eps: 1e-5,
            },
            ThoughtRealizerProfile::Primary136M => Self {
                vocab_size: REALIZER_DEFAULT_VOCAB_SIZE,
                d_model: 768,
                n_layers: 18,
                n_heads: 12,
                n_kv_heads: 4,
                head_dim: 64,
                d_ff: 2_304,
                max_seq_len: 2_048,
                rope_theta: 10_000.0,
                rms_eps: 1e-5,
            },
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn expected_params(&self) -> usize {
        let embed = self.vocab_size * self.d_model;
        let q = self.d_model * self.q_dim();
        let k = self.d_model * self.kv_dim();
        let v = self.d_model * self.kv_dim();
        let o = self.q_dim() * self.d_model;
        let ffn = 3 * self.d_model * self.d_ff;
        let norms = 2 * self.d_model;
        embed + self.n_layers * (q + k + v + o + ffn + norms) + self.d_model
    }

    pub fn validate(&self) -> Result<(), GroundingError> {
        if self.n_heads == 0 || self.n_kv_heads == 0 || !self.n_heads.is_multiple_of(self.n_kv_heads)
        {
            return Err(GroundingError::InvalidConfig(format!(
                "n_heads ({}) must be a positive multiple of n_kv_heads ({})",
                self.n_heads, self.n_kv_heads
            )));
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err(GroundingError::InvalidConfig(format!(
                "head_dim ({}) must be positive and even",
                self.head_dim
            )));
        }
        if self.q_dim() != self.d_model {
            return Err(GroundingError::InvalidConfig(format!(
                "n_heads * head_dim ({}) must equal d_model ({})",
                self.q_dim(),
                self.d_model
            )));
        }
        Ok(())
    }
}

impl Default for ThoughtRealizerConfig {
    fn default() -> Self {
        Self::for_profile(ThoughtRealizerProfile::Primary136M)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThoughtRealizerMeta {
    pub version: u32,
    pub profile: String,
    pub config: ThoughtRealizerConfig,
    pub param_count: usize,
    pub bpe_vocab_size: usize,
    pub stage: String,
    #[serde(default)]
    pub source_note: String,
    #[serde(default)]
    pub train_tokens_stage1: u64,
    #[serde(default)]
    pub train_pairs_stage2: u64,
    #[serde(default)]
    pub final_val_loss: Option<f32>,
}

pub fn realizer_meta_path(ckpt_path: &Path) -> PathBuf {
    ckpt_path.with_extension("meta.json")
}

impl ThoughtRealizerMeta {
    pub fn save_for_ckpt(&self, ckpt_path: &Path) -> Result<(), GroundingError> {
        let meta_path = realizer_meta_path(ckpt_path);
        if let Some(parent) = meta_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| GroundingError::Store(e.to_string()))?;
            }
        }
        let body = serde_json::to_vec_pretty(self)
            .map_err(|e| GroundingError::Store(format!("serialize realizer meta: {e}")))?;
        fs::write(&meta_path, body)
            .map_err(|e| GroundingError::Store(format!("write realizer meta: {e}")))?;
        Ok(())
    }

    pub fn load_for_ckpt(ckpt_path: &Path) -> Result<Self, GroundingError> {
        let meta_path = realizer_meta_path(ckpt_path);
        let raw = fs::read_to_string(&meta_path)
            .map_err(|e| GroundingError::Store(format!("read {}: {e}", meta_path.display())))?;
        serde_json::from_str(&raw)
            .map_err(|e| GroundingError::Store(format!("parse {}: {e}", meta_path.display())))
    }
}

// ---------------------------------------------------------------------------
// Pre-RMSNorm & Split-Half 1D-RoPE
// ---------------------------------------------------------------------------

#[derive(Module, Debug)]
pub struct RealizerRmsNorm {
    pub weight: Param<Tensor<1>>,
    pub eps: f32,
}

impl RealizerRmsNorm {
    pub fn new(d_model: usize, eps: f32, device: &Device) -> Self {
        let weight = Tensor::<1>::ones([d_model], device);
        Self {
            weight: Param::from_tensor(weight),
            eps,
        }
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let orig_dtype = x.dtype();
        let x_f32 = x.cast(FloatDType::F32);
        let ms = x_f32.clone().square().mean_dim(2);
        let inv_rms = ms.add_scalar(self.eps.max(1e-12)).sqrt().recip();
        let norm = (x_f32 * inv_rms).cast(orig_dtype);
        let d = self.weight.val().dims()[0];
        let w = self.weight.val().reshape([1, 1, d]);
        norm * w
    }
}

/// Computes split-half 1D-RoPE `(cos, sin)` tables of shape `[seq, head_dim / 2]` for positions
/// `start_pos .. start_pos + seq`. Matches PyTorch formula:
/// `inv_freq[i] = 1.0 / (theta ** (2 * i / head_dim))`, `angles[p, i] = p * inv_freq[i]`.
pub fn build_1d_rope_cos_sin_table(
    start_pos: usize,
    seq_len: usize,
    head_dim: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos_v = vec![0.0f32; seq_len * half];
    let mut sin_v = vec![0.0f32; seq_len * half];
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32))
        .collect();
    for s in 0..seq_len {
        let p = (start_pos + s) as f32;
        let off = s * half;
        for i in 0..half {
            let angle = p * inv_freq[i];
            cos_v[off + i] = angle.cos();
            sin_v[off + i] = angle.sin();
        }
    }
    (cos_v, sin_v)
}

pub(crate) fn build_1d_rope_tensors(
    start_pos: usize,
    seq_len: usize,
    head_dim: usize,
    theta: f32,
    dtype: FloatDType,
    device: &Device,
) -> (Tensor<4>, Tensor<4>) {
    let half = head_dim / 2;
    let (cos_v, sin_v) = build_1d_rope_cos_sin_table(start_pos, seq_len, head_dim, theta);
    let cos_t = Tensor::<4>::from_data(TensorData::new(cos_v, [1, 1, seq_len, half]), device)
        .cast(dtype);
    let sin_t = Tensor::<4>::from_data(TensorData::new(sin_v, [1, 1, seq_len, half]), device)
        .cast(dtype);
    (cos_t, sin_t)
}

pub(crate) fn apply_split_half_rope(x: Tensor<4>, cos: &Tensor<4>, sin: &Tensor<4>) -> Tensor<4> {
    let [b, h, l, d] = x.dims();
    let half = d / 2;
    let x1 = x.clone().slice([0..b, 0..h, 0..l, 0..half]);
    let x2 = x.slice([0..b, 0..h, 0..l, half..d]);
    let y1 = x1.clone() * cos.clone() - x2.clone() * sin.clone();
    let y2 = x2 * cos.clone() + x1 * sin.clone();
    Tensor::cat(vec![y1, y2], 3)
}

fn repeat_kv_heads(kv: Tensor<4>, group_size: usize) -> Tensor<4> {
    if group_size == 1 {
        return kv;
    }
    let [b, n_kv, l, hd] = kv.dims();
    kv.reshape([b, n_kv, 1, l, hd])
        .expand([b, n_kv, group_size, l, hd])
        .reshape([b, n_kv * group_size, l, hd])
}

/// Builds the Prefix-LM additive attention bias tensor `[B, 1, L, L]`:
/// - For each batch item `b` with prefix length `p = prefix_lens[b]`:
///   - Prefix queries `q < p` attend bidirectionally to keys `k < p` ONLY.
///   - Target queries `q >= p` attend to all keys `k <= q`.
/// - Padded positions (if `key_valid_lens` is given) are masked to `-1e4`.
pub fn build_prefix_lm_attn_bias(
    batch: usize,
    seq_len: usize,
    prefix_lens: &[usize],
    valid_lens: Option<&[usize]>,
    device: &Device,
) -> Tensor<4> {
    let mut flat = vec![0.0f32; batch * seq_len * seq_len];
    for b in 0..batch {
        let p = prefix_lens.get(b).copied().unwrap_or(seq_len).min(seq_len);
        let v = valid_lens
            .and_then(|vl| vl.get(b).copied())
            .unwrap_or(seq_len)
            .min(seq_len);
        let boff = b * seq_len * seq_len;
        for q in 0..seq_len {
            let qoff = boff + q * seq_len;
            let allowed_end = if q < p { p } else { q + 1 }.min(v);
            for k in allowed_end..seq_len {
                flat[qoff + k] = -1.0e4;
            }
        }
    }
    Tensor::<4>::from_data(TensorData::new(flat, [batch, 1, seq_len, seq_len]), device)
}

// ---------------------------------------------------------------------------
// Optional r=8..16 LoRA Language / Code Pack
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealizerLoraConfig {
    pub rank: usize,
    pub alpha: f32,
    pub d_model: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub d_ff: usize,
    pub n_layers: usize,
}

impl RealizerLoraConfig {
    pub fn for_model(cfg: &ThoughtRealizerConfig, rank: usize, alpha: f32) -> Self {
        Self {
            rank,
            alpha,
            d_model: cfg.d_model,
            q_dim: cfg.q_dim(),
            kv_dim: cfg.kv_dim(),
            d_ff: cfg.d_ff,
            n_layers: cfg.n_layers,
        }
    }

    pub fn expected_params(&self) -> usize {
        let r = self.rank;
        let q = r * (self.d_model + self.q_dim);
        let k = r * (self.d_model + self.kv_dim);
        let v = r * (self.d_model + self.kv_dim);
        let o = r * (self.q_dim + self.d_model);
        let gate = r * (self.d_model + self.d_ff);
        let up = r * (self.d_model + self.d_ff);
        let down = r * (self.d_ff + self.d_model);
        self.n_layers * (q + k + v + o + gate + up + down)
    }

    pub fn scale(&self) -> f32 {
        if self.rank == 0 {
            0.0
        } else {
            self.alpha / self.rank as f32
        }
    }
}

#[derive(Module, Debug)]
pub struct LoraLinearPair {
    pub a: Linear,
    pub b: Linear,
}

impl LoraLinearPair {
    pub fn new(d_in: usize, d_out: usize, rank: usize, device: &Device) -> Self {
        Self {
            a: LinearConfig::new(d_in, rank)
                .with_bias(false)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
            b: LinearConfig::new(rank, d_out)
                .with_bias(false)
                .with_initializer(Initializer::Zeros)
                .init(device),
        }
    }

    pub fn delta(&self, x: Tensor<3>, scale: f32) -> Tensor<3> {
        self.b.forward(self.a.forward(x)).mul_scalar(scale)
    }
}

#[derive(Module, Debug)]
pub struct RealizerLoraLayer {
    pub q: LoraLinearPair,
    pub k: LoraLinearPair,
    pub v: LoraLinearPair,
    pub o: LoraLinearPair,
    pub gate: LoraLinearPair,
    pub up: LoraLinearPair,
    pub down: LoraLinearPair,
}

impl RealizerLoraLayer {
    pub fn new(cfg: &RealizerLoraConfig, device: &Device) -> Self {
        let r = cfg.rank;
        Self {
            q: LoraLinearPair::new(cfg.d_model, cfg.q_dim, r, device),
            k: LoraLinearPair::new(cfg.d_model, cfg.kv_dim, r, device),
            v: LoraLinearPair::new(cfg.d_model, cfg.kv_dim, r, device),
            o: LoraLinearPair::new(cfg.q_dim, cfg.d_model, r, device),
            gate: LoraLinearPair::new(cfg.d_model, cfg.d_ff, r, device),
            up: LoraLinearPair::new(cfg.d_model, cfg.d_ff, r, device),
            down: LoraLinearPair::new(cfg.d_ff, cfg.d_model, r, device),
        }
    }
}

#[derive(Module, Debug)]
pub struct RealizerLoraPack {
    pub layers: Vec<RealizerLoraLayer>,
    pub scale: f32,
}

impl RealizerLoraPack {
    pub fn new(cfg: &RealizerLoraConfig, device: &Device) -> Self {
        let layers = (0..cfg.n_layers)
            .map(|_| RealizerLoraLayer::new(cfg, device))
            .collect();
        Self {
            layers,
            scale: cfg.scale(),
        }
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), GroundingError> {
        save_module_checkpoint_fp32(self, path).map_err(GroundingError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, GroundingError> {
        load_module_checkpoint_cast(self, path).map_err(GroundingError::Store)
    }

    /// `M143-2` (`R-377`): Merge multiple `RealizerLoraPack`s in a shared `KnOTS` joint-SVD basis
    /// before `TIES` sign election and rank-`target_rank` re-factorization.
    pub fn merge_knots_ties(
        packs: &[(&RealizerLoraPack, f64)],
        cfg: &KnotsMergeConfig,
        device: &Device,
    ) -> Result<(RealizerLoraPack, KnotsMergeReport), GroundingError> {
        if packs.is_empty() {
            return Err(GroundingError::InvalidConfig(
                "merge_knots_ties requires at least 1 input pack".into(),
            ));
        }
        if cfg.target_rank == 0 {
            return Err(GroundingError::InvalidConfig(
                "merge_knots_ties target_rank must be >= 1".into(),
            ));
        }
        if !cfg.target_alpha.is_finite() || cfg.target_alpha <= 0.0 {
            return Err(GroundingError::InvalidConfig(format!(
                "merge_knots_ties target_alpha must be finite and > 0, got {}",
                cfg.target_alpha
            )));
        }
        if !cfg.trim_density.is_finite() || cfg.trim_density <= 0.0 || cfg.trim_density > 1.0 {
            return Err(GroundingError::InvalidConfig(format!(
                "merge_knots_ties trim_density must be in (0.0, 1.0], got {}",
                cfg.trim_density
            )));
        }
        let n_layers = packs[0].0.layers.len();
        if n_layers == 0 {
            return Err(GroundingError::InvalidConfig(
                "merge_knots_ties input pack has 0 layers".into(),
            ));
        }
        for (idx, &(pack, weight)) in packs.iter().enumerate() {
            if pack.layers.len() != n_layers {
                return Err(GroundingError::InvalidConfig(format!(
                    "pack {idx} layer count {} != {n_layers}",
                    pack.layers.len()
                )));
            }
            if !weight.is_finite() || weight <= 0.0 {
                return Err(GroundingError::InvalidConfig(format!(
                    "pack {idx} weight must be finite and > 0, got {weight}"
                )));
            }
            if !pack.scale.is_finite() || pack.scale < 0.0 {
                return Err(GroundingError::InvalidConfig(format!(
                    "pack {idx} scale must be finite and >= 0, got {}",
                    pack.scale
                )));
            }
        }

        let target_scale = cfg.target_alpha / cfg.target_rank as f32;
        let mut out_layers = Vec::with_capacity(n_layers);
        let mut sum_recon = 0.0f64;
        let mut max_recon = 0.0f64;
        let mut sum_ret = 0.0f64;
        let mut min_ret = 1.0f64;
        let mut total_matrices = 0usize;

        for li in 0..n_layers {
            let mut merge_proj =
                |pick: fn(&RealizerLoraLayer) -> &LoraLinearPair| -> Result<LoraLinearPair, GroundingError> {
                    let sub: Vec<(&LoraLinearPair, f32, f64)> = packs
                        .iter()
                        .map(|&(p, w)| (pick(&p.layers[li]), p.scale, w))
                        .collect();
                    let (pair, recon_err, ret) = knots_ties_merge_pair(
                        &sub,
                        cfg.target_rank,
                        target_scale,
                        cfg.trim_density,
                        device,
                    )?;
                    sum_recon += recon_err;
                    if recon_err > max_recon {
                        max_recon = recon_err;
                    }
                    sum_ret += ret;
                    if ret < min_ret {
                        min_ret = ret;
                    }
                    total_matrices += 1;
                    Ok(pair)
                };

            let q = merge_proj(|l| &l.q)?;
            let k = merge_proj(|l| &l.k)?;
            let v = merge_proj(|l| &l.v)?;
            let o = merge_proj(|l| &l.o)?;
            let gate = merge_proj(|l| &l.gate)?;
            let up = merge_proj(|l| &l.up)?;
            let down = merge_proj(|l| &l.down)?;
            out_layers.push(RealizerLoraLayer {
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
            });
        }

        let denom = total_matrices.max(1) as f64;
        Ok((
            RealizerLoraPack {
                layers: out_layers,
                scale: target_scale,
            },
            KnotsMergeReport {
                num_packs: packs.len(),
                target_rank: cfg.target_rank,
                mean_recon_rel_err: sum_recon / denom,
                max_recon_rel_err: max_recon,
                mean_guardrail_retention: sum_ret / denom,
                min_guardrail_retention: min_ret,
                total_matrices,
            },
        ))
    }
}

/// `M143-2` (`R-377`): Configuration for `KnOTS` joint-SVD shared-basis + `TIES` LoRA merging.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnotsMergeConfig {
    pub target_rank: usize,
    pub target_alpha: f32,
    pub trim_density: f64,
}

impl Default for KnotsMergeConfig {
    fn default() -> Self {
        Self {
            target_rank: 8,
            target_alpha: 16.0,
            trim_density: 0.5,
        }
    }
}

/// Summary metrics reported by [`RealizerLoraPack::merge_knots_ties`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnotsMergeReport {
    pub num_packs: usize,
    pub target_rank: usize,
    pub mean_recon_rel_err: f64,
    pub max_recon_rel_err: f64,
    pub mean_guardrail_retention: f64,
    pub min_guardrail_retention: f64,
    pub total_matrices: usize,
}

/// Deterministic symmetric cyclic Jacobi eigensolver (`n <= 64`), returning eigenvalues sorted
/// descending and corresponding orthonormal eigenvector columns.
fn cyclic_jacobi_symmetric_eigen_f64(mat: &[f64], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut a = mat.to_vec();
    // Symmetrize input defensively.
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = avg;
            a[j * n + i] = avg;
        }
    }
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 64usize;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r * n + p] = nrp;
                        a[p * n + r] = nrp;
                        a[r * n + q] = nrq;
                        a[q * n + r] = nrq;
                    }
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let evals: Vec<f64> = order.iter().map(|&i| a[i * n + i]).collect();
    let cols: Vec<Vec<f64>> = order
        .iter()
        .map(|&col| (0..n).map(|row| v[row * n + col]).collect())
        .collect();
    (evals, cols)
}

/// 2-pass Modified Gram-Schmidt thin QR over a list of `d_out`-dimensional columns.
/// Returns `(q_cols, r_row_major, r0)` where `q_cols` has `r0` orthonormal columns and
/// `r_row_major` has shape `[r0, cols.len()]`.
fn thin_qr_mgs_f64(cols: &[Vec<f64>], d_out: usize) -> (Vec<Vec<f64>>, Vec<f64>, usize) {
    let n_cols = cols.len();
    let mut max_norm = 0.0f64;
    for c in cols {
        let nsq: f64 = c.iter().map(|&x| x * x).sum();
        let n = nsq.sqrt();
        if n > max_norm {
            max_norm = n;
        }
    }
    if max_norm <= 1e-15 {
        return (Vec::new(), Vec::new(), 0);
    }
    let tol = 1e-12 * max_norm;

    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(n_cols.min(d_out));
    let mut r_by_col: Vec<Vec<f64>> = Vec::with_capacity(n_cols);

    for c in cols {
        let mut v = c.clone();
        let mut r_col = vec![0.0f64; q_cols.len()];
        for _ in 0..2 {
            for (i, q) in q_cols.iter().enumerate() {
                let mut dot = 0.0f64;
                for o in 0..d_out {
                    dot += q[o] * v[o];
                }
                r_col[i] += dot;
                for o in 0..d_out {
                    v[o] -= dot * q[o];
                }
            }
        }
        let nsq: f64 = v.iter().map(|&x| x * x).sum();
        let norm = nsq.sqrt();
        if norm > tol && q_cols.len() < d_out {
            let inv = 1.0 / norm;
            for x in &mut v {
                *x *= inv;
            }
            q_cols.push(v);
            r_col.push(norm);
        }
        r_by_col.push(r_col);
    }

    let r0 = q_cols.len();
    let mut r_mat = vec![0.0f64; r0 * n_cols];
    for (j, rc) in r_by_col.iter().enumerate() {
        for (i, &val) in rc.iter().enumerate() {
            r_mat[i * n_cols + j] = val;
        }
    }
    (q_cols, r_mat, r0)
}

fn read_linear_f64(lin: &Linear) -> Result<(Vec<f64>, [usize; 2]), GroundingError> {
    let dims = lin.weight.val().dims();
    let vals = lin
        .weight
        .val()
        .cast(FloatDType::F32)
        .try_into_data()
        .map_err(|e| GroundingError::TensorRead(format!("{e:?}")))?
        .try_to_vec::<f32>()
        .map_err(|e| GroundingError::TensorRead(format!("{e:?}")))?;
    Ok((vals.into_iter().map(|v| v as f64).collect(), dims))
}

fn zero_lora_pair(d_in: usize, d_out: usize, target_rank: usize, device: &Device) -> LoraLinearPair {
    let a = LinearConfig::new(d_in, target_rank)
        .with_bias(false)
        .with_initializer(Initializer::Zeros)
        .init(device);
    let b = LinearConfig::new(target_rank, d_out)
        .with_bias(false)
        .with_initializer(Initializer::Zeros)
        .init(device);
    LoraLinearPair { a, b }
}

/// Pure-Rust `f64` `KnOTS` joint-SVD + `TIES` sign-election + rank-`target_rank` re-factorization
/// for one corresponding LoRA projection across `pairs`.
/// Returns `(merged_pair, recon_rel_err, min_pack_retention)`.
fn knots_ties_merge_pair(
    pairs: &[(&LoraLinearPair, f32, f64)],
    target_rank: usize,
    target_scale: f32,
    trim_density: f64,
    device: &Device,
) -> Result<(LoraLinearPair, f64, f64), GroundingError> {
    if pairs.is_empty() {
        return Err(GroundingError::InvalidConfig(
            "knots_ties_merge_pair requires at least 1 pair".into(),
        ));
    }
    if target_rank == 0 || !target_scale.is_finite() || target_scale <= 0.0 {
        return Err(GroundingError::InvalidConfig(
            "knots_ties_merge_pair requires target_rank >= 1 and target_scale > 0".into(),
        ));
    }
    if !trim_density.is_finite() || trim_density <= 0.0 || trim_density > 1.0 {
        return Err(GroundingError::InvalidConfig(
            "knots_ties_merge_pair requires trim_density in (0.0, 1.0]".into(),
        ));
    }

    let mut d_in_opt: Option<usize> = None;
    let mut d_out_opt: Option<usize> = None;
    let mut a_mats: Vec<(Vec<f64>, usize)> = Vec::with_capacity(pairs.len()); // [r_k, d_in]
    let mut b_cols: Vec<Vec<f64>> = Vec::new();
    let mut col_offsets: Vec<(usize, usize)> = Vec::with_capacity(pairs.len());
    let mut weights: Vec<f64> = Vec::with_capacity(pairs.len());

    for (idx, &(lp, scale_k, w_k)) in pairs.iter().enumerate() {
        if !w_k.is_finite() || w_k <= 0.0 {
            return Err(GroundingError::InvalidConfig(format!(
                "pair {idx} weight must be finite and > 0, got {w_k}"
            )));
        }
        let (a_raw, a_dims) = read_linear_f64(&lp.a)?;
        let (b_raw, b_dims) = read_linear_f64(&lp.b)?;
        let (d_in, r_k) = (a_dims[0], a_dims[1]);
        let (br_k, d_out) = (b_dims[0], b_dims[1]);
        if r_k != br_k {
            return Err(GroundingError::InvalidConfig(format!(
                "pair {idx} rank mismatch: a={a_dims:?}, b={b_dims:?}"
            )));
        }
        match (d_in_opt, d_out_opt) {
            (None, None) => {
                d_in_opt = Some(d_in);
                d_out_opt = Some(d_out);
            }
            (Some(di), Some(do_)) if di == d_in && do_ == d_out => {}
            (Some(di), Some(do_)) => {
                return Err(GroundingError::InvalidConfig(format!(
                    "pair {idx} shape mismatch: ({d_in}, {d_out}) != ({di}, {do_})"
                )));
            }
            _ => unreachable!(),
        }
        // Burn a.weight is [d_in, r_k] -> canonical A_k [r_k, d_in].
        let mut a_k = vec![0.0f64; r_k * d_in];
        for i in 0..d_in {
            for r in 0..r_k {
                a_k[r * d_in + i] = a_raw[i * r_k + r];
            }
        }
        let off = b_cols.len();
        // Burn b.weight is [r_k, d_out] -> scaled canonical columns of B_k [d_out, r_k].
        let s_k = scale_k as f64;
        for r in 0..r_k {
            let col: Vec<f64> = (0..d_out).map(|o| s_k * b_raw[r * d_out + o]).collect();
            b_cols.push(col);
        }
        a_mats.push((a_k, r_k));
        col_offsets.push((off, r_k));
        weights.push(w_k);
    }

    let d_in = d_in_opt.unwrap_or(0);
    let d_out = d_out_opt.unwrap_or(0);
    let r_total = b_cols.len();
    if d_in == 0 || d_out == 0 || r_total == 0 {
        return Ok((zero_lora_pair(d_in, d_out, target_rank, device), 0.0, 1.0));
    }

    let (q_cols, r_mat, r0) = thin_qr_mgs_f64(&b_cols, d_out);
    if r0 == 0 {
        return Ok((zero_lora_pair(d_in, d_out, target_rank, device), 0.0, 1.0));
    }

    // Compute C_k = R_{B,k} @ A_k ([r0, d_in]) and Gram matrix G = sum_k C_k @ C_k^T ([r0, r0]).
    let mut c_mats: Vec<Vec<f64>> = Vec::with_capacity(pairs.len());
    let mut gram = vec![0.0f64; r0 * r0];
    for (k, (a_k, r_k)) in a_mats.iter().enumerate() {
        let (off, _) = col_offsets[k];
        let mut c_k = vec![0.0f64; r0 * d_in];
        for i in 0..r0 {
            let r_row = &r_mat[i * r_total..i * r_total + r_total];
            let c_row = &mut c_k[i * d_in..(i + 1) * d_in];
            for r in 0..*r_k {
                let coef = r_row[off + r];
                if coef == 0.0 {
                    continue;
                }
                let a_row = &a_k[r * d_in..(r + 1) * d_in];
                for j in 0..d_in {
                    c_row[j] += coef * a_row[j];
                }
            }
        }
        for i in 0..r0 {
            let ci = &c_k[i * d_in..(i + 1) * d_in];
            for l in i..r0 {
                let cl = &c_k[l * d_in..(l + 1) * d_in];
                let mut dot = 0.0f64;
                for j in 0..d_in {
                    dot += ci[j] * cl[j];
                }
                gram[i * r0 + l] += dot;
                if l != i {
                    gram[l * r0 + i] += dot;
                }
            }
        }
        c_mats.push(c_k);
    }

    let (evals, w_cols) = cyclic_jacobi_symmetric_eigen_f64(&gram, r0);
    let sigma_max = evals.first().copied().unwrap_or(0.0).max(0.0).sqrt();
    if sigma_max <= 1e-15 {
        return Ok((zero_lora_pair(d_in, d_out, target_rank, device), 0.0, 1.0));
    }
    let sigma_tol = 1e-12 * sigma_max;
    let mut sigmas = Vec::new();
    let mut w_eff: Vec<&Vec<f64>> = Vec::new();
    for (i, &ev) in evals.iter().enumerate() {
        if ev > 0.0 {
            let s = ev.sqrt();
            if s > sigma_tol {
                sigmas.push(s);
                w_eff.push(&w_cols[i]);
            }
        }
    }
    let r_eff = sigmas.len();
    if r_eff == 0 {
        return Ok((zero_lora_pair(d_in, d_out, target_rank, device), 0.0, 1.0));
    }

    // Shared KnOTS left basis U = Q_B @ W[:, 0..r_eff] ([d_out, r_eff] stored as r_eff columns).
    let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(r_eff);
    for w_col in &w_eff {
        let mut u = vec![0.0f64; d_out];
        for (i, q_col) in q_cols.iter().enumerate() {
            let coef = w_col[i];
            if coef == 0.0 {
                continue;
            }
            for o in 0..d_out {
                u[o] += coef * q_col[o];
            }
        }
        u_cols.push(u);
    }

    // Per-task projections H_k = W_eff^T @ C_k ([r_eff, d_in]) and aligned V_k^T = diag(1/sigma) @ H_k.
    let m = r_eff * d_in;
    let mut h_mats: Vec<Vec<f64>> = Vec::with_capacity(pairs.len());
    let mut vt_mats: Vec<Vec<f64>> = Vec::with_capacity(pairs.len());
    for c_k in &c_mats {
        let mut h_k = vec![0.0f64; m];
        let mut vt_k = vec![0.0f64; m];
        for p in 0..r_eff {
            let w_col = w_eff[p];
            let inv_s = 1.0 / sigmas[p];
            let h_row = &mut h_k[p * d_in..(p + 1) * d_in];
            let v_row = &mut vt_k[p * d_in..(p + 1) * d_in];
            for i in 0..r0 {
                let coef = w_col[i];
                if coef == 0.0 {
                    continue;
                }
                let c_row = &c_k[i * d_in..(i + 1) * d_in];
                for j in 0..d_in {
                    h_row[j] += coef * c_row[j];
                }
            }
            for j in 0..d_in {
                v_row[j] = h_row[j] * inv_s;
            }
        }
        h_mats.push(h_k);
        vt_mats.push(vt_k);
    }

    // TIES Step 1: Trim each task's aligned V_k^T independently.
    if trim_density < 1.0 {
        let keep = ((trim_density * m as f64).ceil() as usize).clamp(1, m);
        if keep < m {
            let nth = m - keep;
            let mut mags = vec![0.0f64; m];
            for vt_k in &mut vt_mats {
                for (i, &v) in vt_k.iter().enumerate() {
                    mags[i] = v.abs();
                }
                mags.select_nth_unstable_by(nth, |a, b| a.total_cmp(b));
                let thr = mags[nth];
                for v in vt_k.iter_mut() {
                    if v.abs() < thr || *v == 0.0 {
                        *v = 0.0;
                    }
                }
            }
        }
    }

    // TIES Step 2 & 3: Elect sign & disjoint weighted mean.
    let mut vt_merged = vec![0.0f64; m];
    for idx in 0..m {
        let mut s = 0.0f64;
        for (k, vt_k) in vt_mats.iter().enumerate() {
            s += weights[k] * vt_k[idx];
        }
        if s == 0.0 {
            continue;
        }
        let sgn = s.signum();
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (k, vt_k) in vt_mats.iter().enumerate() {
            let val = vt_k[idx];
            if val != 0.0 && val.signum() == sgn {
                num += weights[k] * val;
                den += weights[k];
            }
        }
        if den > 0.0 {
            vt_merged[idx] = num / den;
        }
    }

    // Reconstruct P = diag(sigma) @ V_merged^T ([r_eff, d_in]) and its Gram matrix G_P = P @ P^T.
    let mut p_mat = vec![0.0f64; m];
    for p in 0..r_eff {
        let s = sigmas[p];
        let src = &vt_merged[p * d_in..(p + 1) * d_in];
        let dst = &mut p_mat[p * d_in..(p + 1) * d_in];
        for j in 0..d_in {
            dst[j] = s * src[j];
        }
    }
    let mut g_p = vec![0.0f64; r_eff * r_eff];
    let mut p_norm_sq = 0.0f64;
    for i in 0..r_eff {
        let pi = &p_mat[i * d_in..(i + 1) * d_in];
        for l in i..r_eff {
            let pl = &p_mat[l * d_in..(l + 1) * d_in];
            let mut dot = 0.0f64;
            for j in 0..d_in {
                dot += pi[j] * pl[j];
            }
            g_p[i * r_eff + l] = dot;
            if l != i {
                g_p[l * r_eff + i] = dot;
            } else {
                p_norm_sq += dot;
            }
        }
    }

    let (d_evals, e_cols) = cyclic_jacobi_symmetric_eigen_f64(&g_p, r_eff);
    let max_keep = target_rank.min(r_eff);
    let mut kept_s = Vec::new();
    let mut e_kept: Vec<&Vec<f64>> = Vec::new();
    let mut approx_norm_sq = 0.0f64;
    for i in 0..max_keep {
        let di = d_evals[i];
        if di > 1e-24 {
            kept_s.push(di.sqrt());
            e_kept.push(&e_cols[i]);
            approx_norm_sq += di;
        }
    }
    let r_out = kept_s.len();
    if r_out == 0 {
        return Ok((zero_lora_pair(d_in, d_out, target_rank, device), 0.0, 1.0));
    }

    let recon_rel_err = ((p_norm_sq - approx_norm_sq).max(0.0).sqrt()) / (p_norm_sq.sqrt() + 1e-12);

    // Minimum normalized energy retained across non-zero input packs inside span(E_kept).
    let mut min_pack_retention = 1.0f64;
    let mut saw_nonzero = false;
    for (k, c_k) in c_mats.iter().enumerate() {
        let ck_norm_sq: f64 = c_k.iter().map(|&x| x * x).sum();
        if ck_norm_sq <= 1e-24 {
            continue;
        }
        saw_nonzero = true;
        let h_k = &h_mats[k];
        let mut proj_norm_sq = 0.0f64;
        for e_col in &e_kept {
            for j in 0..d_in {
                let mut s = 0.0f64;
                for p in 0..r_eff {
                    s += e_col[p] * h_k[p * d_in + j];
                }
                proj_norm_sq += s * s;
            }
        }
        let ret = proj_norm_sq.sqrt() / (ck_norm_sq.sqrt() + 1e-12);
        if ret < min_pack_retention {
            min_pack_retention = ret;
        }
    }
    if !saw_nonzero {
        min_pack_retention = 1.0;
    }

    // Symmetrically factor U_tilde @ diag(kept_s) @ Vt_tilde into target_scale * (B_out @ A_out).
    let mut a_burn = vec![0.0f32; d_in * target_rank];
    let mut b_burn = vec![0.0f32; target_rank * d_out];
    let t_scale = target_scale as f64;
    for i in 0..r_out {
        let s_i = kept_s[i];
        let inv_s_i = 1.0 / s_i;
        let tau_i = (s_i / t_scale).sqrt();
        let e_col = e_kept[i];

        // U_tilde[:, i] = U @ e_col -> B_burn[i, o] = tau_i * U_tilde[o, i].
        for o in 0..d_out {
            let mut uo = 0.0f64;
            for p in 0..r_eff {
                uo += u_cols[p][o] * e_col[p];
            }
            b_burn[i * d_out + o] = (tau_i * uo) as f32;
        }
        // Vt_tilde[i, j] = (1/s_i) * (e_col^T @ P)[j] -> A_burn[j, i] = tau_i * Vt_tilde[i, j].
        for j in 0..d_in {
            let mut vj = 0.0f64;
            for p in 0..r_eff {
                vj += e_col[p] * p_mat[p * d_in + j];
            }
            a_burn[j * target_rank + i] = (tau_i * inv_s_i * vj) as f32;
        }
    }

    let mut out_pair = zero_lora_pair(d_in, d_out, target_rank, device);
    out_pair.a.weight = Param::from_tensor(Tensor::<2>::from_data(
        TensorData::new(a_burn, [d_in, target_rank]),
        device,
    ));
    out_pair.b.weight = Param::from_tensor(Tensor::<2>::from_data(
        TensorData::new(b_burn, [target_rank, d_out]),
        device,
    ));
    Ok((out_pair, recon_rel_err, min_pack_retention))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealizerLoraMeta {
    pub version: u32,
    pub lang_tag: String,
    pub config: RealizerLoraConfig,
    pub param_count: usize,
    #[serde(default)]
    pub source_note: String,
}

impl RealizerLoraMeta {
    pub fn save_for_ckpt(&self, ckpt_path: &Path) -> Result<(), GroundingError> {
        let mp = ckpt_path.with_extension("meta.json");
        if let Some(parent) = mp.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| GroundingError::Store(e.to_string()))?;
            }
        }
        let body = serde_json::to_vec_pretty(self)
            .map_err(|e| GroundingError::Store(format!("serialize lora meta: {e}")))?;
        fs::write(&mp, body).map_err(|e| GroundingError::Store(e.to_string()))?;
        Ok(())
    }

    pub fn load_for_ckpt(ckpt_path: &Path) -> Result<Self, GroundingError> {
        let mp = ckpt_path.with_extension("meta.json");
        let raw = fs::read_to_string(&mp).map_err(|e| GroundingError::Store(e.to_string()))?;
        serde_json::from_str(&raw).map_err(|e| GroundingError::Store(e.to_string()))
    }
}

// ---------------------------------------------------------------------------
// ThoughtRealizerPrefixLM Transformer Block & Model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LayerKvCache {
    pub k: Tensor<4>, // [B, n_kv_heads, cached_len, head_dim]
    pub v: Tensor<4>, // [B, n_kv_heads, cached_len, head_dim]
}

#[derive(Debug, Clone)]
pub struct RealizerRopeCache {
    pub cos: Tensor<4>, // [1, 1, max_seq_len, head_dim / 2]
    pub sin: Tensor<4>, // [1, 1, max_seq_len, head_dim / 2]
    pub half: usize,
}

#[derive(Debug, Clone)]
pub struct RealizerKvCache {
    pub layers: Vec<LayerKvCache>,
    pub cached_len: usize,
}

#[derive(Module, Debug)]
pub struct PrefixRealizerLayer {
    pub attn_norm: RealizerRmsNorm,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub ffn_norm: RealizerRmsNorm,
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

impl PrefixRealizerLayer {
    pub fn new(cfg: &ThoughtRealizerConfig, device: &Device) -> Self {
        let init_linear = |d_in: usize, d_out: usize| {
            LinearConfig::new(d_in, d_out)
                .with_bias(false)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device)
        };
        Self {
            attn_norm: RealizerRmsNorm::new(cfg.d_model, cfg.rms_eps, device),
            q_proj: init_linear(cfg.d_model, cfg.q_dim()),
            k_proj: init_linear(cfg.d_model, cfg.kv_dim()),
            v_proj: init_linear(cfg.d_model, cfg.kv_dim()),
            o_proj: init_linear(cfg.q_dim(), cfg.d_model),
            ffn_norm: RealizerRmsNorm::new(cfg.d_model, cfg.rms_eps, device),
            gate_proj: init_linear(cfg.d_model, cfg.d_ff),
            up_proj: init_linear(cfg.d_model, cfg.d_ff),
            down_proj: init_linear(cfg.d_ff, cfg.d_model),
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
        }
    }

    fn apply_proj(
        proj: &Linear,
        lora_pair: Option<&LoraLinearPair>,
        lora_scale: f32,
        x: Tensor<3>,
    ) -> Tensor<3> {
        if let Some(lp) = lora_pair {
            proj.forward(x.clone()) + lp.delta(x, lora_scale)
        } else {
            proj.forward(x)
        }
    }

    fn forward_ffn(
        &self,
        h: Tensor<3>,
        lora: Option<&RealizerLoraLayer>,
        lora_scale: f32,
    ) -> Tensor<3> {
        let xn = self.ffn_norm.forward(h.clone());
        let g = Self::apply_proj(&self.gate_proj, lora.map(|l| &l.gate), lora_scale, xn.clone());
        let u = Self::apply_proj(&self.up_proj, lora.map(|l| &l.up), lora_scale, xn);
        let mid = activation::silu(g) * u;
        let out = Self::apply_proj(&self.down_proj, lora.map(|l| &l.down), lora_scale, mid);
        h + out
    }

    pub fn forward_full(
        &self,
        h: Tensor<3>,
        cos: &Tensor<4>,
        sin: &Tensor<4>,
        attn_bias: &Tensor<4>,
        lora: Option<&RealizerLoraLayer>,
        lora_scale: f32,
    ) -> Tensor<3> {
        let [b, l, _] = h.dims();
        let xn = self.attn_norm.forward(h.clone());
        let q = Self::apply_proj(&self.q_proj, lora.map(|x| &x.q), lora_scale, xn.clone())
            .reshape([b, l, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = Self::apply_proj(&self.k_proj, lora.map(|x| &x.k), lora_scale, xn.clone())
            .reshape([b, l, self.n_kv_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = Self::apply_proj(&self.v_proj, lora.map(|x| &x.v), lora_scale, xn)
            .reshape([b, l, self.n_kv_heads, self.head_dim])
            .swap_dims(1, 2);

        let q = apply_split_half_rope(q, cos, sin);
        let k = apply_split_half_rope(k, cos, sin);
        let group = self.n_heads / self.n_kv_heads;
        let k_rep = repeat_kv_heads(k, group);
        let v_rep = repeat_kv_heads(v, group);

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let orig_dtype = q.dtype();
        let scores = q
            .matmul(k_rep.swap_dims(2, 3))
            .cast(FloatDType::F32)
            .mul_scalar(scale)
            + attn_bias.clone();
        let probs = activation::softmax(scores, 3).cast(orig_dtype);
        let ctx = probs
            .matmul(v_rep)
            .swap_dims(1, 2)
            .reshape([b, l, self.n_heads * self.head_dim]);
        let attn_out = Self::apply_proj(&self.o_proj, lora.map(|x| &x.o), lora_scale, ctx);
        self.forward_ffn(h + attn_out, lora, lora_scale)
    }

    pub fn prefill(
        &self,
        h: Tensor<3>,
        cos: &Tensor<4>,
        sin: &Tensor<4>,
        lora: Option<&RealizerLoraLayer>,
        lora_scale: f32,
    ) -> (Tensor<3>, LayerKvCache) {
        let [b, l, _] = h.dims();
        let xn = self.attn_norm.forward(h.clone());
        let q = Self::apply_proj(&self.q_proj, lora.map(|x| &x.q), lora_scale, xn.clone())
            .reshape([b, l, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = Self::apply_proj(&self.k_proj, lora.map(|x| &x.k), lora_scale, xn.clone())
            .reshape([b, l, self.n_kv_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = Self::apply_proj(&self.v_proj, lora.map(|x| &x.v), lora_scale, xn)
            .reshape([b, l, self.n_kv_heads, self.head_dim])
            .swap_dims(1, 2);

        let q = apply_split_half_rope(q, cos, sin);
        let k = apply_split_half_rope(k, cos, sin);
        let cache = LayerKvCache {
            k: k.clone(),
            v: v.clone(),
        };
        let group = self.n_heads / self.n_kv_heads;
        let k_rep = repeat_kv_heads(k, group);
        let v_rep = repeat_kv_heads(v, group);

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let orig_dtype = q.dtype();
        let scores = q
            .matmul(k_rep.swap_dims(2, 3))
            .cast(FloatDType::F32)
            .mul_scalar(scale);
        let probs = activation::softmax(scores, 3).cast(orig_dtype);
        let ctx = probs
            .matmul(v_rep)
            .swap_dims(1, 2)
            .reshape([b, l, self.n_heads * self.head_dim]);
        let attn_out = Self::apply_proj(&self.o_proj, lora.map(|x| &x.o), lora_scale, ctx);
        (self.forward_ffn(h + attn_out, lora, lora_scale), cache)
    }

    pub fn decode_step(
        &self,
        h: Tensor<3>,
        cos: &Tensor<4>,
        sin: &Tensor<4>,
        cache: &mut LayerKvCache,
        lora: Option<&RealizerLoraLayer>,
        lora_scale: f32,
    ) -> Tensor<3> {
        let [b, l, _] = h.dims();
        let xn = self.attn_norm.forward(h.clone());
        let q = Self::apply_proj(&self.q_proj, lora.map(|x| &x.q), lora_scale, xn.clone())
            .reshape([b, l, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let k_new = Self::apply_proj(&self.k_proj, lora.map(|x| &x.k), lora_scale, xn.clone())
            .reshape([b, l, self.n_kv_heads, self.head_dim])
            .swap_dims(1, 2);
        let v_new = Self::apply_proj(&self.v_proj, lora.map(|x| &x.v), lora_scale, xn)
            .reshape([b, l, self.n_kv_heads, self.head_dim])
            .swap_dims(1, 2);

        let q = apply_split_half_rope(q, cos, sin);
        let k_new = apply_split_half_rope(k_new, cos, sin);

        let k_all = Tensor::cat(vec![cache.k.clone(), k_new], 2);
        let v_all = Tensor::cat(vec![cache.v.clone(), v_new], 2);
        cache.k = k_all.clone();
        cache.v = v_all.clone();

        let group = self.n_heads / self.n_kv_heads;
        let k_rep = repeat_kv_heads(k_all, group);
        let v_rep = repeat_kv_heads(v_all, group);

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let orig_dtype = q.dtype();
        let scores = q
            .matmul(k_rep.swap_dims(2, 3))
            .cast(FloatDType::F32)
            .mul_scalar(scale);
        let probs = activation::softmax(scores, 3).cast(orig_dtype);
        let ctx = probs
            .matmul(v_rep)
            .swap_dims(1, 2)
            .reshape([b, l, self.n_heads * self.head_dim]);
        let attn_out = Self::apply_proj(&self.o_proj, lora.map(|x| &x.o), lora_scale, ctx);
        self.forward_ffn(h + attn_out, lora, lora_scale)
    }
}

/// Pure-Rust `Burn` Prefix-LM transformer (`ThoughtRealizerPrefixLM`, `M126` `D-155`).
/// `token_embed` is strictly tied to the LM output projection (no duplicate `lm_head`).
#[derive(Module, Debug)]
pub struct ThoughtRealizerPrefixLM {
    pub token_embed: Embedding,
    pub layers: Vec<PrefixRealizerLayer>,
    pub final_norm: RealizerRmsNorm,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
}

impl ThoughtRealizerPrefixLM {
    pub fn new(cfg: &ThoughtRealizerConfig, device: &Device) -> Self {
        let layers = (0..cfg.n_layers)
            .map(|_| PrefixRealizerLayer::new(cfg, device))
            .collect();
        Self {
            token_embed: EmbeddingConfig::new(cfg.vocab_size, cfg.d_model)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
            layers,
            final_norm: RealizerRmsNorm::new(cfg.d_model, cfg.rms_eps, device),
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            d_ff: cfg.d_ff,
            max_seq_len: cfg.max_seq_len,
            rope_theta: cfg.rope_theta,
        }
    }

    pub fn config(&self) -> ThoughtRealizerConfig {
        ThoughtRealizerConfig {
            vocab_size: self.vocab_size,
            d_model: self.d_model,
            n_layers: self.layers.len(),
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            d_ff: self.d_ff,
            max_seq_len: self.max_seq_len,
            rope_theta: self.rope_theta,
            rms_eps: self.final_norm.eps,
        }
    }

    fn tied_lm_head(&self, h: Tensor<3>) -> Tensor<3> {
        let [b, l, d] = h.dims();
        let w_t = self.token_embed.weight.val().swap_dims(0, 1); // [d_model, vocab_size]
        h.reshape([b * l, d])
            .matmul(w_t)
            .reshape([b, l, self.vocab_size])
    }

    /// Full Prefix-LM forward pass returning logits `[B, L, vocab_size]`.
    pub fn forward_logits(
        &self,
        tokens: Tensor<2, Int>,
        prefix_lens: &[usize],
        valid_lens: Option<&[usize]>,
        lora: Option<&RealizerLoraPack>,
    ) -> Tensor<3> {
        let [b, l] = tokens.dims();
        let device = tokens.device();
        let mut h = self.token_embed.forward(tokens);
        let dtype = h.dtype();
        let (cos, sin) =
            build_1d_rope_tensors(0, l, self.head_dim, self.rope_theta, dtype.into(), &device);
        let attn_bias = build_prefix_lm_attn_bias(b, l, prefix_lens, valid_lens, &device);
        let lora_scale = lora.map(|p| p.scale).unwrap_or(0.0);
        for (li, layer) in self.layers.iter().enumerate() {
            let l_opt = lora.and_then(|p| p.layers.get(li));
            h = layer.forward_full(h, &cos, &sin, &attn_bias, l_opt, lora_scale);
        }
        let h = self.final_norm.forward(h);
        self.tied_lm_head(h)
    }

    /// Prefills a bidirectional prefix (`0..P`) and initializes the GQA KV cache.
    pub fn prefill_prefix(
        &self,
        prefix_tokens: Tensor<2, Int>,
        lora: Option<&RealizerLoraPack>,
    ) -> RealizerKvCache {
        let [_b, p] = prefix_tokens.dims();
        let device = prefix_tokens.device();
        let mut h = self.token_embed.forward(prefix_tokens);
        let dtype = h.dtype();
        let (cos, sin) =
            build_1d_rope_tensors(0, p, self.head_dim, self.rope_theta, dtype.into(), &device);
        let lora_scale = lora.map(|lp| lp.scale).unwrap_or(0.0);
        let mut caches = Vec::with_capacity(self.layers.len());
        for (li, layer) in self.layers.iter().enumerate() {
            let l_opt = lora.and_then(|lp| lp.layers.get(li));
            let (nh, c) = layer.prefill(h, &cos, &sin, l_opt, lora_scale);
            h = nh;
            caches.push(c);
        }
        RealizerKvCache {
            layers: caches,
            cached_len: p,
        }
    }

    /// Executes one causal serial decode step at position `pos` (expected `cache.cached_len`),
    /// returning logits `[B, 1, vocab_size]` and appending KV entries to `cache`.
    pub fn decode_step(
        &self,
        token: Tensor<2, Int>,
        pos: usize,
        cache: &mut RealizerKvCache,
        lora: Option<&RealizerLoraPack>,
    ) -> Tensor<3> {
        let [_b, l] = token.dims();
        let device = token.device();
        let mut h = self.token_embed.forward(token);
        let dtype = h.dtype();
        let (cos, sin) =
            build_1d_rope_tensors(pos, l, self.head_dim, self.rope_theta, dtype.into(), &device);
        let lora_scale = lora.map(|lp| lp.scale).unwrap_or(0.0);
        for (li, layer) in self.layers.iter().enumerate() {
            let l_opt = lora.and_then(|lp| lp.layers.get(li));
            h = layer.decode_step(h, &cos, &sin, &mut cache.layers[li], l_opt, lora_scale);
        }
        cache.cached_len += l;
        let h = self.final_norm.forward(h);
        self.tied_lm_head(h)
    }

    /// Precomputes the full `[1, 1, max_seq_len, head_dim / 2]` 1D-RoPE `(cos, sin)` tables once
    /// on `device` so inference avoids per-token CPU math and host-to-device uploads.
    pub fn build_rope_cache(&self, dtype: FloatDType, device: &Device) -> RealizerRopeCache {
        let (cos, sin) = build_1d_rope_tensors(
            0,
            self.max_seq_len,
            self.head_dim,
            self.rope_theta,
            dtype,
            device,
        );
        RealizerRopeCache {
            cos,
            sin,
            half: self.head_dim / 2,
        }
    }

    /// Prefills a bidirectional prefix (`0..P`) using a precomputed GPU [`RealizerRopeCache`].
    pub fn prefill_prefix_cached(
        &self,
        prefix_tokens: Tensor<2, Int>,
        rope: &RealizerRopeCache,
        lora: Option<&RealizerLoraPack>,
    ) -> RealizerKvCache {
        let [_b, p] = prefix_tokens.dims();
        let mut h = self.token_embed.forward(prefix_tokens);
        let cos = rope.cos.clone().slice([0..1, 0..1, 0..p, 0..rope.half]);
        let sin = rope.sin.clone().slice([0..1, 0..1, 0..p, 0..rope.half]);
        let lora_scale = lora.map(|lp| lp.scale).unwrap_or(0.0);
        let mut caches = Vec::with_capacity(self.layers.len());
        for (li, layer) in self.layers.iter().enumerate() {
            let l_opt = lora.and_then(|lp| lp.layers.get(li));
            let (nh, c) = layer.prefill(h, &cos, &sin, l_opt, lora_scale);
            h = nh;
            caches.push(c);
        }
        RealizerKvCache {
            layers: caches,
            cached_len: p,
        }
    }

    /// Executes one causal decode step at `pos` using a precomputed GPU [`RealizerRopeCache`].
    pub fn decode_step_cached(
        &self,
        token: Tensor<2, Int>,
        pos: usize,
        cache: &mut RealizerKvCache,
        rope: &RealizerRopeCache,
        lora: Option<&RealizerLoraPack>,
    ) -> Tensor<3> {
        let [_b, l] = token.dims();
        let mut h = self.token_embed.forward(token);
        let cos = rope
            .cos
            .clone()
            .slice([0..1, 0..1, pos..pos + l, 0..rope.half]);
        let sin = rope
            .sin
            .clone()
            .slice([0..1, 0..1, pos..pos + l, 0..rope.half]);
        let lora_scale = lora.map(|lp| lp.scale).unwrap_or(0.0);
        for (li, layer) in self.layers.iter().enumerate() {
            let l_opt = lora.and_then(|lp| lp.layers.get(li));
            h = layer.decode_step(h, &cos, &sin, &mut cache.layers[li], l_opt, lora_scale);
        }
        cache.cached_len += l;
        let h = self.final_norm.forward(h);
        self.tied_lm_head(h)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), GroundingError> {
        save_module_checkpoint_fp32(self, path).map_err(GroundingError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, GroundingError> {
        load_module_checkpoint_cast(self, path).map_err(GroundingError::Store)
    }

    // -----------------------------------------------------------------------
    // Cross-Framework Canonical FP32 Binary Format (`NRFP32\0\x01`)
    //   - `token_embed.weight`: [vocab_size, d_model]
    //   - `layers.{i}.{q,k,v,o,gate,up,down}_proj.weight`: [out_dim, in_dim]
    //   - `layers.{i}.{attn,ffn}_norm.weight`: [d_model]
    //   - `final_norm.weight`: [d_model]
    // Note: Burn `Linear` stores `[d_in, d_out]`, so we check dims & transpose
    //       explicitly at the boundary for PyTorch interoperability.
    // -----------------------------------------------------------------------

    pub fn export_canonical_fp32(&self, path: &Path) -> Result<(), GroundingError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| GroundingError::Store(e.to_string()))?;
            }
        }
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let read_2d = |t: Tensor<2>| -> Result<(Vec<usize>, Vec<f32>), GroundingError> {
            let dims = t.dims();
            let v = t
                .cast(FloatDType::F32)
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(format!("{e:?}")))?
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(format!("{e:?}")))?;
            Ok((vec![dims[0], dims[1]], v))
        };
        let read_1d = |t: Tensor<1>| -> Result<(Vec<usize>, Vec<f32>), GroundingError> {
            let dims = t.dims();
            let v = t
                .cast(FloatDType::F32)
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(format!("{e:?}")))?
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(format!("{e:?}")))?;
            Ok((vec![dims[0]], v))
        };
        let linear_to_canonical = |lin: &Linear,
                                   name: String,
                                   out_d: usize,
                                   in_d: usize|
         -> Result<(String, Vec<usize>, Vec<f32>), GroundingError> {
            let (dims, data) = read_2d(lin.weight.val())?;
            if dims == [in_d, out_d] {
                // Burn Linear ALWAYS stores [d_in, d_out]; transpose to canonical [out_d, in_d].
                let mut tr = vec![0.0f32; out_d * in_d];
                for r in 0..in_d {
                    for c in 0..out_d {
                        tr[c * in_d + r] = data[r * out_d + c];
                    }
                }
                Ok((name, vec![out_d, in_d], tr))
            } else {
                Err(GroundingError::InvalidConfig(format!(
                    "unexpected Burn Linear shape {dims:?} for {name} (expected [{in_d}, {out_d}])"
                )))
            }
        };

        let (emb_d, emb_v) = read_2d(self.token_embed.weight.val())?;
        tensors.push(("token_embed.weight".to_string(), emb_d, emb_v));

        let qd = self.n_heads * self.head_dim;
        let kvd = self.n_kv_heads * self.head_dim;
        let dm = self.d_model;
        let dff = self.d_ff;
        for (i, layer) in self.layers.iter().enumerate() {
            let (d, v) = read_1d(layer.attn_norm.weight.val())?;
            tensors.push((format!("layers.{i}.attn_norm.weight"), d, v));
            tensors.push(linear_to_canonical(&layer.q_proj, format!("layers.{i}.q_proj.weight"), qd, dm)?);
            tensors.push(linear_to_canonical(&layer.k_proj, format!("layers.{i}.k_proj.weight"), kvd, dm)?);
            tensors.push(linear_to_canonical(&layer.v_proj, format!("layers.{i}.v_proj.weight"), kvd, dm)?);
            tensors.push(linear_to_canonical(&layer.o_proj, format!("layers.{i}.o_proj.weight"), dm, qd)?);
            let (d, v) = read_1d(layer.ffn_norm.weight.val())?;
            tensors.push((format!("layers.{i}.ffn_norm.weight"), d, v));
            tensors.push(linear_to_canonical(&layer.gate_proj, format!("layers.{i}.gate_proj.weight"), dff, dm)?);
            tensors.push(linear_to_canonical(&layer.up_proj, format!("layers.{i}.up_proj.weight"), dff, dm)?);
            tensors.push(linear_to_canonical(&layer.down_proj, format!("layers.{i}.down_proj.weight"), dm, dff)?);
        }
        let (fn_d, fn_v) = read_1d(self.final_norm.weight.val())?;
        tensors.push(("final_norm.weight".to_string(), fn_d, fn_v));

        let mut w = BufWriter::new(File::create(path).map_err(|e| GroundingError::Store(e.to_string()))?);
        w.write_all(REALIZER_CANONICAL_MAGIC)
            .map_err(|e| GroundingError::Store(e.to_string()))?;
        w.write_all(&(tensors.len() as u32).to_le_bytes())
            .map_err(|e| GroundingError::Store(e.to_string()))?;
        for (name, shape, data) in tensors {
            let nb = name.as_bytes();
            w.write_all(&(nb.len() as u32).to_le_bytes())
                .map_err(|e| GroundingError::Store(e.to_string()))?;
            w.write_all(nb)
                .map_err(|e| GroundingError::Store(e.to_string()))?;
            w.write_all(&(shape.len() as u32).to_le_bytes())
                .map_err(|e| GroundingError::Store(e.to_string()))?;
            for dim in shape {
                w.write_all(&(dim as u64).to_le_bytes())
                    .map_err(|e| GroundingError::Store(e.to_string()))?;
            }
            let byte_slice: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
            w.write_all(&byte_slice)
                .map_err(|e| GroundingError::Store(e.to_string()))?;
        }
        w.flush().map_err(|e| GroundingError::Store(e.to_string()))?;
        Ok(())
    }

    pub fn import_canonical_fp32(
        mut self,
        path: &Path,
        device: &Device,
    ) -> Result<Self, GroundingError> {
        let mut r = BufReader::new(File::open(path).map_err(|e| GroundingError::Store(e.to_string()))?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| GroundingError::Store(format!("read NRFP32 magic: {e}")))?;
        if &magic != REALIZER_CANONICAL_MAGIC {
            return Err(GroundingError::Store("invalid NRFP32 magic header".into()));
        }
        let mut u32_buf = [0u8; 4];
        r.read_exact(&mut u32_buf)
            .map_err(|e| GroundingError::Store(e.to_string()))?;
        let n_tensors = u32::from_le_bytes(u32_buf) as usize;
        let mut map: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            r.read_exact(&mut u32_buf)
                .map_err(|e| GroundingError::Store(e.to_string()))?;
            let name_len = u32::from_le_bytes(u32_buf) as usize;
            let mut name_b = vec![0u8; name_len];
            r.read_exact(&mut name_b)
                .map_err(|e| GroundingError::Store(e.to_string()))?;
            let name = String::from_utf8(name_b)
                .map_err(|e| GroundingError::Store(format!("invalid tensor name utf8: {e}")))?;
            r.read_exact(&mut u32_buf)
                .map_err(|e| GroundingError::Store(e.to_string()))?;
            let rank = u32::from_le_bytes(u32_buf) as usize;
            let mut shape = Vec::with_capacity(rank);
            let mut numel = 1usize;
            let mut u64_buf = [0u8; 8];
            for _ in 0..rank {
                r.read_exact(&mut u64_buf)
                    .map_err(|e| GroundingError::Store(e.to_string()))?;
                let d = u64::from_le_bytes(u64_buf) as usize;
                shape.push(d);
                numel = numel
                    .checked_mul(d)
                    .ok_or_else(|| GroundingError::Store(format!("shape overflow for {name}")))?;
            }
            let mut raw = vec![0u8; numel * 4];
            r.read_exact(&mut raw)
                .map_err(|e| GroundingError::Store(format!("read tensor bytes for {name}: {e}")))?;
            let data: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            map.insert(name, (shape, data));
        }

        let take_1d = |map: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
                       name: &str,
                       len: usize|
         -> Result<Tensor<1>, GroundingError> {
            let (shape, data) = map
                .remove(name)
                .ok_or_else(|| GroundingError::Store(format!("missing tensor '{name}'")))?;
            if shape != [len] {
                return Err(GroundingError::InvalidConfig(format!(
                    "tensor '{name}' shape {shape:?} != [{len}]"
                )));
            }
            Ok(Tensor::<1>::from_data(TensorData::new(data, [len]), device))
        };

        let load_linear = |map: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
                           lin: &mut Linear,
                           name: &str,
                           out_d: usize,
                           in_d: usize|
         -> Result<(), GroundingError> {
            let (shape, data) = map
                .remove(name)
                .ok_or_else(|| GroundingError::Store(format!("missing tensor '{name}'")))?;
            if shape != [out_d, in_d] {
                return Err(GroundingError::InvalidConfig(format!(
                    "tensor '{name}' canonical shape {shape:?} != [{out_d}, {in_d}]"
                )));
            }
            let target_dims = lin.weight.val().dims();
            let t = if target_dims == [in_d, out_d] {
                // Burn Linear ALWAYS stores [d_in, d_out]; transpose from canonical [out_d, in_d].
                let mut tr = vec![0.0f32; in_d * out_d];
                for o in 0..out_d {
                    for i in 0..in_d {
                        tr[i * out_d + o] = data[o * in_d + i];
                    }
                }
                Tensor::<2>::from_data(TensorData::new(tr, [in_d, out_d]), device)
            } else {
                return Err(GroundingError::InvalidConfig(format!(
                    "Burn Linear '{name}' dims {target_dims:?} incompatible with [{in_d}, {out_d}]"
                )));
            };
            lin.weight = Param::from_tensor(t);
            Ok(())
        };

        let (emb_shape, emb_data) = map
            .remove("token_embed.weight")
            .ok_or_else(|| GroundingError::Store("missing 'token_embed.weight'".into()))?;
        if emb_shape != [self.vocab_size, self.d_model] {
            return Err(GroundingError::InvalidConfig(format!(
                "token_embed.weight shape {emb_shape:?} != [{}, {}]",
                self.vocab_size, self.d_model
            )));
        }
        self.token_embed.weight = Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(emb_data, [self.vocab_size, self.d_model]),
            device,
        ));

        let qd = self.n_heads * self.head_dim;
        let kvd = self.n_kv_heads * self.head_dim;
        let dm = self.d_model;
        let dff = self.d_ff;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer.attn_norm.weight =
                Param::from_tensor(take_1d(&mut map, &format!("layers.{i}.attn_norm.weight"), dm)?);
            load_linear(&mut map, &mut layer.q_proj, &format!("layers.{i}.q_proj.weight"), qd, dm)?;
            load_linear(&mut map, &mut layer.k_proj, &format!("layers.{i}.k_proj.weight"), kvd, dm)?;
            load_linear(&mut map, &mut layer.v_proj, &format!("layers.{i}.v_proj.weight"), kvd, dm)?;
            load_linear(&mut map, &mut layer.o_proj, &format!("layers.{i}.o_proj.weight"), dm, qd)?;
            layer.ffn_norm.weight =
                Param::from_tensor(take_1d(&mut map, &format!("layers.{i}.ffn_norm.weight"), dm)?);
            load_linear(&mut map, &mut layer.gate_proj, &format!("layers.{i}.gate_proj.weight"), dff, dm)?;
            load_linear(&mut map, &mut layer.up_proj, &format!("layers.{i}.up_proj.weight"), dff, dm)?;
            load_linear(&mut map, &mut layer.down_proj, &format!("layers.{i}.down_proj.weight"), dm, dff)?;
        }
        self.final_norm.weight = Param::from_tensor(take_1d(&mut map, "final_norm.weight", dm)?);
        Ok(self)
    }
}

// ---------------------------------------------------------------------------
// Q8_0 CPU Fallback (`0` VRAM, ~130-160 MiB resident)
// ---------------------------------------------------------------------------

pub const Q8_BLOCK_SIZE: usize = 32;

/// Block-quantized `Q8_0` row-major matrix `[out_dim, in_dim]`.
#[derive(Debug, Clone)]
pub struct Q8Matrix {
    pub out_dim: usize,
    pub in_dim: usize,
    pub blocks_per_row: usize,
    pub scales: Vec<f32>,
    pub quants: Vec<i8>,
}

impl Q8Matrix {
    pub fn quantize_row_major(data: &[f32], out_dim: usize, in_dim: usize) -> Self {
        let blocks_per_row = in_dim.div_ceil(Q8_BLOCK_SIZE);
        let total_blocks = out_dim * blocks_per_row;
        let mut scales = vec![1.0f32; total_blocks];
        let mut quants = vec![0i8; total_blocks * Q8_BLOCK_SIZE];
        for o in 0..out_dim {
            let row = &data[o * in_dim..(o + 1) * in_dim];
            for br in 0..blocks_per_row {
                let start = br * Q8_BLOCK_SIZE;
                let end = (start + Q8_BLOCK_SIZE).min(in_dim);
                let mut amax = 0.0f32;
                for &x in &row[start..end] {
                    let ax = x.abs();
                    if ax > amax {
                        amax = ax;
                    }
                }
                let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                let inv = 1.0 / scale;
                let bidx = o * blocks_per_row + br;
                scales[bidx] = scale;
                let qoff = bidx * Q8_BLOCK_SIZE;
                for j in 0..(end - start) {
                    quants[qoff + j] = (row[start + j] * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        Self {
            out_dim,
            in_dim,
            blocks_per_row,
            scales,
            quants,
        }
    }

    pub fn resident_bytes(&self) -> usize {
        self.scales.len() * 4 + self.quants.len()
    }

    pub fn row_dequant_into(&self, row: usize, dst: &mut [f32]) {
        let br_base = row * self.blocks_per_row;
        for br in 0..self.blocks_per_row {
            let scale = self.scales[br_base + br];
            let qoff = (br_base + br) * Q8_BLOCK_SIZE;
            let start = br * Q8_BLOCK_SIZE;
            let end = (start + Q8_BLOCK_SIZE).min(self.in_dim);
            for j in 0..(end - start) {
                dst[start + j] = self.quants[qoff + j] as f32 * scale;
            }
        }
    }

    #[inline]
    pub fn dot_row(&self, row: usize, x: &[f32]) -> f32 {
        let br_base = row * self.blocks_per_row;
        let mut sum = 0.0f32;
        for br in 0..self.blocks_per_row {
            let scale = self.scales[br_base + br];
            let qoff = (br_base + br) * Q8_BLOCK_SIZE;
            let start = br * Q8_BLOCK_SIZE;
            let end = (start + Q8_BLOCK_SIZE).min(self.in_dim);
            let mut bsum = 0.0f32;
            for j in 0..(end - start) {
                bsum += (self.quants[qoff + j] as f32) * x[start + j];
            }
            sum += bsum * scale;
        }
        sum
    }

    pub fn matvec_serial_with_q8_act(
        &self,
        x_q: &[[i8; Q8_BLOCK_SIZE]],
        x_s: &[f32],
        x_b: &[f32],
        out: &mut [f32],
    ) {
        let all_w = self.quants.as_chunks::<Q8_BLOCK_SIZE>().0;
        let bpr = self.blocks_per_row;
        let use_avx2 = has_avx2();
        matvec_range_q8_dispatch(
            all_w,
            &self.scales,
            bpr,
            0,
            self.out_dim,
            &x_q[..bpr],
            &x_s[..bpr],
            &x_b[..bpr],
            &mut out[..self.out_dim],
            use_avx2,
        );
    }

    pub fn matvec_serial_batch_n(
        &self,
        count: usize,
        x_q: &[Vec<[i8; Q8_BLOCK_SIZE]>],
        x_s: &[Vec<f32>],
        x_b: &[Vec<f32>],
        out: &mut [Vec<f32>],
    ) {
        if count == 0 {
            return;
        }
        if count == 1 {
            self.matvec_serial_with_q8_act(&x_q[0], &x_s[0], &x_b[0], &mut out[0]);
            return;
        }
        let all_w = self.quants.as_chunks::<Q8_BLOCK_SIZE>().0;
        let bpr = self.blocks_per_row;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if has_avx512_vnni() {
            unsafe {
                match count {
                    2 => matvec_range_q8_xn_avx512_vnni::<2>(all_w, &self.scales, bpr, self.out_dim, x_q, x_s, x_b, out),
                    3 => matvec_range_q8_xn_avx512_vnni::<3>(all_w, &self.scales, bpr, self.out_dim, x_q, x_s, x_b, out),
                    4 => matvec_range_q8_xn_avx512_vnni::<4>(all_w, &self.scales, bpr, self.out_dim, x_q, x_s, x_b, out),
                    5 => matvec_range_q8_xn_avx512_vnni::<5>(all_w, &self.scales, bpr, self.out_dim, x_q, x_s, x_b, out),
                    6 => matvec_range_q8_xn_avx512_vnni::<6>(all_w, &self.scales, bpr, self.out_dim, x_q, x_s, x_b, out),
                    7 => matvec_range_q8_xn_avx512_vnni::<7>(all_w, &self.scales, bpr, self.out_dim, x_q, x_s, x_b, out),
                    8 => matvec_range_q8_xn_avx512_vnni::<8>(all_w, &self.scales, bpr, self.out_dim, x_q, x_s, x_b, out),
                    _ => {
                        for k in 0..count {
                            self.matvec_serial_with_q8_act(&x_q[k], &x_s[k], &x_b[k], &mut out[k]);
                        }
                    }
                }
            }
            return;
        }
        for k in 0..count {
            self.matvec_serial_with_q8_act(&x_q[k], &x_s[k], &x_b[k], &mut out[k]);
        }
    }

    pub fn matvec_with_q8_act(
        &self,
        x_q: &[[i8; Q8_BLOCK_SIZE]],
        x_s: &[f32],
        x_b: &[f32],
        out: &mut [f32],
    ) {
        let out_dim = self.out_dim;
        if out_dim < 256 {
            self.matvec_serial_with_q8_act(x_q, x_s, x_b, out);
            return;
        }
        let all_w = self.quants.as_chunks::<Q8_BLOCK_SIZE>().0;
        let bpr = self.blocks_per_row;
        let scales = &self.scales;
        let use_avx2 = has_avx2();
        let pool = q8_worker_pool();
        let n_chunks = pool.num_threads().min(out_dim);
        let chunk = out_dim.div_ceil(n_chunks);

        struct MatvecCtx {
            out_ptr: *mut f32,
            w_ptr: *const [i8; Q8_BLOCK_SIZE],
            s_ptr: *const f32,
            xq_ptr: *const [i8; Q8_BLOCK_SIZE],
            xs_ptr: *const f32,
            xb_ptr: *const f32,
            out_dim: usize,
            bpr: usize,
            chunk: usize,
            use_avx2: bool,
        }
        unsafe impl Sync for MatvecCtx {}

        let ctx = MatvecCtx {
            out_ptr: out.as_mut_ptr(),
            w_ptr: all_w.as_ptr(),
            s_ptr: scales.as_ptr(),
            xq_ptr: x_q.as_ptr(),
            xs_ptr: x_s.as_ptr(),
            xb_ptr: x_b.as_ptr(),
            out_dim,
            bpr,
            chunk,
            use_avx2,
        };

        fn worker(raw_ctx: *const (), chunk_idx: usize) {
            // SAFETY: caller blocks synchronously in parallel_for until all chunks finish,
            // and chunks write strictly disjoint ranges of `out_ptr[..out_dim]`.
            unsafe {
                let c = &*(raw_ctx as *const MatvecCtx);
                let start = chunk_idx * c.chunk;
                if start >= c.out_dim {
                    return;
                }
                let end = (start + c.chunk).min(c.out_dim);
                let w_all = std::slice::from_raw_parts(c.w_ptr, c.out_dim * c.bpr);
                let s_all = std::slice::from_raw_parts(c.s_ptr, c.out_dim * c.bpr);
                let x_blocks = std::slice::from_raw_parts(c.xq_ptr, c.bpr);
                let x_scales = std::slice::from_raw_parts(c.xs_ptr, c.bpr);
                let x_bias = std::slice::from_raw_parts(c.xb_ptr, c.bpr);
                let out_slice = std::slice::from_raw_parts_mut(c.out_ptr.add(start), end - start);
                matvec_range_q8_dispatch(
                    w_all, s_all, c.bpr, start, end, x_blocks, x_scales, x_bias, out_slice,
                    c.use_avx2,
                );
            }
        }

        let actual_chunks = out_dim.div_ceil(chunk);
        pool.parallel_for(actual_chunks, (&ctx as *const MatvecCtx) as *const (), worker);
    }

    /// Fused parallel execution of `2` matrices sharing the same quantized activation `(x_q, x_s, x_b)`
    /// (e.g. `gate` + `up`) in a **single** `Q8WorkerPool` barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_pair_with_q8_act(
        m0: &Q8Matrix,
        out0: &mut [f32],
        m1: &Q8Matrix,
        out1: &mut [f32],
        x_q: &[[i8; Q8_BLOCK_SIZE]],
        x_s: &[f32],
        x_b: &[f32],
    ) {
        let total = m0.out_dim + m1.out_dim;
        if total < 256 {
            m0.matvec_serial_with_q8_act(x_q, x_s, x_b, out0);
            m1.matvec_serial_with_q8_act(x_q, x_s, x_b, out1);
            return;
        }
        let pool = q8_worker_pool();
        let n_chunks = pool.num_threads().min(total);
        let chunk = total.div_ceil(n_chunks);
        let w0 = m0.quants.as_chunks::<Q8_BLOCK_SIZE>().0;
        let w1 = m1.quants.as_chunks::<Q8_BLOCK_SIZE>().0;

        struct PairCtx {
            w0: *const [i8; Q8_BLOCK_SIZE],
            s0: *const f32,
            o0: *mut f32,
            d0: usize,
            w1: *const [i8; Q8_BLOCK_SIZE],
            s1: *const f32,
            o1: *mut f32,
            d1: usize,
            xq: *const [i8; Q8_BLOCK_SIZE],
            xs: *const f32,
            xb: *const f32,
            total: usize,
            bpr: usize,
            chunk: usize,
            use_avx2: bool,
        }
        unsafe impl Sync for PairCtx {}

        let ctx = PairCtx {
            w0: w0.as_ptr(),
            s0: m0.scales.as_ptr(),
            o0: out0.as_mut_ptr(),
            d0: m0.out_dim,
            w1: w1.as_ptr(),
            s1: m1.scales.as_ptr(),
            o1: out1.as_mut_ptr(),
            d1: m1.out_dim,
            xq: x_q.as_ptr(),
            xs: x_s.as_ptr(),
            xb: x_b.as_ptr(),
            total,
            bpr: m0.blocks_per_row,
            chunk,
            use_avx2: has_avx2(),
        };

        fn worker(raw_ctx: *const (), chunk_idx: usize) {
            unsafe {
                let c = &*(raw_ctx as *const PairCtx);
                let start = chunk_idx * c.chunk;
                if start >= c.total {
                    return;
                }
                let end = (start + c.chunk).min(c.total);
                let xb = std::slice::from_raw_parts(c.xq, c.bpr);
                let xs = std::slice::from_raw_parts(c.xs, c.bpr);
                let xbias = std::slice::from_raw_parts(c.xb, c.bpr);
                if start < c.d0 {
                    let e0 = end.min(c.d0);
                    let w_all = std::slice::from_raw_parts(c.w0, c.d0 * c.bpr);
                    let s_all = std::slice::from_raw_parts(c.s0, c.d0 * c.bpr);
                    let out_slice = std::slice::from_raw_parts_mut(c.o0.add(start), e0 - start);
                    matvec_range_q8_dispatch(
                        w_all, s_all, c.bpr, start, e0, xb, xs, xbias, out_slice, c.use_avx2,
                    );
                }
                if end > c.d0 {
                    let s1 = start.saturating_sub(c.d0);
                    let e1 = end - c.d0;
                    let w_all = std::slice::from_raw_parts(c.w1, c.d1 * c.bpr);
                    let s_all = std::slice::from_raw_parts(c.s1, c.d1 * c.bpr);
                    let out_slice = std::slice::from_raw_parts_mut(c.o1.add(s1), e1 - s1);
                    matvec_range_q8_dispatch(
                        w_all, s_all, c.bpr, s1, e1, xb, xs, xbias, out_slice, c.use_avx2,
                    );
                }
            }
        }
        let actual_chunks = total.div_ceil(chunk);
        pool.parallel_for(actual_chunks, (&ctx as *const PairCtx) as *const (), worker);
    }

    /// Fused parallel execution of `3` matrices sharing the same quantized activation `(x_q, x_s, x_b)`
    /// (e.g. `Q` + `K` + `V`) in a **single** `Q8WorkerPool` barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_triple_with_q8_act(
        m0: &Q8Matrix,
        out0: &mut [f32],
        m1: &Q8Matrix,
        out1: &mut [f32],
        m2: &Q8Matrix,
        out2: &mut [f32],
        x_q: &[[i8; Q8_BLOCK_SIZE]],
        x_s: &[f32],
        x_b: &[f32],
    ) {
        let d0 = m0.out_dim;
        let d01 = d0 + m1.out_dim;
        let total = d01 + m2.out_dim;
        if total < 256 {
            m0.matvec_serial_with_q8_act(x_q, x_s, x_b, out0);
            m1.matvec_serial_with_q8_act(x_q, x_s, x_b, out1);
            m2.matvec_serial_with_q8_act(x_q, x_s, x_b, out2);
            return;
        }
        let pool = q8_worker_pool();
        let n_chunks = pool.num_threads().min(total);
        let chunk = total.div_ceil(n_chunks);
        let w0 = m0.quants.as_chunks::<Q8_BLOCK_SIZE>().0;
        let w1 = m1.quants.as_chunks::<Q8_BLOCK_SIZE>().0;
        let w2 = m2.quants.as_chunks::<Q8_BLOCK_SIZE>().0;

        struct TripleCtx {
            w0: *const [i8; Q8_BLOCK_SIZE],
            s0: *const f32,
            o0: *mut f32,
            d0: usize,
            w1: *const [i8; Q8_BLOCK_SIZE],
            s1: *const f32,
            o1: *mut f32,
            d1: usize,
            d01: usize,
            w2: *const [i8; Q8_BLOCK_SIZE],
            s2: *const f32,
            o2: *mut f32,
            d2: usize,
            xq: *const [i8; Q8_BLOCK_SIZE],
            xs: *const f32,
            xb: *const f32,
            total: usize,
            bpr: usize,
            chunk: usize,
            use_avx2: bool,
        }
        unsafe impl Sync for TripleCtx {}

        let ctx = TripleCtx {
            w0: w0.as_ptr(),
            s0: m0.scales.as_ptr(),
            o0: out0.as_mut_ptr(),
            d0,
            w1: w1.as_ptr(),
            s1: m1.scales.as_ptr(),
            o1: out1.as_mut_ptr(),
            d1: m1.out_dim,
            d01,
            w2: w2.as_ptr(),
            s2: m2.scales.as_ptr(),
            o2: out2.as_mut_ptr(),
            d2: m2.out_dim,
            xq: x_q.as_ptr(),
            xs: x_s.as_ptr(),
            xb: x_b.as_ptr(),
            total,
            bpr: m0.blocks_per_row,
            chunk,
            use_avx2: has_avx2(),
        };

        fn worker(raw_ctx: *const (), chunk_idx: usize) {
            unsafe {
                let c = &*(raw_ctx as *const TripleCtx);
                let start = chunk_idx * c.chunk;
                if start >= c.total {
                    return;
                }
                let end = (start + c.chunk).min(c.total);
                let xb = std::slice::from_raw_parts(c.xq, c.bpr);
                let xs = std::slice::from_raw_parts(c.xs, c.bpr);
                let xbias = std::slice::from_raw_parts(c.xb, c.bpr);
                if start < c.d0 {
                    let e0 = end.min(c.d0);
                    let w_all = std::slice::from_raw_parts(c.w0, c.d0 * c.bpr);
                    let s_all = std::slice::from_raw_parts(c.s0, c.d0 * c.bpr);
                    let out_slice = std::slice::from_raw_parts_mut(c.o0.add(start), e0 - start);
                    matvec_range_q8_dispatch(
                        w_all, s_all, c.bpr, start, e0, xb, xs, xbias, out_slice, c.use_avx2,
                    );
                }
                if start < c.d01 && end > c.d0 {
                    let s1 = start.saturating_sub(c.d0);
                    let e1 = end.min(c.d01) - c.d0;
                    let w_all = std::slice::from_raw_parts(c.w1, c.d1 * c.bpr);
                    let s_all = std::slice::from_raw_parts(c.s1, c.d1 * c.bpr);
                    let out_slice = std::slice::from_raw_parts_mut(c.o1.add(s1), e1 - s1);
                    matvec_range_q8_dispatch(
                        w_all, s_all, c.bpr, s1, e1, xb, xs, xbias, out_slice, c.use_avx2,
                    );
                }
                if end > c.d01 {
                    let s2 = start.saturating_sub(c.d01);
                    let e2 = end - c.d01;
                    let w_all = std::slice::from_raw_parts(c.w2, c.d2 * c.bpr);
                    let s_all = std::slice::from_raw_parts(c.s2, c.d2 * c.bpr);
                    let out_slice = std::slice::from_raw_parts_mut(c.o2.add(s2), e2 - s2);
                    matvec_range_q8_dispatch(
                        w_all, s_all, c.bpr, s2, e2, xb, xs, xbias, out_slice, c.use_avx2,
                    );
                }
            }
        }
        let actual_chunks = total.div_ceil(chunk);
        pool.parallel_for(actual_chunks, (&ctx as *const TripleCtx) as *const (), worker);
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        let bpr = self.blocks_per_row;
        let mut xq = vec![[0i8; Q8_BLOCK_SIZE]; bpr];
        let mut xs = vec![1.0f32; bpr];
        let mut xb = vec![0.0f32; bpr];
        quantize_act_q8_with_bias(x, bpr, &mut xq, &mut xs, &mut xb);
        self.matvec_with_q8_act(&xq, &xs, &xb, out);
    }

    pub fn matvec_serial(&self, x: &[f32], out: &mut [f32]) {
        let bpr = self.blocks_per_row;
        let mut xq = vec![[0i8; Q8_BLOCK_SIZE]; bpr];
        let mut xs = vec![1.0f32; bpr];
        let mut xb = vec![0.0f32; bpr];
        quantize_act_q8_with_bias(x, bpr, &mut xq, &mut xs, &mut xb);
        self.matvec_serial_with_q8_act(&xq, &xs, &xb, out);
    }
}

#[inline]
pub fn quantize_act_q8(
    x: &[f32],
    blocks: usize,
    out_q: &mut [[i8; Q8_BLOCK_SIZE]],
    out_s: &mut [f32],
) {
    let mut dummy = vec![0.0f32; blocks];
    quantize_act_q8_with_bias(x, blocks, out_q, out_s, &mut dummy);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn quantize_act_q8_with_bias_avx512(
    x: &[f32],
    blocks: usize,
    out_q: &mut [[i8; Q8_BLOCK_SIZE]],
    out_s: &mut [f32],
    out_bias: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    unsafe {
        let abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFF_FFFFu32 as i32));
        let lo_q = _mm512_set1_epi32(-127);
        let hi_q = _mm512_set1_epi32(127);
        let xlen = x.len();
        let xp_base = x.as_ptr();
        for br in 0..blocks {
            let start = br * Q8_BLOCK_SIZE;
            if start + Q8_BLOCK_SIZE <= xlen {
                let xp = xp_base.add(start);
                let v0 = _mm512_loadu_ps(xp);
                let v1 = _mm512_loadu_ps(xp.add(16));
                let vmax = _mm512_max_ps(_mm512_and_ps(v0, abs_mask), _mm512_and_ps(v1, abs_mask));
                let amax = _mm512_reduce_max_ps(vmax);
                let dst = out_q[br].as_mut_ptr() as *mut __m128i;
                if amax > 0.0 {
                    let scale = amax / 127.0;
                    let inv = _mm512_set1_ps(127.0 / amax);
                    let r0 = _mm512_roundscale_ps(_mm512_mul_ps(v0, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    let r1 = _mm512_roundscale_ps(_mm512_mul_ps(v1, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    let q0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(r0), lo_q), hi_q);
                    let q1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(r1), lo_q), hi_q);
                    let isum = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
                    _mm_storeu_si128(dst, _mm512_cvtepi32_epi8(q0));
                    _mm_storeu_si128(dst.add(1), _mm512_cvtepi32_epi8(q1));
                    out_s[br] = scale;
                    out_bias[br] = (128.0f32 * isum as f32) * scale;
                } else {
                    out_q[br].fill(0);
                    out_s[br] = 1.0;
                    out_bias[br] = 0.0;
                }
            } else {
                let end = xlen;
                let slice = &x[start..end];
                let mut amax = 0.0f32;
                for &v in slice {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                out_s[br] = scale;
                let dst = &mut out_q[br];
                dst.fill(0);
                let mut isum = 0i32;
                for (j, &v) in slice.iter().enumerate() {
                    let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    dst[j] = q;
                    isum += q as i32;
                }
                out_bias[br] = (128.0f32 * isum as f32) * scale;
            }
        }
    }
}

#[inline]
pub fn quantize_act_q8_with_bias(
    x: &[f32],
    blocks: usize,
    out_q: &mut [[i8; Q8_BLOCK_SIZE]],
    out_s: &mut [f32],
    out_bias: &mut [f32],
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx512_vnni() {
        unsafe {
            quantize_act_q8_with_bias_avx512(x, blocks, out_q, out_s, out_bias);
        }
        return;
    }
    for br in 0..blocks {
        let start = br * Q8_BLOCK_SIZE;
        let end = (start + Q8_BLOCK_SIZE).min(x.len());
        let slice = &x[start..end];
        let mut amax = 0.0f32;
        for &v in slice {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        out_s[br] = scale;
        let dst = &mut out_q[br];
        dst.fill(0);
        let mut isum = 0i32;
        for (j, &v) in slice.iter().enumerate() {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            dst[j] = q;
            isum += q as i32;
        }
        out_bias[br] = (128.0f32 * isum as f32) * scale;
    }
}

#[inline]
fn has_avx2() -> bool {
    static DETECTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DETECTED.get_or_init(|| {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            false
        }
    })
}

#[inline]
fn dot_q8_row_blocks_scalar(
    w_blocks: &[[i8; Q8_BLOCK_SIZE]],
    w_scales: &[f32],
    x_blocks: &[[i8; Q8_BLOCK_SIZE]],
    x_scales: &[f32],
) -> f32 {
    let mut sum = 0.0f32;
    for (((wb, &ws), xb), &xs) in w_blocks
        .iter()
        .zip(w_scales.iter())
        .zip(x_blocks.iter())
        .zip(x_scales.iter())
    {
        let mut isum = 0i32;
        for k in 0..Q8_BLOCK_SIZE {
            isum += (wb[k] as i32) * (xb[k] as i32);
        }
        sum += (isum as f32) * (ws * xs);
    }
    sum
}

#[inline]
fn has_avx512_vnni() -> bool {
    static DETECTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DETECTED.get_or_init(|| {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni")
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            false
        }
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn matvec_range_q8_avx512_vnni(
    w_all: &[[i8; Q8_BLOCK_SIZE]],
    s_all: &[f32],
    bpr: usize,
    row_start: usize,
    row_end: usize,
    x_blocks: &[[i8; Q8_BLOCK_SIZE]],
    x_scales: &[f32],
    x_bias: &[f32],
    out_slice: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    unsafe {
        let c128 = _mm512_set1_epi8(128u8 as i8);
        let zero = _mm512_setzero_si512();
        let c128_256 = _mm256_set1_epi8(128u8 as i8);
        let zero_256 = _mm256_setzero_si256();

        let pairs = bpr / 2;
        let mut xs_zmm = [_mm512_setzero_ps(); 64];
        let mut xs_zmm_heap: Vec<__m512> = Vec::new();
        let xs_zmm_ptr: *const __m512 = if pairs <= 64 {
            for p2 in 0..pairs {
                xs_zmm[p2] = _mm512_insertf32x8(
                    _mm512_castps256_ps512(_mm256_set1_ps(*x_scales.get_unchecked(2 * p2))),
                    _mm256_set1_ps(*x_scales.get_unchecked(2 * p2 + 1)),
                    1,
                );
            }
            xs_zmm.as_ptr()
        } else {
            xs_zmm_heap.reserve(pairs);
            for p2 in 0..pairs {
                xs_zmm_heap.push(_mm512_insertf32x8(
                    _mm512_castps256_ps512(_mm256_set1_ps(*x_scales.get_unchecked(2 * p2))),
                    _mm256_set1_ps(*x_scales.get_unchecked(2 * p2 + 1)),
                    1,
                ));
            }
            xs_zmm_heap.as_ptr()
        };
        let w_ptr = w_all.as_ptr();
        let s_ptr = s_all.as_ptr();
        let xq_ptr = x_blocks.as_ptr();
        let xb_ptr = x_bias.as_ptr();
        let out_ptr = out_slice.as_mut_ptr();

        for r in row_start..row_end {
            let base = r * bpr;
            let mut acc = _mm512_setzero_ps();
            let mut bias = 0.0f32;
            let mut p2 = 0usize;
            let mut i = 0usize;
            while p2 < pairs {
                let vx = _mm512_loadu_si512(xq_ptr.add(i) as *const __m512i);
                let wu = _mm512_xor_si512(
                    _mm512_loadu_si512(w_ptr.add(base + i) as *const __m512i),
                    c128,
                );
                let ws0 = *s_ptr.add(base + i);
                let ws1 = *s_ptr.add(base + i + 1);
                let v_ws = _mm512_insertf32x8(
                    _mm512_castps256_ps512(_mm256_set1_ps(ws0)),
                    _mm256_set1_ps(ws1),
                    1,
                );
                let sc = _mm512_mul_ps(v_ws, *xs_zmm_ptr.add(p2));
                acc = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, wu, vx)),
                    sc,
                    acc,
                );
                bias += ws0 * *xb_ptr.add(i) + ws1 * *xb_ptr.add(i + 1);
                i += 2;
                p2 += 1;
            }
            let mut v = _mm512_reduce_add_ps(acc) - bias;
            if i < bpr {
                let vx = _mm256_loadu_si256(x_blocks[i].as_ptr() as *const __m256i);
                let wu = _mm256_xor_si256(
                    _mm256_loadu_si256(w_all[base + i].as_ptr() as *const __m256i),
                    c128_256,
                );
                let d = _mm256_dpbusd_epi32(zero_256, wu, vx);
                let lo = _mm256_castsi256_si128(d);
                let hi = _mm256_extracti128_si256(d, 1);
                let s128 = _mm_add_epi32(lo, hi);
                let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
                let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
                let ws = s_all[base + i];
                v += (_mm_cvtsi128_si32(s32) as f32) * (ws * x_scales[i]) - ws * x_bias[i];
            }
            *out_ptr.add(r - row_start) = v;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_range_q8_avx2(
    w_all: &[[i8; Q8_BLOCK_SIZE]],
    s_all: &[f32],
    bpr: usize,
    row_start: usize,
    row_end: usize,
    x_blocks: &[[i8; Q8_BLOCK_SIZE]],
    x_scales: &[f32],
    out_slice: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    unsafe {
        let ones_16 = _mm256_set1_epi16(1);
        for r in row_start..row_end {
            let base = r * bpr;
            let mut acc = _mm256_setzero_ps();
            for i in 0..bpr {
                let vw = _mm256_loadu_si256(w_all[base + i].as_ptr() as *const __m256i);
                let vx = _mm256_loadu_si256(x_blocks[i].as_ptr() as *const __m256i);
                let ax = _mm256_sign_epi8(vx, vw);
                let aw = _mm256_sign_epi8(vw, vw);
                let prod16 = _mm256_maddubs_epi16(aw, ax);
                let prod32 = _mm256_madd_epi16(prod16, ones_16);
                let s = _mm256_set1_ps(s_all[base + i] * x_scales[i]);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod32), s, acc);
            }
            let hi = _mm256_extractf128_ps(acc, 1);
            let lo = _mm256_castps256_ps128(acc);
            let sum128 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(sum128);
            let sums = _mm_add_ps(sum128, shuf);
            let shuf2 = _mm_movehl_ps(sums, sums);
            out_slice[r - row_start] = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn matvec_range_q8_dispatch(
    w_all: &[[i8; Q8_BLOCK_SIZE]],
    s_all: &[f32],
    bpr: usize,
    row_start: usize,
    row_end: usize,
    x_blocks: &[[i8; Q8_BLOCK_SIZE]],
    x_scales: &[f32],
    x_bias: &[f32],
    out_slice: &mut [f32],
    use_avx2: bool,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx512_vnni() {
            unsafe {
                matvec_range_q8_avx512_vnni(
                    w_all, s_all, bpr, row_start, row_end, x_blocks, x_scales, x_bias, out_slice,
                );
            }
            return;
        }
        if use_avx2 {
            unsafe {
                matvec_range_q8_avx2(w_all, s_all, bpr, row_start, row_end, x_blocks, x_scales, out_slice);
            }
            return;
        }
    }
    let _ = (use_avx2, x_bias);
    for r in row_start..row_end {
        let base = r * bpr;
        out_slice[r - row_start] = dot_q8_row_blocks_scalar(
            &w_all[base..base + bpr],
            &s_all[base..base + bpr],
            x_blocks,
            x_scales,
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn matvec_range_q8_xn_avx512_vnni<const N: usize>(
    w_all: &[[i8; Q8_BLOCK_SIZE]],
    s_all: &[f32],
    bpr: usize,
    out_dim: usize,
    x_q: &[Vec<[i8; Q8_BLOCK_SIZE]>],
    x_s: &[Vec<f32>],
    x_b: &[Vec<f32>],
    out: &mut [Vec<f32>],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    debug_assert!(w_all.len() >= out_dim * bpr);
    debug_assert!(s_all.len() >= out_dim * bpr);
    debug_assert!(x_q.len() >= N && x_s.len() >= N && x_b.len() >= N && out.len() >= N);

    let w_ptr = w_all.as_ptr();
    let s_ptr = s_all.as_ptr();
    let xq_ptrs: [*const [i8; Q8_BLOCK_SIZE]; N] = std::array::from_fn(|k| x_q[k].as_ptr());
    let xs_ptrs: [*const f32; N] = std::array::from_fn(|k| x_s[k].as_ptr());
    let xb_ptrs: [*const f32; N] = std::array::from_fn(|k| x_b[k].as_ptr());
    let out_ptrs: [*mut f32; N] = std::array::from_fn(|k| out[k].as_mut_ptr());

    unsafe {
        let c128 = _mm512_set1_epi8(128u8 as i8);
        let zero = _mm512_setzero_si512();
        let c128_256 = _mm256_set1_epi8(128u8 as i8);
        let zero_256 = _mm256_setzero_si256();

        let pairs = bpr / 2;
        let mut xs_zmm = [[_mm512_setzero_ps(); 64]; N];
        let mut xs_zmm_heap: Vec<__m512> = Vec::new();
        let use_stack = pairs <= 64;
        if use_stack {
            for k in 0..N {
                for p2 in 0..pairs {
                    xs_zmm[k][p2] = _mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(*xs_ptrs[k].add(2 * p2))),
                        _mm256_set1_ps(*xs_ptrs[k].add(2 * p2 + 1)),
                        1,
                    );
                }
            }
        } else {
            xs_zmm_heap.reserve(N * pairs);
            for k in 0..N {
                for p2 in 0..pairs {
                    xs_zmm_heap.push(_mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(*xs_ptrs[k].add(2 * p2))),
                        _mm256_set1_ps(*xs_ptrs[k].add(2 * p2 + 1)),
                        1,
                    ));
                }
            }
        }
        let heap_ptr = xs_zmm_heap.as_ptr();

        for o in 0..out_dim {
            let base = o * bpr;
            let mut acc = [_mm512_setzero_ps(); N];
            let mut bias = [0.0f32; N];
            let mut p2 = 0usize;
            let mut i = 0usize;
            while p2 < pairs {
                let wu = _mm512_xor_si512(
                    _mm512_loadu_si512(w_ptr.add(base + i) as *const __m512i),
                    c128,
                );
                let ws0 = *s_ptr.add(base + i);
                let ws1 = *s_ptr.add(base + i + 1);
                let v_ws = _mm512_insertf32x8(
                    _mm512_castps256_ps512(_mm256_set1_ps(ws0)),
                    _mm256_set1_ps(ws1),
                    1,
                );
                for k in 0..N {
                    let vx = _mm512_loadu_si512(xq_ptrs[k].add(i) as *const __m512i);
                    let xs_v = if use_stack {
                        xs_zmm[k][p2]
                    } else {
                        *heap_ptr.add(k * pairs + p2)
                    };
                    let sc = _mm512_mul_ps(v_ws, xs_v);
                    acc[k] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, wu, vx)),
                        sc,
                        acc[k],
                    );
                    bias[k] += ws0 * *xb_ptrs[k].add(i) + ws1 * *xb_ptrs[k].add(i + 1);
                }
                i += 2;
                p2 += 1;
            }
            if i < bpr {
                let wu = _mm256_xor_si256(
                    _mm256_loadu_si256(w_ptr.add(base + i) as *const __m256i),
                    c128_256,
                );
                let ws = *s_ptr.add(base + i);
                for k in 0..N {
                    let vx = _mm256_loadu_si256(xq_ptrs[k].add(i) as *const __m256i);
                    let d = _mm256_dpbusd_epi32(zero_256, wu, vx);
                    let lo = _mm256_castsi256_si128(d);
                    let hi = _mm256_extracti128_si256(d, 1);
                    let s128 = _mm_add_epi32(lo, hi);
                    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
                    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
                    *out_ptrs[k].add(o) = (_mm512_reduce_add_ps(acc[k]) - bias[k])
                        + (_mm_cvtsi128_si32(s32) as f32) * (ws * *xs_ptrs[k].add(i))
                        - ws * *xb_ptrs[k].add(i);
                }
            } else {
                for k in 0..N {
                    *out_ptrs[k].add(o) = _mm512_reduce_add_ps(acc[k]) - bias[k];
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Q8PoolJob {
    n_chunks: usize,
    ctx: *const (),
    func: fn(*const (), usize),
}
unsafe impl Send for Q8PoolJob {}

struct Q8JobCell(std::cell::UnsafeCell<Q8PoolJob>);
unsafe impl Sync for Q8JobCell {}

struct Q8WorkerPool {
    n_threads: usize,
    n_workers: usize,
    gen_atomic: std::sync::Arc<std::sync::atomic::AtomicU64>,
    job: std::sync::Arc<Q8JobCell>,
    sleep_state: std::sync::Arc<(std::sync::Mutex<u64>, std::sync::Condvar)>,
    sleeping_workers: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    call_lock: std::sync::Mutex<()>,
    next_chunk: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    workers_done: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Q8WorkerPool {
    fn new(n_threads: usize) -> Self {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        use std::sync::{Arc, Condvar, Mutex};

        let n_threads = n_threads.max(1);
        let n_workers = n_threads.saturating_sub(1);
        let noop: fn(*const (), usize) = |_, _| {};
        let gen_atomic = Arc::new(AtomicU64::new(0));
        let job = Arc::new(Q8JobCell(std::cell::UnsafeCell::new(Q8PoolJob {
            n_chunks: 0,
            ctx: std::ptr::null(),
            func: noop,
        })));
        let sleep_state = Arc::new((Mutex::new(0u64), Condvar::new()));
        let sleeping_workers = Arc::new(AtomicUsize::new(0));
        let next_chunk = Arc::new(AtomicUsize::new(0));
        let workers_done = Arc::new(AtomicUsize::new(0));

        for _worker_idx in 0..n_workers {
            let ga = Arc::clone(&gen_atomic);
            let jb = Arc::clone(&job);
            let ss = Arc::clone(&sleep_state);
            let sw = Arc::clone(&sleeping_workers);
            let nc = Arc::clone(&next_chunk);
            let wd = Arc::clone(&workers_done);
            let _ = std::thread::Builder::new()
                .name("q8-realizer".to_string())
                .spawn(move || {
                    let mut seen_gen = 0u64;
                    loop {
                        // Lock-free spin so back-to-back layer dispatches never touch a Mutex.
                        let mut cur_gen = ga.load(Ordering::SeqCst);
                        if cur_gen == seen_gen {
                            for _ in 0..20_000 {
                                std::hint::spin_loop();
                                cur_gen = ga.load(Ordering::SeqCst);
                                if cur_gen != seen_gen {
                                    break;
                                }
                            }
                        }
                        if cur_gen == seen_gen {
                            // SeqCst Dekker pairing with main's store(gen) -> load(sw).
                            sw.fetch_add(1, Ordering::SeqCst);
                            if ga.load(Ordering::SeqCst) == seen_gen {
                                let Ok(mut guard) = ss.0.lock() else {
                                    sw.fetch_sub(1, Ordering::SeqCst);
                                    return;
                                };
                                while ga.load(Ordering::SeqCst) == seen_gen {
                                    match ss.1.wait(guard) {
                                        Ok(g) => guard = g,
                                        Err(_) => {
                                            sw.fetch_sub(1, Ordering::SeqCst);
                                            return;
                                        }
                                    }
                                }
                                let _ = *guard;
                            }
                            sw.fetch_sub(1, Ordering::SeqCst);
                            cur_gen = ga.load(Ordering::SeqCst);
                        }
                        seen_gen = cur_gen;
                        // SAFETY: writer holds `call_lock` and does not mutate `job` again until
                        // every worker increments `workers_done` after finishing this generation.
                        let j = unsafe { *jb.0.get() };
                        loop {
                            let idx = nc.fetch_add(1, Ordering::Relaxed);
                            if idx >= j.n_chunks {
                                break;
                            }
                            (j.func)(j.ctx, idx);
                        }
                        wd.fetch_add(1, Ordering::Release);
                    }
                });
        }

        Self {
            n_threads,
            n_workers,
            gen_atomic,
            job,
            sleep_state,
            sleeping_workers,
            call_lock: Mutex::new(()),
            next_chunk,
            workers_done,
        }
    }

    #[inline]
    fn num_threads(&self) -> usize {
        self.n_threads
    }

    fn parallel_for(&self, n_chunks: usize, ctx: *const (), func: fn(*const (), usize)) {
        use std::sync::atomic::Ordering;
        if n_chunks <= 1 || self.n_workers == 0 {
            for idx in 0..n_chunks {
                func(ctx, idx);
            }
            return;
        }
        let Ok(_serial) = self.call_lock.lock() else {
            for idx in 0..n_chunks {
                func(ctx, idx);
            }
            return;
        };
        // SAFETY: `call_lock` guarantees exclusive write access, and no worker is reading `job`
        // because the previous `parallel_for` waited for `workers_done == n_workers`.
        unsafe {
            *self.job.0.get() = Q8PoolJob {
                n_chunks,
                ctx,
                func,
            };
        }
        self.next_chunk.store(0, Ordering::Relaxed);
        self.workers_done.store(0, Ordering::Release);
        let new_gen = self.gen_atomic.load(Ordering::Relaxed).wrapping_add(1);
        // SeqCst Dekker pairing with worker fetch_add(sw) -> load(ga).
        self.gen_atomic.store(new_gen, Ordering::SeqCst);
        if self.sleeping_workers.load(Ordering::SeqCst) > 0 {
            if let Ok(mut guard) = self.sleep_state.0.lock() {
                *guard = new_gen;
                self.sleep_state.1.notify_all();
            }
        }
        loop {
            let idx = self.next_chunk.fetch_add(1, Ordering::Relaxed);
            if idx >= n_chunks {
                break;
            }
            func(ctx, idx);
        }
        while self.workers_done.load(Ordering::Acquire) < self.n_workers {
            std::hint::spin_loop();
        }
    }
}

fn q8_worker_pool() -> &'static Q8WorkerPool {
    static POOL: std::sync::OnceLock<Q8WorkerPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let env_n = std::env::var("NEUROAXIS_Q8_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        let n = env_n
            .map(|x| x.clamp(1, 32))
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|x| (x.get() / 2).clamp(4, 16))
                    .unwrap_or(8)
            });
        Q8WorkerPool::new(n)
    })
}

#[derive(Debug, Clone)]
pub struct Q8LoraLinear {
    pub a: Vec<f32>, // [rank, d_in]
    pub b: Vec<f32>, // [d_out, rank]
    pub rank: usize,
    pub d_in: usize,
    pub d_out: usize,
}

impl Q8LoraLinear {
    fn from_burn(lp: &LoraLinearPair) -> Result<Self, GroundingError> {
        let read_canon = |lin: &Linear, out_d: usize, in_d: usize| -> Result<Vec<f32>, GroundingError> {
            let v = lin
                .weight
                .val()
                .cast(FloatDType::F32)
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(format!("{e:?}")))?
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(format!("{e:?}")))?;
            // Burn Linear stores [d_in, d_out]; transpose to canonical [out_d, in_d].
            let mut tr = vec![0.0f32; out_d * in_d];
            for i in 0..in_d {
                for o in 0..out_d {
                    tr[o * in_d + i] = v[i * out_d + o];
                }
            }
            Ok(tr)
        };
        let a_dims = lp.a.weight.val().dims();
        let b_dims = lp.b.weight.val().dims();
        // Burn Linear stores [d_in, d_out]
        let (d_in, rank) = (a_dims[0], a_dims[1]);
        let d_out = b_dims[1];
        Ok(Self {
            a: read_canon(&lp.a, rank, d_in)?,
            b: read_canon(&lp.b, d_out, rank)?,
            rank,
            d_in,
            d_out,
        })
    }

    pub fn add_delta(&self, x: &[f32], scale: f32, out: &mut [f32]) {
        let mut mid = vec![0.0f32; self.rank];
        for r in 0..self.rank {
            let row = &self.a[r * self.d_in..(r + 1) * self.d_in];
            let mut s = 0.0f32;
            for i in 0..self.d_in {
                s += row[i] * x[i];
            }
            mid[r] = s * scale;
        }
        for o in 0..self.d_out {
            let row = &self.b[o * self.rank..(o + 1) * self.rank];
            let mut s = 0.0f32;
            for r in 0..self.rank {
                s += row[r] * mid[r];
            }
            out[o] += s;
        }
    }
}

#[derive(Debug, Clone)]
pub struct Q8LoraLayer {
    pub q: Q8LoraLinear,
    pub k: Q8LoraLinear,
    pub v: Q8LoraLinear,
    pub o: Q8LoraLinear,
    pub gate: Q8LoraLinear,
    pub up: Q8LoraLinear,
    pub down: Q8LoraLinear,
}

#[derive(Debug, Clone)]
pub struct Q8LoraPack {
    pub layers: Vec<Q8LoraLayer>,
    pub scale: f32,
}

impl Q8LoraPack {
    pub fn from_burn(pack: &RealizerLoraPack) -> Result<Self, GroundingError> {
        let mut layers = Vec::with_capacity(pack.layers.len());
        for l in &pack.layers {
            layers.push(Q8LoraLayer {
                q: Q8LoraLinear::from_burn(&l.q)?,
                k: Q8LoraLinear::from_burn(&l.k)?,
                v: Q8LoraLinear::from_burn(&l.v)?,
                o: Q8LoraLinear::from_burn(&l.o)?,
                gate: Q8LoraLinear::from_burn(&l.gate)?,
                up: Q8LoraLinear::from_burn(&l.up)?,
                down: Q8LoraLinear::from_burn(&l.down)?,
            });
        }
        Ok(Self {
            layers,
            scale: pack.scale,
        })
    }
}

#[derive(Debug, Clone)]
pub struct Q8Layer {
    pub attn_norm: Vec<f32>,
    pub q: Q8Matrix,
    pub k: Q8Matrix,
    pub v: Q8Matrix,
    pub o: Q8Matrix,
    pub ffn_norm: Vec<f32>,
    pub gate: Q8Matrix,
    pub up: Q8Matrix,
    pub down: Q8Matrix,
}

#[derive(Debug, Clone, Default)]
pub struct Q8DecodeScratch {
    h: Vec<f32>,
    xn: Vec<f32>,
    q: Vec<f32>,
    k_new: Vec<f32>,
    v_new: Vec<f32>,
    ctx: Vec<f32>,
    o_out: Vec<f32>,
    g_out: Vec<f32>,
    u_out: Vec<f32>,
    dm_q: Vec<[i8; Q8_BLOCK_SIZE]>,
    dm_s: Vec<f32>,
    dm_b: Vec<f32>,
    qd_q: Vec<[i8; Q8_BLOCK_SIZE]>,
    qd_s: Vec<f32>,
    qd_b: Vec<f32>,
    dff_q: Vec<[i8; Q8_BLOCK_SIZE]>,
    dff_s: Vec<f32>,
    dff_b: Vec<f32>,
    scores: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Q8KvCache {
    pub k: Vec<Vec<f32>>, // per layer: [cached_len * kv_dim]
    pub v: Vec<Vec<f32>>, // per layer: [cached_len * kv_dim]
    pub cached_len: usize,
    pub scratch: Q8DecodeScratch,
}

/// CPU `Q8_0` fallback engine for `ThoughtRealizerPrefixLM` (`0` VRAM).
#[derive(Debug, Clone)]
pub struct ThoughtRealizerQ8Cpu {
    pub config: ThoughtRealizerConfig,
    pub token_embed: Q8Matrix,
    pub layers: Vec<Q8Layer>,
    pub final_norm: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

fn rms_norm_slice_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv = 1.0f32 / (sum_sq / x.len() as f32 + eps.max(1e-12)).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
}

fn apply_rope_vec(x: &mut [f32], cos_row: &[f32], sin_row: &[f32], n_heads: usize, head_dim: usize) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let off = h * head_dim;
        for i in 0..half {
            let x1 = x[off + i];
            let x2 = x[off + half + i];
            let c = cos_row[i];
            let s = sin_row[i];
            x[off + i] = x1 * c - x2 * s;
            x[off + half + i] = x2 * c + x1 * s;
        }
    }
}

#[inline(always)]
fn fast_exp_neg(x: f32) -> f32 {
    if x <= -87.0 {
        return 0.0;
    }
    let t = x * std::f32::consts::LOG2_E;
    let k = t.floor();
    let f = t - k;
    let p = 1.0
        + f * (std::f32::consts::LN_2
            + f * (0.240_226_5
                + f * (0.055_504_11
                    + f * (0.009_618_13 + f * (0.001_333_36 + f * 0.000_154_04)))));
    let pow2k = f32::from_bits(((k as i32 + 127) as u32) << 23);
    pow2k * p
}

#[inline(always)]
fn fast_exp_clamped(x: f32) -> f32 {
    let xc = x.clamp(-87.0, 87.0);
    let t = xc * std::f32::consts::LOG2_E;
    let k = t.floor();
    let f = t - k;
    let p = 1.0
        + f * (std::f32::consts::LN_2
            + f * (0.240_226_5
                + f * (0.055_504_11
                    + f * (0.009_618_13 + f * (0.001_333_36 + f * 0.000_154_04)))));
    let pow2k = f32::from_bits(((k as i32 + 127) as u32) << 23);
    pow2k * p
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,fma")]
unsafe fn swiglu_mul_avx512(g: &mut [f32], u: &[f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    unsafe {
        let lo_c = _mm512_set1_ps(-87.0);
        let hi_c = _mm512_set1_ps(87.0);
        let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
        let one = _mm512_set1_ps(1.0);
        let c1 = _mm512_set1_ps(std::f32::consts::LN_2);
        let c2 = _mm512_set1_ps(0.240_226_5);
        let c3 = _mm512_set1_ps(0.055_504_11);
        let c4 = _mm512_set1_ps(0.009_618_13);
        let c5 = _mm512_set1_ps(0.001_333_36);
        let c6 = _mm512_set1_ps(0.000_154_04);
        let bias = _mm512_set1_epi32(127);

        let n = g.len();
        let gp = g.as_mut_ptr();
        let up = u.as_ptr();
        let mut j = 0usize;
        while j + 16 <= n {
            let gv = _mm512_loadu_ps(gp.add(j));
            let uv = _mm512_loadu_ps(up.add(j));
            let x = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(_mm512_setzero_ps(), gv), lo_c), hi_c);
            let t = _mm512_mul_ps(x, log2e);
            let k = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
            let f = _mm512_sub_ps(t, k);
            let mut poly = _mm512_fmadd_ps(f, c6, c5);
            poly = _mm512_fmadd_ps(f, poly, c4);
            poly = _mm512_fmadd_ps(f, poly, c3);
            poly = _mm512_fmadd_ps(f, poly, c2);
            poly = _mm512_fmadd_ps(f, poly, c1);
            poly = _mm512_fmadd_ps(f, poly, one);
            let pow2k = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(k), bias), 23));
            let e = _mm512_mul_ps(pow2k, poly);
            let silu = _mm512_div_ps(gv, _mm512_add_ps(one, e));
            _mm512_storeu_ps(gp.add(j), _mm512_mul_ps(silu, uv));
            j += 16;
        }
        while j < n {
            let gv = *gp.add(j);
            *gp.add(j) = (gv / (1.0 + fast_exp_clamped(-gv))) * *up.add(j);
            j += 1;
        }
    }
}

#[inline]
fn swiglu_mul_dispatch(g: &mut [f32], u: &[f32]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx512_vnni() {
        unsafe { swiglu_mul_avx512(g, u) };
        return;
    }
    for j in 0..g.len() {
        let gv = g[j];
        g[j] = (gv / (1.0 + fast_exp_clamped(-gv))) * u[j];
    }
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn attn_head_scalar(
    q_slice: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    total_len: usize,
    kvd: usize,
    kvh_off: usize,
    hd: usize,
    scale: f32,
    scores: &mut [f32],
    c_dst: &mut [f32],
) {
    let mut max_s = f32::NEG_INFINITY;
    for kt in 0..total_len {
        let base = kt * kvd + kvh_off;
        let k_slice = &k_all[base..base + hd];
        let mut dot = 0.0f32;
        for j in 0..hd {
            dot += q_slice[j] * k_slice[j];
        }
        let s = dot * scale;
        scores[kt] = s;
        if s > max_s {
            max_s = s;
        }
    }
    let mut denom = 0.0f32;
    for s in &mut scores[..total_len] {
        *s = fast_exp_neg(*s - max_s);
        denom += *s;
    }
    let inv_d = 1.0f32 / denom.max(1e-12);
    c_dst.fill(0.0);
    for kt in 0..total_len {
        let w = scores[kt] * inv_d;
        let base = kt * kvd + kvh_off;
        let v_slice = &v_all[base..base + hd];
        for j in 0..hd {
            c_dst[j] += w * v_slice[j];
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attn_head_avx512(
    q_slice: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    total_len: usize,
    kvd: usize,
    kvh_off: usize,
    scale: f32,
    scores: &mut [f32],
    c_dst: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    unsafe {
        let qp = q_slice.as_ptr();
        let q0 = _mm512_loadu_ps(qp);
        let q1 = _mm512_loadu_ps(qp.add(16));
        let q2 = _mm512_loadu_ps(qp.add(32));
        let q3 = _mm512_loadu_ps(qp.add(48));
        let k_base = k_all.as_ptr().add(kvh_off);
        let mut max_s = f32::NEG_INFINITY;
        for kt in 0..total_len {
            let kp = k_base.add(kt * kvd);
            let mut d0 = _mm512_mul_ps(q0, _mm512_loadu_ps(kp));
            let mut d1 = _mm512_mul_ps(q1, _mm512_loadu_ps(kp.add(16)));
            d0 = _mm512_fmadd_ps(q2, _mm512_loadu_ps(kp.add(32)), d0);
            d1 = _mm512_fmadd_ps(q3, _mm512_loadu_ps(kp.add(48)), d1);
            let s = _mm512_reduce_add_ps(_mm512_add_ps(d0, d1)) * scale;
            *scores.get_unchecked_mut(kt) = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut denom = 0.0f32;
        for s in &mut scores[..total_len] {
            *s = fast_exp_neg(*s - max_s);
            denom += *s;
        }
        let inv_d = 1.0f32 / denom.max(1e-12);
        let v_base = v_all.as_ptr().add(kvh_off);
        let mut o0 = _mm512_setzero_ps();
        let mut o1 = _mm512_setzero_ps();
        let mut o2 = _mm512_setzero_ps();
        let mut o3 = _mm512_setzero_ps();
        for kt in 0..total_len {
            let w = _mm512_set1_ps(*scores.get_unchecked(kt) * inv_d);
            let vp = v_base.add(kt * kvd);
            o0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vp), o0);
            o1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vp.add(16)), o1);
            o2 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vp.add(32)), o2);
            o3 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vp.add(48)), o3);
        }
        let dp = c_dst.as_mut_ptr();
        _mm512_storeu_ps(dp, o0);
        _mm512_storeu_ps(dp.add(16), o1);
        _mm512_storeu_ps(dp.add(32), o2);
        _mm512_storeu_ps(dp.add(48), o3);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attn_head_avx2(
    q_slice: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    total_len: usize,
    kvd: usize,
    kvh_off: usize,
    scale: f32,
    scores: &mut [f32],
    c_dst: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    unsafe {
        let qp = q_slice.as_ptr();
        let qs: [__m256; 8] = std::array::from_fn(|k| _mm256_loadu_ps(qp.add(k * 8)));
        let k_base = k_all.as_ptr().add(kvh_off);
        let mut max_s = f32::NEG_INFINITY;
        for kt in 0..total_len {
            let kp = k_base.add(kt * kvd);
            let mut d0 = _mm256_mul_ps(qs[0], _mm256_loadu_ps(kp));
            let mut d1 = _mm256_mul_ps(qs[1], _mm256_loadu_ps(kp.add(8)));
            d0 = _mm256_fmadd_ps(qs[2], _mm256_loadu_ps(kp.add(16)), d0);
            d1 = _mm256_fmadd_ps(qs[3], _mm256_loadu_ps(kp.add(24)), d1);
            d0 = _mm256_fmadd_ps(qs[4], _mm256_loadu_ps(kp.add(32)), d0);
            d1 = _mm256_fmadd_ps(qs[5], _mm256_loadu_ps(kp.add(40)), d1);
            d0 = _mm256_fmadd_ps(qs[6], _mm256_loadu_ps(kp.add(48)), d0);
            d1 = _mm256_fmadd_ps(qs[7], _mm256_loadu_ps(kp.add(56)), d1);
            let sum256 = _mm256_add_ps(d0, d1);
            let hi = _mm256_extractf128_ps(sum256, 1);
            let lo = _mm256_castps256_ps128(sum256);
            let s128 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(s128);
            let sums = _mm_add_ps(s128, shuf);
            let shuf2 = _mm_movehl_ps(sums, sums);
            let s = _mm_cvtss_f32(_mm_add_ss(sums, shuf2)) * scale;
            *scores.get_unchecked_mut(kt) = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut denom = 0.0f32;
        for s in &mut scores[..total_len] {
            *s = fast_exp_neg(*s - max_s);
            denom += *s;
        }
        let inv_d = 1.0f32 / denom.max(1e-12);
        let v_base = v_all.as_ptr().add(kvh_off);
        let mut os = [_mm256_setzero_ps(); 8];
        for kt in 0..total_len {
            let w = _mm256_set1_ps(*scores.get_unchecked(kt) * inv_d);
            let vp = v_base.add(kt * kvd);
            for (k, o) in os.iter_mut().enumerate() {
                *o = _mm256_fmadd_ps(w, _mm256_loadu_ps(vp.add(k * 8)), *o);
            }
        }
        let dp = c_dst.as_mut_ptr();
        for (k, &o) in os.iter().enumerate() {
            _mm256_storeu_ps(dp.add(k * 8), o);
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn attn_head_dispatch(
    q_slice: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    total_len: usize,
    kvd: usize,
    kvh_off: usize,
    hd: usize,
    scale: f32,
    scores: &mut [f32],
    c_dst: &mut [f32],
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if hd == 64 {
        if has_avx512_vnni() {
            unsafe {
                attn_head_avx512(
                    q_slice, k_all, v_all, total_len, kvd, kvh_off, scale, scores, c_dst,
                );
            }
            return;
        }
        if has_avx2() {
            unsafe {
                attn_head_avx2(
                    q_slice, k_all, v_all, total_len, kvd, kvh_off, scale, scores, c_dst,
                );
            }
            return;
        }
    }
    attn_head_scalar(q_slice, k_all, v_all, total_len, kvd, kvh_off, hd, scale, scores, c_dst);
}

#[allow(clippy::too_many_arguments)]
impl ThoughtRealizerQ8Cpu {
    pub fn from_burn_model(model: &ThoughtRealizerPrefixLM) -> Result<Self, GroundingError> {
        let cfg = model.config();
        let read_2d = |t: Tensor<2>| -> Result<(Vec<usize>, Vec<f32>), GroundingError> {
            let dims = t.dims();
            let v = t
                .cast(FloatDType::F32)
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(format!("{e:?}")))?
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(format!("{e:?}")))?;
            Ok((vec![dims[0], dims[1]], v))
        };
        let read_1d = |t: Tensor<1>| -> Result<Vec<f32>, GroundingError> {
            t.cast(FloatDType::F32)
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(format!("{e:?}")))?
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(format!("{e:?}")))
        };
        let quant_linear = |lin: &Linear, out_d: usize, in_d: usize| -> Result<Q8Matrix, GroundingError> {
            let (dims, data) = read_2d(lin.weight.val())?;
            if dims != [in_d, out_d] {
                return Err(GroundingError::InvalidConfig(format!(
                    "expected Burn Linear dims [{in_d}, {out_d}], got {dims:?}"
                )));
            }
            // Burn Linear ALWAYS stores [d_in, d_out]; transpose to row-major [out_d, in_d].
            let mut tr = vec![0.0f32; out_d * in_d];
            for i in 0..in_d {
                for o in 0..out_d {
                    tr[o * in_d + i] = data[i * out_d + o];
                }
            }
            Ok(Q8Matrix::quantize_row_major(&tr, out_d, in_d))
        };
        let (_, emb_data) = read_2d(model.token_embed.weight.val())?;
        let token_embed = Q8Matrix::quantize_row_major(&emb_data, cfg.vocab_size, cfg.d_model);
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let dm = cfg.d_model;
        let dff = cfg.d_ff;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in &model.layers {
            layers.push(Q8Layer {
                attn_norm: read_1d(l.attn_norm.weight.val())?,
                q: quant_linear(&l.q_proj, qd, dm)?,
                k: quant_linear(&l.k_proj, kvd, dm)?,
                v: quant_linear(&l.v_proj, kvd, dm)?,
                o: quant_linear(&l.o_proj, dm, qd)?,
                ffn_norm: read_1d(l.ffn_norm.weight.val())?,
                gate: quant_linear(&l.gate_proj, dff, dm)?,
                up: quant_linear(&l.up_proj, dff, dm)?,
                down: quant_linear(&l.down_proj, dm, dff)?,
            });
        }
        let final_norm = read_1d(model.final_norm.weight.val())?;
        let (rope_cos, rope_sin) =
            build_1d_rope_cos_sin_table(0, cfg.max_seq_len, cfg.head_dim, cfg.rope_theta);
        Ok(Self {
            config: cfg,
            token_embed,
            layers,
            final_norm,
            rope_cos,
            rope_sin,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        let mut total = self.token_embed.resident_bytes() + self.final_norm.len() * 4;
        for l in &self.layers {
            total += l.attn_norm.len() * 4
                + l.ffn_norm.len() * 4
                + l.q.resident_bytes()
                + l.k.resident_bytes()
                + l.v.resident_bytes()
                + l.o.resident_bytes()
                + l.gate.resident_bytes()
                + l.up.resident_bytes()
                + l.down.resident_bytes();
        }
        total + (self.rope_cos.len() + self.rope_sin.len()) * 4
    }

    pub fn resident_mib(&self) -> f32 {
        self.resident_bytes() as f32 / (1024.0 * 1024.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_linear_q8(
        mat: &Q8Matrix,
        lora: Option<&Q8LoraLinear>,
        scale: f32,
        x_q: &[[i8; Q8_BLOCK_SIZE]],
        x_s: &[f32],
        x_b: &[f32],
        x_f32: &[f32],
        out: &mut [f32],
    ) {
        mat.matvec_with_q8_act(x_q, x_s, x_b, out);
        if let Some(lp) = lora {
            lp.add_delta(x_f32, scale, out);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_linear_serial_batch_n(
        mat: &Q8Matrix,
        lora: Option<&Q8LoraLinear>,
        scale: f32,
        count: usize,
        x_q: &[Vec<[i8; Q8_BLOCK_SIZE]>],
        x_s: &[Vec<f32>],
        x_b: &[Vec<f32>],
        x_f32: &[Vec<f32>],
        out: &mut [Vec<f32>],
    ) {
        mat.matvec_serial_batch_n(count, x_q, x_s, x_b, out);
        if let Some(lp) = lora {
            for k in 0..count {
                lp.add_delta(&x_f32[k], scale, &mut out[k]);
            }
        }
    }

    pub fn prefill_prefix(
        &self,
        prefix_tokens: &[u16],
        lora: Option<&Q8LoraPack>,
    ) -> Q8KvCache {
        let cfg = &self.config;
        let dm = cfg.d_model;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let dff = cfg.d_ff;
        let hd = cfg.head_dim;
        let group = cfg.n_heads / cfg.n_kv_heads;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let p = prefix_tokens.len();

        let mut h = vec![0.0f32; p * dm];
        for (t, &tok) in prefix_tokens.iter().enumerate() {
            self.token_embed
                .row_dequant_into(tok as usize, &mut h[t * dm..(t + 1) * dm]);
        }

        let mut cache_k = Vec::with_capacity(cfg.n_layers);
        let mut cache_v = Vec::with_capacity(cfg.n_layers);
        let mut q_all = vec![0.0f32; p * qd];
        let mut k_all = vec![0.0f32; p * kvd];
        let mut v_all = vec![0.0f32; p * kvd];
        let lscale = lora.map(|lp| lp.scale).unwrap_or(0.0);
        let pool = q8_worker_pool();
        let n_chunks = pool.num_threads().min(p.max(1));
        let t_chunk = p.max(1).div_ceil(n_chunks);
        let actual_chunks = p.div_ceil(t_chunk);

        let dm_blocks = dm.div_ceil(Q8_BLOCK_SIZE);
        let qd_blocks = qd.div_ceil(Q8_BLOCK_SIZE);
        let dff_blocks = dff.div_ceil(Q8_BLOCK_SIZE);

        struct PrefillChunkScratch {
            xn: [Vec<f32>; 8],
            dm_q: [Vec<[i8; Q8_BLOCK_SIZE]>; 8],
            dm_s: [Vec<f32>; 8],
            dm_b: [Vec<f32>; 8],
            q_buf: [Vec<f32>; 8],
            k_buf: [Vec<f32>; 8],
            v_buf: [Vec<f32>; 8],
            ctx: [Vec<f32>; 8],
            o_out: [Vec<f32>; 8],
            g_out: [Vec<f32>; 8],
            u_out: [Vec<f32>; 8],
            qd_q: [Vec<[i8; Q8_BLOCK_SIZE]>; 8],
            qd_s: [Vec<f32>; 8],
            qd_b: [Vec<f32>; 8],
            dff_q: [Vec<[i8; Q8_BLOCK_SIZE]>; 8],
            dff_s: [Vec<f32>; 8],
            dff_b: [Vec<f32>; 8],
            scores: Vec<f32>,
        }
        let mut scratches: Vec<PrefillChunkScratch> = (0..actual_chunks)
            .map(|_| PrefillChunkScratch {
                xn: std::array::from_fn(|_| vec![0.0f32; dm]),
                dm_q: std::array::from_fn(|_| vec![[0i8; Q8_BLOCK_SIZE]; dm_blocks]),
                dm_s: std::array::from_fn(|_| vec![1.0f32; dm_blocks]),
                dm_b: std::array::from_fn(|_| vec![0.0f32; dm_blocks]),
                q_buf: std::array::from_fn(|_| vec![0.0f32; qd]),
                k_buf: std::array::from_fn(|_| vec![0.0f32; kvd]),
                v_buf: std::array::from_fn(|_| vec![0.0f32; kvd]),
                ctx: std::array::from_fn(|_| vec![0.0f32; qd]),
                o_out: std::array::from_fn(|_| vec![0.0f32; dm]),
                g_out: std::array::from_fn(|_| vec![0.0f32; dff]),
                u_out: std::array::from_fn(|_| vec![0.0f32; dff]),
                qd_q: std::array::from_fn(|_| vec![[0i8; Q8_BLOCK_SIZE]; qd_blocks]),
                qd_s: std::array::from_fn(|_| vec![1.0f32; qd_blocks]),
                qd_b: std::array::from_fn(|_| vec![0.0f32; qd_blocks]),
                dff_q: std::array::from_fn(|_| vec![[0i8; Q8_BLOCK_SIZE]; dff_blocks]),
                dff_s: std::array::from_fn(|_| vec![1.0f32; dff_blocks]),
                dff_b: std::array::from_fn(|_| vec![0.0f32; dff_blocks]),
                scores: vec![0.0f32; p],
            })
            .collect();

        struct PrefillACtx {
            cfg: *const ThoughtRealizerConfig,
            layer: *const Q8Layer,
            ll: *const Q8LoraLayer,
            has_ll: bool,
            lscale: f32,
            h_ptr: *const f32,
            q_ptr: *mut f32,
            k_ptr: *mut f32,
            v_ptr: *mut f32,
            rope_cos: *const f32,
            rope_sin: *const f32,
            scratch_ptr: *mut PrefillChunkScratch,
            p: usize,
            t_chunk: usize,
        }
        unsafe impl Sync for PrefillACtx {}
        fn prefill_a_worker(raw_ctx: *const (), chunk_idx: usize) {
            unsafe {
                let c = &*(raw_ctx as *const PrefillACtx);
                let t_start = chunk_idx * c.t_chunk;
                if t_start >= c.p {
                    return;
                }
                let t_end = (t_start + c.t_chunk).min(c.p);
                let cfg = &*c.cfg;
                let layer = &*c.layer;
                let ll = if c.has_ll { Some(&*c.ll) } else { None };
                let sc = &mut *c.scratch_ptr.add(chunk_idx);
                let dm = cfg.d_model;
                let qd = cfg.q_dim();
                let kvd = cfg.kv_dim();
                let hd = cfg.head_dim;
                let half = hd / 2;
                let dm_blocks = dm.div_ceil(Q8_BLOCK_SIZE);

                let mut t = t_start;
                while t < t_end {
                    let b = (t_end - t).min(8);
                    for k in 0..b {
                        let h_row = std::slice::from_raw_parts(c.h_ptr.add((t + k) * dm), dm);
                        rms_norm_slice_into(h_row, &layer.attn_norm, cfg.rms_eps, &mut sc.xn[k]);
                        quantize_act_q8_with_bias(&sc.xn[k], dm_blocks, &mut sc.dm_q[k], &mut sc.dm_s[k], &mut sc.dm_b[k]);
                    }
                    ThoughtRealizerQ8Cpu::attn_linear_serial_batch_n(
                        &layer.q, ll.map(|x| &x.q), c.lscale, b, &sc.dm_q, &sc.dm_s, &sc.dm_b, &sc.xn, &mut sc.q_buf,
                    );
                    ThoughtRealizerQ8Cpu::attn_linear_serial_batch_n(
                        &layer.k, ll.map(|x| &x.k), c.lscale, b, &sc.dm_q, &sc.dm_s, &sc.dm_b, &sc.xn, &mut sc.k_buf,
                    );
                    ThoughtRealizerQ8Cpu::attn_linear_serial_batch_n(
                        &layer.v, ll.map(|x| &x.v), c.lscale, b, &sc.dm_q, &sc.dm_s, &sc.dm_b, &sc.xn, &mut sc.v_buf,
                    );
                    for k in 0..b {
                        let tt = t + k;
                        let roff = tt * half;
                        let cos_s = std::slice::from_raw_parts(c.rope_cos.add(roff), half);
                        let sin_s = std::slice::from_raw_parts(c.rope_sin.add(roff), half);
                        apply_rope_vec(&mut sc.q_buf[k], cos_s, sin_s, cfg.n_heads, hd);
                        apply_rope_vec(&mut sc.k_buf[k], cos_s, sin_s, cfg.n_kv_heads, hd);
                        std::slice::from_raw_parts_mut(c.q_ptr.add(tt * qd), qd).copy_from_slice(&sc.q_buf[k]);
                        std::slice::from_raw_parts_mut(c.k_ptr.add(tt * kvd), kvd).copy_from_slice(&sc.k_buf[k]);
                        std::slice::from_raw_parts_mut(c.v_ptr.add(tt * kvd), kvd).copy_from_slice(&sc.v_buf[k]);
                    }
                    t += b;
                }
            }
        }

        struct PrefillBCtx {
            cfg: *const ThoughtRealizerConfig,
            layer: *const Q8Layer,
            ll: *const Q8LoraLayer,
            has_ll: bool,
            lscale: f32,
            h_ptr: *mut f32,
            q_ptr: *const f32,
            k_ptr: *const f32,
            v_ptr: *const f32,
            scratch_ptr: *mut PrefillChunkScratch,
            p: usize,
            t_chunk: usize,
            group: usize,
            scale: f32,
        }
        unsafe impl Sync for PrefillBCtx {}
        #[allow(clippy::needless_range_loop)]
        fn prefill_b_worker(raw_ctx: *const (), chunk_idx: usize) {
            unsafe {
                let c = &*(raw_ctx as *const PrefillBCtx);
                let t_start = chunk_idx * c.t_chunk;
                if t_start >= c.p {
                    return;
                }
                let t_end = (t_start + c.t_chunk).min(c.p);
                let cfg = &*c.cfg;
                let layer = &*c.layer;
                let ll = if c.has_ll { Some(&*c.ll) } else { None };
                let sc = &mut *c.scratch_ptr.add(chunk_idx);
                let dm = cfg.d_model;
                let qd = cfg.q_dim();
                let kvd = cfg.kv_dim();
                let hd = cfg.head_dim;
                let dm_blocks = dm.div_ceil(Q8_BLOCK_SIZE);
                let qd_blocks = qd.div_ceil(Q8_BLOCK_SIZE);
                let dff_blocks = cfg.d_ff.div_ceil(Q8_BLOCK_SIZE);
                let k_all = std::slice::from_raw_parts(c.k_ptr, c.p * kvd);
                let v_all = std::slice::from_raw_parts(c.v_ptr, c.p * kvd);

                let mut t = t_start;
                while t < t_end {
                    let b = (t_end - t).min(8);
                    for k in 0..b {
                        let tt = t + k;
                        for qh in 0..cfg.n_heads {
                            let kvh = qh / c.group;
                            let q_slice = std::slice::from_raw_parts(c.q_ptr.add(tt * qd + qh * hd), hd);
                            let c_dst = &mut sc.ctx[k][qh * hd..(qh + 1) * hd];
                            attn_head_dispatch(q_slice, k_all, v_all, c.p, kvd, kvh * hd, hd, c.scale, &mut sc.scores, c_dst);
                        }
                        quantize_act_q8_with_bias(&sc.ctx[k], qd_blocks, &mut sc.qd_q[k], &mut sc.qd_s[k], &mut sc.qd_b[k]);
                    }
                    ThoughtRealizerQ8Cpu::attn_linear_serial_batch_n(
                        &layer.o, ll.map(|x| &x.o), c.lscale, b, &sc.qd_q, &sc.qd_s, &sc.qd_b, &sc.ctx, &mut sc.o_out,
                    );
                    for k in 0..b {
                        let h_row = std::slice::from_raw_parts_mut(c.h_ptr.add((t + k) * dm), dm);
                        for j in 0..dm {
                            h_row[j] += sc.o_out[k][j];
                        }
                        rms_norm_slice_into(h_row, &layer.ffn_norm, cfg.rms_eps, &mut sc.xn[k]);
                        quantize_act_q8_with_bias(&sc.xn[k], dm_blocks, &mut sc.dm_q[k], &mut sc.dm_s[k], &mut sc.dm_b[k]);
                    }
                    ThoughtRealizerQ8Cpu::attn_linear_serial_batch_n(
                        &layer.gate, ll.map(|x| &x.gate), c.lscale, b, &sc.dm_q, &sc.dm_s, &sc.dm_b, &sc.xn, &mut sc.g_out,
                    );
                    ThoughtRealizerQ8Cpu::attn_linear_serial_batch_n(
                        &layer.up, ll.map(|x| &x.up), c.lscale, b, &sc.dm_q, &sc.dm_s, &sc.dm_b, &sc.xn, &mut sc.u_out,
                    );
                    for k in 0..b {
                        swiglu_mul_dispatch(&mut sc.g_out[k], &sc.u_out[k]);
                        quantize_act_q8_with_bias(&sc.g_out[k], dff_blocks, &mut sc.dff_q[k], &mut sc.dff_s[k], &mut sc.dff_b[k]);
                    }
                    ThoughtRealizerQ8Cpu::attn_linear_serial_batch_n(
                        &layer.down, ll.map(|x| &x.down), c.lscale, b, &sc.dff_q, &sc.dff_s, &sc.dff_b, &sc.g_out, &mut sc.o_out,
                    );
                    for k in 0..b {
                        let h_row = std::slice::from_raw_parts_mut(c.h_ptr.add((t + k) * dm), dm);
                        for j in 0..dm {
                            h_row[j] += sc.o_out[k][j];
                        }
                    }
                    t += b;
                }
            }
        }

        for (li, layer) in self.layers.iter().enumerate() {
            let ll = lora.and_then(|lp| lp.layers.get(li));
            let ctx_a = PrefillACtx {
                cfg: cfg as *const ThoughtRealizerConfig,
                layer: layer as *const Q8Layer,
                ll: ll.map(|x| x as *const Q8LoraLayer).unwrap_or(std::ptr::null()),
                has_ll: ll.is_some(),
                lscale,
                h_ptr: h.as_ptr(),
                q_ptr: q_all.as_mut_ptr(),
                k_ptr: k_all.as_mut_ptr(),
                v_ptr: v_all.as_mut_ptr(),
                rope_cos: self.rope_cos.as_ptr(),
                rope_sin: self.rope_sin.as_ptr(),
                scratch_ptr: scratches.as_mut_ptr(),
                p,
                t_chunk,
            };
            pool.parallel_for(actual_chunks, (&ctx_a as *const PrefillACtx) as *const (), prefill_a_worker);
            let mut ck = Vec::with_capacity((p + 256) * kvd);
            ck.extend_from_slice(&k_all);
            cache_k.push(ck);
            let mut cv = Vec::with_capacity((p + 256) * kvd);
            cv.extend_from_slice(&v_all);
            cache_v.push(cv);

            let ctx_b = PrefillBCtx {
                cfg: cfg as *const ThoughtRealizerConfig,
                layer: layer as *const Q8Layer,
                ll: ll.map(|x| x as *const Q8LoraLayer).unwrap_or(std::ptr::null()),
                has_ll: ll.is_some(),
                lscale,
                h_ptr: h.as_mut_ptr(),
                q_ptr: q_all.as_ptr(),
                k_ptr: k_all.as_ptr(),
                v_ptr: v_all.as_ptr(),
                scratch_ptr: scratches.as_mut_ptr(),
                p,
                t_chunk,
                group,
                scale,
            };
            pool.parallel_for(actual_chunks, (&ctx_b as *const PrefillBCtx) as *const (), prefill_b_worker);
        }
        Q8KvCache {
            k: cache_k,
            v: cache_v,
            cached_len: p,
            scratch: Q8DecodeScratch {
                h: vec![0.0f32; dm],
                xn: vec![0.0f32; dm],
                q: vec![0.0f32; qd],
                k_new: vec![0.0f32; kvd],
                v_new: vec![0.0f32; kvd],
                ctx: vec![0.0f32; qd],
                o_out: vec![0.0f32; dm],
                g_out: vec![0.0f32; dff],
                u_out: vec![0.0f32; dff],
                dm_q: vec![[0i8; Q8_BLOCK_SIZE]; dm_blocks],
                dm_s: vec![1.0f32; dm_blocks],
                dm_b: vec![0.0f32; dm_blocks],
                qd_q: vec![[0i8; Q8_BLOCK_SIZE]; qd_blocks],
                qd_s: vec![1.0f32; qd_blocks],
                qd_b: vec![0.0f32; qd_blocks],
                dff_q: vec![[0i8; Q8_BLOCK_SIZE]; dff_blocks],
                dff_s: vec![1.0f32; dff_blocks],
                dff_b: vec![0.0f32; dff_blocks],
                scores: Vec::with_capacity(p + 256),
            },
        }
    }

    pub fn decode_step(
        &self,
        token: u16,
        pos: usize,
        cache: &mut Q8KvCache,
        lora: Option<&Q8LoraPack>,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let dm = cfg.d_model;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let dff = cfg.d_ff;
        let hd = cfg.head_dim;
        let half = hd / 2;
        let group = cfg.n_heads / cfg.n_kv_heads;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let roff = pos * half;
        let dm_blocks = dm.div_ceil(Q8_BLOCK_SIZE);
        let qd_blocks = qd.div_ceil(Q8_BLOCK_SIZE);
        let dff_blocks = dff.div_ceil(Q8_BLOCK_SIZE);
        let total_len = cache.cached_len + 1;
        let lscale = lora.map(|lp| lp.scale).unwrap_or(0.0);

        let sc = &mut cache.scratch;
        if sc.h.len() != dm {
            sc.h.resize(dm, 0.0);
            sc.xn.resize(dm, 0.0);
            sc.q.resize(qd, 0.0);
            sc.k_new.resize(kvd, 0.0);
            sc.v_new.resize(kvd, 0.0);
            sc.ctx.resize(qd, 0.0);
            sc.o_out.resize(dm, 0.0);
            sc.g_out.resize(dff, 0.0);
            sc.u_out.resize(dff, 0.0);
            sc.dm_q.resize(dm_blocks, [0i8; Q8_BLOCK_SIZE]);
            sc.dm_s.resize(dm_blocks, 1.0);
            sc.dm_b.resize(dm_blocks, 0.0);
            sc.qd_q.resize(qd_blocks, [0i8; Q8_BLOCK_SIZE]);
            sc.qd_s.resize(qd_blocks, 1.0);
            sc.qd_b.resize(qd_blocks, 0.0);
            sc.dff_q.resize(dff_blocks, [0i8; Q8_BLOCK_SIZE]);
            sc.dff_s.resize(dff_blocks, 1.0);
            sc.dff_b.resize(dff_blocks, 0.0);
        }
        sc.scores.resize(total_len, 0.0);
        self.token_embed.row_dequant_into(token as usize, &mut sc.h);

        for (li, layer) in self.layers.iter().enumerate() {
            let ll = lora.and_then(|lp| lp.layers.get(li));
            rms_norm_slice_into(&sc.h, &layer.attn_norm, cfg.rms_eps, &mut sc.xn);
            quantize_act_q8_with_bias(&sc.xn, dm_blocks, &mut sc.dm_q, &mut sc.dm_s, &mut sc.dm_b);
            Q8Matrix::matvec_triple_with_q8_act(
                &layer.q,
                &mut sc.q,
                &layer.k,
                &mut sc.k_new,
                &layer.v,
                &mut sc.v_new,
                &sc.dm_q,
                &sc.dm_s,
                &sc.dm_b,
            );
            if let Some(l) = ll {
                l.q.add_delta(&sc.xn, lscale, &mut sc.q);
                l.k.add_delta(&sc.xn, lscale, &mut sc.k_new);
                l.v.add_delta(&sc.xn, lscale, &mut sc.v_new);
            }

            apply_rope_vec(
                &mut sc.q,
                &self.rope_cos[roff..roff + half],
                &self.rope_sin[roff..roff + half],
                cfg.n_heads,
                hd,
            );
            apply_rope_vec(
                &mut sc.k_new,
                &self.rope_cos[roff..roff + half],
                &self.rope_sin[roff..roff + half],
                cfg.n_kv_heads,
                hd,
            );
            cache.k[li].extend_from_slice(&sc.k_new);
            cache.v[li].extend_from_slice(&sc.v_new);
            let k_all = &cache.k[li];
            let v_all = &cache.v[li];

            if cfg.n_heads >= 4 && total_len >= 16 {
                struct DecAttnCtx {
                    q_ptr: *const f32,
                    k_ptr: *const f32,
                    v_ptr: *const f32,
                    ctx_ptr: *mut f32,
                    total_len: usize,
                    kvd: usize,
                    hd: usize,
                    group: usize,
                    scale: f32,
                }
                unsafe impl Sync for DecAttnCtx {}
                let actx = DecAttnCtx {
                    q_ptr: sc.q.as_ptr(),
                    k_ptr: k_all.as_ptr(),
                    v_ptr: v_all.as_ptr(),
                    ctx_ptr: sc.ctx.as_mut_ptr(),
                    total_len,
                    kvd,
                    hd,
                    group,
                    scale,
                };
                fn dec_attn_worker(raw_ctx: *const (), qh: usize) {
                    unsafe {
                        let c = &*(raw_ctx as *const DecAttnCtx);
                        let kvh = qh / c.group;
                        let q_slice = std::slice::from_raw_parts(c.q_ptr.add(qh * c.hd), c.hd);
                        let k_all = std::slice::from_raw_parts(c.k_ptr, c.total_len * c.kvd);
                        let v_all = std::slice::from_raw_parts(c.v_ptr, c.total_len * c.kvd);
                        let c_dst = std::slice::from_raw_parts_mut(c.ctx_ptr.add(qh * c.hd), c.hd);
                        if c.total_len <= 512 {
                            let mut stack_scores = [0.0f32; 512];
                            attn_head_dispatch(
                                q_slice, k_all, v_all, c.total_len, c.kvd, kvh * c.hd, c.hd,
                                c.scale, &mut stack_scores[..c.total_len], c_dst,
                            );
                        } else {
                            let mut heap_scores = vec![0.0f32; c.total_len];
                            attn_head_dispatch(
                                q_slice, k_all, v_all, c.total_len, c.kvd, kvh * c.hd, c.hd,
                                c.scale, &mut heap_scores, c_dst,
                            );
                        }
                    }
                }
                q8_worker_pool().parallel_for(cfg.n_heads, (&actx as *const DecAttnCtx) as *const (), dec_attn_worker);
            } else {
                for qh in 0..cfg.n_heads {
                    let kvh = qh / group;
                    let q_slice = &sc.q[qh * hd..(qh + 1) * hd];
                    let c_dst = &mut sc.ctx[qh * hd..(qh + 1) * hd];
                    attn_head_dispatch(
                        q_slice, k_all, v_all, total_len, kvd, kvh * hd, hd, scale, &mut sc.scores, c_dst,
                    );
                }
            }

            quantize_act_q8_with_bias(&sc.ctx, qd_blocks, &mut sc.qd_q, &mut sc.qd_s, &mut sc.qd_b);
            Self::attn_linear_q8(&layer.o, ll.map(|x| &x.o), lscale, &sc.qd_q, &sc.qd_s, &sc.qd_b, &sc.ctx, &mut sc.o_out);
            for j in 0..dm {
                sc.h[j] += sc.o_out[j];
            }

            rms_norm_slice_into(&sc.h, &layer.ffn_norm, cfg.rms_eps, &mut sc.xn);
            quantize_act_q8_with_bias(&sc.xn, dm_blocks, &mut sc.dm_q, &mut sc.dm_s, &mut sc.dm_b);
            Q8Matrix::matvec_pair_with_q8_act(
                &layer.gate,
                &mut sc.g_out,
                &layer.up,
                &mut sc.u_out,
                &sc.dm_q,
                &sc.dm_s,
                &sc.dm_b,
            );
            if let Some(l) = ll {
                l.gate.add_delta(&sc.xn, lscale, &mut sc.g_out);
                l.up.add_delta(&sc.xn, lscale, &mut sc.u_out);
            }
            swiglu_mul_dispatch(&mut sc.g_out, &sc.u_out);
            quantize_act_q8_with_bias(&sc.g_out, dff_blocks, &mut sc.dff_q, &mut sc.dff_s, &mut sc.dff_b);
            Self::attn_linear_q8(&layer.down, ll.map(|x| &x.down), lscale, &sc.dff_q, &sc.dff_s, &sc.dff_b, &sc.g_out, &mut sc.o_out);
            for j in 0..dm {
                sc.h[j] += sc.o_out[j];
            }
        }
        cache.cached_len = total_len;
        rms_norm_slice_into(&sc.h, &self.final_norm, cfg.rms_eps, &mut sc.xn);
        quantize_act_q8_with_bias(&sc.xn, dm_blocks, &mut sc.dm_q, &mut sc.dm_s, &mut sc.dm_b);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        self.token_embed.matvec_with_q8_act(&sc.dm_q, &sc.dm_s, &sc.dm_b, &mut logits);
        logits
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (`M126-1` Gates)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> ThoughtRealizerConfig {
        ThoughtRealizerConfig {
            vocab_size: 384,
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            d_ff: 128,
            max_seq_len: 2_048,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
        }
    }

    #[test]
    fn m126_1_exact_parameter_counts_and_lora_sizes() {
        let pilot = ThoughtRealizerConfig::for_profile(ThoughtRealizerProfile::Pilot65M);
        pilot.validate().unwrap();
        assert_eq!(pilot.expected_params(), 58_737_152);

        let primary = ThoughtRealizerConfig::for_profile(ThoughtRealizerProfile::Primary136M);
        primary.validate().unwrap();
        assert_eq!(primary.expected_params(), 136_474_368);

        let lora16 = RealizerLoraConfig::for_model(&primary, 16, 32.0);
        assert_eq!(lora16.expected_params(), 4_128_768);
        let lora8 = RealizerLoraConfig::for_model(&primary, 8, 16.0);
        assert_eq!(lora8.expected_params(), 2_064_384);

        let device = Device::flex();
        let tiny = tiny_cfg();
        let model = ThoughtRealizerPrefixLM::new(&tiny, &device);
        assert_eq!(model.num_params(), tiny.expected_params());

        let t_lora_cfg = RealizerLoraConfig::for_model(&tiny, 8, 16.0);
        let t_lora = RealizerLoraPack::new(&t_lora_cfg, &device);
        assert_eq!(t_lora.num_params(), t_lora_cfg.expected_params());
    }

    #[test]
    fn m126_1_polyglot_bpe_zero_unk_and_operator_merges() {
        let corpus = [
            "fn foo::bar(x: i32) -> Result<bool, Error> { if a !== b && c => d {        x } }",
            "    return a == b || c <= d && e >= f;",
            "Não, quartzo não é metal. A árvore está aqui.",
            "Sí, el árbol es grande. Nein, Kupfer ist nicht Holz.",
            "Привет мир! 你好世界! مرحبا بالعالم! 🚀",
        ];
        let tok = RealizerBpeTokenizer::train_from_texts(&corpus, 512);
        for s in corpus {
            let ids = tok.encode(s);
            assert!(!ids.is_empty());
            assert_eq!(tok.decode(&ids), s, "roundtrip failed for {s}");
        }
        let (pair_ids, p_len) = tok.encode_pair("(thought :v 1 :act assert)", "Hello world.");
        assert_eq!(pair_ids[0], REALIZER_BOS_ID);
        assert_eq!(pair_ids[1], REALIZER_IR_OPEN_ID);
        assert_eq!(pair_ids[p_len - 1], REALIZER_IR_CLOSE_ID);
        assert_eq!(pair_ids[p_len], REALIZER_OUT_ID);
        assert_eq!(*pair_ids.last().unwrap(), REALIZER_EOS_ID);

        // Space-decoupled invariant: identical word sub-token IDs inside `<ir>` quotes and `<out>` prose.
        let needle = tok.encode("quartzo");
        assert!(
            tok.encode("\"quartzo\"")
                .windows(needle.len())
                .any(|w| w == needle),
            "expected identical sub-token IDs inside quotes"
        );
        assert!(
            tok.encode("Não, quartzo não é metal.")
                .windows(needle.len())
                .any(|w| w == needle),
            "expected identical sub-token IDs after space"
        );

        // Verify JSON save/load roundtrip.
        let tmp = std::env::temp_dir().join("m126_1_test_bpe.json");
        tok.save_json(&tmp).unwrap();
        let loaded = RealizerBpeTokenizer::load_json(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(loaded.vocab_size(), tok.vocab_size());
        assert_eq!(loaded.encode(corpus[0]), tok.encode(corpus[0]));
    }

    #[test]
    fn m126_1_kv_cache_parity_and_seq_2048_support() {
        let device = Device::flex();
        device.seed(42);
        let cfg = tiny_cfg();
        let model = ThoughtRealizerPrefixLM::new(&cfg, &device);

        // Short sequence exact parity check.
        let seq: Vec<i32> = (0..24).map(|i| 16 + (i * 7) % 100).collect();
        let prefix_len = 14usize;
        let full_t = Tensor::<2, Int>::from_data(TensorData::new(seq.clone(), [1, seq.len()]), &device);
        let full_logits = model
            .forward_logits(full_t, &[prefix_len], None, None)
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();

        let p_t = Tensor::<2, Int>::from_data(
            TensorData::new(seq[..prefix_len].to_vec(), [1, prefix_len]),
            &device,
        );
        let mut cache = model.prefill_prefix(p_t.clone(), None);
        let mut max_abs = 0.0f32;
        for (q, &tok) in seq.iter().enumerate().skip(prefix_len) {
            let tok_t = Tensor::<2, Int>::from_data(TensorData::new(vec![tok], [1, 1]), &device);
            let step_logits = model
                .decode_step(tok_t, q, &mut cache, None)
                .try_into_data()
                .unwrap()
                .try_to_vec::<f32>()
                .unwrap();
            let off = q * cfg.vocab_size;
            for v in 0..cfg.vocab_size {
                let d = (step_logits[v] - full_logits[off + v]).abs();
                if d > max_abs {
                    max_abs = d;
                }
            }
        }
        assert!(max_abs < 1e-4, "KV-cache parity max_abs={max_abs} >= 1e-4");

        // Verify 2,048-token RoPE position decode works cleanly.
        let tok_2047 = Tensor::<2, Int>::from_data(TensorData::new(vec![20], [1, 1]), &device);
        let out_2047 = model.decode_step(tok_2047, 2047, &mut cache, None);
        assert_eq!(out_2047.dims(), [1, 1, cfg.vocab_size]);

        // Verify precomputed GPU RoPE cache matches on-the-fly RoPE (< 1e-6).
        let rope = model.build_rope_cache(FloatDType::F32, &device);
        let mut c_unc = model.prefill_prefix(p_t.clone(), None);
        let mut c_cac = model.prefill_prefix_cached(p_t, &rope, None);
        let mut max_rope_diff = 0.0f32;
        for (q, &tok) in seq.iter().enumerate().skip(prefix_len) {
            let t = Tensor::<2, Int>::from_data(TensorData::new(vec![tok], [1, 1]), &device);
            let a = model
                .decode_step(t.clone(), q, &mut c_unc, None)
                .try_into_data()
                .unwrap()
                .try_to_vec::<f32>()
                .unwrap();
            let b = model
                .decode_step_cached(t, q, &mut c_cac, &rope, None)
                .try_into_data()
                .unwrap()
                .try_to_vec::<f32>()
                .unwrap();
            for (x, y) in a.iter().zip(b.iter()) {
                let d = (x - y).abs();
                if d > max_rope_diff {
                    max_rope_diff = d;
                }
            }
        }
        assert!(max_rope_diff < 1e-6, "cached RoPE diff={max_rope_diff}");
    }

    #[test]
    fn m126_1_lora_attach_detach_bit_identical_trunk_and_q8_cosine() {
        let device = Device::flex();
        device.seed(7);
        let cfg = tiny_cfg();
        let model = ThoughtRealizerPrefixLM::new(&cfg, &device);
        let lora_cfg = RealizerLoraConfig::for_model(&cfg, 8, 16.0);
        let lora = RealizerLoraPack::new(&lora_cfg, &device);

        let seq: Vec<i32> = vec![1, 3, 20, 21, 22, 4, 5, 30, 31, 32];
        let p_len = 6usize;
        let tok_t = Tensor::<2, Int>::from_data(TensorData::new(seq.clone(), [1, seq.len()]), &device);

        let base1 = model
            .forward_logits(tok_t.clone(), &[p_len], None, None)
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        // Zero-init B => LoRA adds exact 0.0 delta.
        let with_zero_lora = model
            .forward_logits(tok_t.clone(), &[p_len], None, Some(&lora))
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let base2 = model
            .forward_logits(tok_t, &[p_len], None, None)
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(base1, base2, "trunk logits must stay bit-identical");
        let max_zero_diff = base1
            .iter()
            .zip(with_zero_lora.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_zero_diff < 1e-6, "zero-init LoRA diff={max_zero_diff}");

        // Q8_0 CPU fallback cosine >= 0.995
        let q8 = ThoughtRealizerQ8Cpu::from_burn_model(&model).unwrap();
        let p_u16: Vec<u16> = seq[..p_len].iter().map(|&x| x as u16).collect();
        let mut q8_cache = q8.prefill_prefix(&p_u16, None);
        let q8_logits = q8.decode_step(seq[p_len] as u16, p_len, &mut q8_cache, None);
        let ref_slice = &base1[p_len * cfg.vocab_size..(p_len + 1) * cfg.vocab_size];
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (a, b) in ref_slice.iter().zip(q8_logits.iter()) {
            let af = *a as f64;
            let bf = *b as f64;
            dot += af * bf;
            na += af * af;
            nb += bf * bf;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(cos >= 0.995, "Q8_0 cosine {cos} < 0.995");
    }

    #[test]
    fn m126_1_canonical_fp32_and_bpk_roundtrip() {
        let device = Device::flex();
        device.seed(123);
        let cfg = tiny_cfg();
        let model = ThoughtRealizerPrefixLM::new(&cfg, &device);
        let tok_t = Tensor::<2, Int>::from_data(TensorData::new(vec![1, 3, 20, 4, 5, 25], [1, 6]), &device);
        let orig = model
            .forward_logits(tok_t.clone(), &[4], None, None)
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();

        let fp32_path = std::env::temp_dir().join("m126_1_canon.nrfp32");
        let bpk_path = std::env::temp_dir().join("m126_1_ckpt.bpk");
        model.export_canonical_fp32(&fp32_path).unwrap();
        model.save_checkpoint(&bpk_path).unwrap();

        let from_fp32 = ThoughtRealizerPrefixLM::new(&cfg, &device)
            .import_canonical_fp32(&fp32_path, &device)
            .unwrap();
        let from_bpk = ThoughtRealizerPrefixLM::new(&cfg, &device)
            .load_checkpoint(&bpk_path)
            .unwrap();
        let _ = fs::remove_file(&fp32_path);
        let _ = fs::remove_file(&bpk_path);

        let a = from_fp32
            .forward_logits(tok_t.clone(), &[4], None, None)
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let b = from_bpk
            .forward_logits(tok_t, &[4], None, None)
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let max_fp32 = orig.iter().zip(a.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let max_bpk = orig.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_fp32 < 1e-6, "canonical FP32 roundtrip diff={max_fp32}");
        assert!(max_bpk < 1e-6, "bpk roundtrip diff={max_bpk}");
    }

    #[test]
    fn m126_1_avx2_q8_dot_matches_scalar_exact() {
        let n_blocks = 25usize; // Odd block count exercises the 256-bit VNNI tail too.
        let mut w = vec![[0i8; Q8_BLOCK_SIZE]; n_blocks];
        let mut x = vec![[0i8; Q8_BLOCK_SIZE]; n_blocks];
        let mut ws = vec![0.0f32; n_blocks];
        let mut xs = vec![0.0f32; n_blocks];
        let mut xb = vec![0.0f32; n_blocks];
        let mut state = 0x1234_5678_9abc_def0u64;
        for b in 0..n_blocks {
            ws[b] = 0.001 * ((b % 11) as f32 + 1.0);
            xs[b] = 0.002 * ((b % 7) as f32 + 1.0);
            let mut isum = 0i32;
            for k in 0..Q8_BLOCK_SIZE {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                w[b][k] = (((state >> 32) % 255) as i32 - 127) as i8;
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let q = (((state >> 32) % 255) as i32 - 127) as i8;
                x[b][k] = q;
                isum += q as i32;
            }
            xb[b] = (128.0f32 * isum as f32) * xs[b];
        }
        // Boundary stress: -127 * -127 and -127 * +127 across entire block.
        w[0] = [-127; Q8_BLOCK_SIZE];
        x[0] = [-127; Q8_BLOCK_SIZE];
        xb[0] = (128.0f32 * (-127 * Q8_BLOCK_SIZE as i32) as f32) * xs[0];
        w[1] = [-127; Q8_BLOCK_SIZE];
        x[1] = [127; Q8_BLOCK_SIZE];
        xb[1] = (128.0f32 * (127 * Q8_BLOCK_SIZE as i32) as f32) * xs[1];
        let ref_v = dot_q8_row_blocks_scalar(&w, &ws, &x, &xs);
        let mut fast_out = [0.0f32; 1];
        matvec_range_q8_dispatch(&w, &ws, n_blocks, 0, 1, &x, &xs, &xb, &mut fast_out, has_avx2());
        let diff = (ref_v - fast_out[0]).abs();
        assert!(diff < 1e-4, "AVX Q8 dot mismatch: ref={ref_v} fast={} diff={diff}", fast_out[0]);

        // Verify hoisted 4-row unrolled range kernel across odd row count (7) & odd block count (25).
        let out_dim = 7usize;
        let mut w_mat = vec![[0i8; Q8_BLOCK_SIZE]; out_dim * n_blocks];
        let mut s_mat = vec![0.0f32; out_dim * n_blocks];
        for r in 0..out_dim {
            for b in 0..n_blocks {
                s_mat[r * n_blocks + b] = 0.001 * (((r + b) % 11) as f32 + 1.0);
                for dst in w_mat[r * n_blocks + b].iter_mut().take(Q8_BLOCK_SIZE) {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *dst = (((state >> 32) % 255) as i32 - 127) as i8;
                }
            }
        }
        let mut out_range = vec![0.0f32; out_dim];
        matvec_range_q8_dispatch(
            &w_mat,
            &s_mat,
            n_blocks,
            0,
            out_dim,
            &x,
            &xs,
            &xb,
            &mut out_range,
            has_avx2(),
        );
        for (r, &got) in out_range.iter().enumerate() {
            let base = r * n_blocks;
            let ref_r = dot_q8_row_blocks_scalar(&w_mat[base..base + n_blocks], &s_mat[base..base + n_blocks], &x, &xs);
            let d = (ref_r - got).abs();
            assert!(d < 1e-4, "matvec_range_q8 mismatch r={r}: ref={ref_r} got={got} diff={d}");
        }
    }

    #[test]
    fn m126_1_attn_head_avx512_matches_scalar() {
        let hd = 64usize;
        let kvd = 256usize;
        let total_len = 97usize;
        let kvh_off = 64usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut state = 0xdead_beef_1234_5678u64;
        let mut next_f = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.0
        };
        let q: Vec<f32> = (0..hd).map(|_| next_f()).collect();
        let k: Vec<f32> = (0..total_len * kvd).map(|_| next_f()).collect();
        let v: Vec<f32> = (0..total_len * kvd).map(|_| next_f()).collect();
        let mut scores_ref = vec![0.0f32; total_len];
        let mut scores_fast = vec![0.0f32; total_len];
        let mut out_ref = vec![0.0f32; hd];
        let mut out_fast = vec![0.0f32; hd];
        attn_head_scalar(&q, &k, &v, total_len, kvd, kvh_off, hd, scale, &mut scores_ref, &mut out_ref);
        attn_head_dispatch(&q, &k, &v, total_len, kvd, kvh_off, hd, scale, &mut scores_fast, &mut out_fast);
        let max_d = out_ref
            .iter()
            .zip(out_fast.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 1e-5, "attn_head_dispatch max_diff={max_d}");
    }

    #[test]
    fn m126_1_fast_exp_and_matmat_parity() {
        for i in 0..=500 {
            let x = -0.1 * i as f32;
            let exact = x.exp();
            let approx = fast_exp_neg(x);
            let rel = if exact > 1e-30 { (approx - exact).abs() / exact } else { (approx - exact).abs() };
            assert!(rel < 1e-5, "fast_exp_neg({x}) exact={exact} approx={approx} rel={rel}");
        }
        let qx: Vec<f32> = (0..96).map(|i| ((i * 37 % 200) as f32 - 100.0) * 0.03).collect();
        let mut oq = vec![[0i8; Q8_BLOCK_SIZE]; 3];
        let mut os = vec![0.0f32; 3];
        let mut ob = vec![0.0f32; 3];
        quantize_act_q8_with_bias(&qx, 3, &mut oq, &mut os, &mut ob);
        for br in 0..3 {
            let sl = &qx[br * 32..(br + 1) * 32];
            let amax = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let sc_ref = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            assert!((os[br] - sc_ref).abs() < 1e-6, "quant scale mismatch br={br}");
            let isum: i32 = oq[br].iter().map(|&v| v as i32).sum();
            let b_ref = (128.0f32 * isum as f32) * os[br];
            assert!((ob[br] - b_ref).abs() < 1e-4, "quant bias mismatch br={br}");
            for j in 0..32 {
                let q_ref = (sl[j] * (127.0 / amax)).round().clamp(-127.0, 127.0) as i8;
                assert!((oq[br][j] as i32 - q_ref as i32).abs() <= 1, "quant q mismatch br={br} j={j}");
            }
        }
        let mut sg: Vec<f32> = (0..64).map(|i| -20.0 + i as f32 * (40.0 / 63.0)).collect();
        let su: Vec<f32> = (0..64).map(|i| 0.5 * ((i % 7) as f32 - 3.0)).collect();
        let sref: Vec<f32> = sg.iter().zip(&su).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
        swiglu_mul_dispatch(&mut sg, &su);
        for (i, (&got, &exp)) in sg.iter().zip(&sref).enumerate() {
            assert!((got - exp).abs() < 1e-4, "swiglu mismatch i={i}: got={got} exp={exp}");
        }
        let out_dim = 16usize;
        let in_dim = 64usize;
        let p = 7usize;
        let mut state = 0x1357_9bdf_2468_ace0u64;
        let mut next_f = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.0
        };
        let w: Vec<f32> = (0..out_dim * in_dim).map(|_| next_f()).collect();
        let mat = Q8Matrix::quantize_row_major(&w, out_dim, in_dim);
        let bpr = mat.blocks_per_row;
        let xs_raw: Vec<f32> = (0..p * in_dim).map(|_| next_f()).collect();
        let mut xq = vec![[0i8; Q8_BLOCK_SIZE]; p * bpr];
        let mut xs = vec![1.0f32; p * bpr];
        let mut xb = vec![0.0f32; p * bpr];
        for t in 0..p {
            quantize_act_q8_with_bias(
                &xs_raw[t * in_dim..(t + 1) * in_dim],
                bpr,
                &mut xq[t * bpr..(t + 1) * bpr],
                &mut xs[t * bpr..(t + 1) * bpr],
                &mut xb[t * bpr..(t + 1) * bpr],
            );
        }
        let mut out_ref = vec![0.0f32; out_dim];
        for &count in &[5usize, 8usize] {
            let xq_v: Vec<Vec<[i8; Q8_BLOCK_SIZE]>> = (0..count).map(|t| xq[(t % p) * bpr..((t % p) + 1) * bpr].to_vec()).collect();
            let xs_v: Vec<Vec<f32>> = (0..count).map(|t| xs[(t % p) * bpr..((t % p) + 1) * bpr].to_vec()).collect();
            let xb_v: Vec<Vec<f32>> = (0..count).map(|t| xb[(t % p) * bpr..((t % p) + 1) * bpr].to_vec()).collect();
            let mut out_v: Vec<Vec<f32>> = (0..count).map(|_| vec![0.0f32; out_dim]).collect();
            mat.matvec_serial_batch_n(count, &xq_v, &xs_v, &xb_v, &mut out_v);
            for t in 0..count {
                mat.matvec_serial_with_q8_act(&xq_v[t], &xs_v[t], &xb_v[t], &mut out_ref);
                for r in 0..out_dim {
                    let d = (out_v[t][r] - out_ref[r]).abs();
                    assert!(d < 1e-4, "batch_n({count}) mismatch t={t} r={r}: got={} ref={} d={d}", out_v[t][r], out_ref[r]);
                }
            }
        }
    }

    #[test]
    fn m138_encode_ctx_and_ir_prefix_compat_and_bounds() {
        let tok = RealizerBpeTokenizer::byte_only(384);
        let ir = "(thought :v 1 :act emit-code-edit :lang en)";
        let plain = tok.encode_ir_prefix(ir);
        assert_eq!(tok.encode_ctx_and_ir_prefix(None, ir), plain);
        assert_eq!(tok.encode_ctx_and_ir_prefix(Some("   "), ir), plain);

        let with_ctx = tok.encode_ctx_and_ir_prefix(Some("lang=en mood=calm"), ir);
        assert_eq!(with_ctx[0], REALIZER_BOS_ID);
        assert_eq!(with_ctx[1], REALIZER_CTX_OPEN_ID);
        let close_pos = with_ctx
            .iter()
            .position(|&id| id == REALIZER_CTX_CLOSE_ID)
            .expect("ctx close token");
        assert_eq!(with_ctx[close_pos + 1], REALIZER_IR_OPEN_ID);
        assert_eq!(*with_ctx.last().expect("ir close"), REALIZER_IR_CLOSE_ID);

        let (pair, prefix_len) = tok.encode_ctx_pair(Some("lang=en"), ir, "Hello there.");
        assert_eq!(prefix_len, tok.encode_ctx_and_ir_prefix(Some("lang=en"), ir).len());
        assert_eq!(pair[prefix_len], REALIZER_OUT_ID);
        assert_eq!(*pair.last().expect("eos"), REALIZER_EOS_ID);
    }

    fn make_pair_from_ab(
        a_canon: &[f32], // [r, d_in]
        b_canon: &[f32], // [d_out, r]
        d_in: usize,
        d_out: usize,
        r: usize,
        device: &Device,
    ) -> LoraLinearPair {
        let mut a_burn = vec![0.0f32; d_in * r];
        for i in 0..d_in {
            for k in 0..r {
                a_burn[i * r + k] = a_canon[k * d_in + i];
            }
        }
        let mut b_burn = vec![0.0f32; r * d_out];
        for o in 0..d_out {
            for k in 0..r {
                b_burn[k * d_out + o] = b_canon[o * r + k];
            }
        }
        let mut lp = zero_lora_pair(d_in, d_out, r, device);
        lp.a.weight = Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(a_burn, [d_in, r]),
            device,
        ));
        lp.b.weight = Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(b_burn, [r, d_out]),
            device,
        ));
        lp
    }

    fn make_tiny_pack(rank: usize, alpha: f32, seed: u64, device: &Device) -> RealizerLoraPack {
        let cfg = ThoughtRealizerConfig {
            vocab_size: 64,
            d_model: 16,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            d_ff: 24,
            max_seq_len: 32,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
        };
        let lcfg = RealizerLoraConfig::for_model(&cfg, rank, alpha);
        let mut state = seed;
        let mut next_f = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.4
        };
        let mut make_rand_pair = |d_in: usize, d_out: usize| {
            let a: Vec<f32> = (0..rank * d_in).map(|_| next_f()).collect();
            let b: Vec<f32> = (0..d_out * rank).map(|_| next_f()).collect();
            make_pair_from_ab(&a, &b, d_in, d_out, rank, device)
        };
        let layer = RealizerLoraLayer {
            q: make_rand_pair(cfg.d_model, cfg.q_dim()),
            k: make_rand_pair(cfg.d_model, cfg.kv_dim()),
            v: make_rand_pair(cfg.d_model, cfg.kv_dim()),
            o: make_rand_pair(cfg.q_dim(), cfg.d_model),
            gate: make_rand_pair(cfg.d_model, cfg.d_ff),
            up: make_rand_pair(cfg.d_model, cfg.d_ff),
            down: make_rand_pair(cfg.d_ff, cfg.d_model),
        };
        RealizerLoraPack {
            layers: vec![layer],
            scale: lcfg.scale(),
        }
    }

    fn max_abs_diff_slice(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn m143_2_knots_ties_single_and_identical_pack_identity() {
        let device = Device::flex();
        let pack = make_tiny_pack(4, 8.0, 0x1111_2222_3333_4444, &device);
        let cfg = KnotsMergeConfig {
            target_rank: 4,
            target_alpha: 8.0,
            trim_density: 1.0,
        };
        let (m1, rep1) = RealizerLoraPack::merge_knots_ties(&[(&pack, 1.0)], &cfg, &device)
            .expect("single merge");
        assert!(rep1.max_recon_rel_err < 1e-6);
        assert!(rep1.min_guardrail_retention > 0.999999);

        let (m2, rep2) =
            RealizerLoraPack::merge_knots_ties(&[(&pack, 1.0), (&pack, 2.0)], &cfg, &device)
                .expect("identical merge");
        assert!(rep2.max_recon_rel_err < 1e-6);
        assert!(rep2.min_guardrail_retention > 0.999999);

        let x_vec: Vec<f32> = (0..16).map(|i| ((i as f32) - 7.5) * 0.1).collect();
        let x = Tensor::<3>::from_data(TensorData::new(x_vec.clone(), [1, 1, 16]), &device);
        let ref_y = pack.layers[0].q.delta(x.clone(), pack.scale).to_data().try_to_vec::<f32>().unwrap();
        let y1 = m1.layers[0].q.delta(x.clone(), m1.scale).to_data().try_to_vec::<f32>().unwrap();
        let y2 = m2.layers[0].q.delta(x, m2.scale).to_data().try_to_vec::<f32>().unwrap();
        assert!(max_abs_diff_slice(&ref_y, &y1) < 1e-4, "single diff={}", max_abs_diff_slice(&ref_y, &y1));
        assert!(max_abs_diff_slice(&ref_y, &y2) < 1e-4, "ident diff={}", max_abs_diff_slice(&ref_y, &y2));

        let q8 = Q8LoraPack::from_burn(&m2).expect("q8 from burn");
        let mut q8_out = vec![0.0f32; 16];
        q8.layers[0].q.add_delta(&x_vec, q8.scale, &mut q8_out);
        assert!(max_abs_diff_slice(&ref_y, &q8_out) < 1e-4, "q8 diff={}", max_abs_diff_slice(&ref_y, &q8_out));
    }

    #[test]
    fn m143_2_knots_ties_orthogonal_subspaces_preserves_small_norm_guardrail() {
        let device = Device::flex();
        let d_in = 16usize;
        let d_out = 16usize;
        let r = 4usize;
        // Pack 1 (prose): outputs rows 0..4, large norm (~1.0).
        let mut a1 = vec![0.0f32; r * d_in];
        let mut b1 = vec![0.0f32; d_out * r];
        for k in 0..r {
            a1[k * d_in + k] = 1.0;
            b1[k * r + k] = 1.0;
        }
        // Pack 2 (guardrail): outputs rows 8..12, small norm (~0.05).
        let mut a2 = vec![0.0f32; r * d_in];
        let mut b2 = vec![0.0f32; d_out * r];
        for k in 0..r {
            a2[k * d_in + (8 + k)] = 0.05;
            b2[(8 + k) * r + k] = 1.0;
        }
        let p1 = make_pair_from_ab(&a1, &b1, d_in, d_out, r, &device);
        let p2 = make_pair_from_ab(&a2, &b2, d_in, d_out, r, &device);

        let (merged, recon, ret) =
            knots_ties_merge_pair(&[(&p1, 1.0, 1.0), (&p2, 1.0, 1.0)], 8, 2.0, 1.0, &device)
                .expect("orthogonal merge");
        assert!(recon < 1e-6, "recon={recon}");
        assert!(ret > 0.999, "guardrail retention={ret}");

        let x_vec: Vec<f32> = (0..d_in).map(|i| 0.1 * (i as f32 + 1.0)).collect();
        let x = Tensor::<3>::from_data(TensorData::new(x_vec.clone(), [1, 1, d_in]), &device);
        let y1 = p1.delta(x.clone(), 1.0).to_data().try_to_vec::<f32>().unwrap();
        let y2 = p2.delta(x.clone(), 1.0).to_data().try_to_vec::<f32>().unwrap();
        let ref_sum: Vec<f32> = y1.iter().zip(&y2).map(|(a, b)| a + b).collect();
        let ym = merged.delta(x, 2.0).to_data().try_to_vec::<f32>().unwrap();
        assert!(max_abs_diff_slice(&ref_sum, &ym) < 1e-4, "ortho sum diff={}", max_abs_diff_slice(&ref_sum, &ym));

        let q8_lin = Q8LoraLinear::from_burn(&merged).expect("q8 lin");
        let mut q8_out = vec![0.0f32; d_out];
        q8_lin.add_delta(&x_vec, 2.0, &mut q8_out);
        assert!(max_abs_diff_slice(&ref_sum, &q8_out) < 1e-4, "q8 ortho diff={}", max_abs_diff_slice(&ref_sum, &q8_out));
    }

    #[test]
    fn m143_2_knots_ties_rank_compression_and_ties_trim_finite_parity() {
        let device = Device::flex();
        let p1 = make_tiny_pack(8, 16.0, 0xAAAA_BBBB_CCCC_DDDD, &device);
        let p2 = make_tiny_pack(8, 16.0, 0x5555_6666_7777_8888, &device);
        let cfg = KnotsMergeConfig {
            target_rank: 8,
            target_alpha: 16.0,
            trim_density: 0.5,
        };
        let (merged, rep) =
            RealizerLoraPack::merge_knots_ties(&[(&p1, 1.0), (&p2, 1.0)], &cfg, &device)
                .expect("compressed ties merge");
        assert_eq!(rep.num_packs, 2);
        assert_eq!(rep.target_rank, 8);
        assert_eq!(rep.total_matrices, 7);
        assert!(rep.mean_recon_rel_err.is_finite() && rep.mean_recon_rel_err < 1.0);
        assert!(rep.min_guardrail_retention.is_finite() && rep.min_guardrail_retention > 0.0);

        let x_vec: Vec<f32> = (0..16).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.05).collect();
        let x = Tensor::<3>::from_data(TensorData::new(x_vec.clone(), [1, 1, 16]), &device);
        let ym = merged.layers[0].q.delta(x, merged.scale).to_data().try_to_vec::<f32>().unwrap();
        assert!(ym.iter().all(|v| v.is_finite()));
        let q8 = Q8LoraPack::from_burn(&merged).expect("q8 compressed");
        let mut q8_out = vec![0.0f32; 16];
        q8.layers[0].q.add_delta(&x_vec, q8.scale, &mut q8_out);
        assert!(max_abs_diff_slice(&ym, &q8_out) < 1e-4, "q8 compressed diff={}", max_abs_diff_slice(&ym, &q8_out));
    }
}
