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

fn build_1d_rope_tensors(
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

fn apply_split_half_rope(x: Tensor<4>, cos: &Tensor<4>, sin: &Tensor<4>) -> Tensor<4> {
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
        out: &mut [f32],
    ) {
        let all_w = self.quants.as_chunks::<Q8_BLOCK_SIZE>().0;
        let bpr = self.blocks_per_row;
        let use_avx2 = has_avx2();
        for (o, dst) in out.iter_mut().enumerate().take(self.out_dim) {
            let base = o * bpr;
            *dst = dot_q8_row_blocks_dispatch(
                &all_w[base..base + bpr],
                &self.scales[base..base + bpr],
                &x_q[..bpr],
                &x_s[..bpr],
                use_avx2,
            );
        }
    }

    pub fn matvec_with_q8_act(
        &self,
        x_q: &[[i8; Q8_BLOCK_SIZE]],
        x_s: &[f32],
        out: &mut [f32],
    ) {
        let out_dim = self.out_dim;
        if out_dim < 256 {
            self.matvec_serial_with_q8_act(x_q, x_s, out);
            return;
        }
        let all_w = self.quants.as_chunks::<Q8_BLOCK_SIZE>().0;
        let bpr = self.blocks_per_row;
        let scales = &self.scales;
        let use_avx2 = has_avx2();
        let pool = q8_worker_pool();
        let n_chunks = pool.num_threads().min(out_dim);
        let chunk = out_dim.div_ceil(n_chunks);
        let out_ptr = out.as_mut_ptr();
        let w_ptr = all_w.as_ptr();
        let s_ptr = scales.as_ptr();
        let xq_ptr = x_q.as_ptr();
        let xs_ptr = x_s.as_ptr();

        struct MatvecCtx {
            out_ptr: *mut f32,
            w_ptr: *const [i8; Q8_BLOCK_SIZE],
            s_ptr: *const f32,
            xq_ptr: *const [i8; Q8_BLOCK_SIZE],
            xs_ptr: *const f32,
            out_dim: usize,
            bpr: usize,
            chunk: usize,
            use_avx2: bool,
        }
        unsafe impl Sync for MatvecCtx {}

        let ctx = MatvecCtx {
            out_ptr,
            w_ptr,
            s_ptr,
            xq_ptr,
            xs_ptr,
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
                let x_blocks = std::slice::from_raw_parts(c.xq_ptr, c.bpr);
                let x_scales = std::slice::from_raw_parts(c.xs_ptr, c.bpr);
                for o in start..end {
                    let base = o * c.bpr;
                    let w_blocks = std::slice::from_raw_parts(c.w_ptr.add(base), c.bpr);
                    let w_scales = std::slice::from_raw_parts(c.s_ptr.add(base), c.bpr);
                    let val = dot_q8_row_blocks_dispatch(
                        w_blocks,
                        w_scales,
                        x_blocks,
                        x_scales,
                        c.use_avx2,
                    );
                    *c.out_ptr.add(o) = val;
                }
            }
        }

        let actual_chunks = out_dim.div_ceil(chunk);
        pool.parallel_for(actual_chunks, (&ctx as *const MatvecCtx) as *const (), worker);
    }

    /// Fused parallel execution of `2` matrices sharing the same quantized activation `(x_q, x_s)`
    /// (e.g. `gate` + `up`) in a **single** `Q8WorkerPool` barrier.
    pub fn matvec_pair_with_q8_act(
        m0: &Q8Matrix,
        out0: &mut [f32],
        m1: &Q8Matrix,
        out1: &mut [f32],
        x_q: &[[i8; Q8_BLOCK_SIZE]],
        x_s: &[f32],
    ) {
        let total = m0.out_dim + m1.out_dim;
        if total < 256 {
            m0.matvec_serial_with_q8_act(x_q, x_s, out0);
            m1.matvec_serial_with_q8_act(x_q, x_s, out1);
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
                // Rebind via PairCtx2 below.
                let _ = (start, end);
            }
        }
        let _ = worker;

        struct PairCtx2 {
            c: PairCtx,
            xq: *const [i8; Q8_BLOCK_SIZE],
            xs: *const f32,
        }
        unsafe impl Sync for PairCtx2 {}
        let ctx2 = PairCtx2 {
            c: ctx,
            xq: x_q.as_ptr(),
            xs: x_s.as_ptr(),
        };
        fn worker2(raw_ctx: *const (), chunk_idx: usize) {
            unsafe {
                let p = &*(raw_ctx as *const PairCtx2);
                let c = &p.c;
                let start = chunk_idx * c.chunk;
                if start >= c.total {
                    return;
                }
                let end = (start + c.chunk).min(c.total);
                let xb = std::slice::from_raw_parts(p.xq, c.bpr);
                let xs = std::slice::from_raw_parts(p.xs, c.bpr);
                for g in start..end {
                    if g < c.d0 {
                        let base = g * c.bpr;
                        let wb = std::slice::from_raw_parts(c.w0.add(base), c.bpr);
                        let ws = std::slice::from_raw_parts(c.s0.add(base), c.bpr);
                        *c.o0.add(g) = dot_q8_row_blocks_dispatch(wb, ws, xb, xs, c.use_avx2);
                    } else {
                        let r = g - c.d0;
                        let base = r * c.bpr;
                        let wb = std::slice::from_raw_parts(c.w1.add(base), c.bpr);
                        let ws = std::slice::from_raw_parts(c.s1.add(base), c.bpr);
                        *c.o1.add(r) = dot_q8_row_blocks_dispatch(wb, ws, xb, xs, c.use_avx2);
                    }
                }
            }
        }
        let actual_chunks = total.div_ceil(chunk);
        pool.parallel_for(actual_chunks, (&ctx2 as *const PairCtx2) as *const (), worker2);
    }

    /// Fused parallel execution of `3` matrices sharing the same quantized activation `(x_q, x_s)`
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
    ) {
        let d0 = m0.out_dim;
        let d01 = d0 + m1.out_dim;
        let total = d01 + m2.out_dim;
        if total < 256 {
            m0.matvec_serial_with_q8_act(x_q, x_s, out0);
            m1.matvec_serial_with_q8_act(x_q, x_s, out1);
            m2.matvec_serial_with_q8_act(x_q, x_s, out2);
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
            d01: usize,
            w2: *const [i8; Q8_BLOCK_SIZE],
            s2: *const f32,
            o2: *mut f32,
            xq: *const [i8; Q8_BLOCK_SIZE],
            xs: *const f32,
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
            d01,
            w2: w2.as_ptr(),
            s2: m2.scales.as_ptr(),
            o2: out2.as_mut_ptr(),
            xq: x_q.as_ptr(),
            xs: x_s.as_ptr(),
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
                for g in start..end {
                    if g < c.d0 {
                        let base = g * c.bpr;
                        let wb = std::slice::from_raw_parts(c.w0.add(base), c.bpr);
                        let ws = std::slice::from_raw_parts(c.s0.add(base), c.bpr);
                        *c.o0.add(g) = dot_q8_row_blocks_dispatch(wb, ws, xb, xs, c.use_avx2);
                    } else if g < c.d01 {
                        let r = g - c.d0;
                        let base = r * c.bpr;
                        let wb = std::slice::from_raw_parts(c.w1.add(base), c.bpr);
                        let ws = std::slice::from_raw_parts(c.s1.add(base), c.bpr);
                        *c.o1.add(r) = dot_q8_row_blocks_dispatch(wb, ws, xb, xs, c.use_avx2);
                    } else {
                        let r = g - c.d01;
                        let base = r * c.bpr;
                        let wb = std::slice::from_raw_parts(c.w2.add(base), c.bpr);
                        let ws = std::slice::from_raw_parts(c.s2.add(base), c.bpr);
                        *c.o2.add(r) = dot_q8_row_blocks_dispatch(wb, ws, xb, xs, c.use_avx2);
                    }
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
        quantize_act_q8(x, bpr, &mut xq, &mut xs);
        self.matvec_with_q8_act(&xq, &xs, out);
    }

    pub fn matvec_serial(&self, x: &[f32], out: &mut [f32]) {
        let bpr = self.blocks_per_row;
        let mut xq = vec![[0i8; Q8_BLOCK_SIZE]; bpr];
        let mut xs = vec![1.0f32; bpr];
        quantize_act_q8(x, bpr, &mut xq, &mut xs);
        self.matvec_serial_with_q8_act(&xq, &xs, out);
    }
}

#[inline]
pub fn quantize_act_q8(
    x: &[f32],
    blocks: usize,
    out_q: &mut [[i8; Q8_BLOCK_SIZE]],
    out_s: &mut [f32],
) {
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
        for (j, &v) in slice.iter().enumerate() {
            dst[j] = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_row_blocks_avx2(
    w_blocks: &[[i8; Q8_BLOCK_SIZE]],
    w_scales: &[f32],
    x_blocks: &[[i8; Q8_BLOCK_SIZE]],
    x_scales: &[f32],
) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    unsafe {
        let ones_16 = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let n = w_blocks.len();
        for i in 0..n {
            let vw = _mm256_loadu_si256(w_blocks[i].as_ptr() as *const __m256i);
            let vx = _mm256_loadu_si256(x_blocks[i].as_ptr() as *const __m256i);
            // Safe: quantizers clamp to [-127, 127], so |w| never overflows i8 and
            // 2 * 127 * 127 = 32,258 < 32,767 in _mm256_maddubs_epi16.
            let ax = _mm256_sign_epi8(vx, vw);
            let aw = _mm256_sign_epi8(vw, vw);
            let prod16 = _mm256_maddubs_epi16(aw, ax);
            let prod32 = _mm256_madd_epi16(prod16, ones_16);
            let s = _mm256_set1_ps(w_scales[i] * x_scales[i]);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod32), s, acc);
        }
        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }
}

#[inline]
fn dot_q8_row_blocks_dispatch(
    w_blocks: &[[i8; Q8_BLOCK_SIZE]],
    w_scales: &[f32],
    x_blocks: &[[i8; Q8_BLOCK_SIZE]],
    x_scales: &[f32],
    use_avx2: bool,
) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 {
        // SAFETY: guarded by runtime AVX2 detection (`has_avx2()`).
        return unsafe { dot_q8_row_blocks_avx2(w_blocks, w_scales, x_blocks, x_scales) };
    }
    let _ = use_avx2;
    dot_q8_row_blocks_scalar(w_blocks, w_scales, x_blocks, x_scales)
}

#[derive(Clone, Copy)]
struct Q8PoolJob {
    gen: u64,
    active: bool,
    n_chunks: usize,
    ctx: *const (),
    func: fn(*const (), usize),
}
unsafe impl Send for Q8PoolJob {}

struct Q8WorkerPool {
    n_threads: usize,
    gen_atomic: std::sync::Arc<std::sync::atomic::AtomicU64>,
    state: std::sync::Arc<(std::sync::Mutex<Q8PoolJob>, std::sync::Condvar)>,
    call_lock: std::sync::Mutex<()>,
    next_chunk: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    remaining: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    workers_inside: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Q8WorkerPool {
    fn new(n_threads: usize) -> Self {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        use std::sync::{Arc, Condvar, Mutex};

        let n_threads = n_threads.max(1);
        let workers = n_threads.saturating_sub(1);
        let noop: fn(*const (), usize) = |_, _| {};
        let gen_atomic = Arc::new(AtomicU64::new(0));
        let state = Arc::new((
            Mutex::new(Q8PoolJob {
                gen: 0,
                active: false,
                n_chunks: 0,
                ctx: std::ptr::null(),
                func: noop,
            }),
            Condvar::new(),
        ));
        let next_chunk = Arc::new(AtomicUsize::new(0));
        let remaining = Arc::new(AtomicUsize::new(0));
        let workers_inside = Arc::new(AtomicUsize::new(0));

        for _ in 0..workers {
            let ga = Arc::clone(&gen_atomic);
            let st = Arc::clone(&state);
            let nc = Arc::clone(&next_chunk);
            let rem = Arc::clone(&remaining);
            let wi = Arc::clone(&workers_inside);
            let _ = std::thread::Builder::new()
                .name("q8-realizer".to_string())
                .spawn(move || {
                    let mut seen_gen = 0u64;
                    loop {
                        // Brief adaptive spin so back-to-back layer matvecs avoid futex wake/sleep latency.
                        let mut found = false;
                        for _ in 0..8_000 {
                            if ga.load(Ordering::Acquire) != seen_gen {
                                found = true;
                                break;
                            }
                            std::hint::spin_loop();
                        }
                        let maybe_job = {
                            let Ok(mut guard) = st.0.lock() else {
                                return;
                            };
                            if !found {
                                while guard.gen == seen_gen {
                                    match st.1.wait(guard) {
                                        Ok(g) => guard = g,
                                        Err(_) => return,
                                    }
                                }
                            }
                            seen_gen = guard.gen;
                            if guard.active {
                                // Increment strictly under the Mutex while `active == true` so
                                // `parallel_for` cannot return and invalidate `ctx` before we finish.
                                wi.fetch_add(1, Ordering::AcqRel);
                                Some(*guard)
                            } else {
                                None
                            }
                        };
                        if let Some(job) = maybe_job {
                            loop {
                                let idx = nc.fetch_add(1, Ordering::Relaxed);
                                if idx >= job.n_chunks {
                                    break;
                                }
                                (job.func)(job.ctx, idx);
                                if rem.fetch_sub(1, Ordering::Release) == 1 {
                                    break;
                                }
                            }
                            wi.fetch_sub(1, Ordering::Release);
                        }
                    }
                });
        }

        Self {
            n_threads,
            gen_atomic,
            state,
            call_lock: Mutex::new(()),
            next_chunk,
            remaining,
            workers_inside,
        }
    }

    #[inline]
    fn num_threads(&self) -> usize {
        self.n_threads
    }

    fn parallel_for(&self, n_chunks: usize, ctx: *const (), func: fn(*const (), usize)) {
        use std::sync::atomic::Ordering;
        if n_chunks <= 1 || self.n_threads <= 1 {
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
        self.next_chunk.store(0, Ordering::Relaxed);
        self.remaining.store(n_chunks, Ordering::Release);
        {
            let Ok(mut guard) = self.state.0.lock() else {
                for idx in 0..n_chunks {
                    func(ctx, idx);
                }
                return;
            };
            let new_gen = guard.gen.wrapping_add(1);
            guard.gen = new_gen;
            guard.active = true;
            guard.n_chunks = n_chunks;
            guard.ctx = ctx;
            guard.func = func;
            self.gen_atomic.store(new_gen, Ordering::Release);
            self.state.1.notify_all();
        }
        loop {
            let idx = self.next_chunk.fetch_add(1, Ordering::Relaxed);
            if idx >= n_chunks {
                break;
            }
            func(ctx, idx);
            self.remaining.fetch_sub(1, Ordering::Release);
        }
        while self.remaining.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        // Deactivate job under Mutex, then wait for any worker that entered while `active == true`.
        if let Ok(mut guard) = self.state.0.lock() {
            guard.active = false;
        }
        while self.workers_inside.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
    }
}

fn q8_worker_pool() -> &'static Q8WorkerPool {
    static POOL: std::sync::OnceLock<Q8WorkerPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::thread::available_parallelism()
            .map(|x| (x.get() / 2).clamp(4, 16))
            .unwrap_or(8);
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

#[derive(Debug, Clone)]
pub struct Q8KvCache {
    pub k: Vec<Vec<f32>>, // per layer: [cached_len * kv_dim]
    pub v: Vec<Vec<f32>>, // per layer: [cached_len * kv_dim]
    pub cached_len: usize,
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

    fn attn_linear_q8(
        mat: &Q8Matrix,
        lora: Option<&Q8LoraLinear>,
        scale: f32,
        x_q: &[[i8; Q8_BLOCK_SIZE]],
        x_s: &[f32],
        x_f32: &[f32],
        out: &mut [f32],
    ) {
        mat.matvec_with_q8_act(x_q, x_s, out);
        if let Some(lp) = lora {
            lp.add_delta(x_f32, scale, out);
        }
    }

    fn attn_linear_serial_q8(
        mat: &Q8Matrix,
        lora: Option<&Q8LoraLinear>,
        scale: f32,
        x_q: &[[i8; Q8_BLOCK_SIZE]],
        x_s: &[f32],
        x_f32: &[f32],
        out: &mut [f32],
    ) {
        mat.matvec_serial_with_q8_act(x_q, x_s, out);
        if let Some(lp) = lora {
            lp.add_delta(x_f32, scale, out);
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
                let dm = cfg.d_model;
                let qd = cfg.q_dim();
                let kvd = cfg.kv_dim();
                let hd = cfg.head_dim;
                let half = hd / 2;
                let dm_blocks = dm.div_ceil(Q8_BLOCK_SIZE);
                let mut xn = vec![0.0f32; dm];
                let mut dm_q = vec![[0i8; Q8_BLOCK_SIZE]; dm_blocks];
                let mut dm_s = vec![1.0f32; dm_blocks];

                for t in t_start..t_end {
                    let h_row = std::slice::from_raw_parts(c.h_ptr.add(t * dm), dm);
                    rms_norm_slice_into(h_row, &layer.attn_norm, cfg.rms_eps, &mut xn);
                    quantize_act_q8(&xn, dm_blocks, &mut dm_q, &mut dm_s);
                    let qs = std::slice::from_raw_parts_mut(c.q_ptr.add(t * qd), qd);
                    let ks = std::slice::from_raw_parts_mut(c.k_ptr.add(t * kvd), kvd);
                    let vs = std::slice::from_raw_parts_mut(c.v_ptr.add(t * kvd), kvd);
                    ThoughtRealizerQ8Cpu::attn_linear_serial_q8(
                        &layer.q,
                        ll.map(|x| &x.q),
                        c.lscale,
                        &dm_q,
                        &dm_s,
                        &xn,
                        qs,
                    );
                    ThoughtRealizerQ8Cpu::attn_linear_serial_q8(
                        &layer.k,
                        ll.map(|x| &x.k),
                        c.lscale,
                        &dm_q,
                        &dm_s,
                        &xn,
                        ks,
                    );
                    ThoughtRealizerQ8Cpu::attn_linear_serial_q8(
                        &layer.v,
                        ll.map(|x| &x.v),
                        c.lscale,
                        &dm_q,
                        &dm_s,
                        &xn,
                        vs,
                    );
                    let roff = t * half;
                    let cos_s = std::slice::from_raw_parts(c.rope_cos.add(roff), half);
                    let sin_s = std::slice::from_raw_parts(c.rope_sin.add(roff), half);
                    apply_rope_vec(qs, cos_s, sin_s, cfg.n_heads, hd);
                    apply_rope_vec(ks, cos_s, sin_s, cfg.n_kv_heads, hd);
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
            p: usize,
            t_chunk: usize,
            group: usize,
            scale: f32,
        }
        unsafe impl Sync for PrefillBCtx {}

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
                let dm = cfg.d_model;
                let qd = cfg.q_dim();
                let kvd = cfg.kv_dim();
                let dff = cfg.d_ff;
                let hd = cfg.head_dim;
                let dm_blocks = dm.div_ceil(Q8_BLOCK_SIZE);
                let qd_blocks = qd.div_ceil(Q8_BLOCK_SIZE);
                let dff_blocks = dff.div_ceil(Q8_BLOCK_SIZE);
                let mut ctx = vec![0.0f32; qd];
                let mut o_out = vec![0.0f32; dm];
                let mut xn = vec![0.0f32; dm];
                let mut g_out = vec![0.0f32; dff];
                let mut u_out = vec![0.0f32; dff];
                let mut scores = vec![0.0f32; c.p];
                let mut dm_q = vec![[0i8; Q8_BLOCK_SIZE]; dm_blocks];
                let mut dm_s = vec![1.0f32; dm_blocks];
                let mut qd_q = vec![[0i8; Q8_BLOCK_SIZE]; qd_blocks];
                let mut qd_s = vec![1.0f32; qd_blocks];
                let mut dff_q = vec![[0i8; Q8_BLOCK_SIZE]; dff_blocks];
                let mut dff_s = vec![1.0f32; dff_blocks];

                for t in t_start..t_end {
                    for qh in 0..cfg.n_heads {
                        let kvh = qh / c.group;
                        let q_slice = std::slice::from_raw_parts(c.q_ptr.add(t * qd + qh * hd), hd);
                        let mut max_s = f32::NEG_INFINITY;
                        for (kt, sc_dst) in scores.iter_mut().enumerate().take(c.p) {
                            let k_slice =
                                std::slice::from_raw_parts(c.k_ptr.add(kt * kvd + kvh * hd), hd);
                            let mut dot = 0.0f32;
                            for j in 0..hd {
                                dot += q_slice[j] * k_slice[j];
                            }
                            let sc = dot * c.scale;
                            *sc_dst = sc;
                            if sc > max_s {
                                max_s = sc;
                            }
                        }
                        let mut denom = 0.0f32;
                        for sc in &mut scores[..c.p] {
                            *sc = (*sc - max_s).exp();
                            denom += *sc;
                        }
                        let inv_d = 1.0f32 / denom.max(1e-12);
                        let c_dst = &mut ctx[qh * hd..(qh + 1) * hd];
                        c_dst.fill(0.0);
                        for (kt, &sc) in scores.iter().enumerate().take(c.p) {
                            let w = sc * inv_d;
                            let v_slice =
                                std::slice::from_raw_parts(c.v_ptr.add(kt * kvd + kvh * hd), hd);
                            for j in 0..hd {
                                c_dst[j] += w * v_slice[j];
                            }
                        }
                    }
                    quantize_act_q8(&ctx, qd_blocks, &mut qd_q, &mut qd_s);
                    ThoughtRealizerQ8Cpu::attn_linear_serial_q8(
                        &layer.o,
                        ll.map(|x| &x.o),
                        c.lscale,
                        &qd_q,
                        &qd_s,
                        &ctx,
                        &mut o_out,
                    );
                    let h_row = std::slice::from_raw_parts_mut(c.h_ptr.add(t * dm), dm);
                    for j in 0..dm {
                        h_row[j] += o_out[j];
                    }
                    rms_norm_slice_into(h_row, &layer.ffn_norm, cfg.rms_eps, &mut xn);
                    quantize_act_q8(&xn, dm_blocks, &mut dm_q, &mut dm_s);
                    ThoughtRealizerQ8Cpu::attn_linear_serial_q8(
                        &layer.gate,
                        ll.map(|x| &x.gate),
                        c.lscale,
                        &dm_q,
                        &dm_s,
                        &xn,
                        &mut g_out,
                    );
                    ThoughtRealizerQ8Cpu::attn_linear_serial_q8(
                        &layer.up,
                        ll.map(|x| &x.up),
                        c.lscale,
                        &dm_q,
                        &dm_s,
                        &xn,
                        &mut u_out,
                    );
                    for j in 0..dff {
                        let g = g_out[j];
                        g_out[j] = (g / (1.0 + (-g).exp())) * u_out[j];
                    }
                    quantize_act_q8(&g_out, dff_blocks, &mut dff_q, &mut dff_s);
                    ThoughtRealizerQ8Cpu::attn_linear_serial_q8(
                        &layer.down,
                        ll.map(|x| &x.down),
                        c.lscale,
                        &dff_q,
                        &dff_s,
                        &g_out,
                        &mut o_out,
                    );
                    for j in 0..dm {
                        h_row[j] += o_out[j];
                    }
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
                p,
                t_chunk,
            };
            pool.parallel_for(
                actual_chunks,
                (&ctx_a as *const PrefillACtx) as *const (),
                prefill_a_worker,
            );
            cache_k.push(k_all.clone());
            cache_v.push(v_all.clone());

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
                p,
                t_chunk,
                group,
                scale,
            };
            pool.parallel_for(
                actual_chunks,
                (&ctx_b as *const PrefillBCtx) as *const (),
                prefill_b_worker,
            );
        }

        Q8KvCache {
            k: cache_k,
            v: cache_v,
            cached_len: p,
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

        let mut h = vec![0.0f32; dm];
        self.token_embed.row_dequant_into(token as usize, &mut h);
        let mut xn = vec![0.0f32; dm];
        let mut q = vec![0.0f32; qd];
        let mut k_new = vec![0.0f32; kvd];
        let mut v_new = vec![0.0f32; kvd];
        let mut ctx = vec![0.0f32; qd];
        let mut o_out = vec![0.0f32; dm];
        let mut g_out = vec![0.0f32; dff];
        let mut u_out = vec![0.0f32; dff];
        let dm_blocks = dm.div_ceil(Q8_BLOCK_SIZE);
        let qd_blocks = qd.div_ceil(Q8_BLOCK_SIZE);
        let dff_blocks = dff.div_ceil(Q8_BLOCK_SIZE);
        let mut dm_q = vec![[0i8; Q8_BLOCK_SIZE]; dm_blocks];
        let mut dm_s = vec![1.0f32; dm_blocks];
        let mut qd_q = vec![[0i8; Q8_BLOCK_SIZE]; qd_blocks];
        let mut qd_s = vec![1.0f32; qd_blocks];
        let mut dff_q = vec![[0i8; Q8_BLOCK_SIZE]; dff_blocks];
        let mut dff_s = vec![1.0f32; dff_blocks];
        let total_len = cache.cached_len + 1;
        let mut scores = vec![0.0f32; total_len];
        let lscale = lora.map(|lp| lp.scale).unwrap_or(0.0);

        for (li, layer) in self.layers.iter().enumerate() {
            let ll = lora.and_then(|lp| lp.layers.get(li));
            rms_norm_slice_into(&h, &layer.attn_norm, cfg.rms_eps, &mut xn);
            quantize_act_q8(&xn, dm_blocks, &mut dm_q, &mut dm_s);
            Q8Matrix::matvec_triple_with_q8_act(
                &layer.q,
                &mut q,
                &layer.k,
                &mut k_new,
                &layer.v,
                &mut v_new,
                &dm_q,
                &dm_s,
            );
            if let Some(l) = ll {
                l.q.add_delta(&xn, lscale, &mut q);
                l.k.add_delta(&xn, lscale, &mut k_new);
                l.v.add_delta(&xn, lscale, &mut v_new);
            }
            apply_rope_vec(
                &mut q,
                &self.rope_cos[roff..roff + half],
                &self.rope_sin[roff..roff + half],
                cfg.n_heads,
                hd,
            );
            apply_rope_vec(
                &mut k_new,
                &self.rope_cos[roff..roff + half],
                &self.rope_sin[roff..roff + half],
                cfg.n_kv_heads,
                hd,
            );
            cache.k[li].extend_from_slice(&k_new);
            cache.v[li].extend_from_slice(&v_new);
            let k_all = &cache.k[li];
            let v_all = &cache.v[li];

            for qh in 0..cfg.n_heads {
                let kvh = qh / group;
                let q_slice = &q[qh * hd..(qh + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for kt in 0..total_len {
                    let k_slice = &k_all[kt * kvd + kvh * hd..kt * kvd + (kvh + 1) * hd];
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
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                let inv_d = 1.0f32 / denom.max(1e-12);
                let c_dst = &mut ctx[qh * hd..(qh + 1) * hd];
                c_dst.fill(0.0);
                for kt in 0..total_len {
                    let w = scores[kt] * inv_d;
                    let v_slice = &v_all[kt * kvd + kvh * hd..kt * kvd + (kvh + 1) * hd];
                    for j in 0..hd {
                        c_dst[j] += w * v_slice[j];
                    }
                }
            }
            quantize_act_q8(&ctx, qd_blocks, &mut qd_q, &mut qd_s);
            Self::attn_linear_q8(&layer.o, ll.map(|x| &x.o), lscale, &qd_q, &qd_s, &ctx, &mut o_out);
            for j in 0..dm {
                h[j] += o_out[j];
            }
            rms_norm_slice_into(&h, &layer.ffn_norm, cfg.rms_eps, &mut xn);
            quantize_act_q8(&xn, dm_blocks, &mut dm_q, &mut dm_s);
            Q8Matrix::matvec_pair_with_q8_act(
                &layer.gate,
                &mut g_out,
                &layer.up,
                &mut u_out,
                &dm_q,
                &dm_s,
            );
            if let Some(l) = ll {
                l.gate.add_delta(&xn, lscale, &mut g_out);
                l.up.add_delta(&xn, lscale, &mut u_out);
            }
            for j in 0..dff {
                let g = g_out[j];
                g_out[j] = (g / (1.0 + (-g).exp())) * u_out[j];
            }
            quantize_act_q8(&g_out, dff_blocks, &mut dff_q, &mut dff_s);
            Self::attn_linear_q8(&layer.down, ll.map(|x| &x.down), lscale, &dff_q, &dff_s, &g_out, &mut o_out);
            for j in 0..dm {
                h[j] += o_out[j];
            }
        }
        cache.cached_len = total_len;
        rms_norm_slice_into(&h, &self.final_norm, cfg.rms_eps, &mut xn);
        quantize_act_q8(&xn, dm_blocks, &mut dm_q, &mut dm_s);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        self.token_embed.matvec_with_q8_act(&dm_q, &dm_s, &mut logits);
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
        let n_blocks = 24usize;
        let mut w = vec![[0i8; Q8_BLOCK_SIZE]; n_blocks];
        let mut x = vec![[0i8; Q8_BLOCK_SIZE]; n_blocks];
        let mut ws = vec![0.0f32; n_blocks];
        let mut xs = vec![0.0f32; n_blocks];
        let mut state = 0x1234_5678_9abc_def0u64;
        for b in 0..n_blocks {
            ws[b] = 0.001 * ((b % 11) as f32 + 1.0);
            xs[b] = 0.002 * ((b % 7) as f32 + 1.0);
            for k in 0..Q8_BLOCK_SIZE {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                w[b][k] = (((state >> 32) % 255) as i32 - 127) as i8;
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                x[b][k] = (((state >> 32) % 255) as i32 - 127) as i8;
            }
        }
        // Boundary stress: -127 * -127 and -127 * +127 across entire block.
        w[0] = [-127; Q8_BLOCK_SIZE];
        x[0] = [-127; Q8_BLOCK_SIZE];
        w[1] = [-127; Q8_BLOCK_SIZE];
        x[1] = [127; Q8_BLOCK_SIZE];
        let ref_v = dot_q8_row_blocks_scalar(&w, &ws, &x, &xs);
        let fast_v = dot_q8_row_blocks_dispatch(&w, &ws, &x, &xs, has_avx2());
        let diff = (ref_v - fast_v).abs();
        assert!(diff < 1e-4, "AVX2 Q8 dot mismatch: ref={ref_v} fast={fast_v} diff={diff}");
    }
}
