//! Plane-1 Contextual Self-Attention Text Encoder (`M41`, `R-076..R-078`).
//!
//! Additive 2-layer Pre-LN Multi-Head Self-Attention Transformer aligned to `neuroaxis`'s `512d`
//! conceptual hub (saved separately to `contextual_text_512d.bpk`, leaving `grounding_512d.bpk`
//! untouched). Emits two unit-normalized `512d` heads:
//! - `sent_proj`: lossy clause/sentence gist vector for `WorkspaceModel` JEPA & cross-modal retrieval.
//! - `tok_proj`: contextual per-token sense vector for masked-token Text-JEPA (`LLM-JEPA`) & WSD.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::store::ModuleRecord;
use burn::tensor::{Int, TensorData, activation};
use neuroaxis_core::stable_hash;
use serde::{Deserialize, Serialize};

use crate::GroundingError;
use crate::features::tokenize_ordered_words;
use crate::model::l2_normalize_rows;

/// Vocabulary hash table size (`0=PAD`, `1=CLS`, `2=MASK`, `3..16384=hashed word/stem/suffix`).
pub const CTX_VOCAB_BUCKETS: usize = 16_384;
/// Maximum real word tokens encoded per clause/sentence (excluding leading `[CLS]`).
pub const CTX_MAX_SEQ_LEN: usize = 128;
/// Total sequence length including leading `[CLS]` token at position `0`.
pub const CTX_SEQ_WITH_CLS: usize = CTX_MAX_SEQ_LEN + 1;

pub const CTX_PAD_ID: i32 = 0;
pub const CTX_CLS_ID: i32 = 1;
pub const CTX_MASK_ID: i32 = 2;

/// Per-sentence contextualized token-embedding sequence `(token, dim-d unit vec)` (`M53a`).
pub type TokenEmbeddingSeq = Vec<(String, Vec<f32>)>;

/// Architecture configuration for [`ContextualTextEncoder`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextualTextConfig {
    pub dim: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub vocab_buckets: usize,
}

impl ContextualTextConfig {
    pub fn for_dim(dim: usize) -> Self {
        Self {
            dim,
            d_model: 320,
            n_heads: 8,
            d_ff: 768,
            max_seq_len: CTX_MAX_SEQ_LEN,
            vocab_buckets: CTX_VOCAB_BUCKETS,
        }
    }
}

impl Default for ContextualTextConfig {
    fn default() -> Self {
        Self::for_dim(neuroaxis_core::DEFAULT_CONCEPT_DIM)
    }
}

fn default_wic_ctx_weight() -> f32 {
    0.55
}
fn default_wic_sense_weight() -> f32 {
    0.25
}
fn default_wic_align_weight() -> f32 {
    0.20
}

/// Companion metadata saved alongside `contextual_text_512d.bpk` (`.meta.json`), storing
/// strictly self-supervised SimpleWiki & Flickr30k-val calibration statistics
/// (NEVER fitted to `WiC`, `COCO`, or `SugarCrepe`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextualTextMeta {
    pub dim: usize,
    pub wic_same_threshold: f32,
    pub wic_unmasked_weight: f32,
    pub wic_gloss_weight: f32,
    pub calibration_same_mean: f32,
    pub calibration_diff_mean: f32,
    pub anchor_cos: f32,
    #[serde(default = "default_wic_ctx_weight")]
    pub wic_ctx_weight: f32,
    #[serde(default = "default_wic_sense_weight")]
    pub wic_sense_weight: f32,
    #[serde(default = "default_wic_align_weight")]
    pub wic_align_weight: f32,
    #[serde(default)]
    pub wiki_calib_acc: f32,
    #[serde(default)]
    pub sugarcrepe_ground_blend: f32,
    #[serde(default)]
    pub sugarcrepe_jepa_weight: f32,
    #[serde(default)]
    pub flickr_val_negclip_acc: f32,
}

impl Default for ContextualTextMeta {
    fn default() -> Self {
        Self {
            dim: neuroaxis_core::DEFAULT_CONCEPT_DIM,
            wic_same_threshold: 0.42,
            wic_unmasked_weight: 0.0,
            wic_gloss_weight: 0.20,
            calibration_same_mean: 0.55,
            calibration_diff_mean: 0.28,
            anchor_cos: 1.0,
            wic_ctx_weight: default_wic_ctx_weight(),
            wic_sense_weight: default_wic_sense_weight(),
            wic_align_weight: default_wic_align_weight(),
            wiki_calib_acc: 0.0,
            sugarcrepe_ground_blend: 0.0,
            sugarcrepe_jepa_weight: 0.0,
            flickr_val_negclip_acc: 0.0,
        }
    }
}

/// Returns the companion `.meta.json` path for a `.bpk` checkpoint path.
pub fn contextual_text_meta_path(ckpt_path: &Path) -> PathBuf {
    ckpt_path.with_extension("meta.json")
}

/// Device-resident batch tensors for [`ContextualTextEncoder`].
#[derive(Debug, Clone)]
pub struct ContextualTextBatch {
    pub word_ids: Tensor<2, Int>,
    pub stem_ids: Tensor<2, Int>,
    pub suf_ids: Tensor<2, Int>,
    pub mask: Tensor<2>,
    /// Optional grounded lexical embeddings `[B, CTX_SEQ_WITH_CLS, dim]` from `AssociativeMemory`.
    /// Position `0` (`[CLS]`), padding, and any masked position ALWAYS carry zero vectors.
    pub lex_vecs: Option<Tensor<3>>,
}

fn ctx_bucket(tag: &str) -> i32 {
    let h = stable_hash(tag.as_bytes());
    let span = CTX_VOCAB_BUCKETS - 3;
    ((h as usize % span) + 3) as i32
}

/// Encodes ordered tokens into fixed-width `[CTX_SEQ_WITH_CLS]` word/stem/suffix/mask arrays.
/// Position `0` is always `[CLS]` with `mask = 1.0` to guarantee non-degenerate attention softmax.
pub fn encode_contextual_tokens(
    tokens: &[String],
    mask_pos: Option<usize>,
) -> (
    [i32; CTX_SEQ_WITH_CLS],
    [i32; CTX_SEQ_WITH_CLS],
    [i32; CTX_SEQ_WITH_CLS],
    [f32; CTX_SEQ_WITH_CLS],
) {
    let mut word_ids = [CTX_PAD_ID; CTX_SEQ_WITH_CLS];
    let mut stem_ids = [CTX_PAD_ID; CTX_SEQ_WITH_CLS];
    let mut suf_ids = [CTX_PAD_ID; CTX_SEQ_WITH_CLS];
    let mut mask = [0.0f32; CTX_SEQ_WITH_CLS];

    word_ids[0] = CTX_CLS_ID;
    mask[0] = 1.0;

    for (i, tok) in tokens.iter().take(CTX_MAX_SEQ_LEN).enumerate() {
        let pos = i + 1;
        mask[pos] = 1.0;
        if mask_pos == Some(i) {
            word_ids[pos] = CTX_MASK_ID;
            continue;
        }
        let low = tok.trim().to_lowercase();
        if low.is_empty() {
            mask[pos] = 0.0;
            continue;
        }
        word_ids[pos] = ctx_bucket(&format!("w:{low}"));
        let chars: Vec<char> = low.chars().collect();
        if chars.len() >= 4 {
            let stem_len = (chars.len() - 1).min(5);
            let stem: String = chars[..stem_len].iter().collect();
            stem_ids[pos] = ctx_bucket(&format!("s:{stem}"));
            let suf_start = chars.len().saturating_sub(3);
            let suf: String = chars[suf_start..].iter().collect();
            suf_ids[pos] = ctx_bucket(&format!("f:{suf}"));
        }
    }

    (word_ids, stem_ids, suf_ids, mask)
}

/// Builds a [`ContextualTextBatch`] on `device` from `(tokens, optional_mask_pos)` pairs.
pub fn build_contextual_text_batch(
    items: &[(Vec<String>, Option<usize>)],
    device: &Device,
) -> ContextualTextBatch {
    let b = items.len();
    let seq = CTX_SEQ_WITH_CLS;
    let mut flat_w = Vec::with_capacity(b * seq);
    let mut flat_s = Vec::with_capacity(b * seq);
    let mut flat_f = Vec::with_capacity(b * seq);
    let mut flat_m = Vec::with_capacity(b * seq);

    for (toks, mpos) in items {
        let (w, s, f, m) = encode_contextual_tokens(toks, *mpos);
        flat_w.extend_from_slice(&w);
        flat_s.extend_from_slice(&s);
        flat_f.extend_from_slice(&f);
        flat_m.extend_from_slice(&m);
    }

    ContextualTextBatch {
        word_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_w, [b, seq]), device),
        stem_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_s, [b, seq]), device),
        suf_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_f, [b, seq]), device),
        mask: Tensor::<2>::from_data(TensorData::new(flat_m, [b, seq]), device),
        lex_vecs: None,
    }
}

/// Builds a trimmed-length [`ContextualTextBatch`] whose sequence dimension is
/// `max_tokens_in_batch.clamp(1, CTX_MAX_SEQ_LEN) + 1`, avoiding quadratic `128×128` attention
/// overhead on short clauses while supporting full `128`-token passages (`M56`).
pub fn build_contextual_text_batch_trimmed(
    items: &[(Vec<String>, Option<usize>)],
    device: &Device,
) -> ContextualTextBatch {
    let b = items.len();
    let max_toks = items
        .iter()
        .map(|(toks, mpos)| toks.len().max(mpos.map_or(0, |p| p + 1)))
        .max()
        .unwrap_or(1)
        .clamp(1, CTX_MAX_SEQ_LEN);
    let seq = max_toks + 1;
    let mut flat_w = Vec::with_capacity(b * seq);
    let mut flat_s = Vec::with_capacity(b * seq);
    let mut flat_f = Vec::with_capacity(b * seq);
    let mut flat_m = Vec::with_capacity(b * seq);

    for (toks, mpos) in items {
        let (w, s, f, m) = encode_contextual_tokens(toks, *mpos);
        flat_w.extend_from_slice(&w[..seq]);
        flat_s.extend_from_slice(&s[..seq]);
        flat_f.extend_from_slice(&f[..seq]);
        flat_m.extend_from_slice(&m[..seq]);
    }

    ContextualTextBatch {
        word_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_w, [b, seq]), device),
        stem_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_s, [b, seq]), device),
        suf_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_f, [b, seq]), device),
        mask: Tensor::<2>::from_data(TensorData::new(flat_m, [b, seq]), device),
        lex_vecs: None,
    }
}

/// Morphological fallback helper for grounded lexical lookup (`exact -> -ies/-ied -> -ing/-ed/-es/-s`).
pub fn lookup_with_morph<'a, F>(low: &str, lookup: &F) -> Option<&'a [f32]>
where
    F: Fn(&str) -> Option<&'a [f32]>,
{
    if let Some(v) = lookup(low) {
        return Some(v);
    }
    if low.len() >= 5 {
        if let Some(stem) = low.strip_suffix("ies") {
            let cand = format!("{stem}y");
            if let Some(v) = lookup(&cand) {
                return Some(v);
            }
        }
        if let Some(stem) = low.strip_suffix("ied") {
            let cand = format!("{stem}y");
            if let Some(v) = lookup(&cand) {
                return Some(v);
            }
        }
        if let Some(stem) = low.strip_suffix("ing") {
            if let Some(v) = lookup(stem) {
                return Some(v);
            }
            let cand_e = format!("{stem}e");
            if let Some(v) = lookup(&cand_e) {
                return Some(v);
            }
        }
        if let Some(stem) = low.strip_suffix("ed") {
            if let Some(v) = lookup(stem) {
                return Some(v);
            }
            let cand_e = format!("{stem}e");
            if let Some(v) = lookup(&cand_e) {
                return Some(v);
            }
        }
        if let Some(stem) = low.strip_suffix("es") {
            if let Some(v) = lookup(stem) {
                return Some(v);
            }
        }
    }
    if low.len() >= 4 {
        if let Some(stem) = low.strip_suffix('s') {
            if let Some(v) = lookup(stem) {
                return Some(v);
            }
        }
    }
    None
}

/// Builds a [`ContextualTextBatch`] with ConceptNet-grounded `dim`-d lexical token embeddings.
/// Position `0` (`[CLS]`), padding, and any `mask_pos == Some(i)` ALWAYS receive zero vectors.
pub fn build_contextual_text_batch_with_lex<'a, F>(
    items: &[(Vec<String>, Option<usize>)],
    dim: usize,
    lookup: F,
    device: &Device,
) -> ContextualTextBatch
where
    F: Fn(&str) -> Option<&'a [f32]>,
{
    let b = items.len();
    let seq = CTX_SEQ_WITH_CLS;
    let mut flat_w = Vec::with_capacity(b * seq);
    let mut flat_s = Vec::with_capacity(b * seq);
    let mut flat_f = Vec::with_capacity(b * seq);
    let mut flat_m = Vec::with_capacity(b * seq);
    let mut flat_lex = vec![0.0f32; b * seq * dim];

    for (row_idx, (toks, mpos)) in items.iter().enumerate() {
        let (w, s, f, m) = encode_contextual_tokens(toks, *mpos);
        flat_w.extend_from_slice(&w);
        flat_s.extend_from_slice(&s);
        flat_f.extend_from_slice(&f);
        flat_m.extend_from_slice(&m);

        for (i, tok) in toks.iter().take(CTX_MAX_SEQ_LEN).enumerate() {
            if *mpos == Some(i) {
                continue;
            }
            let low = tok.trim().to_lowercase();
            if low.is_empty() {
                continue;
            }
            if let Some(v) = lookup_with_morph(&low, &lookup) {
                if v.len() == dim {
                    let pos = i + 1;
                    let off = (row_idx * seq + pos) * dim;
                    flat_lex[off..off + dim].copy_from_slice(v);
                }
            }
        }
    }

    ContextualTextBatch {
        word_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_w, [b, seq]), device),
        stem_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_s, [b, seq]), device),
        suf_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_f, [b, seq]), device),
        mask: Tensor::<2>::from_data(TensorData::new(flat_m, [b, seq]), device),
        lex_vecs: Some(Tensor::<3>::from_data(
            TensorData::new(flat_lex, [b, seq, dim]),
            device,
        )),
    }
}

/// Builds a trimmed-length [`ContextualTextBatch`] with ConceptNet-grounded `dim`-d lexical token
/// embeddings (`seq = max_tokens_in_batch.clamp(1, CTX_MAX_SEQ_LEN) + 1`, `M56`).
pub fn build_contextual_text_batch_trimmed_with_lex<'a, F>(
    items: &[(Vec<String>, Option<usize>)],
    dim: usize,
    lookup: F,
    device: &Device,
) -> ContextualTextBatch
where
    F: Fn(&str) -> Option<&'a [f32]>,
{
    let b = items.len();
    let max_toks = items
        .iter()
        .map(|(toks, mpos)| toks.len().max(mpos.map_or(0, |p| p + 1)))
        .max()
        .unwrap_or(1)
        .clamp(1, CTX_MAX_SEQ_LEN);
    let seq = max_toks + 1;
    let mut flat_w = Vec::with_capacity(b * seq);
    let mut flat_s = Vec::with_capacity(b * seq);
    let mut flat_f = Vec::with_capacity(b * seq);
    let mut flat_m = Vec::with_capacity(b * seq);
    let mut flat_lex = vec![0.0f32; b * seq * dim];

    for (row_idx, (toks, mpos)) in items.iter().enumerate() {
        let (w, s, f, m) = encode_contextual_tokens(toks, *mpos);
        flat_w.extend_from_slice(&w[..seq]);
        flat_s.extend_from_slice(&s[..seq]);
        flat_f.extend_from_slice(&f[..seq]);
        flat_m.extend_from_slice(&m[..seq]);

        for (i, tok) in toks.iter().take(max_toks).enumerate() {
            if *mpos == Some(i) {
                continue;
            }
            let low = tok.trim().to_lowercase();
            if low.is_empty() {
                continue;
            }
            if let Some(v) = lookup_with_morph(&low, &lookup) {
                if v.len() == dim {
                    let pos = i + 1;
                    let off = (row_idx * seq + pos) * dim;
                    flat_lex[off..off + dim].copy_from_slice(v);
                }
            }
        }
    }

    ContextualTextBatch {
        word_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_w, [b, seq]), device),
        stem_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_s, [b, seq]), device),
        suf_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_f, [b, seq]), device),
        mask: Tensor::<2>::from_data(TensorData::new(flat_m, [b, seq]), device),
        lex_vecs: Some(Tensor::<3>::from_data(
            TensorData::new(flat_lex, [b, seq, dim]),
            device,
        )),
    }
}

/// Builds a fixed-length padded [`ContextualTextBatch`] with grounded `dim`-d lexical token
/// embeddings (`seq = fixed_total_len.saturating_sub(1).clamp(1, CTX_MAX_SEQ_LEN) + 1`, `M123-9`).
/// Longer sequences are truncated cleanly and shorter ones are zero-padded with `mask = 0.0` so
/// every GPU minibatch has identical `[B, seq]` shape.
pub fn build_contextual_text_batch_fixed_with_lex<'a, F>(
    items: &[(Vec<String>, Option<usize>)],
    fixed_total_len: usize,
    dim: usize,
    lookup: F,
    device: &Device,
) -> ContextualTextBatch
where
    F: Fn(&str) -> Option<&'a [f32]>,
{
    let b = items.len();
    let max_toks = fixed_total_len.saturating_sub(1).clamp(1, CTX_MAX_SEQ_LEN);
    let seq = max_toks + 1;
    let mut flat_w = Vec::with_capacity(b * seq);
    let mut flat_s = Vec::with_capacity(b * seq);
    let mut flat_f = Vec::with_capacity(b * seq);
    let mut flat_m = Vec::with_capacity(b * seq);
    let mut flat_lex = vec![0.0f32; b * seq * dim];

    for (row_idx, (toks, mpos)) in items.iter().enumerate() {
        let (w, s, f, m) = encode_contextual_tokens(toks, *mpos);
        flat_w.extend_from_slice(&w[..seq]);
        flat_s.extend_from_slice(&s[..seq]);
        flat_f.extend_from_slice(&f[..seq]);
        flat_m.extend_from_slice(&m[..seq]);

        for (i, tok) in toks.iter().take(max_toks).enumerate() {
            if *mpos == Some(i) {
                continue;
            }
            let low = tok.trim().to_lowercase();
            if low.is_empty() {
                continue;
            }
            if let Some(v) = lookup_with_morph(&low, &lookup) {
                if v.len() == dim {
                    let pos = i + 1;
                    let off = (row_idx * seq + pos) * dim;
                    flat_lex[off..off + dim].copy_from_slice(v);
                }
            }
        }
    }

    ContextualTextBatch {
        word_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_w, [b, seq]), device),
        stem_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_s, [b, seq]), device),
        suf_ids: Tensor::<2, Int>::from_data(TensorData::new(flat_f, [b, seq]), device),
        mask: Tensor::<2>::from_data(TensorData::new(flat_m, [b, seq]), device),
        lex_vecs: Some(Tensor::<3>::from_data(
            TensorData::new(flat_lex, [b, seq, dim]),
            device,
        )),
    }
}

/// Pre-LN Multi-Head Self-Attention + FFN Transformer block (`d_model=256, n_heads=4, d_ff=512`).
#[derive(Module, Debug)]
struct TextTransformerBlock {
    norm1: LayerNorm,
    qkv: Linear,
    out_proj: Linear,
    norm2: LayerNorm,
    ff1: Linear,
    ff2: Linear,
    d_model: usize,
    n_heads: usize,
}

impl TextTransformerBlock {
    fn new(d_model: usize, n_heads: usize, d_ff: usize, device: &Device) -> Self {
        Self {
            norm1: LayerNormConfig::new(d_model).init(device),
            qkv: LinearConfig::new(d_model, d_model * 3).init(device),
            out_proj: LinearConfig::new(d_model, d_model).init(device),
            norm2: LayerNormConfig::new(d_model).init(device),
            ff1: LinearConfig::new(d_model, d_ff).init(device),
            ff2: LinearConfig::new(d_ff, d_model).init(device),
            d_model,
            n_heads,
        }
    }

    fn forward(&self, x: Tensor<3>, attn_bias_4d: &Tensor<4>) -> Tensor<3> {
        let [b, l, d] = x.dims();
        let nh = self.n_heads;
        let hd = d / nh;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let h1 = self.norm1.forward(x.clone());
        let qkv = self.qkv.forward(h1); // [B, L, 3*D]
        let q = qkv
            .clone()
            .slice([0..b, 0..l, 0..d])
            .reshape([b, l, nh, hd])
            .swap_dims(1, 2); // [B, H, L, hd]
        let k = qkv
            .clone()
            .slice([0..b, 0..l, d..(2 * d)])
            .reshape([b, l, nh, hd])
            .swap_dims(1, 2);
        let v = qkv
            .slice([0..b, 0..l, (2 * d)..(3 * d)])
            .reshape([b, l, nh, hd])
            .swap_dims(1, 2);

        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale) + attn_bias_4d.clone();
        let attn = activation::softmax(scores, 3);
        let ctx = attn
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([b, l, d]);
        let x = x + self.out_proj.forward(ctx);

        let h2 = self.norm2.forward(x.clone());
        let ff = self.ff2.forward(activation::gelu(self.ff1.forward(h2)));
        x + ff
    }
}

/// Plane-1 3-Layer Contextual Self-Attention Text Encoder (`M41`/`M50`).
#[derive(Module, Debug)]
pub struct ContextualTextEncoder {
    token_embed: Embedding,
    pos_embed: Embedding,
    lex_proj: Linear,
    lex_norm: LayerNorm,
    block1: TextTransformerBlock,
    block2: TextTransformerBlock,
    block3: TextTransformerBlock,
    final_norm: LayerNorm,
    sent_proj: Linear,
    tok_proj: Linear,
    vis_proj: Linear,
    dim: usize,
    d_model: usize,
}

impl ContextualTextEncoder {
    pub fn new(cfg: &ContextualTextConfig, device: &Device) -> Self {
        let d = cfg.d_model;
        let seq = cfg.max_seq_len + 1;
        Self {
            token_embed: EmbeddingConfig::new(cfg.vocab_buckets, d).init(device),
            pos_embed: EmbeddingConfig::new(seq, d).init(device),
            lex_proj: LinearConfig::new(cfg.dim, d).init(device),
            lex_norm: LayerNormConfig::new(d).init(device),
            block1: TextTransformerBlock::new(d, cfg.n_heads, cfg.d_ff, device),
            block2: TextTransformerBlock::new(d, cfg.n_heads, cfg.d_ff, device),
            block3: TextTransformerBlock::new(d, cfg.n_heads, cfg.d_ff, device),
            final_norm: LayerNormConfig::new(d).init(device),
            sent_proj: LinearConfig::new(d, cfg.dim).init(device),
            tok_proj: LinearConfig::new(d, cfg.dim).init(device),
            vis_proj: LinearConfig::new(d, cfg.dim).init(device),
            dim: cfg.dim,
            d_model: d,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Maximum content tokens supported by `pos_embed` (excluding leading `[CLS]`).
    pub fn max_seq_len(&self) -> usize {
        self.pos_embed.weight.dims()[0].saturating_sub(1)
    }

    fn encode_backbone(&self, batch: &ContextualTextBatch) -> (Tensor<2>, Tensor<3>) {
        let [b, l] = batch.word_ids.dims();
        let device = batch.word_ids.device();

        let w_emb = self.token_embed.forward(batch.word_ids.clone());
        let s_mask = batch
            .stem_ids
            .clone()
            .greater_elem(0)
            .float()
            .reshape([b, l, 1]);
        let s_emb = self.token_embed.forward(batch.stem_ids.clone()) * s_mask.mul_scalar(0.40);
        let f_mask = batch
            .suf_ids
            .clone()
            .greater_elem(0)
            .float()
            .reshape([b, l, 1]);
        let f_emb = self.token_embed.forward(batch.suf_ids.clone()) * f_mask.mul_scalar(0.30);

        let pos_idx: Vec<i32> = (0..l as i32).collect();
        let pos_t = Tensor::<2, Int>::from_data(TensorData::new(pos_idx, [1, l]), &device);
        let p_emb = self.pos_embed.forward(pos_t); // [1, L, d_model]

        let mask_3d = batch.mask.clone().reshape([b, l, 1]);
        let base_emb = w_emb + s_emb + f_emb + p_emb;
        let x0 = if let Some(ref lv) = batch.lex_vecs {
            let l_emb = self.lex_norm.forward(self.lex_proj.forward(lv.clone()));
            (base_emb + l_emb) * mask_3d.clone()
        } else {
            base_emb * mask_3d.clone()
        };

        // Additive mask [B, 1, 1, L]: 0.0 for valid tokens, -1e4 for padding.
        let inv_mask = Tensor::<2>::ones([b, l], &device) - batch.mask.clone();
        let attn_bias_4d = inv_mask.mul_scalar(-1.0e4).reshape([b, 1, 1, l]);

        let h1 = self.block1.forward(x0, &attn_bias_4d) * mask_3d.clone();
        let h2 = self.block2.forward(h1, &attn_bias_4d) * mask_3d.clone();
        let h3 = self.block3.forward(h2, &attn_bias_4d) * mask_3d.clone();
        let h_out = self.final_norm.forward(h3) * mask_3d;

        // Sentence pooling: 0.5 * [CLS] + 0.5 * masked_mean(tokens 1..L).
        let cls_h = h_out
            .clone()
            .slice([0..b, 0..1, 0..self.d_model])
            .reshape([b, self.d_model]);
        let sent_h = if l > 1 {
            let tok_h = h_out.clone().slice([0..b, 1..l, 0..self.d_model]);
            let tok_m = batch.mask.clone().slice([0..b, 1..l]).reshape([b, l - 1, 1]);
            let denom = tok_m.clone().sum_dim(1).clamp_min(1.0).reshape([b, 1]);
            let mean_h = (tok_h * tok_m).sum_dim(1).reshape([b, self.d_model]) / denom;
            cls_h.mul_scalar(0.5) + mean_h.mul_scalar(0.5)
        } else {
            cls_h
        };
        (sent_h, h_out)
    }

    /// Forward pass returning `(sent_unit [B, dim], sent_raw [B, dim], tok_unit [B, L, dim], tok_raw [B, L, dim])`.
    pub fn forward_full(
        &self,
        batch: &ContextualTextBatch,
    ) -> (Tensor<2>, Tensor<2>, Tensor<3>, Tensor<3>) {
        let (sent_h, h_out) = self.encode_backbone(batch);
        let sent_raw = self.sent_proj.forward(sent_h);
        let sent_unit = l2_normalize_rows(sent_raw.clone(), self.dim);

        let tok_raw = self.tok_proj.forward(h_out); // [B, L, dim]
        let tok_norm = tok_raw
            .clone()
            .square()
            .sum_dim(2)
            .clamp_min(1e-8)
            .sqrt()
            .repeat_dim(2, self.dim);
        let tok_unit = tok_raw.clone() / tok_norm;

        (sent_unit, sent_raw, tok_unit, tok_raw)
    }

    /// Forward pass returning unit-normalized token states `[B, L, dim]` with autodiff detached
    /// after `block1`, so gradients flow ONLY into the top 2 transformer blocks (`block2`, `block3`),
    /// `final_norm`, and `tok_proj` (`P0-D` / `M122` joint `SenseHead` training hook).
    ///
    /// Runs frozen embeddings and `block1` strictly on `without_autodiff()` (via `.valid()`) so
    /// zero orphaned forward autodiff tape nodes leak across steps (`M123-9` — `.detach()` alone
    /// kept the detached `block1` tape alive until OOM on both Strix Halo and Colab L4).
    pub fn encode_tokens_joint_top2(&self, batch: &ContextualTextBatch) -> Tensor<3> {
        let [b, l] = batch.word_ids.dims();
        let device = batch.word_ids.device();
        let infer_dev = device.clone().without_autodiff();

        let word_ids_i = batch.word_ids.clone().to_device(&infer_dev);
        let stem_ids_i = batch.stem_ids.clone().to_device(&infer_dev);
        let suf_ids_i = batch.suf_ids.clone().to_device(&infer_dev);
        let mask_i = batch.mask.clone().to_device(&infer_dev);

        let token_embed_v = self.token_embed.valid();
        let w_emb = token_embed_v.forward(word_ids_i);
        let s_mask = stem_ids_i
            .clone()
            .greater_elem(0)
            .float()
            .reshape([b, l, 1]);
        let s_emb = token_embed_v.forward(stem_ids_i) * s_mask.mul_scalar(0.40);
        let f_mask = suf_ids_i
            .clone()
            .greater_elem(0)
            .float()
            .reshape([b, l, 1]);
        let f_emb = token_embed_v.forward(suf_ids_i) * f_mask.mul_scalar(0.30);

        let pos_idx: Vec<i32> = (0..l as i32).collect();
        let pos_t = Tensor::<2, Int>::from_data(TensorData::new(pos_idx, [1, l]), &infer_dev);
        let p_emb = self.pos_embed.valid().forward(pos_t);

        let mask_3d_i = mask_i.clone().reshape([b, l, 1]);
        let base_emb = w_emb + s_emb + f_emb + p_emb;
        let x0 = if let Some(ref lv) = batch.lex_vecs {
            let lv_i = lv.clone().to_device(&infer_dev);
            let l_emb = self
                .lex_norm
                .valid()
                .forward(self.lex_proj.valid().forward(lv_i));
            (base_emb + l_emb) * mask_3d_i.clone()
        } else {
            base_emb * mask_3d_i.clone()
        };

        let inv_mask = Tensor::<2>::ones([b, l], &infer_dev) - mask_i;
        let attn_bias_i = inv_mask.mul_scalar(-1.0e4).reshape([b, 1, 1, l]);

        // Run frozen block1 with zero autodiff nodes, then lift outputs onto `device`.
        let h1_i = self.block1.valid().forward(x0, &attn_bias_i) * mask_3d_i.clone();
        let h1 = h1_i.to_device(&device);
        let mask_3d = mask_3d_i.to_device(&device);
        let attn_bias_4d = attn_bias_i.to_device(&device);

        let h2 = self.block2.forward(h1, &attn_bias_4d) * mask_3d.clone();
        let h3 = self.block3.forward(h2, &attn_bias_4d) * mask_3d.clone();
        let h_out = self.final_norm.forward(h3) * mask_3d;

        let tok_raw = self.tok_proj.forward(h_out);
        let tok_norm = tok_raw
            .clone()
            .square()
            .sum_dim(2)
            .clamp_min(1e-8)
            .sqrt()
            .repeat_dim(2, self.dim);
        tok_raw / tok_norm
    }

    /// Forward pass through the decoupled vision-aligned caption head (`vis_proj`), returning
    /// `(vis_unit [B, dim], vis_raw [B, dim])`.
    pub fn forward_vis_sentence(&self, batch: &ContextualTextBatch) -> (Tensor<2>, Tensor<2>) {
        let (sent_h, _) = self.encode_backbone(batch);
        let vis_raw = self.vis_proj.forward(sent_h);
        let vis_unit = l2_normalize_rows(vis_raw.clone(), self.dim);
        (vis_unit, vis_raw)
    }

    /// Single-backbone forward pass returning both unit-normalized `(sent_unit, vis_unit)` (`M56`),
    /// avoiding duplicate Transformer backbone evaluation during anchor replay.
    pub fn forward_sent_and_vis(&self, batch: &ContextualTextBatch) -> (Tensor<2>, Tensor<2>) {
        let (sent_h, _) = self.encode_backbone(batch);
        let sent_raw = self.sent_proj.forward(sent_h.clone());
        let vis_raw = self.vis_proj.forward(sent_h);
        (
            l2_normalize_rows(sent_raw, self.dim),
            l2_normalize_rows(vis_raw, self.dim),
        )
    }

    /// Encodes captions in chunks into unit-normalized `dim`-d vision-aligned vectors via `vis_proj`
    /// using ConceptNet-grounded lexical token vectors from `lookup`.
    pub fn encode_vis_sentences_with_lookup<'a, F>(
        &self,
        texts: &[String],
        lookup: F,
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, GroundingError>
    where
        F: Fn(&str) -> Option<&'a [f32]>,
    {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let infer_dev = device.clone().without_autodiff();
        let mut out = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(128) {
            let items: Vec<(Vec<String>, Option<usize>)> = chunk
                .iter()
                .map(|s| (tokenize_ordered_words(s), None))
                .collect();
            let batch = build_contextual_text_batch_trimmed_with_lex(
                &items,
                self.dim,
                &lookup,
                &infer_dev,
            );
            let (vis_unit, _) = self.forward_vis_sentence(&batch);
            let flat = vis_unit
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
            for row in flat.chunks_exact(self.dim) {
                out.push(row.to_vec());
            }
        }
        Ok(out)
    }

    /// Encodes raw strings in chunks into unit-normalized `dim`-d sentence vectors.
    pub fn encode_sentences(
        &self,
        texts: &[String],
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, GroundingError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let infer_dev = device.clone().without_autodiff();
        let mut out = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(128) {
            let items: Vec<(Vec<String>, Option<usize>)> = chunk
                .iter()
                .map(|s| (tokenize_ordered_words(s), None))
                .collect();
            let batch = build_contextual_text_batch_trimmed(&items, &infer_dev);
            let (sent_unit, _, _, _) = self.forward_full(&batch);
            let flat = sent_unit
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
            for row in flat.chunks_exact(self.dim) {
                out.push(row.to_vec());
            }
        }
        Ok(out)
    }

    /// Encodes contextual per-token vectors at each `(tokens, target_idx)` position (`mask_target`
    /// replaces `target_idx` with `[MASK]` for pure contextual prediction).
    pub fn encode_target_positions(
        &self,
        pairs: &[(Vec<String>, usize)],
        mask_target: bool,
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, GroundingError> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let infer_dev = device.clone().without_autodiff();
        let mut out = Vec::with_capacity(pairs.len());
        for chunk in pairs.chunks(128) {
            let items: Vec<(Vec<String>, Option<usize>)> = chunk
                .iter()
                .map(|(toks, idx)| {
                    let clamped = (*idx).min(CTX_MAX_SEQ_LEN.saturating_sub(1));
                    (toks.clone(), mask_target.then_some(clamped))
                })
                .collect();
            let batch = build_contextual_text_batch_trimmed(&items, &infer_dev);
            let actual_seq = batch.word_ids.dims()[1];
            let (_, _, tok_unit, _) = self.forward_full(&batch);
            let flat = tok_unit
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
            let stride = actual_seq * self.dim;
            let max_pos = actual_seq.saturating_sub(2);
            for (row_idx, (_, tgt_idx)) in chunk.iter().enumerate() {
                let pos = (*tgt_idx).min(max_pos) + 1;
                let off = row_idx * stride + pos * self.dim;
                out.push(flat[off..off + self.dim].to_vec());
            }
        }
        Ok(out)
    }

    /// Encodes raw strings in chunks into unit-normalized `dim`-d sentence vectors using
    /// ConceptNet-grounded lexical token vectors from `lookup`.
    pub fn encode_sentences_with_lookup<'a, F>(
        &self,
        texts: &[String],
        lookup: F,
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, GroundingError>
    where
        F: Fn(&str) -> Option<&'a [f32]>,
    {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let infer_dev = device.clone().without_autodiff();
        let mut out = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(128) {
            let items: Vec<(Vec<String>, Option<usize>)> = chunk
                .iter()
                .map(|s| (tokenize_ordered_words(s), None))
                .collect();
            let batch = build_contextual_text_batch_trimmed_with_lex(
                &items,
                self.dim,
                &lookup,
                &infer_dev,
            );
            let (sent_unit, _, _, _) = self.forward_full(&batch);
            let flat = sent_unit
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
            for row in flat.chunks_exact(self.dim) {
                out.push(row.to_vec());
            }
        }
        Ok(out)
    }

    /// Encodes contextual per-token vectors at each `(tokens, target_idx)` position using
    /// ConceptNet-grounded lexical token vectors from `lookup` (strictly zeroing `lex_vecs`
    /// at `target_idx` whenever `mask_target == true`).
    pub fn encode_target_positions_with_lookup<'a, F>(
        &self,
        pairs: &[(Vec<String>, usize)],
        mask_target: bool,
        lookup: F,
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, GroundingError>
    where
        F: Fn(&str) -> Option<&'a [f32]>,
    {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let infer_dev = device.clone().without_autodiff();
        let mut out = Vec::with_capacity(pairs.len());
        for chunk in pairs.chunks(128) {
            let items: Vec<(Vec<String>, Option<usize>)> = chunk
                .iter()
                .map(|(toks, idx)| {
                    let clamped = (*idx).min(CTX_MAX_SEQ_LEN.saturating_sub(1));
                    (toks.clone(), mask_target.then_some(clamped))
                })
                .collect();
            let batch = build_contextual_text_batch_trimmed_with_lex(
                &items,
                self.dim,
                &lookup,
                &infer_dev,
            );
            let actual_seq = batch.word_ids.dims()[1];
            let (_, _, tok_unit, _) = self.forward_full(&batch);
            let flat = tok_unit
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
            let stride = actual_seq * self.dim;
            let max_pos = actual_seq.saturating_sub(2);
            for (row_idx, (_, tgt_idx)) in chunk.iter().enumerate() {
                let pos = (*tgt_idx).min(max_pos) + 1;
                let off = row_idx * stride + pos * self.dim;
                out.push(flat[off..off + self.dim].to_vec());
            }
        }
        Ok(out)
    }

    /// Computes self-supervised Plane-1 Text-JEPA masked-token predictive coherence for each
    /// sentence: mean cosine similarity between the masked `tok_proj` prediction and the
    /// grounded lexical vector of each content token (up to `5` tokens per sentence).
    pub fn compute_jepa_coherence_batch<'a, F>(
        &self,
        texts: &[String],
        lookup: F,
        device: &Device,
    ) -> Result<Vec<f32>, GroundingError>
    where
        F: Fn(&str) -> Option<&'a [f32]>,
    {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut pairs: Vec<(Vec<String>, usize)> = Vec::new();
        let mut meta: Vec<(usize, Vec<f32>)> = Vec::new();

        for (sent_idx, text) in texts.iter().enumerate() {
            let toks = tokenize_ordered_words(text);
            let mut added = 0usize;
            for (pos, tok) in toks.iter().take(CTX_MAX_SEQ_LEN).enumerate() {
                if added >= 5 {
                    break;
                }
                if tok.len() < 3
                    || matches!(
                        tok.as_str(),
                        "the" | "and" | "for" | "with" | "that" | "this" | "from" | "are" | "was"
                            | "were" | "have" | "has" | "had" | "not" | "but" | "his" | "her"
                            | "their" | "they" | "she" | "him" | "you" | "your" | "our" | "its"
                    )
                {
                    continue;
                }
                if let Some(v) = lookup_with_morph(tok, &lookup) {
                    if v.len() == self.dim {
                        pairs.push((toks.clone(), pos));
                        meta.push((sent_idx, v.to_vec()));
                        added += 1;
                    }
                }
            }
        }

        let mut sums = vec![0.0f32; texts.len()];
        let mut cnts = vec![0usize; texts.len()];
        if !pairs.is_empty() {
            let preds = self.encode_target_positions_with_lookup(&pairs, true, &lookup, device)?;
            for (pred, (sent_idx, tgt)) in preds.iter().zip(meta.iter()) {
                let cos = neuroaxis_core::cosine_similarity(pred, tgt);
                sums[*sent_idx] += cos;
                cnts[*sent_idx] += 1;
            }
        }
        Ok(sums
            .into_iter()
            .zip(cnts)
            .map(|(s, c)| if c > 0 { s / (c as f32) } else { 0.0 })
            .collect())
    }

    /// Computes contrastive choice-span Text-JEPA cloze coherence (`M53a`): packs a
    /// `<= CTX_MAX_SEQ_LEN` window guaranteed to keep `target_span_tokens` intact (surrounded by
    /// the tail of `prefix_tokens` and head of `suffix_tokens`), masks up to `5` content tokens
    /// strictly inside `target_span_tokens`, and returns mean `cos(tok_pred, lex_vec)` per item.
    pub fn compute_span_cloze_coherence_batch<'a, F>(
        &self,
        items: &[(Vec<String>, Vec<String>, Vec<String>)],
        lookup: F,
        device: &Device,
    ) -> Result<Vec<f32>, GroundingError>
    where
        F: Fn(&str) -> Option<&'a [f32]>,
    {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut pairs: Vec<(Vec<String>, usize)> = Vec::new();
        let mut meta: Vec<(usize, Vec<f32>)> = Vec::new();

        for (item_idx, (prefix, target, suffix)) in items.iter().enumerate() {
            let tgt_len = target.len().min(24);
            if tgt_len == 0 {
                continue;
            }
            let rem = CTX_MAX_SEQ_LEN.saturating_sub(tgt_len);
            let suf_take = suffix.len().min(rem / 2);
            let pre_take = prefix.len().min(rem.saturating_sub(suf_take));
            let pre_slice = &prefix[prefix.len().saturating_sub(pre_take)..];
            let tgt_slice = &target[..tgt_len];
            let suf_slice = &suffix[..suf_take];

            let mut win = Vec::with_capacity(pre_slice.len() + tgt_slice.len() + suf_slice.len());
            win.extend(pre_slice.iter().cloned());
            let tgt_start = win.len();
            win.extend(tgt_slice.iter().cloned());
            let tgt_end = win.len();
            win.extend(suf_slice.iter().cloned());

            let mut added = 0usize;
            for pos in tgt_start..tgt_end {
                if added >= 5 {
                    break;
                }
                let tok = &win[pos];
                if tok.len() < 3
                    || matches!(
                        tok.as_str(),
                        "the" | "and" | "for" | "with" | "that" | "this" | "from" | "are" | "was"
                            | "were" | "have" | "has" | "had" | "not" | "but" | "his" | "her"
                            | "their" | "they" | "she" | "him" | "you" | "your" | "our" | "its"
                    )
                {
                    continue;
                }
                if let Some(v) = lookup_with_morph(tok, &lookup) {
                    if v.len() == self.dim {
                        pairs.push((win.clone(), pos));
                        meta.push((item_idx, v.to_vec()));
                        added += 1;
                    }
                }
            }
        }

        let mut sums = vec![0.0f32; items.len()];
        let mut cnts = vec![0usize; items.len()];
        if !pairs.is_empty() {
            let preds = self.encode_target_positions_with_lookup(&pairs, true, &lookup, device)?;
            for (pred, (item_idx, tgt)) in preds.iter().zip(meta.iter()) {
                sums[*item_idx] += neuroaxis_core::cosine_similarity(pred, tgt);
                cnts[*item_idx] += 1;
            }
        }
        Ok(sums
            .into_iter()
            .zip(cnts)
            .map(|(s, c)| if c > 0 { s / (c as f32) } else { 0.0 })
            .collect())
    }

    /// Fill-in-the-blank contextual coreference + lexical cloze + post-blank predicate cloze
    /// (`M53a`, e.g. WinoGrande). Operates strictly via `ContextualTextEncoder` self-attention
    /// without any proper-name dictionary.
    pub fn compute_fill_in_blank_coref_batch<'a, F>(
        &self,
        items: &[(Vec<String>, Vec<String>, Vec<String>)],
        lookup: F,
        device: &Device,
    ) -> Result<Vec<f32>, GroundingError>
    where
        F: Fn(&str) -> Option<&'a [f32]>,
    {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let infer_dev = device.clone().without_autodiff();
        let mut ant_scores: Vec<Option<f32>> = vec![None; items.len()];
        let mut lex_scores: Vec<Option<f32>> = vec![None; items.len()];
        let mut post_items: Vec<(Vec<String>, Vec<String>, Vec<String>)> =
            Vec::with_capacity(items.len());

        // Prepare centered [MASK]-at-blank windows and post-blank predicate cloze items.
        let mut masked_windows: Vec<(Vec<String>, Option<usize>, usize)> =
            Vec::with_capacity(items.len());
        let mut pre_slices: Vec<Vec<String>> = Vec::with_capacity(items.len());
        let rem = CTX_MAX_SEQ_LEN.saturating_sub(1);
        for (prefix, choice, suffix) in items {
            let suf_take = suffix.len().min(rem / 2);
            let pre_take = prefix.len().min(rem.saturating_sub(suf_take));
            let pre_slice = prefix[prefix.len().saturating_sub(pre_take)..].to_vec();
            let suf_slice = &suffix[..suf_take];
            let blank_pos = pre_slice.len();
            let mut win = Vec::with_capacity(pre_slice.len() + 1 + suf_slice.len());
            win.extend(pre_slice.iter().cloned());
            win.push("_".to_string());
            win.extend(suf_slice.iter().cloned());
            masked_windows.push((win, Some(blank_pos), blank_pos));

            let mut sub_pre = pre_slice.clone();
            sub_pre.extend(choice.iter().take(4).cloned());
            let suf_target: Vec<String> = suf_slice.iter().take(6).cloned().collect();
            post_items.push((sub_pre, suf_target, Vec::new()));
            pre_slices.push(pre_slice);
        }

        for (chunk_idx, chunk) in masked_windows.chunks(128).enumerate() {
            let base = chunk_idx * 128;
            let batch_items: Vec<(Vec<String>, Option<usize>)> =
                chunk.iter().map(|(w, m, _)| (w.clone(), *m)).collect();
            let batch = build_contextual_text_batch_trimmed_with_lex(
                &batch_items,
                self.dim,
                &lookup,
                &infer_dev,
            );
            let actual_seq = batch.word_ids.dims()[1];
            let stride = actual_seq * self.dim;
            let (_, _, tok_unit, _) = self.forward_full(&batch);
            let flat = tok_unit
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?;

            for (row_i, (_, _, blank_pos)) in chunk.iter().enumerate() {
                let global_i = base + row_i;
                let choice = &items[global_i].1;
                let pre = &pre_slices[global_i];
                let b_off = row_i * stride + (*blank_pos + 1) * self.dim;
                let h_blank = &flat[b_off..b_off + self.dim];

                // 1. Antecedent-to-blank contextual self-attention cosine
                let mut best_ant: Option<f32> = None;
                for (p_idx, p_tok) in pre.iter().enumerate() {
                    if choice.iter().any(|ct| ct.eq_ignore_ascii_case(p_tok)) {
                        let a_off = row_i * stride + (p_idx + 1) * self.dim;
                        let cos =
                            neuroaxis_core::cosine_similarity(h_blank, &flat[a_off..a_off + self.dim]);
                        if best_ant.is_none_or(|b| cos > b) {
                            best_ant = Some(cos);
                        }
                    }
                }
                ant_scores[global_i] = best_ant;

                // 2. Blank lexical cloze cosine (for common nouns grounded in ConceptNet)
                let mut l_sum = 0.0_f32;
                let mut l_cnt = 0usize;
                for c_tok in choice {
                    if c_tok.len() < 3 {
                        continue;
                    }
                    if let Some(v) = lookup_with_morph(c_tok, &lookup) {
                        if v.len() == self.dim {
                            l_sum += neuroaxis_core::cosine_similarity(h_blank, v);
                            l_cnt += 1;
                        }
                    }
                }
                if l_cnt > 0 {
                    lex_scores[global_i] = Some(l_sum / (l_cnt as f32));
                }
            }
        }

        // 3. Post-blank predicate predictability when substituting choice into blank
        let post_scores = self.compute_span_cloze_coherence_batch(&post_items, &lookup, device)?;

        let mut out = Vec::with_capacity(items.len());
        for i in 0..items.len() {
            let mut w_sum = 0.0_f32;
            let mut acc = 0.0_f32;
            if let Some(a) = ant_scores[i] {
                acc += 0.45 * a;
                w_sum += 0.45;
            }
            if let Some(l) = lex_scores[i] {
                acc += 0.30 * l;
                w_sum += 0.30;
            }
            if post_scores[i].abs() > 1e-6 {
                acc += 0.25 * post_scores[i];
                w_sum += 0.25;
            }
            out.push(if w_sum > 0.0 { acc / w_sum } else { 0.0 });
        }
        Ok(out)
    }

    /// Encodes contextualized per-token `tok_unit` (`dim`-d) vectors for each sentence (`M53a`),
    /// optionally keeping the tail `CTX_MAX_SEQ_LEN` tokens (`keep_tail = true`) so long question
    /// tails are preserved for late-interaction MaxSim alignment.
    pub fn encode_token_embeddings_with_lookup<'a, F>(
        &self,
        texts: &[String],
        keep_tail: bool,
        lookup: F,
        device: &Device,
    ) -> Result<Vec<TokenEmbeddingSeq>, GroundingError>
    where
        F: Fn(&str) -> Option<&'a [f32]>,
    {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let infer_dev = device.clone().without_autodiff();
        let mut out = Vec::with_capacity(texts.len());

        for chunk in texts.chunks(128) {
            let items: Vec<(Vec<String>, Option<usize>)> = chunk
                .iter()
                .map(|s| {
                    let mut toks = tokenize_ordered_words(s);
                    if toks.len() > CTX_MAX_SEQ_LEN {
                        if keep_tail {
                            let drop = toks.len() - CTX_MAX_SEQ_LEN;
                            toks.drain(0..drop);
                        } else {
                            toks.truncate(CTX_MAX_SEQ_LEN);
                        }
                    }
                    (toks, None)
                })
                .collect();
            let batch = build_contextual_text_batch_trimmed_with_lex(
                &items,
                self.dim,
                &lookup,
                &infer_dev,
            );
            let actual_seq = batch.word_ids.dims()[1];
            let stride = actual_seq * self.dim;
            let (_, _, tok_unit, _) = self.forward_full(&batch);
            let flat = tok_unit
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?;

            for (row_idx, (toks, _)) in items.iter().enumerate() {
                let mut seq_out = Vec::with_capacity(toks.len());
                for (pos, tok) in toks.iter().enumerate() {
                    let off = row_idx * stride + (pos + 1) * self.dim;
                    seq_out.push((tok.clone(), flat[off..off + self.dim].to_vec()));
                }
                out.push(seq_out);
            }
        }
        Ok(out)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), GroundingError> {
        crate::save_module_checkpoint_fp32(self, path).map_err(GroundingError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, GroundingError> {
        let record = ModuleRecord::load(path)
            .map_err(|e| GroundingError::Store(e.to_string()))?
            .cast_to_module_dtype();
        let target_pos_dims = self.pos_embed.weight.dims();
        let target_seq = target_pos_dims[0];
        let d_model = target_pos_dims[1];
        let vocab_buckets = self.token_embed.weight.dims()[0];
        let n_heads = self.block1.n_heads;
        let d_ff = self.block1.ff1.weight.dims()[1];
        let dim = self.dim;
        let device = self.pos_embed.weight.device();

        match self.clone().try_load_record(record) {
            Ok(loaded) => Ok(loaded),
            Err(first_err) if target_seq > 33 => {
                // Backwards-compatible auto-upgrade from legacy 32-token M50 checkpoints (`M56`):
                // copy all Transformer/head weights bit-for-bit and extend `pos_embed[33..]`
                // with a smooth decayed sinusoidal continuation anchored to `pos_embed[32]`.
                let legacy_cfg = ContextualTextConfig {
                    dim,
                    d_model,
                    n_heads,
                    d_ff,
                    max_seq_len: 32,
                    vocab_buckets,
                };
                let legacy_record = ModuleRecord::load(path)
                    .map_err(|e| GroundingError::Store(e.to_string()))?
                    .cast_to_module_dtype();
                let legacy = ContextualTextEncoder::new(&legacy_cfg, &device)
                    .try_load_record(legacy_record)
                    .map_err(|_| GroundingError::Store(first_err.to_string()))?;

                let legacy_pos = legacy
                    .pos_embed
                    .weight
                    .val()
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
                let legacy_seq = 33usize;
                if legacy_pos.len() != legacy_seq * d_model {
                    return Err(GroundingError::Store(first_err.to_string()));
                }

                let row32 = &legacy_pos[(legacy_seq - 1) * d_model..legacy_seq * d_model];
                let row32_rms = (row32.iter().map(|v| v * v).sum::<f32>()
                    / (d_model.max(1) as f32))
                    .sqrt()
                    .max(0.02);

                let mut new_pos = vec![0.0f32; target_seq * d_model];
                new_pos[..legacy_pos.len()].copy_from_slice(&legacy_pos);
                for pos in legacy_seq..target_seq {
                    let rel = (pos - legacy_seq + 1) as f32;
                    let off = pos * d_model;
                    for j in 0..d_model {
                        let pair = (j / 2) as f32;
                        let freq = 1.0f32 / (10000.0f32).powf((2.0 * pair) / (d_model as f32));
                        let angle = rel * freq;
                        let wave = if j % 2 == 0 { angle.sin() } else { angle.cos() };
                        new_pos[off + j] = 0.80 * row32[j] + 0.20 * row32_rms * wave;
                    }
                }

                let mut upgraded = self;
                upgraded.token_embed = legacy.token_embed;
                upgraded.lex_proj = legacy.lex_proj;
                upgraded.lex_norm = legacy.lex_norm;
                upgraded.block1 = legacy.block1;
                upgraded.block2 = legacy.block2;
                upgraded.block3 = legacy.block3;
                upgraded.final_norm = legacy.final_norm;
                upgraded.sent_proj = legacy.sent_proj;
                upgraded.tok_proj = legacy.tok_proj;
                upgraded.vis_proj = legacy.vis_proj;
                upgraded.pos_embed.weight = burn::module::Param::from_tensor(
                    Tensor::<2>::from_data(TensorData::new(new_pos, [target_seq, d_model]), &device),
                );
                Ok(upgraded)
            }
            Err(first_err) => Err(GroundingError::Store(first_err.to_string())),
        }
    }

    pub fn save_meta(path: &Path, meta: &ContextualTextMeta) -> Result<(), GroundingError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| GroundingError::Store(format!("failed creating dir: {e}")))?;
        }
        let json = serde_json::to_string_pretty(meta)
            .map_err(|e| GroundingError::Store(format!("meta serialize error: {e}")))?;
        let tmp = path.with_extension("meta.json.tmp");
        let mut f = File::create(&tmp)
            .map_err(|e| GroundingError::Store(format!("meta create error: {e}")))?;
        f.write_all(json.as_bytes())
            .map_err(|e| GroundingError::Store(format!("meta write error: {e}")))?;
        f.sync_data()
            .map_err(|e| GroundingError::Store(format!("meta sync error: {e}")))?;
        fs::rename(&tmp, path)
            .map_err(|e| GroundingError::Store(format!("meta rename error: {e}")))
    }

    pub fn load_meta(path: &Path) -> Option<ContextualTextMeta> {
        let raw = fs::read_to_string(path).ok()?;
        serde_json::from_str(&raw).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::cosine_similarity;

    #[test]
    fn contextual_text_encoder_forward_order_sensitivity_and_checkpoint_roundtrip() {
        let device = Device::flex();
        device.seed(41);
        let cfg = ContextualTextConfig::for_dim(64);
        let enc = ContextualTextEncoder::new(&cfg, &device);

        let sents = vec![
            "a red dog next to a blue car".to_string(),
            "a blue dog next to a red car".to_string(),
            "".to_string(),
            "a red dog next to a blue car".to_string(),
        ];
        let vecs = enc.encode_sentences(&sents, &device).expect("encode sentences");
        assert_eq!(vecs.len(), 4);
        for v in &vecs {
            assert_eq!(v.len(), 64);
            assert!(v.iter().all(|x| x.is_finite()));
        }
        assert!(cosine_similarity(&vecs[0], &vecs[3]) > 0.9999);
        let swap_cos = cosine_similarity(&vecs[0], &vecs[1]);
        assert!(
            swap_cos < 0.9995,
            "expected self-attention to separate swapped attributes (got cos={swap_cos})"
        );

        let tok_pairs = vec![
            (
                tokenize_ordered_words("the fisherman sat on the bank of the river"),
                5usize,
            ),
            (
                tokenize_ordered_words("she deposited money at the bank downtown"),
                5usize,
            ),
        ];
        let masked_vecs = enc
            .encode_target_positions(&tok_pairs, true, &device)
            .expect("encode masked targets");
        assert_eq!(masked_vecs.len(), 2);
        let masked_cos = cosine_similarity(&masked_vecs[0], &masked_vecs[1]);
        assert!(
            masked_cos < 0.9995,
            "expected distinct contextual target vectors for distinct contexts (got cos={masked_cos})"
        );

        let vis_vecs = enc
            .encode_vis_sentences_with_lookup(&sents[..2], |_| None, &device)
            .expect("encode vis sentences");
        assert_eq!(vis_vecs.len(), 2);
        assert!(vis_vecs[0].iter().all(|x| x.is_finite()));

        let ckpt = std::env::temp_dir().join(format!("neuroaxis_ctx_text_{}.bpk", std::process::id()));
        let meta_p = contextual_text_meta_path(&ckpt);
        enc.save_checkpoint(&ckpt).expect("save ctx ckpt");
        let meta = ContextualTextMeta {
            dim: 64,
            wic_same_threshold: 0.47,
            ..Default::default()
        };
        ContextualTextEncoder::save_meta(&meta_p, &meta).expect("save meta");

        let reloaded = ContextualTextEncoder::new(&cfg, &device)
            .load_checkpoint(&ckpt)
            .expect("load ctx ckpt");
        let loaded_meta = ContextualTextEncoder::load_meta(&meta_p).expect("load meta");
        assert!((loaded_meta.wic_same_threshold - 0.47).abs() < 1e-6);

        let vecs2 = reloaded
            .encode_sentences(&sents[..2], &device)
            .expect("reloaded encode");
        for (a, b) in vecs[0].iter().zip(vecs2[0].iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        let _ = fs::remove_file(&ckpt);
        let _ = fs::remove_file(&meta_p);
    }

    #[test]
    fn span_cloze_fill_in_blank_and_token_embeddings_preserve_long_prompt_tails() {
        use std::collections::HashMap;
        use neuroaxis_core::deterministic_unit_vec;

        let device = Device::flex();
        device.seed(53);
        let cfg = ContextualTextConfig::for_dim(64);
        let enc = ContextualTextEncoder::new(&cfg, &device);

        let mut lut: HashMap<String, Vec<f32>> = HashMap::new();
        for (i, w) in ["paper", "strips", "jeans", "material", "easier", "cases", "bedding"]
            .iter()
            .enumerate()
        {
            lut.insert((*w).to_string(), deterministic_unit_vec(700 + i as u64, 64));
        }
        let lookup = |w: &str| lut.get(w).map(Vec::as_slice);

        // Prefix > 32 tokens: target span must NOT be truncated
        let long_prefix: Vec<String> = (0..40).map(|i| format!("word{i}")).collect();
        let items = vec![
            (
                long_prefix.clone(),
                vec!["paper".to_string(), "strips".to_string()],
                vec!["bedding".to_string()],
            ),
            (
                long_prefix,
                vec!["jeans".to_string(), "material".to_string()],
                vec!["bedding".to_string()],
            ),
        ];
        let cloze = enc
            .compute_span_cloze_coherence_batch(&items, lookup, &device)
            .expect("span cloze");
        assert_eq!(cloze.len(), 2);
        assert!(cloze.iter().all(|v| v.is_finite()));
        assert!((cloze[0] - cloze[1]).abs() > 1e-6);

        let fib_items = vec![
            (
                tokenize_ordered_words("sarah was a much better surgeon than maria so"),
                vec!["sarah".to_string()],
                tokenize_ordered_words("always got the easier cases"),
            ),
            (
                tokenize_ordered_words("sarah was a much better surgeon than maria so"),
                vec!["maria".to_string()],
                tokenize_ordered_words("always got the easier cases"),
            ),
        ];
        let fib = enc
            .compute_fill_in_blank_coref_batch(&fib_items, lookup, &device)
            .expect("fill in blank coref");
        assert_eq!(fib.len(), 2);
        assert!(fib.iter().all(|v| v.is_finite()));

        let tok_embs = enc
            .encode_token_embeddings_with_lookup(
                &["a very long prompt ending with paper strips".to_string()],
                true,
                lookup,
                &device,
            )
            .expect("tok embs");
        assert_eq!(tok_embs.len(), 1);
        assert_eq!(tok_embs[0].last().map(|(t, _)| t.as_str()), Some("strips"));
    }

    #[test]
    fn legacy_32_to_128_checkpoint_upgrade_preserves_short_parity_and_handles_long_sequences() {
        let device = Device::flex();
        device.seed(56);
        let mut legacy_cfg = ContextualTextConfig::for_dim(64);
        legacy_cfg.max_seq_len = 32;
        let legacy = ContextualTextEncoder::new(&legacy_cfg, &device);

        let short_sents = vec![
            "a red dog next to a blue car".to_string(),
            "the river flows through the green valley".to_string(),
        ];
        let legacy_vecs = legacy
            .encode_sentences(&short_sents, &device)
            .expect("legacy encode");

        let ckpt = std::env::temp_dir().join(format!(
            "neuroaxis_ctx_legacy32_to_128_{}.bpk",
            std::process::id()
        ));
        legacy.save_checkpoint(&ckpt).expect("save legacy");

        let v128_cfg = ContextualTextConfig::for_dim(64);
        assert_eq!(v128_cfg.max_seq_len, 128);
        let upgraded = ContextualTextEncoder::new(&v128_cfg, &device)
            .load_checkpoint(&ckpt)
            .expect("auto-upgrade legacy 32 -> 128");

        let upgraded_vecs = upgraded
            .encode_sentences(&short_sents, &device)
            .expect("upgraded short encode");
        for (a, b) in legacy_vecs.iter().zip(upgraded_vecs.iter()) {
            let cos = cosine_similarity(a, b);
            assert!(
                cos > 0.9999,
                "expected >0.9999 parity on <=32 tokens after 32->128 upgrade, got {cos}"
            );
        }

        // 96-token passages differing only around token 80 must be finite, non-truncated,
        // and order-sensitive at tail positions (>32).
        let prefix: Vec<String> = (0..75).map(|i| format!("token{i}")).collect();
        let long_a = format!(
            "{} the red fox chased the blue bird swiftly across the valley",
            prefix.join(" ")
        );
        let long_b = format!(
            "{} a heavy metal anchor sank deeply into the cold dark ocean",
            prefix.join(" ")
        );
        let long_vecs = upgraded
            .encode_sentences(&[long_a.clone(), long_b], &device)
            .expect("encode 96-token sentences");
        assert_eq!(long_vecs.len(), 2);
        assert!(long_vecs[0].iter().all(|v| v.is_finite()));
        assert!(long_vecs[1].iter().all(|v| v.is_finite()));
        let long_cos = cosine_similarity(&long_vecs[0], &long_vecs[1]);
        assert!(
            long_cos < 0.999,
            "expected 96-token passages differing past token 75 to be distinguishable (got cos={long_cos})"
        );
        let long_swap = format!(
            "{} the blue fox chased the red bird swiftly across the valley",
            prefix.join(" ")
        );
        let tail_toks = upgraded
            .encode_target_positions(
                &[
                    (tokenize_ordered_words(&long_a), 76),
                    (tokenize_ordered_words(&long_swap), 76),
                ],
                false,
                &device,
            )
            .expect("encode tail target positions");
        let tail_cos = cosine_similarity(&tail_toks[0], &tail_toks[1]);
        assert!(
            tail_cos < 0.999,
            "expected tail token position 76 to reflect local swap past token 32 (got cos={tail_cos})"
        );
        let _ = fs::remove_file(&ckpt);
    }

    #[test]
    fn contextual_batch_lowercases_unicode_tokens_for_lex_lookup() {
        let device = Device::flex();
        let dim = 16usize;
        let v = vec![0.25f32; dim];
        let items = vec![(vec!["Árvore".to_string(), "alta".to_string()], None)];
        let batch = build_contextual_text_batch_trimmed_with_lex(
            &items,
            dim,
            |w| (w == "árvore").then_some(v.as_slice()),
            &device,
        );
        let lex = batch
            .lex_vecs
            .expect("lex_vecs")
            .into_data()
            .try_to_vec::<f32>()
            .expect("read lex");
        // Row 0, position 0 is [CLS]; position 1 is "Árvore".
        assert!((lex[dim] - 0.25).abs() < 1e-6);
        assert_eq!(lex[2 * dim], 0.0);
    }
}
