//! `M146-1`: `ContextualTextEncoderV2` (`6L`, `16,384`-BPE, `1D-RoPE`, `SwiGLU`, `top4_mean_lin_v4`).
//!
//! Clean permissive replacement for the legacy `16,384`-hash 3L text encoder and standalone
//! `SenseHead`:
//! - Exact invertible `RealizerBpeTokenizer` (`PAD=0, BOS=1, EOS=2, MASK=8`)
//! - 6 Pre-RMSNorm + split-half 1D-RoPE + bidirectional attention + SwiGLU layers (`d=384, h=6, d_ff=1536`)
//! - `sent_proj` / `vis_proj`: bias-free `384 -> 512` (sentence pooling excludes `BOS`/`EOS`/`PAD`)
//! - `tok_head` (`top4_mean_lin_v4`, MirrorWiC `arXiv:2109.09237`): uniform mean of the top-4
//!   layers -> `tok_tap_norm` -> bias-free `Linear(384 -> 512)` serving Plane-2 token spans & WiC.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{FloatDType, Int, TensorData, activation};

/// Number of top transformer layers averaged by the `top4_mean_lin_v4` token head.
pub const CTX_V2_TOK_TAP_LAYERS: usize = 4;
use serde::{Deserialize, Serialize};

use crate::GroundingError;
use crate::model::l2_normalize_rows;
use crate::prefix_realizer::{
    REALIZER_BOS_ID, REALIZER_CANONICAL_MAGIC, REALIZER_DEFAULT_VOCAB_SIZE, REALIZER_EOS_ID,
    REALIZER_PAD_ID, RealizerBpeTokenizer, RealizerRmsNorm, apply_split_half_rope,
    build_1d_rope_tensors,
};

pub const CTX_V2_PAD_ID: u16 = REALIZER_PAD_ID; // 0
pub const CTX_V2_BOS_ID: u16 = REALIZER_BOS_ID; // 1
pub const CTX_V2_EOS_ID: u16 = REALIZER_EOS_ID; // 2
pub const CTX_V2_MASK_ID: u16 = 8;
pub const CTX_V2_MAX_SEQ_LEN: usize = 256;
pub const CTX_V2_VOCAB_SIZE: usize = REALIZER_DEFAULT_VOCAB_SIZE;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextualTextV2Config {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub dim: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    #[serde(default = "default_tok_head")]
    pub tok_head: String,
    #[serde(default = "default_true")]
    pub exclude_eos_from_sent_pool: bool,
}

fn default_tok_head() -> String {
    "top4_mean_lin_v4".to_string()
}

fn default_true() -> bool {
    true
}

impl Default for ContextualTextV2Config {
    fn default() -> Self {
        Self {
            vocab_size: CTX_V2_VOCAB_SIZE,
            d_model: 384,
            n_layers: 6,
            n_heads: 6,
            head_dim: 64,
            d_ff: 1536,
            dim: neuroaxis_core::DEFAULT_CONCEPT_DIM,
            max_seq_len: CTX_V2_MAX_SEQ_LEN,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
            tok_head: default_tok_head(),
            exclude_eos_from_sent_pool: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextualTextV2Meta {
    #[serde(default)]
    pub milestone: String,
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub variant: String,
    #[serde(default)]
    pub arch: ContextualTextV2Config,
    #[serde(default)]
    pub params: usize,
    #[serde(default = "default_mask_blend")]
    pub wic_mask_blend: f32,
    #[serde(default = "default_wic_ctx_w")]
    pub wic_ctx_weight: f32,
    #[serde(default = "default_wic_sense_w")]
    pub wic_sense_weight: f32,
    /// Weight of the WordNet-lexname (supersense) aggregated posterior agreement (`M146-1`).
    #[serde(default)]
    pub wic_lex_weight: f32,
    #[serde(default = "default_bienc_beta")]
    pub wic_bienc_beta: f32,
    #[serde(default = "default_wic_thr")]
    pub wic_same_threshold: f32,
    #[serde(default)]
    pub abtt_k: usize,
    #[serde(default)]
    pub abtt_sent_mean: Vec<f32>,
    #[serde(default)]
    pub abtt_sent_pcs: Vec<Vec<f32>>,
    #[serde(default)]
    pub abtt_tok_mean: Vec<f32>,
    #[serde(default)]
    pub abtt_tok_pcs: Vec<Vec<f32>>,
    #[serde(default)]
    pub bpe_sha256: String,
    #[serde(default)]
    pub nrfp32_sha256: String,
    #[serde(default)]
    pub post_filter_wic_overlap: usize,
}

fn default_mask_blend() -> f32 {
    0.35
}
fn default_wic_ctx_w() -> f32 {
    0.50
}
fn default_wic_sense_w() -> f32 {
    0.50
}
fn default_bienc_beta() -> f32 {
    10.0
}
fn default_wic_thr() -> f32 {
    0.50
}

impl Default for ContextualTextV2Meta {
    fn default() -> Self {
        Self {
            milestone: "M146-1".into(),
            version: 2,
            variant: "s2v4_glosstag_mirrorwic_top4_lin".into(),
            arch: ContextualTextV2Config::default(),
            params: 0,
            wic_mask_blend: default_mask_blend(),
            wic_ctx_weight: default_wic_ctx_w(),
            wic_sense_weight: default_wic_sense_w(),
            wic_lex_weight: 0.0,
            wic_bienc_beta: default_bienc_beta(),
            wic_same_threshold: default_wic_thr(),
            abtt_k: 0,
            abtt_sent_mean: Vec::new(),
            abtt_sent_pcs: Vec::new(),
            abtt_tok_mean: Vec::new(),
            abtt_tok_pcs: Vec::new(),
            bpe_sha256: String::new(),
            nrfp32_sha256: String::new(),
            post_filter_wic_overlap: 0,
        }
    }
}

pub fn contextual_text_v2_meta_path(ckpt_path: &Path) -> PathBuf {
    ckpt_path.with_extension("meta.json")
}

impl ContextualTextV2Meta {
    pub fn load_json(path: &Path) -> Result<Self, GroundingError> {
        let raw = fs::read_to_string(path)
            .map_err(|e| GroundingError::Store(format!("read ctx v2 meta: {e}")))?;
        serde_json::from_str(&raw)
            .map_err(|e| GroundingError::Store(format!("parse ctx v2 meta: {e}")))
    }

    pub fn save_json(&self, path: &Path) -> Result<(), GroundingError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| GroundingError::Store(e.to_string()))?;
            }
        }
        let s = serde_json::to_string_pretty(self)
            .map_err(|e| GroundingError::Store(format!("serialize ctx v2 meta: {e}")))?;
        fs::write(path, s).map_err(|e| GroundingError::Store(e.to_string()))
    }
}

/// Tokenizes whitespace-separated words with leading `<bos>`, returning `(ids, per_word_spans)`
/// with exact parity to `scripts/train_contextual_text_v2_pytorch.py::encode_with_word_spans`.
pub fn encode_words_with_spans(
    tok: &RealizerBpeTokenizer,
    words: &[String],
    max_len: usize,
) -> (Vec<u16>, Vec<(usize, usize)>) {
    let mut ids: Vec<u16> = Vec::with_capacity(max_len.min(128));
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(words.len());
    ids.push(CTX_V2_BOS_ID);
    for (wi, w) in words.iter().enumerate() {
        let piece = if wi == 0 {
            w.clone()
        } else {
            format!(" {w}")
        };
        let toks = tok.encode(&piece);
        if toks.is_empty() {
            spans.push((0, 0));
            continue;
        }
        let sp_start_off = if wi > 0
            && toks.len() >= 2
            && tok.token_bytes(toks[0]) == Some(b" ".as_slice())
        {
            1
        } else {
            0
        };
        if ids.len() + toks.len() >= max_len {
            spans.push((0, 0));
            continue;
        }
        let mut s = ids.len() + sp_start_off;
        ids.extend_from_slice(&toks);
        let mut e = ids.len();
        while e - s > 1 {
            let is_alnum = tok
                .token_bytes(ids[s])
                .map(|b| String::from_utf8_lossy(b).chars().any(|c| c.is_alphanumeric()))
                .unwrap_or(false);
            if is_alnum {
                break;
            }
            s += 1;
        }
        while e - s > 1 {
            let is_alnum = tok
                .token_bytes(ids[e - 1])
                .map(|b| String::from_utf8_lossy(b).chars().any(|c| c.is_alphanumeric()))
                .unwrap_or(false);
            if is_alnum {
                break;
            }
            e -= 1;
        }
        spans.push((s, e.max(s + 1)));
    }
    if ids.len() < max_len {
        ids.push(CTX_V2_EOS_ID);
    }
    ids.truncate(max_len);
    (ids, spans)
}

/// Replaces the target word span `[s, e)` with a single `CTX_V2_MASK_ID` token (zero length leak).
pub fn make_single_mask_span(
    tok: &RealizerBpeTokenizer,
    words: &[String],
    word_idx: usize,
    max_len: usize,
) -> (Vec<u16>, (usize, usize)) {
    let (ids, spans) = encode_words_with_spans(tok, words, max_len);
    if spans.is_empty() {
        return (ids, (0, 1));
    }
    let (s, e) = spans[word_idx.min(spans.len() - 1)];
    if e > s && s < ids.len() {
        let mut out = Vec::with_capacity(ids.len().saturating_sub(e - s) + 1);
        out.extend_from_slice(&ids[..s]);
        out.push(CTX_V2_MASK_ID);
        if e < ids.len() {
            out.extend_from_slice(&ids[e..]);
        }
        out.truncate(max_len);
        (out, (s, (s + 1).min(max_len)))
    } else {
        (ids, (s, e))
    }
}

pub fn pad_sequences_u16(seqs: &[Vec<u16>], max_len: usize) -> (Vec<i32>, usize) {
    let l = seqs
        .iter()
        .map(|s| s.len())
        .max()
        .unwrap_or(2)
        .clamp(1, max_len);
    let mut flat = vec![CTX_V2_PAD_ID as i32; seqs.len() * l];
    for (i, s) in seqs.iter().enumerate() {
        let n = s.len().min(l);
        let row = &mut flat[i * l..i * l + n];
        for (dst, &tok) in row.iter_mut().zip(s[..n].iter()) {
            *dst = tok as i32;
        }
    }
    (flat, l)
}

pub fn apply_abtt_vec(vec: &mut [f32], mean: &[f32], pcs: &[Vec<f32>]) {
    if mean.len() == vec.len() {
        for (x, &m) in vec.iter_mut().zip(mean.iter()) {
            *x -= m;
        }
    }
    if !pcs.is_empty() {
        let mut sub = vec![0.0f32; vec.len()];
        for pc in pcs {
            if pc.len() != vec.len() {
                continue;
            }
            let dot: f32 = vec.iter().zip(pc.iter()).map(|(&a, &b)| a * b).sum();
            for (dst, &p) in sub.iter_mut().zip(pc.iter()) {
                *dst += dot * p;
            }
        }
        for (x, s) in vec.iter_mut().zip(sub.iter()) {
            *x -= s;
        }
    }
    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    for x in vec.iter_mut() {
        *x /= norm;
    }
}

#[derive(Module, Debug)]
pub struct BiTransformerBlockV2 {
    attn_norm: RealizerRmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    ffn_norm: RealizerRmsNorm,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    n_heads: usize,
    head_dim: usize,
}

impl BiTransformerBlockV2 {
    pub fn new(d_model: usize, n_heads: usize, d_ff: usize, rms_eps: f32, device: &Device) -> Self {
        let lin = |i: usize, o: usize| LinearConfig::new(i, o).with_bias(false).init(device);
        Self {
            attn_norm: RealizerRmsNorm::new(d_model, rms_eps, device),
            q_proj: lin(d_model, d_model),
            k_proj: lin(d_model, d_model),
            v_proj: lin(d_model, d_model),
            o_proj: lin(d_model, d_model),
            ffn_norm: RealizerRmsNorm::new(d_model, rms_eps, device),
            gate_proj: lin(d_model, d_ff),
            up_proj: lin(d_model, d_ff),
            down_proj: lin(d_ff, d_model),
            n_heads,
            head_dim: d_model / n_heads.max(1),
        }
    }

    pub fn forward(
        &self,
        h: Tensor<3>,
        cos: &Tensor<4>,
        sin: &Tensor<4>,
        attn_bias: &Tensor<4>,
    ) -> Tensor<3> {
        let [b, l, d] = h.dims();
        let xn = self.attn_norm.forward(h.clone());
        let q = self
            .q_proj
            .forward(xn.clone())
            .reshape([b, l, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = self
            .k_proj
            .forward(xn.clone())
            .reshape([b, l, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = self
            .v_proj
            .forward(xn)
            .reshape([b, l, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let q = apply_split_half_rope(q, cos, sin);
        let k = apply_split_half_rope(k, cos, sin);
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale) + attn_bias.clone();
        let probs = activation::softmax(scores, 3);
        let ctx = probs.matmul(v).swap_dims(1, 2).reshape([b, l, d]);
        let h = h + self.o_proj.forward(ctx);

        let fn_in = self.ffn_norm.forward(h.clone());
        let ffn = self
            .down_proj
            .forward(activation::silu(self.gate_proj.forward(fn_in.clone())) * self.up_proj.forward(fn_in));
        h + ffn
    }
}

#[derive(Module, Debug)]
pub struct ContextualTextEncoderV2 {
    token_embed: Embedding,
    layers: Vec<BiTransformerBlockV2>,
    final_norm: RealizerRmsNorm,
    sent_proj: Linear,
    vis_proj: Linear,
    tok_tap_norm: RealizerRmsNorm,
    tok_proj: Linear,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    dim: usize,
    max_seq_len: usize,
    pub rope_theta: f32,
}

impl ContextualTextEncoderV2 {
    pub fn new(cfg: &ContextualTextV2Config, device: &Device) -> Self {
        let lin = |i: usize, o: usize| LinearConfig::new(i, o).with_bias(false).init(device);
        let layers = (0..cfg.n_layers)
            .map(|_| BiTransformerBlockV2::new(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.rms_eps, device))
            .collect();
        Self {
            token_embed: EmbeddingConfig::new(cfg.vocab_size, cfg.d_model).init(device),
            layers,
            final_norm: RealizerRmsNorm::new(cfg.d_model, cfg.rms_eps, device),
            sent_proj: lin(cfg.d_model, cfg.dim),
            vis_proj: lin(cfg.d_model, cfg.dim),
            tok_tap_norm: RealizerRmsNorm::new(cfg.d_model, cfg.rms_eps, device),
            tok_proj: lin(cfg.d_model, cfg.dim),
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
            n_layers: cfg.n_layers,
            n_heads: cfg.n_heads,
            head_dim: cfg.head_dim,
            d_ff: cfg.d_ff,
            dim: cfg.dim,
            max_seq_len: cfg.max_seq_len,
            rope_theta: cfg.rope_theta,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn forward_hidden_all(&self, input_ids: Tensor<2, Int>) -> (Tensor<3>, Tensor<3>, Tensor<2>) {
        let [b, l] = input_ids.dims();
        let device = input_ids.device();
        let pad_valid = input_ids
            .clone()
            .not_equal_elem(CTX_V2_PAD_ID as i32)
            .float(); // [B, L]
        let attn_bias = pad_valid
            .clone()
            .mul_scalar(-1.0)
            .add_scalar(1.0)
            .mul_scalar(-1e9)
            .reshape([b, 1, 1, l]);
        let mut h = self.token_embed.forward(input_ids);
        let dtype = h.dtype();
        let (cos, sin) = build_1d_rope_tensors(
            0,
            l,
            self.head_dim,
            self.rope_theta,
            FloatDType::from(dtype),
            &device,
        );
        let tap_start = self.n_layers.saturating_sub(CTX_V2_TOK_TAP_LAYERS);
        let mut h_mix = Tensor::<3>::zeros([b, l, self.d_model], &device).cast(FloatDType::F32);
        let mut n_taps = 0usize;
        for (li, layer) in self.layers.iter().enumerate() {
            h = layer.forward(h, &cos, &sin, &attn_bias);
            if li >= tap_start {
                h_mix = h_mix + h.clone().cast(FloatDType::F32);
                n_taps += 1;
            }
        }
        let h_final = self.final_norm.forward(h);
        let h_mix = h_mix.div_scalar(n_taps.max(1) as f32);
        let h_tok = self.tok_tap_norm.forward(h_mix.cast(dtype));
        (h_final, h_tok, pad_valid)
    }

    pub fn project_tok(&self, pooled: Tensor<2>) -> Tensor<2> {
        l2_normalize_rows(self.tok_proj.forward(pooled), self.dim)
    }

    pub fn forward_sent_with_head(
        &self,
        input_ids: Tensor<2, Int>,
        use_vis_proj: bool,
    ) -> Tensor<2> {
        let [b, l] = input_ids.dims();
        let (h_final, _, pad_valid) = self.forward_hidden_all(input_ids.clone());
        let not_bos = input_ids.clone().not_equal_elem(CTX_V2_BOS_ID as i32).float();
        let not_eos = input_ids.not_equal_elem(CTX_V2_EOS_ID as i32).float();
        let mut c_mask = pad_valid * not_bos * not_eos; // [B, L]
        let row_sums = c_mask.clone().sum_dim(1); // [B, 1]
        let empty = row_sums.clone().equal_elem(0.0).float(); // [B, 1]
        if l > 0 {
            let fallback_first = empty.clone().cat_dummy_first(l);
            c_mask = c_mask + fallback_first;
        }
        let denom = c_mask.clone().sum_dim(1).clamp_min(1.0); // [B, 1]
        let pooled = (h_final.cast(FloatDType::F32) * c_mask.unsqueeze_dim::<3>(2))
            .sum_dim(1)
            .reshape([b, self.d_model])
            / denom;
        let proj = if use_vis_proj {
            self.vis_proj.forward(pooled)
        } else {
            self.sent_proj.forward(pooled)
        };
        l2_normalize_rows(proj, self.dim)
    }

    pub fn encode_sentences_raw(
        &self,
        tok: &RealizerBpeTokenizer,
        texts: &[String],
        use_vis_proj: bool,
        abtt: Option<(&[f32], &[Vec<f32>])>,
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, GroundingError> {
        let cap = self.max_seq_len.saturating_sub(2);
        self.encode_sentences_raw_capped(tok, texts, use_vis_proj, abtt, cap, device)
    }

    /// Like [`Self::encode_sentences_raw`] but truncates each text to `max_tokens` BPE tokens
    /// (`[BOS] + encode(t)[:max_tokens] + [EOS]`), matching Python sense-profile encoding.
    pub fn encode_sentences_raw_capped(
        &self,
        tok: &RealizerBpeTokenizer,
        texts: &[String],
        use_vis_proj: bool,
        abtt: Option<(&[f32], &[Vec<f32>])>,
        max_tokens: usize,
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, GroundingError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let cap = max_tokens.min(self.max_seq_len.saturating_sub(2));
        let infer_dev = device.clone().without_autodiff();
        let valid = self.clone().valid().to_device(&infer_dev);
        let mut out = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(256) {
            let seqs: Vec<Vec<u16>> = chunk
                .iter()
                .map(|t| {
                    let mut s = Vec::with_capacity(cap + 2);
                    s.push(CTX_V2_BOS_ID);
                    let enc = tok.encode(t);
                    s.extend_from_slice(&enc[..enc.len().min(cap)]);
                    s.push(CTX_V2_EOS_ID);
                    s
                })
                .collect();
            let b = seqs.len();
            let (flat, l) = pad_sequences_u16(&seqs, self.max_seq_len);
            let x = Tensor::<2, Int>::from_data(TensorData::new(flat, [b, l]), &infer_dev);
            let z = valid.forward_sent_with_head(x, use_vis_proj);
            let data = z
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
            for row in data.chunks_exact(self.dim) {
                let mut v = row.to_vec();
                if let Some((mean, pcs)) = abtt {
                    apply_abtt_vec(&mut v, mean, pcs);
                }
                out.push(v);
            }
        }
        Ok(out)
    }

    pub fn encode_wic_blended(
        &self,
        tok: &RealizerBpeTokenizer,
        items: &[(Vec<String>, usize)],
        mask_blend: f32,
        abtt: Option<(&[f32], &[Vec<f32>])>,
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, GroundingError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let infer_dev = device.clone().without_autodiff();
        let valid = self.clone().valid().to_device(&infer_dev);
        let run_batch = |seqs: &[Vec<u16>], spans: &[(usize, usize)]| -> Result<Vec<Vec<f32>>, GroundingError> {
            let mut res = Vec::with_capacity(seqs.len());
            for (sc, spc) in seqs.chunks(256).zip(spans.chunks(256)) {
                let b = sc.len();
                let (flat, l) = pad_sequences_u16(sc, self.max_seq_len);
                let x = Tensor::<2, Int>::from_data(TensorData::new(flat, [b, l]), &infer_dev);
                let (_, h_tok, _) = valid.forward_hidden_all(x);
                let mut mask_vals = vec![0.0f32; b * l];
                for (i, &(s, e)) in spc.iter().enumerate() {
                    let s_c = s.min(l.saturating_sub(1));
                    let e_c = e.min(l);
                    let mut any = false;
                    for p in s_c..e_c {
                        mask_vals[i * l + p] = 1.0;
                        any = true;
                    }
                    if !any && l > 0 {
                        mask_vals[i * l] = 1.0;
                    }
                }
                let m = Tensor::<2>::from_data(TensorData::new(mask_vals, [b, l]), &infer_dev);
                let den = m.clone().sum_dim(1).clamp_min(1.0);
                let pooled = (h_tok.cast(FloatDType::F32) * m.unsqueeze_dim::<3>(2))
                    .sum_dim(1)
                    .reshape([b, valid.d_model])
                    / den;
                let z = valid.project_tok(pooled);
                let data = z
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
                for row in data.chunks_exact(valid.dim) {
                    res.push(row.to_vec());
                }
            }
            Ok(res)
        };

        let mut u_seqs = Vec::with_capacity(items.len());
        let mut u_spans = Vec::with_capacity(items.len());
        let mut m_seqs = Vec::with_capacity(items.len());
        let mut m_spans = Vec::with_capacity(items.len());
        for (words, widx) in items {
            let (id_u, sp_u) = encode_words_with_spans(tok, words, self.max_seq_len);
            let sp = sp_u
                .get((*widx).min(sp_u.len().saturating_sub(1)))
                .copied()
                .unwrap_or((0, 1));
            u_seqs.push(id_u);
            u_spans.push(sp);
            if mask_blend > 0.0 {
                let (id_m, sp_m) = make_single_mask_span(tok, words, *widx, self.max_seq_len);
                m_seqs.push(id_m);
                m_spans.push(sp_m);
            }
        }
        let z_u = run_batch(&u_seqs, &u_spans)?;
        let mut out = if mask_blend <= 0.0 {
            z_u
        } else {
            let z_m = run_batch(&m_seqs, &m_spans)?;
            z_u.into_iter()
                .zip(z_m)
                .map(|(a, b)| {
                    let mut c: Vec<f32> = a
                        .into_iter()
                        .zip(b)
                        .map(|(x, y)| (1.0 - mask_blend) * x + mask_blend * y)
                        .collect();
                    let n = c.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                    for v in &mut c {
                        *v /= n;
                    }
                    c
                })
                .collect()
        };
        if let Some((mean, pcs)) = abtt {
            for v in &mut out {
                apply_abtt_vec(v, mean, pcs);
            }
        }
        Ok(out)
    }

    /// Encodes a sentence into per-content-word contextual `512d` unit embeddings from `top4_mean_lin_v4`
    /// (replacing standalone `SenseHead` for Plane-2 `text_focus` and late-interaction RRF).
    pub fn encode_token_embeddings(
        &self,
        tok: &RealizerBpeTokenizer,
        words: &[String],
        device: &Device,
    ) -> Result<Vec<(String, Vec<f32>)>, GroundingError> {
        if words.is_empty() {
            return Ok(Vec::new());
        }
        let (ids, spans) = encode_words_with_spans(tok, words, self.max_seq_len);
        let l = ids.len();
        let infer_dev = device.clone().without_autodiff();
        let valid = self.clone().valid().to_device(&infer_dev);
        let flat: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
        let x = Tensor::<2, Int>::from_data(TensorData::new(flat, [1, l]), &infer_dev);
        let (_, h_tok, _) = valid.forward_hidden_all(x);
        let z_all = valid.project_tok(h_tok.reshape([l, valid.d_model]));
        let data = z_all
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
        let mut out = Vec::with_capacity(words.len());
        for (w, (s, e)) in words.iter().zip(spans.iter()) {
            let s_c = (*s).min(l.saturating_sub(1));
            let e_c = (*e).min(l);
            if e_c <= s_c {
                continue;
            }
            let mut acc = vec![0.0f32; valid.dim];
            for p in s_c..e_c {
                for (d_i, &val) in data[p * valid.dim..(p + 1) * valid.dim].iter().enumerate() {
                    acc[d_i] += val;
                }
            }
            let norm = acc.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            for v in &mut acc {
                *v /= norm;
            }
            out.push((w.clone(), acc));
        }
        Ok(out)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), String> {
        crate::save_module_checkpoint_fp32(self, path)
    }

    pub fn load_checkpoint(
        cfg: &ContextualTextV2Config,
        path: &Path,
        device: &Device,
    ) -> Result<Self, GroundingError> {
        let model = Self::new(cfg, device);
        crate::load_module_checkpoint_cast(model, path).map_err(GroundingError::Store)
    }

    /// Imports PyTorch `NRFP32\0\x01` weights (`[out, in]` Linear -> Burn `[in, out]`).
    pub fn import_canonical_fp32(
        mut self,
        path: &Path,
        device: &Device,
    ) -> Result<Self, GroundingError> {
        let mut r =
            BufReader::new(File::open(path).map_err(|e| GroundingError::Store(e.to_string()))?);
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
            let mut nb = vec![0u8; name_len];
            r.read_exact(&mut nb)
                .map_err(|e| GroundingError::Store(e.to_string()))?;
            let name = String::from_utf8(nb)
                .map_err(|e| GroundingError::Store(format!("invalid tensor utf8: {e}")))?;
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
                .map_err(|e| GroundingError::Store(format!("read {name}: {e}")))?;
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
                    "tensor '{name}' shape {shape:?} != [{out_d}, {in_d}]"
                )));
            }
            let mut tr = vec![0.0f32; in_d * out_d];
            for o in 0..out_d {
                for i in 0..in_d {
                    tr[i * out_d + o] = data[o * in_d + i];
                }
            }
            lin.weight = Param::from_tensor(Tensor::<2>::from_data(
                TensorData::new(tr, [in_d, out_d]),
                device,
            ));
            Ok(())
        };

        let (es, ed) = map
            .remove("token_embed.weight")
            .ok_or_else(|| GroundingError::Store("missing token_embed.weight".into()))?;
        if es != [self.vocab_size, self.d_model] {
            return Err(GroundingError::InvalidConfig(format!(
                "token_embed.weight shape {es:?} != [{}, {}]",
                self.vocab_size, self.d_model
            )));
        }
        self.token_embed.weight = Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(ed, [self.vocab_size, self.d_model]),
            device,
        ));

        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer.attn_norm.weight = Param::from_tensor(take_1d(
                &mut map,
                &format!("layers.{i}.attn_norm.weight"),
                self.d_model,
            )?);
            load_linear(&mut map, &mut layer.q_proj, &format!("layers.{i}.q_proj.weight"), self.d_model, self.d_model)?;
            load_linear(&mut map, &mut layer.k_proj, &format!("layers.{i}.k_proj.weight"), self.d_model, self.d_model)?;
            load_linear(&mut map, &mut layer.v_proj, &format!("layers.{i}.v_proj.weight"), self.d_model, self.d_model)?;
            load_linear(&mut map, &mut layer.o_proj, &format!("layers.{i}.o_proj.weight"), self.d_model, self.d_model)?;
            layer.ffn_norm.weight = Param::from_tensor(take_1d(
                &mut map,
                &format!("layers.{i}.ffn_norm.weight"),
                self.d_model,
            )?);
            load_linear(&mut map, &mut layer.gate_proj, &format!("layers.{i}.gate_proj.weight"), self.d_ff, self.d_model)?;
            load_linear(&mut map, &mut layer.up_proj, &format!("layers.{i}.up_proj.weight"), self.d_ff, self.d_model)?;
            load_linear(&mut map, &mut layer.down_proj, &format!("layers.{i}.down_proj.weight"), self.d_model, self.d_ff)?;
        }

        self.final_norm.weight =
            Param::from_tensor(take_1d(&mut map, "final_norm.weight", self.d_model)?);
        load_linear(&mut map, &mut self.sent_proj, "sent_proj.weight", self.dim, self.d_model)?;
        load_linear(&mut map, &mut self.vis_proj, "vis_proj.weight", self.dim, self.d_model)?;
        self.tok_tap_norm.weight =
            Param::from_tensor(take_1d(&mut map, "tok_tap_norm.weight", self.d_model)?);
        load_linear(&mut map, &mut self.tok_proj, "tok_proj.weight", self.dim, self.d_model)?;

        if !map.is_empty() {
            let extra: Vec<String> = map.into_keys().collect();
            return Err(GroundingError::InvalidConfig(format!(
                "unexpected leftover tensors in NRFP32: {extra:?}"
            )));
        }
        Ok(self)
    }
}

/// Clean non-Module runtime handle bundling [`ContextualTextEncoderV2`], its invertible
/// [`RealizerBpeTokenizer`], and [`ContextualTextV2Meta`] (ABTT + calibrated WiC weights).
#[derive(Clone, Debug)]
pub struct ContextualTextV2Handle {
    pub encoder: ContextualTextEncoderV2,
    pub tokenizer: Arc<RealizerBpeTokenizer>,
    pub meta: ContextualTextV2Meta,
}

impl ContextualTextV2Handle {
    pub const DEFAULT_CKPT_NAME: &'static str = "contextual_text_v2_512d.bpk";
    pub const DEFAULT_BPE_NAME: &'static str = "thought_realizer_bpe.json";

    pub fn new(
        encoder: ContextualTextEncoderV2,
        tokenizer: Arc<RealizerBpeTokenizer>,
        meta: ContextualTextV2Meta,
    ) -> Self {
        Self {
            encoder,
            tokenizer,
            meta,
        }
    }

    pub fn load_from_checkpoint_dir(ckpt_dir: &Path, device: &Device) -> Result<Self, GroundingError> {
        let ckpt_path = ckpt_dir.join(Self::DEFAULT_CKPT_NAME);
        Self::load_from_ckpt_and_bpe(&ckpt_path, &ckpt_dir.join(Self::DEFAULT_BPE_NAME), device)
    }

    pub fn load_from_ckpt_and_bpe(
        ckpt_path: &Path,
        bpe_path: &Path,
        device: &Device,
    ) -> Result<Self, GroundingError> {
        let meta_path = contextual_text_v2_meta_path(ckpt_path);
        let meta = if meta_path.is_file() {
            ContextualTextV2Meta::load_json(&meta_path)?
        } else {
            ContextualTextV2Meta::default()
        };
        let tokenizer = Arc::new(RealizerBpeTokenizer::load_json(bpe_path)?);
        let cfg = ContextualTextV2Config::default();
        let encoder = ContextualTextEncoderV2::load_checkpoint(&cfg, ckpt_path, device)?;
        Ok(Self {
            encoder,
            tokenizer,
            meta,
        })
    }

    pub fn dim(&self) -> usize {
        self.encoder.dim()
    }

    pub fn to_device(&self, device: &Device) -> Self {
        Self {
            encoder: self.encoder.clone().valid().to_device(device),
            tokenizer: Arc::clone(&self.tokenizer),
            meta: self.meta.clone(),
        }
    }

    pub fn abtt_sent(&self) -> Option<(&[f32], &[Vec<f32>])> {
        if self.meta.abtt_k > 0
            && self.meta.abtt_sent_mean.len() == self.encoder.dim()
            && !self.meta.abtt_sent_pcs.is_empty()
        {
            Some((&self.meta.abtt_sent_mean, &self.meta.abtt_sent_pcs))
        } else {
            None
        }
    }

    pub fn abtt_tok(&self) -> Option<(&[f32], &[Vec<f32>])> {
        if self.meta.abtt_k > 0
            && self.meta.abtt_tok_mean.len() == self.encoder.dim()
            && !self.meta.abtt_tok_pcs.is_empty()
        {
            Some((&self.meta.abtt_tok_mean, &self.meta.abtt_tok_pcs))
        } else {
            None
        }
    }

    pub fn encode_sentences(
        &self,
        texts: &[&str],
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, GroundingError> {
        let owned: Vec<String> = texts.iter().map(|s| (*s).to_string()).collect();
        self.encoder
            .encode_sentences_raw(&self.tokenizer, &owned, false, self.abtt_sent(), device)
    }

    pub fn encode_sentences_owned(
        &self,
        texts: &[String],
        use_vis_proj: bool,
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, GroundingError> {
        let abtt = self.abtt_sent();
        self.encoder
            .encode_sentences_raw(&self.tokenizer, texts, use_vis_proj, abtt, device)
    }

    pub fn encode_sentence(
        &self,
        text: &str,
        device: &Device,
    ) -> Result<Vec<f32>, GroundingError> {
        let mut rows = self.encode_sentences(&[text], device)?;
        rows.pop()
            .ok_or_else(|| GroundingError::TensorRead("empty contextual_text_v2 output".into()))
    }

    pub fn encode_wic_blended(
        &self,
        items: &[(Vec<String>, usize)],
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, GroundingError> {
        self.encoder.encode_wic_blended(
            &self.tokenizer,
            items,
            self.meta.wic_mask_blend,
            self.abtt_tok(),
            device,
        )
    }

    pub fn encode_token_embeddings(
        &self,
        words: &[String],
        device: &Device,
    ) -> Result<Vec<(String, Vec<f32>)>, GroundingError> {
        self.encoder
            .encode_token_embeddings(&self.tokenizer, words, device)
    }
}

trait EmptyFallbackExt {
    fn cat_dummy_first(self, l: usize) -> Tensor<2>;
}

impl EmptyFallbackExt for Tensor<2> {
    fn cat_dummy_first(self, l: usize) -> Tensor<2> {
        if l <= 1 {
            self
        } else {
            let b = self.dims()[0];
            let dev = self.device();
            Tensor::cat(vec![self, Tensor::<2>::zeros([b, l - 1], &dev)], 1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contextual_text_v2_forward_and_bpe_spans_are_finite_and_unit_norm() {
        let dev = Device::default();
        let cfg = ContextualTextV2Config {
            vocab_size: 512,
            d_model: 32,
            n_layers: 3,
            n_heads: 4,
            head_dim: 8,
            d_ff: 64,
            dim: 64,
            max_seq_len: 32,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
            tok_head: "top4_mean_lin_v4".into(),
            exclude_eos_from_sent_pool: true,
        };
        let m = ContextualTextEncoderV2::new(&cfg, &dev);
        let tok = RealizerBpeTokenizer::byte_only(512);
        let words: Vec<String> = vec!["The".into(), "bank".into(), "flooded.".into()];
        let (ids, spans) = encode_words_with_spans(&tok, &words, 32);
        assert_eq!(ids[0], CTX_V2_BOS_ID);
        assert_eq!(*ids.last().unwrap(), CTX_V2_EOS_ID);
        assert_eq!(spans.len(), 3);
        let s_out = m
            .encode_sentences_raw(&tok, &["The bank flooded.".into()], false, None, &dev)
            .unwrap();
        assert_eq!(s_out[0].len(), 64);
        let norm: f32 = s_out[0].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");

        let w_out = m
            .encode_wic_blended(&tok, &[(words.clone(), 1)], 0.35, None, &dev)
            .unwrap();
        let wn: f32 = w_out[0].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((wn - 1.0).abs() < 1e-4, "wn={wn}");

        let t_out = m.encode_token_embeddings(&tok, &words, &dev).unwrap();
        assert_eq!(t_out.len(), 3);
        assert_eq!(t_out[1].0, "bank");
    }

    #[test]
    #[ignore = "one-shot importer for /tmp/m146_final/contextual_text_v2_512d.nrfp32"]
    fn import_m146_final_nrfp32_to_bpk() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let nrfp = std::path::Path::new("/tmp/m146_final/contextual_text_v2_512d.nrfp32");
        let meta_src =
            std::path::Path::new("/tmp/m146_final/contextual_text_v2_512d.calibrated.meta.json");
        let bpk_dst = root.join("data/checkpoints/contextual_text_v2_512d.bpk");
        let meta_dst = root.join("data/checkpoints/contextual_text_v2_512d.meta.json");
        let dev = Device::default();
        let meta = ContextualTextV2Meta::load_json(meta_src).expect("load meta");
        let enc = ContextualTextEncoderV2::new(&meta.arch, &dev)
            .import_canonical_fp32(nrfp, &dev)
            .expect("import nrfp32");
        enc.save_checkpoint(&bpk_dst).expect("save bpk");
        std::fs::copy(meta_src, &meta_dst).expect("copy meta");
        println!(
            "Saved {} ({} bytes) + {}",
            bpk_dst.display(),
            std::fs::metadata(&bpk_dst).expect("stat").len(),
            meta_dst.display()
        );
    }
}
