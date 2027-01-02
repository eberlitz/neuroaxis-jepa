//! Milestone 98 (`DIALOGUE-2`): Neural Wernicke — detached multi-turn `DialogueAct` & span tagger.
//!
//! Reads `[current_turn + last 3 turns]` via frozen `ContextualTextEncoder` `512d` vectors combined
//! with a character n-gram embedding over up to `24` tokens of the current turn, processed by a
//! compact 2-layer pre-norm Transformer encoder (`~1.6M` params, `~6.3 MB` FP32 `.bpk`, `< 10 MB`).
//! Predicts:
//! - 8-way [`DialogueAct`] distribution (`Query`, `Assert`, `Teach`, `LexicalCorrect`,
//!   `FactualCorrect`, `FollowUp`, `Clarify`, `Acknowledge`),
//! - per-token 7-way [`WernickeSpanRole`] tags (`None`, `Subject`, `Object`, `PreferredForm`,
//!   `RejectedForm`, `DeicticRef`, `Unknown`),
//! - calibrated scalar confidence feeding `SelfModel`.
//!
//! Trained on real **MASSIVE** (`CC BY 4.0`, `train`+`dev` split; `test` split held out) for
//! `Query`/`Assert` plus deterministic code-generated synthetic multi-turn perturbations
//! (`D-066`, no LLM provenance) with strict normalized-text eval deduplication (`overlap == 0`).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Int, TensorData, activation};
use neuroaxis_core::{LanguageTag, normalize_token, stable_hash, tokenize_words};
use neuroaxis_grounding::{
    ContextualTextV2Handle, load_module_checkpoint_cast, save_module_checkpoint_fp32,
};
use serde::{Deserialize, Serialize};

use crate::discourse::DialogueAct;
use crate::model::WorkspaceError;

pub const WERNICKE_CHECKPOINT_REL: &str = "data/checkpoints/wernicke_512d.bpk";
pub const WERNICKE_META_REL: &str = "data/checkpoints/wernicke_512d.meta.json";
pub const WERNICKE_MAX_TOKENS: usize = 24;
pub const WERNICKE_CHAR_SLOTS: usize = 8;
pub const WERNICKE_CHAR_BUCKETS: usize = 4096;
pub const WERNICKE_CTX_TURNS: usize = 4;
pub const WERNICKE_NUM_ACTS: usize = 8;
pub const WERNICKE_NUM_SPANS: usize = 7;

pub const WERNICKE_ACTS: [DialogueAct; WERNICKE_NUM_ACTS] = [
    DialogueAct::Query,
    DialogueAct::Assert,
    DialogueAct::Teach,
    DialogueAct::LexicalCorrect,
    DialogueAct::FactualCorrect,
    DialogueAct::FollowUp,
    DialogueAct::Clarify,
    DialogueAct::Acknowledge,
];

pub fn dialogue_act_to_idx(act: DialogueAct) -> usize {
    match act {
        DialogueAct::Query => 0,
        DialogueAct::Assert | DialogueAct::Unknown => 1,
        DialogueAct::Teach => 2,
        DialogueAct::LexicalCorrect => 3,
        DialogueAct::FactualCorrect => 4,
        DialogueAct::FollowUp => 5,
        DialogueAct::Clarify => 6,
        DialogueAct::Acknowledge => 7,
    }
}

pub fn dialogue_act_from_idx(idx: usize) -> DialogueAct {
    WERNICKE_ACTS.get(idx).copied().unwrap_or(DialogueAct::Assert)
}

pub fn dialogue_act_name(act: DialogueAct) -> &'static str {
    match act {
        DialogueAct::Query => "Query",
        DialogueAct::Assert => "Assert",
        DialogueAct::Teach => "Teach",
        DialogueAct::LexicalCorrect => "LexicalCorrect",
        DialogueAct::FactualCorrect => "FactualCorrect",
        DialogueAct::FollowUp => "FollowUp",
        DialogueAct::Clarify => "Clarify",
        DialogueAct::Acknowledge => "Acknowledge",
        DialogueAct::Unknown => "Unknown",
    }
}

pub fn parse_dialogue_act_name(s: &str) -> Option<DialogueAct> {
    match s.trim() {
        "Query" => Some(DialogueAct::Query),
        "Assert" => Some(DialogueAct::Assert),
        "Teach" => Some(DialogueAct::Teach),
        "LexicalCorrect" => Some(DialogueAct::LexicalCorrect),
        "FactualCorrect" => Some(DialogueAct::FactualCorrect),
        "FollowUp" => Some(DialogueAct::FollowUp),
        "Clarify" => Some(DialogueAct::Clarify),
        "Acknowledge" => Some(DialogueAct::Acknowledge),
        _ => None,
    }
}

/// Token-level semantic span role predicted by Neural Wernicke (`M98`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum WernickeSpanRole {
    #[default]
    None,
    Subject,
    Object,
    PreferredForm,
    RejectedForm,
    DeicticRef,
    Unknown,
}

pub const WERNICKE_SPAN_ROLES: [WernickeSpanRole; WERNICKE_NUM_SPANS] = [
    WernickeSpanRole::None,
    WernickeSpanRole::Subject,
    WernickeSpanRole::Object,
    WernickeSpanRole::PreferredForm,
    WernickeSpanRole::RejectedForm,
    WernickeSpanRole::DeicticRef,
    WernickeSpanRole::Unknown,
];

impl WernickeSpanRole {
    pub fn to_idx(self) -> usize {
        match self {
            Self::None => 0,
            Self::Subject => 1,
            Self::Object => 2,
            Self::PreferredForm => 3,
            Self::RejectedForm => 4,
            Self::DeicticRef => 5,
            Self::Unknown => 6,
        }
    }

    pub fn from_idx(idx: usize) -> Self {
        WERNICKE_SPAN_ROLES.get(idx).copied().unwrap_or(Self::None)
    }

    pub fn parse_label(s: &str) -> Option<Self> {
        match s.trim() {
            "None" => Some(Self::None),
            "Subject" => Some(Self::Subject),
            "Object" => Some(Self::Object),
            "PreferredForm" => Some(Self::PreferredForm),
            "RejectedForm" => Some(Self::RejectedForm),
            "DeicticRef" => Some(Self::DeicticRef),
            "Unknown" => Some(Self::Unknown),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Subject => "Subject",
            Self::Object => "Object",
            Self::PreferredForm => "PreferredForm",
            Self::RejectedForm => "RejectedForm",
            Self::DeicticRef => "DeicticRef",
            Self::Unknown => "Unknown",
        }
    }
}

pub fn lang_to_bucket(lang: &LanguageTag) -> i32 {
    match lang.as_str() {
        "en" => 0,
        "pt" => 1,
        "es" => 2,
        "de" => 3,
        other => 4 + (stable_hash(other.as_bytes()) as usize % 4) as i32,
    }
}

/// Folds ASCII/Unicode accents simply for noise-resilient char n-gram hashing.
pub fn fold_for_ngram(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars().flat_map(char::to_lowercase) {
        let mapped = match c {
            'á' | 'à' | 'â' | 'ã' | 'ä' | 'å' => 'a',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'ç' => 'c',
            'ñ' => 'n',
            'ß' => 's',
            other => other,
        };
        if mapped.is_alphanumeric() {
            out.push(mapped);
        }
    }
    out
}

/// Hashes boundary-padded char 2/3/4-grams plus the folded whole token into `WERNICKE_CHAR_SLOTS`
/// buckets in `1..char_buckets` (`0` reserved for pad). Language-agnostic and typo-resilient.
pub fn extract_char_ngram_buckets(token: &str, char_buckets: usize) -> [i32; WERNICKE_CHAR_SLOTS] {
    let mut buckets = [0i32; WERNICKE_CHAR_SLOTS];
    let folded = fold_for_ngram(token);
    if folded.is_empty() || char_buckets <= 1 {
        return buckets;
    }
    let m = char_buckets - 1;
    let bucket_of = |s: &str| -> i32 { 1 + (stable_hash(s.as_bytes()) as usize % m) as i32 };
    let mut slot = 0usize;
    buckets[slot] = bucket_of(&format!("^{folded}$"));
    slot += 1;
    let padded: Vec<char> = format!("<{folded}>").chars().collect();
    for n in [3usize, 2usize, 4usize] {
        if padded.len() >= n {
            for win in padded.windows(n) {
                if slot >= WERNICKE_CHAR_SLOTS {
                    return buckets;
                }
                let ng: String = win.iter().collect();
                buckets[slot] = bucket_of(&ng);
                slot += 1;
            }
        }
    }
    buckets
}

/// Tokenizes an utterance for Neural Wernicke (up to [`WERNICKE_MAX_TOKENS`]), keeping folded
/// alphanumeric tokens while preserving original order.
pub fn wernicke_tokenize(text: &str) -> Vec<String> {
    tokenize_words(text)
        .into_iter()
        .filter(|t| !t.is_empty())
        .take(WERNICKE_MAX_TOKENS)
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WernickeConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub char_buckets: usize,
    pub ctx_dim: usize,
    pub max_tokens: usize,
    pub num_acts: usize,
    pub num_spans: usize,
}

impl Default for WernickeConfig {
    fn default() -> Self {
        Self {
            d_model: 192,
            n_heads: 4,
            d_ff: 384,
            char_buckets: WERNICKE_CHAR_BUCKETS,
            ctx_dim: 512,
            max_tokens: WERNICKE_MAX_TOKENS,
            num_acts: WERNICKE_NUM_ACTS,
            num_spans: WERNICKE_NUM_SPANS,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WernickeMeta {
    pub config: WernickeConfig,
    pub temperature: f32,
    pub param_count: usize,
    pub train_samples: usize,
    pub val_samples: usize,
    pub val_macro_act_f1: f32,
    pub val_macro_span_f1: f32,
    pub massive_train_count: usize,
    pub synthetic_train_count: usize,
    pub eval_overlap: usize,
}

impl Default for WernickeMeta {
    fn default() -> Self {
        Self {
            config: WernickeConfig::default(),
            temperature: 1.0,
            param_count: 0,
            train_samples: 0,
            val_samples: 0,
            val_macro_act_f1: 0.0,
            val_macro_span_f1: 0.0,
            massive_train_count: 0,
            synthetic_train_count: 0,
            eval_overlap: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WernickePrediction {
    pub act: DialogueAct,
    pub act_probs: [f32; WERNICKE_NUM_ACTS],
    pub tokens: Vec<String>,
    pub span_roles: Vec<WernickeSpanRole>,
    pub calibrated_confidence: f32,
    pub latency_ms: f32,
}

impl WernickePrediction {
    /// Extracts the surface text of tokens tagged with `role` (adapted from PR #6, `M98`).
    pub fn span_text(&self, role: WernickeSpanRole) -> Option<String> {
        let joined = self
            .tokens
            .iter()
            .zip(self.span_roles.iter())
            .filter(|&(_, r)| *r == role)
            .map(|(t, _)| t.trim())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        let trimmed = joined.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }
}

#[derive(Module, Debug)]
struct WernickeBlock {
    norm1: LayerNorm,
    qkv: Linear,
    out_proj: Linear,
    norm2: LayerNorm,
    ff1: Linear,
    ff2: Linear,
    act: Gelu,
    n_heads: usize,
    head_dim: usize,
}

impl WernickeBlock {
    fn new(d_model: usize, n_heads: usize, d_ff: usize, device: &Device) -> Self {
        let head_dim = d_model / n_heads.max(1);
        Self {
            norm1: LayerNormConfig::new(d_model).init(device),
            qkv: LinearConfig::new(d_model, d_model * 3).init(device),
            out_proj: LinearConfig::new(d_model, d_model).init(device),
            norm2: LayerNormConfig::new(d_model).init(device),
            ff1: LinearConfig::new(d_model, d_ff).init(device),
            ff2: LinearConfig::new(d_ff, d_model).init(device),
            act: Gelu::new(),
            n_heads,
            head_dim,
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, s, d] = x.dims();
        let h = self.norm1.forward(x.clone());
        let qkv = self.qkv.forward(h);
        let q = qkv
            .clone()
            .slice([0..b, 0..s, 0..d])
            .reshape([b, s, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = qkv
            .clone()
            .slice([0..b, 0..s, d..(2 * d)])
            .reshape([b, s, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = qkv
            .slice([0..b, 0..s, (2 * d)..(3 * d)])
            .reshape([b, s, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let scale = (self.head_dim as f32).sqrt().max(1.0);
        let scores = q.matmul(k.swap_dims(2, 3)) / scale;
        let attn = activation::softmax(scores, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, s, d]);
        let x = x + self.out_proj.forward(ctx);
        let h2 = self.norm2.forward(x.clone());
        let ff = self.ff2.forward(self.act.forward(self.ff1.forward(h2)));
        x + ff
    }
}

#[derive(Module, Debug)]
pub struct WernickeHead {
    char_emb: Embedding,
    ctx_proj: Linear,
    lang_emb: Embedding,
    pos_emb: Embedding,
    block1: WernickeBlock,
    block2: WernickeBlock,
    final_norm: LayerNorm,
    act_h1: Linear,
    act_out: Linear,
    span_h1: Linear,
    span_out: Linear,
    conf_h1: Linear,
    conf_out: Linear,
    gelu: Gelu,
    d_model: usize,
    max_tokens: usize,
    char_buckets: usize,
    ctx_dim: usize,
    #[module(skip)]
    temperature: f32,
}

impl WernickeHead {
    pub fn new(cfg: &WernickeConfig, device: &Device) -> Self {
        let seq_len = WERNICKE_CTX_TURNS + cfg.max_tokens;
        Self {
            char_emb: EmbeddingConfig::new(cfg.char_buckets, cfg.d_model).init(device),
            ctx_proj: LinearConfig::new(cfg.ctx_dim, cfg.d_model).init(device),
            lang_emb: EmbeddingConfig::new(8, cfg.d_model).init(device),
            pos_emb: EmbeddingConfig::new(seq_len, cfg.d_model).init(device),
            block1: WernickeBlock::new(cfg.d_model, cfg.n_heads, cfg.d_ff, device),
            block2: WernickeBlock::new(cfg.d_model, cfg.n_heads, cfg.d_ff, device),
            final_norm: LayerNormConfig::new(cfg.d_model).init(device),
            act_h1: LinearConfig::new(cfg.d_model * 2, cfg.d_model).init(device),
            act_out: LinearConfig::new(cfg.d_model, cfg.num_acts).init(device),
            span_h1: LinearConfig::new(cfg.d_model, cfg.d_model).init(device),
            span_out: LinearConfig::new(cfg.d_model, cfg.num_spans).init(device),
            conf_h1: LinearConfig::new(cfg.d_model * 2, 64).init(device),
            conf_out: LinearConfig::new(64, 1).init(device),
            gelu: Gelu::new(),
            d_model: cfg.d_model,
            max_tokens: cfg.max_tokens,
            char_buckets: cfg.char_buckets,
            ctx_dim: cfg.ctx_dim,
            temperature: 1.0,
        }
    }

    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    pub fn set_temperature(&mut self, t: f32) {
        self.temperature = t.clamp(0.25, 4.0);
    }

    pub fn param_count(&self) -> usize {
        self.num_params()
    }

    /// Forward pass:
    /// - `ctx_vecs`: `[B, 4, ctx_dim]` frozen `ContextualTextEncoder` embeddings (`[curr, p1, p2, p3]`).
    /// - `tok_buckets`: `[B, max_tokens * WERNICKE_CHAR_SLOTS]` int bucket IDs.
    /// - `lang_ids`: `[B]` int language buckets (`0..8`).
    /// - `tok_mask`: `[B, max_tokens]` float mask (`1.0` for real tokens, `0.0` for pad).
    ///
    /// Returns `(act_logits [B, 8], span_logits [B, max_tokens, 7], conf_logits [B, 1])`.
    pub fn forward(
        &self,
        ctx_vecs: Tensor<3>,
        tok_buckets: Tensor<2, Int>,
        lang_ids: Tensor<1, Int>,
        tok_mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<3>, Tensor<2>) {
        let [b, _, _] = ctx_vecs.dims();
        let t = self.max_tokens;
        let d = self.d_model;
        let seq_len = WERNICKE_CTX_TURNS + t;
        let device = ctx_vecs.device();

        let ctx_h = self.ctx_proj.forward(ctx_vecs); // [B, 4, d]
        let char_e = self
            .char_emb
            .forward(tok_buckets)
            .reshape([b, t, WERNICKE_CHAR_SLOTS, d])
            .mean_dim(2)
            .reshape([b, t, d]);
        let mask_3d = tok_mask.clone().reshape([b, t, 1]);
        let tok_h = char_e * mask_3d.clone();

        let mut x = Tensor::cat(vec![ctx_h, tok_h], 1); // [B, 4+t, d]
        let pos_idx: Vec<i32> = (0..seq_len as i32).collect();
        let pos_t = Tensor::<1, Int>::from_data(TensorData::new(pos_idx, [seq_len]), &device)
            .unsqueeze::<2>();
        let pos_e = self.pos_emb.forward(pos_t); // [1, seq_len, d]
        let lang_e = self
            .lang_emb
            .forward(lang_ids.reshape([b, 1]))
            .reshape([b, 1, d]);
        x = x + pos_e + lang_e;

        x = self.block1.forward(x);
        x = self.block2.forward(x);
        x = self.final_norm.forward(x);

        let cls = x.clone().slice([0..b, 0..1, 0..d]).reshape([b, d]);
        let tok_out = x.slice([0..b, WERNICKE_CTX_TURNS..seq_len, 0..d]); // [B, t, d]
        let mask_sum = tok_mask.sum_dim(1).clamp_min(1.0); // [B, 1]
        let tok_mean = (tok_out.clone() * mask_3d).sum_dim(1).reshape([b, d]) / mask_sum;
        let pooled = Tensor::cat(vec![cls, tok_mean], 1); // [B, 2*d]

        let act_logits = self.act_out.forward(self.gelu.forward(self.act_h1.forward(pooled.clone())));
        let span_logits = self.span_out.forward(self.gelu.forward(self.span_h1.forward(tok_out)));
        let conf_logits = self.conf_out.forward(self.gelu.forward(self.conf_h1.forward(pooled)));
        (act_logits, span_logits, conf_logits)
    }

    /// Runs single-turn multi-turn inference and returns predicted act, token spans, calibrated
    /// confidence, and latency in milliseconds.
    pub fn predict_turn(
        &self,
        lang: &LanguageTag,
        current_text: &str,
        prev_turns: &[String],
        ctx_enc: Option<&ContextualTextV2Handle>,
        device: &Device,
    ) -> Result<WernickePrediction, WorkspaceError> {
        let t0 = Instant::now();
        let tokens = wernicke_tokenize(current_text);
        let mut ctx_flat = vec![0.0f32; WERNICKE_CTX_TURNS * self.ctx_dim];
        if let Some(enc) = ctx_enc {
            let mut texts = Vec::with_capacity(WERNICKE_CTX_TURNS);
            texts.push(current_text.to_string());
            for p in prev_turns.iter().rev().take(WERNICKE_CTX_TURNS - 1) {
                texts.push(p.clone());
            }
            if let Ok(vecs) = enc.encode_sentences_owned(&texts, false, device) {
                for (slot, v) in vecs.into_iter().enumerate().take(WERNICKE_CTX_TURNS) {
                    if v.len() == self.ctx_dim {
                        let off = slot * self.ctx_dim;
                        ctx_flat[off..off + self.ctx_dim].copy_from_slice(&v);
                    }
                }
            }
        }
        let mut bucket_flat = vec![0i32; self.max_tokens * WERNICKE_CHAR_SLOTS];
        let mut mask_flat = vec![0.0f32; self.max_tokens];
        for (i, tok) in tokens.iter().enumerate().take(self.max_tokens) {
            mask_flat[i] = 1.0;
            let b = extract_char_ngram_buckets(tok, self.char_buckets);
            let off = i * WERNICKE_CHAR_SLOTS;
            bucket_flat[off..off + WERNICKE_CHAR_SLOTS].copy_from_slice(&b);
        }

        let ctx_t = Tensor::<3>::from_data(
            TensorData::new(ctx_flat, [1, WERNICKE_CTX_TURNS, self.ctx_dim]),
            device,
        );
        let bkt_t = Tensor::<2, Int>::from_data(
            TensorData::new(bucket_flat, [1, self.max_tokens * WERNICKE_CHAR_SLOTS]),
            device,
        );
        let lang_t =
            Tensor::<1, Int>::from_data(TensorData::new(vec![lang_to_bucket(lang)], [1]), device);
        let mask_t =
            Tensor::<2>::from_data(TensorData::new(mask_flat, [1, self.max_tokens]), device);

        let (act_logits, span_logits, conf_logits) = self.forward(ctx_t, bkt_t, lang_t, mask_t);
        let act_vec = act_logits.to_data().try_to_vec::<f32>().unwrap_or_default();
        let span_vec = span_logits.to_data().try_to_vec::<f32>().unwrap_or_default();
        let conf_raw = conf_logits
            .to_data()
            .try_to_vec::<f32>()
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0.0);

        let temp = self.temperature.max(0.25);
        let act_probs = softmax_fixed(&act_vec, temp);
        let (best_idx, best_prob) = act_probs
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((1, 0.5));
        let conf_head_p = 1.0 / (1.0 + (-conf_raw).exp());
        let calibrated_confidence = (0.55 * best_prob + 0.45 * conf_head_p).clamp(0.01, 0.99);

        let mut span_roles = Vec::with_capacity(tokens.len());
        for i in 0..tokens.len().min(self.max_tokens) {
            let off = i * WERNICKE_NUM_SPANS;
            let best_s = span_vec
                .get(off..off + WERNICKE_NUM_SPANS)
                .and_then(|slice| {
                    slice
                        .iter()
                        .copied()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .map(|(k, _)| k)
                })
                .unwrap_or(0);
            span_roles.push(WernickeSpanRole::from_idx(best_s));
        }

        Ok(WernickePrediction {
            act: dialogue_act_from_idx(best_idx),
            act_probs,
            tokens,
            span_roles,
            calibrated_confidence,
            latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
        })
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

fn softmax_fixed(logits: &[f32], temp: f32) -> [f32; WERNICKE_NUM_ACTS] {
    let mut out = [0.0f32; WERNICKE_NUM_ACTS];
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..WERNICKE_NUM_ACTS {
        let v = logits.get(i).copied().unwrap_or(0.0) / temp;
        if v > max_l {
            max_l = v;
        }
    }
    let mut sum = 0.0f32;
    for (i, slot) in out.iter_mut().enumerate() {
        let v = logits.get(i).copied().unwrap_or(0.0) / temp;
        let e = (v - max_l).exp();
        *slot = e;
        sum += e;
    }
    let denom = sum.max(1e-9);
    for slot in &mut out {
        *slot /= denom;
    }
    out
}

pub fn save_wernicke_meta(meta: &WernickeMeta, path: &Path) -> Result<(), WorkspaceError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        }
    }
    let body = serde_json::to_string_pretty(meta)
        .map_err(|e| WorkspaceError::Store(format!("serialize wernicke meta: {e}")))?;
    fs::write(path, body).map_err(|e| WorkspaceError::Store(e.to_string()))
}

pub fn load_wernicke_meta(path: &Path) -> Result<WernickeMeta, WorkspaceError> {
    let raw = fs::read_to_string(path).map_err(|e| WorkspaceError::Store(e.to_string()))?;
    serde_json::from_str(&raw).map_err(|e| WorkspaceError::Store(format!("parse wernicke meta: {e}")))
}

/// Loads `WernickeHead` + optional meta JSON from `ckpt_path`.
pub fn load_wernicke_from_path(ckpt_path: &Path, device: &Device) -> Result<WernickeHead, WorkspaceError> {
    let meta_path = ckpt_path.with_extension("meta.json");
    let meta = if meta_path.is_file() {
        load_wernicke_meta(&meta_path).unwrap_or_default()
    } else {
        WernickeMeta::default()
    };
    let mut model = WernickeHead::new(&meta.config, device).load_checkpoint(ckpt_path)?;
    model.set_temperature(meta.temperature);
    Ok(model)
}

// =============================================================================
// Training Pipeline (MASSIVE CC BY 4.0 train+dev + deterministic synthetic)
// =============================================================================

#[derive(Debug, Clone)]
pub struct WernickeTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub max_massive_per_lang: usize,
    pub synthetic_per_lang: usize,
    pub seed: u64,
}

impl Default for WernickeTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 24,
            batch_size: 64,
            lr: 1.0e-3,
            max_massive_per_lang: 1800,
            synthetic_per_lang: 3200,
            seed: 98,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WernickeTrainSample {
    pub lang: LanguageTag,
    pub prev_turns: Vec<String>,
    pub user_text: String,
    pub act: DialogueAct,
    pub spans: Vec<(String, WernickeSpanRole)>,
}

#[derive(Debug, Clone)]
pub struct WernickeTrainReport {
    pub param_count: usize,
    pub checkpoint_bytes: u64,
    pub train_samples: usize,
    pub val_samples: usize,
    pub massive_train_count: usize,
    pub synthetic_train_count: usize,
    pub eval_overlap: usize,
    pub best_val_macro_act_f1: f32,
    pub best_val_macro_span_f1: f32,
    pub temperature: f32,
    pub final_loss: f32,
    pub elapsed_secs: f32,
    pub checkpoint_path: String,
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x.max(1);
        self.0
    }
    fn usize(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() as usize) % n
        }
    }
    fn f32(&mut self) -> f32 {
        (self.next_u64() & 0x00ff_ffff) as f32 / (0x0100_0000 as f32)
    }
}

fn norm_dedup(s: &str) -> String {
    fold_for_ngram(s)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn norm_dedup_words(s: &str) -> String {
    tokenize_words(s)
        .into_iter()
        .map(|w| fold_for_ngram(&w))
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Applies lightweight realistic noise: accent drop, char duplication, char drop, or dropped space.
fn perturb_noisy(text: &str, rng: &mut Rng, prob: f32) -> String {
    if rng.f32() > prob {
        return text.to_string();
    }
    let mut s = text.to_string();
    match rng.usize(4) {
        0 => {
            // Strip accents
            s = s
                .chars()
                .map(|c| match c {
                    'á' | 'à' | 'â' | 'ã' | 'ä' => 'a',
                    'é' | 'è' | 'ê' | 'ë' => 'e',
                    'í' | 'ì' | 'î' | 'ï' => 'i',
                    'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
                    'ú' | 'ù' | 'û' | 'ü' => 'u',
                    'ç' => 'c',
                    'ñ' => 'n',
                    other => other,
                })
                .collect();
        }
        1 => {
            // Drop first space (simulates "oque", "whatis", "quees", "wasist")
            if let Some(pos) = s.find(' ') {
                if pos <= 6 {
                    s.remove(pos);
                }
            }
        }
        2 => {
            // Duplicate a letter in a content word
            let chars: Vec<char> = s.chars().collect();
            if chars.len() > 5 {
                let idx = 1 + rng.usize(chars.len() - 2);
                if chars[idx].is_alphabetic() {
                    let mut out = String::with_capacity(s.len() + 2);
                    for (i, &ch) in chars.iter().enumerate() {
                        out.push(ch);
                        if i == idx {
                            out.push(ch);
                        }
                    }
                    s = out;
                }
            }
        }
        _ => {
            // Drop trailing punctuation
            s = s.trim_end_matches(['.', '!', '?']).to_string();
        }
    }
    s
}

/// Loads normalized eval texts from `dialogue_noisy_suite.json` and `data/eval/massive/*.jsonl`
/// for strict train/eval deduplication (`Invariant 7`).
pub fn build_wernicke_eval_dedup_set() -> HashSet<String> {
    let mut set = HashSet::new();
    let noisy_raw = include_str!("dialogue_noisy_suite.json");
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(noisy_raw) {
        if let Some(arr) = val.get("examples").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(t) = item.get("user_text").and_then(|v| v.as_str()) {
                    set.insert(norm_dedup_words(t));
                }
            }
        }
    }
    for lang in ["en", "pt", "es", "de"] {
        let p = format!("data/eval/massive/{lang}.jsonl");
        if let Ok(raw) = fs::read_to_string(&p) {
            for line in raw.lines() {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                    if let Some(u) = v.get("utt").and_then(|x| x.as_str()) {
                        set.insert(norm_dedup_words(u));
                    }
                }
            }
        }
    }
    set
}

#[derive(Deserialize)]
struct MassiveLine {
    #[serde(default)]
    scenario: String,
    #[serde(default)]
    intent: String,
    #[serde(default)]
    utt: String,
}

fn load_massive_train_samples(
    max_per_lang: usize,
    eval_set: &HashSet<String>,
    rng: &mut Rng,
) -> Vec<WernickeTrainSample> {
    let mut out = Vec::new();
    for lang_code in ["en", "pt", "es", "de"] {
        let p = format!("data/train/massive/{lang_code}.jsonl");
        let Ok(raw) = fs::read_to_string(&p) else {
            continue;
        };
        let lang = LanguageTag::new(lang_code);
        let mut kept = 0usize;
        for line in raw.lines() {
            if kept >= max_per_lang {
                break;
            }
            let Ok(row) = serde_json::from_str::<MassiveLine>(line) else {
                continue;
            };
            let utt = row.utt.trim();
            if utt.is_empty() || eval_set.contains(&norm_dedup_words(utt)) {
                continue;
            }
            let is_query = row.intent.contains("query")
                || row.intent.contains("factoid")
                || row.intent.contains("definition")
                || row.intent.contains("qa_")
                || row.scenario == "qa"
                || row.scenario == "weather"
                || row.scenario == "datetime"
                || utt.ends_with('?');
            let act = if is_query {
                DialogueAct::Query
            } else {
                DialogueAct::Assert
            };
            let user_text = perturb_noisy(utt, rng, 0.35);
            if eval_set.contains(&norm_dedup_words(&user_text)) {
                continue;
            }
            out.push(WernickeTrainSample {
                lang: lang.clone(),
                prev_turns: Vec::new(),
                user_text,
                act,
                spans: Vec::new(),
            });
            kept += 1;
        }
    }
    out
}

/// Generates balanced, deterministic code-generated synthetic multi-turn dialogue examples
/// covering all 8 `DialogueAct`s and all 6 non-`None` `WernickeSpanRole`s (`D-066`, no LLM).
pub fn generate_synthetic_wernicke_samples(
    per_lang: usize,
    eval_set: &HashSet<String>,
    seed: u64,
) -> Vec<WernickeTrainSample> {
    let mut rng = Rng(seed ^ 0x0009_8D1A_106E);
    let mut out = Vec::new();
    let per_act = (per_lang / WERNICKE_NUM_ACTS).max(1);

    struct LangLex {
        code: &'static str,
        nouns: &'static [&'static str],
        cats: &'static [&'static str],
        alts: &'static [(&'static str, &'static str)],
        pronouns: &'static [&'static str],
        unks: &'static [&'static str],
        names: &'static [&'static str],
    }

    let lexes = [
        LangLex {
            code: "en",
            nouns: &["wolf", "eagle", "salmon", "oak", "bicycle", "piano", "spoon", "bridge", "river", "cloud", "horse", "spider", "turtle", "lemon", "hammer", "candle", "train", "guitar", "shark", "maple"],
            cats: &["mammal", "bird", "fish", "tree", "vehicle", "instrument", "tool", "structure", "water", "weather", "animal", "insect", "reptile", "fruit", "device", "light", "transport", "music", "predator", "plant"],
            alts: &[("hound", "dog"), ("sofa", "couch"), ("lorry", "truck"), ("flat", "apartment"), ("lift", "elevator"), ("mug", "cup"), ("autumn", "fall"), ("biscuit", "cookie"), ("boot", "trunk"), ("chemist", "pharmacy")],
            pronouns: &["it", "he", "she", "they", "this", "that", "there"],
            unks: &["flarnix", "quibit", "drogon", "snorlax", "trelok", "morbix", "kalvex", "zintar", "pluvex", "grintok"],
            names: &["leo", "maya", "sam", "nina", "omar", "tess", "paul", "clara"],
        },
        LangLex {
            code: "pt",
            nouns: &["lobo", "aguia", "salmao", "carvalho", "bicicleta", "piano", "colher", "ponte", "rio", "nuvem", "cavalo", "aranha", "tartaruga", "limao", "martelo", "vela", "trem", "violao", "tubarao", "palmeira"],
            cats: &["mamifero", "ave", "peixe", "arvore", "veiculo", "instrumento", "ferramenta", "estrutura", "agua", "clima", "animal", "inseto", "reptil", "fruta", "objeto", "luz", "transporte", "musica", "predador", "planta"],
            alts: &[("cao", "cachorro"), ("sofa", "poltrona"), ("onibus", "coletivo"), ("carroca", "carro"), ("caneca", "xicara"), ("biscoito", "bolacha"), ("morada", "casa"), ("viatura", "carro"), ("caderno", "bloco"), ("maleta", "bolsa")],
            pronouns: &["ele", "ela", "isso", "isto", "eles", "la"],
            unks: &["flarnix", "quibito", "drogon", "trelok", "morbix", "kalvex", "zintar", "pluvex", "grintok", "xilvro"],
            names: &["pedro", "lara", "bruno", "sofia", "tiago", "clara", "lucas", "maria"],
        },
        LangLex {
            code: "es",
            nouns: &["lobo", "aguila", "salmon", "roble", "bicicleta", "piano", "cuchara", "puente", "rio", "nube", "caballo", "arana", "tortuga", "limon", "martillo", "vela", "tren", "guitarra", "tiburon", "palmera"],
            cats: &["mamifero", "ave", "pez", "arbol", "vehiculo", "instrumento", "herramienta", "estructura", "agua", "clima", "animal", "insecto", "reptil", "fruta", "objeto", "luz", "transporte", "musica", "depredador", "planta"],
            alts: &[("can", "perro"), ("auto", "coche"), ("piso", "apartamento"), ("zumo", "jugo"), ("bolso", "bolsa"), ("taza", "vaso"), ("silla", "asiento"), ("pluma", "boligrafo"), ("ordenador", "computadora"), ("bici", "bicicleta")],
            pronouns: &["el", "ella", "eso", "esto", "ellos", "alli"],
            unks: &["flarnix", "quibit", "drogon", "trelok", "morbix", "kalvex", "zintar", "pluvex", "grintok", "xilvro"],
            names: &["carlos", "elena", "diego", "lucia", "mateo", "sara", "hugo", "alba"],
        },
        LangLex {
            code: "de",
            nouns: &["wolf", "adler", "lachs", "eiche", "fahrrad", "klavier", "loffel", "brucke", "fluss", "wolke", "pferd", "spinne", "schildkrote", "zitrone", "hammer", "kerze", "zug", "gitarre", "hai", "palme"],
            cats: &["saugetier", "vogel", "fisch", "baum", "fahrzeug", "instrument", "werkzeug", "bauwerk", "wasser", "wetter", "tier", "insekt", "reptil", "obst", "objekt", "licht", "transport", "musik", "raubtier", "pflanze"],
            alts: &[("koter", "hund"), ("wagen", "auto"), ("stube", "zimmer"), ("becher", "tasse"), ("rad", "fahrrad"), ("mappe", "tasche"), ("kuli", "stift"), ("bude", "haus"), ("gaul", "pferd"), ("kahn", "boot")],
            pronouns: &["er", "sie", "es", "das", "dies", "dort"],
            unks: &["flarnix", "quibit", "drogon", "trelok", "morbix", "kalvex", "zintar", "pluvex", "grintok", "xilvro"],
            names: &["lukas", "emma", "jonas", "mila", "felix", "lena", "paul", "nora"],
        },
    ];

    for lx in &lexes {
        let lang = LanguageTag::new(lx.code);
        for act in WERNICKE_ACTS {
            let mut count = 0usize;
            let mut tries = 0usize;
            while count < per_act && tries < per_act * 6 {
                tries += 1;
                let n_idx = rng.usize(lx.nouns.len());
                let subj = lx.nouns[n_idx];
                let obj = lx.cats[n_idx];
                let wrong_obj = lx.cats[(n_idx + 1 + rng.usize(lx.cats.len() - 1)) % lx.cats.len()];
                let (rej_lex, pref_lex) = lx.alts[rng.usize(lx.alts.len())];
                let pron = lx.pronouns[rng.usize(lx.pronouns.len())];
                let unk = lx.unks[rng.usize(lx.unks.len())];
                let name = lx.names[rng.usize(lx.names.len())];

                let (prev_turns, text, spans): (Vec<String>, String, Vec<(String, WernickeSpanRole)>) =
                    match (lx.code, act) {
                        // --- Query ---
                        ("en", DialogueAct::Query) => match rng.usize(4) {
                            0 => (vec![], format!("what is a {subj}?"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            1 => (vec![], format!("whatis {subj}"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            2 => (vec![], format!("where is the {subj} now?"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            _ => (vec![format!("{name} has a {subj}")], format!("what kind is {subj}?"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                        },
                        ("pt", DialogueAct::Query) => match rng.usize(4) {
                            0 => (vec![], format!("o que é um {subj}?"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            1 => (vec![], format!("oque e {subj}"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            2 => (vec![], format!("cade o {subj} agora?"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            _ => (vec![format!("{name} tem um {subj}")], format!("qual tipo e {subj}?"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                        },
                        ("es", DialogueAct::Query) => match rng.usize(4) {
                            0 => (vec![], format!("que es un {subj}?"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            1 => (vec![], format!("quees {subj}"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            2 => (vec![], format!("donde esta el {subj}?"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            _ => (vec![format!("{name} tiene un {subj}")], format!("q tipo es {subj}?"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                        },
                        (_, DialogueAct::Query) => match rng.usize(4) {
                            0 => (vec![], format!("was ist ein {subj}?"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            1 => (vec![], format!("wasist {subj}"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            2 => (vec![], format!("wo ist das {subj}?"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            _ => (vec![format!("{name} hat ein {subj}")], format!("was fuer ein {subj}?"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                        },
                        // --- Assert ---
                        ("en", DialogueAct::Assert) => match rng.usize(3) {
                            0 => (vec![], format!("the {subj} is near the {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                            1 => (vec![], format!("{name} saw a {subj} today"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            _ => (vec![], format!("this {subj} looks very {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                        },
                        ("pt", DialogueAct::Assert) => match rng.usize(3) {
                            0 => (vec![], format!("o {subj} esta perto de {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                            1 => (vec![], format!("{name} viu um {subj} hj"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            _ => (vec![], format!("esse {subj} parece {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                        },
                        ("es", DialogueAct::Assert) => match rng.usize(3) {
                            0 => (vec![], format!("el {subj} esta cerca de {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                            1 => (vec![], format!("{name} vio un {subj} hoy"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            _ => (vec![], format!("ese {subj} parece {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                        },
                        (_, DialogueAct::Assert) => match rng.usize(3) {
                            0 => (vec![], format!("der {subj} ist nahe {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                            1 => (vec![], format!("{name} sah ein {subj} heute"), vec![(subj.into(), WernickeSpanRole::Subject)]),
                            _ => (vec![], format!("das {subj} wirkt wie {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                        },
                        // --- Teach ---
                        ("en", DialogueAct::Teach) => match rng.usize(3) {
                            0 => (vec![], format!("remember {subj} is a kind of {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                            1 => (vec![], format!("fyi a {subj} is a {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                            _ => (vec![], format!("note that {subj} is {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                        },
                        ("pt", DialogueAct::Teach) => match rng.usize(3) {
                            0 => (vec![], format!("lembra que {subj} e tipo de {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                            1 => (vec![], format!("{subj} eh um tipo d {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                            _ => (vec![], format!("anota ai {subj} e {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                        },
                        ("es", DialogueAct::Teach) => match rng.usize(3) {
                            0 => (vec![], format!("recuerda q {subj} es {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                            1 => (vec![], format!("el {subj} es un tipo de {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                            _ => (vec![], format!("nota {subj} es {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                        },
                        (_, DialogueAct::Teach) => match rng.usize(3) {
                            0 => (vec![], format!("merk dir {subj} ist {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                            1 => (vec![], format!("ein {subj} is eine art {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                            _ => (vec![], format!("notier {subj} is ein {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::Object)]),
                        },
                        // --- LexicalCorrect ---
                        ("en", DialogueAct::LexicalCorrect) => match rng.usize(3) {
                            0 => (vec![format!("{rej_lex} is a thing")], format!("actually say {pref_lex} instead of {rej_lex}"), vec![(pref_lex.into(), WernickeSpanRole::PreferredForm), (rej_lex.into(), WernickeSpanRole::RejectedForm)]),
                            1 => (vec![format!("{rej_lex} here")], format!("call it {pref_lex} not {rej_lex}"), vec![(pref_lex.into(), WernickeSpanRole::PreferredForm), (rej_lex.into(), WernickeSpanRole::RejectedForm)]),
                            _ => (vec![rej_lex.to_string()], format!("{pref_lex}, not {rej_lex}"), vec![(pref_lex.into(), WernickeSpanRole::PreferredForm), (rej_lex.into(), WernickeSpanRole::RejectedForm)]),
                        },
                        ("pt", DialogueAct::LexicalCorrect) => match rng.usize(3) {
                            0 => (vec![format!("{rej_lex} e algo")], format!("na real prefiro {pref_lex} nao {rej_lex}"), vec![(pref_lex.into(), WernickeSpanRole::PreferredForm), (rej_lex.into(), WernickeSpanRole::RejectedForm)]),
                            1 => (vec![format!("{rej_lex} aqui")], format!("chama de {pref_lex} em vez de {rej_lex}"), vec![(pref_lex.into(), WernickeSpanRole::PreferredForm), (rej_lex.into(), WernickeSpanRole::RejectedForm)]),
                            _ => (vec![rej_lex.to_string()], format!("fala {pref_lex} e n {rej_lex}"), vec![(pref_lex.into(), WernickeSpanRole::PreferredForm), (rej_lex.into(), WernickeSpanRole::RejectedForm)]),
                        },
                        ("es", DialogueAct::LexicalCorrect) => match rng.usize(3) {
                            0 => (vec![format!("{rej_lex} es algo")], format!("mejor di {pref_lex} en vez de {rej_lex}"), vec![(pref_lex.into(), WernickeSpanRole::PreferredForm), (rej_lex.into(), WernickeSpanRole::RejectedForm)]),
                            1 => (vec![format!("{rej_lex} aqui")], format!("usa {pref_lex} no {rej_lex}"), vec![(pref_lex.into(), WernickeSpanRole::PreferredForm), (rej_lex.into(), WernickeSpanRole::RejectedForm)]),
                            _ => (vec![rej_lex.to_string()], format!("prefiero {pref_lex} q {rej_lex}"), vec![(pref_lex.into(), WernickeSpanRole::PreferredForm), (rej_lex.into(), WernickeSpanRole::RejectedForm)]),
                        },
                        (_, DialogueAct::LexicalCorrect) => match rng.usize(3) {
                            0 => (vec![format!("{rej_lex} ist ein ding")], format!("sag lieber {pref_lex} statt {rej_lex}"), vec![(pref_lex.into(), WernickeSpanRole::PreferredForm), (rej_lex.into(), WernickeSpanRole::RejectedForm)]),
                            1 => (vec![format!("{rej_lex} hier")], format!("nenn es {pref_lex} nich {rej_lex}"), vec![(pref_lex.into(), WernickeSpanRole::PreferredForm), (rej_lex.into(), WernickeSpanRole::RejectedForm)]),
                            _ => (vec![rej_lex.to_string()], format!("{pref_lex} nicht {rej_lex}"), vec![(pref_lex.into(), WernickeSpanRole::PreferredForm), (rej_lex.into(), WernickeSpanRole::RejectedForm)]),
                        },
                        // --- FactualCorrect ---
                        ("en", DialogueAct::FactualCorrect) => match rng.usize(3) {
                            0 => (vec![format!("{subj} is {wrong_obj}")], format!("nah {subj} is {obj} not {wrong_obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::PreferredForm), (wrong_obj.into(), WernickeSpanRole::RejectedForm)]),
                            1 => (vec![format!("{subj} is {wrong_obj}")], format!("actually {subj} is {obj} not {wrong_obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::PreferredForm), (wrong_obj.into(), WernickeSpanRole::RejectedForm)]),
                            _ => (vec![format!("{subj} is {wrong_obj}")], format!("{subj} is not {wrong_obj} it is {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::PreferredForm), (wrong_obj.into(), WernickeSpanRole::RejectedForm)]),
                        },
                        ("pt", DialogueAct::FactualCorrect) => match rng.usize(3) {
                            0 => (vec![format!("{subj} e {wrong_obj}")], format!("na vdd {subj} eh {obj} nao {wrong_obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::PreferredForm), (wrong_obj.into(), WernickeSpanRole::RejectedForm)]),
                            1 => (vec![format!("{subj} e {wrong_obj}")], format!("ta errado {subj} eh {obj} n {wrong_obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::PreferredForm), (wrong_obj.into(), WernickeSpanRole::RejectedForm)]),
                            _ => (vec![format!("{subj} e {wrong_obj}")], format!("{subj} nao eh {wrong_obj} eh {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::PreferredForm), (wrong_obj.into(), WernickeSpanRole::RejectedForm)]),
                        },
                        ("es", DialogueAct::FactualCorrect) => match rng.usize(3) {
                            0 => (vec![format!("{subj} es {wrong_obj}")], format!("noo {subj} es {obj} no {wrong_obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::PreferredForm), (wrong_obj.into(), WernickeSpanRole::RejectedForm)]),
                            1 => (vec![format!("{subj} es {wrong_obj}")], format!("en realidad {subj} es {obj} no {wrong_obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::PreferredForm), (wrong_obj.into(), WernickeSpanRole::RejectedForm)]),
                            _ => (vec![format!("{subj} es {wrong_obj}")], format!("{subj} no es {wrong_obj} sino {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::PreferredForm), (wrong_obj.into(), WernickeSpanRole::RejectedForm)]),
                        },
                        (_, DialogueAct::FactualCorrect) => match rng.usize(3) {
                            0 => (vec![format!("{subj} ist {wrong_obj}")], format!("nein {subj} is {obj} nich {wrong_obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::PreferredForm), (wrong_obj.into(), WernickeSpanRole::RejectedForm)]),
                            1 => (vec![format!("{subj} ist {wrong_obj}")], format!("eigentlich is {subj} {obj} nich {wrong_obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::PreferredForm), (wrong_obj.into(), WernickeSpanRole::RejectedForm)]),
                            _ => (vec![format!("{subj} ist {wrong_obj}")], format!("{subj} is nich {wrong_obj} sondern {obj}"), vec![(subj.into(), WernickeSpanRole::Subject), (obj.into(), WernickeSpanRole::PreferredForm), (wrong_obj.into(), WernickeSpanRole::RejectedForm)]),
                        },
                        // --- FollowUp ---
                        ("en", DialogueAct::FollowUp) => match rng.usize(3) {
                            0 => (vec![format!("the {subj} is a {obj}")], format!("and does {pron} eat {obj} too?"), vec![(pron.into(), WernickeSpanRole::DeicticRef), (obj.into(), WernickeSpanRole::Object)]),
                            1 => (vec![format!("{name} bought a {subj}")], format!("where did {pron} put {pron}?"), vec![(pron.into(), WernickeSpanRole::DeicticRef)]),
                            _ => (vec![format!("we saw the {subj}")], format!("what else is near {pron}?"), vec![(pron.into(), WernickeSpanRole::DeicticRef)]),
                        },
                        ("pt", DialogueAct::FollowUp) => match rng.usize(3) {
                            0 => (vec![format!("o {subj} e um {obj}")], format!("e {pron} tb come {obj}?"), vec![(pron.into(), WernickeSpanRole::DeicticRef), (obj.into(), WernickeSpanRole::Object)]),
                            1 => (vec![format!("{name} comprou um {subj}")], format!("onde {pron} deixou isso?"), vec![(pron.into(), WernickeSpanRole::DeicticRef), ("isso".into(), WernickeSpanRole::DeicticRef)]),
                            _ => (vec![format!("o {subj} corre rapido")], format!("e {pron} e bom?"), vec![(pron.into(), WernickeSpanRole::DeicticRef)]),
                        },
                        ("es", DialogueAct::FollowUp) => match rng.usize(3) {
                            0 => (vec![format!("el {subj} es un {obj}")], format!("y {pron} come {obj} tb?"), vec![(pron.into(), WernickeSpanRole::DeicticRef), (obj.into(), WernickeSpanRole::Object)]),
                            1 => (vec![format!("{name} compro un {subj}")], format!("donde lo dejo {pron}?"), vec![(pron.into(), WernickeSpanRole::DeicticRef)]),
                            _ => (vec![format!("el {subj} corre rapido")], format!("y {pron} es bueno?"), vec![(pron.into(), WernickeSpanRole::DeicticRef)]),
                        },
                        (_, DialogueAct::FollowUp) => match rng.usize(3) {
                            0 => (vec![format!("die {subj} ist ein {obj}")], format!("und frisst {pron} auch {obj}?"), vec![(pron.into(), WernickeSpanRole::DeicticRef), (obj.into(), WernickeSpanRole::Object)]),
                            1 => (vec![format!("{name} kaufte ein {subj}")], format!("wo hat {pron} es hingelegt?"), vec![(pron.into(), WernickeSpanRole::DeicticRef), ("es".into(), WernickeSpanRole::DeicticRef)]),
                            _ => (vec![format!("der {subj} rennt schnell")], format!("und ist {pron} gut?"), vec![(pron.into(), WernickeSpanRole::DeicticRef)]),
                        },
                        // --- Clarify ---
                        ("en", DialogueAct::Clarify) => match rng.usize(3) {
                            0 => (vec![], format!("huh what even is {unk}"), vec![(unk.into(), WernickeSpanRole::Unknown)]),
                            1 => (vec![], format!("idk what {unk} means"), vec![(unk.into(), WernickeSpanRole::Unknown)]),
                            _ => (vec![], format!("sry what does {unk} mean?"), vec![(unk.into(), WernickeSpanRole::Unknown)]),
                        },
                        ("pt", DialogueAct::Clarify) => match rng.usize(3) {
                            0 => (vec![], format!("qq eh {unk}??"), vec![(unk.into(), WernickeSpanRole::Unknown)]),
                            1 => (vec![], format!("n entendi essa palavra {unk}"), vec![(unk.into(), WernickeSpanRole::Unknown)]),
                            _ => (vec![], format!("pode explicar {unk}?"), vec![(unk.into(), WernickeSpanRole::Unknown)]),
                        },
                        ("es", DialogueAct::Clarify) => match rng.usize(3) {
                            0 => (vec![], format!("q significa {unk}?"), vec![(unk.into(), WernickeSpanRole::Unknown)]),
                            1 => (vec![], format!("no entiendo q es {unk}"), vec![(unk.into(), WernickeSpanRole::Unknown)]),
                            _ => (vec![], format!("puedes explicar {unk}?"), vec![(unk.into(), WernickeSpanRole::Unknown)]),
                        },
                        (_, DialogueAct::Clarify) => match rng.usize(3) {
                            0 => (vec![], format!("was heist {unk} eigtl?"), vec![(unk.into(), WernickeSpanRole::Unknown)]),
                            1 => (vec![], format!("ich kenn das wort {unk} nich"), vec![(unk.into(), WernickeSpanRole::Unknown)]),
                            _ => (vec![], format!("kannst du {unk} erklaren?"), vec![(unk.into(), WernickeSpanRole::Unknown)]),
                        },
                        // --- Acknowledge ---
                        ("en", DialogueAct::Acknowledge) => match rng.usize(4) {
                            0 => (vec![format!("ok: {pref_lex}")], "got it thx a lot".into(), vec![]),
                            1 => (vec![format!("updated: {subj}")], "cool makes sense thanks".into(), vec![]),
                            2 => (vec![format!("{subj} is {obj}")], "yep exactlly right".into(), vec![]),
                            _ => (vec!["understood".to_string()], "awesome thank you".into(), vec![]),
                        },
                        ("pt", DialogueAct::Acknowledge) => match rng.usize(4) {
                            0 => (vec![format!("ok: {pref_lex}")], "blz valeu entendi".into(), vec![]),
                            1 => (vec![format!("atualizado: {subj}")], "show perfeito obg".into(), vec![]),
                            2 => (vec![format!("{subj} e {obj}")], "ok obrigado isso msm".into(), vec![]),
                            _ => (vec!["entendido".to_string()], "otimo valeu msm".into(), vec![]),
                        },
                        ("es", DialogueAct::Acknowledge) => match rng.usize(4) {
                            0 => (vec![format!("ok: {pref_lex}")], "vale grasias perfecto".into(), vec![]),
                            1 => (vec![format!("actualizado: {subj}")], "listo genial entendido".into(), vec![]),
                            2 => (vec![format!("{subj} es {obj}")], "si gracias exacto".into(), vec![]),
                            _ => (vec!["entendido".to_string()], "muy bien gracias".into(), vec![]),
                        },
                        (_, DialogueAct::Acknowledge) => match rng.usize(4) {
                            0 => (vec![format!("ok: {pref_lex}")], "alles klar danke dir".into(), vec![]),
                            1 => (vec![format!("aktualisiert: {subj}")], "super passt dankee".into(), vec![]),
                            2 => (vec![format!("{subj} ist {obj}")], "ja genau danke".into(), vec![]),
                            _ => (vec!["verstanden".to_string()], "gut vielen dank".into(), vec![]),
                        },
                        _ => (vec![], subj.to_string(), vec![]),
                    };

                let noisy = perturb_noisy(&text, &mut rng, 0.25);
                if eval_set.contains(&norm_dedup_words(&noisy)) {
                    continue;
                }
                out.push(WernickeTrainSample {
                    lang: lang.clone(),
                    prev_turns,
                    user_text: noisy,
                    act,
                    spans,
                });
                count += 1;
            }
        }
    }
    out
}

/// Computes macro-averaged F1 across `num_classes` from `(true_idx, pred_idx)` pairs.
pub fn compute_macro_f1(pairs: &[(usize, usize)], num_classes: usize, skip_class_zero: bool) -> f32 {
    let start = usize::from(skip_class_zero);
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for c in start..num_classes {
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut fn_ = 0usize;
        for &(t, p) in pairs {
            if t == c && p == c {
                tp += 1;
            } else if t != c && p == c {
                fp += 1;
            } else if t == c && p != c {
                fn_ += 1;
            }
        }
        if tp + fn_ == 0 && tp + fp == 0 {
            continue;
        }
        let denom = 2 * tp + fp + fn_;
        let f1 = if denom == 0 { 0.0 } else { (2 * tp) as f32 / denom as f32 };
        sum += f1;
        count += 1;
    }
    if count == 0 { 0.0 } else { sum / count as f32 }
}

struct PreparedSample {
    ctx_vec: Vec<f32>, // [WERNICKE_CTX_TURNS * ctx_dim]
    buckets: Vec<i32>, // [max_tokens * WERNICKE_CHAR_SLOTS]
    mask: Vec<f32>,    // [max_tokens]
    span_targets: Vec<i32>, // [max_tokens]
    span_mask: Vec<f32>,    // [max_tokens]
    lang_id: i32,
    act_target: i32,
}

fn prepare_samples(
    samples: &[WernickeTrainSample],
    cfg: &WernickeConfig,
    ctx_enc: Option<&ContextualTextV2Handle>,
    device: &Device,
) -> Vec<PreparedSample> {
    let mut emb_cache: HashMap<String, Vec<f32>> = HashMap::new();
    if let Some(enc) = ctx_enc {
        let mut unique: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for s in samples {
            for t in std::iter::once(&s.user_text).chain(s.prev_turns.iter()) {
                if seen.insert(t.clone()) {
                    unique.push(t.clone());
                }
            }
        }
        for chunk in unique.chunks(256) {
            if let Ok(vecs) = enc.encode_sentences_owned(chunk, false, device) {
                for (t, v) in chunk.iter().zip(vecs) {
                    if v.len() == cfg.ctx_dim {
                        emb_cache.insert(t.clone(), v);
                    }
                }
            }
        }
    }

    samples
        .iter()
        .map(|s| {
            let mut ctx_vec = vec![0.0f32; WERNICKE_CTX_TURNS * cfg.ctx_dim];
            if let Some(v) = emb_cache.get(&s.user_text) {
                ctx_vec[..cfg.ctx_dim].copy_from_slice(v);
            }
            for (slot, p) in s.prev_turns.iter().rev().take(WERNICKE_CTX_TURNS - 1).enumerate() {
                if let Some(v) = emb_cache.get(p) {
                    let off = (slot + 1) * cfg.ctx_dim;
                    ctx_vec[off..off + cfg.ctx_dim].copy_from_slice(v);
                }
            }

            let tokens = wernicke_tokenize(&s.user_text);
            let mut buckets = vec![0i32; cfg.max_tokens * WERNICKE_CHAR_SLOTS];
            let mut mask = vec![0.0f32; cfg.max_tokens];
            let mut span_targets = vec![0i32; cfg.max_tokens];
            let mut span_mask = vec![0.0f32; cfg.max_tokens];
            let has_labeled_spans = !s.spans.is_empty();
            for (i, tok) in tokens.iter().enumerate().take(cfg.max_tokens) {
                mask[i] = 1.0;
                let b = extract_char_ngram_buckets(tok, cfg.char_buckets);
                let off = i * WERNICKE_CHAR_SLOTS;
                buckets[off..off + WERNICKE_CHAR_SLOTS].copy_from_slice(&b);
                if has_labeled_spans {
                    span_mask[i] = 1.0;
                    let tok_n = normalize_token(tok);
                    let tok_f = fold_for_ngram(tok);
                    for (sp_txt, role) in &s.spans {
                        let sp_n = normalize_token(sp_txt);
                        let sp_f = fold_for_ngram(sp_txt);
                        if tok_n == sp_n || (!tok_f.is_empty() && tok_f == sp_f) {
                            span_targets[i] = role.to_idx() as i32;
                            break;
                        }
                    }
                }
            }

            PreparedSample {
                ctx_vec,
                buckets,
                mask,
                span_targets,
                span_mask,
                lang_id: lang_to_bucket(&s.lang),
                act_target: dialogue_act_to_idx(s.act) as i32,
            }
        })
        .collect()
}

fn eval_prepared(
    model: &WernickeHead,
    val: &[PreparedSample],
    cfg: &WernickeConfig,
    batch_size: usize,
    device: &Device,
) -> (f32, f32, f32) {
    let mut act_pairs = Vec::with_capacity(val.len());
    let mut span_pairs = Vec::new();
    let mut nll_sum = 0.0f32;
    for chunk in val.chunks(batch_size.max(1)) {
        let bs = chunk.len();
        let mut ctx_f = Vec::with_capacity(bs * WERNICKE_CTX_TURNS * cfg.ctx_dim);
        let mut bkt_f = Vec::with_capacity(bs * cfg.max_tokens * WERNICKE_CHAR_SLOTS);
        let mut lng_f = Vec::with_capacity(bs);
        let mut msk_f = Vec::with_capacity(bs * cfg.max_tokens);
        for s in chunk {
            ctx_f.extend_from_slice(&s.ctx_vec);
            bkt_f.extend_from_slice(&s.buckets);
            lng_f.push(s.lang_id);
            msk_f.extend_from_slice(&s.mask);
        }
        let ctx_t = Tensor::<3>::from_data(
            TensorData::new(ctx_f, [bs, WERNICKE_CTX_TURNS, cfg.ctx_dim]),
            device,
        );
        let bkt_t = Tensor::<2, Int>::from_data(
            TensorData::new(bkt_f, [bs, cfg.max_tokens * WERNICKE_CHAR_SLOTS]),
            device,
        );
        let lng_t = Tensor::<1, Int>::from_data(TensorData::new(lng_f, [bs]), device);
        let msk_t = Tensor::<2>::from_data(TensorData::new(msk_f, [bs, cfg.max_tokens]), device);

        let (act_logits, span_logits, _) = model.forward(ctx_t, bkt_t, lng_t, msk_t);
        let act_v = act_logits.to_data().try_to_vec::<f32>().unwrap_or_default();
        let spn_v = span_logits.to_data().try_to_vec::<f32>().unwrap_or_default();

        for (bi, s) in chunk.iter().enumerate() {
            let a_off = bi * cfg.num_acts;
            let probs = softmax_fixed(act_v.get(a_off..a_off + cfg.num_acts).unwrap_or(&[]), 1.0);
            let pred_a = probs
                .iter()
                .copied()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(k, _)| k)
                .unwrap_or(0);
            act_pairs.push((s.act_target as usize, pred_a));
            nll_sum -= probs
                .get(s.act_target as usize)
                .copied()
                .unwrap_or(1e-6)
                .max(1e-6)
                .ln();

            for ti in 0..cfg.max_tokens {
                if s.span_mask[ti] > 0.5 {
                    let s_off = (bi * cfg.max_tokens + ti) * cfg.num_spans;
                    let pred_s = spn_v
                        .get(s_off..s_off + cfg.num_spans)
                        .and_then(|sl| {
                            sl.iter()
                                .copied()
                                .enumerate()
                                .max_by(|a, b| a.1.total_cmp(&b.1))
                                .map(|(k, _)| k)
                        })
                        .unwrap_or(0);
                    span_pairs.push((s.span_targets[ti] as usize, pred_s));
                }
            }
        }
    }
    let act_f1 = compute_macro_f1(&act_pairs, cfg.num_acts, false);
    let span_f1 = compute_macro_f1(&span_pairs, cfg.num_spans, true);
    let nll = if val.is_empty() { 0.0 } else { nll_sum / val.len() as f32 };
    (act_f1, span_f1, nll)
}

/// Trains detached Neural Wernicke (`M98`) and writes checkpoint + `.meta.json`.
pub fn train_wernicke(
    ctx_ckpt_path: Option<&Path>,
    out_path: &Path,
    cfg: &WernickeTrainConfig,
    device: &Device,
) -> Result<WernickeTrainReport, WorkspaceError> {
    let t0 = Instant::now();
    let mut rng = Rng(cfg.seed);
    let eval_set = build_wernicke_eval_dedup_set();
    let massive = load_massive_train_samples(cfg.max_massive_per_lang, &eval_set, &mut rng);
    let massive_count = massive.len();
    let synth = generate_synthetic_wernicke_samples(cfg.synthetic_per_lang, &eval_set, cfg.seed);
    let synth_count = synth.len();

    let mut all = massive;
    all.extend(synth);
    // Double-check strict eval dedup (`overlap == 0`).
    let eval_overlap = all
        .iter()
        .filter(|s| eval_set.contains(&norm_dedup_words(&s.user_text)))
        .count();
    let _ = norm_dedup("");

    // Deterministic Fisher-Yates shuffle.
    for i in (1..all.len()).rev() {
        let j = rng.usize(i + 1);
        all.swap(i, j);
    }

    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();
    let model_cfg = WernickeConfig::default();
    let ctx_enc = ctx_ckpt_path.and_then(|p| {
        if p.is_file() {
        let bpe_p = p.parent().unwrap_or_else(|| Path::new("data/checkpoints"))
            .join(ContextualTextV2Handle::DEFAULT_BPE_NAME);
        ContextualTextV2Handle::load_from_ckpt_and_bpe(p, &bpe_p, &infer_dev).ok()
        } else {
            None
        }
    });
    println!(
        "[m98] data: massive_train={massive_count} synthetic={synth_count} total={} eval_overlap={eval_overlap} ctx_encoder={}",
        all.len(),
        ctx_enc.is_some()
    );

    let prepared = prepare_samples(&all, &model_cfg, ctx_enc.as_ref(), &infer_dev);
    drop(ctx_enc);
    let val_n = (prepared.len() / 10).clamp(1, 1500);
    let (val_set, train_set) = prepared.split_at(val_n);

    let mut model = WernickeHead::new(&model_cfg, &train_dev);
    let param_count = model.param_count();
    let mut optim = AdamWConfig::new().with_weight_decay(1.0e-2).init();

    let mut best_score = -1.0f32;
    let mut best_act_f1 = 0.0f32;
    let mut best_span_f1 = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut indices: Vec<usize> = (0..train_set.len()).collect();

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        }
    }

    for epoch in 0..cfg.epochs {
        for i in (1..indices.len()).rev() {
            let j = rng.usize(i + 1);
            indices.swap(i, j);
        }
        let prog = epoch as f64 / cfg.epochs.max(1) as f64;
        let lr = cfg.lr * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()) + 1.0e-5;
        let mut loss_sum = 0.0f32;
        let mut steps = 0usize;

        for chunk in indices.chunks(cfg.batch_size.max(1)) {
            let bs = chunk.len();
            let mut ctx_f = Vec::with_capacity(bs * WERNICKE_CTX_TURNS * model_cfg.ctx_dim);
            let mut bkt_f = Vec::with_capacity(bs * model_cfg.max_tokens * WERNICKE_CHAR_SLOTS);
            let mut lng_f = Vec::with_capacity(bs);
            let mut msk_f = Vec::with_capacity(bs * model_cfg.max_tokens);
            let mut act_t = Vec::with_capacity(bs);
            let mut spn_t = Vec::with_capacity(bs * model_cfg.max_tokens);
            let mut spn_m = Vec::with_capacity(bs * model_cfg.max_tokens);
            for &idx in chunk {
                let s = &train_set[idx];
                ctx_f.extend_from_slice(&s.ctx_vec);
                bkt_f.extend_from_slice(&s.buckets);
                lng_f.push(s.lang_id);
                msk_f.extend_from_slice(&s.mask);
                act_t.push(s.act_target);
                spn_t.extend_from_slice(&s.span_targets);
                spn_m.extend_from_slice(&s.span_mask);
            }
            let ctx_tensor = Tensor::<3>::from_data(
                TensorData::new(ctx_f, [bs, WERNICKE_CTX_TURNS, model_cfg.ctx_dim]),
                &train_dev,
            );
            let bkt_tensor = Tensor::<2, Int>::from_data(
                TensorData::new(bkt_f, [bs, model_cfg.max_tokens * WERNICKE_CHAR_SLOTS]),
                &train_dev,
            );
            let lng_tensor = Tensor::<1, Int>::from_data(TensorData::new(lng_f, [bs]), &train_dev);
            let msk_tensor = Tensor::<2>::from_data(
                TensorData::new(msk_f, [bs, model_cfg.max_tokens]),
                &train_dev,
            );
            let act_target_t =
                Tensor::<1, Int>::from_data(TensorData::new(act_t.clone(), [bs]), &train_dev);
            let spn_target_t = Tensor::<2, Int>::from_data(
                TensorData::new(spn_t, [bs, model_cfg.max_tokens]),
                &train_dev,
            );
            let spn_mask_t = Tensor::<2>::from_data(
                TensorData::new(spn_m, [bs, model_cfg.max_tokens]),
                &train_dev,
            );

            let (act_logits, span_logits, conf_logits) =
                model.forward(ctx_tensor, bkt_tensor, lng_tensor, msk_tensor);

            // 1. Act cross-entropy
            let act_log_p = activation::log_softmax(act_logits.clone(), 1);
            let act_one_hot = act_target_t.clone().one_hot::<2>(model_cfg.num_acts).float();
            let act_loss = -(act_log_p * act_one_hot).sum_dim(1).mean();

            // 2. Masked span cross-entropy
            let spn_log_p = activation::log_softmax(
                span_logits.reshape([bs * model_cfg.max_tokens, model_cfg.num_spans]),
                1,
            );
            let spn_one_hot = spn_target_t
                .reshape([bs * model_cfg.max_tokens])
                .one_hot::<2>(model_cfg.num_spans)
                .float();
            let spn_tok_loss = -(spn_log_p * spn_one_hot).sum_dim(1).reshape([bs, model_cfg.max_tokens]);
            let spn_denom = spn_mask_t.clone().sum().clamp_min(1.0);
            let spn_loss = (spn_tok_loss * spn_mask_t).sum() / spn_denom;

            // 3. Confidence BCE predicting whether act argmax is correct
            let act_pred_v = act_logits.clone().detach().to_data().try_to_vec::<f32>().unwrap_or_default();
            let corr: Vec<f32> = (0..bs)
                .map(|bi| {
                    let off = bi * model_cfg.num_acts;
                    let pk = act_pred_v
                        .get(off..off + model_cfg.num_acts)
                        .and_then(|sl| {
                            sl.iter()
                                .copied()
                                .enumerate()
                                .max_by(|a, b| a.1.total_cmp(&b.1))
                                .map(|(k, _)| k as i32)
                        })
                        .unwrap_or(0);
                    if pk == act_t[bi] { 1.0 } else { 0.0 }
                })
                .collect();
            let corr_t = Tensor::<2>::from_data(TensorData::new(corr, [bs, 1]), &train_dev);
            let conf_p = activation::sigmoid(conf_logits).clamp(1e-5, 1.0 - 1e-5);
            let conf_loss =
                -(corr_t.clone() * conf_p.clone().log() + (corr_t.neg() + 1.0) * (conf_p.neg() + 1.0).log())
                    .mean();

            let loss = act_loss + spn_loss * 1.5 + conf_loss * 0.4;
            let loss_val = loss.clone().into_scalar::<f32>();
            loss_sum += loss_val;
            steps += 1;

            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(lr, model, grads);
        }

        final_loss = if steps > 0 { loss_sum / steps as f32 } else { 0.0 };
        let (va_f1, vs_f1, va_nll) = eval_prepared(&model, val_set, &model_cfg, 128, &train_dev);
        let comb = 0.5 * (va_f1 + vs_f1);
        println!(
            "[m98] epoch {:2}/{:2} | loss={final_loss:.4} | val_act_f1={:.2}% val_span_f1={:.2}% val_comb={:.2}% val_nll={va_nll:.4} | lr={lr:.5}",
            epoch + 1,
            cfg.epochs,
            va_f1 * 100.0,
            vs_f1 * 100.0,
            comb * 100.0
        );
        if comb > best_score {
            best_score = comb;
            best_act_f1 = va_f1;
            best_span_f1 = vs_f1;
            model.save_checkpoint(out_path)?;
        }
    }

    let checkpoint_bytes = fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    let meta = WernickeMeta {
        config: model_cfg,
        temperature: 1.0,
        param_count,
        train_samples: train_set.len(),
        val_samples: val_set.len(),
        val_macro_act_f1: best_act_f1,
        val_macro_span_f1: best_span_f1,
        massive_train_count: massive_count,
        synthetic_train_count: synth_count,
        eval_overlap,
    };
    let meta_path = out_path.with_extension("meta.json");
    save_wernicke_meta(&meta, &meta_path)?;

    Ok(WernickeTrainReport {
        param_count,
        checkpoint_bytes,
        train_samples: train_set.len(),
        val_samples: val_set.len(),
        massive_train_count: massive_count,
        synthetic_train_count: synth_count,
        eval_overlap,
        best_val_macro_act_f1: best_act_f1,
        best_val_macro_span_f1: best_span_f1,
        temperature: 1.0,
        final_loss,
        elapsed_secs: t0.elapsed().as_secs_f32(),
        checkpoint_path: out_path.display().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_ngram_buckets_are_deterministic_and_typo_resilient() {
        let cfg = WernickeConfig::default();
        let a = extract_char_ngram_buckets("cachorro", cfg.char_buckets);
        let b = extract_char_ngram_buckets("cachoro", cfg.char_buckets);
        let shared = a.iter().filter(|&&x| x != 0 && b.contains(&x)).count();
        assert!(shared >= 2, "expected shared char n-grams between cachoro/cachorro: a={a:?} b={b:?}");
    }

    #[test]
    fn wernicke_forward_shapes_size_and_checkpoint_roundtrip() {
        let device = Device::flex();
        let cfg = WernickeConfig::default();
        let model = WernickeHead::new(&cfg, &device);
        let params = model.param_count();
        assert!(params > 500_000 && params < 2_500_000, "unexpected params={params}");

        let pred = model
            .predict_turn(&LanguageTag::pt(), "oque e um cachoro?", &[], None, &device)
            .expect("predict_turn");
        assert_eq!(pred.tokens.len(), 4);
        assert_eq!(pred.span_roles.len(), 4);
        assert!((pred.act_probs.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(pred.calibrated_confidence > 0.0 && pred.calibrated_confidence < 1.0);

        let tmp = std::env::temp_dir().join("neuroaxis_m98_roundtrip.bpk");
        model.save_checkpoint(&tmp).expect("save");
        let sz = fs::metadata(&tmp).expect("stat").len();
        assert!(sz < 10 * 1024 * 1024, "expected <10MB checkpoint, got {sz}");
        let loaded = WernickeHead::new(&cfg, &device).load_checkpoint(&tmp).expect("load");
        let _ = fs::remove_file(&tmp);
        assert_eq!(loaded.param_count(), params);
    }

    #[test]
    fn synthetic_wernicke_data_has_zero_eval_overlap() {
        let eval_set = build_wernicke_eval_dedup_set();
        let samples = generate_synthetic_wernicke_samples(160, &eval_set, 98);
        assert!(!samples.is_empty());
        let overlap = samples
            .iter()
            .filter(|s| eval_set.contains(&norm_dedup_words(&s.user_text)))
            .count();
        assert_eq!(overlap, 0, "expected strict zero eval overlap");
    }
}
