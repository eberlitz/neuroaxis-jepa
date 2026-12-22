//! Lightweight neural Thought-to-Text Decoder ("Broca's Area") translating continuous
//! Global Workspace state (`workspace_summary`, slow `context_state`, `SpeechCueFeatures`)
//! into structured discourse intents, clause gating, stylistic realization, and grounded
//! recall queries without an autoregressive token LLM.

use std::path::Path;
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{TensorData, activation};
use neuroaxis_core::{
    CognitiveAction, ConceptId, LanguageTag, PartOfSpeech, SemanticCategory, blend_unit_vecs,
    cosine_similarity, deterministic_unit_vec, l2_normalize, stable_hash,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::grammar_rules::{GrammarRuleStore, default_grammar_rule_store};
use crate::model::{WorkspaceError, l2_normalize_rows};
use crate::qa::MemoryQaResult;

/// Number of high-level discourse intents predicted by [`SpeechDecoderModule`].
pub const NUM_DISCOURSE_INTENTS: usize = 10;

/// Number of continuous clause realization gates (`[subject, predicate, modifier, relation, recall, uncertainty]`).
pub const NUM_CLAUSE_SLOTS: usize = 6;

/// Number of latent phrasing/register style variants predicted by [`SpeechDecoderModule`].
pub const NUM_STYLE_VARIANTS: usize = 4;

/// Dimensionality of [`SpeechCueFeatures`].
pub const SPEECH_CUE_DIM: usize = 16;

const LAYER_NORM_EPS: f64 = 1e-5;

/// Discourse intent class predicted by "Broca's Area" directly from workspace latent state.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub enum DiscourseIntent {
    NarrativeAction,
    PerceptualObservation,
    UncertainNameless,
    ProvisionalHypothesis,
    CuriosityQuestion,
    RelationalAssertion,
    GroundedQaAnswer,
    SleepConsolidation,
    CrossLingualBinding,
    AssociativeReflection,
    ConsentedImitation,
}

impl DiscourseIntent {
    /// Ordered list of all 10 [`DiscourseIntent`] classes.
    pub const ALL: [Self; NUM_DISCOURSE_INTENTS] = [
        Self::NarrativeAction,
        Self::PerceptualObservation,
        Self::UncertainNameless,
        Self::ProvisionalHypothesis,
        Self::CuriosityQuestion,
        Self::RelationalAssertion,
        Self::GroundedQaAnswer,
        Self::SleepConsolidation,
        Self::CrossLingualBinding,
        Self::AssociativeReflection,
    ];

    /// Zero-based index into intent logit arrays (`0..10`).
    pub const fn index(self) -> usize {
        match self {
            Self::NarrativeAction => 0,
            Self::PerceptualObservation => 1,
            Self::UncertainNameless => 2,
            Self::ProvisionalHypothesis => 3,
            Self::CuriosityQuestion => 4,
            Self::RelationalAssertion => 5,
            Self::GroundedQaAnswer => 6,
            Self::SleepConsolidation => 7,
            Self::CrossLingualBinding => 8,
            Self::AssociativeReflection => 9,
            // Explicit policy-gated voice intent; maps to RelationalAssertion slot in frozen 10-way Broca head.
            Self::ConsentedImitation => 5,
        }
    }

    /// Maps an index (`0..10`) back to [`DiscourseIntent`].
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::NarrativeAction),
            1 => Some(Self::PerceptualObservation),
            2 => Some(Self::UncertainNameless),
            3 => Some(Self::ProvisionalHypothesis),
            4 => Some(Self::CuriosityQuestion),
            5 => Some(Self::RelationalAssertion),
            6 => Some(Self::GroundedQaAnswer),
            7 => Some(Self::SleepConsolidation),
            8 => Some(Self::CrossLingualBinding),
            9 => Some(Self::AssociativeReflection),
            _ => None,
        }
    }

    /// Stable human-readable label used in telemetry and training summaries.
    pub const fn label(self) -> &'static str {
        match self {
            Self::NarrativeAction => "narrative_action",
            Self::PerceptualObservation => "perceptual_observation",
            Self::UncertainNameless => "uncertain_nameless",
            Self::ProvisionalHypothesis => "provisional_hypothesis",
            Self::CuriosityQuestion => "curiosity_question",
            Self::RelationalAssertion => "relational_assertion",
            Self::GroundedQaAnswer => "grounded_qa_answer",
            Self::SleepConsolidation => "sleep_consolidation",
            Self::CrossLingualBinding => "cross_lingual_binding",
            Self::AssociativeReflection => "associative_reflection",
            Self::ConsentedImitation => "consented_imitation",
        }
    }
}

/// Real-time structural, epistemic, and affective cue vector feeding [`SpeechDecoderModule`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeechCueFeatures {
    pub has_verb: f32,
    pub has_subject: f32,
    pub has_object_or_loc: f32,
    pub has_adj: f32,
    pub has_recall: f32,
    pub has_relation: f32,
    pub has_nameless: f32,
    pub has_provisional: f32,
    pub has_curiosity_question: f32,
    pub has_qa_answer: f32,
    pub has_sleep_milestone: f32,
    pub has_induction_or_bind: f32,
    pub surprise_norm: f32,
    pub free_energy_norm: f32,
    pub is_portuguese: f32,
    pub is_idle: f32,
}

impl SpeechCueFeatures {
    /// Packs the 16 cue scalars in canonical input order.
    pub fn to_vec(self) -> [f32; SPEECH_CUE_DIM] {
        [
            self.has_verb,
            self.has_subject,
            self.has_object_or_loc,
            self.has_adj,
            self.has_recall,
            self.has_relation,
            self.has_nameless,
            self.has_provisional,
            self.has_curiosity_question,
            self.has_qa_answer,
            self.has_sleep_milestone,
            self.has_induction_or_bind,
            self.surprise_norm,
            self.free_energy_norm,
            self.is_portuguese,
            self.is_idle,
        ]
    }
}

/// Architecture hyperparameters for [`SpeechDecoderModule`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechDecoderConfig {
    pub dim: usize,
    pub hidden1: usize,
    pub hidden2: usize,
}

impl SpeechDecoderConfig {
    /// Canonical decoder shape matched to `dim` (`256d -> [192 -> 128]`).
    pub fn for_dim(dim: usize) -> Self {
        Self {
            dim: dim.max(1),
            hidden1: 192,
            hidden2: 128,
        }
    }
}

/// Burn multi-head neural decoder ("Broca's Area") projecting continuous thought tensors
/// (`workspace_summary`, `context_state`, `SpeechCueFeatures`) onto discourse plans and
/// a `dim`-dimensional recall query vector.
#[derive(Module, Debug)]
pub struct SpeechDecoderModule {
    pub fc1: Linear,
    pub ln1: LayerNorm,
    pub fc2: Linear,
    pub ln2: LayerNorm,
    pub intent_head: Linear,
    pub slot_head: Linear,
    pub style_head: Linear,
    pub concept_proj: Linear,
    pub dim: usize,
    pub hidden1: usize,
    pub hidden2: usize,
}

impl SpeechDecoderModule {
    /// Initializes [`SpeechDecoderModule`] on `device`.
    pub fn new(config: &SpeechDecoderConfig, device: &Device) -> Self {
        let d = config.dim.max(1);
        let h1 = config.hidden1.max(32);
        let h2 = config.hidden2.max(32);
        let in_dim = d * 2 + SPEECH_CUE_DIM;
        Self {
            fc1: LinearConfig::new(in_dim, h1).init(device),
            ln1: LayerNormConfig::new(h1)
                .with_epsilon(LAYER_NORM_EPS)
                .init(device),
            fc2: LinearConfig::new(h1, h2).init(device),
            ln2: LayerNormConfig::new(h2)
                .with_epsilon(LAYER_NORM_EPS)
                .init(device),
            intent_head: LinearConfig::new(h2, NUM_DISCOURSE_INTENTS).init(device),
            slot_head: LinearConfig::new(h2, NUM_CLAUSE_SLOTS).init(device),
            style_head: LinearConfig::new(h2, NUM_STYLE_VARIANTS).init(device),
            concept_proj: LinearConfig::new(h2, d).init(device),
            dim: d,
            hidden1: h1,
            hidden2: h2,
        }
    }

    /// Runs a batched forward pass, returning
    /// `(intent_logits [B, 10], slot_logits [B, 6], style_logits [B, 4], concept_query [B, dim])`.
    pub fn forward(
        &self,
        ws_summary: Tensor<2>,
        ctx_state: Tensor<2>,
        cues: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>) {
        let w_norm = l2_normalize_rows(ws_summary, self.dim);
        let c_norm = l2_normalize_rows(ctx_state, self.dim);
        let feat = Tensor::cat(vec![w_norm, c_norm, cues], 1);
        let h1 = activation::gelu(self.ln1.forward(self.fc1.forward(feat)));
        let h2 = activation::gelu(self.ln2.forward(self.fc2.forward(h1)));
        let intent_logits = self.intent_head.forward(h2.clone());
        let slot_logits = self.slot_head.forward(h2.clone());
        let style_logits = self.style_head.forward(h2.clone());
        let concept_query = l2_normalize_rows(self.concept_proj.forward(h2), self.dim);
        (intent_logits, slot_logits, style_logits, concept_query)
    }

    /// Persists decoder weights in canonical FP32 Burn `.bpk` format via `ModuleRecord`.
    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        neuroaxis_grounding::save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    /// Loads decoder weights from a Burn `.bpk` checkpoint.
    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

/// Decoded neural discourse plan emitted by [`HostSpeechDecoderCache::infer`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedSpeechPlan {
    pub intent: DiscourseIntent,
    pub intent_confidence: f32,
    pub intent_probs: [f32; NUM_DISCOURSE_INTENTS],
    pub slot_gates: [f32; NUM_CLAUSE_SLOTS],
    pub style_variant: usize,
    pub concept_query: Vec<f32>,
}

/// Zero-stall CPU mirror of a trained [`SpeechDecoderModule`], matching Burn GPU inference
/// within `< 1e-4` without adding Vulkan readbacks on awake epochs.
#[derive(Debug, Clone)]
pub struct HostSpeechDecoderCache {
    dim: usize,
    hidden1: usize,
    hidden2: usize,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    ln1_gamma: Vec<f32>,
    ln1_beta: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
    ln2_gamma: Vec<f32>,
    ln2_beta: Vec<f32>,
    intent_w: Vec<f32>,
    intent_b: Vec<f32>,
    slot_w: Vec<f32>,
    slot_b: Vec<f32>,
    style_w: Vec<f32>,
    style_b: Vec<f32>,
    concept_w: Vec<f32>,
    concept_b: Vec<f32>,
}

fn exact_erf(z: f32) -> f32 {
    let sign = if z < 0.0 { -1.0_f64 } else { 1.0_f64 };
    let az = f64::from(z.abs());
    let t = 1.0 / (1.0 + 0.3275911 * az);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    let y = 1.0 - poly * (-az * az).exp();
    (sign * y) as f32
}

fn exact_gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + exact_erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn linear_forward_host(input: &[f32], w: &[f32], b: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
    let mut out = b.to_vec();
    for (i, &xi) in input.iter().take(in_dim).enumerate() {
        if xi.abs() <= 1e-8 {
            continue;
        }
        let row = &w[i * out_dim..(i + 1) * out_dim];
        for (dst, &wij) in out.iter_mut().zip(row.iter()) {
            *dst += xi * wij;
        }
    }
    out
}

fn layernorm_gelu_host(vec: &mut [f32], gamma: &[f32], beta: &[f32]) {
    let n_f = vec.len().max(1) as f32;
    let mean = vec.iter().sum::<f32>() / n_f;
    let var = vec.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n_f;
    let inv_std = 1.0 / (var + (LAYER_NORM_EPS as f32)).sqrt();
    for idx in 0..vec.len() {
        let normed = (vec[idx] - mean) * inv_std * gamma[idx] + beta[idx];
        vec[idx] = exact_gelu(normed);
    }
}

fn softmax_slice(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum > 1e-8 && sum.is_finite() {
        for v in &mut exps {
            *v /= sum;
        }
    }
    exps
}

fn sigmoid_scalar(x: f32) -> f32 {
    let clamped = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-clamped).exp())
}

impl HostSpeechDecoderCache {
    /// Extracts all weights in a single batched tensor readback from `module`.
    pub fn from_module(module: &SpeechDecoderModule) -> Result<Self, WorkspaceError> {
        let d = module.dim;
        let h1 = module.hidden1;
        let h2 = module.hidden2;
        let in_dim = d * 2 + SPEECH_CUE_DIM;
        let dev = module.fc1.weight.val().device();

        macro_rules! opt_vec {
            ($opt:expr, $len:expr) => {
                $opt.as_ref()
                    .map(|p| p.val().reshape([$len]))
                    .unwrap_or_else(|| Tensor::<1>::zeros([$len], &dev))
            };
        }

        let parts = vec![
            module.fc1.weight.val().reshape([in_dim * h1]),
            opt_vec!(module.fc1.bias, h1),
            module.ln1.gamma.val().reshape([h1]),
            opt_vec!(module.ln1.beta, h1),
            module.fc2.weight.val().reshape([h1 * h2]),
            opt_vec!(module.fc2.bias, h2),
            module.ln2.gamma.val().reshape([h2]),
            opt_vec!(module.ln2.beta, h2),
            module.intent_head.weight.val().reshape([h2 * NUM_DISCOURSE_INTENTS]),
            opt_vec!(module.intent_head.bias, NUM_DISCOURSE_INTENTS),
            module.slot_head.weight.val().reshape([h2 * NUM_CLAUSE_SLOTS]),
            opt_vec!(module.slot_head.bias, NUM_CLAUSE_SLOTS),
            module.style_head.weight.val().reshape([h2 * NUM_STYLE_VARIANTS]),
            opt_vec!(module.style_head.bias, NUM_STYLE_VARIANTS),
            module.concept_proj.weight.val().reshape([h2 * d]),
            opt_vec!(module.concept_proj.bias, d),
        ];

        let flat = Tensor::cat(parts, 0)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        let mut off = 0usize;
        let mut take = |len: usize| -> Result<Vec<f32>, WorkspaceError> {
            let next = off + len;
            let slice = flat
                .get(off..next)
                .ok_or_else(|| {
                    WorkspaceError::TensorRead("truncated speech decoder weight cache".to_string())
                })?
                .to_vec();
            off = next;
            Ok(slice)
        };

        Ok(Self {
            dim: d,
            hidden1: h1,
            hidden2: h2,
            fc1_w: take(in_dim * h1)?,
            fc1_b: take(h1)?,
            ln1_gamma: take(h1)?,
            ln1_beta: take(h1)?,
            fc2_w: take(h1 * h2)?,
            fc2_b: take(h2)?,
            ln2_gamma: take(h2)?,
            ln2_beta: take(h2)?,
            intent_w: take(h2 * NUM_DISCOURSE_INTENTS)?,
            intent_b: take(NUM_DISCOURSE_INTENTS)?,
            slot_w: take(h2 * NUM_CLAUSE_SLOTS)?,
            slot_b: take(NUM_CLAUSE_SLOTS)?,
            style_w: take(h2 * NUM_STYLE_VARIANTS)?,
            style_b: take(NUM_STYLE_VARIANTS)?,
            concept_w: take(h2 * d)?,
            concept_b: take(d)?,
        })
    }

    /// Loads a `.bpk` [`SpeechDecoderModule`] checkpoint onto `device` and builds a zero-stall host cache.
    pub fn load_checkpoint(
        path: &Path,
        dim: usize,
        device: &Device,
    ) -> Result<Self, WorkspaceError> {
        let infer_device = device.clone().without_autodiff();
        let cfg = SpeechDecoderConfig::for_dim(dim);
        let module = SpeechDecoderModule::new(&cfg, &infer_device).load_checkpoint(path)?;
        Self::from_module(&module)
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Evaluates continuous workspace state on host CPU in `< 0.1 ms` with zero GPU stalls.
    pub fn infer(
        &self,
        ws_summary: &[f32],
        ctx_state: &[f32],
        cues: SpeechCueFeatures,
    ) -> Result<DecodedSpeechPlan, WorkspaceError> {
        if ws_summary.len() != self.dim || ctx_state.len() != self.dim {
            return Err(WorkspaceError::InvalidConfig(format!(
                "speech decoder expected dim {}, got ({}, {})",
                self.dim,
                ws_summary.len(),
                ctx_state.len()
            )));
        }
        let w_norm = l2_normalize(ws_summary);
        let c_norm = l2_normalize(ctx_state);
        let cue_arr = cues.to_vec();

        let in_dim = self.dim * 2 + SPEECH_CUE_DIM;
        let mut feat = Vec::with_capacity(in_dim);
        feat.extend_from_slice(&w_norm);
        feat.extend_from_slice(&c_norm);
        feat.extend_from_slice(&cue_arr);

        let mut h1 = linear_forward_host(&feat, &self.fc1_w, &self.fc1_b, in_dim, self.hidden1);
        layernorm_gelu_host(&mut h1, &self.ln1_gamma, &self.ln1_beta);

        let mut h2 = linear_forward_host(&h1, &self.fc2_w, &self.fc2_b, self.hidden1, self.hidden2);
        layernorm_gelu_host(&mut h2, &self.ln2_gamma, &self.ln2_beta);

        let intent_logits = linear_forward_host(
            &h2,
            &self.intent_w,
            &self.intent_b,
            self.hidden2,
            NUM_DISCOURSE_INTENTS,
        );
        let slot_logits = linear_forward_host(
            &h2,
            &self.slot_w,
            &self.slot_b,
            self.hidden2,
            NUM_CLAUSE_SLOTS,
        );
        let style_logits = linear_forward_host(
            &h2,
            &self.style_w,
            &self.style_b,
            self.hidden2,
            NUM_STYLE_VARIANTS,
        );
        let raw_concept =
            linear_forward_host(&h2, &self.concept_w, &self.concept_b, self.hidden2, self.dim);

        let probs_vec = softmax_slice(&intent_logits);
        let mut intent_probs = [0.0f32; NUM_DISCOURSE_INTENTS];
        for (dst, &src) in intent_probs.iter_mut().zip(probs_vec.iter()) {
            *dst = src;
        }
        let (best_intent_idx, &best_prob) = intent_probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((0, &0.0));
        let intent =
            DiscourseIntent::from_index(best_intent_idx).unwrap_or(DiscourseIntent::PerceptualObservation);

        let mut slot_gates = [0.0f32; NUM_CLAUSE_SLOTS];
        for (dst, &l) in slot_gates.iter_mut().zip(slot_logits.iter()) {
            *dst = sigmoid_scalar(l);
        }

        let style_variant = style_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);

        let concept_query = l2_normalize(&raw_concept);
        Ok(DecodedSpeechPlan {
            intent,
            intent_confidence: best_prob,
            intent_probs,
            slot_gates,
            style_variant,
            concept_query,
        })
    }
}

fn clean_label(raw: &str) -> String {
    raw.replace('_', " ")
}

fn pt_category_label(cat: SemanticCategory) -> &'static str {
    match cat {
        SemanticCategory::Location => "lugar",
        SemanticCategory::PhysicalObject => "objeto",
        SemanticCategory::Action => "ação",
        SemanticCategory::Property => "propriedade",
        SemanticCategory::LivingBeing => "ser",
        SemanticCategory::SpatialRelation => "relação espacial",
        SemanticCategory::Abstract | SemanticCategory::Unknown => "conceito",
    }
}

/// Composes an EN or PT curiosity question for an unfamiliar recurring `nameless` or
/// `provisional` concept triggered by `CognitiveAction::AskQuestion`.
pub fn compose_curiosity_question(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    target: ConceptId,
    style_variant: usize,
) -> String {
    let cid = memory.canonical_id(target);
    let is_pt = lang.as_str() == "pt";
    let lbl = clean_label(&memory.label_for(cid, lang));
    let neighbors: Vec<String> = memory
        .top_neighbors(cid, lang, 3)
        .into_iter()
        .filter(|(nid, _, _)| *nid != cid)
        .take(2)
        .map(|(_, l, _)| clean_label(&l))
        .collect();
    let nbr_phrase = if neighbors.is_empty() {
        String::new()
    } else if is_pt {
        format!(" perto de {}", neighbors.join(", "))
    } else {
        format!(" near {}", neighbors.join(", "))
    };

    if memory.is_nameless(cid) {
        let mod_name = memory
            .concept(cid)
            .and_then(|n| n.origin_modality.as_ref())
            .map(|m| m.as_str())
            .unwrap_or("sensory");
        if is_pt {
            match style_variant % 3 {
                0 => format!(
                    "O que é este padrão desconhecido de {mod_name} ({lbl}){nbr_phrase}? Tenho percebido isso repetidamente."
                ),
                1 => format!(
                    "Qual é o nome desse estímulo de {mod_name} ({lbl}){nbr_phrase}?"
                ),
                _ => format!(
                    "Ainda não conheço o nome de {lbl} ({mod_name}){nbr_phrase}; o que é isso?"
                ),
            }
        } else {
            match style_variant % 3 {
                0 => format!(
                    "What is this unfamiliar {mod_name} stimulus ({lbl}){nbr_phrase}? I keep noticing it."
                ),
                1 => format!(
                    "What should I call this recurring {mod_name} pattern ({lbl}){nbr_phrase}?"
                ),
                _ => format!(
                    "I do not know a name for {lbl} ({mod_name}){nbr_phrase} yet; what is it?"
                ),
            }
        }
    } else if is_pt {
        match style_variant % 3 {
            0 => format!(
                "O que significa '{lbl}'? Notei essa palavra{nbr_phrase} sem categoria certa."
            ),
            1 => format!(
                "O que é '{lbl}'{nbr_phrase}? Você pode me ensinar com '{lbl} é um(a) ...'?"
            ),
            _ => format!(
                "Ainda estou incerto sobre '{lbl}'{nbr_phrase}; o que é isso?"
            ),
        }
    } else {
        match style_variant % 3 {
            0 => format!(
                "What does '{lbl}' mean? I noticed it{nbr_phrase} without a clear category."
            ),
            1 => format!(
                "What is '{lbl}'{nbr_phrase}? You can teach me with '{lbl} is a ...'."
            ),
            _ => format!(
                "I am still uncertain about '{lbl}'{nbr_phrase}; what is it?"
            ),
        }
    }
}

/// Extracts normalized [`SpeechCueFeatures`] from current workspace/memory state and epoch actions.
#[allow(clippy::too_many_arguments)]
pub fn extract_speech_cues(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    active: &[(ConceptId, String, f32)],
    recalled: &[(ConceptId, String, f32)],
    epoch_actions: &[CognitiveAction],
    qa_answer: Option<&MemoryQaResult>,
    surprise: f32,
    free_energy: f32,
    is_idle: bool,
) -> SpeechCueFeatures {
    let mut has_verb = 0.0f32;
    let mut has_subject = 0.0f32;
    let mut has_object_or_loc = 0.0f32;
    let mut has_adj = 0.0f32;
    let mut has_nameless = 0.0f32;
    let mut has_provisional = 0.0f32;
    let mut has_stored_relation = 0.0f32;

    for &(cid, _, _) in active {
        let canon = memory.canonical_id(cid);
        if memory.is_nameless(canon) {
            has_nameless = 1.0;
        }
        if !memory.relations_for(canon).is_empty() {
            has_stored_relation = 1.0;
        }
        if let Some(node) = memory.concept(canon) {
            if node.provisional {
                has_provisional = 1.0;
            }
            match node.canonical_pos {
                PartOfSpeech::MotionVerb | PartOfSpeech::Verb => has_verb = 1.0,
                PartOfSpeech::Pronoun => has_subject = 1.0,
                PartOfSpeech::Adjective => has_adj = 1.0,
                _ if node.category == SemanticCategory::LivingBeing => has_subject = 1.0,
                _ if matches!(node.category, SemanticCategory::Location | SemanticCategory::PhysicalObject) => {
                    has_object_or_loc = 1.0;
                }
                _ => {}
            }
        }
    }

    let has_curiosity_question = if epoch_actions
        .iter()
        .any(|a| matches!(a, CognitiveAction::AskQuestion { .. }))
    {
        1.0
    } else {
        0.0
    };
    let has_qa_answer = if qa_answer.is_some() { 1.0 } else { 0.0 };
    let has_sleep_milestone = if epoch_actions.iter().any(|a| {
        matches!(
            a,
            CognitiveAction::SpawnSpecialist { .. }
                | CognitiveAction::PruneSpecialist { .. }
                | CognitiveAction::MaterializeCategory { .. }
                | CognitiveAction::ConsolidateNeuralWeights { .. }
                | CognitiveAction::ConsolidatePerceptualAdapter { .. }
                | CognitiveAction::UnifyConcepts { .. }
        )
    }) {
        1.0
    } else {
        0.0
    };
    let has_relation = if epoch_actions
        .iter()
        .any(|a| matches!(a, CognitiveAction::LearnRelation { .. }))
    {
        1.0
    } else {
        has_stored_relation
    };
    let has_induction_or_bind = if epoch_actions.iter().any(|a| {
        matches!(
            a,
            CognitiveAction::InduceConcept { .. }
                | CognitiveAction::BindLexeme { .. }
                | CognitiveAction::InducePerceptualConcept { .. }
        )
    }) {
        1.0
    } else {
        0.0
    };
    if epoch_actions
        .iter()
        .any(|a| matches!(a, CognitiveAction::InducePerceptualConcept { .. }))
    {
        has_nameless = 1.0;
    }

    SpeechCueFeatures {
        has_verb,
        has_subject,
        has_object_or_loc,
        has_adj,
        has_recall: if recalled.is_empty() { 0.0 } else { 1.0 },
        has_relation,
        has_nameless,
        has_provisional,
        has_curiosity_question,
        has_qa_answer,
        has_sleep_milestone,
        has_induction_or_bind,
        surprise_norm: if surprise.is_finite() {
            (surprise / 2.0).clamp(0.0, 1.0)
        } else {
            0.0
        },
        free_energy_norm: if free_energy.is_finite() {
            ((free_energy + 3.0) / 6.0).clamp(0.0, 1.0)
        } else {
            0.5
        },
        is_portuguese: if lang.as_str() == "pt" { 1.0 } else { 0.0 },
        is_idle: if is_idle { 1.0 } else { 0.0 },
    }
}

fn build_neural_recall_tail(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    recalled: &[(ConceptId, String, f32)],
    excluded: &[ConceptId],
    concept_query: &[f32],
    recall_gate: f32,
    grammar: &GrammarRuleStore,
) -> String {
    if recalled.is_empty() || recall_gate < 0.35 {
        return String::new();
    }
    let mut ranked: Vec<(ConceptId, String, f32)> = recalled
        .iter()
        .filter(|&&(cid, _, _)| !excluded.contains(&cid))
        .map(|&(cid, ref raw_label, strength)| {
            let align = memory
                .concept_embedding(cid)
                .map(|emb| cosine_similarity(concept_query, emb).max(0.0))
                .unwrap_or(0.0);
            let combined = 0.60 * strength + 0.40 * align;
            let lbl = clean_label(&{
                let l = memory.label_for(cid, lang);
                if l.starts_with('#') {
                    raw_label.clone()
                } else {
                    l
                }
            });
            (cid, lbl, combined)
        })
        .collect();
    ranked.sort_by(|a, b| b.2.total_cmp(&a.2));

    let mut rec_words: Vec<String> = Vec::new();
    for (_, label, _) in ranked {
        if !label.is_empty() && !rec_words.contains(&label) {
            rec_words.push(label);
            if rec_words.len() >= 2 {
                break;
            }
        }
    }
    if rec_words.is_empty() {
        return String::new();
    }
    let joined = rec_words.join(", ");
    if let Some(tmpl) = grammar.status_phrase(lang, "recalling") {
        tmpl.replace("{words}", &joined)
    } else {
        format!("; {joined}")
    }
}

fn compose_np(
    noun: Option<&str>,
    adj: Option<&str>,
    lang: &LanguageTag,
    grammar: &GrammarRuleStore,
) -> Option<String> {
    match (noun, adj) {
        (Some(n), Some(a)) => {
            if grammar.is_post_nominal(lang) {
                Some(format!("{n} {a}"))
            } else {
                Some(format!("{a} {n}"))
            }
        }
        (Some(n), None) => Some(n.to_string()),
        (None, Some(a)) => Some(a.to_string()),
        (None, None) => None,
    }
}

/// Decodes continuous latent thought into a grounded EN or PT surface sentence via Broca's
/// neural [`HostSpeechDecoderCache`], respecting curiosity questions, grounded Q&A, nameless
/// uncertainty, and EN/PT syntactic realization.
#[allow(clippy::too_many_arguments)]
pub fn decode_thought_to_speech(
    decoder: &HostSpeechDecoderCache,
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    ws_summary: &[f32],
    ctx_state: &[f32],
    active: &[(ConceptId, String, f32)],
    recalled: &[(ConceptId, String, f32)],
    epoch_actions: &[CognitiveAction],
    qa_answer: Option<&MemoryQaResult>,
    surprise: f32,
    free_energy: f32,
    is_idle: bool,
) -> (String, DecodedSpeechPlan) {
    decode_thought_to_speech_with_relations(
        decoder,
        memory,
        lang,
        ws_summary,
        ctx_state,
        active,
        recalled,
        epoch_actions,
        qa_answer,
        surprise,
        free_energy,
        is_idle,
        &[],
    )
}

fn format_reasoning_chain_clauses(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    chain: &[(ConceptId, neuroaxis_core::SemanticRelationKind, ConceptId)],
) -> Option<String> {
    if chain.is_empty() {
        return None;
    }
    let is_pt = lang.as_str() == "pt";
    let mut clauses: Vec<(ConceptId, ConceptId, String, &'static str, String)> = Vec::new();
    for &(src, rel, tgt) in chain {
        if clauses
            .last()
            .is_some_and(|(ps, pt, _, prel, _)| *ps == src && *pt == tgt && *prel == rel.label_en())
        {
            continue;
        }
        let subj = clean_label(&memory.label_for(src, lang));
        let obj = clean_label(&memory.label_for(tgt, lang));
        if subj.is_empty() || obj.is_empty() {
            continue;
        }
        let rel_lbl = if is_pt { rel.label_pt() } else { rel.label_en() };
        clauses.push((src, tgt, subj, rel_lbl, obj));
        if clauses.len() >= 4 {
            break;
        }
    }
    if clauses.is_empty() {
        return None;
    }

    let mut out = String::new();
    for (idx, (src, _tgt, subj, rel_lbl, obj)) in clauses.iter().enumerate() {
        if idx == 0 {
            out.push_str(&format!("{subj} {rel_lbl} {obj}"));
        } else {
            let prev_tgt = clauses[idx - 1].1;
            if *src == prev_tgt && idx == 1 {
                if is_pt {
                    out.push_str(&format!(", que {rel_lbl} {obj}"));
                } else {
                    out.push_str(&format!(", which {rel_lbl} {obj}"));
                }
            } else if *src == prev_tgt {
                if is_pt {
                    out.push_str(&format!(", e {subj} {rel_lbl} {obj}"));
                } else {
                    out.push_str(&format!(", and {subj} {rel_lbl} {obj}"));
                }
            } else if is_pt {
                out.push_str(&format!("; além disso, {subj} {rel_lbl} {obj}"));
            } else {
                out.push_str(&format!("; moreover, {subj} {rel_lbl} {obj}"));
            }
        }
    }
    Some(out)
}

#[allow(clippy::too_many_arguments)]
pub fn decode_thought_to_speech_with_relations(
    decoder: &HostSpeechDecoderCache,
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    ws_summary: &[f32],
    ctx_state: &[f32],
    active: &[(ConceptId, String, f32)],
    recalled: &[(ConceptId, String, f32)],
    epoch_actions: &[CognitiveAction],
    qa_answer: Option<&MemoryQaResult>,
    surprise: f32,
    free_energy: f32,
    is_idle: bool,
    reasoning_chain: &[(ConceptId, neuroaxis_core::SemanticRelationKind, ConceptId)],
) -> (String, DecodedSpeechPlan) {
    decode_thought_to_speech_with_relations_and_grammar(
        decoder,
        memory,
        lang,
        ws_summary,
        ctx_state,
        active,
        recalled,
        epoch_actions,
        qa_answer,
        surprise,
        free_energy,
        is_idle,
        reasoning_chain,
        default_grammar_rule_store(),
    )
}

/// Decodes thought state into speech parameterized by an explicit [`GrammarRuleStore`] (`M65b`).
#[allow(clippy::too_many_arguments)]
pub fn decode_thought_to_speech_with_relations_and_grammar(
    decoder: &HostSpeechDecoderCache,
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    ws_summary: &[f32],
    ctx_state: &[f32],
    active: &[(ConceptId, String, f32)],
    recalled: &[(ConceptId, String, f32)],
    epoch_actions: &[CognitiveAction],
    qa_answer: Option<&MemoryQaResult>,
    surprise: f32,
    free_energy: f32,
    is_idle: bool,
    reasoning_chain: &[(ConceptId, neuroaxis_core::SemanticRelationKind, ConceptId)],
    grammar: &GrammarRuleStore,
) -> (String, DecodedSpeechPlan) {
    let cues = extract_speech_cues(
        memory,
        lang,
        active,
        recalled,
        epoch_actions,
        qa_answer,
        surprise,
        free_energy,
        is_idle,
    );
    let plan = decoder.infer(ws_summary, ctx_state, cues).unwrap_or_else(|_| DecodedSpeechPlan {
        intent: DiscourseIntent::PerceptualObservation,
        intent_confidence: 0.5,
        intent_probs: [0.1; NUM_DISCOURSE_INTENTS],
        slot_gates: [0.8; NUM_CLAUSE_SLOTS],
        style_variant: 0,
        concept_query: vec![0.0; decoder.dim()],
    });

    let is_pt = lang.as_str() == "pt";
    let active_ids: Vec<ConceptId> = active.iter().map(|(id, _, _)| *id).collect();
    let recall_gate = plan.slot_gates[4];

    // 1. Grounded factual Q&A always returns memory-verified truth directly,
    //    appending only novel multi-hop reasoning steps not already stated.
    if let Some(qa) = qa_answer {
        if qa.grounded && !reasoning_chain.is_empty() {
            let answer_lc = qa.answer.to_lowercase();
            let novel_edges: Vec<(ConceptId, neuroaxis_core::SemanticRelationKind, ConceptId)> =
                reasoning_chain
                    .iter()
                    .copied()
                    .filter(|(_, _, tgt)| {
                        let lbl = clean_label(&memory.label_for(*tgt, lang)).to_lowercase();
                        !lbl.is_empty() && !answer_lc.contains(&lbl)
                    })
                    .collect();
            if let Some(chain_prose) = format_reasoning_chain_clauses(memory, lang, &novel_edges) {
                let base = qa.answer.trim_end_matches('.');
                let composed = if is_pt {
                    format!("{base}; cadeia inferida: {chain_prose}.")
                } else {
                    format!("{base}; inferred chain: {chain_prose}.")
                };
                return (composed, plan);
            }
        }
        return (qa.answer.clone(), plan);
    }

    // 2. Spontaneous curiosity questions emitted by Active Inference.
    if let Some(CognitiveAction::AskQuestion { question, .. }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::AskQuestion { .. }))
    {
        return (question.clone(), plan);
    }

    // 3. Sleep milestones.
    if let Some(CognitiveAction::SpawnSpecialist {
        specialist_id,
        name,
        cluster_size,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::SpawnSpecialist { .. }))
    {
        let text = if is_pt {
            format!(
                "sono criou novo especialista neural {} ('{}', {} experiências).",
                specialist_id,
                clean_label(name),
                cluster_size
            )
        } else {
            format!(
                "sleep spawned new specialist {} ('{}', {} episodes).",
                specialist_id,
                clean_label(name),
                cluster_size
            )
        };
        return (text, plan);
    }

    if let Some(CognitiveAction::PruneSpecialist {
        specialist_id,
        name,
        reason,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::PruneSpecialist { .. }))
    {
        let text = if is_pt {
            format!(
                "sono podou especialista {} ('{}', {}).",
                specialist_id,
                clean_label(name),
                reason
            )
        } else {
            format!(
                "sleep pruned specialist {} ('{}', {}).",
                specialist_id,
                clean_label(name),
                reason
            )
        };
        return (text, plan);
    }

    if let Some(CognitiveAction::MaterializeCategory {
        name,
        member_count,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::MaterializeCategory { .. }))
    {
        let text = if is_pt {
            format!(
                "sono materializou nova categoria '{}' ({} conceitos).",
                clean_label(name),
                member_count
            )
        } else {
            format!(
                "sleep materialized new category '{}' ({} concepts).",
                clean_label(name),
                member_count
            )
        };
        return (text, plan);
    }

    if let Some(CognitiveAction::ConsolidateNeuralWeights {
        jepa_windows,
        policy_samples,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::ConsolidateNeuralWeights { .. }))
    {
        let text = if is_pt {
            format!(
                "sono consolidou pesos neurais (JEPA {} janelas, política {} traços).",
                jepa_windows, policy_samples
            )
        } else {
            format!(
                "sleep consolidated neural weights (JEPA {} windows, policy {} traces).",
                jepa_windows, policy_samples
            )
        };
        return (text, plan);
    }

    if let Some(CognitiveAction::ConsolidatePerceptualAdapter {
        modality,
        samples,
        anchor_retention,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::ConsolidatePerceptualAdapter { .. }))
    {
        let pct = anchor_retention * 100.0;
        let text = if is_pt {
            format!(
                "sono adaptou encoder {} ({} amostras, retenção {:.0}%).",
                modality, samples, pct
            )
        } else {
            format!(
                "sleep adapted {} encoder ({} samples, retention {:.0}%).",
                modality, samples, pct
            )
        };
        return (text, plan);
    }

    if let Some(CognitiveAction::UnifyConcepts {
        absorbed,
        keep_label,
        modalities_merged,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::UnifyConcepts { .. }))
    {
        let mods = modalities_merged
            .iter()
            .map(|m| m.as_str())
            .collect::<Vec<_>>()
            .join("+");
        let text = if is_pt {
            format!(
                "sono unificou {} no conceito '{}' ({}).",
                absorbed,
                clean_label(keep_label),
                mods
            )
        } else {
            format!(
                "sleep unified {} into concept '{}' ({}).",
                absorbed,
                clean_label(keep_label),
                mods
            )
        };
        return (text, plan);
    }

    let has_learn_relation = epoch_actions
        .iter()
        .any(|a| matches!(a, CognitiveAction::LearnRelation { .. }));
    if !reasoning_chain.is_empty() && (reasoning_chain.len() >= 2 || !has_learn_relation) {
        if let Some(chain_prose) = format_reasoning_chain_clauses(memory, lang, reasoning_chain) {
            let mut chain_ids: Vec<ConceptId> = Vec::with_capacity(reasoning_chain.len() * 2);
            for &(s, _, t) in reasoning_chain {
                chain_ids.push(s);
                chain_ids.push(t);
            }
            let tail = if reasoning_chain.len() == 1 || recall_gate > 0.55 {
                build_neural_recall_tail(
                    memory,
                    lang,
                    recalled,
                    &chain_ids,
                    &plan.concept_query,
                    recall_gate,
                    grammar,
                )
            } else {
                String::new()
            };
            return (format!("{chain_prose}{tail}."), plan);
        }
    }

    if let Some(CognitiveAction::LearnRelation {
        subject,
        subject_surface,
        relation,
        target,
        target_surface,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::LearnRelation { .. }))
    {
        let subj_lbl = clean_label(&{
            let l = memory.label_for(*subject, lang);
            if l.starts_with('#') || l == format!("{subject}") {
                subject_surface.clone()
            } else {
                l
            }
        });
        let tgt_lbl = clean_label(&{
            let l = memory.label_for(*target, lang);
            if l.starts_with('#') || l == format!("{target}") {
                target_surface.clone()
            } else {
                l
            }
        });
        let tail = build_neural_recall_tail(
            memory,
            lang,
            recalled,
            &[*subject, *target],
            &plan.concept_query,
            recall_gate,
            grammar,
        );
        let rel_lbl = if is_pt {
            relation.label_pt()
        } else {
            relation.label_en()
        };
        let text = if is_pt {
            format!("aprendi que '{}' {} '{}'{}.", subj_lbl, rel_lbl, tgt_lbl, tail)
        } else {
            format!("learned that '{}' {} '{}'{}.", subj_lbl, rel_lbl, tgt_lbl, tail)
        };
        return (text, plan);
    }

    if let Some(CognitiveAction::InducePerceptualConcept {
        modality,
        assigned_id,
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::InducePerceptualConcept { .. }))
    {
        let tail = build_neural_recall_tail(
            memory,
            lang,
            recalled,
            &[*assigned_id],
            &plan.concept_query,
            recall_gate,
            grammar,
        );
        let text = if is_pt {
            match plan.style_variant % 2 {
                0 => format!(
                    "percebendo padrão inédito de {modality} (ainda sem nome: {assigned_id}){tail}."
                ),
                _ => format!(
                    "notei um novo estímulo de {modality} sem palavra associada ({assigned_id}){tail}."
                ),
            }
        } else {
            match plan.style_variant % 2 {
                0 => format!(
                    "noticing an unfamiliar {modality} pattern (nameless {assigned_id}, no word yet){tail}."
                ),
                _ => format!(
                    "perceiving a new {modality} stimulus I cannot name yet ({assigned_id}){tail}."
                ),
            }
        };
        return (text, plan);
    }

    if let Some(CognitiveAction::BindLexeme {
        surface,
        lang: bound_lang,
        concept,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::BindLexeme { .. }))
    {
        let concept_label = clean_label(&memory.label_for(*concept, lang));
        let tail = build_neural_recall_tail(
            memory,
            lang,
            recalled,
            &[*concept],
            &plan.concept_query,
            recall_gate,
            grammar,
        );
        let text = if is_pt {
            format!(
                "vinculei '{}' ({}) ao conceito {}{}.",
                clean_label(surface),
                bound_lang,
                concept_label,
                tail
            )
        } else {
            format!(
                "bound '{}' ({}) to concept {}{}.",
                clean_label(surface),
                bound_lang,
                concept_label,
                tail
            )
        };
        return (text, plan);
    }

    if let Some(CognitiveAction::InduceConcept {
        surface,
        category,
        assigned_id,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::InduceConcept { .. }))
    {
        let mut excl = vec![*assigned_id];
        let anchor_label = active
            .iter()
            .find(|&&(cid, _, _)| {
                cid != *assigned_id
                    && memory
                        .concept(cid)
                        .map(|c| {
                            !matches!(
                                c.canonical_pos,
                                PartOfSpeech::Determiner | PartOfSpeech::Conjunction
                            )
                        })
                        .unwrap_or(true)
            })
            .map(|(cid, raw, _)| {
                excl.push(*cid);
                clean_label(&{
                    let l = memory.label_for(*cid, lang);
                    if l.starts_with('#') { raw.clone() } else { l }
                })
            })
            .unwrap_or_else(|| {
                if is_pt {
                    "contexto".to_string()
                } else {
                    "context".to_string()
                }
            });
        let tail = build_neural_recall_tail(
            memory,
            lang,
            recalled,
            &excl,
            &plan.concept_query,
            recall_gate,
            grammar,
        );
        let node = memory.concept(*assigned_id);
        let is_provisional = node.map(|c| c.provisional).unwrap_or(false);
        let emergent_name = node
            .and_then(|c| c.emergent_category)
            .and_then(|ec_id| memory.emergent_category(ec_id))
            .map(|ec| clean_label(&ec.name));
        let text = if let Some(ec_name) = emergent_name {
            if is_pt {
                format!(
                    "aprendi novo '{}' '{}' ligado a {}{}.",
                    ec_name,
                    clean_label(surface),
                    anchor_label,
                    tail
                )
            } else {
                format!(
                    "learned new '{}' concept '{}' linked to {}{}.",
                    ec_name,
                    clean_label(surface),
                    anchor_label,
                    tail
                )
            }
        } else if is_provisional {
            if is_pt {
                format!(
                    "anotei conceito provisório '{}' ligado a {}{}.",
                    clean_label(surface),
                    anchor_label,
                    tail
                )
            } else {
                format!(
                    "noted provisional concept '{}' linked to {}{}.",
                    clean_label(surface),
                    anchor_label,
                    tail
                )
            }
        } else if is_pt {
            format!(
                "aprendi novo {} '{}' ligado a {}{}.",
                pt_category_label(*category),
                clean_label(surface),
                anchor_label,
                tail
            )
        } else {
            format!(
                "learned new {:?} '{}' linked to {}{}.",
                category,
                clean_label(surface),
                anchor_label,
                tail
            )
        };
        return (text, plan);
    }

    // 4. Ongoing nameless concept awareness without a new induction event.
    if let Some((nameless_cid, mod_name)) = active.iter().find_map(|&(cid, _, _)| {
        let canon = memory.canonical_id(cid);
        memory.is_nameless(canon).then(|| {
            let m = memory
                .concept(canon)
                .and_then(|n| n.origin_modality.as_ref())
                .map(|m| m.as_str().to_string())
                .unwrap_or_else(|| "sensory".to_string());
            (canon, m)
        })
    }) {
        let tail = build_neural_recall_tail(
            memory,
            lang,
            recalled,
            &active_ids,
            &plan.concept_query,
            recall_gate,
            grammar,
        );
        let text = if is_pt {
            format!(
                "continuo percebendo padrão sem nome de {mod_name} ([{mod_name}:{nameless_cid}]){tail}."
            )
        } else {
            format!(
                "still noticing unfamiliar {mod_name} pattern ([{mod_name}:{nameless_cid}], unnamed yet){tail}."
            )
        };
        return (text, plan);
    }

    // 5. Realize decoded clause slots over active conceptual roles.
    let mut subj: Option<(ConceptId, String)> = None;
    let mut verb: Option<(ConceptId, String)> = None;
    let mut fallback_verb: Option<(ConceptId, String)> = None;
    let mut prep: Option<(ConceptId, String)> = None;
    let mut loc_or_obj: Option<(ConceptId, String)> = None;
    let mut adj: Option<(ConceptId, String)> = None;
    let mut extras: Vec<String> = Vec::new();
    let mut relation_hint: Option<(String, String)> = None;

    for &(cid, ref raw_label, _) in active {
        let canon = memory.canonical_id(cid);
        let label = clean_label(&{
            let l = memory.label_for(canon, lang);
            if l.starts_with('#') {
                raw_label.clone()
            } else {
                l
            }
        });
        if relation_hint.is_none() && plan.slot_gates[3] >= 0.48 {
            if let Some(&(rel_tgt, _)) = memory.hypernym_chain(canon, 1).first() {
                let tgt_lbl = clean_label(&memory.label_for(rel_tgt, lang));
                relation_hint = Some((label.clone(), tgt_lbl));
            }
        }
        let (pos, cat) = memory
            .concept(canon)
            .map(|c| (c.canonical_pos, c.category))
            .unwrap_or((PartOfSpeech::Unknown, SemanticCategory::Unknown));

        match pos {
            PartOfSpeech::Determiner | PartOfSpeech::Conjunction => {}
            PartOfSpeech::Pronoun => {
                if subj.is_none() {
                    subj = Some((canon, label));
                }
            }
            PartOfSpeech::MotionVerb => {
                if verb.is_none() {
                    verb = Some((canon, label));
                }
            }
            PartOfSpeech::Verb => {
                if cat != SemanticCategory::Abstract && verb.is_none() {
                    verb = Some((canon, label));
                } else if fallback_verb.is_none() {
                    fallback_verb = Some((canon, label));
                }
            }
            PartOfSpeech::SpatialPreposition | PartOfSpeech::Preposition => {
                if prep.is_none() {
                    prep = Some((canon, label));
                }
            }
            PartOfSpeech::Adjective => {
                if adj.is_none() {
                    adj = Some((canon, label));
                } else {
                    extras.push(label);
                }
            }
            _ if cat == SemanticCategory::LivingBeing => {
                if subj.is_none() {
                    subj = Some((canon, label));
                } else {
                    extras.push(label);
                }
            }
            _ if matches!(cat, SemanticCategory::Location | SemanticCategory::PhysicalObject) => {
                if loc_or_obj.is_none() {
                    loc_or_obj = Some((canon, label));
                } else {
                    extras.push(label);
                }
            }
            _ => {
                if cat == SemanticCategory::Property && pos != PartOfSpeech::Adverb && adj.is_none()
                {
                    adj = Some((canon, label));
                } else {
                    extras.push(label);
                }
            }
        }
    }

    let chosen_verb = verb.or(fallback_verb);
    let tail = build_neural_recall_tail(
        memory,
        lang,
        recalled,
        &active_ids,
        &plan.concept_query,
        recall_gate,
        grammar,
    );
    let include_adj = plan.slot_gates[2] >= 0.30;
    let rel_suffix = relation_hint
        .as_ref()
        .map(|(s, t)| {
            if is_pt {
                format!(" ({s} é um(a) {t})")
            } else {
                format!(" ({s} is a {t})")
            }
        })
        .unwrap_or_default();

    if plan.intent == DiscourseIntent::NarrativeAction || (chosen_verb.is_some() && plan.slot_gates[1] >= 0.35) {
        if let Some((_, ref v)) = chosen_verb {
            let mut parts = Vec::new();
            if plan.slot_gates[0] >= 0.30 {
                if let Some((_, ref s)) = subj {
                    parts.push(s.clone());
                }
            }
            parts.push(v.clone());
            if let Some((_, ref p)) = prep {
                parts.push(p.clone());
            }
            let adj_opt = include_adj
                .then(|| adj.as_ref().map(|(_, s)| s.as_str()))
                .flatten();
            if let Some(np) = compose_np(
                loc_or_obj.as_ref().map(|(_, s)| s.as_str()),
                adj_opt,
                lang,
                grammar,
            )
            {
                parts.push(np);
            }
            if !parts.is_empty() {
                return (format!("{}{}{}.", parts.join(" "), rel_suffix, tail), plan);
            }
        }
    }

    let adj_opt = include_adj
        .then(|| adj.as_ref().map(|(_, s)| s.as_str()))
        .flatten();
    let head_np = compose_np(
        loc_or_obj.as_ref().map(|(_, s)| s.as_str()),
        adj_opt,
        lang,
        grammar,
    )
        .or_else(|| subj.map(|(_, s)| s));

    if let Some(np) = head_np {
        let mut rem = Vec::new();
        for w in extras {
            if w != np && !rem.contains(&w) {
                rem.push(w);
                if rem.len() >= 2 {
                    break;
                }
            }
        }
        let opener = if is_pt {
            match plan.style_variant % 4 {
                0 => "percebendo",
                1 => "vejo",
                2 => "observando",
                _ => "focando em",
            }
        } else {
            match plan.style_variant % 4 {
                0 => "perceiving",
                1 => "I notice",
                2 => "focusing on",
                _ => "observing",
            }
        };
        let text = if rem.is_empty() {
            format!("{opener} {np}{rel_suffix}{tail}.")
        } else if is_pt {
            format!("{opener} {np} (com {}){rel_suffix}{tail}.", rem.join(", "))
        } else {
            format!("{opener} {np} (with {}){rel_suffix}{tail}.", rem.join(", "))
        };
        return (text, plan);
    }

    let raw_labels: Vec<String> = active
        .iter()
        .take(4)
        .map(|(cid, raw, _)| {
            let canon = memory.canonical_id(*cid);
            let l = memory.label_for(canon, lang);
            if l.starts_with('#') {
                clean_label(raw)
            } else {
                clean_label(&l)
            }
        })
        .collect();
    let text = if raw_labels.is_empty() {
        if is_pt {
            "pensamento silencioso.".to_string()
        } else {
            "quiet thought.".to_string()
        }
    } else if plan.slot_gates[5] >= 0.65 && cues.has_provisional > 0.5 {
        if is_pt {
            format!("observando ainda incerto: {}{tail}.", raw_labels.join(", "))
        } else {
            format!("tentatively noting: {}{tail}.", raw_labels.join(", "))
        }
    } else {
        format!("{}{rel_suffix}{tail}.", raw_labels.join(", "))
    };
    (text, plan)
}

/// Hyperparameters for training [`SpeechDecoderModule`].
#[derive(Debug, Clone)]
pub struct SpeechTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub max_lr: f64,
    pub min_lr: f64,
    pub weight_decay: f32,
}

impl Default for SpeechTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 35,
            batch_size: 32,
            max_lr: 4.0e-3,
            min_lr: 4.0e-4,
            weight_decay: 1.0e-4,
        }
    }
}

/// One labeled thought-to-discourse sample for training/evaluating [`SpeechDecoderModule`].
#[derive(Debug, Clone)]
pub struct SpeechSample {
    pub ws_summary: Vec<f32>,
    pub ctx_state: Vec<f32>,
    pub cues: SpeechCueFeatures,
    pub target_intent: usize,
    pub target_slots: [f32; NUM_CLAUSE_SLOTS],
    pub target_style: usize,
    pub target_concept_vec: Vec<f32>,
}

/// Per-epoch training telemetry emitted by [`train_speech_decoder`].
#[derive(Debug, Clone)]
pub struct SpeechEpochReport {
    pub epoch: usize,
    pub train_loss: f32,
    pub val_intent_acc: f32,
    pub val_slot_acc: f32,
    pub val_style_acc: f32,
    pub val_concept_cos: f32,
    pub elapsed_secs: f64,
}

/// Held-out evaluation metrics returned by [`evaluate_speech_decoder`].
#[derive(Debug, Clone)]
pub struct SpeechEvalReport {
    pub intent_acc: f32,
    pub slot_acc: f32,
    pub style_acc: f32,
    pub concept_align_cos: f32,
    pub evaluated_samples: usize,
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rand_f32(state: &mut u64) -> f32 {
    ((next_u64(state) >> 40) as f32) / ((1u32 << 24) as f32)
}

/// Builds balanced EN+PT training & validation sets grounded in real embeddings from `memory`.
pub fn build_speech_training_dataset(
    memory: &AssociativeMemory,
    train_count: usize,
    val_count: usize,
    seed: u64,
) -> (Vec<SpeechSample>, Vec<SpeechSample>) {
    let dim = memory.dim();
    let order = memory.concept_order();
    let total = train_count + val_count;
    if total == 0 || dim == 0 || order.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let style_axis0 = deterministic_unit_vec(stable_hash(b"noema:speech_style:0"), dim);
    let style_axis1 = deterministic_unit_vec(stable_hash(b"noema:speech_style:1"), dim);
    let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
    let mut all = Vec::with_capacity(total);
    let n = order.len();

    for idx in 0..total {
        let cid_a = order[(next_u64(&mut rng) as usize) % n];
        let cid_b = order[(next_u64(&mut rng) as usize) % n];
        let emb_a = memory
            .concept_embedding(cid_a)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| deterministic_unit_vec(idx as u64 + 1, dim));
        let emb_b = memory
            .concept_embedding(cid_b)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| deterministic_unit_vec(idx as u64 + 97, dim));
        let noise = deterministic_unit_vec(next_u64(&mut rng), dim);

        let intent = DiscourseIntent::ALL[idx % NUM_DISCOURSE_INTENTS];
        let style_bit0 = (next_u64(&mut rng) & 1) as usize;
        let style_bit1 = (next_u64(&mut rng) & 1) as usize;
        let target_style = (style_bit1 << 1) | style_bit0;
        let s0_sign = if style_bit0 == 0 { 1.0f32 } else { -1.0f32 };
        let s1_sign = if style_bit1 == 0 { 1.0f32 } else { -1.0f32 };
        let is_pt = if rand_f32(&mut rng) > 0.5 { 1.0 } else { 0.0 };
        let has_recall = if rand_f32(&mut rng) > 0.25 { 1.0 } else { 0.0 };
        let r0 = rand_f32(&mut rng);
        let r1 = rand_f32(&mut rng);

        let ws_base = blend_unit_vecs(&[(&emb_a, 0.72), (&noise, 0.14)], dim);
        let ctx_base = blend_unit_vecs(&[(&emb_b, 0.76), (&emb_a, 0.24)], dim);
        let target_concept_vec = blend_unit_vecs(&[(&ws_base, 0.45), (&ctx_base, 0.55)], dim);

        let ws_summary = blend_unit_vecs(&[(&ws_base, 0.80), (&style_axis0, s0_sign * 0.45)], dim);
        let ctx_state = blend_unit_vecs(&[(&ctx_base, 0.80), (&style_axis1, s1_sign * 0.45)], dim);

        let (cues, target_slots) = match intent {
            DiscourseIntent::NarrativeAction => (
                SpeechCueFeatures {
                    has_verb: 1.0,
                    has_subject: if r0 > 0.2 { 1.0 } else { 0.0 },
                    has_object_or_loc: 1.0,
                    has_adj: if r1 > 0.4 { 1.0 } else { 0.0 },
                    has_recall,
                    surprise_norm: 0.15 + 0.25 * r0,
                    free_energy_norm: 0.25 + 0.25 * r1,
                    is_portuguese: is_pt,
                    ..Default::default()
                },
                [if r0 > 0.2 { 1.0 } else { 0.0 }, 1.0, if r1 > 0.4 { 1.0 } else { 0.0 }, 0.0, has_recall, 0.0],
            ),
            DiscourseIntent::PerceptualObservation => (
                SpeechCueFeatures {
                    has_object_or_loc: 1.0,
                    has_adj: if r0 > 0.45 { 1.0 } else { 0.0 },
                    has_recall,
                    surprise_norm: 0.18 + 0.30 * r1,
                    free_energy_norm: 0.30 + 0.25 * r0,
                    is_portuguese: is_pt,
                    ..Default::default()
                },
                [0.0, 0.0, if r0 > 0.45 { 1.0 } else { 0.0 }, 0.0, has_recall, 0.0],
            ),
            DiscourseIntent::UncertainNameless => (
                SpeechCueFeatures {
                    has_nameless: 1.0,
                    has_recall,
                    has_induction_or_bind: if r0 > 0.5 { 1.0 } else { 0.0 },
                    surprise_norm: 0.55 + 0.40 * r1,
                    free_energy_norm: 0.50 + 0.30 * r0,
                    is_portuguese: is_pt,
                    ..Default::default()
                },
                [0.0, 0.0, 0.0, 0.0, has_recall, 1.0],
            ),
            DiscourseIntent::ProvisionalHypothesis => (
                SpeechCueFeatures {
                    has_provisional: 1.0,
                    has_induction_or_bind: 1.0,
                    has_recall,
                    surprise_norm: 0.45 + 0.40 * r0,
                    free_energy_norm: 0.45 + 0.30 * r1,
                    is_portuguese: is_pt,
                    ..Default::default()
                },
                [0.0, 0.0, 0.0, 0.0, has_recall, 1.0],
            ),
            DiscourseIntent::CuriosityQuestion => (
                SpeechCueFeatures {
                    has_curiosity_question: 1.0,
                    has_nameless: if r0 > 0.5 { 1.0 } else { 0.0 },
                    has_provisional: if r0 <= 0.5 { 1.0 } else { 0.0 },
                    has_recall,
                    surprise_norm: 0.55 + 0.40 * r1,
                    free_energy_norm: 0.55 + 0.35 * r0,
                    is_portuguese: is_pt,
                    ..Default::default()
                },
                [0.0, 0.0, 0.0, 1.0, has_recall, 1.0],
            ),
            DiscourseIntent::RelationalAssertion => (
                SpeechCueFeatures {
                    has_relation: 1.0,
                    has_object_or_loc: if r0 > 0.4 { 1.0 } else { 0.0 },
                    has_recall,
                    surprise_norm: 0.20 + 0.25 * r1,
                    free_energy_norm: 0.30 + 0.20 * r0,
                    is_portuguese: is_pt,
                    ..Default::default()
                },
                [1.0, 0.0, 0.0, 1.0, has_recall, 0.0],
            ),
            DiscourseIntent::GroundedQaAnswer => (
                SpeechCueFeatures {
                    has_qa_answer: 1.0,
                    has_relation: if r0 > 0.4 { 1.0 } else { 0.0 },
                    has_recall: 1.0,
                    surprise_norm: 0.10 + 0.20 * r1,
                    free_energy_norm: 0.25 + 0.20 * r0,
                    is_portuguese: is_pt,
                    ..Default::default()
                },
                [1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            ),
            DiscourseIntent::SleepConsolidation => (
                SpeechCueFeatures {
                    has_sleep_milestone: 1.0,
                    is_idle: 1.0,
                    surprise_norm: 0.05 + 0.15 * r0,
                    free_energy_norm: 0.15 + 0.15 * r1,
                    is_portuguese: is_pt,
                    ..Default::default()
                },
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            DiscourseIntent::CrossLingualBinding => (
                SpeechCueFeatures {
                    has_induction_or_bind: 1.0,
                    has_object_or_loc: 1.0,
                    has_recall,
                    surprise_norm: 0.25 + 0.30 * r0,
                    free_energy_norm: 0.30 + 0.25 * r1,
                    is_portuguese: is_pt,
                    ..Default::default()
                },
                [1.0, 0.0, 0.0, 1.0, has_recall, 0.0],
            ),
            DiscourseIntent::AssociativeReflection => (
                SpeechCueFeatures {
                    is_idle: 1.0,
                    has_recall: 1.0,
                    has_object_or_loc: if r0 > 0.5 { 1.0 } else { 0.0 },
                    surprise_norm: 0.10 + 0.20 * r1,
                    free_energy_norm: 0.25 + 0.20 * r0,
                    is_portuguese: is_pt,
                    ..Default::default()
                },
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            ),
            DiscourseIntent::ConsentedImitation => (
                SpeechCueFeatures {
                    has_verb: 1.0,
                    has_object_or_loc: 1.0,
                    is_portuguese: is_pt,
                    ..Default::default()
                },
                [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            ),
        };

        all.push(SpeechSample {
            ws_summary,
            ctx_state,
            cues,
            target_intent: intent.index(),
            target_slots,
            target_style,
            target_concept_vec,
        });
    }

    let val = all.split_off(train_count.min(all.len()));
    (all, val)
}

fn validate_speech_samples(samples: &[SpeechSample], dim: usize) -> Result<(), WorkspaceError> {
    if samples.is_empty() {
        return Err(WorkspaceError::InvalidConfig(
            "speech decoder samples must be non-empty".to_string(),
        ));
    }
    for (idx, s) in samples.iter().enumerate() {
        if s.ws_summary.len() != dim
            || s.ctx_state.len() != dim
            || s.target_concept_vec.len() != dim
        {
            return Err(WorkspaceError::InvalidConfig(format!(
                "speech sample {idx} dim mismatch (expected {dim})"
            )));
        }
    }
    Ok(())
}

fn pack_speech_batch(
    batch: &[&SpeechSample],
    dim: usize,
    device: &Device,
) -> (Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>) {
    let b = batch.len();
    let mut ws_flat = Vec::with_capacity(b * dim);
    let mut ctx_flat = Vec::with_capacity(b * dim);
    let mut cue_flat = Vec::with_capacity(b * SPEECH_CUE_DIM);
    let mut int_flat = vec![0.0f32; b * NUM_DISCOURSE_INTENTS];
    let mut slot_flat = Vec::with_capacity(b * NUM_CLAUSE_SLOTS);
    let mut sty_flat = vec![0.0f32; b * NUM_STYLE_VARIANTS];
    let mut vec_flat = Vec::with_capacity(b * dim);

    for (row, s) in batch.iter().enumerate() {
        ws_flat.extend_from_slice(&s.ws_summary);
        ctx_flat.extend_from_slice(&s.ctx_state);
        cue_flat.extend_from_slice(&s.cues.to_vec());
        if s.target_intent < NUM_DISCOURSE_INTENTS {
            int_flat[row * NUM_DISCOURSE_INTENTS + s.target_intent] = 1.0;
        }
        slot_flat.extend_from_slice(&s.target_slots);
        if s.target_style < NUM_STYLE_VARIANTS {
            sty_flat[row * NUM_STYLE_VARIANTS + s.target_style] = 1.0;
        }
        vec_flat.extend_from_slice(&s.target_concept_vec);
    }

    (
        Tensor::<2>::from_data(TensorData::new(ws_flat, [b, dim]), device),
        Tensor::<2>::from_data(TensorData::new(ctx_flat, [b, dim]), device),
        Tensor::<2>::from_data(TensorData::new(cue_flat, [b, SPEECH_CUE_DIM]), device),
        Tensor::<2>::from_data(TensorData::new(int_flat, [b, NUM_DISCOURSE_INTENTS]), device),
        Tensor::<2>::from_data(TensorData::new(slot_flat, [b, NUM_CLAUSE_SLOTS]), device),
        Tensor::<2>::from_data(TensorData::new(sty_flat, [b, NUM_STYLE_VARIANTS]), device),
        Tensor::<2>::from_data(TensorData::new(vec_flat, [b, dim]), device),
    )
}

fn log_softmax_2d(logits: Tensor<2>) -> Tensor<2> {
    let cols = logits.dims()[1];
    let max_l = logits.clone().detach().max_dim(1);
    let shifted = logits - max_l.repeat_dim(1, cols);
    let log_z = shifted
        .clone()
        .exp()
        .sum_dim(1)
        .clamp_min(1e-6)
        .log()
        .repeat_dim(1, cols);
    shifted - log_z
}

fn argmax_slice(slice: &[f32]) -> usize {
    slice
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Evaluates [`SpeechDecoderModule`] without autodiff across held-out intent, slot,
/// style, and semantic alignment metrics.
pub fn evaluate_speech_decoder(
    module: &SpeechDecoderModule,
    val_samples: &[SpeechSample],
    batch_size: usize,
    device: &Device,
) -> Result<SpeechEvalReport, WorkspaceError> {
    let dim = module.dim;
    validate_speech_samples(val_samples, dim)?;
    let infer_device = device.clone().without_autodiff();
    let valid_mod = module.clone().valid().to_device(&infer_device);

    let mut intent_correct = 0usize;
    let mut style_correct = 0usize;
    let mut slot_correct = 0usize;
    let mut slot_total = 0usize;
    let mut cos_sum = 0.0f32;
    let mut total = 0usize;

    for chunk in val_samples.chunks(batch_size.max(8)) {
        let refs: Vec<&SpeechSample> = chunk.iter().collect();
        let (ws_t, ctx_t, cue_t, _, _, _, tgt_v) = pack_speech_batch(&refs, dim, &infer_device);
        let (int_l, slot_l, sty_l, c_vec) = valid_mod.forward(ws_t, ctx_t, cue_t);

        let slot_probs = activation::sigmoid(slot_l);
        let cos_vec = (c_vec * l2_normalize_rows(tgt_v, dim)).sum_dim(1);

        let int_data = int_l
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let slot_data = slot_probs
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let sty_data = sty_l
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let cos_data = cos_vec
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        for (i, sample) in refs.iter().enumerate() {
            if let Some(s) = int_data.get(i * NUM_DISCOURSE_INTENTS..(i + 1) * NUM_DISCOURSE_INTENTS)
            {
                if argmax_slice(s) == sample.target_intent {
                    intent_correct += 1;
                }
            }
            if let Some(s) = sty_data.get(i * NUM_STYLE_VARIANTS..(i + 1) * NUM_STYLE_VARIANTS) {
                if argmax_slice(s) == sample.target_style {
                    style_correct += 1;
                }
            }
            if let Some(s) = slot_data.get(i * NUM_CLAUSE_SLOTS..(i + 1) * NUM_CLAUSE_SLOTS) {
                for (&p, &t) in s.iter().zip(sample.target_slots.iter()) {
                    if (p >= 0.5) == (t >= 0.5) {
                        slot_correct += 1;
                    }
                    slot_total += 1;
                }
            }
            if let Some(&c) = cos_data.get(i) {
                cos_sum += c;
            }
            total += 1;
        }
    }

    Ok(SpeechEvalReport {
        intent_acc: intent_correct as f32 / (total.max(1) as f32),
        slot_acc: slot_correct as f32 / (slot_total.max(1) as f32),
        style_acc: style_correct as f32 / (total.max(1) as f32),
        concept_align_cos: cos_sum / (total.max(1) as f32),
        evaluated_samples: total,
    })
}

/// Trains [`SpeechDecoderModule`] with GPU/CPU autodiff + AdamW + cosine LR schedule.
pub fn train_speech_decoder(
    mut module: SpeechDecoderModule,
    train_samples: &[SpeechSample],
    val_samples: &[SpeechSample],
    cfg: &SpeechTrainConfig,
    device: &Device,
    mut on_epoch: impl FnMut(&SpeechEpochReport),
) -> Result<(SpeechDecoderModule, Vec<SpeechEpochReport>), WorkspaceError> {
    let dim = module.dim;
    validate_speech_samples(train_samples, dim)?;
    validate_speech_samples(val_samples, dim)?;

    let mut optim = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());

    let mut order: Vec<usize> = (0..train_samples.len()).collect();
    let mut rng = 0x9b0d_7a24_6e18_c351u64;
    let total_epochs = cfg.epochs.max(1);
    let bs = cfg.batch_size.max(8);
    let mut reports = Vec::with_capacity(total_epochs);

    for epoch in 1..=total_epochs {
        let start = Instant::now();
        for i in (1..order.len()).rev() {
            let j = (next_u64(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }

        let frac = (epoch.saturating_sub(1)) as f64 / (total_epochs.saturating_sub(1).max(1) as f64);
        let lr = cfg.min_lr
            + 0.5 * (cfg.max_lr - cfg.min_lr) * (1.0 + (std::f64::consts::PI * frac).cos());

        let mut loss_sum = 0.0f32;
        let mut batches = 0usize;

        for chunk in order.chunks(bs) {
            let batch_refs: Vec<&SpeechSample> = chunk.iter().map(|&idx| &train_samples[idx]).collect();
            let (ws_t, ctx_t, cue_t, int_t, slot_t, sty_t, vec_t) =
                pack_speech_batch(&batch_refs, dim, device);

            let (int_l, slot_l, sty_l, c_vec) = module.forward(ws_t, ctx_t, cue_t);
            let intent_ce = (log_softmax_2d(int_l) * int_t).sum_dim(1).mean().mul_scalar(-1.0);
            let style_ce = (log_softmax_2d(sty_l) * sty_t).sum_dim(1).mean().mul_scalar(-1.0);
            let slot_p = activation::sigmoid(slot_l).clamp(1e-5, 1.0 - 1e-5);
            let slot_bce = ((slot_t.clone() * slot_p.clone().log())
                + ((slot_t.mul_scalar(-1.0) + 1.0) * (slot_p.mul_scalar(-1.0) + 1.0).log()))
            .mean()
            .mul_scalar(-1.0);
            let vec_cos = (c_vec * l2_normalize_rows(vec_t, dim)).sum_dim(1).mean();
            let align_loss = vec_cos.mul_scalar(-1.0) + 1.0;

            let total_loss = intent_ce + style_ce * 0.8 + slot_bce * 1.1 + align_loss * 1.4;
            let loss_val = total_loss
                .clone()
                .try_into_scalar::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            let grads = total_loss.backward();
            let grads_params = GradientsParams::from_grads(grads, &module);
            module = optim.step(lr, module, grads_params);

            loss_sum += loss_val;
            batches += 1;
        }

        let val_rep = evaluate_speech_decoder(&module, val_samples, bs, device)?;
        let report = SpeechEpochReport {
            epoch,
            train_loss: loss_sum / (batches.max(1) as f32),
            val_intent_acc: val_rep.intent_acc,
            val_slot_acc: val_rep.slot_acc,
            val_style_acc: val_rep.style_acc,
            val_concept_cos: val_rep.concept_align_cos,
            elapsed_secs: start.elapsed().as_secs_f64(),
        };
        on_epoch(&report);
        reports.push(report);
    }

    Ok((module, reports))
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::ModalityId;
    use neuroaxis_memory::{SleepConfig, seed_english_lexicon};

    #[test]
    fn host_speech_decoder_matches_burn_forward_within_1e4() {
        let device = Device::flex();
        device.seed(13);
        let dim = 32;
        let cfg = SpeechDecoderConfig::for_dim(dim);
        let module = SpeechDecoderModule::new(&cfg, &device);
        let cache = HostSpeechDecoderCache::from_module(&module).expect("extract host cache");

        let ws = deterministic_unit_vec(101, dim);
        let ctx = deterministic_unit_vec(202, dim);
        let cues = SpeechCueFeatures {
            has_verb: 1.0,
            has_subject: 1.0,
            has_object_or_loc: 1.0,
            has_adj: 1.0,
            surprise_norm: 0.35,
            free_energy_norm: 0.42,
            ..Default::default()
        };

        let host = cache.infer(&ws, &ctx, cues).expect("host infer");
        let ws_t = Tensor::<2>::from_data(TensorData::new(ws, [1, dim]), &device);
        let ctx_t = Tensor::<2>::from_data(TensorData::new(ctx, [1, dim]), &device);
        let cue_t =
            Tensor::<2>::from_data(TensorData::new(cues.to_vec().to_vec(), [1, SPEECH_CUE_DIM]), &device);

        let (int_l, slot_l, sty_l, vec_t) = module.forward(ws_t, ctx_t, cue_t);
        let int_probs = activation::softmax(int_l, 1)
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let slot_probs = activation::sigmoid(slot_l)
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let vec_burn = vec_t.try_into_data().unwrap().try_to_vec::<f32>().unwrap();
        let sty_logits = sty_l.try_into_data().unwrap().try_to_vec::<f32>().unwrap();

        assert_eq!(host.style_variant, argmax_slice(&sty_logits));
        for (a, b) in host.intent_probs.iter().zip(int_probs.iter()) {
            assert!((a - b).abs() < 1e-4, "intent diff: {a} vs {b}");
        }
        for (a, b) in host.slot_gates.iter().zip(slot_probs.iter()) {
            assert!((a - b).abs() < 1e-4, "slot diff: {a} vs {b}");
        }
        for (a, b) in host.concept_query.iter().zip(vec_burn.iter()) {
            assert!((a - b).abs() < 1e-4, "concept query diff: {a} vs {b}");
        }
    }

    #[test]
    fn speech_decoder_training_converges_and_checkpoint_roundtrips() {
        let device = Device::flex();
        device.seed(42);
        let dim = 64;
        let mem = seed_english_lexicon(dim);
        let (train, val) = build_speech_training_dataset(&mem, 320, 80, 99);

        let train_dev = device.clone().autodiff();
        let cfg = SpeechDecoderConfig::for_dim(dim);
        let module = SpeechDecoderModule::new(&cfg, &train_dev);
        let train_cfg = SpeechTrainConfig {
            epochs: 20,
            batch_size: 32,
            ..SpeechTrainConfig::default()
        };

        let (trained, _reps) =
            train_speech_decoder(module, &train, &val, &train_cfg, &train_dev, |_| {})
                .expect("train speech decoder");
        let eval = evaluate_speech_decoder(&trained, &val, 32, &device).expect("eval");
        assert!(
            eval.intent_acc >= 0.85,
            "expected val intent_acc >= 0.85, got {}",
            eval.intent_acc
        );
        assert!(
            eval.slot_acc >= 0.85,
            "expected val slot_acc >= 0.85, got {}",
            eval.slot_acc
        );

        let ckpt_path = std::env::temp_dir().join(format!(
            "neuroaxis_speech_decoder_test_{}.bpk",
            std::process::id()
        ));
        trained.save_checkpoint(&ckpt_path).expect("save bpk");
        let cache1 = HostSpeechDecoderCache::from_module(&trained).expect("host cache1");
        let cache2 = HostSpeechDecoderCache::load_checkpoint(&ckpt_path, dim, &device)
            .expect("reload bpk cache2");
        let _ = std::fs::remove_file(&ckpt_path);

        let p1 = cache1
            .infer(
                &val[0].ws_summary,
                &val[0].ctx_state,
                val[0].cues,
            )
            .expect("infer cache1");
        let p2 = cache2
            .infer(
                &val[0].ws_summary,
                &val[0].ctx_state,
                val[0].cues,
            )
            .expect("infer cache2");
        assert_eq!(p1.intent, p2.intent);
        assert_eq!(p1.style_variant, p2.style_variant);
    }

    #[test]
    fn speech_decoder_updates_naturally_after_nameless_unification_en_and_pt() {
        let device = Device::flex();
        let dim = 32;
        let mut mem = seed_english_lexicon(dim);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();
        let beach_id = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        mem.bind_lexeme_hebbian("praia", pt.clone(), beach_id, 0.95);

        let cache = HostSpeechDecoderCache::from_module(&SpeechDecoderModule::new(
            &SpeechDecoderConfig::for_dim(dim),
            &device,
        ))
        .expect("cache");

        let vis_obs = deterministic_unit_vec(stable_hash(b"speech:beach_frame"), dim);
        let (c_vis, _, _) = mem
            .match_or_induce_perceptual_concept(ModalityId::vision(), &vis_obs, 0.60, &[], 1)
            .expect("induce nameless");

        let (before, _) = decode_thought_to_speech(
            &cache,
            &mem,
            &en,
            &vis_obs,
            &vis_obs,
            &[(c_vis, mem.label_for(c_vis, &en), 1.0)],
            &[],
            &[],
            None,
            0.8,
            -0.5,
            false,
        );
        assert!(
            before.contains("unfamiliar") || before.contains("unnamed"),
            "expected uncertain nameless phrasing before unification, got: {before}"
        );

        mem.record_explicit_identity(c_vis, beach_id, 2);
        mem.consolidate_sleep_at_cycle(&SleepConfig::default(), &[], 1);

        let (after_en, _) = decode_thought_to_speech(
            &cache,
            &mem,
            &en,
            &vis_obs,
            &vis_obs,
            &[(c_vis, mem.label_for(c_vis, &en), 1.0)],
            &[],
            &[],
            None,
            0.2,
            -1.0,
            false,
        );
        assert!(
            after_en.contains("beach"),
            "expected EN post-unification observation 'beach', got: {after_en}"
        );

        let (after_pt, _) = decode_thought_to_speech(
            &cache,
            &mem,
            &pt,
            &vis_obs,
            &vis_obs,
            &[(c_vis, mem.label_for(c_vis, &pt), 1.0)],
            &[],
            &[],
            None,
            0.2,
            -1.0,
            false,
        );
        assert!(
            after_pt.contains("praia"),
            "expected PT post-unification observation 'praia', got: {after_pt}"
        );
    }

    #[test]
    fn broca_v2_composes_multi_clause_typed_relations_en_and_pt() {
        let mut mem = AssociativeMemory::new(64);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();
        let dev = Device::flex();
        dev.seed(17);
        let cfg = SpeechDecoderConfig::for_dim(64);
        let module = SpeechDecoderModule::new(&cfg, &dev);
        let cache = HostSpeechDecoderCache::from_module(&module).expect("extract host cache");

        let heat = mem
            .induce_anchor_noun("overheating", en.clone(), &vec![0.1; 64], 1)
            .expect("induce overheating");
        let throttle = mem
            .induce_anchor_noun("throttling", en.clone(), &vec![0.2; 64], 2)
            .expect("induce throttling");
        let slow = mem
            .induce_anchor_noun("slowdown", en.clone(), &vec![0.3; 64], 3)
            .expect("induce slowdown");
        let _ = mem.bind_lexeme_hebbian("superaquecimento", pt.clone(), heat, 1.0);
        let _ = mem.bind_lexeme_hebbian("estrangulamento", pt.clone(), throttle, 1.0);
        let _ = mem.bind_lexeme_hebbian("lentidão", pt.clone(), slow, 1.0);

        let chain = vec![
            (heat, neuroaxis_core::SemanticRelationKind::Causes, throttle),
            (throttle, neuroaxis_core::SemanticRelationKind::Causes, slow),
        ];
        let ws = deterministic_unit_vec(71, 64);

        let (out_en, _) = decode_thought_to_speech_with_relations(
            &cache,
            &mem,
            &en,
            &ws,
            &ws,
            &[(heat, "overheating".to_string(), 1.0)],
            &[],
            &[],
            None,
            0.2,
            -0.5,
            false,
            &chain,
        );
        assert!(
            out_en.contains("overheating causes throttling, which causes slowdown."),
            "expected multi-clause EN causal chain, got: {out_en}"
        );

        let (out_pt, _) = decode_thought_to_speech_with_relations(
            &cache,
            &mem,
            &pt,
            &ws,
            &ws,
            &[(heat, "superaquecimento".to_string(), 1.0)],
            &[],
            &[],
            None,
            0.2,
            -0.5,
            false,
            &chain,
        );
        assert!(
            out_pt.contains("superaquecimento causa estrangulamento, que causa lentidão."),
            "expected multi-clause PT causal chain, got: {out_pt}"
        );

        let learn_action = CognitiveAction::LearnRelation {
            subject: heat,
            subject_surface: "overheating".to_string(),
            relation: neuroaxis_core::SemanticRelationKind::Causes,
            target: throttle,
            target_surface: "throttling".to_string(),
            revised_provisional: false,
        };
        let (learned_en, _) = decode_thought_to_speech(
            &cache,
            &mem,
            &en,
            &ws,
            &ws,
            &[(heat, "overheating".to_string(), 1.0)],
            &[],
            &[learn_action],
            None,
            0.2,
            -0.5,
            false,
        );
        assert!(
            learned_en.contains("learned that 'overheating' causes 'throttling'"),
            "expected typed LearnRelation in EN, got: {learned_en}"
        );
    }
}
