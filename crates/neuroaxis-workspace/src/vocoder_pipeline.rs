//! Downstream `OutputRouter` pipeline for native Block-Masked-Diffusion [`TextVocoder`] (`M57`).
//!
//! Sits strictly downstream of `OutputRouterModule` (`DecoderChannelKind::TextVocoder`, slot 2):
//! - Strictly silent (`0` emissions) during `Idle` or `ConsolidateSleep`.
//! - Automatic zero-panic failover to native Broca v2 (`TalkerSource::BrocaFallback`) if
//!   unloaded, non-finite, empty, or below `min_confidence`.
//! - Supports Plane-3 `TextDetailBank` verbatim copy-span injection (`100%` exact copy fidelity).
//! - Enforces `InnerVoiceLoop` (`ModalityId("inner_voice")`) write-containment so self-generated
//!   text never feeds back unchecked into `AssociativeMemory` (`R-075`).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::TensorData;
use neuroaxis_core::{
    CognitiveAction, DecoderChannelKind, DecoderId, LanguageTag, PartOfSpeech,
    RoutedOutputPacket, SemanticRelationKind, TalkerOutput, TalkerSource, ThoughtState, l2_norm,
    l2_normalize,
};
use neuroaxis_memory::RelationSource;
use neuroaxis_grounding::{
    ByteBpeTokenizer, ContextualTextEncoder, LazyLangAdapterCache, TextVocoder, TextVocoderConfig,
    VOCODER_COND_DIM, VOCODER_INTENT_ANSWER, VOCODER_INTENT_ASK_CLARIFICATION,
    VOCODER_INTENT_EXPRESS_JOY, VOCODER_INTENT_EXPRESS_PAIN, VOCODER_INTENT_FOLLOWUP,
    VOCODER_INTENT_REPAIR, VOCODER_INTENT_REPORT_FACT, VOCODER_INTENT_STATEMENT, VOCODER_LANG_DE,
    VOCODER_LANG_EN, VOCODER_LANG_ES, VOCODER_LANG_OTHER, VOCODER_LANG_PT, VOCODER_MAX_COPY_SLOTS,
    VOCODER_MAX_SLOTS, VocoderDecodeConfig, VocoderDecodeResult, build_vocoder_cond_vec,
};
use serde::{Deserialize, Serialize};

use crate::construction_bank::{
    AffectBucket, ConfidenceBucket, DEFAULT_CONSTRUCTION_BANK_REL, EpisodicConstructionBank,
};
use crate::discourse::DialogueAct;
use crate::engine::CognitiveEngine;
use crate::inner_voice::LeveltSelfMonitor;
use crate::model::{WorkspaceError, WorkspaceModel};
use crate::output_pipeline::{OutputPipeline, RoutedDecoder};

fn is_vocoder_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the" | "and" | "for" | "with" | "that" | "this" | "from" | "are" | "was" | "were"
            | "have" | "has" | "had" | "but" | "his" | "her" | "their" | "they" | "she" | "him"
            | "you" | "your" | "our" | "its" | "que" | "com" | "para" | "uma" | "por" | "dos"
            | "das" | "nos" | "nas" | "como" | "mais" | "foi" | "sao" | "são" | "esta" | "está"
    )
}

/// Returns true when `span` is a closed-class function word, modal, auxiliary, interrogative,
/// or conversational filler that must never be promoted to `copy_spans[0]` (`M101`).
pub(crate) fn is_closed_class_or_modal_span(span: &str) -> bool {
    let trimmed = span.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_lowercase();
    let toks: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'')
        .filter(|t| !t.is_empty())
        .collect();
    if toks.is_empty() {
        return true;
    }
    // Only treat single-token spans (or spans where every token is closed-class) as closed-class.
    toks.iter().all(|t| {
        matches!(
            *t,
            // EN modals / auxiliaries / interrogatives / articles / preps / pronouns / fillers
            "a" | "an" | "the" | "of" | "in" | "on" | "at" | "to" | "for" | "from" | "by"
                | "with" | "about" | "into" | "and" | "or" | "but" | "not" | "no"
                | "can" | "could" | "would" | "should" | "will" | "shall" | "may" | "might"
                | "must" | "do" | "does" | "did" | "is" | "are" | "was" | "were" | "be"
                | "been" | "being" | "have" | "has" | "had" | "am"
                | "what" | "who" | "whom" | "whose" | "which" | "where" | "when" | "why"
                | "how" | "please" | "tell" | "describe" | "explain"
                | "i" | "me" | "my" | "mine" | "you" | "your" | "yours" | "he" | "him"
                | "his" | "she" | "her" | "hers" | "it" | "its" | "we" | "us" | "our"
                | "they" | "them" | "their" | "this" | "that" | "these" | "those"
                // PT
                | "o" | "os" | "as" | "um" | "uma" | "uns" | "umas" | "de" | "da"
                | "dos" | "das" | "em" | "na" | "nos" | "nas" | "por" | "para"
                | "com" | "sem" | "e" | "ou" | "mas" | "não" | "nao"
                | "quem" | "que" | "qual" | "quais" | "onde" | "quando" | "como" | "porque"
                | "oque" | "pode" | "poderia" | "deve" | "sou" | "é" | "são" | "sao"
                | "foi" | "era" | "ser" | "estar" | "está" | "esta" | "nesta" | "neste"
                | "eu" | "tu" | "você" | "voce" | "ele" | "ela" | "eles" | "elas"
                | "isso" | "isto" | "aquilo" | "meu" | "minha" | "seu" | "sua"
                // ES
                | "el" | "la" | "los" | "las" | "un" | "una" | "unos" | "unas" | "del"
                | "en" | "con" | "sin" | "y" | "pero" | "quien" | "quién" | "qué" | "cual"
                | "cuál" | "dónde" | "donde" | "cuando" | "cuándo" | "puede" | "debe"
                | "es" | "son" | "soy" | "yo" | "tú" | "él" | "ella" | "eso" | "esto"
                // DE
                | "der" | "die" | "ein" | "eine" | "einen" | "einem" | "einer"
                | "von" | "mit" | "für" | "fur" | "und" | "oder" | "aber" | "nicht"
                | "wer" | "wie" | "wo" | "wann" | "warum" | "welche" | "welcher"
                | "kann" | "könnte" | "soll" | "muss" | "ist" | "sind" | "bin" | "war"
                | "ich" | "du" | "er" | "sie" | "wir" | "ihr" | "bitte"
        )
    })
}

/// Builds lossless `16 × dim` conditioning slots identically for BOTH training and inference:
/// - **Slots `0..k` (`k <= 8`):** Direct lossless semantic/concept anchors (either explicit
///   `AssociativeMemory` concept/relation vectors, or `slot 0 = sentence vec` + up to `7`
///   evenly-spaced contextual content-token vectors via `ContextualTextEncoder`).
/// - **Slots `k..16`:** Live `JEPA-2 Core v3` working-memory dynamics from `ws_model`.
pub fn build_vocoder_slots_batch<'a, F>(
    items: &[(&str, Option<&[Vec<f32>]>)],
    ctx_enc: &ContextualTextEncoder,
    lookup: F,
    ws_model: &WorkspaceModel,
    dim: usize,
    device: &Device,
) -> Result<Vec<Vec<Vec<f32>>>, WorkspaceError>
where
    F: Fn(&str) -> Option<&'a [f32]>,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let infer_dev = device.clone().without_autodiff();
    let ws_slots = ws_model.num_slots().min(VOCODER_MAX_SLOTS);
    let max_direct = 8usize.min(VOCODER_MAX_SLOTS);

    // 1. Batch-encode raw text items (both sentence vector and contextual token vectors).
    let text_indices: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(_, (_, exp))| exp.is_none_or(|v| v.is_empty()))
        .map(|(i, _)| i)
        .collect();
    let text_strings: Vec<String> = text_indices
        .iter()
        .map(|&i| items[i].0.to_string())
        .collect();

    let sent_vecs = if text_strings.is_empty() {
        Vec::new()
    } else {
        ctx_enc
            .encode_sentences_with_lookup(&text_strings, &lookup, &infer_dev)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?
    };
    let tok_seqs = if text_strings.is_empty() {
        Vec::new()
    } else {
        ctx_enc
            .encode_token_embeddings_with_lookup(&text_strings, false, &lookup, &infer_dev)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?
    };

    let mut direct_per_item: Vec<Vec<Vec<f32>>> = vec![Vec::new(); items.len()];
    for (pos_i, &item_idx) in text_indices.iter().enumerate() {
        let mut anchors: Vec<Vec<f32>> = Vec::with_capacity(max_direct);
        if let Some(sv) = sent_vecs.get(pos_i) {
            if sv.len() == dim && l2_norm(sv) > 1e-6 {
                anchors.push(l2_normalize(sv));
            }
        }
        if let Some(seq) = tok_seqs.get(pos_i) {
            let content_indices: Vec<usize> = seq
                .iter()
                .enumerate()
                .filter(|(_, (tok, v))| {
                    tok.len() >= 3
                        && !is_vocoder_stopword(tok.as_str())
                        && v.len() == dim
                        && l2_norm(v) > 1e-6
                })
                .map(|(ti, _)| ti)
                .collect();
            let need = max_direct.saturating_sub(anchors.len());
            if !content_indices.is_empty() && need > 0 {
                if content_indices.len() <= need {
                    for ti in content_indices {
                        anchors.push(l2_normalize(&seq[ti].1));
                    }
                } else {
                    for k in 0..need {
                        let pick = k * (content_indices.len() - 1) / (need.saturating_sub(1).max(1));
                        let ti = content_indices[pick];
                        anchors.push(l2_normalize(&seq[ti].1));
                    }
                }
            }
        }
        if anchors.is_empty() {
            anchors.push(vec![0.0f32; dim]);
        }
        direct_per_item[item_idx] = anchors;
    }

    for (item_idx, (_, exp_opt)) in items.iter().enumerate() {
        if let Some(exp) = exp_opt {
            if !exp.is_empty() {
                let mut anchors: Vec<Vec<f32>> = Vec::with_capacity(max_direct);
                for v in exp.iter().take(max_direct) {
                    if v.len() == dim && l2_norm(v) > 1e-6 {
                        anchors.push(l2_normalize(v));
                    }
                }
                if anchors.is_empty() {
                    anchors.push(vec![0.0f32; dim]);
                }
                direct_per_item[item_idx] = anchors;
            }
        }
    }

    // 2. Run frozen `WorkspaceModel Core v3` in chunks of 128 and append dynamic slots `k..16`.
    let mut out_slots: Vec<Vec<Vec<f32>>> = Vec::with_capacity(items.len());
    for chunk_start in (0..items.len()).step_by(128) {
        let chunk_end = (chunk_start + 128).min(items.len());
        let b = chunk_end - chunk_start;
        let max_m = direct_per_item[chunk_start..chunk_end]
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(1)
            .max(1);
        let mut ent_flat = Vec::with_capacity(b * max_m * dim);
        let mut mask_flat = Vec::with_capacity(b * max_m);
        let mut mem_flat = Vec::with_capacity(b * dim);
        for ents in &direct_per_item[chunk_start..chunk_end] {
            for e in ents {
                ent_flat.extend_from_slice(e);
                mask_flat.push(1.0f32);
            }
            let pad = max_m.saturating_sub(ents.len());
            if pad > 0 {
                ent_flat.extend(std::iter::repeat_n(0.0f32, pad * dim));
                mask_flat.extend(std::iter::repeat_n(0.0f32, pad));
            }
            if let Some(first) = ents.first() {
                mem_flat.extend_from_slice(first);
            } else {
                mem_flat.extend(std::iter::repeat_n(0.0f32, dim));
            }
        }
        let slots0 = Tensor::<3>::zeros([b, ws_model.num_slots(), dim], &infer_dev);
        let ent_t = Tensor::<3>::from_data(TensorData::new(ent_flat, [b, max_m, dim]), &infer_dev);
        let mask_t = Tensor::<2>::from_data(TensorData::new(mask_flat, [b, max_m]), &infer_dev);
        let mem_t = Tensor::<2>::from_data(TensorData::new(mem_flat, [b, dim]), &infer_dev);
        let ws_out = ws_model.forward_step_batched_entities_with_think_steps(
            slots0,
            ent_t,
            Some(mask_t),
            mem_t,
            None,
            None,
            None,
            1,
            0,
        );
        let flat_ws = ws_out
            .next_slots
            .try_into_data()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let stride = ws_model.num_slots() * dim;
        for bi in 0..b {
            let mut combined = direct_per_item[chunk_start + bi].clone();
            let rem = VOCODER_MAX_SLOTS.saturating_sub(combined.len()).min(ws_slots);
            for si in 0..rem {
                let off = bi * stride + si * dim;
                combined.push(l2_normalize(&flat_ws[off..off + dim]));
            }
            out_slots.push(combined);
        }
    }
    Ok(out_slots)
}

/// Convenience single-item wrapper around [`build_vocoder_slots_batch`].
pub fn build_vocoder_slots_for_text<'a, F>(
    text: &str,
    explicit_concepts: Option<&[Vec<f32>]>,
    ctx_enc: &ContextualTextEncoder,
    lookup: F,
    ws_model: &WorkspaceModel,
    dim: usize,
    device: &Device,
) -> Result<Vec<Vec<f32>>, WorkspaceError>
where
    F: Fn(&str) -> Option<&'a [f32]>,
{
    let batch = build_vocoder_slots_batch(
        &[(text, explicit_concepts)],
        ctx_enc,
        lookup,
        ws_model,
        dim,
        device,
    )?;
    Ok(batch.into_iter().next().unwrap_or_default())
}

fn default_max_discourse_blocks() -> usize {
    3
}

/// Runtime configuration for [`TextVocoderPipeline`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextVocoderPipelineConfig {
    pub decoder_id: DecoderId,
    pub min_confidence: f32,
    pub decode: VocoderDecodeConfig,
    pub enable_broca_failover: bool,
    #[serde(default = "default_max_discourse_blocks")]
    pub max_discourse_blocks: usize,
}

impl Default for TextVocoderPipelineConfig {
    fn default() -> Self {
        Self {
            decoder_id: DecoderChannelKind::TextVocoder.default_decoder_id(),
            min_confidence: 0.15,
            decode: VocoderDecodeConfig::default(),
            enable_broca_failover: true,
            max_discourse_blocks: default_max_discourse_blocks(),
        }
    }
}

/// Honest generation-mode classification for telemetry (`M108`, `R-266`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplyGenerationMode {
    FreeNeural,
    MixedFreeAndFallback,
    MaskedInpaint,
    TemplateFallback,
    DirectAnchor,
}

impl ReplyGenerationMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::FreeNeural => "free_neural",
            Self::MixedFreeAndFallback => "mixed_free_and_fallback",
            Self::MaskedInpaint => "masked_inpaint",
            Self::TemplateFallback => "template_fallback",
            Self::DirectAnchor => "direct_anchor",
        }
    }
}

/// Telemetry counters for [`TextVocoderPipeline`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextVocoderPipelineStats {
    pub native_emissions: u64,
    pub failover_count: u64,
    pub silent_skips: u64,
    pub total_copy_hits: u64,
    #[serde(default)]
    pub free_neural_count: u64,
    #[serde(default)]
    pub mixed_free_and_fallback_count: u64,
    #[serde(default)]
    pub masked_inpaint_count: u64,
    #[serde(default)]
    pub template_fallback_count: u64,
    #[serde(default)]
    pub direct_anchor_count: u64,
    #[serde(default)]
    pub free_clause_count: u64,
    #[serde(default)]
    pub total_clause_count: u64,
    #[serde(default)]
    pub winner_k_counts: [u64; 3],
    #[serde(default)]
    pub fallback_clauses: u64,
    #[serde(default)]
    pub think_more_sketches_accepted: u64,
}

/// Realizes specialized [`crate::discourse_planner::EventPragmaticFrame`] moves cleanly across
/// `EN`/`PT`/`ES`/`DE` without canned infobox prefixes (`M108`, `R-264`).
/// Returns `None` for `ExplainConcept` / `FollowUpElaborate` so they continue through the
/// neural M103 multi-proposition + M99/M107 Broca pipeline untouched.
fn realize_event_pragmatic_frame(
    frame: &crate::discourse_planner::EventPragmaticFrame,
) -> Option<String> {
    use crate::discourse_planner::CommunicativeMove;
    let lang = frame.lang.as_str();
    let cap_first = |s: &str| -> String {
        let trimmed = s.trim();
        let mut chars = trimmed.chars();
        match chars.next() {
            Some(c) => format!("{}{}", c.to_uppercase(), chars.as_str()),
            None => String::new(),
        }
    };
    match frame.move_kind {
        CommunicativeMove::SocialGreeting => Some(
            match lang {
                "pt" => "Olá! Que bom conversar com você.",
                "es" => "¡Hola! Qué gusto hablar contigo.",
                "de" => "Hallo! Schön, mit dir zu sprechen.",
                _ => "Hello! Glad to talk with you.",
            }
            .to_string(),
        ),
        CommunicativeMove::ExpressAffect => {
            let steady = frame.affect_valence >= -0.15;
            Some(
                match (lang, steady) {
                    ("pt", true) => "Olá! Estou calmo e pronto para conversar.",
                    ("pt", false) => "Olá! Estou um pouco sobrecarregado, mas atento para conversar.",
                    ("es", true) => "¡Hola! Estoy tranquilo y listo para conversar.",
                    ("es", false) => "¡Hola! Estoy algo tensionado, pero atento para ayudarte.",
                    ("de", true) => "Hallo! Mir geht es ruhig und ich bin bereit für unser Gespräch.",
                    ("de", false) => "Hallo! Ich bin etwas angespannt, aber aufmerksam für dich da.",
                    (_, true) => "Hello! I am calm, steady, and ready to talk.",
                    (_, false) => "Hello! I feel a bit strained, but I am attentive and here with you.",
                }
                .to_string(),
            )
        }
        CommunicativeMove::CompareEntities
        | CommunicativeMove::ExplainCause
        | CommunicativeMove::RecallEpisode
        | CommunicativeMove::VerifyPolarity
        | CommunicativeMove::ReconcileBelief => frame
            .grounded_answer
            .as_deref()
            .map(cap_first)
            .filter(|s| !s.is_empty()),
        CommunicativeMove::AcknowledgeTeach => {
            let s = frame.primary_subject.as_deref()?;
            let t = frame.secondary_subject.as_deref()?;
            Some(match lang {
                "pt" => format!("Entendido: {s} está ligado a {t}."),
                "es" => format!("Entendido: {s} está relacionado con {t}."),
                "de" => format!("Verstanden: {s} gehört zu {t}."),
                _ => format!("Got it: {s} relates to {t}."),
            })
        }
        CommunicativeMove::ExplainConcept
        | CommunicativeMove::FollowUpElaborate
        | CommunicativeMove::CuriosityFollowUp
        | CommunicativeMove::AskClarification => None,
    }
}

fn is_idle_or_sleep(thought: &ThoughtState) -> bool {
    thought.is_idle
        || thought
            .telemetry
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { .. }))
}

fn lang_tag_to_vocoder_id(lang: &LanguageTag) -> usize {
    let s = lang.as_str();
    if s.eq_ignore_ascii_case("pt") || s.to_ascii_lowercase().starts_with("pt-") {
        VOCODER_LANG_PT
    } else if s.eq_ignore_ascii_case("en") || s.to_ascii_lowercase().starts_with("en-") {
        VOCODER_LANG_EN
    } else if s.eq_ignore_ascii_case("es") || s.to_ascii_lowercase().starts_with("es-") {
        VOCODER_LANG_ES
    } else if s.eq_ignore_ascii_case("de") || s.to_ascii_lowercase().starts_with("de-") {
        VOCODER_LANG_DE
    } else {
        VOCODER_LANG_OTHER
    }
}

fn broca_fallback_draft(thought: &ThoughtState) -> String {
    let labels: Vec<&str> = thought
        .telemetry
        .active_concepts
        .iter()
        .take(5)
        .map(|(_, lbl, _)| lbl.as_str())
        .filter(|s| !s.is_empty())
        .collect();
    if !labels.is_empty() {
        return format!("{}.", labels.join(", "));
    }
    thought.telemetry.input_summary.trim().to_string()
}

fn thought_is_question_or_explanation(thought: &ThoughtState) -> bool {
    let raw = thought.telemetry.input_summary.trim();
    let extracted = raw
        .split_once(':')
        .map(|(_, r)| r.trim().trim_matches('"'))
        .unwrap_or(raw)
        .to_ascii_lowercase();
    if extracted.contains('?') {
        return true;
    }
    const Q_PREFIXES: &[&str] = &[
        "what ", "who ", "where ", "when ", "why ", "how ", "explain ", "define ", "o que ",
        "qual ", "quem ", "onde ", "quando ", "como ", "por que ",
    ];
    Q_PREFIXES.iter().any(|p| extracted.starts_with(p))
}

pub(crate) fn cond_from_thought_with_act(
    thought: &ThoughtState,
    act: Option<DialogueAct>,
) -> [f32; VOCODER_COND_DIM] {
    let lang_id = lang_tag_to_vocoder_id(&thought.preferred_lang);
    let aff = &thought.telemetry.affect;
    let intent_id = match act {
        Some(DialogueAct::LexicalCorrect | DialogueAct::FactualCorrect) => VOCODER_INTENT_REPAIR,
        Some(DialogueAct::FollowUp) => VOCODER_INTENT_FOLLOWUP,
        Some(DialogueAct::Clarify) => VOCODER_INTENT_ASK_CLARIFICATION,
        _ => {
            if thought
                .telemetry
                .actions
                .iter()
                .any(|a| matches!(a, CognitiveAction::AskQuestion { .. }))
            {
                VOCODER_INTENT_ASK_CLARIFICATION
            } else if aff.pain >= 0.45 {
                VOCODER_INTENT_EXPRESS_PAIN
            } else if aff.joy >= 0.45 && aff.valence > 0.25 {
                VOCODER_INTENT_EXPRESS_JOY
            } else if !thought.telemetry.active_concepts.is_empty()
                && thought_is_question_or_explanation(thought)
            {
                VOCODER_INTENT_ANSWER
            } else if !thought.telemetry.active_concepts.is_empty() {
                VOCODER_INTENT_REPORT_FACT
            } else {
                VOCODER_INTENT_STATEMENT
            }
        }
    };
    build_vocoder_cond_vec(
        lang_id,
        intent_id,
        aff.valence,
        aff.arousal_load,
        aff.pain,
        aff.joy,
        aff.learning_progress,
        aff.overload_pain,
        thought.telemetry.epistemic_dispersion,
    )
}

pub(crate) fn build_live_vocoder_inputs(
    engine: &CognitiveEngine,
    thought: &ThoughtState,
    ws_summary: &[f32],
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<String>) {
    let dim = engine.memory().dim().max(1);
    let lang = &thought.preferred_lang;
    let draft_opt = thought.telemetry.actions.iter().find_map(|a| match a {
        CognitiveAction::EmitConceptualResponse { summary, .. } if !summary.trim().is_empty() => {
            Some(summary.as_str())
        }
        CognitiveAction::AskQuestion { question, .. } if !question.trim().is_empty() => {
            Some(question.as_str())
        }
        _ => None,
    });

    // 1. Direct semantic anchors (draft gist + M99 multi-turn dialogue context [current + last 3 turns]
    //    + active concepts + primary relation targets + recalls) matching the front slots TextVocoder
    //    was trained on (`slots 0..k`), followed by live Core v3 working-memory slots (`engine.cached_slots_flat()`).
    let mut slots: Vec<Vec<f32>> = Vec::with_capacity(VOCODER_MAX_SLOTS);
    let topic_vec = engine.discourse_memory().active_topic_vec();
    let topic_neighbors = engine.discourse_memory().active_topic_concepts();
    if let (Some(draft), Some(ctx_enc)) = (draft_opt, engine.contextual_text_encoder()) {
        let mut front_texts: Vec<String> = vec![draft.to_string()];
        let user_utt = thought.telemetry.input_summary.trim();
        if !user_utt.is_empty() {
            front_texts.push(user_utt.to_string());
        }
        for turn in engine.discourse_memory().recent_turns().iter().rev().take(3) {
            if !turn.raw_text.trim().is_empty() && slots.len() + front_texts.len() < 4 {
                front_texts.push(turn.raw_text.trim().to_string());
            }
        }
        if let Ok(vecs) = ctx_enc.encode_sentences_with_lookup(
            &front_texts,
            |w| {
                engine
                    .memory()
                    .resolve_lexeme_with_topic(lang, w, None, topic_vec, topic_neighbors)
                    .first()
                    .and_then(|&(c, _, _)| {
                        engine.memory().concept_embedding(engine.memory().canonical_id(c))
                    })
            },
            engine.device(),
        ) {
            for dv in vecs {
                if dv.len() == dim && l2_norm(&dv) > 1e-6 && slots.len() < 4 {
                    slots.push(l2_normalize(&dv));
                }
            }
        }
    }
    if slots.is_empty() && !thought.context_state.is_empty() && l2_norm(&thought.context_state) > 1e-6
    {
        slots.push(l2_normalize(&thought.context_state));
    }

    let mut copy_spans: Vec<String> = Vec::new();
    let mut fallback_embs: Vec<Vec<f32>> = Vec::new();
    let mut push_span_and_slot = |lbl: &str, emb: &[f32], add_slot: bool| {
        let clean = lbl.replace('_', " ").trim().to_string();
        if clean.is_empty() || emb.len() != dim || l2_norm(emb) <= 1e-6 {
            return;
        }
        let unit = l2_normalize(emb);
        if add_slot && slots.len() < 8 {
            slots.push(unit.clone());
        }
        if copy_spans.len() < VOCODER_MAX_COPY_SLOTS && !copy_spans.contains(&clean) {
            copy_spans.push(clean);
            fallback_embs.push(unit);
        }
    };

    let speaker_id = engine.discourse_memory().current_speaker().map(|(c, _)| *c);
    let self_id = engine.discourse_memory().self_agent().map(|(c, _)| *c);
    let has_human_direct_relation = |canon: neuroaxis_core::ConceptId| -> bool {
        engine
            .memory()
            .all_relations_for(canon)
            .iter()
            .any(|r| r.is_confirmed() && r.source == RelationSource::HumanDirect)
    };
    let is_content_pos = |canon: neuroaxis_core::ConceptId| -> bool {
        if speaker_id == Some(canon) || self_id == Some(canon) {
            return true;
        }
        !matches!(
            engine.memory().concept(canon).map(|c| c.canonical_pos),
            Some(
                PartOfSpeech::Pronoun
                    | PartOfSpeech::Determiner
                    | PartOfSpeech::Preposition
                    | PartOfSpeech::SpatialPreposition
                    | PartOfSpeech::Conjunction
            )
        )
    };

    // Rank active concepts: content & non-closed-class first, then HumanDirect-grounded senses
    // before background WordNet homographs, preserving activation order on ties (`M101`).
    let mut ranked_active: Vec<(usize, neuroaxis_core::ConceptId, String, bool, bool)> = thought
        .telemetry
        .active_concepts
        .iter()
        .enumerate()
        .filter_map(|(orig_idx, &(cid, _, _))| {
            let canon = engine.memory().canonical_id(cid);
            let lbl = engine
                .memory()
                .preferred_label(canon, lang)
                .unwrap_or_default();
            let clean = lbl.replace('_', " ").trim().to_string();
            if clean.is_empty() {
                return None;
            }
            let content_ok = is_content_pos(canon) && !is_closed_class_or_modal_span(&clean);
            let hd_ok = has_human_direct_relation(canon);
            Some((orig_idx, canon, clean, content_ok, hd_ok))
        })
        .collect();
    ranked_active.sort_by(|a, b| {
        b.3.cmp(&a.3)
            .then_with(|| b.4.cmp(&a.4))
            .then_with(|| a.0.cmp(&b.0))
    });

    // If all active concepts were closed-class (e.g. 3rd-person follow-up "What is its category?"
    // or "O que é ele?"), inject `discourse_memory.last_topic()` as the primary topic anchor (`M101`).
    let has_content_active = ranked_active.iter().any(|r| r.3);
    let mut topic_injected = false;
    let mut has_any_span = false;
    if !has_content_active {
        if let Some((topic_cid, _)) = engine.discourse_memory().last_topic() {
            let tcanon = engine.memory().canonical_id(*topic_cid);
            if let (Some(tl), Some(te)) = (
                engine.memory().preferred_label(tcanon, lang),
                engine.memory().concept_embedding(tcanon),
            ) {
                let clean = tl.replace('_', " ").trim().to_string();
                if !clean.is_empty() && !is_closed_class_or_modal_span(&clean) {
                    push_span_and_slot(&clean, te, true);
                    topic_injected = true;
                    has_any_span = true;
                    let mut hypernyms: Vec<(bool, f32, f32, neuroaxis_core::ConceptId)> = engine
                        .memory()
                        .all_relations_for(tcanon)
                        .into_iter()
                        .filter(|r| {
                            r.is_confirmed()
                                && r.weight > 0.2
                                && r.relation == SemanticRelationKind::Hypernym
                        })
                        .map(|r| {
                            let tgt = engine.memory().canonical_id(r.target);
                            let tsim = if !topic_vec.is_empty() {
                                engine.memory().sense_neighborhood_similarity(tgt, topic_vec)
                            } else {
                                0.0
                            };
                            (r.source == RelationSource::HumanDirect, tsim, r.weight, tgt)
                        })
                        .collect();
                    hypernyms.sort_by(|a, b| {
                        b.0.cmp(&a.0)
                            .then_with(|| (b.2 + 0.5 * b.1).total_cmp(&(a.2 + 0.5 * a.1)))
                    });
                    for (_, _, _, tgt) in hypernyms.into_iter().take(2) {
                        if let (Some(ol), Some(oe)) = (
                            engine.memory().preferred_label(tgt, lang),
                            engine.memory().concept_embedding(tgt),
                        ) {
                            let oclean = ol.replace('_', " ").trim().to_string();
                            if !oclean.is_empty()
                                && !is_closed_class_or_modal_span(&oclean)
                                && !oclean.eq_ignore_ascii_case(&clean)
                            {
                                push_span_and_slot(&oclean, oe, true);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut primary_relations_added = topic_injected;
    for (_orig_idx, canon, clean, content_ok, _hd_ok) in ranked_active.into_iter().take(6) {
        if !content_ok && (has_any_span || has_content_active) {
            continue;
        }
        if let Some(emb) = engine.memory().concept_embedding(canon) {
            push_span_and_slot(&clean, emb, true);
            has_any_span = true;
            if !primary_relations_added && content_ok {
                primary_relations_added = true;
                let all_rels = engine.memory().all_relations_for(canon);
                // Prefer confirmed HumanDirect Hypernym relations before Dictionary/WordNet homographs.
                let mut hypernyms: Vec<(bool, f32, f32, neuroaxis_core::ConceptId)> = all_rels
                    .iter()
                    .filter(|r| {
                        r.is_confirmed()
                            && r.weight > 0.2
                            && r.relation == SemanticRelationKind::Hypernym
                    })
                    .map(|r| {
                        let tgt = engine.memory().canonical_id(r.target);
                        let tsim = if !topic_vec.is_empty() {
                            engine.memory().sense_neighborhood_similarity(tgt, topic_vec)
                        } else {
                            0.0
                        };
                        (r.source == RelationSource::HumanDirect, tsim, r.weight, tgt)
                    })
                    .collect();
                hypernyms.sort_by(|a, b| {
                    b.0.cmp(&a.0)
                        .then_with(|| (b.2 + 0.5 * b.1).total_cmp(&(a.2 + 0.5 * a.1)))
                });
                for (_, _, _, tgt) in hypernyms.into_iter().take(2) {
                    if let (Some(tl), Some(te)) = (
                        engine.memory().preferred_label(tgt, lang),
                        engine.memory().concept_embedding(tgt),
                    ) {
                        let tclean = tl.replace('_', " ").trim().to_string();
                        if !tclean.is_empty()
                            && !is_closed_class_or_modal_span(&tclean)
                            && !tclean.eq_ignore_ascii_case(&clean)
                        {
                            push_span_and_slot(&tclean, te, true);
                        }
                    }
                }
                let mut other_rels: Vec<(bool, f32, f32, neuroaxis_core::ConceptId)> = all_rels
                    .iter()
                    .filter(|r| {
                        r.is_confirmed()
                            && r.weight > 0.2
                            && r.relation != SemanticRelationKind::Hypernym
                    })
                    .map(|r| {
                        let tgt = engine.memory().canonical_id(r.target);
                        let tsim = if !topic_vec.is_empty() {
                            engine.memory().sense_neighborhood_similarity(tgt, topic_vec)
                        } else {
                            0.0
                        };
                        (r.source == RelationSource::HumanDirect, tsim, r.weight, tgt)
                    })
                    .collect();
                other_rels.sort_by(|a, b| {
                    b.0.cmp(&a.0)
                        .then_with(|| (b.2 + 0.5 * b.1).total_cmp(&(a.2 + 0.5 * a.1)))
                });
                for (_, _, _, tgt) in other_rels.into_iter().take(3) {
                    if let (Some(tl), Some(te)) = (
                        engine.memory().preferred_label(tgt, lang),
                        engine.memory().concept_embedding(tgt),
                    ) {
                        let tclean = tl.replace('_', " ").trim().to_string();
                        if !tclean.is_empty()
                            && !is_closed_class_or_modal_span(&tclean)
                            && !tclean.eq_ignore_ascii_case(&clean)
                        {
                            push_span_and_slot(&tclean, te, true);
                        }
                    }
                }
            }
        }
    }
    for &(rcid, _, _) in thought.telemetry.recalled_associations.iter().take(3) {
        let rcanon = engine.memory().canonical_id(rcid);
        if let (Some(rl), Some(re)) = (
            engine.memory().preferred_label(rcanon, lang),
            engine.memory().concept_embedding(rcanon),
        ) {
            let rclean = rl.replace('_', " ").trim().to_string();
            if !has_any_span && is_closed_class_or_modal_span(&rclean) {
                continue;
            }
            push_span_and_slot(&rclean, re, true);
            has_any_span = true;
        }
    }

    if !thought.context_state.is_empty() && copy_spans.len() < VOCODER_MAX_COPY_SLOTS {
        for (_, entry) in engine.text_detail_bank().retrieve(&thought.context_state, 4) {
            for sp in &entry.exact_spans {
                if copy_spans.len() >= VOCODER_MAX_COPY_SLOTS {
                    break;
                }
                if copy_spans.is_empty() && is_closed_class_or_modal_span(&sp.text) {
                    continue;
                }
                if !copy_spans.contains(&sp.text) {
                    copy_spans.push(sp.text.clone());
                    fallback_embs.push(l2_normalize(&entry.semantic_key));
                }
            }
        }
    }

    // Fill remaining slots from live Core v3 workspace slots (`engine.cached_slots_flat()`)!
    for ws_slot in engine.cached_slots_flat().chunks_exact(dim) {
        if slots.len() >= VOCODER_MAX_SLOTS {
            break;
        }
        if l2_norm(ws_slot) > 1e-6 {
            slots.push(l2_normalize(ws_slot));
        }
    }
    if !ws_summary.is_empty() && l2_norm(ws_summary) > 1e-6 && slots.len() < VOCODER_MAX_SLOTS {
        slots.push(l2_normalize(ws_summary));
    }

    // Encode Plane-3 `copy_keys` in ContextualTextEncoder sentence space (matching training).
    let copy_keys = if !copy_spans.is_empty() {
        if let Some(ctx_enc) = engine.contextual_text_encoder() {
            match ctx_enc.encode_sentences_with_lookup(
                &copy_spans,
                |w| {
                    engine
                        .memory()
                        .resolve_lexeme(lang, w)
                        .first()
                        .and_then(|&(c, _)| {
                            engine.memory().concept_embedding(engine.memory().canonical_id(c))
                        })
                },
                engine.device(),
            ) {
                Ok(vecs) if vecs.len() == copy_spans.len() => {
                    vecs.into_iter().map(|v| l2_normalize(&v)).collect()
                }
                _ => fallback_embs,
            }
        } else {
            fallback_embs
        }
    } else {
        Vec::new()
    };

    (slots, copy_keys, copy_spans)
}

fn resolve_deixis_query_anchor(
    lang: &str,
    raw_user_text: &str,
    thought: &ThoughtState,
    engine_opt: Option<&CognitiveEngine>,
) -> Option<String> {
    let trimmed = raw_user_text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_lowercase();
    let is_first_person = lower.contains("who am i")
        || lower.contains("quem sou eu")
        || lower.contains("quien soy yo")
        || lower.contains("wer bin ich");
    let is_second_person = lower.contains("who are you")
        || lower.contains("quem é você")
        || lower.contains("quem e voce")
        || lower.contains("quien eres")
        || lower.contains("wer bist du");
    if !is_first_person && !is_second_person {
        return None;
    }

    // Prefer an already-grounded EmitConceptualResponse sentence only when it isn't a raw
    // "I notice ..." / "Eu noto ..." concept-dump template.
    if let Some(summary) = thought.telemetry.actions.iter().find_map(|a| match a {
        CognitiveAction::EmitConceptualResponse { summary, .. } if !summary.trim().is_empty() => {
            Some(summary.trim())
        }
        _ => None,
    }) {
        let s_low = summary.to_lowercase();
        let is_concept_dump = s_low.starts_with("i notice ")
            || s_low.starts_with("eu noto ")
            || s_low.contains("; recalling ")
            || s_low.contains("; recordando ");
        let mentions_agent = s_low.contains("user_speaker")
            || s_low.contains("neuroaxis_self")
            || s_low.contains("interlocutor");
        if mentions_agent && !is_concept_dump && !LeveltSelfMonitor::is_degenerate(summary) {
            return Some(summary.to_string());
        }
    }

    let speaker_lbl = engine_opt
        .and_then(|e| e.discourse_memory().current_speaker().map(|(_, l)| l.as_str()))
        .unwrap_or("user_speaker");
    let self_lbl = engine_opt
        .and_then(|e| e.discourse_memory().self_agent().map(|(_, l)| l.as_str()))
        .unwrap_or("neuroaxis_self");

    let l = lang.to_lowercase();
    let reply = if is_first_person {
        if l.starts_with("pt") {
            format!("Você é {speaker_lbl}, meu interlocutor nesta conversa.")
        } else if l.starts_with("es") {
            format!("Tú eres {speaker_lbl}, mi interlocutor en esta conversación.")
        } else if l.starts_with("de") {
            format!("Du bist {speaker_lbl}, mein Gesprächspartner in diesem Chat.")
        } else {
            format!("You are {speaker_lbl}, the speaker in this conversation.")
        }
    } else if l.starts_with("pt") {
        format!("Eu sou {self_lbl} (NeuroAxis), seu assistente cognitivo nesta conversa.")
    } else if l.starts_with("es") {
        format!("Yo soy {self_lbl} (NeuroAxis), tu asistente cognitivo en esta conversación.")
    } else if l.starts_with("de") {
        format!("Ich bin {self_lbl} (NeuroAxis), dein kognitiver Assistent in diesem Chat.")
    } else {
        format!("I am {self_lbl} (NeuroAxis), your cognitive assistant in this conversation.")
    };
    Some(reply)
}

fn clean_rendered_whitespace(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace(" .", ".")
        .replace(" ,", ",")
        .replace(" ?", "?")
        .replace(" !", "!")
        .replace(" :", ":")
        .replace(" ;", ";")
}

/// Metadata for a verified live dialogue reply eligible for `M100` quarantine (`D-096`).
#[derive(Debug, Clone)]
pub struct VerifiedReplyMeta {
    pub epoch: u64,
    pub raw_user_text: String,
    pub rendered_reply: String,
    pub copy_spans: Vec<String>,
    pub act: DialogueAct,
    pub affect: AffectBucket,
    pub confidence: ConfidenceBucket,
    pub lang: String,
    pub round_trip_cosine: f32,
    pub plane3_fidelity: f32,
}

/// Returns `true` for the four seeded `M110` Broca languages (`en`/`pt`/`es`/`de`).
/// Unseeded L3 languages (e.g. `fr`, `ja` taught online in `M106`) route directly through
/// `EpisodicConstructionBank`.
#[inline]
fn is_seeded_broca_lang(lang: &str) -> bool {
    matches!(lang, "en" | "pt" | "es" | "de")
}

/// M111: Grounded preverbal clause specification fed to the re-entrant `BD3-LM` (`B=8`) loop.
struct ClauseSpec {
    copy_spans: Vec<String>,
    copy_keys: Vec<Vec<f32>>,
    required_spans: Vec<String>,
    expected_polarity: Option<bool>,
    anchor_vec: Option<Vec<f32>>,
    fallback_text: Option<String>,
    intent_id: usize,
    is_social: bool,
}

fn format_clause_sentence(raw: &str) -> String {
    let mut s = clean_rendered_whitespace(raw);
    if s.is_empty() {
        return s;
    }
    if let Some(first_alpha) = s.chars().position(|c| c.is_alphabetic()) {
        let chars: Vec<char> = s.chars().collect();
        let up = chars[first_alpha].to_uppercase().to_string();
        let prefix: String = chars[..first_alpha].iter().collect();
        let suffix: String = chars[first_alpha + 1..].iter().collect();
        s = format!("{prefix}{up}{suffix}");
    }
    s = s.trim().to_string();
    if !s.ends_with(['.', '!', '?']) {
        s.push('.');
    }
    s
}

/// Callback invoked inside `DirectorAction::ThinkMore` (`M124-6`) to run a read-only
/// visual/auditory mental sketch via shared imagination decoders (`0` extra VRAM).
pub type ThinkMoreSketchRenderer = Box<
    dyn FnMut(
            crate::multimodal_monitor::SketchModality,
            &[f32],
            &[f32],
            u64,
        ) -> crate::multimodal_monitor::MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>
        + Send,
>;

/// Native Block-Masked-Diffusion `TextVocoder` output pipeline with strict `Idle`/`Sleep`
/// silence, `M109` `DiscourseDirector` + `M110`/`M111` re-entrant clause-by-clause free `BD3-LM`
/// (`B=8`) + `ReMDM` + adaptive CFG loop, `LeveltSelfMonitor` gating, and `EpisodicConstructionBank`
/// demoted strictly to unseeded L3 languages (`M106`) and grounding-safety failover.
pub struct TextVocoderPipeline {
    config: TextVocoderPipelineConfig,
    vocoder: Option<TextVocoder>,
    bpe: Option<ByteBpeTokenizer>,
    adapter_cache: Option<LazyLangAdapterCache>,
    session_style_adapter_cache: Option<LazyLangAdapterCache>,
    style_reload_generation: Option<Arc<AtomicU64>>,
    last_seen_style_generation: u64,
    halting_prefs: crate::style_consolidation::DiscourseDirectorHaltingPrefs,
    director: Option<crate::discourse_director::DiscourseDirector>,
    construction_bank: EpisodicConstructionBank,
    self_monitor: LeveltSelfMonitor,
    surface_lexicon: Option<crate::inner_voice::SurfaceLexicon>,
    mental_sketchpad: crate::multimodal_monitor::MentalSketchpad,
    sketch_renderer: Option<ThinkMoreSketchRenderer>,
    last_think_more_sketch:
        Option<(crate::multimodal_monitor::SketchModality, neuroaxis_core::SensoryFrame)>,
    device: Device,
    stats: TextVocoderPipelineStats,
    last_output: Option<TalkerOutput>,
    last_verified_reply: Option<VerifiedReplyMeta>,
    last_generation_mode: Option<ReplyGenerationMode>,
    last_turn_free_clauses: usize,
    last_turn_total_clauses: usize,
    rejection_reasons: BTreeMap<String, u64>,
    last_clauses: Vec<String>,
    recent_construction_ids: Vec<String>,
    sink: Option<mpsc::Sender<TalkerOutput>>,
    latest_slot: Option<Arc<Mutex<Option<TalkerOutput>>>>,
    latest_verified_slot: Option<Arc<Mutex<Option<VerifiedReplyMeta>>>>,
}

/// Authoritative orthogonal Move -> `VOCODER_INTENT_*` mapping shared by live synthesis
/// (`vocoder_pipeline.rs`) and `M111`/`M124-4` frame calibration (`vocoder_train.rs`).
/// Prevents intent-ID collision across distinct communicative moves inside the existing
/// `VOCODER_COND_DIM = 24` conditioning vector (Invariant 6, zero `.bpk` layout change).
pub(crate) fn vocoder_intent_for_move(
    move_kind: crate::discourse_planner::CommunicativeMove,
    polarity: Option<bool>,
    aff_joy: f32,
    aff_pain: f32,
) -> usize {
    use crate::discourse_planner::CommunicativeMove;
    match move_kind {
        CommunicativeMove::SocialGreeting | CommunicativeMove::ExpressAffect => {
            if aff_joy >= aff_pain {
                VOCODER_INTENT_EXPRESS_JOY
            } else {
                VOCODER_INTENT_EXPRESS_PAIN
            }
        }
        CommunicativeMove::CompareEntities => VOCODER_INTENT_STATEMENT,
        CommunicativeMove::ExplainCause => VOCODER_INTENT_FOLLOWUP,
        CommunicativeMove::RecallEpisode => neuroaxis_grounding::VOCODER_INTENT_NARRATIVE,
        CommunicativeMove::VerifyPolarity => {
            if polarity == Some(false) {
                neuroaxis_grounding::VOCODER_INTENT_REFUSAL
            } else {
                VOCODER_INTENT_ANSWER
            }
        }
        CommunicativeMove::AcknowledgeTeach => VOCODER_INTENT_REPAIR,
        CommunicativeMove::CuriosityFollowUp | CommunicativeMove::AskClarification => {
            VOCODER_INTENT_ASK_CLARIFICATION
        }
        CommunicativeMove::ExplainConcept
        | CommunicativeMove::FollowUpElaborate
        | CommunicativeMove::ReconcileBelief => VOCODER_INTENT_REPORT_FACT,
    }
}

/// Language-agnostic social-intent validator (`M123-6`, Invariant 1 — zero hardcoded vocabularies).
/// Checks minimum length, semantic round-trip alignment with the social `EventPragmaticFrame`,
/// and (when Wernicke is loaded) rejects interrogative/correction/clarification acts.
pub(crate) fn verify_social_draft_language_agnostic(
    text: &str,
    round_trip_cosine: f32,
    lang: &LanguageTag,
    wernicke: Option<&crate::wernicke::WernickeHead>,
    ctx_enc: Option<&neuroaxis_grounding::ContextualTextEncoder>,
    device: &Device,
) -> bool {
    if text.split_whitespace().count() < 2 {
        return false;
    }
    if !round_trip_cosine.is_finite() || round_trip_cosine < 0.12 {
        return false;
    }
    if let Some(wk) = wernicke {
        if let Ok(pred) = wk.predict_turn(lang, text, &[], ctx_enc, device) {
            return !matches!(
                pred.act,
                DialogueAct::Query
                    | DialogueAct::Teach
                    | DialogueAct::LexicalCorrect
                    | DialogueAct::FactualCorrect
                    | DialogueAct::Clarify
            );
        }
    }
    true
}

/// Advances inter-clause workspace slots via 1 quarantined read-only `Core v3` forward step
/// (`M123-6`, zero weight or memory mutation) so slot differentiation is preserved across clauses.
/// Falls back to linear blending only when detached without an engine.
pub(crate) fn advance_clause_slots_quarantined(
    live_slots: &mut [Vec<f32>],
    zen: &[f32],
    ws_model: Option<&crate::model::WorkspaceModel>,
    device: &Device,
) {
    if let Some(model) = ws_model {
        let ws_slots = model.num_slots();
        let ws_dim = model.dim();
        if ws_slots > 0 && ws_dim > 0 && zen.len() == ws_dim {
            let mut flat = vec![0.0f32; ws_slots * ws_dim];
            for (s_idx, s_vec) in live_slots.iter().enumerate().take(ws_slots) {
                let copy_n = s_vec.len().min(ws_dim);
                flat[s_idx * ws_dim..s_idx * ws_dim + copy_n].copy_from_slice(&s_vec[..copy_n]);
            }
            let cur_slots = Tensor::<3>::from_data(TensorData::new(flat, [1, ws_slots, ws_dim]), device);
            let ent = Tensor::<3>::from_data(TensorData::new(zen.to_vec(), [1, 1, ws_dim]), device);
            let mask = Tensor::<2>::ones([1, 1], device);
            let mem = Tensor::<2>::from_data(TensorData::new(zen.to_vec(), [1, ws_dim]), device);
            let out = model.forward_step_batched_entities_with_think_steps(
                cur_slots,
                ent,
                Some(mask),
                mem,
                None,
                None,
                None,
                1,
                0,
            );
            if let Ok(next_vec) = out
                .next_slots
                .try_into_data()
                .ok()
                .and_then(|d| d.convert::<f32>().try_to_vec::<f32>().ok())
                .ok_or(())
            {
                if next_vec.len() == ws_slots * ws_dim && next_vec.iter().all(|v| v.is_finite()) {
                    for (s_idx, s_vec) in live_slots.iter_mut().enumerate().take(ws_slots) {
                        let off = s_idx * ws_dim;
                        if s_vec.len() == ws_dim {
                            s_vec.copy_from_slice(&next_vec[off..off + ws_dim]);
                        }
                    }
                    return;
                }
            }
        }
    }
    for s in live_slots.iter_mut().take(8) {
        for (d, x) in s.iter_mut().enumerate() {
            if let Some(&zv) = zen.get(d) {
                *x = 0.5 * *x + 0.5 * zv;
            }
        }
    }
}

impl TextVocoderPipeline {
    /// Creates an unloaded pipeline (always fails over cleanly to native Broca v2).
    pub fn disconnected(config: TextVocoderPipelineConfig, device: Device) -> Self {
        Self {
            config,
            vocoder: None,
            bpe: None,
            adapter_cache: None,
            session_style_adapter_cache: None,
            style_reload_generation: None,
            last_seen_style_generation: 0,
            halting_prefs: crate::style_consolidation::DiscourseDirectorHaltingPrefs::default(),
            director: None,
            construction_bank: EpisodicConstructionBank::default_multilingual(),
            self_monitor: LeveltSelfMonitor::default(),
            surface_lexicon: None,
            mental_sketchpad: crate::multimodal_monitor::MentalSketchpad::default(),
            sketch_renderer: None,
            last_think_more_sketch: None,
            device: device.without_autodiff(),
            stats: TextVocoderPipelineStats::default(),
            last_output: None,
            last_verified_reply: None,
            last_generation_mode: None,
            last_turn_free_clauses: 0,
            last_turn_total_clauses: 0,
            rejection_reasons: BTreeMap::new(),
            last_clauses: Vec::new(),
            recent_construction_ids: Vec::new(),
            sink: None,
            latest_slot: None,
            latest_verified_slot: None,
        }
    }

    /// Creates a pipeline backed by an already-loaded [`TextVocoder`] and [`ByteBpeTokenizer`].
    pub fn new(
        config: TextVocoderPipelineConfig,
        vocoder: TextVocoder,
        bpe: ByteBpeTokenizer,
        device: Device,
    ) -> Self {
        Self {
            config,
            vocoder: Some(vocoder),
            bpe: Some(bpe),
            adapter_cache: None,
            session_style_adapter_cache: None,
            style_reload_generation: None,
            last_seen_style_generation: 0,
            halting_prefs: crate::style_consolidation::DiscourseDirectorHaltingPrefs::default(),
            director: None,
            construction_bank: EpisodicConstructionBank::default_multilingual(),
            self_monitor: LeveltSelfMonitor::default(),
            surface_lexicon: None,
            mental_sketchpad: crate::multimodal_monitor::MentalSketchpad::default(),
            sketch_renderer: None,
            last_think_more_sketch: None,
            device: device.without_autodiff(),
            stats: TextVocoderPipelineStats::default(),
            last_output: None,
            last_verified_reply: None,
            last_generation_mode: None,
            last_turn_free_clauses: 0,
            last_turn_total_clauses: 0,
            rejection_reasons: BTreeMap::new(),
            last_clauses: Vec::new(),
            recent_construction_ids: Vec::new(),
            sink: None,
            latest_slot: None,
            latest_verified_slot: None,
        }
    }

    /// Loads an explicit `TextVocoder` checkpoint (with sibling BPE, optional bank & adapters dir)
    /// for staged A/B benchmarking (`M107`).
    pub fn load_from_paths(
        config: TextVocoderPipelineConfig,
        vocoder_ckpt: &Path,
        ckpt_dir: &Path,
        dim: usize,
        device: Device,
    ) -> Result<Self, WorkspaceError> {
        let infer_dev = device.without_autodiff();
        let bpe_path = ckpt_dir.join("text_vocoder_bpe.json");
        let bpe = ByteBpeTokenizer::load_json(&bpe_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let voc_cfg = TextVocoderConfig::load_or_default_for_ckpt(vocoder_ckpt, dim, bpe.vocab_size());
        let vocoder = TextVocoder::new(&voc_cfg, &infer_dev)
            .load_checkpoint(vocoder_ckpt)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let bank_path = ckpt_dir.join("construction_bank.json");
        let construction_bank = if bank_path.is_file() {
            EpisodicConstructionBank::load_or_default(&bank_path)
        } else {
            EpisodicConstructionBank::load_or_default(Path::new(DEFAULT_CONSTRUCTION_BANK_REL))
        };
        let mut pipe = Self::new(config, vocoder, bpe, infer_dev.clone());
        pipe.adapter_cache = Some(LazyLangAdapterCache::new(ckpt_dir, voc_cfg.clone()));
        pipe.construction_bank = construction_bank;
        let lex_path = ckpt_dir.join("surface_lexicon.tsv");
        if lex_path.is_file() {
            pipe.surface_lexicon = crate::inner_voice::SurfaceLexicon::load_tsv(&lex_path).ok();
        }
        let dir_path = ckpt_dir.join(format!("discourse_director_{dim}d.bpk"));
        if dir_path.is_file() {
            pipe.director =
                crate::discourse_director::load_discourse_director_from_path(&dir_path, &infer_dev)
                    .ok();
        }
        Ok(pipe)
    }

    /// Loads `text_vocoder_bpe.json`, `text_vocoder_{dim}d.bpk` (auto-detecting profile via
    /// `text_vocoder_{dim}d.meta.json`), optional `construction_bank.json`, optional
    /// `discourse_director_{dim}d.bpk`, and attaches a lazy per-language adapter cache (`<= 20 MB`/lang active).
    pub fn load_from_dir(
        config: TextVocoderPipelineConfig,
        ckpt_dir: &Path,
        dim: usize,
        device: Device,
    ) -> Result<Self, WorkspaceError> {
        let infer_dev = device.without_autodiff();
        let bpe_path = ckpt_dir.join("text_vocoder_bpe.json");
        let ckpt_path = ckpt_dir.join(format!("text_vocoder_{dim}d.bpk"));
        let bpe = ByteBpeTokenizer::load_json(&bpe_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let voc_cfg = TextVocoderConfig::load_or_default_for_ckpt(&ckpt_path, dim, bpe.vocab_size());
        let vocoder = TextVocoder::new(&voc_cfg, &infer_dev)
            .load_checkpoint(&ckpt_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let bank_path = ckpt_dir.join("construction_bank.json");
        let construction_bank = if bank_path.is_file() {
            EpisodicConstructionBank::load_or_default(&bank_path)
        } else {
            EpisodicConstructionBank::load_or_default(Path::new(DEFAULT_CONSTRUCTION_BANK_REL))
        };
        let mut pipe = Self::new(config, vocoder, bpe, infer_dev.clone());
        pipe.adapter_cache = Some(LazyLangAdapterCache::new(ckpt_dir, voc_cfg.clone()));
        pipe.construction_bank = construction_bank;
        let lex_path = ckpt_dir.join("surface_lexicon.tsv");
        if lex_path.is_file() {
            pipe.surface_lexicon = crate::inner_voice::SurfaceLexicon::load_tsv(&lex_path).ok();
        }
        let dir_path = ckpt_dir.join(format!("discourse_director_{dim}d.bpk"));
        if dir_path.is_file() {
            pipe.director =
                crate::discourse_director::load_discourse_director_from_path(&dir_path, &infer_dev)
                    .ok();
        }
        Ok(pipe)
    }

    /// Synthesizes 1 concise quarantined (`is_imagination`) verbal diagnosis clause from
    /// deliberated workspace slots (`M123-8`). Strictly read-only (`&self`), zero memory writes.
    pub fn synthesize_quarantined_diagnosis_clause(
        &self,
        slots: &[Vec<f32>],
        cond_vec: &[f32; neuroaxis_grounding::VOCODER_COND_DIM],
    ) -> Option<String> {
        let (Some(voc), Some(bpe)) = (self.vocoder.as_ref(), self.bpe.as_ref()) else {
            return None;
        };
        if slots.is_empty() {
            return None;
        }
        let mut decode_cfg = self.config.decode.clone();
        decode_cfg.max_blocks = 2;
        decode_cfg.min_blocks = 1;
        let res = voc
            .generate_blocks_with_adapter(
                bpe,
                slots,
                cond_vec,
                &[],
                &[],
                &decode_cfg,
                None,
                &self.device,
            )
            .ok()?;
        let text = res.text.trim();
        if res.all_finite && !text.is_empty() && !LeveltSelfMonitor::is_degenerate(text) {
            Some(text.to_string())
        } else {
            None
        }
    }

    pub fn set_adapters_dir(&mut self, dir: &Path) {
        if let Some(cache) = self.adapter_cache.as_mut() {
            cache.set_ckpt_dir(dir);
        }
    }

    /// Configures a per-session directory containing `M112` sleep-consolidated `MAD-X` style
    /// adapters (`<session_dir>/style_adapters/`), strictly isolated from frozen `data/checkpoints/`.
    pub fn set_session_style_dir(&mut self, dir: &Path) {
        if let Some(cache) = self.session_style_adapter_cache.as_mut() {
            cache.set_ckpt_dir(dir);
        } else if let Some(bpe) = self.bpe.as_ref() {
            let mut voc_cfg = TextVocoderConfig::desktop_60m(
                self.vocoder.as_ref().map_or(512, TextVocoder::d_model),
            );
            voc_cfg.vocab_size = bpe.vocab_size();
            self.session_style_adapter_cache = Some(LazyLangAdapterCache::new(dir, voc_cfg));
        }
    }

    /// Attaches a generation counter bumped by `NeuroaxisDaemon` after sleep style consolidation
    /// so the live pipeline automatically reloads `<session_dir>/style_adapters/` on the next turn.
    pub fn with_style_reload_generation(mut self, gen: Arc<AtomicU64>) -> Self {
        self.last_seen_style_generation = gen.load(Ordering::Acquire);
        self.style_reload_generation = Some(gen);
        self
    }

    /// Reloads session style adapters from disk (clearing the cached active language adapter).
    pub fn reload_session_style_adapters(&mut self) {
        if let Some(cache) = self.session_style_adapter_cache.as_mut() {
            cache.unload();
        }
    }

    /// Installs consolidated `DiscourseDirectorHaltingPrefs` (`M112`).
    pub fn set_halting_prefs(
        &mut self,
        prefs: crate::style_consolidation::DiscourseDirectorHaltingPrefs,
    ) {
        self.halting_prefs = prefs;
    }

    /// Read-only access to active `DiscourseDirectorHaltingPrefs` (`M112`).
    pub fn halting_prefs(&self) -> &crate::style_consolidation::DiscourseDirectorHaltingPrefs {
        &self.halting_prefs
    }

    pub fn active_adapter_ram_mb(&self) -> f32 {
        self.adapter_cache
            .as_ref()
            .map_or(0.0, LazyLangAdapterCache::active_adapter_ram_mb)
    }

    pub fn model_param_count(&self) -> usize {
        self.vocoder.as_ref().map_or(0, TextVocoder::param_count)
    }

    pub fn tokenizer(&self) -> Option<&ByteBpeTokenizer> {
        self.bpe.as_ref()
    }

    pub fn vocoder_ref(&self) -> Option<&TextVocoder> {
        self.vocoder.as_ref()
    }

    pub fn with_sink(mut self, tx: mpsc::Sender<TalkerOutput>) -> Self {
        self.sink = Some(tx);
        self
    }

    /// Attaches a shared synchronized slot updated immediately whenever this pipeline emits output.
    pub fn with_latest_slot(mut self, slot: Arc<Mutex<Option<TalkerOutput>>>) -> Self {
        self.latest_slot = Some(slot);
        self
    }

    /// Attaches a shared slot forwarding verified live replies for `M100` quarantine (`D-096`).
    pub fn with_verified_slot(mut self, slot: Arc<Mutex<Option<VerifiedReplyMeta>>>) -> Self {
        self.latest_verified_slot = Some(slot);
        self
    }

    /// Attaches a read-only visual/auditory sketch renderer invoked during `DirectorAction::ThinkMore`
    /// (`M124-6`), reusing shared imagination decoder instances with zero extra VRAM.
    pub fn with_sketch_renderer(mut self, renderer: ThinkMoreSketchRenderer) -> Self {
        self.sketch_renderer = Some(renderer);
        self
    }

    /// Read-only access to the pipeline's `ThinkMore` [`MentalSketchpad`] (`M124-6`).
    pub fn mental_sketchpad(&self) -> &crate::multimodal_monitor::MentalSketchpad {
        &self.mental_sketchpad
    }

    /// Most recent quarantined imagination frame produced inside `ThinkMore` (`M124-6`).
    pub fn last_think_more_sketch(
        &self,
    ) -> Option<&(crate::multimodal_monitor::SketchModality, neuroaxis_core::SensoryFrame)> {
        self.last_think_more_sketch.as_ref()
    }

    /// Takes the most recent verified live reply metadata produced by this pipeline (`M100`).
    pub fn take_last_verified_reply(&mut self) -> Option<VerifiedReplyMeta> {
        self.last_verified_reply.take()
    }

    fn record_verified_reply(&mut self, meta: VerifiedReplyMeta) {
        self.last_verified_reply = Some(meta.clone());
        if let Some(ref slot) = self.latest_verified_slot {
            if let Ok(mut guard) = slot.lock() {
                *guard = Some(meta);
            }
        }
    }

    fn record_output(&mut self, out: TalkerOutput) -> Option<TalkerOutput> {
        self.last_output = Some(out.clone());
        if let Some(ref slot) = self.latest_slot {
            if let Ok(mut guard) = slot.lock() {
                *guard = Some(out.clone());
            }
        }
        if let Some(tx) = &self.sink {
            let _ = tx.send(out.clone());
        }
        Some(out)
    }

    pub fn stats(&self) -> TextVocoderPipelineStats {
        self.stats
    }

    pub fn rejection_reasons(&self) -> &BTreeMap<String, u64> {
        &self.rejection_reasons
    }

    pub fn last_output(&self) -> Option<&TalkerOutput> {
        self.last_output.as_ref()
    }

    pub fn last_generation_mode(&self) -> Option<ReplyGenerationMode> {
        self.last_generation_mode
    }

    /// Clauses emitted in the most recent turn (used for streaming text and `M88` prosody).
    pub fn last_clauses(&self) -> &[String] {
        &self.last_clauses
    }

    /// Honest count of free-neural clauses emitted in the most recent turn (`M111`).
    pub fn last_turn_free_clauses(&self) -> usize {
        self.last_turn_free_clauses
    }

    /// Total clauses emitted in the most recent turn (`M111`).
    pub fn last_turn_total_clauses(&self) -> usize {
        self.last_turn_total_clauses
    }

    fn record_generation_mode(&mut self, mode: ReplyGenerationMode) {
        self.last_generation_mode = Some(mode);
        match mode {
            ReplyGenerationMode::FreeNeural => {
                self.stats.free_neural_count = self.stats.free_neural_count.saturating_add(1);
            }
            ReplyGenerationMode::MixedFreeAndFallback => {
                self.stats.mixed_free_and_fallback_count = self
                    .stats
                    .mixed_free_and_fallback_count
                    .saturating_add(1);
            }
            ReplyGenerationMode::MaskedInpaint => {
                self.stats.masked_inpaint_count = self.stats.masked_inpaint_count.saturating_add(1);
            }
            ReplyGenerationMode::TemplateFallback => {
                self.stats.template_fallback_count =
                    self.stats.template_fallback_count.saturating_add(1);
            }
            ReplyGenerationMode::DirectAnchor => {
                self.stats.direct_anchor_count = self.stats.direct_anchor_count.saturating_add(1);
            }
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.vocoder.is_some() && self.bpe.is_some()
    }

    /// Pre-warms WGPU/Vulkan compute shaders so Turn 1 achieves steady-state block latency.
    pub fn warmup(&self) {
        if let (Some(voc), Some(bpe)) = (&self.vocoder, &self.bpe) {
            voc.warmup(bpe, &self.device);
        }
    }

    /// Direct synthesis helper from explicit `16 × 512d` slots, conditioning vector, and
    /// Plane-3 verbatim copy table.
    pub fn synthesize_from_slots(
        &self,
        slots: &[Vec<f32>],
        cond: &[f32; VOCODER_COND_DIM],
        copy_keys: &[Vec<f32>],
        copy_spans: &[String],
        decode_override: Option<&VocoderDecodeConfig>,
    ) -> Result<VocoderDecodeResult, WorkspaceError> {
        let (Some(voc), Some(bpe)) = (&self.vocoder, &self.bpe) else {
            return Err(WorkspaceError::Store("TextVocoder is not loaded".to_string()));
        };
        let cfg = decode_override.unwrap_or(&self.config.decode);
        voc.generate_blocks(bpe, slots, cond, copy_keys, copy_spans, cfg, &self.device)
            .map_err(|e| WorkspaceError::Store(e.to_string()))
    }

    /// Synthesizes a live reply for `thought` using the engine's active concept embeddings,
    /// `context_state`, workspace summary, multi-turn discourse history, and Plane-3
    /// `TextDetailBank` verbatim spans.
    pub fn synthesize_thought_with_engine(
        &mut self,
        thought: &ThoughtState,
        engine: &CognitiveEngine,
    ) -> Option<TalkerOutput> {
        if is_idle_or_sleep(thought) {
            self.stats.silent_skips = self.stats.silent_skips.saturating_add(1);
            return None;
        }
        // Sync live M112 halting preferences from the engine on every turn.
        self.halting_prefs = engine.halting_prefs().clone();
        let last_turn = engine.discourse_memory().recent_turns().back();
        let act = last_turn.map(|t| t.parsed_act);
        let raw_user_text = last_turn
            .map(|t| t.raw_text.as_str())
            .unwrap_or(thought.telemetry.input_summary.as_str());
        let (slots, copy_keys, copy_spans) =
            build_live_vocoder_inputs(engine, thought, engine.workspace_summary());
        self.synthesize_for_thought_with_context(
            thought,
            act,
            raw_user_text,
            Some(engine),
            Some(engine.construction_bank()),
            Some(engine.workspace_summary()),
            engine.contextual_text_encoder(),
            &slots,
            &copy_keys,
            &copy_spans,
        )
    }

    fn emit_broca_failover(&mut self, thought: &ThoughtState, reason: String, t0: Instant) -> Option<TalkerOutput> {
        if !self.config.enable_broca_failover {
            return None;
        }
        self.stats.failover_count = self.stats.failover_count.saturating_add(1);
        let fallback_text = broca_fallback_draft(thought);
        if fallback_text.is_empty() {
            return None;
        }
        self.record_generation_mode(ReplyGenerationMode::TemplateFallback);
        let out = TalkerOutput {
            epoch: thought.epoch,
            language: thought.preferred_lang.clone(),
            text: fallback_text,
            source: TalkerSource::BrocaFallback,
            latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
            fallback_reason: Some(reason),
        };
        self.record_output(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn synthesize_for_thought_with_context(
        &mut self,
        thought: &ThoughtState,
        act_opt: Option<DialogueAct>,
        raw_user_text: &str,
        engine_opt: Option<&CognitiveEngine>,
        bank_override: Option<&EpisodicConstructionBank>,
        preverbal_plan: Option<&[f32]>,
        ctx_enc: Option<&neuroaxis_grounding::ContextualTextEncoder>,
        slots: &[Vec<f32>],
        copy_keys: &[Vec<f32>],
        copy_spans: &[String],
    ) -> Option<TalkerOutput> {
        let t0 = Instant::now();
        if is_idle_or_sleep(thought) {
            self.stats.silent_skips = self.stats.silent_skips.saturating_add(1);
            return None;
        }
        // Hot-reload session style adapters if daemon sleep consolidation bumped the generation.
        if let Some(ref gen_arc) = self.style_reload_generation {
            let g = gen_arc.load(Ordering::Acquire);
            if g != self.last_seen_style_generation {
                self.reload_session_style_adapters();
                self.last_seen_style_generation = g;
            }
        }
        let active_halting_prefs = engine_opt
            .map(CognitiveEngine::halting_prefs)
            .unwrap_or(&self.halting_prefs)
            .clone();
        self.last_turn_free_clauses = 0;
        self.last_turn_total_clauses = 0;
        let lang_str = thought.preferred_lang.as_str();

        // M101: Anchor 1st/2nd-person deixis queries ("Who am I?", "Quem sou eu?", "Quem é você?")
        // directly to the grounded speaker/self identity from `DiscourseMemory` / `EmitConceptualResponse`
        // BEFORE `AskQuestion`, so unknown auxiliary words like "sou" never override deixis answers.
        if let Some(deixis_reply) =
            resolve_deixis_query_anchor(lang_str, raw_user_text, thought, engine_opt)
        {
            self.stats.native_emissions = self.stats.native_emissions.saturating_add(1);
            self.record_generation_mode(ReplyGenerationMode::DirectAnchor);
            let out = TalkerOutput {
                epoch: thought.epoch,
                language: thought.preferred_lang.clone(),
                text: deixis_reply,
                source: TalkerSource::NativeVocoder,
                latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
                fallback_reason: None,
            };
            return self.record_output(out);
        }

        // M101: Anchor clarification turns directly to the grounded `AskQuestion` action so
        // `TextVocoder` never overwrites an uncertainty-gated question with WordNet neighbors.
        if let Some(question) = thought.telemetry.actions.iter().find_map(|a| match a {
            CognitiveAction::AskQuestion { question, .. } if !question.trim().is_empty() => {
                Some(question.trim())
            }
            _ => None,
        }) {
            if !LeveltSelfMonitor::is_degenerate(question) {
                self.stats.native_emissions = self.stats.native_emissions.saturating_add(1);
                self.record_generation_mode(ReplyGenerationMode::DirectAnchor);
                let out = TalkerOutput {
                    epoch: thought.epoch,
                    language: thought.preferred_lang.clone(),
                    text: question.to_string(),
                    source: TalkerSource::NativeVocoder,
                    latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
                    fallback_reason: None,
                };
                return self.record_output(out);
            }
        }

        self.last_clauses.clear();
        // M108 (`R-264`) / M111 (`R-241`/`R-272`):
        // Plan the turn's `EventPragmaticFrame`. For seeded languages (`en`/`pt`/`es`/`de`) with
        // a loaded `TextVocoder`, run the **re-entrant clause-by-clause free `BD3-LM` (`B=8`) +
        // `ReMDM` + adaptive CFG + `DiscourseDirector`** loop, demoting `EpisodicConstructionBank`
        // and `realize_event_pragmatic_frame` strictly to grounding-safety failover when all
        // `K = 3` free drafts are rejected by `LeveltSelfMonitor`.
        // Unseeded L3 languages (`M106`, e.g. `fr`/`ja`) continue directly to `EpisodicConstructionBank`.
        let frame_opt = engine_opt.map(|engine| {
            let frame_act = act_opt.unwrap_or_else(|| {
                if thought_is_question_or_explanation(thought) {
                    DialogueAct::Query
                } else {
                    DialogueAct::Assert
                }
            });
            crate::discourse_planner::plan_event_pragmatic_frame(
                engine,
                thought,
                frame_act,
                raw_user_text,
                self.config.max_discourse_blocks,
            )
        });

        let (Some(voc), Some(bpe)) = (&self.vocoder, &self.bpe) else {
            return self.emit_broca_failover(thought, "vocoder_unloaded".to_string(), t0);
        };
        let cond = cond_from_thought_with_act(thought, act_opt);
        let adp_ref = self
            .adapter_cache
            .as_mut()
            .and_then(|c| c.get_or_load(lang_str, &self.device));
        let act = act_opt.unwrap_or_else(|| {
            if thought
                .telemetry
                .actions
                .iter()
                .any(|a| matches!(a, CognitiveAction::AskQuestion { .. }))
            {
                DialogueAct::Clarify
            } else if thought_is_question_or_explanation(thought) {
                DialogueAct::Query
            } else {
                DialogueAct::Assert
            }
        });
        let aff = &thought.telemetry.affect;
        let affect_b = AffectBucket::from_valence_pain_joy(aff.valence, aff.pain, aff.joy);
        let conf_b = ConfidenceBucket::from_confidence(1.0 - thought.telemetry.epistemic_dispersion);

        if is_seeded_broca_lang(lang_str) {
            if let Some(engine) = engine_opt {
                let lang_tag = &thought.preferred_lang;
                let lookup_fn = |w: &str| -> Option<&[f32]> {
                    engine
                        .memory()
                        .resolve_lexeme(lang_tag, w)
                        .first()
                        .and_then(|&(c, _)| {
                            engine
                                .memory()
                                .concept_embedding(engine.memory().canonical_id(c))
                        })
                };
                let span_key = |sp: &str| -> Vec<f32> {
                    if let Some(v) = lookup_fn(sp) {
                        return l2_normalize(v);
                    }
                    if let Some(enc) = ctx_enc {
                        if let Ok(mut vs) =
                            enc.encode_sentences_with_lookup(&[sp.to_string()], lookup_fn, &self.device)
                        {
                            if let Some(v) = vs.pop() {
                                if l2_norm(&v) > 1e-6 {
                                    return l2_normalize(&v);
                                }
                            }
                        }
                    }
                    slots
                        .first()
                        .cloned()
                        .unwrap_or_else(|| vec![0.0f32; voc.d_model().max(512)])
                };

                let mut clause_specs: Vec<ClauseSpec> = Vec::new();
                if let Some(ref frame) = frame_opt {
                    if frame.is_specialized_move() {
                        use crate::discourse_planner::CommunicativeMove;
                        if matches!(frame.move_kind, CommunicativeMove::CompareEntities)
                            && (!frame.shared_features.is_empty()
                                || !frame.contrasting_features.is_empty())
                        {
                            let a_lbl = frame.primary_subject.as_deref().unwrap_or("").trim();
                            let b_lbl = frame.secondary_subject.as_deref().unwrap_or("").trim();
                            // Clause 1: Shared similarity (`[a, b, shared_feat]`).
                            if let Some(shared_feat) = frame.shared_features.first() {
                                let mut c_spans = Vec::new();
                                for s in [a_lbl, b_lbl, shared_feat.as_str()] {
                                    if !s.is_empty()
                                        && !c_spans.iter().any(|e: &String| e.eq_ignore_ascii_case(s))
                                    {
                                        c_spans.push(s.to_string());
                                    }
                                }
                                let c_keys: Vec<Vec<f32>> =
                                    c_spans.iter().map(|s| span_key(s)).collect();
                                let anchor_vec = ctx_enc.and_then(|enc| {
                                    let q = c_spans.join(" ");
                                    enc.encode_sentences_with_lookup(&[q], lookup_fn, &self.device)
                                        .ok()
                                        .and_then(|mut v| v.pop())
                                        .filter(|v| l2_norm(v) > 1e-6)
                                        .map(|v| l2_normalize(&v))
                                });
                                let fb = match lang_str {
                                    "pt" => format!(
                                        "Tanto {a_lbl} quanto {b_lbl} compartilham {shared_feat}."
                                    ),
                                    "es" => format!(
                                        "Tanto {a_lbl} como {b_lbl} comparten {shared_feat}."
                                    ),
                                    "de" => format!(
                                        "Sowohl {a_lbl} als auch {b_lbl} teilen {shared_feat}."
                                    ),
                                    _ => format!(
                                        "Both {a_lbl} and {b_lbl} share {shared_feat}."
                                    ),
                                };
                                clause_specs.push(ClauseSpec {
                                    required_spans: c_spans.clone(),
                                    copy_spans: c_spans,
                                    copy_keys: c_keys,
                                    expected_polarity: None,
                                    anchor_vec,
                                    fallback_text: Some(fb),
                                    intent_id: vocoder_intent_for_move(
                                        CommunicativeMove::CompareEntities,
                                        None,
                                        aff.joy,
                                        aff.pain,
                                    ),
                                    is_social: false,
                                });
                            }
                            // Clause 2+: Contrastive features (`[subj, feat]`).
                            for entry in frame.contrasting_features.iter().take(2) {
                                let (subj, feat) = entry
                                    .split_once(": ")
                                    .map(|(s, f)| (s.trim(), f.trim()))
                                    .unwrap_or((a_lbl, entry.trim()));
                                if subj.is_empty() || feat.is_empty() {
                                    continue;
                                }
                                let mut c_spans = vec![subj.to_string()];
                                if !feat.eq_ignore_ascii_case(subj) {
                                    c_spans.push(feat.to_string());
                                }
                                let c_keys: Vec<Vec<f32>> =
                                    c_spans.iter().map(|s| span_key(s)).collect();
                                let anchor_vec = ctx_enc.and_then(|enc| {
                                    let q = format!("{subj} {feat}");
                                    enc.encode_sentences_with_lookup(&[q], lookup_fn, &self.device)
                                        .ok()
                                        .and_then(|mut v| v.pop())
                                        .filter(|v| l2_norm(v) > 1e-6)
                                        .map(|v| l2_normalize(&v))
                                });
                                let fb = match lang_str {
                                    "pt" => format!("{subj} é {feat}."),
                                    "es" => format!("{subj} es {feat}."),
                                    "de" => format!("{subj} ist {feat}."),
                                    _ => format!("{subj} is {feat}."),
                                };
                                clause_specs.push(ClauseSpec {
                                    required_spans: c_spans.clone(),
                                    copy_spans: c_spans,
                                    copy_keys: c_keys,
                                    expected_polarity: None,
                                    anchor_vec,
                                    fallback_text: Some(fb),
                                    intent_id: vocoder_intent_for_move(
                                        CommunicativeMove::ExplainConcept,
                                        None,
                                        aff.joy,
                                        aff.pain,
                                    ),
                                    is_social: false,
                                });
                            }
                        } else {
                        let is_social = matches!(
                            frame.move_kind,
                            CommunicativeMove::SocialGreeting | CommunicativeMove::ExpressAffect
                        );
                        let mut c_spans: Vec<String> = Vec::new();
                        if matches!(frame.move_kind, CommunicativeMove::VerifyPolarity) {
                            if let Some(pol) = frame.polarity {
                                let pword = match (lang_str, pol) {
                                    ("pt", true) => "Sim",
                                    ("pt", false) => "Não",
                                    ("es", true) => "Sí",
                                    ("es", false) => "No",
                                    ("de", true) => "Ja",
                                    ("de", false) => "Nein",
                                    (_, true) => "Yes",
                                    (_, false) => "No",
                                };
                                c_spans.push(pword.to_string());
                            }
                        }
                        if !is_social {
                            for sp in frame.copy_spans.iter().take(4) {
                                if !c_spans.iter().any(|e| e.eq_ignore_ascii_case(sp)) {
                                    c_spans.push(sp.clone());
                                }
                            }
                            if matches!(frame.move_kind, CommunicativeMove::CompareEntities) {
                                for feat in frame
                                    .shared_features
                                    .iter()
                                    .chain(frame.contrasting_features.iter())
                                {
                                    if c_spans.len() >= 4 {
                                        break;
                                    }
                                    if !c_spans.iter().any(|e| e.eq_ignore_ascii_case(feat)) {
                                        c_spans.push(feat.clone());
                                    }
                                }
                            }
                        }
                        let c_keys: Vec<Vec<f32>> = c_spans.iter().map(|s| span_key(s)).collect();
                        let req_spans = if is_social {
                            Vec::new()
                        } else if matches!(frame.move_kind, CommunicativeMove::CompareEntities) {
                            c_spans.iter().take(4).cloned().collect()
                        } else {
                            frame.copy_spans.iter().take(3).cloned().collect()
                        };
                        let anchor_vec = ctx_enc.and_then(|enc| {
                            let q = if !frame.copy_spans.is_empty() {
                                frame.copy_spans.join(" ")
                            } else {
                                raw_user_text.to_string()
                            };
                            enc.encode_sentences_with_lookup(&[q], lookup_fn, &self.device)
                                .ok()
                                .and_then(|mut v| v.pop())
                                .filter(|v| l2_norm(v) > 1e-6)
                                .map(|v| l2_normalize(&v))
                        });
                        let intent_id = vocoder_intent_for_move(
                            frame.move_kind,
                            frame.polarity,
                            aff.joy,
                            aff.pain,
                        );
                        clause_specs.push(ClauseSpec {
                            copy_spans: c_spans,
                            copy_keys: c_keys,
                            required_spans: req_spans,
                            expected_polarity: if matches!(
                                frame.move_kind,
                                CommunicativeMove::VerifyPolarity
                            ) {
                                frame.polarity
                            } else {
                                None
                            },
                            anchor_vec,
                            fallback_text: realize_event_pragmatic_frame(frame),
                            intent_id,
                            is_social,
                        });
                        }
                    }
                }

                // Multi-proposition (`M103`) or single-fact `ExplainConcept` / `FollowUpElaborate`.
                if clause_specs.is_empty() && self.config.max_discourse_blocks >= 2 {
                    let plan = crate::discourse_planner::plan_preverbal_propositions(
                        engine,
                        thought,
                        act,
                        raw_user_text,
                        self.config.max_discourse_blocks,
                    );
                    if plan.propositions.len() >= 2 {
                        let bank = bank_override.unwrap_or(&self.construction_bank);
                        let recent_ids = self.recent_construction_ids.clone();
                        for prop in &plan.propositions {
                            let entries = bank.retrieve_for_clause_role_readonly(
                                act,
                                prop.role,
                                prop.relation,
                                affect_b,
                                conf_b,
                                lang_str,
                                prop.copy_keys.get(1).map(Vec::as_slice),
                                1,
                                &recent_ids,
                            );
                            let fb = entries.first().map(|e| {
                                EpisodicConstructionBank::realize_grounded_fallback(
                                    e,
                                    &prop.copy_spans,
                                )
                            });
                            let anchor_vec = ctx_enc.and_then(|enc| {
                                let q = prop.copy_spans.join(" ");
                                enc.encode_sentences_with_lookup(&[q], lookup_fn, &self.device)
                                    .ok()
                                    .and_then(|mut v| v.pop())
                                    .filter(|v| l2_norm(v) > 1e-6)
                                    .map(|v| l2_normalize(&v))
                            });
                            clause_specs.push(ClauseSpec {
                                copy_spans: prop.copy_spans.clone(),
                                copy_keys: prop.copy_keys.clone(),
                                required_spans: prop.copy_spans.clone(),
                                expected_polarity: None,
                                anchor_vec,
                                fallback_text: fb,
                                intent_id: vocoder_intent_for_move(
                                    crate::discourse_planner::CommunicativeMove::ExplainConcept,
                                    None,
                                    aff.joy,
                                    aff.pain,
                                ),
                                is_social: false,
                            });
                        }
                    }
                }

                if clause_specs.is_empty() && !copy_spans.is_empty() {
                    let focused_n = copy_spans.len().min(2);
                    let focused_spans = copy_spans[..focused_n].to_vec();
                    let focused_keys = copy_keys[..copy_keys.len().min(focused_n)].to_vec();
                    let bank = bank_override.unwrap_or(&self.construction_bank);
                    let entries = bank.retrieve_top_k_readonly(
                        act,
                        affect_b,
                        conf_b,
                        lang_str,
                        slots.first().map(Vec::as_slice),
                        1,
                        &self.recent_construction_ids,
                    );
                    let fb = entries.first().map(|e| {
                        EpisodicConstructionBank::realize_grounded_fallback(e, &focused_spans)
                    });
                    let anchor_vec = ctx_enc.and_then(|enc| {
                        let q = focused_spans.join(" ");
                        enc.encode_sentences_with_lookup(&[q], lookup_fn, &self.device)
                            .ok()
                            .and_then(|mut v| v.pop())
                            .filter(|v| l2_norm(v) > 1e-6)
                            .map(|v| l2_normalize(&v))
                    });
                    clause_specs.push(ClauseSpec {
                        copy_spans: focused_spans.clone(),
                        copy_keys: focused_keys,
                        required_spans: focused_spans,
                        expected_polarity: None,
                        anchor_vec,
                        fallback_text: fb,
                        intent_id: vocoder_intent_for_move(
                            crate::discourse_planner::CommunicativeMove::ExplainConcept,
                            None,
                            aff.joy,
                            aff.pain,
                        ),
                        is_social: false,
                    });
                }

                if !clause_specs.is_empty() {
                    let effective_clause_cap = active_halting_prefs.effective_max_clauses(
                        lang_str,
                        self.config.max_discourse_blocks.max(clause_specs.len()).max(1),
                    );
                    let mut active_clause_specs: Vec<ClauseSpec> = clause_specs
                        .into_iter()
                        .take(effective_clause_cap)
                        .collect();
                    let slot_dim = slots.first().map(Vec::len).unwrap_or(512).max(1);
                    let mut live_slots: Vec<Vec<f32>> = (0..VOCODER_MAX_SLOTS)
                        .map(|i| {
                            slots
                                .get(i)
                                .cloned()
                                .unwrap_or_else(|| vec![0.0f32; slot_dim])
                        })
                        .collect();
                    let z_anchor = active_clause_specs[0]
                        .anchor_vec
                        .clone()
                        .or_else(|| slots.first().cloned())
                        .unwrap_or_else(|| vec![0.0f32; slot_dim]);
                    let mut z_curr = l2_normalize(&z_anchor);
                    let mut emitted_clauses: Vec<String> = Vec::with_capacity(active_clause_specs.len());
                    let mut emitted_tids: Vec<u16> = Vec::new();
                    let mut all_copy_spans: Vec<String> = Vec::new();
                    let mut total_copy_hits = 0usize;
                    let mut cos_sum = 0.0f32;
                    let mut fid_sum = 0.0f32;
                    let mut free_clause_count = 0usize;
                    let mut clause_idx = 0usize;
                    let mut consecutive_think = 0usize;
                    let max_prefix_toks = 32usize;

                    for step in 0..crate::discourse_director::DISCOURSE_DIRECTOR_MAX_HORIZON {
                        if clause_idx >= active_clause_specs.len() {
                            break;
                        }
                        let (z_pred, mut action) = if let Some(ref dir) = self.director {
                            let dir_slots = dir.num_slots();
                            let dir_dim = dir.dim();
                            let mut flat = vec![0.0f32; dir_slots * dir_dim];
                            for s in 0..dir_slots.min(live_slots.len()) {
                                let n = dir_dim.min(live_slots[s].len());
                                flat[s * dir_dim..s * dir_dim + n]
                                    .copy_from_slice(&live_slots[s][..n]);
                            }
                            let zc = if z_curr.len() == dir_dim {
                                z_curr.clone()
                            } else {
                                vec![0.0f32; dir_dim]
                            };
                            let za = if z_anchor.len() == dir_dim {
                                z_anchor.clone()
                            } else {
                                vec![0.0f32; dir_dim]
                            };
                            dir.predict_step(&flat, &zc, &za, step, &self.device)
                                .map(|(zp, _, probs)| {
                                    let steered = active_halting_prefs.apply_to_action_probs(
                                        lang_str,
                                        step,
                                        emitted_clauses.len(),
                                        probs,
                                    );
                                    (zp, steered)
                                })
                                .unwrap_or((z_curr.clone(), crate::discourse_director::DirectorAction::SpeakClause))
                        } else {
                            let probs = [0.05, 0.70, 0.25];
                            let steered = active_halting_prefs.apply_to_action_probs(
                                lang_str,
                                step,
                                emitted_clauses.len(),
                                probs,
                            );
                            (z_curr.clone(), steered)
                        };

                        if action == crate::discourse_director::DirectorAction::ThinkMore
                            && consecutive_think
                                >= crate::discourse_director::DISCOURSE_DIRECTOR_MAX_THINK_CONSECUTIVE
                        {
                            action = crate::discourse_director::DirectorAction::SpeakClause;
                        }
                        if action == crate::discourse_director::DirectorAction::Yield
                            && emitted_clauses.is_empty()
                        {
                            action = crate::discourse_director::DirectorAction::SpeakClause;
                        }

                        match action {
                            crate::discourse_director::DirectorAction::ThinkMore => {
                                consecutive_think += 1;
                                for s in live_slots.iter_mut().take(2) {
                                    for (d, x) in s.iter_mut().enumerate() {
                                        if let Some(&zp) = z_pred.get(d) {
                                            *x = 0.85 * *x + 0.15 * zp;
                                        }
                                    }
                                }
                                // M109: True read-only Cortex <-> Hippocampus recall around `z_pred`.
                                let mut recalled_emb: Option<Vec<f32>> = None;
                                if let Some(engine) = engine_opt {
                                    let hits = engine.recall_semantic_readonly(&z_pred, 3, 0.15);
                                    if let Some(&(cid, _sim)) = hits.first() {
                                        let canon = engine.memory().canonical_id(cid);
                                        if let Some(emb) = engine.memory().concept_embedding(canon) {
                                            if l2_norm(emb) > 1e-6 {
                                                recalled_emb = Some(l2_normalize(emb));
                                            }
                                        }
                                        // Bounded dynamic elaboration when a novel grounded relation exists.
                                        if active_clause_specs.len() < effective_clause_cap
                                            && clause_idx + 1 >= active_clause_specs.len()
                                        {
                                            let mem = engine.memory();
                                            let subj_cid = frame_opt
                                                .as_ref()
                                                .and_then(|f| f.primary_subject.as_deref())
                                                .and_then(|s| {
                                                    mem.resolve_lexeme(&thought.preferred_lang, s)
                                                        .into_iter()
                                                        .next()
                                                        .map(|(c, _)| c)
                                                })
                                                .map(|c| mem.canonical_id(c))
                                                .unwrap_or(canon);
                                            let subj_lbl = mem
                                                .label_for(subj_cid, &thought.preferred_lang)
                                                .replace('_', " ")
                                                .trim()
                                                .to_string();
                                            if !subj_lbl.is_empty() {
                                                for r in mem.all_relations_for(subj_cid) {
                                                    if !r.is_confirmed()
                                                        || mem.canonical_id(r.subject) != subj_cid
                                                        || !matches!(
                                                            r.relation,
                                                            SemanticRelationKind::Hypernym
                                                                | SemanticRelationKind::HasProperty
                                                                | SemanticRelationKind::LocatedIn
                                                                | SemanticRelationKind::UsedFor
                                                                | SemanticRelationKind::PartOf
                                                                | SemanticRelationKind::Causes
                                                        )
                                                    {
                                                        continue;
                                                    }
                                                    let tid = mem.canonical_id(r.target);
                                                    if tid == subj_cid {
                                                        continue;
                                                    }
                                                    let tgt_lbl = mem
                                                        .label_for(tid, &thought.preferred_lang)
                                                        .replace('_', " ")
                                                        .trim()
                                                        .to_string();
                                                    if tgt_lbl.is_empty()
                                                        || is_closed_class_or_modal_span(&tgt_lbl)
                                                    {
                                                        continue;
                                                    }
                                                    let already_used = all_copy_spans
                                                        .iter()
                                                        .any(|s| s.eq_ignore_ascii_case(&tgt_lbl))
                                                        || active_clause_specs.iter().any(|cs| {
                                                            cs.copy_spans
                                                                .iter()
                                                                .any(|s| s.eq_ignore_ascii_case(&tgt_lbl))
                                                        });
                                                    if !already_used {
                                                        let c_spans = vec![subj_lbl.clone(), tgt_lbl.clone()];
                                                        let c_keys: Vec<Vec<f32>> =
                                                            c_spans.iter().map(|s| span_key(s)).collect();
                                                        let bank = bank_override
                                                            .unwrap_or(&self.construction_bank);
                                                        let entries = bank.retrieve_top_k_readonly(
                                                            act,
                                                            affect_b,
                                                            conf_b,
                                                            lang_str,
                                                            recalled_emb.as_deref(),
                                                            1,
                                                            &self.recent_construction_ids,
                                                        );
                                                        let fb = entries.first().map(|e| {
                                                            EpisodicConstructionBank::realize_grounded_fallback(
                                                                e,
                                                                &c_spans,
                                                            )
                                                        });
                                                        let anchor_vec = ctx_enc.and_then(|enc| {
                                                            let q = c_spans.join(" ");
                                                            enc.encode_sentences_with_lookup(
                                                                &[q],
                                                                lookup_fn,
                                                                &self.device,
                                                            )
                                                            .ok()
                                                            .and_then(|mut v| v.pop())
                                                            .filter(|v| l2_norm(v) > 1e-6)
                                                            .map(|v| l2_normalize(&v))
                                                        });
                                                        active_clause_specs.push(ClauseSpec {
                                                            required_spans: c_spans.clone(),
                                                            copy_spans: c_spans,
                                                            copy_keys: c_keys,
                                                            expected_polarity: None,
                                                            anchor_vec,
                                                            fallback_text: fb,
                                                            intent_id: vocoder_intent_for_move(
                                                                crate::discourse_planner::CommunicativeMove::ExplainConcept,
                                                                None,
                                                                aff.joy,
                                                                aff.pain,
                                                            ),
                                                            is_social: false,
                                                        });
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                // M124-6: Read-only deliberative mental sketch inside `ThinkMore`.
                                // Hard-blocked in latent rollouts (`false` here: real turn), cooldown-gated,
                                // OutputRouter-gated on `VisualImagination`/`SoundImagination`, and strictly
                                // quarantined (`is_imagination == true`) with compile-time `&CognitiveEngine`.
                                if let (Some(engine), Some(renderer)) =
                                    (engine_opt, self.sketch_renderer.as_mut())
                                {
                                    let slots_flat: Vec<f32> =
                                        live_slots.iter().flatten().copied().collect();
                                    let sketch_res = engine.maybe_deliberative_mental_sketch_readonly(
                                        &mut self.mental_sketchpad,
                                        thought.epoch,
                                        thought.telemetry.epistemic_dispersion,
                                        false,
                                        &z_pred,
                                        |modality| {
                                            renderer(modality, &slots_flat, &z_pred, thought.epoch)
                                        },
                                    );
                                    if let Some((
                                        modality,
                                        crate::multimodal_monitor::MentalSketchOutcome::Recalled {
                                            frame,
                                            hits,
                                            ..
                                        },
                                    )) = sketch_res
                                    {
                                        if frame.is_imagination {
                                            self.stats.think_more_sketches_accepted =
                                                self.stats.think_more_sketches_accepted.saturating_add(1);
                                            self.last_think_more_sketch =
                                                Some((modality, frame.clone()));
                                            let sketch_vec = hits
                                                .first()
                                                .and_then(|(cid, _, _)| {
                                                    engine.memory().concept_embedding(
                                                        engine.memory().canonical_id(*cid),
                                                    )
                                                })
                                                .filter(|v| l2_norm(v) > 1e-6)
                                                .map(l2_normalize)
                                                .or_else(|| {
                                                    (l2_norm(&frame.embedding) > 1e-6)
                                                        .then(|| l2_normalize(&frame.embedding))
                                                });
                                            if let Some(sv) = sketch_vec {
                                                recalled_emb = Some(match recalled_emb {
                                                    Some(prev) if prev.len() == sv.len() => {
                                                        let blended: Vec<f32> = prev
                                                            .iter()
                                                            .zip(sv.iter())
                                                            .map(|(&a, &b)| 0.5 * a + 0.5 * b)
                                                            .collect();
                                                        l2_normalize(&blended)
                                                    }
                                                    _ => sv,
                                                });
                                            }
                                        }
                                    }
                                }
                                if let Some(ref remb) = recalled_emb {
                                    for s in live_slots.iter_mut().skip(2).take(2) {
                                        for (d, x) in s.iter_mut().enumerate() {
                                            if let Some(&rv) = remb.get(d) {
                                                *x = 0.5 * *x + 0.5 * rv;
                                            }
                                        }
                                    }
                                } else {
                                    for s in live_slots.iter_mut().skip(2).take(2) {
                                        for (d, x) in s.iter_mut().enumerate() {
                                            if let Some(&zp) = z_pred.get(d) {
                                                *x = 0.85 * *x + 0.15 * zp;
                                            }
                                        }
                                    }
                                }
                                z_curr = l2_normalize(&z_pred);
                            }
                            crate::discourse_director::DirectorAction::Yield => break,
                            crate::discourse_director::DirectorAction::SpeakClause => {
                                consecutive_think = 0;
                                let spec = &active_clause_specs[clause_idx];
                                let mut clause_slots = live_slots.clone();
                                if let Some(ref av) = spec.anchor_vec {
                                    clause_slots[0] = av.clone();
                                }
                                if !emitted_clauses.is_empty() {
                                    clause_slots[1] = z_curr.clone();
                                }
                                let clause_cond = build_vocoder_cond_vec(
                                    lang_tag_to_vocoder_id(&thought.preferred_lang),
                                    spec.intent_id,
                                    aff.valence,
                                    aff.arousal_load,
                                    aff.pain,
                                    aff.joy,
                                    aff.learning_progress,
                                    aff.overload_pain,
                                    thought.telemetry.epistemic_dispersion,
                                );
                                let p_start = emitted_tids.len().saturating_sub(max_prefix_toks);
                                let pref_slice = emitted_tids[p_start..].to_vec();

                                let cfg_scales = [0.6f32, 1.0, 1.4];
                                let copy_boosts = [1.2f32, 1.8, 2.4];
                                let temps = [0.0f32, 0.12, 0.22];
                                let clause_max_blocks = 2usize;
                                let mut drafts: Vec<String> = Vec::with_capacity(3);
                                let mut draft_tids: Vec<Vec<u16>> = Vec::with_capacity(3);
                                let mut draft_hits: Vec<usize> = Vec::with_capacity(3);
                                let monitor_plan = spec
                                    .anchor_vec
                                    .as_deref()
                                    .or_else(|| clause_slots.first().map(Vec::as_slice))
                                    .or(preverbal_plan);
                                let mut early_winner: Option<(
                                    String,
                                    Vec<u16>,
                                    usize,
                                    f32,
                                    f32,
                                )> = None;

                                for k in 0..3usize {
                                    let dec_cfg = VocoderDecodeConfig {
                                        max_blocks: clause_max_blocks,
                                        min_blocks: 1,
                                        denoise_steps: 8,
                                        parallel_conf_threshold: 0.90,
                                        remask_passes: 1,
                                        remask_conf_threshold: 0.50,
                                        remask_allow_unemitted_copy: true,
                                        cfg_scale: cfg_scales[k],
                                        cfg_early_horizon_t: 0.80,
                                        cfg_low_conf_threshold: 0.65,
                                        copy_gate_boost: copy_boosts[k],
                                        temperature: temps[k],
                                        sample_seed: thought
                                            .epoch
                                            .wrapping_mul(0x9E37_79B9)
                                            ^ ((clause_idx as u64 + 1) * 1009 + k as u64 * 131),
                                        prefix_tokens: pref_slice.clone(),
                                        ..self.config.decode.clone()
                                    };
                                    // M111/M112: Use only per-session sleep-consolidated `MAD-X`
                                    // style adapters (never stale frozen M107 inpaint adapters).
                                    let session_adp = self
                                        .session_style_adapter_cache
                                        .as_mut()
                                        .and_then(|c| c.get_or_load(lang_str, &self.device));
                                    if let Ok(res) = voc.generate_blocks_with_adapter(
                                        bpe,
                                        &clause_slots,
                                        &clause_cond,
                                        &spec.copy_keys,
                                        &spec.copy_spans,
                                        &dec_cfg,
                                        session_adp,
                                        &self.device,
                                    ) {
                                        let txt = format_clause_sentence(&res.text);
                                        if res.all_finite && !txt.is_empty() {
                                            let cand_dec =
                                                self.self_monitor.select_best_clause_draft_with_lookup(
                                                    std::slice::from_ref(&txt),
                                                    &spec.required_spans,
                                                    &[],
                                                    spec.expected_polarity,
                                                    lang_str,
                                                    &emitted_clauses,
                                                    monitor_plan,
                                                    ctx_enc,
                                                    lookup_fn,
                                                    &self.device,
                                                );
                                            if let Some(w) = cand_dec.winner {
                                                let mut extra_allowed: Vec<String> =
                                                    emitted_clauses.clone();
                                                extra_allowed.push(raw_user_text.to_string());
                                                let gib =
                                                    LeveltSelfMonitor::unknown_gibberish_words(
                                                        &w.text,
                                                        lang_str,
                                                        &spec.copy_spans,
                                                        &extra_allowed,
                                                        self.surface_lexicon.as_ref(),
                                                        engine_opt.map(CognitiveEngine::memory),
                                                    );
                                                let social_ok = if spec.is_social {
                                                    verify_social_draft_language_agnostic(
                                                        &w.text,
                                                        w.round_trip_cosine,
                                                        &thought.preferred_lang,
                                                        engine_opt.and_then(|e| e.wernicke()),
                                                        ctx_enc,
                                                        &self.device,
                                                    )
                                                } else {
                                                    true
                                                };
                                                if !gib.is_empty() {
                                                    *self
                                                        .rejection_reasons
                                                        .entry("gibberish_token".to_string())
                                                        .or_insert(0) += 1;
                                                } else if social_ok {
                                                    self.stats.winner_k_counts[k] = self
                                                        .stats
                                                        .winner_k_counts[k]
                                                        .saturating_add(1);
                                                    early_winner = Some((
                                                        w.text,
                                                        res.token_ids,
                                                        res.copy_hits,
                                                        w.round_trip_cosine,
                                                        w.plane3_fidelity,
                                                    ));
                                                    break;
                                                } else {
                                                    *self
                                                        .rejection_reasons
                                                        .entry("social_cue_miss".to_string())
                                                        .or_insert(0) += 1;
                                                }
                                            } else {
                                                let reason = cand_dec
                                                    .scores
                                                    .first()
                                                    .and_then(|s| s.rejected_reason)
                                                    .unwrap_or("monitor_rejected");
                                                *self
                                                    .rejection_reasons
                                                    .entry(reason.to_string())
                                                    .or_insert(0) += 1;
                                            }
                                            drafts.push(txt);
                                            draft_tids.push(res.token_ids);
                                            draft_hits.push(res.copy_hits);
                                        } else {
                                            *self
                                                .rejection_reasons
                                                .entry("empty_or_nonfinite".to_string())
                                                .or_insert(0) += 1;
                                        }
                                    } else {
                                        *self
                                            .rejection_reasons
                                            .entry("vocoder_error".to_string())
                                            .or_insert(0) += 1;
                                    }
                                }

                                let (win_text, win_tids, win_hits, win_cos, win_fid, was_free) =
                                    if let Some((wt, wtids, whits, wcos, wfid)) = early_winner {
                                        (wt, wtids, whits, wcos, wfid, true)
                                    } else {
                                        self.stats.fallback_clauses =
                                            self.stats.fallback_clauses.saturating_add(1);
                                        let _ = (&drafts, &draft_tids, &draft_hits);
                                        let fb = spec
                                            .fallback_text
                                            .clone()
                                            .map(|t| format_clause_sentence(&t))
                                            .unwrap_or_default();
                                        if fb.is_empty() {
                                            clause_idx += 1;
                                            continue;
                                        }
                                        let fid = LeveltSelfMonitor::plane3_fidelity(
                                            &fb,
                                            &spec.required_spans,
                                        );
                                        let fb_ids = bpe.encode(&fb);
                                        (fb, fb_ids, spec.copy_spans.len(), 0.55, fid, false)
                                    };

                                if was_free {
                                    free_clause_count += 1;
                                }
                                total_copy_hits += win_hits;
                                cos_sum += win_cos;
                                fid_sum += win_fid;
                                for sp in &spec.copy_spans {
                                    if !all_copy_spans.contains(sp) {
                                        all_copy_spans.push(sp.clone());
                                    }
                                }
                                emitted_tids.extend(
                                    win_tids
                                        .into_iter()
                                        .filter(|&t| t != neuroaxis_grounding::BPE_PAD_ID),
                                );
                                // Quarantined inner-speech re-ingestion (`R-272`): encode emitted
                                // clause and blend into fast slots `0..8` to steer `thought_{k+1}`.
                                if let Some(enc) = ctx_enc {
                                    if let Ok(mut vs) = enc.encode_sentences_with_lookup(
                                        std::slice::from_ref(&win_text),
                                        lookup_fn,
                                        &self.device,
                                    ) {
                                        if let Some(ze) = vs.pop().filter(|v| l2_norm(v) > 1e-6) {
                                            let zen = l2_normalize(&ze);
                                            advance_clause_slots_quarantined(
                                                &mut live_slots,
                                                &zen,
                                                engine_opt.map(CognitiveEngine::model),
                                                &self.device,
                                            );
                                            z_curr = zen;
                                        }
                                    }
                                }
                                emitted_clauses.push(win_text);
                                clause_idx += 1;
                            }
                        }
                    }

                    if !emitted_clauses.is_empty() {
                        let total_clauses = emitted_clauses.len();
                        let all_free_neural = total_clauses > 0 && free_clause_count == total_clauses;
                        let n = total_clauses as f32;
                        let mean_cos = cos_sum / n;
                        let mean_fid = fid_sum / n;
                        let full_text = emitted_clauses.join(" ");
                        self.last_clauses = emitted_clauses;
                        self.last_turn_free_clauses = free_clause_count;
                        self.last_turn_total_clauses = total_clauses;
                        self.stats.free_clause_count = self
                            .stats
                            .free_clause_count
                            .saturating_add(free_clause_count as u64);
                        self.stats.total_clause_count = self
                            .stats
                            .total_clause_count
                            .saturating_add(total_clauses as u64);
                        self.stats.native_emissions = self.stats.native_emissions.saturating_add(1);
                        let win_mode = if all_free_neural {
                            ReplyGenerationMode::FreeNeural
                        } else if free_clause_count > 0 {
                            ReplyGenerationMode::MixedFreeAndFallback
                        } else {
                            ReplyGenerationMode::TemplateFallback
                        };
                        self.record_generation_mode(win_mode);
                        self.stats.total_copy_hits = self
                            .stats
                            .total_copy_hits
                            .saturating_add(total_copy_hits as u64);
                        if !all_copy_spans.is_empty() && mean_fid >= 1.0 {
                            self.record_verified_reply(VerifiedReplyMeta {
                                epoch: thought.epoch,
                                raw_user_text: raw_user_text.to_string(),
                                rendered_reply: full_text.clone(),
                                copy_spans: all_copy_spans,
                                act,
                                affect: affect_b,
                                confidence: conf_b,
                                lang: lang_str.to_string(),
                                round_trip_cosine: mean_cos,
                                plane3_fidelity: mean_fid,
                            });
                        }
                        let out = TalkerOutput {
                            epoch: thought.epoch,
                            language: thought.preferred_lang.clone(),
                            text: full_text,
                            source: TalkerSource::NativeVocoder,
                            latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
                            fallback_reason: None,
                        };
                        return self.record_output(out);
                    }
                }
            }
        }

        // Unseeded L3 languages (`M106`) or non-engine calls retain DirectAnchor / ConstructionBank.
        if let Some(ref frame) = frame_opt {
            if frame.is_specialized_move() {
                if let Some(text) = realize_event_pragmatic_frame(frame) {
                    if !LeveltSelfMonitor::is_degenerate(&text) {
                        self.stats.native_emissions = self.stats.native_emissions.saturating_add(1);
                        self.record_generation_mode(ReplyGenerationMode::DirectAnchor);
                        if !frame.copy_spans.is_empty() {
                            self.record_verified_reply(VerifiedReplyMeta {
                                epoch: thought.epoch,
                                raw_user_text: raw_user_text.to_string(),
                                rendered_reply: text.clone(),
                                copy_spans: frame.copy_spans.clone(),
                                act,
                                affect: affect_b,
                                confidence: conf_b,
                                lang: lang_str.to_string(),
                                round_trip_cosine: 0.90,
                                plane3_fidelity: 1.0,
                            });
                        }
                        let out = TalkerOutput {
                            epoch: thought.epoch,
                            language: thought.preferred_lang.clone(),
                            text,
                            source: TalkerSource::NativeVocoder,
                            latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
                            fallback_reason: None,
                        };
                        return self.record_output(out);
                    }
                }
            }
        }

        // M103: Multi-proposition chained `B=16` block planning & per-clause Levelt monitoring.
        // Falls through cleanly to the single-block M102 path when fewer than 2 distinct grounded
        // propositions exist or when `max_discourse_blocks < 2`.
        if self.config.max_discourse_blocks >= 2 {
            if let Some(engine) = engine_opt {
                let plan = crate::discourse_planner::plan_preverbal_propositions(
                    engine,
                    thought,
                    act,
                    raw_user_text,
                    self.config.max_discourse_blocks,
                );
                if plan.propositions.len() >= 2 {
                    let bank = bank_override.unwrap_or(&self.construction_bank);
                    let lang_tag = &thought.preferred_lang;
                    let lookup_fn = |w: &str| -> Option<&[f32]> {
                        engine
                            .memory()
                            .resolve_lexeme(lang_tag, w)
                            .first()
                            .and_then(|&(c, _)| {
                                engine
                                    .memory()
                                    .concept_embedding(engine.memory().canonical_id(c))
                            })
                    };
                    let mut prefix_token_ids: Vec<u16> = Vec::new();
                    let max_prefix = 256usize.saturating_sub(voc.block_size());
                    let mut clauses_out: Vec<String> = Vec::with_capacity(plan.propositions.len());
                    let mut all_copy_spans: Vec<String> = Vec::new();
                    let mut total_copy_hits = 0usize;
                    let mut cos_sum = 0.0f32;
                    let mut fid_sum = 0.0f32;
                    let mut any_inpainted_clause = false;
                    let mut recent_clause_ids = self.recent_construction_ids.clone();

                    for (c_idx, prop) in plan.propositions.iter().enumerate() {
                        let entries = bank.retrieve_for_clause_role_readonly(
                            act,
                            prop.role,
                            prop.relation,
                            affect_b,
                            conf_b,
                            lang_str,
                            prop.copy_keys.get(1).map(Vec::as_slice),
                            2,
                            &recent_clause_ids,
                        );
                        if entries.is_empty() {
                            continue;
                        }
                        let mut clause_drafts: Vec<(String, Vec<u16>, usize)> = Vec::new();
                        let mut draft_texts: Vec<String> = Vec::new();
                        let mut draft_was_inpainted: Vec<bool> = Vec::new();
                        let mut chosen_entry = &entries[0];
                        for (k, entry) in entries.iter().take(2).enumerate() {
                            let (tpl_ids, hole_mask) =
                                EpisodicConstructionBank::compile_to_canvas(
                                    entry,
                                    bpe,
                                    voc.block_size().max(16),
                                    prop.copy_spans.len(),
                                );
                            let used_inpaint = hole_mask.iter().any(|&h| h);
                            let candidate_text_and_ids = if used_inpaint {
                                let seed = thought
                                    .epoch
                                    .wrapping_mul(0x9E37_79B9)
                                    ^ ((c_idx as u64 + 1) * 131 + k as u64 + 1);
                                voc.inpaint_canvas_with_adapter(
                                    bpe,
                                    &prefix_token_ids,
                                    &tpl_ids,
                                    &hole_mask,
                                    slots,
                                    &cond,
                                    &prop.copy_keys,
                                    &prop.copy_spans,
                                    4,
                                    0.35 * (k as f32),
                                    seed,
                                    adp_ref,
                                    &self.device,
                                )
                                .ok()
                                .filter(|r| r.all_finite)
                                .map(|r| {
                                    (
                                        clean_rendered_whitespace(&r.text),
                                        r.token_ids,
                                        r.copy_hits,
                                    )
                                })
                            } else {
                                Some((
                                    clean_rendered_whitespace(
                                        &EpisodicConstructionBank::realize_grounded_fallback(
                                            entry,
                                            &prop.copy_spans,
                                        ),
                                    ),
                                    tpl_ids,
                                    prop.copy_spans.len(),
                                ))
                            };
                            if let Some((txt, tids, chits)) = candidate_text_and_ids {
                                if !txt.is_empty() {
                                    draft_texts.push(txt.clone());
                                    draft_was_inpainted.push(used_inpaint);
                                    clause_drafts.push((txt, tids, chits));
                                }
                            }
                        }

                        // Determine required Plane-3 spans for this clause based on skeleton slots.
                        let req_spans: &[String] = if chosen_entry.template.contains("{SLOT_0}") {
                            &prop.copy_spans
                        } else if prop.copy_spans.len() > 1 {
                            &prop.copy_spans[1..]
                        } else {
                            &prop.copy_spans
                        };
                        let encoded_clause_plan: Option<Vec<f32>> = ctx_enc.and_then(|enc| {
                            let query = prop.copy_spans.join(" ");
                            enc.encode_sentences_with_lookup(&[query], lookup_fn, &self.device)
                                .ok()
                                .and_then(|mut v| v.pop())
                                .filter(|v| l2_norm(v) > 1e-6)
                                .map(|v| l2_normalize(&v))
                        });
                        let monitor_plan = encoded_clause_plan
                            .as_deref()
                            .or_else(|| slots.first().map(Vec::as_slice))
                            .or(preverbal_plan);

                        let decision = self.self_monitor.select_best_draft_with_lookup(
                            &draft_texts,
                            req_spans,
                            &[],
                            monitor_plan,
                            ctx_enc,
                            lookup_fn,
                            &self.device,
                        );
                        let (mut win_text, win_tids, win_hits, win_cos, win_fid) = match decision
                            .winner
                        {
                            Some(w)
                                if w.plane3_fidelity >= 1.0
                                    && !LeveltSelfMonitor::is_degenerate(&w.text) =>
                            {
                                let (t, tids, hits) = clause_drafts
                                    .get(w.index)
                                    .cloned()
                                    .unwrap_or_else(|| (w.text.clone(), Vec::new(), 0));
                                if draft_was_inpainted.get(w.index).copied().unwrap_or(false) {
                                    any_inpainted_clause = true;
                                }
                                chosen_entry = entries.get(w.index).unwrap_or(&entries[0]);
                                (t, tids, hits, w.round_trip_cosine, w.plane3_fidelity)
                            }
                            _ => {
                                let fb = clean_rendered_whitespace(
                                    &EpisodicConstructionBank::realize_grounded_fallback(
                                        &entries[0],
                                        &prop.copy_spans,
                                    ),
                                );
                                let fid = LeveltSelfMonitor::plane3_fidelity(&fb, req_spans);
                                let fb_ids = bpe.encode(&fb);
                                (fb, fb_ids, prop.copy_spans.len(), 0.55, fid)
                            }
                        };

                        // Capitalize leading letter and ensure terminal punctuation so joining clauses
                        // never triggers `has_broken_infill` interior-period-before-lowercase check.
                        if let Some(first_alpha) = win_text.chars().position(|c| c.is_alphabetic()) {
                            let chars = win_text.chars().collect::<Vec<_>>();
                            let up = chars[first_alpha].to_uppercase().to_string();
                            let prefix: String = chars[..first_alpha].iter().collect();
                            let suffix: String = chars[first_alpha + 1..].iter().collect();
                            win_text = format!("{prefix}{up}{suffix}");
                        }
                        win_text = win_text.trim().to_string();
                        if !win_text.ends_with(['.', '!', '?']) {
                            win_text.push('.');
                        }

                        total_copy_hits += win_hits;
                        cos_sum += win_cos;
                        fid_sum += win_fid;
                        recent_clause_ids.push(chosen_entry.id.clone());
                        if recent_clause_ids.len() > 8 {
                            recent_clause_ids.remove(0);
                        }
                        for sp in &prop.copy_spans {
                            if !all_copy_spans.contains(sp) {
                                all_copy_spans.push(sp.clone());
                            }
                        }
                        for tid in win_tids {
                            if tid != neuroaxis_grounding::BPE_PAD_ID {
                                prefix_token_ids.push(tid);
                            }
                        }
                        if prefix_token_ids.len() > max_prefix {
                            let excess = prefix_token_ids.len() - max_prefix;
                            prefix_token_ids.drain(..excess);
                        }
                        clauses_out.push(win_text);
                    }

                    if !clauses_out.is_empty() {
                        self.recent_construction_ids = recent_clause_ids;
                        let n = clauses_out.len() as f32;
                        let mean_cos = cos_sum / n;
                        let mean_fid = fid_sum / n;
                        let full_text = clauses_out.join(" ");
                        self.stats.native_emissions = self.stats.native_emissions.saturating_add(1);
                        self.record_generation_mode(if any_inpainted_clause {
                            ReplyGenerationMode::MaskedInpaint
                        } else {
                            ReplyGenerationMode::TemplateFallback
                        });
                        self.stats.total_copy_hits = self
                            .stats
                            .total_copy_hits
                            .saturating_add(total_copy_hits as u64);
                        if !all_copy_spans.is_empty() && mean_fid >= 1.0 {
                            self.record_verified_reply(VerifiedReplyMeta {
                                epoch: thought.epoch,
                                raw_user_text: raw_user_text.to_string(),
                                rendered_reply: full_text.clone(),
                                copy_spans: all_copy_spans,
                                act,
                                affect: affect_b,
                                confidence: conf_b,
                                lang: lang_str.to_string(),
                                round_trip_cosine: mean_cos,
                                plane3_fidelity: mean_fid,
                            });
                        }
                        let out = TalkerOutput {
                            epoch: thought.epoch,
                            language: thought.preferred_lang.clone(),
                            text: full_text,
                            source: TalkerSource::NativeVocoder,
                            latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
                            fallback_reason: None,
                        };
                        return self.record_output(out);
                    }
                }
            }
        }

        // Retrieve top-3 grounded construction skeletons & compile masked canvases (`M99`/`M100`).
        let entries = if !copy_spans.is_empty() {
            let bank = bank_override.unwrap_or(&self.construction_bank);
            let out = bank.retrieve_top_k_readonly(
                act,
                affect_b,
                conf_b,
                lang_str,
                slots.first().map(Vec::as_slice),
                3,
                &self.recent_construction_ids,
            );
            if let Some(first) = out.first() {
                self.recent_construction_ids.push(first.id.clone());
                if self.recent_construction_ids.len() > 8 {
                    self.recent_construction_ids.remove(0);
                }
            }
            out
        } else {
            Vec::new()
        };

        if !entries.is_empty() {
            // Focus `Plane-3` inpainting on the top 2 grounded spans (`{SLOT_0}`, `{SLOT_1}`) while
            // keeping all 16 multi-turn + Core v3 `slots` intact (`M99`/`M100`).
            let focused_n = copy_spans.len().min(2);
            let focused_spans = &copy_spans[..focused_n];
            let focused_keys = &copy_keys[..copy_keys.len().min(focused_n)];
            let lang_tag = &thought.preferred_lang;
            let lookup_fn = |w: &str| -> Option<&[f32]> {
                engine_opt.and_then(|eng| {
                    eng.memory()
                        .resolve_lexeme(lang_tag, w)
                        .first()
                        .and_then(|&(c, _)| {
                            eng.memory().concept_embedding(eng.memory().canonical_id(c))
                        })
                })
            };
            let encoded_span_plan: Option<Vec<f32>> = ctx_enc.and_then(|enc| {
                let query = focused_spans.join(" ");
                enc.encode_sentences_with_lookup(&[query], lookup_fn, &self.device)
                    .ok()
                    .and_then(|mut v| v.pop())
                    .filter(|v| l2_norm(v) > 1e-6)
                    .map(|v| l2_normalize(&v))
            });
            let monitor_plan = encoded_span_plan
                .as_deref()
                .or_else(|| slots.first().map(Vec::as_slice))
                .or(preverbal_plan);

            let mut drafts = Vec::with_capacity(entries.len());
            let mut draft_was_inpainted = Vec::with_capacity(entries.len());
            let mut total_copy_hits = 0usize;
            for (k, entry) in entries.iter().take(3).enumerate() {
                let (tpl_ids, hole_mask) = EpisodicConstructionBank::compile_to_canvas(
                    entry,
                    bpe,
                    voc.block_size().max(16),
                    focused_spans.len(),
                );
                if hole_mask.iter().any(|&h| h) {
                    let seed = thought.epoch.wrapping_mul(0x9E37_79B9) ^ (k as u64 + 1);
                    if let Ok(res) = voc.inpaint_canvas_with_adapter(
                        bpe,
                        &[],
                        &tpl_ids,
                        &hole_mask,
                        slots,
                        &cond,
                        focused_keys,
                        focused_spans,
                        6,
                        0.45 * (k as f32),
                        seed,
                        adp_ref,
                        &self.device,
                    ) {
                        let cleaned = clean_rendered_whitespace(&res.text);
                        if res.all_finite && !cleaned.is_empty() {
                            total_copy_hits += res.copy_hits;
                            drafts.push(cleaned);
                            draft_was_inpainted.push(true);
                        }
                    }
                } else {
                    drafts.push(clean_rendered_whitespace(
                        &EpisodicConstructionBank::realize_grounded_fallback(entry, focused_spans),
                    ));
                    draft_was_inpainted.push(false);
                }
            }
            let decision = self.self_monitor.select_best_draft_with_lookup(
                &drafts,
                focused_spans,
                &[],
                monitor_plan,
                ctx_enc,
                lookup_fn,
                &self.device,
            );
            let (chosen, win_cos, win_fid, win_mode) = match decision.winner {
                Some(w) => {
                    let mode = if draft_was_inpainted.get(w.index).copied().unwrap_or(false) {
                        ReplyGenerationMode::MaskedInpaint
                    } else {
                        ReplyGenerationMode::TemplateFallback
                    };
                    (Some(w.text), w.round_trip_cosine, w.plane3_fidelity, mode)
                }
                None => {
                    let fb = entries
                        .first()
                        .map(|e| EpisodicConstructionBank::realize_grounded_fallback(e, focused_spans));
                    let fid = fb
                        .as_deref()
                        .map(|t| LeveltSelfMonitor::plane3_fidelity(t, focused_spans))
                        .unwrap_or(0.0);
                    (fb, 0.5, fid, ReplyGenerationMode::TemplateFallback)
                }
            };
            if let Some(text) = chosen {
                self.stats.native_emissions = self.stats.native_emissions.saturating_add(1);
                self.record_generation_mode(win_mode);
                self.stats.total_copy_hits = self
                    .stats
                    .total_copy_hits
                    .saturating_add(total_copy_hits as u64);
                if !focused_spans.is_empty() && win_fid >= 1.0 {
                    self.record_verified_reply(VerifiedReplyMeta {
                        epoch: thought.epoch,
                        raw_user_text: raw_user_text.to_string(),
                        rendered_reply: text.clone(),
                        copy_spans: focused_spans.to_vec(),
                        act,
                        affect: affect_b,
                        confidence: conf_b,
                        lang: lang_str.to_string(),
                        round_trip_cosine: win_cos,
                        plane3_fidelity: win_fid,
                    });
                }
                let out = TalkerOutput {
                    epoch: thought.epoch,
                    language: thought.preferred_lang.clone(),
                    text,
                    source: TalkerSource::NativeVocoder,
                    latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
                    fallback_reason: None,
                };
                return self.record_output(out);
            }
        }

        match voc.generate_blocks_with_adapter(
            bpe,
            slots,
            &cond,
            copy_keys,
            copy_spans,
            &self.config.decode,
            adp_ref,
            &self.device,
        ) {
            Ok(res)
                if res.all_finite
                    && !res.text.trim().is_empty()
                    && res.mean_confidence >= self.config.min_confidence
                    && !LeveltSelfMonitor::is_degenerate(&res.text) =>
            {
                self.stats.native_emissions = self.stats.native_emissions.saturating_add(1);
                self.record_generation_mode(ReplyGenerationMode::FreeNeural);
                self.stats.total_copy_hits = self
                    .stats
                    .total_copy_hits
                    .saturating_add(res.copy_hits as u64);
                let out = TalkerOutput {
                    epoch: thought.epoch,
                    language: thought.preferred_lang.clone(),
                    text: res.text.trim().to_string(),
                    source: TalkerSource::NativeVocoder,
                    latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
                    fallback_reason: None,
                };
                self.record_output(out)
            }
            Ok(res) => self.emit_broca_failover(
                thought,
                format!(
                    "low_confidence_or_degenerate(conf={:.3}, finite={})",
                    res.mean_confidence, res.all_finite
                ),
                t0,
            ),
            Err(e) => self.emit_broca_failover(thought, format!("vocoder_error:{e}"), t0),
        }
    }
}

impl OutputPipeline for TextVocoderPipeline {
    type Output = TalkerOutput;

    fn name(&self) -> &'static str {
        "text_vocoder"
    }

    fn process_thought(&mut self, thought: &ThoughtState) -> Option<Self::Output> {
        let mut slots = Vec::new();
        if !thought.context_state.is_empty() && l2_norm(&thought.context_state) > 1e-6 {
            slots.push(l2_normalize(&thought.context_state));
        }
        self.synthesize_for_thought_with_context(
            thought,
            None,
            &thought.telemetry.input_summary,
            None,
            None,
            None,
            None,
            &slots,
            &[],
            &[],
        )
    }
}

impl RoutedDecoder for TextVocoderPipeline {
    fn decoder_id(&self) -> &DecoderId {
        &self.config.decoder_id
    }

    fn channel_kind(&self) -> DecoderChannelKind {
        DecoderChannelKind::TextVocoder
    }

    fn on_routed(&mut self, packet: &RoutedOutputPacket, engine: &CognitiveEngine) {
        if is_idle_or_sleep(&packet.thought) {
            self.stats.silent_skips = self.stats.silent_skips.saturating_add(1);
            return;
        }
        let _ = self.synthesize_thought_with_engine(&packet.thought, engine);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{EpochTelemetry, RuntimeMemoryStats};

    fn make_thought(epoch: u64, is_idle: bool, is_sleep: bool, broca: &str) -> ThoughtState {
        let mut actions = Vec::new();
        if is_sleep {
            actions.push(CognitiveAction::ConsolidateSleep {
                replayed_episodes: 4,
                synapses_strengthened: 0,
                synapses_pruned: 0,
                mean_degree: 0.0,
            });
        }
        ThoughtState {
            epoch,
            elapsed_ms: epoch * 10,
            step_latency_ms: 2.0,
            preferred_lang: LanguageTag::en(),
            is_idle,
            idle_streak: if is_idle { 5 } else { 0 },
            sleep_cycles: 0,
            telemetry: EpochTelemetry {
                epoch,
                input_summary: broca.to_string(),
                active_concepts: Vec::new(),
                recalled_associations: Vec::new(),
                workspace_energy: 0.1,
                slot_energies: Vec::new(),
                prediction_surprise: 0.05,
                active_specialists: Vec::new(),
                active_dynamic_specialists: Vec::new(),
                policy_probs: [
                    (neuroaxis_core::PolicyActionKind::InternalRuminate, 0.1),
                    (neuroaxis_core::PolicyActionKind::FocusAssociation, 0.1),
                    (neuroaxis_core::PolicyActionKind::StoreEpisode, 0.1),
                    (neuroaxis_core::PolicyActionKind::EmitConceptualResponse, 0.7),
                ],
                free_energy: 0.1,
                epistemic_dispersion: 0.1,
                elapsed_dt_secs: 0.1,
                subjective_time_density: 1.0,
                timestamp_unix_secs: 0,
                router_gates: Vec::new(),
                is_inner_voice: false,
                is_imagination: false,
                affect: neuroaxis_core::AffectSnapshot::default(),
                thought_ir: None,
                actions,
            },
            context_state: vec![0.1; 64],
            memory_stats: RuntimeMemoryStats::default(),
        }
    }

    #[test]
    fn text_vocoder_pipeline_enforces_idle_sleep_silence_and_broca_failover() {
        let dev = Device::flex();
        let mut pipe = TextVocoderPipeline::disconnected(TextVocoderPipelineConfig::default(), dev.clone());

        // Idle & Sleep must emit ZERO outputs.
        let idle = make_thought(1, true, false, "idle draft");
        assert!(pipe.process_thought(&idle).is_none());
        let sleep = make_thought(2, false, true, "sleep draft");
        assert!(pipe.process_thought(&sleep).is_none());
        assert_eq!(pipe.stats().silent_skips, 2);
        assert_eq!(pipe.stats().native_emissions, 0);

        // Active tick with unloaded vocoder must fail over cleanly to Broca v2.
        let active = make_thought(3, false, false, "Broca fallback answer.");
        let out = pipe.process_thought(&active).expect("broca failover output");
        assert_eq!(out.source, TalkerSource::BrocaFallback);
        assert_eq!(out.text, "Broca fallback answer.");
        assert_eq!(pipe.stats().failover_count, 1);

        // Loaded tiny vocoder with forced high min_confidence also fails over cleanly.
        let cfg = TextVocoderConfig::tiny_for_test();
        let voc = TextVocoder::new(&cfg, &dev);
        let bpe = ByteBpeTokenizer::byte_only();
        let mut p2 = TextVocoderPipeline::new(
            TextVocoderPipelineConfig {
                min_confidence: 0.9999,
                decode: VocoderDecodeConfig {
                    max_blocks: 1,
                    denoise_steps: 2,
                    ..Default::default()
                },
                ..Default::default()
            },
            voc,
            bpe,
            dev,
        );
        let fb = p2.process_thought(&active).expect("low-conf failover");
        assert_eq!(fb.source, TalkerSource::BrocaFallback);
        assert_eq!(p2.stats().failover_count, 1);
    }

    #[test]
    fn m101_closed_class_filter_and_deixis_clarification_anchoring() {
        for bad in ["can", "quem", "is", "what", "who", "oque", "wer", "kann"] {
            assert!(
                is_closed_class_or_modal_span(bad),
                "expected closed-class for {bad:?}"
            );
        }
        for good in ["lynx", "feline", "lince", "pinguim", "gato-bravo", "canino"] {
            assert!(
                !is_closed_class_or_modal_span(good),
                "expected content span for {good:?}"
            );
        }

        let mut thought = make_thought(1, false, false, "");
        thought.preferred_lang = LanguageTag::pt();
        let pt_deixis = resolve_deixis_query_anchor("pt", "Quem sou eu nesta conversa?", &thought, None)
            .expect("PT 1st-person deixis anchor");
        assert!(pt_deixis.contains("user_speaker") && pt_deixis.contains("interlocutor"));

        let en_deixis = resolve_deixis_query_anchor("en", "Who am I in this chat?", &thought, None)
            .expect("EN 1st-person deixis anchor");
        assert!(en_deixis.contains("user_speaker") && en_deixis.contains("speaker"));

        let pt_self = resolve_deixis_query_anchor("pt", "Quem é você?", &thought, None)
            .expect("PT 2nd-person deixis anchor");
        assert!(pt_self.contains("NeuroAxis"));
    }

    #[test]
    fn m101_human_direct_hypernym_beats_dictionary_homograph() {
        use neuroaxis_core::{SemanticCategory, deterministic_unit_vec, stable_hash};
        use neuroaxis_memory::AssociativeMemory;
        let dim = 64;
        let device = Device::flex();
        let cfg = crate::model::WorkspaceConfig {
            dim,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&cfg, &device);
        let mut mem = AssociativeMemory::new(dim);
        let en = LanguageTag::en();
        let mk = |m: &mut AssociativeMemory, word: &str, pos: PartOfSpeech| {
            let emb = deterministic_unit_vec(stable_hash(word.as_bytes()), dim);
            let id = m
                .insert_concept(SemanticCategory::PhysicalObject, pos, None, emb, None, 1)
                .expect("insert");
            m.bind_lexeme_hebbian(word, en.clone(), id, 1.0);
            m.set_canonical_label(id, en.clone(), word);
            id
        };
        let can_id = mk(&mut mem, "can", PartOfSpeech::Verb);
        let lynx_id = mk(&mut mem, "lynx", PartOfSpeech::Noun);
        let browser_id = mk(&mut mem, "browser", PartOfSpeech::Noun);
        let feline_id = mk(&mut mem, "feline", PartOfSpeech::Noun);
        mem.learn_relation_with_source_status(
            lynx_id,
            SemanticRelationKind::Hypernym,
            browser_id,
            0.99,
            1,
            RelationSource::Dictionary,
        );
        mem.learn_relation_with_source_status(
            lynx_id,
            SemanticRelationKind::Hypernym,
            feline_id,
            0.90,
            1,
            RelationSource::HumanDirect,
        );
        let engine = CognitiveEngine::new(model, mem, cfg, device);
        let mut thought = make_thought(1, false, false, "");
        thought.telemetry.active_concepts = vec![
            (can_id, "can".to_string(), 0.99),
            (lynx_id, "lynx".to_string(), 0.85),
        ];
        let (_slots, _keys, copy_spans) =
            build_live_vocoder_inputs(&engine, &thought, engine.workspace_summary());
        assert_eq!(copy_spans.first().map(String::as_str), Some("lynx"));
        assert_eq!(copy_spans.get(1).map(String::as_str), Some("feline"));
    }

    #[test]
    fn compare_entities_populates_shared_and_contrasting_features() {
        use neuroaxis_core::{SemanticCategory, deterministic_unit_vec, stable_hash};
        use neuroaxis_memory::AssociativeMemory;
        let device = Device::flex();
        let dim = 64usize;
        let ws_cfg = crate::model::WorkspaceConfig {
            dim,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&ws_cfg, &device);
        let mut mem = AssociativeMemory::new(dim);
        let en = LanguageTag::new("en");
        let mk = |m: &mut AssociativeMemory, word: &str, pos: PartOfSpeech| {
            let emb = deterministic_unit_vec(stable_hash(word.as_bytes()), dim);
            let id = m
                .insert_concept(SemanticCategory::PhysicalObject, pos, None, emb, None, 1)
                .expect("insert");
            m.bind_lexeme_hebbian(word, en.clone(), id, 1.0);
            m.set_canonical_label(id, en.clone(), word);
            id
        };
        let obs = mk(&mut mem, "obsidian", PartOfSpeech::Noun);
        let pum = mk(&mut mem, "pumice", PartOfSpeech::Noun);
        let ign = mk(&mut mem, "igneous", PartOfSpeech::Noun);
        let gls = mk(&mut mem, "glassy", PartOfSpeech::Adjective);
        let por = mk(&mut mem, "porous", PartOfSpeech::Adjective);
        mem.learn_relation_with_source_status(
            obs,
            SemanticRelationKind::Hypernym,
            ign,
            0.95,
            1,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source_status(
            pum,
            SemanticRelationKind::Hypernym,
            ign,
            0.95,
            1,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source_status(
            obs,
            SemanticRelationKind::HasProperty,
            gls,
            0.90,
            1,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source_status(
            pum,
            SemanticRelationKind::HasProperty,
            por,
            0.90,
            1,
            RelationSource::HumanDirect,
        );
        let mut engine = CognitiveEngine::new(model, mem, ws_cfg, device);
        let _ = engine.step_with_source(
            neuroaxis_core::SensoryInput::Utterance {
                lang: en.clone(),
                text: "Compare obsidian and pumice.".to_string(),
            },
            RelationSource::HumanDirect,
        );
        let thought = make_thought(engine.epoch(), false, false, "");
        let frame = crate::discourse_planner::plan_event_pragmatic_frame(
            &engine,
            &thought,
            DialogueAct::Query,
            "Compare obsidian and pumice.",
            3,
        );
        assert_eq!(
            frame.move_kind,
            crate::discourse_planner::CommunicativeMove::CompareEntities
        );
        assert!(
            frame.shared_features.iter().any(|s| s == "igneous"),
            "expected shared feature 'igneous', got {:?}",
            frame.shared_features
        );
        assert!(
            frame.contrasting_features.iter().any(|s| s.contains("glassy")),
            "expected contrasting feature containing 'glassy', got {:?}",
            frame.contrasting_features
        );
        assert!(
            frame.contrasting_features.iter().any(|s| s.contains("porous")),
            "expected contrasting feature containing 'porous', got {:?}",
            frame.contrasting_features
        );
    }

    #[test]
    fn m112_halting_prefs_and_reload_generation_wire_live() {
        use neuroaxis_memory::AssociativeMemory;
        let device = Device::flex();
        let dim = 64usize;
        let ws_cfg = crate::model::WorkspaceConfig {
            dim,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&ws_cfg, &device);
        let mem = AssociativeMemory::new(dim);
        let mut engine = CognitiveEngine::new(model, mem, ws_cfg, device.clone());
        let reload_gen = Arc::new(AtomicU64::new(0));
        let mut pipe = TextVocoderPipeline::disconnected(
            TextVocoderPipelineConfig::default(),
            device,
        )
        .with_style_reload_generation(Arc::clone(&reload_gen));

        // Simulate "be brief" directive consolidated into halting_prefs.
        engine
            .style_recast_state_mut()
            .record_halting_feedback("en", crate::style_consolidation::HaltingStyleMode::Concise, 1);
        engine.style_recast_state_mut().consolidate_halting_in_sleep();
        let brief_cap = engine.halting_prefs().effective_max_clauses("en", 3);
        let thought = make_thought(2, false, false, "ok");
        let _ = pipe.synthesize_thought_with_engine(&thought, &engine);
        assert_eq!(pipe.halting_prefs().effective_max_clauses("en", 3), brief_cap);
        assert!(brief_cap <= 2);

        // Simulate "explain in detail" directive -> cap increases immediately on next turn.
        engine
            .style_recast_state_mut()
            .record_halting_feedback("en", crate::style_consolidation::HaltingStyleMode::Detailed, 2);
        engine.style_recast_state_mut().consolidate_halting_in_sleep();
        let detailed_cap = engine.halting_prefs().effective_max_clauses("en", 3);
        let _ = pipe.synthesize_thought_with_engine(&thought, &engine);
        assert_eq!(pipe.halting_prefs().effective_max_clauses("en", 3), detailed_cap);
        assert!(detailed_cap >= brief_cap);

        // Verify generation bump is tracked cleanly without panicking.
        reload_gen.fetch_add(1, Ordering::Release);
        let _ = pipe.synthesize_thought_with_engine(&thought, &engine);
        assert_eq!(pipe.last_seen_style_generation, 1);

        // Honest MixedFreeAndFallback stats accounting check.
        assert_eq!(
            ReplyGenerationMode::MixedFreeAndFallback.as_str(),
            "mixed_free_and_fallback"
        );
        pipe.record_generation_mode(ReplyGenerationMode::MixedFreeAndFallback);
        assert_eq!(pipe.stats().mixed_free_and_fallback_count, 1);
    }

    #[test]
    fn m109_think_more_cap_allows_expansion_within_max_discourse_blocks() {
        let mut prefs = crate::style_consolidation::DiscourseDirectorHaltingPrefs::default();
        // With 1 pre-built clause and max_discourse_blocks=3, cap must exceed 1 so ThinkMore can append.
        let initial_clauses = 1usize;
        let max_discourse_blocks = 3usize;
        let cap_default = prefs.effective_max_clauses("en", max_discourse_blocks.max(initial_clauses).max(1));
        assert_eq!(cap_default, 3);
        assert!(initial_clauses < cap_default);

        // Concise M112 halting feedback still clamps the cap.
        prefs.per_lang_max_clauses.insert("en".to_string(), 1);
        let cap_concise = prefs.effective_max_clauses("en", max_discourse_blocks.max(initial_clauses).max(1));
        assert_eq!(cap_concise, 1);
    }

    #[test]
    fn m123_6_social_check_is_language_agnostic_and_clause_step_preserves_slot_diversity() {
        let dev = Device::flex();
        let fr = LanguageTag::new("fr");
        // 5th language ("fr") passes purely on semantic alignment with zero hardcoded word lists.
        assert!(verify_social_draft_language_agnostic(
            "Bonjour je vais bien",
            0.42,
            &fr,
            None,
            None,
            &dev,
        ));
        assert!(!verify_social_draft_language_agnostic(
            "Bonjour",
            0.42,
            &fr,
            None,
            None,
            &dev,
        ));
        assert!(!verify_social_draft_language_agnostic(
            "Bonjour je vais bien",
            0.10,
            &fr,
            None,
            None,
            &dev,
        ));

        // Quarantined Core v3 clause step preserves distinct per-slot representations.
        let dim = 32usize;
        let ws_cfg = crate::model::WorkspaceConfig {
            num_slots: 4,
            dim,
            ..Default::default()
        };
        let model = crate::model::WorkspaceModel::new(&ws_cfg, &dev);
        let mut slots: Vec<Vec<f32>> = (0..4)
            .map(|i| {
                let mut v = vec![0.0f32; dim];
                v[i] = 1.0;
                v
            })
            .collect();
        let zen = l2_normalize(&vec![0.25f32; dim]);
        advance_clause_slots_quarantined(&mut slots, &zen, Some(&model), &dev);
        assert!(slots.iter().flatten().all(|v| v.is_finite()));
        let cos_0_1 = neuroaxis_core::cosine_similarity(&slots[0], &slots[1]);
        assert!(
            cos_0_1 < 0.9999,
            "Core v3 inter-clause step must preserve slot differentiation (cos_0_1={cos_0_1})"
        );
    }

    #[test]
    fn m124_6_think_more_hooks_deliberative_mental_sketch_readonly_imagination() {
        use crate::discourse_director::{DiscourseDirector, DiscourseDirectorConfig};
        use crate::multimodal_monitor::{
            MultimodalCandidateScore, MultimodalMonitorDecision, SketchModality,
        };
        use crate::output_router::{HostOutputRouterCache, OutputRouterConfig, OutputRouterModule};
        use neuroaxis_core::deterministic_unit_vec;
        use neuroaxis_memory::seed_english_lexicon;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dev = Device::flex();
        dev.seed(1246);
        let dim = 64usize;
        let ws_cfg = crate::model::WorkspaceConfig {
            dim,
            num_slots: 4,
            ..Default::default()
        };
        let mem = seed_english_lexicon(dim);
        let mut engine = CognitiveEngine::new(
            WorkspaceModel::new(&ws_cfg, &dev),
            mem,
            ws_cfg.clone(),
            dev.clone(),
        );
        let c0 = engine.memory().concept_order()[0];
        let target_z = engine
            .memory()
            .concept_embedding(c0)
            .expect("target concept emb")
            .to_vec();
        let concepts_before = engine.memory().concept_count();
        let synapses_before = engine.memory().total_synapse_count();
        let episodes_before = engine.memory().episode_count();

        // Build router biased strongly toward VisualImagination (slot 8).
        let r_cfg = OutputRouterConfig::for_dim(dim);
        let r_mod = OutputRouterModule::new(&r_cfg, &dev);
        let mut vis_router =
            HostOutputRouterCache::from_module(&r_mod, r_cfg.clone()).expect("vis router");
        let mut vis_bias = [0.0f32; neuroaxis_core::NUM_DECODER_CHANNELS];
        vis_bias[DecoderChannelKind::VisualImagination.index()] = 12.0;
        vis_router.head_b_mut_for_test().copy_from_slice(&vis_bias);
        engine.set_output_router(Some(vis_router));

        // Build tiny DiscourseDirector forcing ThinkMore (index 0) before SpeakClause.
        let mut dir = DiscourseDirector::new(
            &DiscourseDirectorConfig {
                dim,
                num_slots: 4,
                hidden_dim: 32,
                max_horizon: 4,
                num_actions: 3,
            },
            &dev,
        );
        dir.force_action_for_test(0, &dev);

        let voc_cfg = TextVocoderConfig {
            vocab_size: 256,
            d_model: dim,
            n_heads: 4,
            d_ff: 128,
            n_layers: 1,
            block_size: 4,
            max_seq_len: 32,
            slot_dim: dim,
            max_slots: 4,
            cond_dim: neuroaxis_grounding::VOCODER_COND_DIM,
            max_copy_slots: 4,
            ..TextVocoderConfig::tiny_for_test()
        };
        let voc = TextVocoder::new(&voc_cfg, &dev);
        let bpe = ByteBpeTokenizer::byte_only();
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cb = Arc::clone(&calls);
        let tz_cb = target_z.clone();
        let mut pipe = TextVocoderPipeline::new(
            TextVocoderPipelineConfig {
                decode: VocoderDecodeConfig {
                    max_blocks: 1,
                    denoise_steps: 2,
                    ..Default::default()
                },
                ..Default::default()
            },
            voc,
            bpe,
            dev.clone(),
        )
        .with_sketch_renderer(Box::new(move |modality, _slots, _target, seed| {
            calls_cb.fetch_add(1, Ordering::SeqCst);
            assert_eq!(modality, SketchModality::Visual);
            MultimodalMonitorDecision {
                winner: Some((
                    (vec![0.1, 0.2, 0.3], tz_cb.clone()),
                    MultimodalCandidateScore {
                        index: 0,
                        seed,
                        cycle_cosine: 0.90,
                        signal_quality_ok: true,
                        rejected_reason: None,
                    },
                )),
                scores: Vec::new(),
                candidates_evaluated: 1,
                rejected: false,
                elapsed_ms: 0.1,
            }
        }));
        pipe.director = Some(dir);

        // 1. High epistemic dispersion + VisualImagination router fires at most ONCE (cooldown-gated).
        let mut thought = make_thought(10, false, false, "fallback");
        thought.telemetry.epistemic_dispersion = 0.75;
        thought.telemetry.active_concepts = vec![(c0, "water".to_string(), 1.0)];
        let slots = vec![target_z.clone(), deterministic_unit_vec(7, dim)];
        let _ = pipe.synthesize_for_thought_with_context(
            &thought,
            Some(DialogueAct::Query),
            "water",
            Some(&engine),
            None,
            Some(&target_z),
            None,
            &slots,
            std::slice::from_ref(&target_z),
            &["water".to_string()],
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(pipe.stats().think_more_sketches_accepted, 1);
        let (sk_mod, sk_frame) = pipe
            .last_think_more_sketch()
            .expect("expected recorded ThinkMore sketch");
        assert_eq!(*sk_mod, SketchModality::Visual);
        assert!(sk_frame.is_imagination);

        // 2. Low epistemic dispersion never invokes sketch_renderer.
        let mut low_thought = make_thought(11, false, false, "fallback");
        low_thought.telemetry.epistemic_dispersion = 0.10;
        low_thought.telemetry.active_concepts = vec![(c0, "water".to_string(), 1.0)];
        let _ = pipe.synthesize_for_thought_with_context(
            &low_thought,
            Some(DialogueAct::Query),
            "water",
            Some(&engine),
            None,
            Some(&target_z),
            None,
            &slots,
            std::slice::from_ref(&target_z),
            &["water".to_string()],
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // 3. Silent router never invokes sketch_renderer even under high dispersion.
        let mut silent_router =
            HostOutputRouterCache::from_module(&r_mod, r_cfg).expect("silent router");
        let mut silent_bias = [0.0f32; neuroaxis_core::NUM_DECODER_CHANNELS];
        silent_bias[DecoderChannelKind::Silent.index()] = 12.0;
        silent_router.head_b_mut_for_test().copy_from_slice(&silent_bias);
        engine.set_output_router(Some(silent_router));
        let mut hi_thought = make_thought(12, false, false, "fallback");
        hi_thought.telemetry.epistemic_dispersion = 0.85;
        hi_thought.telemetry.active_concepts = vec![(c0, "water".to_string(), 1.0)];
        let _ = pipe.synthesize_for_thought_with_context(
            &hi_thought,
            Some(DialogueAct::Query),
            "water",
            Some(&engine),
            None,
            Some(&target_z),
            None,
            &slots,
            std::slice::from_ref(&target_z),
            &["water".to_string()],
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // 4. Strictly zero memory mutations.
        assert_eq!(engine.memory().concept_count(), concepts_before);
        assert_eq!(engine.memory().total_synapse_count(), synapses_before);
        assert_eq!(engine.memory().episode_count(), episodes_before);
    }
}
