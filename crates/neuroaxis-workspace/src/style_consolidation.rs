//! Milestone 112 (`DIALOGUE-16`): Interactive Teaching & Sleep Style Consolidation.
//!
//! Separates live conversational adaptation into two strictly gated tiers (`R-074`, `R-075`,
//! `R-260`, 100% LLM-free / Invariant 2):
//! - **Online tier (instant, `0` weight updates):** Parses explicit phrasing recasts
//!   (`"Say it like: ..."`, `"Diga assim: ..."`) and verbosity/halting directives (`"Be brief."`,
//!   `"Seja breve."`, `"Give more detail."`, `"Mais detalhes."`) into a bounded, eval-deduped
//!   [`StyleRecastState`] quarantine without minting spurious concepts or touching `.bpk` weights.
//! - **Sleep tier (gradual, gated):** Consolidates halting feedback into
//!   [`DiscourseDirectorHaltingPrefs`] and replays quarantined phrasing recasts mixed with
//!   **`>= 50%` grounded external anchor replay** (`R-075`) into lightweight per-session,
//!   per-language `MAD-X` [`TextVocoderLangAdapter`] weights (`<= 20 MiB`/lang FP32, `R-260`) under
//!   atomic rollback if held-out anchor perplexity regresses (`max_anchor_ppl_ratio <= 1.03`),
//!   memory/policy/RIM/JEPA retention fails, or the adapter exceeds the RAM budget (`R-074`).
//!   Frozen checkpoints in `data/checkpoints/` are **never** written.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Int, TensorData};
use neuroaxis_core::LanguageTag;
use neuroaxis_grounding::{
    BPE_MASK_ID, BPE_MAX_COPY_SLOTS, BPE_PAD_ID, ByteBpeTokenizer, ContextualTextConfig,
    ContextualTextEncoder, TextVocoder, TextVocoderConfig, TextVocoderLangAdapter,
    TextVocoderLangAdapterConfig, VOCODER_COND_DIM, VOCODER_INTENT_ANSWER, VOCODER_LANG_DE,
    VOCODER_LANG_EN, VOCODER_LANG_ES, VOCODER_LANG_OTHER, VOCODER_LANG_PT, VOCODER_MAX_SLOTS,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::discourse_director::DirectorAction;
use crate::model::WorkspaceError;

/// Maximum per-language FP32 adapter size budget (`20 MiB`, `R-260`).
pub const MAX_STYLE_ADAPTER_BYTES: usize = 20 * 1024 * 1024;
/// Hard floor on grounded external anchor replay ratio (`R-075`).
pub const MIN_ANCHOR_REPLAY_RATIO: f32 = 0.50;
/// Default maximum tolerated held-out anchor perplexity ratio (`<= 3%` drift).
pub const DEFAULT_MAX_ANCHOR_PPL_RATIO: f32 = 1.03;
/// Relative filename for persisted style quarantine & halting prefs inside a session directory.
pub const STYLE_RECAST_STATE_FILENAME: &str = "style_recast_state.json";
/// Relative directory for per-session `MAD-X` style adapters inside a session directory.
pub const STYLE_ADAPTERS_DIRNAME: &str = "style_adapters";
/// Relative filename for persisted Discourse Director halting prefs inside a session directory.
pub const HALTING_PREFS_FILENAME: &str = "discourse_halting_prefs.json";

const MAX_RECAST_QUARANTINE: usize = 128;
const MAX_HALTING_QUARANTINE: usize = 64;
const HALTING_BIAS_CLAMP: f32 = 1.5;

/// Requested conversational length/halting preference for a language.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HaltingStyleMode {
    #[default]
    Balanced,
    Concise,
    Detailed,
}

impl HaltingStyleMode {
    pub fn max_clauses(self) -> usize {
        match self {
            Self::Concise => 1,
            Self::Balanced => 2,
            Self::Detailed => 3,
        }
    }

    pub fn action_bias(self) -> [f32; 3] {
        // [ThinkMore, SpeakClause, Yield]
        match self {
            Self::Concise => [-0.6, -0.35, 1.15],
            Self::Balanced => [0.0, 0.0, 0.0],
            Self::Detailed => [0.25, 0.75, -0.95],
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::Concise => "concise",
            Self::Detailed => "detailed",
        }
    }
}

/// Explicit online style or verbosity directive parsed from a live user utterance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StyleDirective {
    PhrasingRecast { preferred_phrasing: String },
    HaltingPreference { mode: HaltingStyleMode },
}

/// Parses multilingual (`EN`/`PT`) explicit phrasing recasts and halting/verbosity directives.
///
/// Deliberately matches only explicit instruction prefixes/phrases so ordinary factual assertions
/// and questions are never hijacked.
pub fn parse_style_or_halting_directive(lang: &str, text: &str) -> Option<StyleDirective> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.ends_with('?') {
        return None;
    }
    let lc = trimmed.to_lowercase();
    let short_lang = lang
        .trim()
        .to_ascii_lowercase()
        .split(['-', '_'])
        .next()
        .unwrap_or("en")
        .to_string();

    // 1. Explicit phrasing recasts (prefix + colon).
    let recast_prefixes: &[&str] = match short_lang.as_str() {
        "pt" => &[
            "diga assim:",
            "fale assim:",
            "prefira dizer:",
            "prefira:",
            "reformule como:",
            "responda assim:",
        ],
        _ => &[
            "say it like:",
            "rephrase as:",
            "prefer phrasing:",
            "prefer saying:",
            "prefer:",
            "phrase it as:",
            "respond like:",
        ],
    };
    for prefix in recast_prefixes {
        if lc.starts_with(prefix) {
            let after = trimmed[prefix.len()..].trim();
            let cleaned = after.trim_matches(|c: char| matches!(c, '"' | '\'' | '“' | '”' | '«' | '»'));
            let cleaned = cleaned.trim();
            if cleaned.split_whitespace().count() >= 2 && cleaned.len() <= 240 {
                return Some(StyleDirective::PhrasingRecast {
                    preferred_phrasing: cleaned.to_string(),
                });
            }
            return None;
        }
    }

    // 2. Also allow cross-lingual detection if a PT directive arrives under EN tag or vice versa.
    for prefix in [
        "diga assim:",
        "fale assim:",
        "prefira dizer:",
        "reformule como:",
        "say it like:",
        "rephrase as:",
        "prefer phrasing:",
    ] {
        if lc.starts_with(prefix) {
            let after = trimmed[prefix.len()..].trim();
            let cleaned = after
                .trim_matches(|c: char| matches!(c, '"' | '\'' | '“' | '”' | '«' | '»'))
                .trim();
            if cleaned.split_whitespace().count() >= 2 && cleaned.len() <= 240 {
                return Some(StyleDirective::PhrasingRecast {
                    preferred_phrasing: cleaned.to_string(),
                });
            }
            return None;
        }
    }

    // 3. Concise / Detailed verbosity & halting directives.
    let norm: String = lc
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c.is_whitespace() {
                c
            } else {
                ' '
            }
        })
        .collect();
    let collapsed = norm.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.split_whitespace().count() <= 8 {
        let concise_cues = [
            "be brief",
            "keep it short",
            "short answer",
            "keep it brief",
            "be concise",
            "seja breve",
            "seja conciso",
            "seja concisa",
            "resposta curta",
            "resuma",
            "mais curto",
            "bem curto",
        ];
        if concise_cues.iter().any(|cue| collapsed.contains(cue)) {
            return Some(StyleDirective::HaltingPreference {
                mode: HaltingStyleMode::Concise,
            });
        }
        let detailed_cues = [
            "give more detail",
            "give more details",
            "be detailed",
            "explain in detail",
            "more detail",
            "more details",
            "be thorough",
            "mais detalhes",
            "seja detalhado",
            "seja detalhada",
            "explique melhor",
            "explique com detalhes",
            "resposta detalhada",
            "detalhe mais",
        ];
        if detailed_cues.iter().any(|cue| collapsed.contains(cue)) {
            return Some(StyleDirective::HaltingPreference {
                mode: HaltingStyleMode::Detailed,
            });
        }
        let balanced_cues = [
            "normal length",
            "be balanced",
            "tamanho normal",
            "seja equilibrado",
        ];
        if balanced_cues.iter().any(|cue| collapsed.contains(cue)) {
            return Some(StyleDirective::HaltingPreference {
                mode: HaltingStyleMode::Balanced,
            });
        }
    }

    None
}

/// Grounded acknowledgement reply emitted when a style/halting directive is captured online.
pub fn style_directive_ack(lang: &str, directive: &StyleDirective) -> String {
    let is_pt = lang.trim().to_ascii_lowercase().starts_with("pt");
    match directive {
        StyleDirective::PhrasingRecast { .. } => {
            if is_pt {
                "Entendido, guardei essa preferência de frase para consolidar no sono.".to_string()
            } else {
                "Understood, I saved that phrasing preference to consolidate during sleep."
                    .to_string()
            }
        }
        StyleDirective::HaltingPreference { mode } => match (is_pt, mode) {
            (true, HaltingStyleMode::Concise) => {
                "Certo, vou preferir respostas mais breves.".to_string()
            }
            (true, HaltingStyleMode::Detailed) => {
                "Certo, vou preferir respostas mais detalhadas.".to_string()
            }
            (true, HaltingStyleMode::Balanced) => {
                "Certo, vou manter respostas equilibradas.".to_string()
            }
            (false, HaltingStyleMode::Concise) => {
                "Understood, I will prefer briefer answers.".to_string()
            }
            (false, HaltingStyleMode::Detailed) => {
                "Understood, I will prefer more detailed answers.".to_string()
            }
            (false, HaltingStyleMode::Balanced) => {
                "Understood, I will keep answers balanced.".to_string()
            }
        },
    }
}

/// One quarantined user phrasing recast awaiting sleep-time adapter consolidation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StyleRecastEntry {
    pub lang: String,
    pub prompt_context: String,
    pub preferred_phrasing: String,
    #[serde(default)]
    pub original_reply: String,
    #[serde(default)]
    pub required_spans: Vec<String>,
    #[serde(default)]
    pub corroborations: usize,
    #[serde(default)]
    pub epoch: u64,
}

/// One quarantined halting/verbosity preference event awaiting sleep consolidation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HaltingFeedbackEntry {
    pub lang: String,
    pub mode: HaltingStyleMode,
    #[serde(default)]
    pub epoch: u64,
}

/// Lightweight per-language halting preferences steering `DiscourseDirector` action logits and
/// clause budget (`Concise` → 1 clause, `Balanced` → 2, `Detailed` → 3).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DiscourseDirectorHaltingPrefs {
    #[serde(default)]
    pub per_lang_bias: BTreeMap<String, [f32; 3]>,
    #[serde(default)]
    pub per_lang_max_clauses: BTreeMap<String, usize>,
    #[serde(default)]
    pub per_lang_mode: BTreeMap<String, HaltingStyleMode>,
    #[serde(default)]
    pub consolidated_updates: usize,
}

impl DiscourseDirectorHaltingPrefs {
    fn norm_lang(lang: &str) -> String {
        lang.trim()
            .to_ascii_lowercase()
            .split(['-', '_'])
            .next()
            .unwrap_or("en")
            .to_string()
    }

    /// Sets the halting style preference for `lang` with clamped additive action biases.
    pub fn apply_mode(&mut self, lang: &str, mode: HaltingStyleMode) {
        let key = Self::norm_lang(lang);
        let raw_bias = mode.action_bias();
        let clamped = [
            raw_bias[0].clamp(-HALTING_BIAS_CLAMP, HALTING_BIAS_CLAMP),
            raw_bias[1].clamp(-HALTING_BIAS_CLAMP, HALTING_BIAS_CLAMP),
            raw_bias[2].clamp(-HALTING_BIAS_CLAMP, HALTING_BIAS_CLAMP),
        ];
        self.per_lang_bias.insert(key.clone(), clamped);
        self.per_lang_max_clauses.insert(key.clone(), mode.max_clauses());
        self.per_lang_mode.insert(key, mode);
        self.consolidated_updates = self.consolidated_updates.saturating_add(1);
    }

    /// Returns the configured mode for `lang` (`Balanced` if none set).
    pub fn mode_for(&self, lang: &str) -> HaltingStyleMode {
        let key = Self::norm_lang(lang);
        self.per_lang_mode
            .get(&key)
            .copied()
            .unwrap_or(HaltingStyleMode::Balanced)
    }

    /// Returns the effective clause cap for `lang` when halting preferences are active.
    pub fn effective_max_clauses(&self, lang: &str, default_max: usize) -> usize {
        let key = Self::norm_lang(lang);
        if let Some(&cap) = self.per_lang_max_clauses.get(&key) {
            cap.max(1).min(default_max.max(1))
        } else {
            default_max.max(1)
        }
    }

    /// Applies additive halting biases to `DiscourseDirector` action probabilities (in log space)
    /// and returns the adjusted [`DirectorAction`].
    pub fn apply_to_action_probs(
        &self,
        lang: &str,
        _step_idx: usize,
        emitted_clauses: usize,
        probs: [f32; 3],
    ) -> DirectorAction {
        let key = Self::norm_lang(lang);
        let mode = self.mode_for(&key);
        let max_c = self.effective_max_clauses(&key, 3);
        if emitted_clauses >= max_c {
            return DirectorAction::Yield;
        }
        let bias = self.per_lang_bias.get(&key).copied().unwrap_or([0.0; 3]);
        let mut best_idx = 1usize;
        let mut best_score = f32::NEG_INFINITY;
        for i in 0..3 {
            let log_p = probs[i].clamp(1e-6, 1.0).ln();
            let mut score = log_p + bias[i];
            if emitted_clauses == 0 && i == 2 {
                // Never yield before emitting at least one clause.
                score = f32::NEG_INFINITY;
            }
            if mode == HaltingStyleMode::Concise && emitted_clauses >= 1 && i == 2 {
                score += 1.0;
            }
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        DirectorAction::from_idx(best_idx)
    }

    pub fn save_json(&self, path: &Path) -> Result<(), WorkspaceError> {
        write_json_atomic(path, self)
    }

    pub fn load_json(path: &Path) -> Result<Self, WorkspaceError> {
        let bytes = fs::read(path)
            .map_err(|e| WorkspaceError::Store(format!("read halting prefs failed: {e}")))?;
        serde_json::from_slice(&bytes)
            .map_err(|e| WorkspaceError::Store(format!("parse halting prefs failed: {e}")))
    }
}

/// Persistent session state for `M112` interactive style recasts and halting preferences.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StyleRecastState {
    #[serde(default)]
    pub recast_quarantine: Vec<StyleRecastEntry>,
    #[serde(default)]
    pub halting_quarantine: Vec<HaltingFeedbackEntry>,
    #[serde(default)]
    pub halting_prefs: DiscourseDirectorHaltingPrefs,
    #[serde(default)]
    pub consolidated_recast_count: usize,
    #[serde(default)]
    pub adapter_updates_by_lang: BTreeMap<String, usize>,
    #[serde(default)]
    pub rollback_count: usize,
    #[serde(default)]
    pub eval_rejected_count: usize,
}

impl StyleRecastState {
    fn norm_text(s: &str) -> String {
        s.trim()
            .to_lowercase()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn norm_lang(lang: &str) -> String {
        lang.trim()
            .to_ascii_lowercase()
            .split(['-', '_'])
            .next()
            .unwrap_or("en")
            .to_string()
    }

    /// Quarantines a phrasing recast online (`0` weight updates), rejecting eval-blocked strings.
    #[allow(clippy::too_many_arguments)]
    pub fn record_recast(
        &mut self,
        lang: &str,
        prompt_context: &str,
        preferred_phrasing: &str,
        original_reply: &str,
        required_spans: Vec<String>,
        epoch: u64,
        blocked_utts: &HashSet<String>,
    ) -> bool {
        let short = Self::norm_lang(lang);
        let norm_pref = Self::norm_text(preferred_phrasing);
        if norm_pref.is_empty() || is_text_eval_blocked(&norm_pref, blocked_utts) {
            if !norm_pref.is_empty() {
                self.eval_rejected_count = self.eval_rejected_count.saturating_add(1);
            }
            return false;
        }
        if let Some(existing) = self.recast_quarantine.iter_mut().find(|e| {
            e.lang == short && Self::norm_text(&e.preferred_phrasing) == norm_pref
        }) {
            existing.corroborations = existing.corroborations.saturating_add(1);
            existing.epoch = epoch;
            return true;
        }
        if self.recast_quarantine.len() >= MAX_RECAST_QUARANTINE {
            self.recast_quarantine.remove(0);
        }
        let ctx = if prompt_context.trim().is_empty() {
            "Answer clearly.".to_string()
        } else {
            prompt_context.trim().to_string()
        };
        self.recast_quarantine.push(StyleRecastEntry {
            lang: short,
            prompt_context: ctx,
            preferred_phrasing: preferred_phrasing.trim().to_string(),
            original_reply: original_reply.trim().to_string(),
            required_spans,
            corroborations: 1,
            epoch,
        });
        true
    }

    /// Quarantines a halting/verbosity preference event online (`0` weight updates).
    pub fn record_halting_feedback(&mut self, lang: &str, mode: HaltingStyleMode, epoch: u64) {
        let short = Self::norm_lang(lang);
        if self.halting_quarantine.len() >= MAX_HALTING_QUARANTINE {
            self.halting_quarantine.remove(0);
        }
        self.halting_quarantine.push(HaltingFeedbackEntry {
            lang: short,
            mode,
            epoch,
        });
    }

    /// Consolidates quarantined halting feedback into `halting_prefs` during sleep.
    /// Returns the number of language preferences updated.
    pub fn consolidate_halting_in_sleep(&mut self) -> usize {
        if self.halting_quarantine.is_empty() {
            return 0;
        }
        let mut latest_by_lang: BTreeMap<String, HaltingStyleMode> = BTreeMap::new();
        for ev in self.halting_quarantine.drain(..) {
            latest_by_lang.insert(ev.lang, ev.mode);
        }
        let updated = latest_by_lang.len();
        for (lang, mode) in latest_by_lang {
            self.halting_prefs.apply_mode(&lang, mode);
        }
        updated
    }

    pub fn recast_count_for_lang(&self, lang: &str) -> usize {
        let short = Self::norm_lang(lang);
        self.recast_quarantine.iter().filter(|e| e.lang == short).count()
    }

    pub fn pending_recast_langs(&self) -> Vec<String> {
        let mut set: Vec<String> = Vec::new();
        for e in &self.recast_quarantine {
            if !set.contains(&e.lang) {
                set.push(e.lang.clone());
            }
        }
        set
    }

    pub fn save_json(&self, path: &Path) -> Result<(), WorkspaceError> {
        write_json_atomic(path, self)
    }

    pub fn load_json(path: &Path) -> Result<Self, WorkspaceError> {
        let bytes = fs::read(path)
            .map_err(|e| WorkspaceError::Store(format!("read style recast state failed: {e}")))?;
        serde_json::from_slice(&bytes)
            .map_err(|e| WorkspaceError::Store(format!("parse style recast state failed: {e}")))
    }
}

fn write_json_atomic<T: Serialize>(path: &Path, val: &T) -> Result<(), WorkspaceError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| WorkspaceError::Store(format!("mkdir {} failed: {e}", parent.display())))?;
        }
    }
    let bytes = serde_json::to_vec_pretty(val)
        .map_err(|e| WorkspaceError::Store(format!("serialize {} failed: {e}", path.display())))?;
    let tmp = path.with_extension("json.part");
    fs::write(&tmp, bytes)
        .map_err(|e| WorkspaceError::Store(format!("write {} failed: {e}", tmp.display())))?;
    fs::rename(&tmp, path)
        .map_err(|e| WorkspaceError::Store(format!("rename {} failed: {e}", path.display())))?;
    Ok(())
}

fn is_text_eval_blocked(norm_text: &str, blocked: &HashSet<String>) -> bool {
    if blocked.contains(norm_text) {
        return true;
    }
    let toks: Vec<&str> = norm_text.split_whitespace().collect();
    if toks.len() >= 13 {
        for win in toks.windows(13) {
            let gram = win.join(" ");
            if blocked.contains(&gram) {
                return true;
            }
        }
    }
    false
}

/// Configuration for `M112` sleep-time style adapter replay (`R-074`, `R-075`, `R-260`).
#[derive(Debug, Clone)]
pub struct SleepStyleConsolidationConfig {
    pub dim: usize,
    pub min_anchor_replay_ratio: f32,
    pub max_anchor_ppl_ratio: f32,
    pub max_adapter_bytes: usize,
    pub adapter_rank: usize,
    pub adapter_lm_rank: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub seed: u64,
    pub max_train_anchors_per_lang: usize,
    pub val_anchors_per_lang: usize,
    /// Verification hook that corrupts the candidate adapter after training to prove the PPL
    /// retention gate detects collapse and rolls back atomically.
    pub inject_ppl_regression_once: bool,
    /// Mirrors `SleepRetentionGate` outcome from the enclosing engine sleep cycle.
    pub engine_retention_rolled_back: bool,
}

impl Default for SleepStyleConsolidationConfig {
    fn default() -> Self {
        Self {
            dim: 512,
            min_anchor_replay_ratio: MIN_ANCHOR_REPLAY_RATIO,
            max_anchor_ppl_ratio: DEFAULT_MAX_ANCHOR_PPL_RATIO,
            max_adapter_bytes: MAX_STYLE_ADAPTER_BYTES,
            adapter_rank: 32,
            adapter_lm_rank: 32,
            epochs: 2,
            batch_size: 8,
            lr: 3e-5,
            seed: 112,
            max_train_anchors_per_lang: 36,
            val_anchors_per_lang: 24,
            inject_ppl_regression_once: false,
            engine_retention_rolled_back: false,
        }
    }
}

/// Per-language outcome of one sleep-time `MAD-X` style adapter consolidation pass.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LangStyleConsolidationReport {
    pub lang: String,
    pub recast_count: usize,
    pub train_anchor_count: usize,
    pub val_anchor_count: usize,
    pub anchor_replay_ratio: f32,
    pub pre_recast_ppl: f32,
    pub post_recast_ppl: f32,
    pub pre_anchor_ppl: f32,
    pub post_anchor_ppl: f32,
    pub anchor_ppl_ratio: f32,
    pub adapter_bytes: usize,
    pub adapter_path: Option<String>,
    pub committed: bool,
    pub rolled_back: bool,
    pub rollback_reason: Option<String>,
    pub elapsed_ms: f32,
}

/// Aggregate outcome across all languages in one sleep-time style consolidation call.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SleepStyleConsolidationReport {
    pub per_lang: Vec<LangStyleConsolidationReport>,
    pub halting_langs_updated: usize,
    pub any_rolled_back: bool,
    pub min_anchor_replay_ratio: f32,
    pub max_anchor_ppl_ratio: f32,
    pub max_adapter_bytes: usize,
}

/// Training/eval clause pair where `prompt_context` is encoded into slots (never `target_text`).
#[derive(Debug, Clone)]
struct StyleReplayPair {
    lang_id: usize,
    prompt_context: String,
    target_text: String,
}

fn lang_to_vocoder_id(lang: &str) -> usize {
    match lang.trim().to_ascii_lowercase().as_str() {
        "en" => VOCODER_LANG_EN,
        "pt" => VOCODER_LANG_PT,
        "es" => VOCODER_LANG_ES,
        "de" => VOCODER_LANG_DE,
        _ => VOCODER_LANG_OTHER,
    }
}

fn build_style_cond_vec(lang_id: usize) -> [f32; VOCODER_COND_DIM] {
    let mut c = [0.0f32; VOCODER_COND_DIM];
    c[0] = lang_id as f32;
    c[1] = VOCODER_INTENT_ANSWER as f32;
    c[2] = 0.0; // valence
    c[3] = 0.2; // arousal
    c[4] = 0.0; // pain
    c[5] = 0.1; // joy
    c[6] = 0.2; // learning_progress
    c[7] = 0.0; // overload_pain
    c[8] = 0.2; // uncertainty
    c[9] = 0.0; // novelty
    c
}

#[derive(Deserialize)]
struct OasstLine {
    #[serde(default)]
    user_text: String,
    #[serde(default)]
    assistant_text: String,
}

#[derive(Deserialize)]
struct WikiLine {
    #[serde(default)]
    text: String,
}

fn clean_clause(raw: &str) -> Option<String> {
    let s = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let n = s.split_whitespace().count();
    if (4..=18).contains(&n) && s.len() <= 140 && !s.contains("http") && !s.contains("```") {
        Some(s)
    } else {
        None
    }
}

/// Loads strictly eval-disjoint grounded external anchor pairs (`EN`/`PT`) from permissive local
/// corpora (`data/train/oasst1/<lang>.jsonl` + `data/train/text/*_<lang>.jsonl`).
///
/// Crucially, `prompt_context` is distinct from `target_text` (zero target-text leak into slots).
fn load_external_anchor_pairs(
    data_root: &Path,
    lang: &str,
    needed: usize,
    blocked_utts: &HashSet<String>,
) -> Vec<StyleReplayPair> {
    let short = lang.trim().to_ascii_lowercase();
    let lang_id = lang_to_vocoder_id(&short);
    let mut out = Vec::with_capacity(needed);
    let mut seen = HashSet::new();

    // 1. Real human Q/A pairs from oasst1 (inverted comprehension: user_text -> assistant clause).
    let oasst_path = data_root
        .join("train/oasst1")
        .join(format!("{short}.jsonl"));
    if oasst_path.is_file() {
        if let Ok(file) = fs::File::open(&oasst_path) {
            for line in BufReader::new(file).lines().map_while(Result::ok) {
                if out.len() >= needed {
                    break;
                }
                let Ok(row) = serde_json::from_str::<OasstLine>(&line) else {
                    continue;
                };
                let ctx = row.user_text.trim();
                let first_sent = row
                    .assistant_text
                    .split(['.', '!', '?'])
                    .next()
                    .unwrap_or("")
                    .trim();
                let Some(target) = clean_clause(first_sent) else {
                    continue;
                };
                let norm = StyleRecastState::norm_text(&target);
                if ctx.is_empty()
                    || seen.contains(&norm)
                    || is_text_eval_blocked(&norm, blocked_utts)
                {
                    continue;
                }
                seen.insert(norm);
                out.push(StyleReplayPair {
                    lang_id,
                    prompt_context: ctx.chars().take(180).collect(),
                    target_text: format!("{target}."),
                });
            }
        }
    }

    // 2. Top up from consecutive sentence pairs in permissive wiki shards (`prev_sent -> next_sent`).
    if out.len() < needed {
        let wiki_name = match short.as_str() {
            "pt" => "ptwiki_pt.jsonl",
            "es" => "eswiki_es.jsonl",
            "de" => "dewiki_de.jsonl",
            _ => "simplewiki_en.jsonl",
        };
        let wiki_path = data_root.join("train/text").join(wiki_name);
        if wiki_path.is_file() {
            if let Ok(file) = fs::File::open(&wiki_path) {
                for line in BufReader::new(file).lines().map_while(Result::ok) {
                    if out.len() >= needed {
                        break;
                    }
                    let Ok(row) = serde_json::from_str::<WikiLine>(&line) else {
                        continue;
                    };
                    let sents: Vec<String> = row
                        .text
                        .split(['.', '!', '?'])
                        .filter_map(clean_clause)
                        .collect();
                    if sents.len() < 2 {
                        continue;
                    }
                    let ctx = &sents[0];
                    let target = &sents[1];
                    let norm = StyleRecastState::norm_text(target);
                    if seen.contains(&norm) || is_text_eval_blocked(&norm, blocked_utts) {
                        continue;
                    }
                    seen.insert(norm);
                    out.push(StyleReplayPair {
                        lang_id,
                        prompt_context: format!("{ctx}."),
                        target_text: format!("{target}."),
                    });
                }
            }
        }
    }

    out
}

#[derive(Clone)]
struct EncodedReplayExample {
    slots_flat: Vec<f32>,
    cond: [f32; VOCODER_COND_DIM],
    target_tokens: Vec<u16>,
    masked_tokens: Vec<u16>,
    t_val: f32,
}

fn encode_replay_examples(
    pairs: &[StyleReplayPair],
    ctx_enc: &ContextualTextEncoder,
    bpe: &ByteBpeTokenizer,
    memory: &AssociativeMemory,
    voc_cfg: &TextVocoderConfig,
    seed_offset: u64,
    infer_dev: &Device,
) -> Result<Vec<EncodedReplayExample>, WorkspaceError> {
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    let prompts: Vec<String> = pairs.iter().map(|p| p.prompt_context.clone()).collect();
    let mut word_lookup: std::collections::HashMap<String, Vec<f32>> =
        std::collections::HashMap::new();
    let en = LanguageTag::en();
    let pt = LanguageTag::pt();
    for pair in pairs {
        for raw_tok in pair.prompt_context.split_whitespace() {
            let w = raw_tok
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            if w.is_empty() || word_lookup.contains_key(&w) {
                continue;
            }
            let hit = memory
                .resolve_lexeme(&en, &w)
                .first()
                .copied()
                .or_else(|| memory.resolve_lexeme(&pt, &w).first().copied());
            if let Some((c, _)) = hit {
                if let Some(emb) = memory.concept_embedding(memory.canonical_id(c)) {
                    word_lookup.insert(w, emb.to_vec());
                }
            }
        }
    }
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
    let gists = ctx_enc
        .encode_sentences_with_lookup(&prompts, lookup_fn, infer_dev)
        .map_err(|e| WorkspaceError::Store(format!("style replay ctx encode failed: {e}")))?;

    let d = voc_cfg.slot_dim;
    let blk = voc_cfg.block_size.max(1);
    let mask_id = BPE_MASK_ID;
    let mut out = Vec::with_capacity(pairs.len());

    for (idx, (pair, gist)) in pairs.iter().zip(gists).enumerate() {
        let mut raw_ids = bpe.encode(&pair.target_text);
        if raw_ids.is_empty() {
            continue;
        }
        let max_len = blk * 2;
        if raw_ids.len() > max_len {
            raw_ids.truncate(max_len);
        }
        // Pad to a multiple of `block_size` (`blk`).
        let blocks = raw_ids.len().div_ceil(blk).max(1);
        let padded_len = blocks * blk;
        while raw_ids.len() < padded_len {
            raw_ids.push(BPE_PAD_ID);
        }
        // Deterministic structured masking (~50% active tokens per block) for stable pre/post PPL.
        let mut masked = raw_ids.clone();
        let mut n_masked = 0usize;
        let mut n_real = 0usize;
        for (ti, tok) in raw_ids.iter().enumerate() {
            if *tok == BPE_PAD_ID {
                continue;
            }
            n_real += 1;
            let h = ((idx as u64).wrapping_mul(0x9E37_79B9)
                ^ (ti as u64).wrapping_mul(0x517C_C1B7)
                ^ seed_offset)
                % 10;
            if h < 5 {
                masked[ti] = mask_id;
                n_masked += 1;
            }
        }
        if n_masked == 0 && n_real > 0 {
            masked[0] = mask_id;
            n_masked = 1;
        }
        let t_val = (n_masked as f32 / n_real.max(1) as f32).clamp(0.15, 0.90);

        let mut slots_flat = vec![0.0f32; VOCODER_MAX_SLOTS * d];
        let copy_n = d.min(gist.len());
        slots_flat[..copy_n].copy_from_slice(&gist[..copy_n]);
        out.push(EncodedReplayExample {
            slots_flat,
            cond: build_style_cond_vec(pair.lang_id),
            target_tokens: raw_ids,
            masked_tokens: masked,
            t_val,
        });
    }
    Ok(out)
}

fn eval_adapter_masked_ppl(
    voc: &TextVocoder,
    adapter: Option<&TextVocoderLangAdapter>,
    examples: &[EncodedReplayExample],
    voc_cfg: &TextVocoderConfig,
    infer_dev: &Device,
) -> Result<f32, WorkspaceError> {
    if examples.is_empty() {
        return Ok(1.0);
    }
    let d = voc_cfg.slot_dim;
    let blk = voc_cfg.block_size.max(1);
    let mask_id = BPE_MASK_ID;
    let ce = CrossEntropyLossConfig::new().init(infer_dev);
    let mut loss_sum = 0.0f64;
    let mut tok_sum = 0usize;

    let mut slot_mask_vec = vec![0.0f32; VOCODER_MAX_SLOTS];
    slot_mask_vec[0] = 1.0;

    for ex in examples {
        let blocks = ex.target_tokens.len() / blk;
        for bi in 0..blocks {
            let s = bi * blk;
            let e = s + blk;
            let m_slice = &ex.masked_tokens[s..e];
            let t_slice = &ex.target_tokens[s..e];
            let mut active_pos = Vec::new();
            let mut active_tgt = Vec::new();
            for (li, (&mt, &tt)) in m_slice.iter().zip(t_slice.iter()).enumerate() {
                if mt == mask_id && tt != BPE_PAD_ID {
                    active_pos.push(li);
                    active_tgt.push(tt as i32);
                }
            }
            if active_pos.is_empty() {
                continue;
            }
            let prefix_len = s;
            let mut seq_ids: Vec<i32> = Vec::with_capacity(prefix_len + blk);
            seq_ids.extend(ex.target_tokens[..prefix_len].iter().map(|&v| v as i32));
            seq_ids.extend(m_slice.iter().map(|&v| v as i32));
            let seq_t = Tensor::<2, Int>::from_data(
                TensorData::new(seq_ids, [1, prefix_len + blk]),
                infer_dev,
            );
            let slots_t = Tensor::<3>::from_data(
                TensorData::new(ex.slots_flat.clone(), [1, VOCODER_MAX_SLOTS, d]),
                infer_dev,
            );
            let slot_mask_t = Tensor::<2>::from_data(
                TensorData::new(slot_mask_vec.clone(), [1, VOCODER_MAX_SLOTS]),
                infer_dev,
            );
            let cond_t = Tensor::<2>::from_data(
                TensorData::new(ex.cond.to_vec(), [1, VOCODER_COND_DIM]),
                infer_dev,
            );
            let copy_keys_t = Tensor::<3>::zeros([1, BPE_MAX_COPY_SLOTS, d], infer_dev);
            let copy_mask_t = Tensor::<2>::zeros([1, BPE_MAX_COPY_SLOTS], infer_dev);

            let (logits, _, _) = voc.forward_block_with_adapter(
                seq_t,
                prefix_len,
                slots_t,
                slot_mask_t,
                cond_t,
                copy_keys_t,
                copy_mask_t,
                &[ex.t_val],
                adapter,
            );
            let [_, _, v] = logits.dims();
            let flat = logits.reshape([blk, v]);
            let pos_idx = Tensor::<1, Int>::from_data(
                TensorData::new(
                    active_pos.iter().map(|&p| p as i32).collect(),
                    [active_pos.len()],
                ),
                infer_dev,
            );
            let sel_logits = flat.select(0, pos_idx);
            let tgt_t = Tensor::<1, Int>::from_data(
                TensorData::new(active_tgt.clone(), [active_tgt.len()]),
                infer_dev,
            );
            let loss_val = ce.forward(sel_logits, tgt_t).into_scalar::<f32>();
            if loss_val.is_finite() {
                loss_sum += (loss_val as f64) * (active_tgt.len() as f64);
                tok_sum += active_tgt.len();
            }
        }
    }
    if tok_sum == 0 {
        return Ok(1.0);
    }
    let mean_nll = (loss_sum / tok_sum as f64).min(20.0);
    Ok(mean_nll.exp() as f32)
}

/// Runs `M112` sleep-time style consolidation:
/// 1. Consolidates halting feedback into `style_state.halting_prefs`.
/// 2. Replays quarantined phrasing recasts mixed with `>= 50%` grounded external anchors (`R-075`)
///    into per-session `MAD-X` adapters (`<session_dir>/style_adapters/text_vocoder_adapter_<lang>_<dim>d.bpk`).
/// 3. Gates every language commit on finite loss, `post_anchor_ppl / pre_anchor_ppl <= max_anchor_ppl_ratio`,
///    `adapter_bytes <= 20 MiB`, `anchor_replay_ratio >= 0.50`, and `!engine_retention_rolled_back`.
///
/// Never writes to `ckpt_dir` (`data/checkpoints/`).
#[allow(clippy::too_many_arguments)]
pub fn consolidate_vocoder_style_adapters_in_sleep(
    style_state: &mut StyleRecastState,
    memory: &AssociativeMemory,
    ckpt_dir: &Path,
    data_root: &Path,
    session_dir: &Path,
    cfg: &SleepStyleConsolidationConfig,
    device: &Device,
) -> Result<SleepStyleConsolidationReport, WorkspaceError> {
    let prev_state = style_state.clone();
    let halting_langs_updated = style_state.consolidate_halting_in_sleep();

    let mut report = SleepStyleConsolidationReport {
        halting_langs_updated,
        min_anchor_replay_ratio: 1.0,
        max_anchor_ppl_ratio: 1.0,
        ..Default::default()
    };

    if cfg.engine_retention_rolled_back {
        *style_state = prev_state;
        style_state.rollback_count = style_state.rollback_count.saturating_add(1);
        report.any_rolled_back = true;
        return Ok(report);
    }

    let pending_langs = style_state.pending_recast_langs();
    let adapters_dir = session_dir.join(STYLE_ADAPTERS_DIRNAME);
    if pending_langs.is_empty() {
        let _ = style_state
            .halting_prefs
            .save_json(&session_dir.join(HALTING_PREFS_FILENAME));
        let _ = style_state.save_json(&session_dir.join(STYLE_RECAST_STATE_FILENAME));
        return Ok(report);
    }

    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();

    let bpe_path = ckpt_dir.join("text_vocoder_bpe.json");
    let voc_path = ckpt_dir.join(format!("text_vocoder_{}d.bpk", cfg.dim));
    let ctx_path = ckpt_dir.join(format!("contextual_text_{}d.bpk", cfg.dim));
    let bpe = ByteBpeTokenizer::load_json(&bpe_path)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let voc_cfg = TextVocoderConfig::load_or_default_for_ckpt(&voc_path, cfg.dim, bpe.vocab_size());
    let frozen_voc = TextVocoder::new(&voc_cfg, &infer_dev)
        .load_checkpoint(&voc_path)
        .map_err(|e| WorkspaceError::Store(format!("load frozen TextVocoder: {e}")))?;
    let voc_train = TextVocoder::new(&voc_cfg, &train_dev)
        .load_checkpoint(&voc_path)
        .map_err(|e| WorkspaceError::Store(format!("load frozen TextVocoder (train): {e}")))?;
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(cfg.dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| WorkspaceError::Store(format!("load frozen ContextualTextEncoder: {e}")))?;

    let (blocked_utts, _) = crate::dialogue_bench::dialogue_eval_dedup_terms();
    fs::create_dir_all(&adapters_dir)
        .map_err(|e| WorkspaceError::Store(format!("mkdir style_adapters failed: {e}")))?;

    let min_ratio = cfg.min_anchor_replay_ratio.max(MIN_ANCHOR_REPLAY_RATIO);
    let mut inject_left = cfg.inject_ppl_regression_once;

    for lang in pending_langs {
        let lt0 = Instant::now();
        let lang_id = lang_to_vocoder_id(&lang);
        let recast_pairs: Vec<StyleReplayPair> = style_state
            .recast_quarantine
            .iter()
            .filter(|e| e.lang == lang)
            .map(|e| StyleReplayPair {
                lang_id,
                prompt_context: e.prompt_context.clone(),
                target_text: e.preferred_phrasing.clone(),
            })
            .collect();
        if recast_pairs.is_empty() {
            continue;
        }
        // Ensure train_anchors.len() >= recast_pairs.len() so anchor_replay_ratio >= 0.50.
        let min_train_anchors = (recast_pairs.len() * 2).max(12);
        let wanted_train_anchors = cfg.max_train_anchors_per_lang.max(min_train_anchors);
        let wanted_total = wanted_train_anchors + cfg.val_anchors_per_lang;
        let all_anchors = load_external_anchor_pairs(data_root, &lang, wanted_total, &blocked_utts);
        let split_at = all_anchors.len().saturating_sub(cfg.val_anchors_per_lang);
        let (train_anchors, val_anchors) = if split_at >= recast_pairs.len() {
            (&all_anchors[..split_at], &all_anchors[split_at..])
        } else {
            let half = all_anchors.len() / 2;
            (&all_anchors[..half], &all_anchors[half..])
        };

        let total_replay = recast_pairs.len() + train_anchors.len();
        let anchor_replay_ratio = if total_replay > 0 {
            train_anchors.len() as f32 / total_replay as f32
        } else {
            0.0
        };
        report.min_anchor_replay_ratio = report.min_anchor_replay_ratio.min(anchor_replay_ratio);

        let adp_path = adapters_dir.join(format!("text_vocoder_adapter_{lang}_{}d.bpk", cfg.dim));
        let prev_adp_bytes: Option<Vec<u8>> = if adp_path.is_file() {
            fs::read(&adp_path).ok()
        } else {
            None
        };
        let adp_cfg = TextVocoderLangAdapterConfig {
            lang: lang.clone(),
            d_model: voc_cfg.d_model,
            n_layers: voc_cfg.n_layers,
            vocab_size: voc_cfg.vocab_size,
            rank: cfg.adapter_rank,
            lm_rank: cfg.adapter_lm_rank,
        };

        let recast_enc =
            encode_replay_examples(&recast_pairs, &ctx_enc, &bpe, memory, &voc_cfg, cfg.seed, &infer_dev)?;
        let train_anchor_enc = encode_replay_examples(
            train_anchors,
            &ctx_enc,
            &bpe,
            memory,
            &voc_cfg,
            cfg.seed.wrapping_add(17),
            &infer_dev,
        )?;
        let val_anchor_enc = encode_replay_examples(
            val_anchors,
            &ctx_enc,
            &bpe,
            memory,
            &voc_cfg,
            cfg.seed.wrapping_add(53),
            &infer_dev,
        )?;

        let existing_adp_infer = if adp_path.is_file() {
            TextVocoderLangAdapter::new(&adp_cfg, &infer_dev)
                .load_checkpoint(&adp_path)
                .ok()
        } else {
            None
        };

        let pre_recast_ppl = eval_adapter_masked_ppl(
            &frozen_voc,
            existing_adp_infer.as_ref(),
            &recast_enc,
            &voc_cfg,
            &infer_dev,
        )?;
        let pre_anchor_ppl = eval_adapter_masked_ppl(
            &frozen_voc,
            existing_adp_infer.as_ref(),
            &val_anchor_enc,
            &voc_cfg,
            &infer_dev,
        )?;

        let mut adapter = if adp_path.is_file() {
            TextVocoderLangAdapter::new(&adp_cfg, &train_dev)
                .load_checkpoint(&adp_path)
                .unwrap_or_else(|_| TextVocoderLangAdapter::new(&adp_cfg, &train_dev))
        } else {
            TextVocoderLangAdapter::new(&adp_cfg, &train_dev)
        };
        let adapter_bytes = adapter.ram_bytes_fp32();
        report.max_adapter_bytes = report.max_adapter_bytes.max(adapter_bytes);

        let mut mixed: Vec<&EncodedReplayExample> = Vec::with_capacity(
            recast_enc.len() + train_anchor_enc.len(),
        );
        // Upweight recasts mildly while keeping external anchors >= 50% of every epoch.
        mixed.extend(train_anchor_enc.iter());
        mixed.extend(recast_enc.iter());

        // `voc_train` lives on `train_dev` (autodiff) so tensors share context; only `adapter` is updated.
        let d = voc_cfg.slot_dim;
        let blk = voc_cfg.block_size.max(1);
        let mask_id = BPE_MASK_ID;
        let mut optim = AdamWConfig::new().with_weight_decay(5e-2).init();
        let ce = CrossEntropyLossConfig::new().init(&train_dev);
        let mut slot_mask_vec = vec![0.0f32; VOCODER_MAX_SLOTS];
        slot_mask_vec[0] = 1.0;

        let tmp_ckpt = adapters_dir.join(format!("text_vocoder_adapter_{lang}_{}d.cand.bpk", cfg.dim));
        let mut best_ckpt_bytes: Option<Vec<u8>> = None;
        let mut best_recast_ppl = pre_recast_ppl;

        for ep in 0..cfg.epochs.max(1) {
            let mut order: Vec<usize> = (0..mixed.len()).collect();
            let mut rng = cfg.seed.wrapping_add((ep as u64 + 1) * 7919);
            for i in (1..order.len()).rev() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let j = (rng as usize) % (i + 1);
                order.swap(i, j);
            }
            for &mi in &order {
                let ex = mixed[mi];
                let blocks = ex.target_tokens.len() / blk;
                for bi in 0..blocks {
                    let s = bi * blk;
                    let e = s + blk;
                    let m_slice = &ex.masked_tokens[s..e];
                    let t_slice = &ex.target_tokens[s..e];
                    let mut active_pos = Vec::new();
                    let mut active_tgt = Vec::new();
                    for (li, (&mt, &tt)) in m_slice.iter().zip(t_slice.iter()).enumerate() {
                        if mt == mask_id && tt != BPE_PAD_ID {
                            active_pos.push(li);
                            active_tgt.push(tt as i32);
                        }
                    }
                    if active_pos.is_empty() {
                        continue;
                    }
                    let prefix_len = s;
                    let mut seq_ids: Vec<i32> = Vec::with_capacity(prefix_len + blk);
                    seq_ids.extend(ex.target_tokens[..prefix_len].iter().map(|&v| v as i32));
                    seq_ids.extend(m_slice.iter().map(|&v| v as i32));
                    let seq_t = Tensor::<2, Int>::from_data(
                        TensorData::new(seq_ids, [1, prefix_len + blk]),
                        &train_dev,
                    );
                    let slots_t = Tensor::<3>::from_data(
                        TensorData::new(ex.slots_flat.clone(), [1, VOCODER_MAX_SLOTS, d]),
                        &train_dev,
                    );
                    let slot_mask_t = Tensor::<2>::from_data(
                        TensorData::new(slot_mask_vec.clone(), [1, VOCODER_MAX_SLOTS]),
                        &train_dev,
                    );
                    let cond_t = Tensor::<2>::from_data(
                        TensorData::new(ex.cond.to_vec(), [1, VOCODER_COND_DIM]),
                        &train_dev,
                    );
                    let copy_keys_t = Tensor::<3>::zeros([1, BPE_MAX_COPY_SLOTS, d], &train_dev);
                    let copy_mask_t = Tensor::<2>::zeros([1, BPE_MAX_COPY_SLOTS], &train_dev);

                    let (logits, _, _) = voc_train.forward_block_with_adapter(
                        seq_t,
                        prefix_len,
                        slots_t,
                        slot_mask_t,
                        cond_t,
                        copy_keys_t,
                        copy_mask_t,
                        &[ex.t_val],
                        Some(&adapter),
                    );
                    let [_, _, v] = logits.dims();
                    let flat = logits.reshape([blk, v]);
                    let pos_idx = Tensor::<1, Int>::from_data(
                        TensorData::new(
                            active_pos.iter().map(|&p| p as i32).collect(),
                            [active_pos.len()],
                        ),
                        &train_dev,
                    );
                    let sel_logits = flat.select(0, pos_idx);
                    let tgt_t = Tensor::<1, Int>::from_data(
                        TensorData::new(active_tgt.clone(), [active_tgt.len()]),
                        &train_dev,
                    );
                    let loss = ce.forward(sel_logits, tgt_t);
                    let grads = GradientsParams::from_grads(loss.backward(), &adapter);
                    adapter = optim.step(cfg.lr, adapter, grads);
                }
            }

            // Per-epoch validation check & best-checkpoint selection (`R-074`).
            if !inject_left {
                adapter
                    .save_checkpoint(&tmp_ckpt)
                    .map_err(|e| WorkspaceError::Store(format!("save epoch adapter: {e}")))?;
                let ep_infer = TextVocoderLangAdapter::new(&adp_cfg, &infer_dev)
                    .load_checkpoint(&tmp_ckpt)
                    .map_err(|e| WorkspaceError::Store(format!("reload epoch adapter: {e}")))?;
                let ep_anchor_ppl = eval_adapter_masked_ppl(
                    &frozen_voc,
                    Some(&ep_infer),
                    &val_anchor_enc,
                    &voc_cfg,
                    &infer_dev,
                )?;
                let ep_recast_ppl = eval_adapter_masked_ppl(
                    &frozen_voc,
                    Some(&ep_infer),
                    &recast_enc,
                    &voc_cfg,
                    &infer_dev,
                )?;
                let ep_ratio = if pre_anchor_ppl > 1e-6 {
                    ep_anchor_ppl / pre_anchor_ppl
                } else {
                    1.0
                };
                if ep_anchor_ppl.is_finite()
                    && ep_recast_ppl.is_finite()
                    && ep_ratio <= cfg.max_anchor_ppl_ratio
                    && ep_recast_ppl < best_recast_ppl
                {
                    best_recast_ppl = ep_recast_ppl;
                    best_ckpt_bytes = fs::read(&tmp_ckpt).ok();
                }
                if ep_ratio > cfg.max_anchor_ppl_ratio {
                    break;
                }
            }
        }

        // Restore best passing epoch checkpoint if available, else save final adapter.
        if let Some(ref bytes) = best_ckpt_bytes {
            fs::write(&tmp_ckpt, bytes)
                .map_err(|e| WorkspaceError::Store(format!("restore best adapter: {e}")))?;
        } else {
            adapter
                .save_checkpoint(&tmp_ckpt)
                .map_err(|e| WorkspaceError::Store(format!("save candidate adapter: {e}")))?;
        }
        let mut cand_infer = TextVocoderLangAdapter::new(&adp_cfg, &infer_dev)
            .load_checkpoint(&tmp_ckpt)
            .map_err(|e| WorkspaceError::Store(format!("reload candidate adapter: {e}")))?;

        if inject_left {
            inject_left = false;
            // Corrupt candidate adapter weights in-memory via a large ascent step to test rollback.
            let bad_cfg = TextVocoderLangAdapterConfig {
                lang: lang.clone(),
                d_model: voc_cfg.d_model,
                n_layers: voc_cfg.n_layers,
                vocab_size: voc_cfg.vocab_size,
                rank: cfg.adapter_rank,
                lm_rank: cfg.adapter_lm_rank,
            };
            let mut bad = TextVocoderLangAdapter::new(&bad_cfg, &train_dev);
            let bad_opt_ce = CrossEntropyLossConfig::new().init(&train_dev);
            let mut bad_opt = AdamWConfig::new().init();
            if let Some(ex) = val_anchor_enc.first() {
                let seq_t = Tensor::<2, Int>::from_data(
                    TensorData::new(
                        ex.masked_tokens[..blk].iter().map(|&v| v as i32).collect(),
                        [1, blk],
                    ),
                    &train_dev,
                );
                let slots_t = Tensor::<3>::from_data(
                    TensorData::new(ex.slots_flat.clone(), [1, VOCODER_MAX_SLOTS, d]),
                    &train_dev,
                );
                let slot_mask_t = Tensor::<2>::from_data(
                    TensorData::new(slot_mask_vec.clone(), [1, VOCODER_MAX_SLOTS]),
                    &train_dev,
                );
                let cond_t = Tensor::<2>::from_data(
                    TensorData::new(ex.cond.to_vec(), [1, VOCODER_COND_DIM]),
                    &train_dev,
                );
                let copy_keys_t = Tensor::<3>::zeros([1, BPE_MAX_COPY_SLOTS, d], &train_dev);
                let copy_mask_t = Tensor::<2>::zeros([1, BPE_MAX_COPY_SLOTS], &train_dev);
                let (logits, _, _) = voc_train.forward_block_with_adapter(
                    seq_t,
                    0,
                    slots_t,
                    slot_mask_t,
                    cond_t,
                    copy_keys_t,
                    copy_mask_t,
                    &[ex.t_val],
                    Some(&bad),
                );
                let [_, _, v] = logits.dims();
                let tgt = Tensor::<1, Int>::from_data(
                    TensorData::new(
                        ex.target_tokens[..blk].iter().map(|&x| x as i32).collect(),
                        [blk],
                    ),
                    &train_dev,
                );
                // Gradient ascent (`-loss`) with a huge step reliably explodes anchor PPL.
                let neg_loss = bad_opt_ce.forward(logits.reshape([blk, v]), tgt).neg();
                let grads = GradientsParams::from_grads(neg_loss.backward(), &bad);
                bad = bad_opt.step(2.0, bad, grads);
                let _ = bad.save_checkpoint(&tmp_ckpt);
                if let Ok(reloaded) = TextVocoderLangAdapter::new(&adp_cfg, &infer_dev)
                    .load_checkpoint(&tmp_ckpt)
                {
                    cand_infer = reloaded;
                }
            }
        }

        let post_recast_ppl = eval_adapter_masked_ppl(
            &frozen_voc,
            Some(&cand_infer),
            &recast_enc,
            &voc_cfg,
            &infer_dev,
        )?;
        let post_anchor_ppl = eval_adapter_masked_ppl(
            &frozen_voc,
            Some(&cand_infer),
            &val_anchor_enc,
            &voc_cfg,
            &infer_dev,
        )?;
        let anchor_ppl_ratio = if pre_anchor_ppl > 1e-6 {
            post_anchor_ppl / pre_anchor_ppl
        } else {
            1.0
        };
        report.max_anchor_ppl_ratio = report.max_anchor_ppl_ratio.max(anchor_ppl_ratio);

        let rollback_reason = if anchor_replay_ratio < min_ratio {
            Some(format!(
                "anchor_replay_ratio {anchor_replay_ratio:.3} < {min_ratio:.3}"
            ))
        } else if adapter_bytes > cfg.max_adapter_bytes {
            Some(format!(
                "adapter_bytes {adapter_bytes} > {}",
                cfg.max_adapter_bytes
            ))
        } else if !post_anchor_ppl.is_finite() || !post_recast_ppl.is_finite() {
            Some("non-finite perplexity".to_string())
        } else if anchor_ppl_ratio > cfg.max_anchor_ppl_ratio {
            Some(format!(
                "anchor_ppl_ratio {anchor_ppl_ratio:.4} > {:.4}",
                cfg.max_anchor_ppl_ratio
            ))
        } else {
            None
        };

        let (committed, rolled_back) = if rollback_reason.is_some() {
            let _ = fs::remove_file(&tmp_ckpt);
            if let Some(bytes) = prev_adp_bytes {
                let _ = fs::write(&adp_path, bytes);
            } else {
                let _ = fs::remove_file(&adp_path);
            }
            style_state.rollback_count = style_state.rollback_count.saturating_add(1);
            report.any_rolled_back = true;
            (false, true)
        } else {
            fs::rename(&tmp_ckpt, &adp_path)
                .map_err(|e| WorkspaceError::Store(format!("commit adapter failed: {e}")))?;
            adp_cfg
                .save_meta_for_ckpt(&adp_path)
                .map_err(|e| WorkspaceError::Store(format!("save adapter meta failed: {e}")))?;
            let n = recast_pairs.len();
            style_state.recast_quarantine.retain(|e| e.lang != lang);
            style_state.consolidated_recast_count =
                style_state.consolidated_recast_count.saturating_add(n);
            *style_state
                .adapter_updates_by_lang
                .entry(lang.clone())
                .or_insert(0) += 1;
            (true, false)
        };

        report.per_lang.push(LangStyleConsolidationReport {
            lang,
            recast_count: recast_pairs.len(),
            train_anchor_count: train_anchors.len(),
            val_anchor_count: val_anchors.len(),
            anchor_replay_ratio,
            pre_recast_ppl,
            post_recast_ppl,
            pre_anchor_ppl,
            post_anchor_ppl,
            anchor_ppl_ratio,
            adapter_bytes,
            adapter_path: committed.then(|| adp_path.to_string_lossy().into_owned()),
            committed,
            rolled_back,
            rollback_reason,
            elapsed_ms: lt0.elapsed().as_secs_f32() * 1000.0,
        });
    }

    let _ = style_state
        .halting_prefs
        .save_json(&session_dir.join(HALTING_PREFS_FILENAME));
    let _ = style_state.save_json(&session_dir.join(STYLE_RECAST_STATE_FILENAME));
    Ok(report)
}

/// Resolves the default `data/` root relative to the workspace.
pub fn style_adapters_dir_for_session(session_dir: &Path) -> PathBuf {
    session_dir.join(STYLE_ADAPTERS_DIRNAME)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m112_parse_en_pt_recasts_and_halting_directives_without_spurious_mints() {
        assert_eq!(
            parse_style_or_halting_directive("en", "Say it like: quartz stays very hard."),
            Some(StyleDirective::PhrasingRecast {
                preferred_phrasing: "quartz stays very hard.".to_string()
            })
        );
        assert_eq!(
            parse_style_or_halting_directive("pt", "Diga assim: o quartzo continua muito duro."),
            Some(StyleDirective::PhrasingRecast {
                preferred_phrasing: "o quartzo continua muito duro.".to_string()
            })
        );
        assert_eq!(
            parse_style_or_halting_directive("en", "Be brief."),
            Some(StyleDirective::HaltingPreference {
                mode: HaltingStyleMode::Concise
            })
        );
        assert_eq!(
            parse_style_or_halting_directive("pt", "Seja breve."),
            Some(StyleDirective::HaltingPreference {
                mode: HaltingStyleMode::Concise
            })
        );
        assert_eq!(
            parse_style_or_halting_directive("en", "Give more detail."),
            Some(StyleDirective::HaltingPreference {
                mode: HaltingStyleMode::Detailed
            })
        );
        assert_eq!(
            parse_style_or_halting_directive("pt", "Mais detalhes."),
            Some(StyleDirective::HaltingPreference {
                mode: HaltingStyleMode::Detailed
            })
        );
        // Normal questions/assertions must not match.
        assert_eq!(parse_style_or_halting_directive("en", "What is quartz?"), None);
        assert_eq!(parse_style_or_halting_directive("pt", "O que é quartzo?"), None);
        assert_eq!(parse_style_or_halting_directive("en", "A heron is a bird."), None);

        let mut state = StyleRecastState::default();
        let mut blocked = HashSet::new();
        blocked.insert("secret eval phrase here".to_string());
        assert!(!state.record_recast(
            "en",
            "Tell me.",
            "secret eval phrase here",
            "",
            vec![],
            1,
            &blocked
        ));
        assert_eq!(state.eval_rejected_count, 1);
        assert_eq!(state.recast_quarantine.len(), 0);
        assert!(state.record_recast(
            "en",
            "Explain basalt.",
            "Basalt is dense volcanic rock.",
            "",
            vec!["Basalt".into()],
            2,
            &blocked
        ));
        assert!(state.record_recast(
            "en",
            "Explain basalt.",
            "Basalt is dense volcanic rock.",
            "",
            vec!["Basalt".into()],
            3,
            &blocked
        ));
        assert_eq!(state.recast_quarantine.len(), 1);
        assert_eq!(state.recast_quarantine[0].corroborations, 2);
    }

    #[test]
    fn m112_halting_prefs_adapt_concise_vs_detailed_and_persist_across_restart() {
        let mut state = StyleRecastState::default();
        state.record_halting_feedback("en", HaltingStyleMode::Concise, 10);
        state.record_halting_feedback("pt", HaltingStyleMode::Detailed, 11);
        let updated = state.consolidate_halting_in_sleep();
        assert_eq!(updated, 2);
        assert_eq!(state.halting_prefs.effective_max_clauses("en", 3), 1);
        assert_eq!(state.halting_prefs.effective_max_clauses("pt", 3), 3);

        // Concise yields after 1 clause even if raw SpeakClause probability is higher.
        let act_en_0 = state
            .halting_prefs
            .apply_to_action_probs("en", 0, 0, [0.1, 0.5, 0.4]);
        assert_eq!(act_en_0, DirectorAction::SpeakClause);
        let act_en_1 = state
            .halting_prefs
            .apply_to_action_probs("en", 1, 1, [0.1, 0.7, 0.2]);
        assert_eq!(act_en_1, DirectorAction::Yield);

        // Detailed keeps speaking at clause 1.
        let act_pt_1 = state
            .halting_prefs
            .apply_to_action_probs("pt", 1, 1, [0.1, 0.45, 0.45]);
        assert_eq!(act_pt_1, DirectorAction::SpeakClause);

        let tmp = std::env::temp_dir().join(format!("m112_halting_test_{}.json", std::process::id()));
        state.save_json(&tmp).expect("save state");
        let loaded = StyleRecastState::load_json(&tmp).expect("load state");
        let _ = fs::remove_file(&tmp);
        assert_eq!(loaded.halting_prefs.mode_for("en"), HaltingStyleMode::Concise);
        assert_eq!(loaded.halting_prefs.mode_for("pt"), HaltingStyleMode::Detailed);
    }
}
