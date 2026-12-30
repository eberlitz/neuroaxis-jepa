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
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::optim::GradientsParams;
use burn::prelude::*;
use burn::tensor::{FloatDType, Int, TensorData, activation};
use neuroaxis_grounding::{
    init_fp32_master_adamw, sparse_cross_entropy_nll, RealizerBpeTokenizer, RealizerLoraConfig,
    RealizerLoraMeta, RealizerLoraPack, ThoughtRealizerMeta, ThoughtRealizerPrefixLM,
    REALIZER_OUT_ID, REALIZER_PAD_ID,
};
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
            adapter_rank: 8,
            adapter_lm_rank: 8,
            epochs: 2,
            batch_size: 4,
            lr: 1.5e-4,
            seed: 112,
            max_train_anchors_per_lang: 8,
            val_anchors_per_lang: 4,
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

fn resolve_style_realizer_trunk(ckpt_dir: &Path) -> Option<(PathBuf, PathBuf)> {
    let bpe = ckpt_dir.join("thought_realizer_bpe.json");
    if !bpe.is_file() {
        return None;
    }
    for cand in [
        "thought_realizer_136m_m138.bpk",
        "thought_realizer_136m.bpk",
        "thought_realizer_tiny.bpk",
    ] {
        let p = ckpt_dir.join(cand);
        if p.is_file() && p.with_extension("meta.json").is_file() {
            return Some((p, bpe));
        }
    }
    None
}

fn build_style_external_anchors(lang: &str) -> Vec<(String, String)> {
    match lang {
        "pt" => vec![
            (
                "(speak :v 2 :act answer :link start :lang \"pt\" :reg \"conversational\" :tone \"neutral\" (prop :pred \"is-a\" :subj \"cobre\" :obj \"metal\" :pol true :conf 0.92))".to_string(),
                "O cobre é um metal.".to_string(),
            ),
            (
                "(speak :v 2 :act answer :link start :lang \"pt\" :reg \"conversational\" :tone \"neutral\" (prop :pred \"has\" :subj \"granito\" :obj \"dureza\" :pol true :conf 0.90))".to_string(),
                "O granito apresenta alta dureza.".to_string(),
            ),
            (
                "(speak :v 2 :act explain-cause :link start :lang \"pt\" :reg \"conversational\" :tone \"neutral\" (causal :cause \"evaporacao\" :effect \"nuvem\"))".to_string(),
                "A evaporação forma nuvens.".to_string(),
            ),
            (
                "(speak :v 2 :act verify-polarity :link start :lang \"pt\" :reg \"conversational\" :tone \"certain\" :pol false (prop :pred \"is\" :subj \"vidro\" :obj \"liquido\" :pol false :conf 0.95))".to_string(),
                "Não, o vidro não é um líquido.".to_string(),
            ),
            (
                "(speak :v 2 :act answer :link start :lang \"pt\" :reg \"conversational\" :tone \"neutral\" (prop :pred \"located-in\" :subj \"coral\" :obj \"oceano\" :pol true :conf 0.91))".to_string(),
                "O coral fica no oceano.".to_string(),
            ),
            (
                "(speak :v 2 :act answer :link start :lang \"pt\" :reg \"conversational\" :tone \"neutral\" (prop :pred \"used-for\" :subj \"bussola\" :obj \"orientacao\" :pol true :conf 0.93))".to_string(),
                "A bússola serve para orientação.".to_string(),
            ),
        ],
        "es" => vec![
            (
                "(speak :v 2 :act answer :link start :lang \"es\" :reg \"conversational\" :tone \"neutral\" (prop :pred \"is-a\" :subj \"cobre\" :obj \"metal\" :pol true :conf 0.92))".to_string(),
                "El cobre es un metal.".to_string(),
            ),
            (
                "(speak :v 2 :act answer :link start :lang \"es\" :reg \"conversational\" :tone \"neutral\" (prop :pred \"located-in\" :subj \"coral\" :obj \"oceano\" :pol true :conf 0.91))".to_string(),
                "El coral se encuentra en el océano.".to_string(),
            ),
            (
                "(speak :v 2 :act explain-cause :link start :lang \"es\" :reg \"conversational\" :tone \"neutral\" (causal :cause \"evaporacion\" :effect \"nube\"))".to_string(),
                "La evaporación produce nubes.".to_string(),
            ),
            (
                "(speak :v 2 :act verify-polarity :link start :lang \"es\" :reg \"conversational\" :tone \"certain\" :pol false (prop :pred \"is\" :subj \"vidrio\" :obj \"liquido\" :pol false :conf 0.95))".to_string(),
                "No, el vidrio no es un líquido.".to_string(),
            ),
        ],
        "de" => vec![
            (
                "(speak :v 2 :act answer :link start :lang \"de\" :reg \"conversational\" :tone \"neutral\" (prop :pred \"is-a\" :subj \"kupfer\" :obj \"metall\" :pol true :conf 0.92))".to_string(),
                "Kupfer ist ein Metall.".to_string(),
            ),
            (
                "(speak :v 2 :act answer :link start :lang \"de\" :reg \"conversational\" :tone \"neutral\" (prop :pred \"located-in\" :subj \"koralle\" :obj \"ozean\" :pol true :conf 0.91))".to_string(),
                "Die Koralle lebt im Ozean.".to_string(),
            ),
            (
                "(speak :v 2 :act explain-cause :link start :lang \"de\" :reg \"conversational\" :tone \"neutral\" (causal :cause \"verdunstung\" :effect \"wolke\"))".to_string(),
                "Verdunstung bildet Wolken.".to_string(),
            ),
            (
                "(speak :v 2 :act verify-polarity :link start :lang \"de\" :reg \"conversational\" :tone \"certain\" :pol false (prop :pred \"is\" :subj \"glas\" :obj \"flussigkeit\" :pol false :conf 0.95))".to_string(),
                "Nein, Glas ist keine Flüssigkeit.".to_string(),
            ),
        ],
        _ => vec![
            (
                "(speak :v 2 :act answer :link start :lang \"en\" :reg \"conversational\" :tone \"neutral\" (prop :pred \"is-a\" :subj \"copper\" :obj \"metal\" :pol true :conf 0.92))".to_string(),
                "Copper is a metal.".to_string(),
            ),
            (
                "(speak :v 2 :act answer :link start :lang \"en\" :reg \"conversational\" :tone \"neutral\" (prop :pred \"has\" :subj \"granite\" :obj \"hardness\" :pol true :conf 0.90))".to_string(),
                "Granite has high hardness.".to_string(),
            ),
            (
                "(speak :v 2 :act explain-cause :link start :lang \"en\" :reg \"conversational\" :tone \"neutral\" (causal :cause \"evaporation\" :effect \"cloud\"))".to_string(),
                "Evaporation forms clouds.".to_string(),
            ),
            (
                "(speak :v 2 :act verify-polarity :link start :lang \"en\" :reg \"conversational\" :tone \"certain\" :pol false (prop :pred \"is\" :subj \"glass\" :obj \"liquid\" :pol false :conf 0.95))".to_string(),
                "No, glass is not a liquid.".to_string(),
            ),
            (
                "(speak :v 2 :act answer :link start :lang \"en\" :reg \"conversational\" :tone \"neutral\" (prop :pred \"located-in\" :subj \"coral\" :obj \"ocean\" :pol true :conf 0.91))".to_string(),
                "Coral lives in the ocean.".to_string(),
            ),
            (
                "(speak :v 2 :act answer :link start :lang \"en\" :reg \"conversational\" :tone \"neutral\" (prop :pred \"used-for\" :subj \"compass\" :obj \"navigation\" :pol true :conf 0.93))".to_string(),
                "A compass is used for navigation.".to_string(),
            ),
        ],
    }
}

fn recast_entry_to_ir_pair(entry: &StyleRecastEntry) -> (String, String) {
    let trimmed_ctx = entry.prompt_context.trim();
    let ir_sexpr = if trimmed_ctx.starts_with("(speak") || trimmed_ctx.starts_with("(thought") {
        trimmed_ctx.to_string()
    } else {
        let subj = entry
            .required_spans
            .first()
            .cloned()
            .unwrap_or_else(|| "topic".to_string());
        let obj = entry
            .required_spans
            .get(1)
            .cloned()
            .unwrap_or_else(|| "property".to_string());
        format!(
            "(speak :v 2 :act answer :link start :lang \"{}\" :reg \"conversational\" :tone \"neutral\" (prop :pred \"is-a\" :subj \"{}\" :obj \"{}\" :pol true :conf 0.90))",
            entry.lang,
            subj.replace('"', ""),
            obj.replace('"', "")
        )
    };
    (ir_sexpr, entry.preferred_phrasing.trim().to_string())
}

fn eval_pairs_ppl_direct(
    trunk: &ThoughtRealizerPrefixLM,
    lora: Option<&RealizerLoraPack>,
    pairs: &[(Vec<u16>, usize)],
    vocab_size: usize,
    device: &Device,
) -> Result<f32, WorkspaceError> {
    if pairs.is_empty() {
        return Ok(1.0);
    }
    let mut sum_nll = 0.0f32;
    let mut count = 0usize;
    for (toks, p_len) in pairs {
        let l = toks.len();
        if l < 2 || *p_len + 1 >= l {
            continue;
        }
        let in_ids: Vec<i32> = toks[..l - 1].iter().map(|&t| t as i32).collect();
        let mut valid_pos = Vec::new();
        let mut valid_tgt = Vec::new();
        for (idx, &t) in toks[1..].iter().enumerate() {
            if idx >= *p_len && t != REALIZER_PAD_ID {
                valid_pos.push(idx as i32);
                valid_tgt.push(t as i32);
            }
        }
        if valid_pos.is_empty() {
            continue;
        }
        let inp_t = Tensor::<2, Int>::from_data(TensorData::new(in_ids, [1, l - 1]), device);
        let logits = trunk.forward_logits(inp_t, &[*p_len], None, lora);
        let flat_logits = logits.reshape([l - 1, vocab_size]).cast(FloatDType::F32);
        let idx_t =
            Tensor::<1, Int>::from_data(TensorData::new(valid_pos.clone(), [valid_pos.len()]), device);
        let tgt_t = Tensor::<2, Int>::from_data(
            TensorData::new(valid_tgt, [valid_pos.len(), 1]),
            device,
        );
        let n_tok = valid_pos.len();
        let nll_sum: f32 = sparse_cross_entropy_nll(flat_logits.select(0, idx_t), tgt_t)
            .sum()
            .try_into_data()
            .map_err(|e| WorkspaceError::Store(format!("eval nll: {e:?}")))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(format!("eval nll vec: {e:?}")))?
            .first()
            .copied()
            .unwrap_or(0.0);
        if !nll_sum.is_finite() {
            return Ok(f32::INFINITY);
        }
        sum_nll += nll_sum;
        count += n_tok;
    }
    if count == 0 {
        return Ok(1.0);
    }
    Ok((sum_nll / count as f32).clamp(-20.0, 20.0).exp())
}

/// Runs `M112` sleep-time style consolidation: updates `DiscourseDirectorHaltingPrefs` and,
/// when a `ThoughtRealizerPrefixLM` trunk checkpoint is available in `ckpt_dir`, replays
/// quarantined phrasing recasts mixed with `>= 50%` external anchors (`R-075`) into per-session
/// `RealizerLoraPack` adapters (`session_dir/style_adapters/realizer_lora_<lang>.bpk`) under
/// `SleepRetentionGate` atomic rollback (`max_anchor_ppl_ratio`).
pub fn consolidate_style_in_sleep_with_ckpt(
    style_state: &mut StyleRecastState,
    ckpt_dir: Option<&Path>,
    session_dir: &Path,
    cfg: &SleepStyleConsolidationConfig,
) -> Result<(SleepStyleConsolidationReport, Vec<(String, RealizerLoraPack)>), WorkspaceError> {
    let prev_state = style_state.clone();
    let halting_langs_updated = style_state.consolidate_halting_in_sleep();
    let min_ratio_floor = cfg.min_anchor_replay_ratio.max(MIN_ANCHOR_REPLAY_RATIO);
    let mut report = SleepStyleConsolidationReport {
        per_lang: Vec::new(),
        halting_langs_updated,
        any_rolled_back: false,
        min_anchor_replay_ratio: 1.0,
        max_anchor_ppl_ratio: 1.0,
        max_adapter_bytes: 0,
    };
    if cfg.engine_retention_rolled_back {
        *style_state = prev_state;
        style_state.rollback_count = style_state.rollback_count.saturating_add(1);
        report.any_rolled_back = true;
        return Ok((report, Vec::new()));
    }

    let mut committed_packs: Vec<(String, RealizerLoraPack)> = Vec::new();
    let pending_langs = style_state.pending_recast_langs();
    if !pending_langs.is_empty() {
        if let Some((trunk_path, bpe_path)) = ckpt_dir.and_then(resolve_style_realizer_trunk) {
            let base_dev = Device::flex();
            let ad_dev = base_dev.clone().autodiff();
            let meta = ThoughtRealizerMeta::load_for_ckpt(&trunk_path)
                .map_err(|e| WorkspaceError::Store(e.to_string()))?;
            let bpe = RealizerBpeTokenizer::load_json(&bpe_path)
                .map_err(|e| WorkspaceError::Store(e.to_string()))?;
            let trunk = ThoughtRealizerPrefixLM::new(&meta.config, &base_dev)
                .load_checkpoint(&trunk_path)
                .map_err(|e| WorkspaceError::Store(e.to_string()))?
                .no_grad()
                .to_device(&ad_dev);
            let rank = cfg.adapter_rank.clamp(2, 32);
            let alpha = (rank * 2) as f32;
            let lora_cfg = RealizerLoraConfig::for_model(&meta.config, rank, alpha);
            let adapters_dir = style_adapters_dir_for_session(session_dir);
            fs::create_dir_all(&adapters_dir)
                .map_err(|e| WorkspaceError::Store(format!("mkdir style_adapters: {e}")))?;

            let mut completed_langs: HashSet<String> = HashSet::new();
            for lang in pending_langs {
                let t0 = Instant::now();
                let recasts: Vec<StyleRecastEntry> = style_state
                    .recast_quarantine
                    .iter()
                    .filter(|e| e.lang == lang)
                    .cloned()
                    .collect();
                if recasts.is_empty() {
                    continue;
                }
                let raw_anchors = build_style_external_anchors(&lang);
                let val_take = cfg.val_anchors_per_lang.min(raw_anchors.len()).max(1);
                let val_raw = &raw_anchors[..val_take];

                // Enforce >= 50% (`min_ratio_floor`) external anchor share in training mixture (`R-075`).
                let min_needed_anchors = ((recasts.len() as f32 * min_ratio_floor)
                    / (1.0 - min_ratio_floor).max(0.05))
                .ceil() as usize;
                let target_anchor_count = min_needed_anchors
                    .max(recasts.len())
                    .min(cfg.max_train_anchors_per_lang.max(recasts.len()));

                let encode_checked = |ir_s: &str, tgt_s: &str| -> Option<(Vec<u16>, usize)> {
                    let (toks, p_len) = bpe.encode_pair(ir_s, tgt_s);
                    (toks.len() <= meta.config.max_seq_len.min(512) && p_len + 2 < toks.len())
                        .then_some((toks, p_len))
                };

                let recast_pairs: Vec<(Vec<u16>, usize)> = recasts
                    .iter()
                    .map(recast_entry_to_ir_pair)
                    .filter_map(|(ir_s, tgt_s)| encode_checked(&ir_s, &tgt_s))
                    .collect();
                let val_pairs: Vec<(Vec<u16>, usize)> = val_raw
                    .iter()
                    .filter_map(|(ir_s, tgt_s)| encode_checked(ir_s, tgt_s))
                    .collect();
                if recast_pairs.is_empty() || val_pairs.is_empty() {
                    continue;
                }
                let mut train_anchor_pairs: Vec<(Vec<u16>, usize)> = Vec::new();
                for i in 0..target_anchor_count {
                    let (ir_s, tgt_s) = &raw_anchors[i % raw_anchors.len()];
                    if let Some(enc) = encode_checked(ir_s, tgt_s) {
                        train_anchor_pairs.push(enc);
                    }
                }
                if train_anchor_pairs.is_empty() {
                    continue;
                }
                let replay_ratio = train_anchor_pairs.len() as f32
                    / (train_anchor_pairs.len() + recast_pairs.len()) as f32;
                report.min_anchor_replay_ratio = report.min_anchor_replay_ratio.min(replay_ratio);

                let final_path = adapters_dir.join(format!("realizer_lora_{lang}.bpk"));
                let mut lora = if final_path.is_file() {
                    RealizerLoraPack::new(&lora_cfg, &base_dev)
                        .load_checkpoint(&final_path)
                        .unwrap_or_else(|_| RealizerLoraPack::new(&lora_cfg, &base_dev))
                        .valid()
                        .to_device(&ad_dev)
                        .train()
                } else {
                    RealizerLoraPack::new(&lora_cfg, &ad_dev)
                };

                let v_size = meta.config.vocab_size;
                let pre_recast_ppl =
                    eval_pairs_ppl_direct(&trunk, Some(&lora), &recast_pairs, v_size, &ad_dev)?;
                let pre_anchor_ppl =
                    eval_pairs_ppl_direct(&trunk, Some(&lora), &val_pairs, v_size, &ad_dev)?;

                // Interleave external anchors & quarantined recasts so gradients stay anchored.
                let mut schedule: Vec<&(Vec<u16>, usize)> =
                    Vec::with_capacity(train_anchor_pairs.len() + recast_pairs.len());
                let max_len = train_anchor_pairs.len().max(recast_pairs.len());
                for i in 0..max_len {
                    if let Some(a) = train_anchor_pairs.get(i) {
                        schedule.push(a);
                    }
                    if let Some(r) = recast_pairs.get(i) {
                        schedule.push(r);
                    }
                }

                let mut opt = init_fp32_master_adamw(
                    0.01,
                    Some(burn::grad_clipping::GradientClippingConfig::Norm(1.0)),
                );
                for _ep in 0..cfg.epochs.max(1) {
                    for (toks, p_len) in &schedule {
                        let l = toks.len();
                        let in_ids: Vec<i32> = toks[..l - 1].iter().map(|&t| t as i32).collect();
                        let mut valid_pos = Vec::new();
                        let mut valid_tgt = Vec::new();
                        for (idx, &t) in toks[1..].iter().enumerate() {
                            if idx >= *p_len && t != REALIZER_PAD_ID {
                                valid_pos.push(idx as i32);
                                valid_tgt.push(t as i32);
                            }
                        }
                        if valid_pos.is_empty() {
                            continue;
                        }
                        let inp_t =
                            Tensor::<2, Int>::from_data(TensorData::new(in_ids, [1, l - 1]), &ad_dev);
                        let logits = trunk.forward_logits(inp_t, &[*p_len], None, Some(&lora));
                        let flat_logits = logits.reshape([l - 1, v_size]).cast(FloatDType::F32);
                        let idx_t = Tensor::<1, Int>::from_data(
                            TensorData::new(valid_pos.clone(), [valid_pos.len()]),
                            &ad_dev,
                        );
                        let tgt_t = Tensor::<2, Int>::from_data(
                            TensorData::new(valid_tgt, [valid_pos.len(), 1]),
                            &ad_dev,
                        );
                        let loss =
                            sparse_cross_entropy_nll(flat_logits.select(0, idx_t), tgt_t).mean();
                        let grads = loss.backward();
                        let gp = GradientsParams::from_grads(grads, &lora);
                        lora = opt.step(cfg.lr, lora, gp);
                    }
                }

                if cfg.inject_ppl_regression_once {
                    // Force a deterministic SwiGLU rectifier shift toward `REALIZER_PAD_ID` (`0`),
                    // splitting `+v` and `-v` into disjoint `d_ff` halves before `SiLU` so every
                    // token shifts positively toward `pad_emb` and triggers the PPL rollback gate.
                    lora.scale = 4.0;
                    let d_m = meta.config.d_model;
                    let pad_emb = trunk
                        .token_embed
                        .weight
                        .val()
                        .slice([0..1, 0..d_m])
                        .cast(FloatDType::F32);
                    if let Some(layer) = lora.layers.last_mut() {
                        let [ga_r0, ga_r1] = layer.gate.a.weight.dims();
                        let mut ga_data = vec![0.0f32; ga_r0 * ga_r1];
                        for i in 0..ga_r0 {
                            let sign = if i % 2 == 0 { 1.0f32 } else { -0.7f32 };
                            ga_data[i * ga_r1] = sign;
                            if ga_r1 > 1 {
                                ga_data[i * ga_r1 + 1] = -sign;
                            }
                        }
                        let ga_t =
                            Tensor::<2>::from_data(TensorData::new(ga_data, [ga_r0, ga_r1]), &ad_dev);
                        layer.gate.a.weight = burn::module::Param::from_tensor(ga_t.clone());
                        layer.up.a.weight = burn::module::Param::from_tensor(ga_t);

                        let [gb_r0, gb_r1] = layer.gate.b.weight.dims();
                        let mut gb_data = vec![0.0f32; gb_r0 * gb_r1];
                        let half_ff = (gb_r1 / 2).max(1);
                        gb_data[..half_ff].fill(4.0);
                        if gb_r0 > 1 {
                            gb_data[gb_r1 + half_ff..2 * gb_r1].fill(4.0);
                        }
                        let gb_t =
                            Tensor::<2>::from_data(TensorData::new(gb_data, [gb_r0, gb_r1]), &ad_dev);
                        layer.gate.b.weight = burn::module::Param::from_tensor(gb_t.clone());
                        layer.up.b.weight = burn::module::Param::from_tensor(gb_t);

                        let da_dims = layer.down.a.weight.dims();
                        layer.down.a.weight =
                            burn::module::Param::from_tensor(Tensor::<2>::full(da_dims, 1.0, &ad_dev));
                        let [db_r0, db_r1] = layer.down.b.weight.dims();
                        let db_t = if db_r1 == d_m {
                            pad_emb.clone().repeat_dim(0, db_r0) * 16.0
                        } else {
                            pad_emb.clone().transpose().repeat_dim(1, db_r1) * 16.0
                        };
                        layer.down.b.weight = burn::module::Param::from_tensor(db_t);
                    }
                }

                let post_recast_ppl =
                    eval_pairs_ppl_direct(&trunk, Some(&lora), &recast_pairs, v_size, &ad_dev)?;
                let post_anchor_ppl =
                    eval_pairs_ppl_direct(&trunk, Some(&lora), &val_pairs, v_size, &ad_dev)?;
                let anchor_ppl_ratio = if pre_anchor_ppl > 1e-6 {
                    post_anchor_ppl / pre_anchor_ppl
                } else {
                    1.0
                };
                report.max_anchor_ppl_ratio = report.max_anchor_ppl_ratio.max(anchor_ppl_ratio);

                let tmp_path = adapters_dir.join(format!("realizer_lora_{lang}.bpk.tmp"));
                lora.save_checkpoint(&tmp_path)
                    .map_err(|e| WorkspaceError::Store(format!("save tmp style lora: {e}")))?;
                let adapter_bytes = fs::metadata(&tmp_path).map(|m| m.len() as usize).unwrap_or(0);
                report.max_adapter_bytes = report.max_adapter_bytes.max(adapter_bytes);

                let mut rollback_reason: Option<String> = None;
                if replay_ratio + 1e-5 < min_ratio_floor {
                    rollback_reason = Some(format!(
                        "anchor replay ratio {replay_ratio:.3} < floor {min_ratio_floor:.3}"
                    ));
                } else if !anchor_ppl_ratio.is_finite() || anchor_ppl_ratio > cfg.max_anchor_ppl_ratio
                {
                    rollback_reason = Some(format!(
                        "anchor PPL ratio {anchor_ppl_ratio:.4} > gate {:.4}",
                        cfg.max_anchor_ppl_ratio
                    ));
                } else if adapter_bytes > cfg.max_adapter_bytes {
                    rollback_reason = Some(format!(
                        "adapter size {adapter_bytes} B > cap {} B",
                        cfg.max_adapter_bytes
                    ));
                }

                let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
                if let Some(reason) = rollback_reason {
                    let _ = fs::remove_file(&tmp_path);
                    style_state.rollback_count = style_state.rollback_count.saturating_add(1);
                    report.any_rolled_back = true;
                    report.per_lang.push(LangStyleConsolidationReport {
                        lang,
                        recast_count: recast_pairs.len(),
                        train_anchor_count: train_anchor_pairs.len(),
                        val_anchor_count: val_pairs.len(),
                        anchor_replay_ratio: replay_ratio,
                        pre_recast_ppl,
                        post_recast_ppl,
                        pre_anchor_ppl,
                        post_anchor_ppl,
                        anchor_ppl_ratio,
                        adapter_bytes,
                        adapter_path: None,
                        committed: false,
                        rolled_back: true,
                        rollback_reason: Some(reason),
                        elapsed_ms,
                    });
                } else {
                    fs::rename(&tmp_path, &final_path)
                        .map_err(|e| WorkspaceError::Store(format!("commit style lora: {e}")))?;
                    let lmeta = RealizerLoraMeta {
                        version: 1,
                        lang_tag: lang.clone(),
                        param_count: lora.num_params(),
                        config: lora_cfg.clone(),
                        source_note: format!(
                            "M112 sleep style LoRA for {lang}, recasts={}, anchors={}",
                            recast_pairs.len(),
                            train_anchor_pairs.len()
                        ),
                    };
                    let _ = lmeta.save_for_ckpt(&final_path);
                    let clean_pack = RealizerLoraPack::new(&lora_cfg, &base_dev)
                        .load_checkpoint(&final_path)
                        .map_err(|e| WorkspaceError::Store(format!("reload style lora: {e}")))?;
                    committed_packs.push((lang.clone(), clean_pack));
                    completed_langs.insert(lang.clone());
                    style_state.consolidated_recast_count = style_state
                        .consolidated_recast_count
                        .saturating_add(recast_pairs.len());
                    *style_state
                        .adapter_updates_by_lang
                        .entry(lang.clone())
                        .or_insert(0) += 1;
                    report.per_lang.push(LangStyleConsolidationReport {
                        lang,
                        recast_count: recast_pairs.len(),
                        train_anchor_count: train_anchor_pairs.len(),
                        val_anchor_count: val_pairs.len(),
                        anchor_replay_ratio: replay_ratio,
                        pre_recast_ppl,
                        post_recast_ppl,
                        pre_anchor_ppl,
                        post_anchor_ppl,
                        anchor_ppl_ratio,
                        adapter_bytes,
                        adapter_path: Some(final_path.display().to_string()),
                        committed: true,
                        rolled_back: false,
                        rollback_reason: None,
                        elapsed_ms,
                    });
                }
            }
            if !completed_langs.is_empty() {
                style_state
                    .recast_quarantine
                    .retain(|e| !completed_langs.contains(&e.lang));
            }
        }
    }

    let _ = style_state
        .halting_prefs
        .save_json(&session_dir.join(HALTING_PREFS_FILENAME));
    let _ = style_state.save_json(&session_dir.join(STYLE_RECAST_STATE_FILENAME));
    Ok((report, committed_packs))
}

/// Runs `M112` sleep-time style consolidation without an explicit trunk directory.
pub fn consolidate_style_in_sleep(
    style_state: &mut StyleRecastState,
    session_dir: &Path,
    cfg: &SleepStyleConsolidationConfig,
) -> Result<SleepStyleConsolidationReport, WorkspaceError> {
    consolidate_style_in_sleep_with_ckpt(style_state, None, session_dir, cfg).map(|(rep, _)| rep)
}

/// Resolves the default `data/` root relative to the workspace.
pub fn style_adapters_dir_for_session(session_dir: &Path) -> PathBuf {
    session_dir.join(STYLE_ADAPTERS_DIRNAME)
}

// ---------------------------------------------------------------------------
// M143-4 (R-378): Likelihood-Locked `Antidoom` FTPO Sleep LoRA Guardrail
// ---------------------------------------------------------------------------

/// Configuration for pinpoint token-level likelihood-locked FTPO (`M143-4`, `R-378`, `arXiv:2410.08847`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FtpoTrainConfig {
    pub rank: usize,
    pub alpha: f32,
    pub beta: f32,
    /// Mandatory positive-anchor NLL lock preventing token-DPO likelihood displacement (`R-378`).
    pub nll_anchor_alpha: f32,
    pub kl_weight: f32,
    /// Maximum allowed embedding cosine similarity between `y+` and `y-` (`CHES` filter).
    pub ches_max_cos: f32,
    pub epochs: usize,
    pub lr: f64,
    pub min_anchor_replay_ratio: f32,
    pub max_anchor_ppl_ratio: f32,
    pub max_adapter_bytes: usize,
    pub use_cpu_flex: bool,
    pub inject_ppl_regression_once: bool,
}

impl Default for FtpoTrainConfig {
    fn default() -> Self {
        Self {
            rank: 8,
            alpha: 16.0,
            beta: 0.2,
            nll_anchor_alpha: 0.5,
            kl_weight: 0.05,
            ches_max_cos: 0.85,
            epochs: 3,
            lr: 1e-4,
            min_anchor_replay_ratio: MIN_ANCHOR_REPLAY_RATIO,
            max_anchor_ppl_ratio: DEFAULT_MAX_ANCHOR_PPL_RATIO,
            max_adapter_bytes: MAX_STYLE_ADAPTER_BYTES,
            use_cpu_flex: true,
            inject_ppl_regression_once: false,
        }
    }
}

/// Summary report emitted by [`train_ftpo_guardrail_lora`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FtpoTrainReport {
    pub input_examples: usize,
    pub kept_examples: usize,
    pub filtered_high_ches: usize,
    pub filtered_invalid: usize,
    pub anchor_replay_count: usize,
    pub anchor_replay_ratio: f32,
    pub pre_anchor_ppl: f32,
    pub post_anchor_ppl: f32,
    pub anchor_ppl_ratio: f32,
    pub pre_fail_pos_margin: f32,
    pub post_fail_pos_margin: f32,
    pub mean_pos_logp_delta: f32,
    pub adapter_bytes: usize,
    pub committed: bool,
    pub rolled_back: bool,
    pub rollback_reason: Option<String>,
    pub elapsed_ms: f32,
}

/// Cosine similarity between two token embedding rows from the frozen trunk (`CHES` proxy).
pub fn ches_token_cosine(emb_table: &[f32], d_model: usize, tok_a: u16, tok_b: u16) -> f32 {
    let a0 = tok_a as usize * d_model;
    let b0 = tok_b as usize * d_model;
    if d_model == 0 || a0 + d_model > emb_table.len() || b0 + d_model > emb_table.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..d_model {
        let va = emb_table[a0 + i] as f64;
        let vb = emb_table[b0 + i] as f64;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    let den = (na * nb).sqrt();
    if den <= 1e-12 {
        0.0
    } else {
        (dot / den) as f32
    }
}

fn stable_softplus_1d(x: Tensor<1>) -> Tensor<1> {
    // softplus(x) = relu(x) + ln(1 + exp(-|x|)) — overflow-safe across all Burn backends.
    let rx = activation::relu(x.clone());
    let neg_abs = x.abs().neg();
    rx + neg_abs.exp().log1p()
}

fn build_ftpo_input_seq(
    ex: &crate::thought_realizer::FtpoFailureExample,
    vocab_size: usize,
) -> Option<(Vec<i32>, usize, u16, u16)> {
    if ex.prefix_ids.is_empty() || ex.fail_pos > ex.output_ids.len() {
        return None;
    }
    let &y_pos = ex.preferred_token_ids.first()?;
    let y_neg = ex.rejected_token_id;
    if y_pos == y_neg
        || y_pos == REALIZER_PAD_ID
        || y_neg == REALIZER_PAD_ID
        || (y_pos as usize) >= vocab_size
        || (y_neg as usize) >= vocab_size
    {
        return None;
    }
    let p_len = ex.prefix_ids.len();
    let mut seq = Vec::with_capacity(p_len + 1 + ex.fail_pos);
    for &t in &ex.prefix_ids {
        seq.push(t as i32);
    }
    seq.push(REALIZER_OUT_ID as i32);
    for &t in &ex.output_ids[..ex.fail_pos] {
        seq.push(t as i32);
    }
    Some((seq, p_len, y_pos, y_neg))
}

fn eval_ftpo_margin_and_pos_logp(
    trunk: &ThoughtRealizerPrefixLM,
    lora: Option<&RealizerLoraPack>,
    items: &[(Vec<i32>, usize, u16, u16)],
    vocab_size: usize,
    device: &Device,
) -> Result<(f32, f32), WorkspaceError> {
    if items.is_empty() {
        return Ok((0.0, 0.0));
    }
    let mut sum_margin = 0.0f32;
    let mut sum_pos_lp = 0.0f32;
    for (seq, p_len, y_pos, y_neg) in items {
        let l = seq.len();
        let inp_t = Tensor::<2, Int>::from_data(TensorData::new(seq.clone(), [1, l]), device);
        let logits = trunk
            .forward_logits(inp_t, &[*p_len], None, lora)
            .slice([0..1, (l - 1)..l, 0..vocab_size])
            .reshape([vocab_size])
            .cast(FloatDType::F32);
        let log_p = activation::log_softmax(logits, 0)
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(format!("read ftpo log_p: {e:?}")))?;
        let lp_pos = log_p[*y_pos as usize];
        let lp_neg = log_p[*y_neg as usize];
        sum_margin += lp_pos - lp_neg;
        sum_pos_lp += lp_pos;
    }
    let n = items.len() as f32;
    Ok((sum_margin / n, sum_pos_lp / n))
}

fn apply_ppl_regression_shift(
    trunk: &ThoughtRealizerPrefixLM,
    lora: &mut RealizerLoraPack,
    d_model: usize,
    device: &Device,
) {
    lora.scale = 4.0;
    let pad_emb = trunk
        .token_embed
        .weight
        .val()
        .slice([0..1, 0..d_model])
        .cast(FloatDType::F32);
    if let Some(layer) = lora.layers.last_mut() {
        let [ga_r0, ga_r1] = layer.gate.a.weight.dims();
        let mut ga_data = vec![0.0f32; ga_r0 * ga_r1];
        for i in 0..ga_r0 {
            let sign = if i % 2 == 0 { 1.0f32 } else { -0.7f32 };
            ga_data[i * ga_r1] = sign;
            if ga_r1 > 1 {
                ga_data[i * ga_r1 + 1] = -sign;
            }
        }
        let ga_t = Tensor::<2>::from_data(TensorData::new(ga_data, [ga_r0, ga_r1]), device);
        layer.gate.a.weight = burn::module::Param::from_tensor(ga_t.clone());
        layer.up.a.weight = burn::module::Param::from_tensor(ga_t);

        let [gb_r0, gb_r1] = layer.gate.b.weight.dims();
        let mut gb_data = vec![0.0f32; gb_r0 * gb_r1];
        let half_ff = (gb_r1 / 2).max(1);
        gb_data[..half_ff].fill(4.0);
        if gb_r0 > 1 {
            gb_data[gb_r1 + half_ff..2 * gb_r1].fill(4.0);
        }
        let gb_t = Tensor::<2>::from_data(TensorData::new(gb_data, [gb_r0, gb_r1]), device);
        layer.gate.b.weight = burn::module::Param::from_tensor(gb_t.clone());
        layer.up.b.weight = burn::module::Param::from_tensor(gb_t);

        let da_dims = layer.down.a.weight.dims();
        layer.down.a.weight = burn::module::Param::from_tensor(Tensor::<2>::full(da_dims, 1.0, device));
        let [db_r0, db_r1] = layer.down.b.weight.dims();
        let db_t = if db_r1 == d_model {
            pad_emb.clone().repeat_dim(0, db_r0) * 16.0
        } else {
            pad_emb.clone().transpose().repeat_dim(1, db_r1) * 16.0
        };
        layer.down.b.weight = burn::module::Param::from_tensor(db_t);
    }
}

/// Trains a likelihood-locked `r=8` guardrail [`RealizerLoraPack`] (`M143-4`, `R-378`) strictly at
/// `fail_pos` indices with high-`CHES` filtering, mandatory positive-anchor NLL lock (`alpha=0.5`),
/// `>= 50%` external anchor replay, and atomic rollback on `anchor_ppl_ratio > max_anchor_ppl_ratio`.
pub fn train_ftpo_guardrail_lora(
    trunk_ckpt: &Path,
    bpe_path: &Path,
    examples: &[crate::thought_realizer::FtpoFailureExample],
    out_ckpt: &Path,
    cfg: &FtpoTrainConfig,
) -> Result<FtpoTrainReport, WorkspaceError> {
    let t0 = Instant::now();
    let meta = ThoughtRealizerMeta::load_for_ckpt(trunk_ckpt)
        .map_err(|e| WorkspaceError::Store(format!("load trunk meta: {e}")))?;
    let bpe = RealizerBpeTokenizer::load_json(bpe_path)
        .map_err(|e| WorkspaceError::Store(format!("load bpe: {e}")))?;
    let base_dev = if cfg.use_cpu_flex {
        Device::flex()
    } else {
        Device::default()
    };
    let ad_dev = base_dev.clone().autodiff();
    let trunk = ThoughtRealizerPrefixLM::new(&meta.config, &base_dev)
        .load_checkpoint(trunk_ckpt)
        .map_err(|e| WorkspaceError::Store(format!("load trunk ckpt: {e}")))?
        .no_grad()
        .to_device(&ad_dev);

    let v_size = meta.config.vocab_size;
    let d_model = meta.config.d_model;
    let emb_flat = trunk
        .token_embed
        .weight
        .val()
        .cast(FloatDType::F32)
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::Store(format!("read token_embed: {e:?}")))?;

    let mut filtered_invalid = 0usize;
    let mut filtered_high_ches = 0usize;
    let mut kept_items: Vec<(Vec<i32>, usize, u16, u16)> = Vec::new();
    let mut langs_seen: Vec<String> = Vec::new();

    for ex in examples {
        let Some((seq, p_len, y_pos, y_neg)) = build_ftpo_input_seq(ex, v_size) else {
            filtered_invalid += 1;
            continue;
        };
        let ches_cos = ches_token_cosine(&emb_flat, d_model, y_pos, y_neg);
        if ches_cos > cfg.ches_max_cos {
            filtered_high_ches += 1;
            continue;
        }
        let lc = ex.lang.trim().to_ascii_lowercase();
        let lnorm = if matches!(lc.as_str(), "pt" | "es" | "de") {
            lc
        } else {
            "en".to_string()
        };
        if !langs_seen.contains(&lnorm) {
            langs_seen.push(lnorm);
        }
        kept_items.push((seq, p_len, y_pos, y_neg));
    }

    if langs_seen.is_empty() {
        langs_seen.push("en".to_string());
    }
    let mut all_anchors: Vec<(Vec<u16>, usize)> = Vec::new();
    for lang in &langs_seen {
        for (ir, txt) in build_style_external_anchors(lang) {
            all_anchors.push(bpe.encode_pair(&ir, &txt));
        }
    }
    let val_take = (all_anchors.len() / 3).max(2).min(all_anchors.len());
    let val_anchors = &all_anchors[..val_take];
    let train_pool = if val_take < all_anchors.len() {
        &all_anchors[val_take..]
    } else {
        &all_anchors[..]
    };

    let min_ratio_floor = cfg.min_anchor_replay_ratio.max(MIN_ANCHOR_REPLAY_RATIO);
    let min_needed_anchors = ((kept_items.len() as f32 * min_ratio_floor)
        / (1.0 - min_ratio_floor).max(1e-4))
    .ceil() as usize;
    let target_anchors = min_needed_anchors.max(kept_items.len()).max(2);
    let mut train_anchors: Vec<(Vec<u16>, usize)> = Vec::with_capacity(target_anchors);
    for i in 0..target_anchors {
        train_anchors.push(train_pool[i % train_pool.len()].clone());
    }

    let replay_denom = (train_anchors.len() + kept_items.len()).max(1) as f32;
    let anchor_replay_ratio = train_anchors.len() as f32 / replay_denom;

    let rank = cfg.rank.clamp(2, 32);
    let alpha = if cfg.alpha.is_finite() && cfg.alpha > 0.0 {
        cfg.alpha
    } else {
        (rank * 2) as f32
    };
    let lora_cfg = RealizerLoraConfig::for_model(&meta.config, rank, alpha);
    let mut lora = RealizerLoraPack::new(&lora_cfg, &ad_dev);

    let pre_anchor_ppl = eval_pairs_ppl_direct(&trunk, Some(&lora), val_anchors, v_size, &ad_dev)?;
    let (pre_fail_pos_margin, pre_pos_lp) =
        eval_ftpo_margin_and_pos_logp(&trunk, None, &kept_items, v_size, &ad_dev)?;

    // Precompute reference log-probs and probs at fail_pos once (zero extra ref forward per epoch).
    let mut ref_cache: Vec<(Tensor<1>, Tensor<1>, f32, f32)> = Vec::with_capacity(kept_items.len());
    for (seq, p_len, y_pos, y_neg) in &kept_items {
        let l = seq.len();
        let inp_t = Tensor::<2, Int>::from_data(TensorData::new(seq.clone(), [1, l]), &ad_dev);
        let ref_last = trunk
            .forward_logits(inp_t, &[*p_len], None, None)
            .slice([0..1, (l - 1)..l, 0..v_size])
            .reshape([v_size])
            .cast(FloatDType::F32)
            .detach();
        let lp_ref = activation::log_softmax(ref_last, 0).detach();
        let p_ref = lp_ref.clone().exp().detach();
        let lp_vec = lp_ref
            .clone()
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(format!("read ref log_p: {e:?}")))?;
        ref_cache.push((lp_ref, p_ref, lp_vec[*y_pos as usize], lp_vec[*y_neg as usize]));
    }

    if !kept_items.is_empty() {
        let mut opt = init_fp32_master_adamw(
            0.01,
            Some(burn::grad_clipping::GradientClippingConfig::Norm(1.0)),
        );
        let steps_per_epoch = kept_items.len().max(train_anchors.len());
        for _ep in 0..cfg.epochs.max(1) {
            for si in 0..steps_per_epoch {
                // Anchor CE replay step (R-075).
                if let Some((toks, p_len)) = train_anchors.get(si % train_anchors.len()) {
                    let l = toks.len();
                    if l >= 2 {
                        let in_ids: Vec<i32> = toks[..l - 1].iter().map(|&t| t as i32).collect();
                        let mut valid_pos = Vec::new();
                        let mut valid_tgt = Vec::new();
                        for (idx, &t) in toks[1..].iter().enumerate() {
                            if idx >= *p_len && t != REALIZER_PAD_ID {
                                valid_pos.push(idx as i32);
                                valid_tgt.push(t as i32);
                            }
                        }
                        if !valid_pos.is_empty() {
                            let inp_t = Tensor::<2, Int>::from_data(
                                TensorData::new(in_ids, [1, l - 1]),
                                &ad_dev,
                            );
                            let logits = trunk
                                .forward_logits(inp_t, &[*p_len], None, Some(&lora))
                                .reshape([l - 1, v_size])
                                .cast(FloatDType::F32);
                            let idx_t = Tensor::<1, Int>::from_data(
                                TensorData::new(valid_pos.clone(), [valid_pos.len()]),
                                &ad_dev,
                            );
                            let tgt_t = Tensor::<2, Int>::from_data(
                                TensorData::new(valid_tgt, [valid_pos.len(), 1]),
                                &ad_dev,
                            );
                            let loss = sparse_cross_entropy_nll(logits.select(0, idx_t), tgt_t).mean();
                            let grads = loss.backward();
                            let gp = GradientsParams::from_grads(grads, &lora);
                            lora = opt.step(cfg.lr, lora, gp);
                        }
                    }
                }

                // Pinpoint likelihood-locked FTPO step at fail_pos (R-378).
                if si < kept_items.len() {
                    let (seq, p_len, y_pos, y_neg) = &kept_items[si];
                    let (lp_ref, p_ref, ref_pos, ref_neg) = &ref_cache[si];
                    let l = seq.len();
                    let inp_t = Tensor::<2, Int>::from_data(
                        TensorData::new(seq.clone(), [1, l]),
                        &ad_dev,
                    );
                    let pol_last = trunk
                        .forward_logits(inp_t, &[*p_len], None, Some(&lora))
                        .slice([0..1, (l - 1)..l, 0..v_size])
                        .reshape([v_size])
                        .cast(FloatDType::F32);
                    let lp_pol = activation::log_softmax(pol_last, 0);
                    let idx_pos = Tensor::<1, Int>::from_data(
                        TensorData::new(vec![*y_pos as i32], [1]),
                        &ad_dev,
                    );
                    let idx_neg = Tensor::<1, Int>::from_data(
                        TensorData::new(vec![*y_neg as i32], [1]),
                        &ad_dev,
                    );
                    let pol_pos = lp_pol.clone().select(0, idx_pos);
                    let pol_neg = lp_pol.clone().select(0, idx_neg);
                    let margin = (pol_pos.clone() - pol_neg)
                        .sub_scalar(*ref_pos - *ref_neg)
                        .mul_scalar(cfg.beta);
                    let l_dpo = stable_softplus_1d(margin.neg());
                    let l_nll = pol_pos.neg().mul_scalar(cfg.nll_anchor_alpha);
                    let l_kl = (p_ref.clone() * (lp_ref.clone() - lp_pol))
                        .sum()
                        .reshape([1])
                        .mul_scalar(cfg.kl_weight);
                    let loss = (l_dpo + l_nll + l_kl).mean();
                    let grads = loss.backward();
                    let gp = GradientsParams::from_grads(grads, &lora);
                    lora = opt.step(cfg.lr, lora, gp);
                }
            }
        }
    }

    if cfg.inject_ppl_regression_once {
        apply_ppl_regression_shift(&trunk, &mut lora, d_model, &ad_dev);
    }

    let post_anchor_ppl = eval_pairs_ppl_direct(&trunk, Some(&lora), val_anchors, v_size, &ad_dev)?;
    let (post_fail_pos_margin, post_pos_lp) =
        eval_ftpo_margin_and_pos_logp(&trunk, Some(&lora), &kept_items, v_size, &ad_dev)?;
    let anchor_ppl_ratio = if pre_anchor_ppl > 1e-6 {
        post_anchor_ppl / pre_anchor_ppl
    } else {
        1.0
    };
    let mean_pos_logp_delta = post_pos_lp - pre_pos_lp;

    if let Some(parent) = out_ckpt.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        }
    }
    let tmp_path = out_ckpt.with_extension("bpk.tmp");
    lora.save_checkpoint(&tmp_path)
        .map_err(|e| WorkspaceError::Store(format!("save tmp ftpo lora: {e}")))?;
    let adapter_bytes = fs::metadata(&tmp_path).map(|m| m.len() as usize).unwrap_or(0);

    let mut rollback_reason: Option<String> = None;
    if anchor_replay_ratio + 1e-5 < min_ratio_floor {
        rollback_reason = Some(format!(
            "anchor replay ratio {anchor_replay_ratio:.3} < floor {min_ratio_floor:.3}"
        ));
    } else if !anchor_ppl_ratio.is_finite() || anchor_ppl_ratio > cfg.max_anchor_ppl_ratio {
        rollback_reason = Some(format!(
            "anchor PPL ratio {anchor_ppl_ratio:.4} > gate {:.4}",
            cfg.max_anchor_ppl_ratio
        ));
    } else if adapter_bytes > cfg.max_adapter_bytes {
        rollback_reason = Some(format!(
            "adapter size {adapter_bytes} B > cap {} B",
            cfg.max_adapter_bytes
        ));
    }

    let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
    if let Some(reason) = rollback_reason {
        let _ = fs::remove_file(&tmp_path);
        return Ok(FtpoTrainReport {
            input_examples: examples.len(),
            kept_examples: kept_items.len(),
            filtered_high_ches,
            filtered_invalid,
            anchor_replay_count: train_anchors.len(),
            anchor_replay_ratio,
            pre_anchor_ppl,
            post_anchor_ppl,
            anchor_ppl_ratio,
            pre_fail_pos_margin,
            post_fail_pos_margin,
            mean_pos_logp_delta,
            adapter_bytes,
            committed: false,
            rolled_back: true,
            rollback_reason: Some(reason),
            elapsed_ms,
        });
    }

    fs::rename(&tmp_path, out_ckpt)
        .map_err(|e| WorkspaceError::Store(format!("commit ftpo lora: {e}")))?;
    let lmeta = RealizerLoraMeta {
        version: 1,
        lang_tag: "guardrail".to_string(),
        param_count: lora.num_params(),
        config: lora_cfg,
        source_note: format!(
            "M143-4 Antidoom FTPO guardrail kept={} ches_filtered={} nll_alpha={:.2} kl={:.3} ppl_ratio={:.4} margin={:.3}->{:.3}",
            kept_items.len(),
            filtered_high_ches,
            cfg.nll_anchor_alpha,
            cfg.kl_weight,
            anchor_ppl_ratio,
            pre_fail_pos_margin,
            post_fail_pos_margin
        ),
    };
    lmeta
        .save_for_ckpt(out_ckpt)
        .map_err(|e| WorkspaceError::Store(format!("save ftpo meta: {e}")))?;

    Ok(FtpoTrainReport {
        input_examples: examples.len(),
        kept_examples: kept_items.len(),
        filtered_high_ches,
        filtered_invalid,
        anchor_replay_count: train_anchors.len(),
        anchor_replay_ratio,
        pre_anchor_ppl,
        post_anchor_ppl,
        anchor_ppl_ratio,
        pre_fail_pos_margin,
        post_fail_pos_margin,
        mean_pos_logp_delta,
        adapter_bytes,
        committed: true,
        rolled_back: false,
        rollback_reason: None,
        elapsed_ms,
    })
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

    #[test]
    fn m112_sleep_lora_consolidation_commits_with_anchor_floor_and_rolls_back_on_ppl_spike() {
        use neuroaxis_grounding::ThoughtRealizerConfig;

        let base_dir = std::env::temp_dir().join(format!(
            "m112_sleep_lora_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let ckpt_dir = base_dir.join("ckpts");
        let sess_dir = base_dir.join("session");
        fs::create_dir_all(&ckpt_dir).expect("mkdir ckpts");
        fs::create_dir_all(&sess_dir).expect("mkdir session");

        let dev = Device::flex();
        dev.seed(7);
        let cfg = ThoughtRealizerConfig {
            vocab_size: 384,
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            d_ff: 128,
            max_seq_len: 512,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
        };
        let bpe = RealizerBpeTokenizer::byte_only(cfg.vocab_size);
        bpe.save_json(&ckpt_dir.join("thought_realizer_bpe.json"))
            .expect("save tiny bpe");
        let mut trunk = ThoughtRealizerPrefixLM::new(&cfg, &dev);
        trunk.final_norm.weight =
            burn::module::Param::from_tensor(Tensor::full([cfg.d_model], 12.0, &dev));
        let trunk_path = ckpt_dir.join("thought_realizer_tiny.bpk");
        trunk.save_checkpoint(&trunk_path).expect("save tiny trunk");
        let meta = ThoughtRealizerMeta {
            version: 1,
            profile: "TinyTest".to_string(),
            config: cfg,
            param_count: trunk.num_params(),
            bpe_vocab_size: 384,
            stage: "test".to_string(),
            source_note: "unit test".to_string(),
            train_tokens_stage1: 0,
            train_pairs_stage2: 0,
            final_val_loss: None,
        };
        meta.save_for_ckpt(&trunk_path).expect("save tiny meta");

        let mut state = StyleRecastState::default();
        let blocked = HashSet::new();
        assert!(state.record_recast(
            "en",
            "Explain basalt.",
            "Basalt is dense volcanic rock.",
            "",
            vec!["basalt".into(), "rock".into()],
            1,
            &blocked,
        ));
        let sleep_cfg = SleepStyleConsolidationConfig {
            adapter_rank: 4,
            epochs: 1,
            lr: 5e-5,
            max_train_anchors_per_lang: 3,
            val_anchors_per_lang: 2,
            max_anchor_ppl_ratio: 1.15,
            ..SleepStyleConsolidationConfig::default()
        };
        let (rep_ok, packs_ok) =
            consolidate_style_in_sleep_with_ckpt(&mut state, Some(&ckpt_dir), &sess_dir, &sleep_cfg)
                .expect("sleep style consolidation ok");
        assert!(!rep_ok.any_rolled_back, "report: {rep_ok:?}");
        assert_eq!(packs_ok.len(), 1);
        assert!(rep_ok.min_anchor_replay_ratio >= MIN_ANCHOR_REPLAY_RATIO);
        assert_eq!(state.recast_quarantine.len(), 0);
        assert_eq!(state.consolidated_recast_count, 1);

        // Verify hot-attaching the consolidated pack onto DedicatedNeuralRealizer works on CPU/Q8.
        let mut live_realizer = crate::dedicated_realizer::DedicatedNeuralRealizer::from_burn_model(
            trunk,
            bpe,
            true,
            None,
        )
        .expect("q8 tiny realizer");
        let (pack_lang, pack_lora) = packs_ok.into_iter().next().expect("en pack");
        live_realizer
            .attach_lora(&pack_lang, pack_lora)
            .expect("attach sleep style lora");
        assert!(live_realizer.detach_lora("en"));

        // Now verify atomic rollback on injected PPL spike preserves previous adapter & quarantine.
        assert!(state.record_recast(
            "en",
            "Explain pumice.",
            "Pumice is light porous stone.",
            "",
            vec!["pumice".into(), "stone".into()],
            2,
            &blocked,
        ));
        let bad_cfg = SleepStyleConsolidationConfig {
            inject_ppl_regression_once: true,
            ..sleep_cfg
        };
        let (rep_bad, packs_bad) =
            consolidate_style_in_sleep_with_ckpt(&mut state, Some(&ckpt_dir), &sess_dir, &bad_cfg)
                .expect("sleep style rollback check");
        assert!(rep_bad.any_rolled_back, "rep_bad: {rep_bad:?}");
        assert!(packs_bad.is_empty());
        assert_eq!(state.rollback_count, 1);
        assert_eq!(state.recast_quarantine.len(), 1);

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn m143_4_ftpo_ches_filter_and_likelihood_lock_improves_margin_without_pos_displacement() {
        let base_dir = std::env::temp_dir().join(format!(
            "neuroaxis_m143_4_ftpo_ok_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&base_dir);
        fs::create_dir_all(&base_dir).expect("mkdir");

        let dev = Device::flex();
        let cfg_model = neuroaxis_grounding::ThoughtRealizerConfig {
            vocab_size: 320,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            d_ff: 64,
            max_seq_len: 128,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
        };
        let mut trunk = ThoughtRealizerPrefixLM::new(&cfg_model, &dev);
        // Give pad_emb (row 0) unit-scale magnitude so the injected regression shift produces an
        // unambiguous >1.03 PPL spike even after RMSNorm on a tiny random test trunk.
        let mut emb_data = trunk
            .token_embed
            .weight
            .val()
            .cast(FloatDType::F32)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        emb_data[..32].fill(0.5);
        trunk.token_embed.weight = burn::module::Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(emb_data, [320, 32]),
            &dev,
        ));
        let bpe = RealizerBpeTokenizer::byte_only(320);
        let trunk_path = base_dir.join("thought_realizer_tiny.bpk");
        let bpe_path = base_dir.join("thought_realizer_bpe.json");
        let out_path = base_dir.join("realizer_lora_guardrail.bpk");
        trunk.save_checkpoint(&trunk_path).expect("save trunk");
        bpe.save_json(&bpe_path).expect("save bpe");
        ThoughtRealizerMeta {
            version: 1,
            profile: "tiny".to_string(),
            config: cfg_model.clone(),
            param_count: trunk.num_params(),
            bpe_vocab_size: 320,
            stage: "test".to_string(),
            train_tokens_stage1: 0,
            train_pairs_stage2: 0,
            final_val_loss: None,
            source_note: "test".to_string(),
        }
        .save_for_ckpt(&trunk_path)
        .expect("save meta");

        // Build one valid example + one self-similar high-CHES pair (same token ID won't pass valid;
        // make two distinct tokens whose embeddings we force identical in trunk for exact CHES check).
        let emb_data = trunk
            .token_embed
            .weight
            .val()
            .cast(FloatDType::F32)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let mut best_low = (40u16, 41u16, 1.0f32);
        for a in 30u16..90 {
            for b in (a + 1)..90 {
                let c = ches_token_cosine(&emb_data, 32, a, b);
                if c < best_low.2 {
                    best_low = (a, b, c);
                }
            }
        }
        let mut trunk_mut = trunk;
        let mut emb_mod = emb_data.clone();
        for j in 0..32 {
            emb_mod[101 * 32 + j] = emb_mod[100 * 32 + j];
        }
        trunk_mut.token_embed.weight = burn::module::Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(emb_mod, [320, 32]),
            &dev,
        ));
        trunk_mut.save_checkpoint(&trunk_path).expect("resave trunk");

        let prefix = bpe.encode_ir_prefix("(speak :v 2 :act answer :lang \"en\")");
        let examples = vec![
            crate::thought_realizer::FtpoFailureExample {
                prefix_ids: prefix.clone(),
                output_ids: vec![best_low.1, 45],
                fail_pos: 0,
                rejected_token_id: best_low.1,
                preferred_token_ids: vec![best_low.0],
                reasons: vec![],
                lang: "en".to_string(),
                act: "answer".to_string(),
                rejected_text: "bad".to_string(),
                repaired_text: Some("good".to_string()),
            },
            crate::thought_realizer::FtpoFailureExample {
                prefix_ids: prefix,
                output_ids: vec![101, 45],
                fail_pos: 0,
                rejected_token_id: 101,
                preferred_token_ids: vec![100],
                reasons: vec![],
                lang: "en".to_string(),
                act: "answer".to_string(),
                rejected_text: "syn_bad".to_string(),
                repaired_text: Some("syn_good".to_string()),
            },
        ];

        let cfg = FtpoTrainConfig {
            rank: 4,
            alpha: 8.0,
            beta: 0.4,
            nll_anchor_alpha: 0.5,
            kl_weight: 0.02,
            ches_max_cos: 0.85,
            epochs: 4,
            lr: 5e-3,
            max_anchor_ppl_ratio: 1.50,
            ..Default::default()
        };
        let rep = train_ftpo_guardrail_lora(&trunk_path, &bpe_path, &examples, &out_path, &cfg)
            .expect("ftpo ok");
        assert!(rep.committed, "report={rep:?}");
        assert!(!rep.rolled_back);
        assert_eq!(rep.kept_examples, 1);
        assert_eq!(rep.filtered_high_ches, 1);
        assert!(rep.post_fail_pos_margin > rep.pre_fail_pos_margin, "margin did not rise: {rep:?}");
        assert!(rep.mean_pos_logp_delta >= 0.0, "positive likelihood displaced: {rep:?}");
        assert!(out_path.is_file());
        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn m143_4_ftpo_atomic_rollback_on_anchor_ppl_breach() {
        let base_dir = std::env::temp_dir().join(format!(
            "neuroaxis_m143_4_ftpo_rb_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&base_dir);
        fs::create_dir_all(&base_dir).expect("mkdir");

        let dev = Device::flex();
        let cfg_model = neuroaxis_grounding::ThoughtRealizerConfig {
            vocab_size: 320,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            d_ff: 64,
            max_seq_len: 128,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
        };
        let mut trunk = ThoughtRealizerPrefixLM::new(&cfg_model, &dev);
        // Give pad_emb (row 0) unit-scale magnitude so the injected regression shift produces an
        // unambiguous >1.03 PPL spike even after RMSNorm on a tiny random test trunk.
        let mut emb_data = trunk
            .token_embed
            .weight
            .val()
            .cast(FloatDType::F32)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        emb_data[..32].fill(0.5);
        trunk.token_embed.weight = burn::module::Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(emb_data, [320, 32]),
            &dev,
        ));
        let bpe = RealizerBpeTokenizer::byte_only(320);
        let trunk_path = base_dir.join("thought_realizer_tiny.bpk");
        let bpe_path = base_dir.join("thought_realizer_bpe.json");
        let out_path = base_dir.join("realizer_lora_guardrail.bpk");
        trunk.save_checkpoint(&trunk_path).expect("save trunk");
        bpe.save_json(&bpe_path).expect("save bpe");
        ThoughtRealizerMeta {
            version: 1,
            profile: "tiny".to_string(),
            config: cfg_model,
            param_count: trunk.num_params(),
            bpe_vocab_size: 320,
            stage: "test".to_string(),
            train_tokens_stage1: 0,
            train_pairs_stage2: 0,
            final_val_loss: None,
            source_note: "test".to_string(),
        }
        .save_for_ckpt(&trunk_path)
        .expect("save meta");

        let cfg = FtpoTrainConfig {
            rank: 4,
            alpha: 8.0,
            inject_ppl_regression_once: true,
            ..Default::default()
        };
        let rep = train_ftpo_guardrail_lora(&trunk_path, &bpe_path, &[], &out_path, &cfg)
            .expect("ftpo rb");
        assert!(rep.rolled_back, "rep={rep:?}");
        assert!(!rep.committed);
        assert!(!out_path.exists());
        let _ = fs::remove_dir_all(&base_dir);
    }
}
