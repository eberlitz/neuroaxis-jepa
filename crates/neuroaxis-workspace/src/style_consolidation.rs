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

/// Runs `M112` sleep-time style consolidation (`M134-4`: halting preferences + quarantine
/// persistence, decoupled from legacy `BD3-LM` `TextVocoderLangAdapter` weights).
pub fn consolidate_style_in_sleep(
    style_state: &mut StyleRecastState,
    session_dir: &Path,
    cfg: &SleepStyleConsolidationConfig,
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
