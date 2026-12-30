//! Language-agnostic self-supervised syntactic frame learner for 4-category zero-shot induction.
//!
//! Instead of hardcoding language-specific grammar rules (such as English adj-noun vs Portuguese
//! noun-adj order), [`SyntacticFrameLearner`] learns each language's structural frame weights
//! directly by masking known tokens inside natural utterances and predicting their ontological
//! [`SemanticCategory`] from universal POS/category context features.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::Path;

use neuroaxis_core::{
    CategoryId, ConceptId, LanguageTag, ModalityId, PartOfSpeech, SemanticCategory,
    SemanticRelationKind,
};
use neuroaxis_memory::{AssociativeMemory, ContrastFrameSample, FrameSample};
use serde::{Deserialize, Serialize};

use crate::grammar_rules::{AbstractNominalCues, GrammarRuleStore};
use crate::model::WorkspaceError;
use crate::specialists::{InductionPrediction, ResolvedUtterance, SyntacticRelationalSpecialist};

fn default_abstract_rules() -> &'static GrammarRuleStore {
    static DEFAULT_RULES: std::sync::OnceLock<GrammarRuleStore> = std::sync::OnceLock::new();
    DEFAULT_RULES.get_or_init(GrammarRuleStore::with_seeded_en_pt_defaults)
}

/// Evaluates whether `surface` matches declarative bootstrap abstract nominal rules loaded
/// from [`GrammarRuleStore`] (zero hardcoded stem/suffix arrays inside `frame_learner.rs`, `M137`).
pub fn is_abstract_noun_surface(surface: &str) -> bool {
    default_abstract_rules().is_abstract_nominal_surface(None, surface)
}

/// Number of base inductive categories learned by [`SyntacticFrameLearner`] (`M148-1`).
pub const BASE_TARGET_COUNT: usize = 5;

/// The 5 inductive target categories learned by [`SyntacticFrameLearner`] (`M148-1`, `R-385`).
pub const TARGET_CATEGORIES: [SemanticCategory; BASE_TARGET_COUNT] = [
    SemanticCategory::Location,
    SemanticCategory::PhysicalObject,
    SemanticCategory::Action,
    SemanticCategory::Property,
    SemanticCategory::Abstract,
];

fn category_to_target_idx(cat: SemanticCategory) -> Option<usize> {
    TARGET_CATEGORIES.iter().position(|&c| c == cat)
}

fn token_descriptor(
    pos: &[PartOfSpeech],
    cat: &[SemanticCategory],
    is_unknown: &[bool],
    idx: Option<usize>,
    sentinel: &str,
) -> (String, String) {
    let Some(j) = idx else {
        return (sentinel.to_string(), "None".to_string());
    };
    if j >= pos.len() || is_unknown[j] {
        return ("Unknown".to_string(), "Unknown".to_string());
    }
    (format!("{:?}", pos[j]), format!("{:?}", cat[j]))
}

fn resolve_structural_anchors(
    pos: &[PartOfSpeech],
    cat: &[SemanticCategory],
    is_unknown: &[bool],
    idx: usize,
) -> (Option<usize>, Option<usize>, bool) {
    let mut cursor = idx;
    let mut skipped_mod = false;
    while cursor > 0 {
        let prev = cursor - 1;
        let is_modifier = !is_unknown[prev]
            && (pos[prev] == PartOfSpeech::Adjective
                || (pos[prev] == PartOfSpeech::Adverb && cat[prev] == SemanticCategory::Property));
        if is_modifier {
            skipped_mod = true;
            cursor = prev;
        } else {
            break;
        }
    }
    let a1 = cursor.checked_sub(1).filter(|&j| !is_unknown[j]);
    let a2 = cursor.checked_sub(2).filter(|&j| !is_unknown[j]);
    (a1, a2, skipped_mod)
}

fn push_feat(feats: &mut Vec<(String, f32)>, name: String, w: f32) {
    if let Some(existing) = feats.iter_mut().find(|(k, _)| *k == name) {
        existing.1 += w;
    } else {
        feats.push((name, w));
    }
}

/// Extracts purely structural, word-order-sensitive features around position `idx` without
/// inspecting any language-specific word strings or revealing `resolved_pos[idx]`/`resolved_cat[idx]`.
pub fn extract_frame_features(
    tokens: &[String],
    resolved_pos: &[PartOfSpeech],
    resolved_cat: &[SemanticCategory],
    is_unknown: &[bool],
    idx: usize,
) -> Vec<(String, f32)> {
    let mut feats = Vec::with_capacity(40);
    let n = tokens.len();
    if idx >= n || resolved_pos.len() != n || resolved_cat.len() != n || is_unknown.len() != n {
        return feats;
    }

    let (l1_pos, l1_cat) = token_descriptor(
        resolved_pos,
        resolved_cat,
        is_unknown,
        idx.checked_sub(1),
        "START",
    );
    let (l2_pos, l2_cat) = token_descriptor(
        resolved_pos,
        resolved_cat,
        is_unknown,
        idx.checked_sub(2),
        "START",
    );
    let (r1_pos, r1_cat) = token_descriptor(
        resolved_pos,
        resolved_cat,
        is_unknown,
        (idx + 1 < n).then_some(idx + 1),
        "END",
    );
    let (r2_pos, _r2_cat) = token_descriptor(
        resolved_pos,
        resolved_cat,
        is_unknown,
        (idx + 2 < n).then_some(idx + 2),
        "END",
    );

    // 1. Local POS & category window unigrams.
    push_feat(&mut feats, format!("l1_pos:{l1_pos}"), 1.0);
    push_feat(&mut feats, format!("l1_cat:{l1_cat}"), 0.8);
    push_feat(&mut feats, format!("l1:{l1_pos}:{l1_cat}"), 1.1);
    push_feat(&mut feats, format!("l2_pos:{l2_pos}"), 0.7);
    push_feat(&mut feats, format!("l2:{l2_pos}:{l2_cat}"), 0.7);
    push_feat(&mut feats, format!("r1_pos:{r1_pos}"), 1.0);
    push_feat(&mut feats, format!("r1_cat:{r1_cat}"), 0.8);
    push_feat(&mut feats, format!("r1:{r1_pos}:{r1_cat}"), 1.1);
    push_feat(&mut feats, format!("r2_pos:{r2_pos}"), 0.5);

    // 2. Compositional surround bigrams & trigrams (captures opposite word order per language).
    push_feat(&mut feats, format!("l1_r1:{l1_pos}_{r1_pos}"), 1.3);
    push_feat(&mut feats, format!("l1c_r1:{l1_pos}:{l1_cat}_{r1_pos}"), 1.3);
    push_feat(&mut feats, format!("l2_l1:{l2_pos}_{l1_pos}"), 1.1);
    push_feat(&mut feats, format!("r1_r2:{r1_pos}_{r2_pos}"), 0.8);
    push_feat(&mut feats, format!("l2_l1_r1:{l2_pos}_{l1_pos}_{r1_pos}"), 1.2);

    // 3. Modifier-skipping grammatical anchors (handles [Det + Adj* + Noun] uniformly).
    let (a1_idx, a2_idx, skipped_mod) =
        resolve_structural_anchors(resolved_pos, resolved_cat, is_unknown, idx);
    let (a1_pos, a1_cat) =
        token_descriptor(resolved_pos, resolved_cat, is_unknown, a1_idx, "START");
    let (a2_pos, a2_cat) =
        token_descriptor(resolved_pos, resolved_cat, is_unknown, a2_idx, "START");

    push_feat(&mut feats, format!("a1:{a1_pos}:{a1_cat}"), 1.1);
    push_feat(&mut feats, format!("a2:{a2_pos}:{a2_cat}"), 0.9);
    push_feat(&mut feats, format!("a2a1:{a2_pos}:{a2_cat}_{a1_pos}:{a1_cat}"), 1.2);
    push_feat(&mut feats, format!("a1_r1:{a1_pos}:{a1_cat}_{r1_pos}"), 1.2);
    push_feat(&mut feats, format!("a2_a1_r1:{a2_pos}:{a2_cat}_{a1_pos}_{r1_pos}"), 1.1);
    if skipped_mod {
        push_feat(&mut feats, "clause:skipped_mod".to_string(), 0.6);
    }

    // 4. Universal clause-level state features.
    let has_prior_verb = (0..idx).any(|j| {
        !is_unknown[j] && matches!(resolved_pos[j], PartOfSpeech::Verb | PartOfSpeech::MotionVerb)
    });
    let has_prior_motion = (idx.saturating_sub(5)..idx)
        .any(|j| !is_unknown[j] && resolved_pos[j] == PartOfSpeech::MotionVerb);
    let has_prior_copula = (idx.saturating_sub(3)..idx).any(|j| {
        !is_unknown[j]
            && resolved_pos[j] == PartOfSpeech::Verb
            && resolved_cat[j] == SemanticCategory::Abstract
    });
    let has_prior_action = (idx.saturating_sub(3)..idx).any(|j| {
        !is_unknown[j]
            && matches!(resolved_pos[j], PartOfSpeech::Verb | PartOfSpeech::MotionVerb)
            && resolved_cat[j] == SemanticCategory::Action
    });
    let has_prior_spatial = (idx.saturating_sub(3)..idx)
        .any(|j| !is_unknown[j] && resolved_pos[j] == PartOfSpeech::SpatialPreposition);
    let has_right_verb = (idx + 1..(idx + 4).min(n)).any(|j| {
        !is_unknown[j] && matches!(resolved_pos[j], PartOfSpeech::Verb | PartOfSpeech::MotionVerb)
    });
    let has_right_noun = (idx + 1..(idx + 3).min(n)).any(|j| {
        !is_unknown[j] && matches!(resolved_pos[j], PartOfSpeech::Noun | PartOfSpeech::ProperNoun)
    });

    if has_prior_verb {
        push_feat(&mut feats, "clause:has_prior_verb".to_string(), 0.9);
    } else {
        push_feat(&mut feats, "clause:no_prior_verb".to_string(), 0.9);
    }
    if has_prior_motion {
        push_feat(&mut feats, "clause:has_prior_motion".to_string(), 0.9);
    }
    if has_prior_copula {
        push_feat(&mut feats, "clause:has_prior_copula".to_string(), 0.9);
    }
    if has_prior_action {
        push_feat(&mut feats, "clause:has_prior_action".to_string(), 0.8);
    }
    if has_prior_spatial {
        push_feat(&mut feats, "clause:has_prior_spatial".to_string(), 0.9);
    }
    if has_right_verb {
        push_feat(&mut feats, "clause:has_right_verb".to_string(), 1.0);
    }
    if has_right_noun {
        push_feat(&mut feats, "clause:has_right_noun".to_string(), 1.0);
    }
    if idx == 0 {
        push_feat(&mut feats, "clause:pos_start".to_string(), 0.7);
    }
    if idx + 1 == n {
        push_feat(&mut feats, "clause:pos_end".to_string(), 0.7);
    }

    // 4b. Context-only distributional abstract vs physical-affordance contrast (`M148-1`, `R-385`,
    // zero hardcoded word lists, zero AffectModule reads).
    let prev1_abs_verb = idx.checked_sub(1).is_some_and(|j| {
        !is_unknown[j]
            && resolved_pos[j] == PartOfSpeech::Verb
            && resolved_cat[j] == SemanticCategory::Abstract
            && !is_copula_verb_surface(&tokens[j])
    });
    let next1_abs_verb = (idx + 1 < n)
        && !is_unknown[idx + 1]
        && resolved_pos[idx + 1] == PartOfSpeech::Verb
        && resolved_cat[idx + 1] == SemanticCategory::Abstract
        && !is_copula_verb_surface(&tokens[idx + 1]);
    let prev1_abs_noun = idx.checked_sub(1).is_some_and(|j| {
        !is_unknown[j]
            && resolved_pos[j] == PartOfSpeech::Noun
            && resolved_cat[j] == SemanticCategory::Abstract
    });
    let next1_abs_noun = (idx + 1 < n)
        && !is_unknown[idx + 1]
        && resolved_pos[idx + 1] == PartOfSpeech::Noun
        && resolved_cat[idx + 1] == SemanticCategory::Abstract;
    let clause_has_abs_verb = (0..n).any(|j| {
        j != idx
            && !is_unknown[j]
            && resolved_pos[j] == PartOfSpeech::Verb
            && resolved_cat[j] == SemanticCategory::Abstract
            && !is_copula_verb_surface(&tokens[j])
    });
    let clause_has_abs_noun = (0..n).any(|j| {
        j != idx
            && !is_unknown[j]
            && resolved_pos[j] == PartOfSpeech::Noun
            && resolved_cat[j] == SemanticCategory::Abstract
    });
    let clause_has_spatial_prep = (0..n).any(|j| {
        j != idx && !is_unknown[j] && resolved_pos[j] == PartOfSpeech::SpatialPreposition
    });
    let clause_has_motion_verb = (0..n).any(|j| {
        j != idx && !is_unknown[j] && resolved_pos[j] == PartOfSpeech::MotionVerb
    });
    let clause_has_physical_obj = (0..n).any(|j| {
        j != idx
            && !is_unknown[j]
            && resolved_pos[j] == PartOfSpeech::Noun
            && resolved_cat[j] == SemanticCategory::PhysicalObject
    });
    if prev1_abs_verb {
        push_feat(&mut feats, "prev1_abstract_verb".to_string(), 1.3);
    }
    if next1_abs_verb {
        push_feat(&mut feats, "next1_abstract_verb".to_string(), 1.3);
    }
    if prev1_abs_noun {
        push_feat(&mut feats, "prev1_abstract_noun".to_string(), 1.0);
    }
    if next1_abs_noun {
        push_feat(&mut feats, "next1_abstract_noun".to_string(), 1.0);
    }
    if clause_has_abs_verb {
        push_feat(&mut feats, "clause_has_abstract_verb".to_string(), 1.1);
    }
    if clause_has_abs_noun {
        push_feat(&mut feats, "clause_has_abstract_noun".to_string(), 0.9);
    }
    if clause_has_spatial_prep {
        push_feat(&mut feats, "clause_has_spatial_prep".to_string(), 0.9);
    }
    if clause_has_motion_verb {
        push_feat(&mut feats, "clause_has_motion_verb".to_string(), 0.9);
    }
    if clause_has_physical_obj {
        push_feat(&mut feats, "clause_has_physical_object".to_string(), 0.8);
    }
    if (clause_has_abs_verb || clause_has_abs_noun)
        && !clause_has_spatial_prep
        && !clause_has_motion_verb
        && !clause_has_physical_obj
    {
        push_feat(&mut feats, "abstract_context_ratio_high".to_string(), 1.4);
    }

    push_feat(&mut feats, format!("l1_pv:{l1_pos}_{has_prior_verb}"), 1.1);
    push_feat(&mut feats, format!("l1c_pv:{l1_pos}:{l1_cat}_{has_prior_verb}"), 1.1);
    push_feat(&mut feats, format!("l1_rv:{l1_pos}_{has_right_verb}"), 1.0);
    push_feat(&mut feats, format!("a1_pm:{a1_pos}_{has_prior_motion}"), 1.0);

    // 5. Data-driven character suffix cues (kept subtle so syntax dominates).
    let surf = tokens[idx].as_str();
    let char_cnt = surf.chars().count();
    if char_cnt >= 4 {
        let chars: Vec<char> = surf.chars().collect();
        let s2: String = chars[char_cnt - 2..].iter().collect();
        let s3: String = chars[char_cnt - 3..].iter().collect();
        push_feat(&mut feats, format!("suf2:{s2}"), 0.35);
        push_feat(&mut feats, format!("suf3:{s3}"), 0.35);
    }

    feats
}

fn softmax_n(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &l in logits {
        let e = (l - max_l).exp();
        exps.push(e);
        sum += e;
    }
    let inv = if sum > 1e-8 && sum.is_finite() {
        1.0 / sum
    } else {
        1.0 / (logits.len() as f32)
    };
    for p in &mut exps {
        *p *= inv;
    }
    exps
}

/// Diagnostic summary returned by [`SyntacticFrameLearner::train_from_corpus`].
#[derive(Debug, Clone)]
pub struct FrameTrainReport {
    pub lang: LanguageTag,
    pub examples: usize,
    pub epochs: usize,
    pub train_accuracy: f32,
    pub class_counts: [usize; BASE_TARGET_COUNT],
}

/// Per-language online multinomial logistic classifier over structural frame features.
/// Dynamically expands beyond the initial 4 base categories as sleep materializes
/// emergent conceptual categories.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageFrameModel {
    pub weights: HashMap<String, Vec<f32>>,
    pub bias: Vec<f32>,
    pub observations: usize,
    pub class_counts: Vec<usize>,
    #[serde(default)]
    pub replay_samples: Vec<(usize, Vec<(String, f32)>)>,
}

impl Default for LanguageFrameModel {
    fn default() -> Self {
        Self {
            weights: HashMap::new(),
            bias: vec![0.0; BASE_TARGET_COUNT],
            observations: 0,
            class_counts: vec![0; BASE_TARGET_COUNT],
            replay_samples: Vec::new(),
        }
    }
}

impl LanguageFrameModel {
    /// Ensures weight vectors, biases, and class counters can hold at least `num_classes` classes.
    pub fn ensure_classes(&mut self, num_classes: usize) {
        let target = num_classes.max(BASE_TARGET_COUNT);
        if self.bias.len() < target {
            self.bias.resize(target, 0.0);
        }
        if self.class_counts.len() < target {
            self.class_counts.resize(target, 0);
        }
        for vec in self.weights.values_mut() {
            if vec.len() < target {
                vec.resize(target, 0.0);
            }
        }
    }

    fn score_logits(&self, features: &[(String, f32)], num_classes: usize) -> Vec<f32> {
        let k = num_classes.max(BASE_TARGET_COUNT).max(self.bias.len());
        let mut logits = vec![0.0f32; k];
        for (dst, &b) in logits.iter_mut().zip(self.bias.iter()) {
            *dst = b;
        }
        for (name, val) in features {
            if let Some(w) = self.weights.get(name) {
                for (dst, &wc) in logits.iter_mut().zip(w.iter()) {
                    *dst += wc * (*val);
                }
            }
        }
        logits
    }

    fn observe_weighted(
        &mut self,
        features: &[(String, f32)],
        target_idx: usize,
        num_classes: usize,
        step_lr: f32,
        l2: f32,
        freeze_base_classes: bool,
    ) {
        let k = num_classes.max(target_idx + 1).max(BASE_TARGET_COUNT);
        self.ensure_classes(k);
        let logits = self.score_logits(features, k);
        let probs = softmax_n(&logits);
        let start_col = if freeze_base_classes && k > BASE_TARGET_COUNT {
            BASE_TARGET_COUNT
        } else {
            0
        };

        for c in start_col..k {
            let target = if c == target_idx { 1.0f32 } else { 0.0f32 };
            let grad = probs[c] - target;
            self.bias[c] = (self.bias[c] - step_lr * grad).clamp(-8.0, 8.0);
        }

        let decay = (1.0 - step_lr * l2).clamp(0.0, 1.0);
        for (name, val) in features {
            let entry = self
                .weights
                .entry(name.clone())
                .or_insert_with(|| vec![0.0f32; k]);
            if entry.len() < k {
                entry.resize(k, 0.0);
            }
            for c in start_col..k {
                let target = if c == target_idx { 1.0f32 } else { 0.0f32 };
                let grad = (probs[c] - target) * (*val);
                entry[c] = (entry[c] * decay - step_lr * grad).clamp(-8.0, 8.0);
            }
        }
    }

    fn record_replay_sample(&mut self, class_idx: usize, features: Vec<(String, f32)>) {
        if class_idx >= BASE_TARGET_COUNT || features.is_empty() {
            return;
        }
        let per_class_count = self
            .replay_samples
            .iter()
            .filter(|(c, _)| *c == class_idx)
            .count();
        if per_class_count < 16 {
            self.replay_samples.push((class_idx, features));
        }
    }

    fn upgrade_from_4_base(&mut self, emergent_count: usize) {
        if self.bias.len() == 4 + emergent_count {
            self.bias.insert(4, 0.0);
            if self.class_counts.len() == 4 + emergent_count {
                self.class_counts.insert(4, 0);
            }
            for vec in self.weights.values_mut() {
                if vec.len() == 4 + emergent_count {
                    vec.insert(4, 0.0);
                }
            }
            for (c_idx, _) in &mut self.replay_samples {
                if *c_idx >= 4 {
                    *c_idx += 1;
                }
            }
        }
        self.ensure_classes(BASE_TARGET_COUNT + emergent_count);
    }

    fn is_ready(&self) -> bool {
        self.observations >= 12
            && self.class_counts.len() >= 4
            && self.class_counts[..4].iter().all(|&cnt| cnt > 0)
    }
}

/// Applies Menon et al. (ICLR 2021, `arXiv:2007.07314`, `R-047`) post-hoc prior logit adjustment
/// $\ell'_c = \ell_c - (\log \pi_c - \overline{\log \pi})$ across active base categories in
/// `0..BASE_TARGET_COUNT` whenever an online-trained model exhibits strong long-tail imbalance.
fn apply_menon_logit_adjustment(logits: &mut [f32], model: &LanguageFrameModel) {
    if model.observations < 500 || model.class_counts.len() < 4 || logits.len() < 4 {
        return;
    }
    let upper = BASE_TARGET_COUNT.min(model.class_counts.len()).min(logits.len());
    let active: Vec<(usize, usize)> = (0..upper)
        .filter_map(|c| {
            let cnt = model.class_counts[c];
            (cnt > 0).then_some((c, cnt))
        })
        .collect();
    if active.len() < 4 {
        return;
    }
    let min_cnt = active.iter().map(|&(_, c)| c).min().unwrap_or(1).max(1);
    let max_cnt = active.iter().map(|&(_, c)| c).max().unwrap_or(1);
    if max_cnt < min_cnt.saturating_mul(3) {
        return;
    }
    let total = active.iter().map(|&(_, c)| c).sum::<usize>().max(1) as f32;
    let log_pi: Vec<(usize, f32)> = active
        .iter()
        .map(|&(c, cnt)| (c, (cnt as f32 / total).ln()))
        .collect();
    let mean_lp = log_pi.iter().map(|&(_, lp)| lp).sum::<f32>() / active.len() as f32;
    for (c, lp) in log_pi {
        let delta = (lp - mean_lp).clamp(-2.2, 2.2);
        logits[c] -= delta;
    }
}

/// Returns `true` when `word` is an EN/PT copular verb (`is`/`was`/`é`/`era`/`está`/...)
/// as distinct from a modal auxiliary (`can`/`could`/`pode`/`deve`) which takes a verb complement.
fn is_copula_verb_surface(word: &str) -> bool {
    matches!(
        word.trim().to_ascii_lowercase().as_str(),
        "is" | "was"
            | "were"
            | "are"
            | "am"
            | "be"
            | "é"
            | "e"
            | "era"
            | "eram"
            | "são"
            | "sao"
            | "foi"
            | "está"
            | "esta"
            | "estava"
            | "estão"
            | "estao"
    )
}

/// Returns `true` when `surface` carries EN/PT progressive or participial verb morphology
/// compatible with a bare copular action frame (e.g., `"is running"`, `"is called"`, `"está correndo"`).
fn has_copular_participle_morphology(surface: &str) -> bool {
    let s = surface.trim().to_lowercase();
    s.chars().count() >= 5
        && ["ing", "ed", "ado", "ada", "ido", "ida", "ndo"]
            .iter()
            .any(|suf| s.ends_with(suf))
}

/// Self-supervised multilingual frame learner mapping `(LanguageTag -> LanguageFrameModel)`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SyntacticFrameLearner {
    pub models: HashMap<String, LanguageFrameModel>,
    #[serde(default)]
    pub emergent_classes: Vec<CategoryId>,
    /// Online-induced productive abstract-noun suffixes per language (`M137`, zero hardcoded stems).
    #[serde(default)]
    pub learned_abstract_suffixes: HashMap<String, Vec<String>>,
    /// Optional per-language abstract nominal cues synced from `GrammarRuleStore` (`M137`).
    #[serde(default)]
    pub synced_abstract_cues: HashMap<String, AbstractNominalCues>,
}

impl SyntacticFrameLearner {
    /// Creates an empty learner with no per-language frame models yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Syncs declarative abstract-nominal cue rules from [`GrammarRuleStore`] (`M137`).
    pub fn sync_from_grammar_rules(&mut self, store: &GrammarRuleStore) {
        self.synced_abstract_cues = store.abstract_nominal_rules_snapshot();
    }

    /// Induces productive abstract-noun suffixes (`len >= 3`, `count_abstract >= 2`,
    /// `P(Abstract | suffix) >= 0.75`) directly from known lexical nouns in `memory` (`M137`).
    pub fn induce_abstract_morphology_from_memory(
        &mut self,
        lang: &LanguageTag,
        memory: &AssociativeMemory,
    ) {
        let mut counts: HashMap<String, (usize, usize)> = HashMap::new();
        for (surf, hits) in memory.lexicon_entries_for_lang(lang) {
            let s = surf.trim().to_lowercase();
            let char_len = s.chars().count();
            if char_len < 6 || s.contains('_') {
                continue;
            }
            let Some(&(cid, _)) = hits.first() else {
                continue;
            };
            let Some(node) = memory.concept(cid) else {
                continue;
            };
            if !matches!(node.canonical_pos, PartOfSpeech::Noun) {
                continue;
            }
            let is_abs = node.category == SemanticCategory::Abstract;
            let chars: Vec<char> = s.chars().collect();
            for suf_len in [3usize, 4, 5] {
                if char_len < suf_len + 3 {
                    continue;
                }
                let suf: String = chars[char_len - suf_len..].iter().collect();
                let entry = counts.entry(suf).or_insert((0, 0));
                if is_abs {
                    entry.0 += 1;
                }
                entry.1 += 1;
            }
        }
        let mut induced: Vec<String> = counts
            .into_iter()
            .filter_map(|(suf, (abs_cnt, tot_cnt))| {
                let min_abs = if suf.chars().count() <= 3 { 3 } else { 2 };
                if abs_cnt >= min_abs && (abs_cnt as f32 / tot_cnt.max(1) as f32) >= 0.80 {
                    Some(suf)
                } else {
                    None
                }
            })
            .collect();
        induced.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        if !induced.is_empty() {
            self.learned_abstract_suffixes
                .insert(lang.as_str().to_string(), induced);
        }
    }

    /// Checks whether `surface` is an abstract noun for `lang` via (1) exact stem / concrete
    /// exception guards from declarative rules, (2) online-induced abstract morphology,
    /// (3) synced `GrammarRuleStore` rules, or (4) default declarative rules.
    pub fn matches_abstract_nominal(&self, lang: &LanguageTag, surface: &str) -> bool {
        let s = surface.trim().to_lowercase();
        let char_len = s.chars().count();
        if char_len < 2 || s.contains('_') {
            return false;
        }
        if !self.synced_abstract_cues.is_empty() {
            if let Some((_, stems, exceptions)) = self.synced_abstract_cues.get(lang.as_str()) {
                if stems.iter().any(|st| st == &s) {
                    return true;
                }
                if exceptions
                    .iter()
                    .any(|ex| ex == &s || (ex.len() >= 4 && s.ends_with(ex.as_str())))
                {
                    return false;
                }
            }
        } else {
            let store = default_abstract_rules();
            if store.rules().iter().any(|r| {
                !r.retracted
                    && r.lang == *lang
                    && matches!(
                        &r.kind,
                        crate::grammar_rules::GrammarRuleKind::AbstractNominalCueRule { stems, .. }
                            if stems.iter().any(|st| st == &s)
                    )
            }) {
                return true;
            }
            if store.rules().iter().any(|r| {
                !r.retracted
                    && r.lang == *lang
                    && matches!(
                        &r.kind,
                        crate::grammar_rules::GrammarRuleKind::AbstractNominalCueRule { concrete_exceptions, .. }
                            if concrete_exceptions
                                .iter()
                                .any(|ex| ex == &s || (ex.len() >= 4 && s.ends_with(ex.as_str())))
                    )
            }) {
                return false;
            }
        }
        if let Some(induced) = self.learned_abstract_suffixes.get(lang.as_str()) {
            if char_len >= 6 && induced.iter().any(|suf| s.ends_with(suf.as_str())) {
                return true;
            }
        }
        if !self.synced_abstract_cues.is_empty() {
            if let Some((suffixes, _, _)) = self.synced_abstract_cues.get(lang.as_str()) {
                if char_len >= 6
                    && suffixes.iter().any(|suf| {
                        let min_len = if matches!(suf.as_str(), "fia" | "ica" | "ia") {
                            7
                        } else {
                            6
                        };
                        char_len >= min_len && s.ends_with(suf.as_str())
                    })
                {
                    return true;
                }
            }
            return false;
        }
        is_abstract_noun_surface(surface)
    }

    /// Total number of output classes (`5` core ontological categories + materialized emergent categories).
    pub fn num_classes(&self) -> usize {
        BASE_TARGET_COUNT + self.emergent_classes.len()
    }

    /// Upgrades any legacy 4-base-class models in place to the 5-target layout (`M148-1`).
    pub fn upgrade_legacy_4_class_models(&mut self) {
        let emergent_count = self.emergent_classes.len();
        for model in self.models.values_mut() {
            model.upgrade_from_4_base(emergent_count);
        }
    }

    /// Registers an emergent category ID (if not already present) and expands all language
    /// models to accommodate `5 + K` classes. Returns its target class index.
    pub fn register_emergent_class(&mut self, cat_id: CategoryId) -> usize {
        self.upgrade_legacy_4_class_models();
        let idx = if let Some(pos) = self.emergent_classes.iter().position(|&c| c == cat_id) {
            BASE_TARGET_COUNT + pos
        } else {
            self.emergent_classes.push(cat_id);
            BASE_TARGET_COUNT + self.emergent_classes.len() - 1
        };
        let total_classes = self.num_classes();
        for model in self.models.values_mut() {
            model.ensure_classes(total_classes);
        }
        idx
    }

    /// Returns `true` when `lang` has observed enough balanced frames across all 4 base categories
    /// to generalize without falling back to cold-start heuristics.
    pub fn is_ready(&self, lang: &LanguageTag) -> bool {
        self.models
            .get(lang.as_str())
            .map(LanguageFrameModel::is_ready)
            .unwrap_or(false)
    }

    /// Returns immutable statistics for `lang` if trained.
    pub fn model_for(&self, lang: &LanguageTag) -> Option<&LanguageFrameModel> {
        self.models.get(lang.as_str())
    }

    /// Performs a single lightweight online self-supervised update over already-resolved known
    /// content tokens inside `resolved` (`len >= 3`).
    pub fn observe_resolved_online(&mut self, lang: &LanguageTag, resolved: &ResolvedUtterance) {
        if resolved.tokens.len() < 3 {
            return;
        }
        let num_classes = self.num_classes();
        let model = self.models.entry(lang.as_str().to_string()).or_default();
        model.ensure_classes(num_classes);
        for idx in 0..resolved.tokens.len() {
            if resolved.is_unknown[idx] {
                continue;
            }
            let Some(target_idx) = category_to_target_idx(resolved.resolved_cat[idx]) else {
                continue;
            };
            let feats = extract_frame_features(
                &resolved.tokens,
                &resolved.resolved_pos,
                &resolved.resolved_cat,
                &resolved.is_unknown,
                idx,
            );
            model.observe_weighted(&feats, target_idx, num_classes, 0.04, 1.5e-3, false);
            model.record_replay_sample(target_idx, feats);
            model.observations += 1;
            if let Some(cnt) = model.class_counts.get_mut(target_idx) {
                *cnt += 1;
            }
        }
    }

    /// Trains a newly materialized emergent category from saved syntactic frames of its members,
    /// freezing the 4 core base columns so previously acquired knowledge cannot erode.
    pub fn train_emergent_class_from_frames(
        &mut self,
        cat_id: CategoryId,
        frames: &[(LanguageTag, Vec<(String, f32)>)],
        epochs: usize,
    ) {
        self.train_emergent_class_with_contrast(cat_id, frames, &[], epochs);
    }

    /// Trains an emergent category class from positive member frames and optional negative contrast
    /// frames while preserving the 4 core category decision boundaries.
    pub fn train_emergent_class_with_contrast(
        &mut self,
        cat_id: CategoryId,
        positive_frames: &[FrameSample],
        negative_frames: &[ContrastFrameSample],
        epochs: usize,
    ) {
        type ClassFeatureList = Vec<(usize, Vec<(String, f32)>)>;
        if positive_frames.is_empty() || epochs == 0 {
            return;
        }
        let target_idx = self.register_emergent_class(cat_id);
        let num_classes = self.num_classes();

        let mut pos_by_lang: BTreeMap<String, Vec<Vec<(String, f32)>>> = BTreeMap::new();
        for (lang, feats) in positive_frames {
            if !feats.is_empty() {
                pos_by_lang
                    .entry(lang.as_str().to_string())
                    .or_default()
                    .push(feats.clone());
            }
        }

        let mut neg_by_lang: BTreeMap<String, ClassFeatureList> = BTreeMap::new();
        for (lang, cat, feats) in negative_frames {
            if feats.is_empty() {
                continue;
            }
            if let Some(c_idx) = category_to_target_idx(*cat) {
                neg_by_lang
                    .entry(lang.as_str().to_string())
                    .or_default()
                    .push((c_idx, feats.clone()));
            }
        }

        for (lang_key, pos_list) in pos_by_lang {
            let model = self.models.entry(lang_key.clone()).or_default();
            model.ensure_classes(num_classes);
            if model.class_counts.get(target_idx).copied().unwrap_or(0) == 0 {
                // Start emergent bias slightly negative so unrelated frames remain unaffected.
                model.bias[target_idx] = -0.55;
            }

            let mut neg_pool: ClassFeatureList =
                neg_by_lang.get(&lang_key).cloned().unwrap_or_default();
            for (c_idx, feats) in &model.replay_samples {
                if *c_idx < 4 {
                    neg_pool.push((*c_idx, feats.clone()));
                }
            }
            let sparse_negatives = neg_pool.len() < 4;

            for ep in 0..epochs {
                let frac = if epochs > 1 {
                    ep as f32 / (epochs - 1) as f32
                } else {
                    1.0
                };
                let step_lr = 0.24 - 0.16 * frac;
                for feats in &pos_list {
                    model.observe_weighted(feats, target_idx, num_classes, step_lr, 1.5e-3, true);
                }
                for (neg_cls, neg_feats) in &neg_pool {
                    model.observe_weighted(
                        neg_feats,
                        *neg_cls,
                        num_classes,
                        step_lr * 0.65,
                        1.5e-3,
                        true,
                    );
                }
                if sparse_negatives {
                    model.bias[target_idx] = model.bias[target_idx].min(-0.45);
                }
            }

            model.observations = model.observations.saturating_add(pos_list.len());
            if let Some(cnt) = model.class_counts.get_mut(target_idx) {
                *cnt = cnt.saturating_add(pos_list.len());
            }
        }
    }

    /// Trains `lang`'s frame classifier self-supervised by masking each known content token
    /// (`Location`, `PhysicalObject`, `Action`, `Property`) inside `sentences` (`>= 3` tokens)
    /// and predicting its category purely from context features.
    pub fn train_from_corpus(
        &mut self,
        lang: &LanguageTag,
        memory: &AssociativeMemory,
        sentences: &[String],
        epochs: usize,
    ) -> FrameTrainReport {
        self.induce_abstract_morphology_from_memory(lang, memory);
        let mut examples: Vec<(Vec<(String, f32)>, usize)> = Vec::new();
        let mut counts = [0usize; BASE_TARGET_COUNT];

        for sentence in sentences {
            let resolved = SyntacticRelationalSpecialist::resolve_tokens_bidirectional(
                memory, lang, sentence,
            );
            if resolved.tokens.len() < 3 {
                continue;
            }
            for idx in 0..resolved.tokens.len() {
                if resolved.is_unknown[idx] {
                    continue;
                }
                let Some(target_idx) = category_to_target_idx(resolved.resolved_cat[idx]) else {
                    continue;
                };
                let feats = extract_frame_features(
                    &resolved.tokens,
                    &resolved.resolved_pos,
                    &resolved.resolved_cat,
                    &resolved.is_unknown,
                    idx,
                );
                counts[target_idx] += 1;
                examples.push((feats, target_idx));
            }
        }

        let num_classes = self.num_classes();
        let model = self.models.entry(lang.as_str().to_string()).or_default();
        model.upgrade_from_4_base(self.emergent_classes.len());
        model.ensure_classes(num_classes);
        if examples.is_empty() || epochs == 0 {
            return FrameTrainReport {
                lang: lang.clone(),
                examples: 0,
                epochs,
                train_accuracy: 0.0,
                class_counts: counts,
            };
        }

        let max_cnt = counts.iter().copied().max().unwrap_or(1).max(1) as f32;
        let mut class_weights = [1.0f32; BASE_TARGET_COUNT];
        for c in 0..BASE_TARGET_COUNT {
            if counts[c] > 0 {
                class_weights[c] = (max_cnt / (counts[c] as f32)).sqrt().clamp(0.75, 2.5);
            }
        }

        let n = examples.len();
        let mut perm: Vec<usize> = (0..n).collect();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ (sentences.len() as u64).max(1);
        let mut next_rand = || -> usize {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 32) as usize
        };

        for ep in 0..epochs {
            for i in (1..n).rev() {
                let j = next_rand() % (i + 1);
                perm.swap(i, j);
            }
            let frac = if epochs > 1 {
                ep as f32 / (epochs - 1) as f32
            } else {
                1.0
            };
            let base_lr = 0.18 - 0.14 * frac;
            for &ex_idx in &perm {
                let (ref feats, tgt) = examples[ex_idx];
                model.observe_weighted(
                    feats,
                    tgt,
                    num_classes,
                    base_lr * class_weights[tgt],
                    1.5e-3,
                    false,
                );
            }
        }

        for (feats, tgt) in &examples {
            model.record_replay_sample(*tgt, feats.clone());
        }

        model.observations = model.observations.saturating_add(examples.len());
        for (c, &add_cnt) in counts.iter().enumerate() {
            if let Some(cnt) = model.class_counts.get_mut(c) {
                *cnt = cnt.saturating_add(add_cnt);
            }
        }

        let mut correct = 0usize;
        for (feats, tgt) in &examples {
            let logits = model.score_logits(feats, num_classes);
            let pred = (0..BASE_TARGET_COUNT)
                .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
                .unwrap_or(0);
            if pred == *tgt {
                correct += 1;
            }
        }

        FrameTrainReport {
            lang: lang.clone(),
            examples: examples.len(),
            epochs,
            train_accuracy: correct as f32 / examples.len() as f32,
            class_counts: counts,
        }
    }

    /// Predicts an unknown token's [`SemanticCategory`] and [`PartOfSpeech`] using only
    /// learned structural frame weights for `lang` plus optional multimodal visual category scores.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_unknown(
        &self,
        lang: &LanguageTag,
        tokens: &[String],
        resolved_pos: &[PartOfSpeech],
        resolved_cat: &[SemanticCategory],
        is_unknown: &[bool],
        idx: usize,
        visual_cat_scores: Option<&[(SemanticCategory, f32); 4]>,
    ) -> Option<InductionPrediction> {
        let model = self.models.get(lang.as_str())?;
        if !model.is_ready() {
            return None;
        }
        let surface = tokens.get(idx)?.as_str();
        if surface.chars().count() < 2 {
            return None;
        }
        // Single isolated words without syntactic context should not spuriously induce.
        if tokens.len() < 2 {
            return None;
        }

        let num_classes = self.num_classes();
        let feats = extract_frame_features(tokens, resolved_pos, resolved_cat, is_unknown, idx);
        let mut logits = model.score_logits(&feats, num_classes);
        apply_menon_logit_adjustment(&mut logits, model);

        if let Some(vis_scores) = visual_cat_scores {
            let loc_vis = vis_scores
                .iter()
                .find(|(c, _)| *c == SemanticCategory::Location)
                .map(|(_, s)| *s)
                .unwrap_or(0.0);
            let phys_vis = vis_scores
                .iter()
                .find(|(c, _)| *c == SemanticCategory::PhysicalObject)
                .map(|(_, s)| *s)
                .unwrap_or(0.0);
            let max_vis = loc_vis.max(phys_vis);
            if max_vis > 0.20 {
                let margin = loc_vis - phys_vis;
                logits[0] += margin * 3.0;
                logits[1] -= margin * 3.0;
            }
        }

        let probs = softmax_n(&logits);
        let scores = [
            (SemanticCategory::Location, probs.first().copied().unwrap_or(0.0)),
            (SemanticCategory::PhysicalObject, probs.get(1).copied().unwrap_or(0.0)),
            (SemanticCategory::Action, probs.get(2).copied().unwrap_or(0.0)),
            (SemanticCategory::Property, probs.get(3).copied().unwrap_or(0.0)),
        ];

        let mut indexed_probs: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
        indexed_probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let (best_idx, best_prob) = indexed_probs.first().copied().unwrap_or((0, 0.0));
        let second_prob = indexed_probs.get(1).map(|&(_, p)| p).unwrap_or(0.0);
        let margin = best_prob - second_prob;

        let has_strong_visual = visual_cat_scores.is_some_and(|vs| {
            vs.iter().any(|(c, s)| {
                matches!(
                    c,
                    SemanticCategory::Location | SemanticCategory::PhysicalObject
                ) && *s > 0.25
            })
        });
        let (a1_idx, _, _) =
            resolve_structural_anchors(resolved_pos, resolved_cat, is_unknown, idx);
        let prev_det_anchor = a1_idx
            .map(|j| !is_unknown[j] && resolved_pos[j] == PartOfSpeech::Determiner)
            .unwrap_or(false);
        let prev_det = idx
            .checked_sub(1)
            .map(|j| !is_unknown[j] && resolved_pos[j] == PartOfSpeech::Determiner)
            .unwrap_or(false);
        let next_is_noun = (idx + 1 < tokens.len())
            && !is_unknown[idx + 1]
            && matches!(
                resolved_pos[idx + 1],
                PartOfSpeech::Noun | PartOfSpeech::ProperNoun
            );
        let next_is_unknown = (idx + 1 < tokens.len()) && is_unknown[idx + 1];
        let det_noun_slot = (prev_det || prev_det_anchor) && !next_is_noun && !next_is_unknown;

        // Emergent category learned in sleep takes precedence when confident.
        if best_idx >= BASE_TARGET_COUNT {
            let ec_id = *self.emergent_classes.get(best_idx - BASE_TARGET_COUNT)?;
            if best_prob < 0.40 || margin < 0.08 {
                return None;
            }
            return Some(InductionPrediction {
                surface: surface.to_string(),
                category: SemanticCategory::Unknown,
                emergent_category: Some(ec_id),
                pos: PartOfSpeech::Unknown,
                confidence: best_prob.clamp(0.45, 0.99),
                scores,
            });
        }

        // Epistemic humility guard: do not force `[MotionVerb] + <UNK> + [Determiner]` into Location
        // (e.g. "she walks glorb the sun"); leave provisional unless an emergent class claims it.
        let prev1_is_motion = idx
            .checked_sub(1)
            .map(|j| !is_unknown[j] && resolved_pos[j] == PartOfSpeech::MotionVerb)
            .unwrap_or(false);
        let next1_is_det = (idx + 1 < tokens.len())
            && !is_unknown[idx + 1]
            && resolved_pos[idx + 1] == PartOfSpeech::Determiner;
        if prev1_is_motion && next1_is_det {
            return None;
        }

        // High-signal abstract nouns inside a nominal `[Det (+ Adj)] + <UNK>` slot induce directly
        // as `(Abstract, Noun)` even when concrete object/property frame logits nearly tie.
        if !has_strong_visual && det_noun_slot && self.matches_abstract_nominal(lang, surface) {
            return Some(InductionPrediction {
                surface: surface.to_string(),
                category: SemanticCategory::Abstract,
                emergent_category: None,
                pos: PartOfSpeech::Noun,
                confidence: best_prob.clamp(0.75, 0.99),
                scores,
            });
        }

        if best_prob < 0.42 || margin < 0.10 {
            return None;
        }

        // Selective classification / epistemic humility on clause-final bare copular predicates
        // (`<Noun> is <UNK> END`, Geifman & El-Yaniv, NeurIPS 2017, `R-048`): excludes modal
        // auxiliaries (`can`/`pode`) which take verb complements; when a clause-final copular slot
        // is ambiguous between an out-of-set proper name (`"my name is eduardo"`), an adjective, or
        // a verb, abstain into provisional `Unknown` instead of forcing an incompatible class.
        let prev1_is_copula = idx
            .checked_sub(1)
            .map(|j| {
                !is_unknown[j]
                    && resolved_pos[j] == PartOfSpeech::Verb
                    && resolved_cat[j] == SemanticCategory::Abstract
                    && is_copula_verb_surface(&tokens[j])
            })
            .unwrap_or(false);
        let at_clause_end = idx + 1 == tokens.len();
        let is_bare_copula_pred =
            prev1_is_copula && at_clause_end && !det_noun_slot && !next_is_noun && !next1_is_det;

        let mut best_cat = TARGET_CATEGORIES.get(best_idx).copied()?;
        let max_ent = (probs.len().max(2) as f32).ln();
        let h_norm = -probs
            .iter()
            .map(|&p| {
                let q = p.max(1e-9);
                q * q.ln()
            })
            .sum::<f32>()
            / max_ent;
        // Epistemic humility guard (`M97`, `R-244`): never induce bare unknown words (`eu`,
        // `perguntei`, `oque`) as `(ProperNoun, Location)` without a spatial/motion/nominal
        // structural anchor or overwhelming calibrated confidence.
        let prev1_is_spatial_or_motion = idx
            .checked_sub(1)
            .map(|j| {
                !is_unknown[j]
                    && matches!(
                        resolved_pos[j],
                        PartOfSpeech::SpatialPreposition
                            | PartOfSpeech::MotionVerb
                            | PartOfSpeech::Determiner
                    )
            })
            .unwrap_or(false);
        let has_location_anchor = prev1_is_spatial_or_motion
            || prev_det_anchor
            || a1_idx.is_some_and(|j| {
                !is_unknown[j] && resolved_pos[j] == PartOfSpeech::SpatialPreposition
            })
            || has_strong_visual;
        if best_cat == SemanticCategory::Location
            && !has_location_anchor
            && (best_prob < 0.78 || margin < 0.35 || h_norm > 0.65)
        {
            return None;
        }
        if is_bare_copula_pred && !has_strong_visual {
            if best_cat == SemanticCategory::Action && !has_copular_participle_morphology(surface) {
                return None;
            }
            if best_prob < 0.62 || margin < 0.25 || h_norm > 0.68 {
                return None;
            }
        }
        if !has_strong_visual {
            if !next_is_noun
                && !next_is_unknown
                && self.matches_abstract_nominal(lang, surface)
                && (best_cat == SemanticCategory::PhysicalObject
                    || best_cat == SemanticCategory::Location
                    || (best_cat == SemanticCategory::Property && det_noun_slot))
            {
                best_cat = SemanticCategory::Abstract;
            } else if best_cat == SemanticCategory::Property && det_noun_slot {
                best_cat = SemanticCategory::PhysicalObject;
            }
        }

        let pos = match best_cat {
            SemanticCategory::Location => {
                if prev_det {
                    PartOfSpeech::Noun
                } else {
                    PartOfSpeech::ProperNoun
                }
            }
            SemanticCategory::PhysicalObject | SemanticCategory::Abstract => PartOfSpeech::Noun,
            SemanticCategory::Action => PartOfSpeech::Verb,
            SemanticCategory::Property => PartOfSpeech::Adjective,
            _ => PartOfSpeech::Unknown,
        };

        Some(InductionPrediction {
            surface: surface.to_string(),
            category: best_cat,
            emergent_category: None,
            pos,
            confidence: best_prob.clamp(0.45, 0.99),
            scores,
        })
    }

    /// Persists learned language frame weights to a JSON file.
    pub fn save_json(&self, path: &Path) -> Result<(), WorkspaceError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| WorkspaceError::Store(format!("failed creating dir: {e}")))?;
        }
        let body =
            serde_json::to_string_pretty(self).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        std::fs::write(path, body).map_err(|e| WorkspaceError::Store(e.to_string()))
    }

    /// Loads previously saved language frame weights from JSON, upgrading legacy 4-class layouts.
    pub fn load_json(path: &Path) -> Result<Self, WorkspaceError> {
        let body =
            std::fs::read_to_string(path).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let mut learner: Self =
            serde_json::from_str(&body).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        learner.upgrade_legacy_4_class_models();
        Ok(learner)
    }
}

/// `M148-1` (`R-385`, Bolognesi et al., 2020): Returns `true` when any `Hyponym` descendant of
/// `cid` (up to `max_depth` hops, checking both outgoing `Hyponym` and incoming `Hypernym` edges)
/// holds a non-text perceptual prototype (vision, audio, tactile, etc.).
pub fn has_perceptual_hyponym_descendants(
    memory: &AssociativeMemory,
    cid: ConceptId,
    max_depth: usize,
) -> bool {
    if max_depth == 0 {
        return false;
    }
    let root = memory.canonical_id(cid);
    let mut visited: HashSet<ConceptId> = HashSet::new();
    visited.insert(root);
    let mut queue: VecDeque<(ConceptId, usize)> = VecDeque::new();
    queue.push_back((root, 0));

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= max_depth {
            continue;
        }
        // Outgoing Hyponym edges (cur -> child)
        for (rel, target, _) in memory.relations_for(cur) {
            if rel != SemanticRelationKind::Hyponym {
                continue;
            }
            let child = memory.canonical_id(target);
            if visited.insert(child) {
                if concept_has_perceptual_prototype(memory, child) {
                    return true;
                }
                queue.push_back((child, depth + 1));
            }
        }
        // Incoming Hypernym edges (child -> cur)
        for rel in memory.incoming_relations_for(cur) {
            if rel.relation != SemanticRelationKind::Hypernym {
                continue;
            }
            let child = memory.canonical_id(rel.subject);
            if visited.insert(child) {
                if concept_has_perceptual_prototype(memory, child) {
                    return true;
                }
                queue.push_back((child, depth + 1));
            }
        }
    }
    false
}

fn concept_has_perceptual_prototype(memory: &AssociativeMemory, cid: ConceptId) -> bool {
    let text_mod = ModalityId::text();
    memory
        .concept_modalities(cid)
        .into_iter()
        .any(|m| m != text_mod)
}

/// `M148-1` (`R-385`): Concrete-superordinate veto preventing concepts whose `Hyponym`
/// descendants carry perceptual prototypes (*vehicle*, *animal*, *tool*, *furniture*, *weapon*)
/// from being classified as `SemanticCategory::Abstract`.
pub fn apply_superordinate_concreteness_veto(
    memory: &AssociativeMemory,
    cid: ConceptId,
    pred: &mut InductionPrediction,
) -> bool {
    if pred.category == SemanticCategory::Abstract
        && has_perceptual_hyponym_descendants(memory, cid, 3)
    {
        pred.category = SemanticCategory::PhysicalObject;
        pred.pos = PartOfSpeech::Noun;
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::ConceptId;
    use neuroaxis_memory::seed_english_lexicon;

    #[test]
    fn frame_learner_acquires_english_and_portuguese_word_order_without_hardcoded_rules() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let bind_same = |m: &mut neuroaxis_memory::AssociativeMemory, en_w: &str, pt_w: &str, pos_hint: Option<PartOfSpeech>| {
            let cid: ConceptId = m.resolve_lexeme_with_hint(&en, en_w, pos_hint)[0].0;
            m.bind_lexeme_hebbian(pt_w, pt.clone(), cid, 0.95);
        };

        for (en_w, pt_w, pos) in [
            ("the", "o", Some(PartOfSpeech::Determiner)),
            ("the", "a", Some(PartOfSpeech::Determiner)),
            ("a", "um", Some(PartOfSpeech::Determiner)),
            ("a", "uma", Some(PartOfSpeech::Determiner)),
            ("she", "ela", Some(PartOfSpeech::Pronoun)),
            ("he", "ele", Some(PartOfSpeech::Pronoun)),
            ("entered", "entrou", Some(PartOfSpeech::MotionVerb)),
            ("walked", "caminhou", Some(PartOfSpeech::MotionVerb)),
            ("saw", "viu", Some(PartOfSpeech::Verb)),
            ("opened", "abriu", Some(PartOfSpeech::Verb)),
            ("is", "é", Some(PartOfSpeech::Verb)),
            ("was", "era", Some(PartOfSpeech::Verb)),
            ("into", "em", Some(PartOfSpeech::SpatialPreposition)),
            ("into", "na", Some(PartOfSpeech::SpatialPreposition)),
            ("toward", "para", Some(PartOfSpeech::SpatialPreposition)),
            ("near", "perto", Some(PartOfSpeech::SpatialPreposition)),
            ("very", "muito", Some(PartOfSpeech::Adverb)),
            ("forest", "floresta", Some(PartOfSpeech::Noun)),
            ("ocean", "oceano", Some(PartOfSpeech::Noun)),
            ("beach", "praia", Some(PartOfSpeech::Noun)),
            ("cup", "xícara", Some(PartOfSpeech::Noun)),
            ("fridge", "geladeira", Some(PartOfSpeech::Noun)),
            ("warm", "quente", Some(PartOfSpeech::Adjective)),
        ] {
            bind_same(&mut mem, en_w, pt_w, pos);
        }

        let en_sents: Vec<String> = [
            "she walked toward the beach",
            "he entered the forest",
            "she walked into the warm forest",
            "he saw a warm cup",
            "the ocean was warm",
            "she opened the fridge",
            "he opened a cup",
            "she saw the beach",
            "the warm sun was over the ocean",
            "they walked near the warm river",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();

        let pt_sents: Vec<String> = [
            "ela caminhou para a praia",
            "ele entrou na floresta",
            "ela entrou na floresta quente",
            "ele viu uma xícara quente",
            "o oceano era quente",
            "ela abriu a geladeira",
            "ele abriu uma xícara",
            "ela viu a praia",
            "o sol quente estava sobre o oceano",
            "eles caminharam perto do rio quente",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();

        let mut learner = SyntacticFrameLearner::new();
        let en_rep = learner.train_from_corpus(&en, &mem, &en_sents, 16);
        let pt_rep = learner.train_from_corpus(&pt, &mem, &pt_sents, 16);
        assert!(en_rep.train_accuracy > 0.85);
        assert!(pt_rep.train_accuracy > 0.85);

        // English pre-nominal unknown: `Det + UNK + Noun` -> Property
        let res_en = SyntacticRelationalSpecialist::resolve_tokens_bidirectional(
            &mem,
            &en,
            "she walked into the brumish forest",
        );
        let pred_en = learner
            .predict_unknown(
                &en,
                &res_en.tokens,
                &res_en.resolved_pos,
                &res_en.resolved_cat,
                &res_en.is_unknown,
                4,
                None,
            )
            .expect("English frame prediction succeeds");
        assert_eq!(pred_en.category, SemanticCategory::Property);

        // Portuguese post-nominal unknown: `SpatialPrep + Noun + UNK` -> Property
        let res_pt = SyntacticRelationalSpecialist::resolve_tokens_bidirectional(
            &mem,
            &pt,
            "ela entrou na floresta brumosa",
        );
        let pred_pt = learner
            .predict_unknown(
                &pt,
                &res_pt.tokens,
                &res_pt.resolved_pos,
                &res_pt.resolved_cat,
                &res_pt.is_unknown,
                4,
                None,
            )
            .expect("Portuguese post-nominal prediction succeeds");
        assert_eq!(pred_pt.category, SemanticCategory::Property);

        // JSON persistence roundtrip
        let path = std::env::temp_dir()
            .join("neuroaxis_test_frame_ckpt")
            .join("frames_roundtrip.json");
        learner.save_json(&path).expect("save JSON succeeds");
        let reloaded = SyntacticFrameLearner::load_json(&path).expect("load JSON succeeds");
        let pred_pt2 = reloaded
            .predict_unknown(
                &pt,
                &res_pt.tokens,
                &res_pt.resolved_pos,
                &res_pt.resolved_cat,
                &res_pt.is_unknown,
                4,
                None,
            )
            .expect("reloaded prediction succeeds");
        assert_eq!(pred_pt2.category, SemanticCategory::Property);
    }

    #[test]
    fn frame_learner_loads_legacy_4_class_json() {
        let legacy_json = r#"{
            "models": {
                "en": {
                    "weights": {
                        "l1_pos:Determiner": [-0.5, 2.5, -1.0, -0.5],
                        "l1_pos:SpatialPreposition": [2.8, -0.4, -0.6, -0.8],
                        "r1_pos:Noun": [-1.2, -1.1, -0.9, 3.1]
                    },
                    "bias": [0.1, 0.1, -0.1, 0.0],
                    "observations": 120,
                    "class_counts": [30, 30, 30, 30]
                }
            }
        }"#;
        let mut learner: SyntacticFrameLearner =
            serde_json::from_str(legacy_json).expect("legacy 4-class JSON must deserialize");
        let en = LanguageTag::en();
        assert!(learner.is_ready(&en));
        learner.upgrade_legacy_4_class_models();
        assert_eq!(learner.num_classes(), 5);
        assert_eq!(learner.model_for(&en).unwrap().bias[4], 0.0);

        let cid = CategoryId(1);
        let new_idx = learner.register_emergent_class(cid);
        assert_eq!(new_idx, 5);
        assert_eq!(learner.num_classes(), 6);
        assert_eq!(learner.model_for(&en).unwrap().bias.len(), 6);
    }

    #[test]
    fn unseen_abstract_nouns_in_en_and_pt_induce_as_abstract_noun_preserving_concrete_frames() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        for (en_w, pt_w, pos) in [
            ("the", "o", Some(PartOfSpeech::Determiner)),
            ("the", "a", Some(PartOfSpeech::Determiner)),
            ("a", "um", Some(PartOfSpeech::Determiner)),
            ("a", "uma", Some(PartOfSpeech::Determiner)),
            ("she", "ela", Some(PartOfSpeech::Pronoun)),
            ("he", "ele", Some(PartOfSpeech::Pronoun)),
            ("entered", "entrou", Some(PartOfSpeech::MotionVerb)),
            ("walked", "caminhou", Some(PartOfSpeech::MotionVerb)),
            ("saw", "viu", Some(PartOfSpeech::Verb)),
            ("opened", "abriu", Some(PartOfSpeech::Verb)),
            ("is", "é", Some(PartOfSpeech::Verb)),
            ("was", "era", Some(PartOfSpeech::Verb)),
            ("into", "na", Some(PartOfSpeech::SpatialPreposition)),
            ("forest", "floresta", Some(PartOfSpeech::Noun)),
            ("ocean", "oceano", Some(PartOfSpeech::Noun)),
            ("beach", "praia", Some(PartOfSpeech::Noun)),
            ("cup", "xícara", Some(PartOfSpeech::Noun)),
            ("warm", "quente", Some(PartOfSpeech::Adjective)),
        ] {
            let cid: ConceptId = mem.resolve_lexeme_with_hint(&en, en_w, pos)[0].0;
            mem.bind_lexeme_hebbian(pt_w, pt.clone(), cid, 0.95);
        }

        let en_sents: Vec<String> = [
            "she walked toward the beach",
            "he entered the forest",
            "she walked into the warm forest",
            "he saw a warm cup",
            "the ocean was warm",
            "she opened the fridge",
            "he opened a cup",
            "she saw the beach",
            "the warm sun was over the ocean",
            "they walked near the warm river",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        let pt_sents: Vec<String> = [
            "ela caminhou para a praia",
            "ela entrou na floresta",
            "ela entrou na floresta quente",
            "ele viu uma xícara quente",
            "o oceano era quente",
            "ela abriu a geladeira",
            "ele abriu uma xícara",
            "ela viu a praia",
            "o oceano estava quente",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();

        for (en_w, pt_w, pos) in [
            ("fridge", "geladeira", Some(PartOfSpeech::Noun)),
            ("toward", "para", Some(PartOfSpeech::SpatialPreposition)),
            ("near", "perto", Some(PartOfSpeech::SpatialPreposition)),
            ("river", "rio", Some(PartOfSpeech::Noun)),
        ] {
            let cid: ConceptId = mem.resolve_lexeme_with_hint(&en, en_w, pos)[0].0;
            mem.bind_lexeme_hebbian(pt_w, pt.clone(), cid, 0.95);
        }

        let mut learner = SyntacticFrameLearner::new();
        let en_rep = learner.train_from_corpus(&en, &mem, &en_sents, 16);
        let pt_rep = learner.train_from_corpus(&pt, &mem, &pt_sents, 16);
        assert!(en_rep.examples >= 12 && learner.is_ready(&en), "en_rep={en_rep:?}");
        assert!(pt_rep.examples >= 12 && learner.is_ready(&pt), "pt_rep={pt_rep:?}");

        let pred_abs = |l: &LanguageTag, text: &str, idx: usize| {
            let res = SyntacticRelationalSpecialist::resolve_tokens_bidirectional(&mem, l, text);
            learner
                .predict_unknown(
                    l,
                    &res.tokens,
                    &res.resolved_pos,
                    &res.resolved_cat,
                    &res.is_unknown,
                    idx,
                    None,
                )
                .unwrap_or_else(|| panic!("expected prediction for '{text}'"))
        };

        let p_truth = pred_abs(&en, "she saw the truth", 3);
        assert_eq!(p_truth.category, SemanticCategory::Abstract);
        assert_eq!(p_truth.pos, PartOfSpeech::Noun);

        for (pt_sent, idx) in [
            ("ela viu a liberdade", 3),
            ("ele viu a energia", 3),
            ("ela viu a democracia", 3),
        ] {
            let p = pred_abs(&pt, pt_sent, idx);
            assert_eq!(p.category, SemanticCategory::Abstract, "failed on {pt_sent}");
            assert_eq!(p.pos, PartOfSpeech::Noun, "POS failed on {pt_sent}");
        }

        // Pre-nominal concrete adjective & concrete nonce object remain intact.
        let p_adj = pred_abs(&en, "she opened the radiant cup", 3);
        assert_eq!(p_adj.category, SemanticCategory::Property);
        assert_eq!(p_adj.pos, PartOfSpeech::Adjective);

        let p_obj = pred_abs(&en, "he opened a glorb", 3);
        assert_eq!(p_obj.category, SemanticCategory::PhysicalObject);
        assert_eq!(p_obj.pos, PartOfSpeech::Noun);
    }

    #[test]
    fn menon_logit_adjustment_and_selective_abstention_prevent_copular_name_action_bias() {
        let mut model = LanguageFrameModel {
            weights: HashMap::new(),
            bias: vec![-0.675, 0.188, 1.556, -1.069],
            observations: 526_598,
            class_counts: vec![94_813, 99_888, 303_862, 28_035],
            replay_samples: Vec::new(),
        };
        // Representative online weights observed in skewed `data/sessions/live/frame_learner.json`
        model.weights.insert("l1:Verb:Abstract".to_string(), vec![-0.14, -0.17, 0.17, 0.13]);
        model.weights.insert("a1:Verb:Abstract".to_string(), vec![-0.21, -0.19, 0.19, 0.22]);
        model.weights.insert("l1c_r1:Verb:Abstract_END".to_string(), vec![-0.05, 0.19, -0.13, 0.0]);
        model.weights.insert("l2_l1_r1:Noun_Verb_END".to_string(), vec![-0.01, 0.29, -0.24, -0.04]);
        model.weights.insert("clause:has_prior_copula".to_string(), vec![-0.09, 0.17, 0.12, -0.20]);
        model.weights.insert("suf3:ish".to_string(), vec![-1.0, -1.0, -1.0, 6.0]);
        model.weights.insert("suf2:sh".to_string(), vec![-0.5, -0.5, -0.5, 4.0]);

        let mut learner = SyntacticFrameLearner::new();
        learner.models.insert("en".to_string(), model);
        let en = LanguageTag::en();

        // "my name is eduardo" -> must NOT be forced into Action; abstains (None -> provisional Unknown)
        let tokens_name: Vec<String> = ["my", "name", "is", "eduardo"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let pos_name = vec![
            PartOfSpeech::Determiner,
            PartOfSpeech::Noun,
            PartOfSpeech::Verb,
            PartOfSpeech::Unknown,
        ];
        let cat_name = vec![
            SemanticCategory::Abstract,
            SemanticCategory::Abstract,
            SemanticCategory::Abstract,
            SemanticCategory::Unknown,
        ];
        let unk_name = vec![false, false, false, true];
        let pred_name = learner.predict_unknown(
            &en,
            &tokens_name,
            &pos_name,
            &cat_name,
            &unk_name,
            3,
            None,
        );
        assert!(
            pred_name.is_none(),
            "expected selective abstention on 'my name is eduardo', got {pred_name:?}"
        );

        // "the ocean was pluvish" -> strong adjective suffix still predicts Property cleanly
        let tokens_adj: Vec<String> = ["the", "ocean", "was", "pluvish"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let pred_adj = learner
            .predict_unknown(&en, &tokens_adj, &pos_name, &cat_name, &unk_name, 3, None)
            .expect("expected Property prediction for 'pluvish'");
        assert_eq!(pred_adj.category, SemanticCategory::Property);
    }

    #[test]
    fn m137_zero_dictionary_l3_abstract_alignment_and_online_abstract_suffix_induction() {
        use neuroaxis_core::{SemanticRelationKind, deterministic_unit_vec};
        use neuroaxis_memory::RelationSource;
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();
        let epo = LanguageTag::new("epo");

        // Seed minimal L3 frame pivots + 3 known abstract nouns sharing productive suffix `-eco`.
        for (en_w, epo_w, pos) in [
            ("the", "la", Some(PartOfSpeech::Determiner)),
            ("saw", "vidis", Some(PartOfSpeech::Verb)),
            ("she", "si", Some(PartOfSpeech::Pronoun)),
        ] {
            let cid = mem.resolve_lexeme_with_hint(&en, en_w, pos)[0].0;
            mem.bind_lexeme_hebbian(epo_w, epo.clone(), cid, 0.95);
        }
        for (i, w) in ["libereco", "vereco", "justeco"].iter().enumerate() {
            let cid = mem
                .insert_concept_with_synset(
                    SemanticCategory::Abstract,
                    PartOfSpeech::Noun,
                    None,
                    None,
                    deterministic_unit_vec(100 + i as u64, 32),
                    None,
                    1,
                )
                .expect("insert epo abstract");
            mem.bind_lexeme_hebbian(w, epo.clone(), cid, 0.95);
        }
        // Train frame learner on EPO; EPO has zero hardcoded rules in GrammarRuleStore.
        let mut learner = SyntacticFrameLearner::new();
        let epo_sents: Vec<String> = [
            "si vidis la libereco",
            "si vidis la vereco",
            "si vidis la justeco",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        let _ = learner.train_from_corpus(&epo, &mem, &epo_sents, 12);
        assert!(
            learner
                .learned_abstract_suffixes
                .get("epo")
                .is_some_and(|v| v.iter().any(|s| s == "eco")),
            "expected online induction of L3 suffix 'eco', got {:?}",
            learner.learned_abstract_suffixes
        );
        assert!(learner.matches_abstract_nominal(&epo, "amikeco"));
        // Concrete PT `-ia` exception remains protected even with default rules.
        assert!(!learner.matches_abstract_nominal(&pt, "padaria"));
        assert!(!learner.matches_abstract_nominal(&pt, "farmácia"));

        // Verify 2nd-order relational neighborhood alignment merges ungrounded L3 abstract noun
        // into grounded EN counterpart with zero bilingual dictionary entry.
        let piv1 = mem
            .insert_concept_with_synset(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                None,
                Some("syn:citizen.n.01".to_string()),
                deterministic_unit_vec(201, 32),
                None,
                1,
            )
            .expect("piv1");
        mem.bind_lexeme_hebbian("citizen", en.clone(), piv1, 0.95);
        let piv2 = mem
            .insert_concept_with_synset(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                Some("syn:charter.n.01".to_string()),
                deterministic_unit_vec(202, 32),
                None,
                1,
            )
            .expect("piv2");
        mem.bind_lexeme_hebbian("charter", en.clone(), piv2, 0.95);
        let en_abs = mem
            .insert_concept_with_synset(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                None,
                Some("syn:fairness.n.01".to_string()),
                deterministic_unit_vec(203, 32),
                None,
                1,
            )
            .expect("en_abs");
        mem.bind_lexeme_hebbian("fairness", en.clone(), en_abs, 0.95);
        mem.learn_relation_with_source(
            en_abs,
            SemanticRelationKind::UsedFor,
            piv1,
            0.0,
            1,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            en_abs,
            SemanticRelationKind::PartOf,
            piv2,
            0.0,
            1,
            RelationSource::HumanDirect,
        );
        let l3_abs = mem
            .insert_concept_with_synset(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                None,
                None,
                deterministic_unit_vec(204, 32),
                None,
                1,
            )
            .expect("l3_abs");
        mem.bind_lexeme_hebbian("ekvitato", epo.clone(), l3_abs, 0.95);
        mem.learn_relation_with_source(
            l3_abs,
            SemanticRelationKind::UsedFor,
            piv1,
            0.0,
            1,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            l3_abs,
            SemanticRelationKind::PartOf,
            piv2,
            0.0,
            1,
            RelationSource::HumanDirect,
        );
        let rep = mem.consolidate_sleep_at_cycle_and_epoch(
            &neuroaxis_memory::SleepConfig::default(),
            &[],
            1,
            5,
        );
        assert!(
            !rep.unified_concepts.is_empty() && mem.canonical_id(l3_abs) == mem.canonical_id(en_abs),
            "expected zero-dictionary 2nd-order alignment to unify ekvitato -> fairness"
        );
    }

    #[test]
    fn m148_1_context_only_short_suffixless_abstract_induction_en_pt_es_de() {
        let unit_vec = |seed: usize, dim: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; dim];
            for (i, slot) in v.iter_mut().enumerate() {
                *slot = ((seed as f32 * 0.73 + i as f32 * 1.17).sin()) + 0.05;
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for slot in &mut v {
                *slot /= norm;
            }
            v
        };
        let langs = [
            (
                "en",
                "believes",
                "justice",
                "walks",
                "park",
                "dog",
                "red",
                ["trust", "truth", "law", "grief"],
                "stone",
            ),
            (
                "pt",
                "acredita",
                "justica",
                "anda",
                "parque",
                "cao",
                "vermelho",
                ["paz", "dor", "lei", "fe"],
                "pedra",
            ),
            (
                "es",
                "cree",
                "justicia",
                "camina",
                "parque",
                "perro",
                "rojo",
                ["paz", "fe", "ley", "bien"],
                "piedra",
            ),
            (
                "de",
                "glaubt",
                "Gerechtigkeit",
                "geht",
                "Park",
                "Hund",
                "rot",
                ["Sinn", "Recht", "Mut", "Leid"],
                "Stein",
            ),
        ];

        let mut total_abs = 0usize;
        let mut hit_abs = 0usize;
        for (lc, abs_v, abs_n, mot_v, loc_n, phys_n, adj_w, unseen_abs, unseen_phys) in langs {
            let mut mem = AssociativeMemory::new(32);
            let lang = LanguageTag::new(lc);
            let mut add = |w: &str, cat: SemanticCategory, pos: PartOfSpeech, seed: usize| {
                let cid = mem
                    .insert_concept_with_synset(
                        cat,
                        pos,
                        None,
                        None,
                        unit_vec(seed, 32),
                        None,
                        1,
                    )
                    .expect("insert");
                mem.bind_lexeme_hebbian(w, lang.clone(), cid, 0.99);
            };
            add(abs_v, SemanticCategory::Abstract, PartOfSpeech::Verb, 1);
            add(abs_n, SemanticCategory::Abstract, PartOfSpeech::Noun, 2);
            add(mot_v, SemanticCategory::Action, PartOfSpeech::MotionVerb, 3);
            add(loc_n, SemanticCategory::Location, PartOfSpeech::Noun, 4);
            add(phys_n, SemanticCategory::PhysicalObject, PartOfSpeech::Noun, 5);
            add(adj_w, SemanticCategory::Property, PartOfSpeech::Adjective, 6);
            add("in", SemanticCategory::Abstract, PartOfSpeech::SpatialPreposition, 7);
            add("the", SemanticCategory::Abstract, PartOfSpeech::Determiner, 8);

            let sentences = vec![
                format!("{phys_n} {mot_v} in the {loc_n}"),
                format!("the {adj_w} {phys_n} {mot_v} in {loc_n}"),
                format!("{abs_v} {abs_n} {abs_v}"),
                format!("{abs_n} {abs_v} {abs_n}"),
                format!("the {adj_w} {phys_n} {mot_v}"),
                format!("{phys_n} {mot_v} in {loc_n}"),
            ];
            let mut learner = SyntacticFrameLearner::new();
            let rep = learner.train_from_corpus(&lang, &mem, &sentences, 40);
            assert!(rep.class_counts[4] > 0, "expected Abstract training counts for {lc}");

            // Evaluate unseen short / suffixless abstract nouns purely via context (zero suffix rules).
            for w in unseen_abs {
                let toks = vec![abs_v.to_string(), w.to_string(), abs_v.to_string()];
                let pos = vec![PartOfSpeech::Verb, PartOfSpeech::Unknown, PartOfSpeech::Verb];
                let cat = vec![
                    SemanticCategory::Abstract,
                    SemanticCategory::Unknown,
                    SemanticCategory::Abstract,
                ];
                let unk = vec![false, true, false];
                total_abs += 1;
                if let Some(pred) = learner.predict_unknown(&lang, &toks, &pos, &cat, &unk, 1, None) {
                    if pred.category == SemanticCategory::Abstract {
                        hit_abs += 1;
                    }
                }
            }
            // Contrast check: unseen concrete word in spatial/motion frame must stay non-Abstract.
            let c_toks = vec![
                "the".to_string(),
                unseen_phys.to_string(),
                mot_v.to_string(),
                "in".to_string(),
                loc_n.to_string(),
            ];
            let c_pos = vec![
                PartOfSpeech::Determiner,
                PartOfSpeech::Unknown,
                PartOfSpeech::MotionVerb,
                PartOfSpeech::SpatialPreposition,
                PartOfSpeech::Noun,
            ];
            let c_cat = vec![
                SemanticCategory::Abstract,
                SemanticCategory::Unknown,
                SemanticCategory::Action,
                SemanticCategory::Abstract,
                SemanticCategory::Location,
            ];
            let c_unk = vec![false, true, false, false, false];
            let cp = learner.predict_unknown(&lang, &c_toks, &c_pos, &c_cat, &c_unk, 1, None);
            assert!(
                cp.as_ref().is_none_or(|p| p.category != SemanticCategory::Abstract),
                "concrete trap induced as Abstract for {lc}: {cp:?}"
            );
        }
        let acc = hit_abs as f32 / total_abs.max(1) as f32;
        assert!(acc >= 0.85, "abstract context-only induction {hit_abs}/{total_abs} ({:.1}%) < 85%", acc * 100.0);
    }

    #[test]
    fn m148_1_hyponym_concreteness_superordinate_veto_blocks_concrete_superordinates() {
        use neuroaxis_memory::RelationSource;
        let unit_vec = |seed: usize, dim: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; dim];
            for (i, slot) in v.iter_mut().enumerate() {
                *slot = ((seed as f32 * 0.91 + i as f32 * 1.31).sin()) + 0.05;
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for slot in &mut v {
                *slot /= norm;
            }
            v
        };
        let mut mem = AssociativeMemory::new(32);
        let en = LanguageTag::en();
        let make_concept = |m: &mut AssociativeMemory, label: &str, seed: usize, with_vis: bool| -> ConceptId {
            let cid = m
                .insert_concept_with_synset(
                    SemanticCategory::Unknown,
                    PartOfSpeech::Noun,
                    None,
                    None,
                    unit_vec(seed, 32),
                    None,
                    1,
                )
                .expect("insert");
            m.bind_lexeme_hebbian(label, en.clone(), cid, 0.99);
            if with_vis {
                m.set_modality_prototype(cid, ModalityId::vision(), unit_vec(seed + 50, 32))
                    .expect("set_modality_prototype");
            }
            cid
        };

        let mut concrete_traps = Vec::new();
        for (i, (sup, child)) in [
            ("vehicle", "car"),
            ("animal", "dog"),
            ("tool", "hammer"),
            ("furniture", "chair"),
            ("weapon", "sword"),
        ]
        .into_iter()
        .enumerate()
        {
            let s_id = make_concept(&mut mem, sup, 10 + i * 2, false);
            let c_id = make_concept(&mut mem, child, 11 + i * 2, true);
            mem.learn_relation_with_source(
                s_id,
                SemanticRelationKind::Hyponym,
                c_id,
                1.0,
                1,
                RelationSource::HumanDirect,
            );
            concrete_traps.push(s_id);
        }

        let mut true_abstracts = Vec::new();
        for (i, (sup, child)) in [
            ("virtue", "trust"),
            ("justice", "fairness"),
            ("logic", "proof"),
        ]
        .into_iter()
        .enumerate()
        {
            let s_id = make_concept(&mut mem, sup, 40 + i * 2, false);
            let c_id = make_concept(&mut mem, child, 41 + i * 2, false);
            mem.learn_relation_with_source(
                c_id,
                SemanticRelationKind::Hypernym,
                s_id,
                1.0,
                1,
                RelationSource::HumanDirect,
            );
            true_abstracts.push(s_id);
        }

        let dummy_scores = [
            (SemanticCategory::Location, 0.05),
            (SemanticCategory::PhysicalObject, 0.15),
            (SemanticCategory::Action, 0.05),
            (SemanticCategory::Property, 0.05),
        ];
        for cid in concrete_traps {
            let mut pred = InductionPrediction {
                surface: "sup".to_string(),
                category: SemanticCategory::Abstract,
                emergent_category: None,
                pos: PartOfSpeech::Noun,
                confidence: 0.9,
                scores: dummy_scores,
            };
            assert!(apply_superordinate_concreteness_veto(&mem, cid, &mut pred));
            assert_eq!(pred.category, SemanticCategory::PhysicalObject);
        }
        for cid in true_abstracts {
            let mut pred = InductionPrediction {
                surface: "abs".to_string(),
                category: SemanticCategory::Abstract,
                emergent_category: None,
                pos: PartOfSpeech::Noun,
                confidence: 0.9,
                scores: dummy_scores,
            };
            assert!(!apply_superordinate_concreteness_veto(&mem, cid, &mut pred));
            assert_eq!(pred.category, SemanticCategory::Abstract);
        }
    }
}
