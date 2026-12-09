//! Language-agnostic self-supervised syntactic frame learner for 4-category zero-shot induction.
//!
//! Instead of hardcoding language-specific grammar rules (such as English adj-noun vs Portuguese
//! noun-adj order), [`SyntacticFrameLearner`] learns each language's structural frame weights
//! directly by masking known tokens inside natural utterances and predicting their ontological
//! [`SemanticCategory`] from universal POS/category context features.

use std::collections::HashMap;
use std::path::Path;

use noema_core::{LanguageTag, PartOfSpeech, SemanticCategory};
use noema_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::model::WorkspaceError;
use crate::specialists::{InductionPrediction, ResolvedUtterance, SyntacticRelationalSpecialist};

/// The 4 inductive target categories learned by [`SyntacticFrameLearner`].
pub const TARGET_CATEGORIES: [SemanticCategory; 4] = [
    SemanticCategory::Location,
    SemanticCategory::PhysicalObject,
    SemanticCategory::Action,
    SemanticCategory::Property,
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

fn softmax_4(logits: [f32; 4]) -> [f32; 4] {
    let max_l = logits.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let mut exps = [0.0f32; 4];
    let mut sum = 0.0f32;
    for (dst, &l) in exps.iter_mut().zip(logits.iter()) {
        let e = (l - max_l).exp();
        *dst = e;
        sum += e;
    }
    let inv = if sum > 1e-8 && sum.is_finite() {
        1.0 / sum
    } else {
        0.25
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
    pub class_counts: [usize; 4],
}

/// Per-language online multinomial logistic classifier over structural frame features.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LanguageFrameModel {
    pub weights: HashMap<String, [f32; 4]>,
    pub bias: [f32; 4],
    pub observations: usize,
    pub class_counts: [usize; 4],
}

impl LanguageFrameModel {
    fn score_logits(&self, features: &[(String, f32)]) -> [f32; 4] {
        let mut logits = self.bias;
        for (name, val) in features {
            if let Some(w) = self.weights.get(name) {
                for c in 0..4 {
                    logits[c] += w[c] * (*val);
                }
            }
        }
        logits
    }

    fn observe_weighted(&mut self, features: &[(String, f32)], target_idx: usize, step_lr: f32, l2: f32) {
        if target_idx >= 4 {
            return;
        }
        let logits = self.score_logits(features);
        let probs = softmax_4(logits);

        for c in 0..4 {
            let target = if c == target_idx { 1.0f32 } else { 0.0f32 };
            let grad = probs[c] - target;
            self.bias[c] = (self.bias[c] - step_lr * grad).clamp(-8.0, 8.0);
        }

        let decay = (1.0 - step_lr * l2).clamp(0.0, 1.0);
        for (name, val) in features {
            let entry = self.weights.entry(name.clone()).or_insert([0.0f32; 4]);
            for c in 0..4 {
                let target = if c == target_idx { 1.0f32 } else { 0.0f32 };
                let grad = (probs[c] - target) * (*val);
                entry[c] = (entry[c] * decay - step_lr * grad).clamp(-8.0, 8.0);
            }
        }
    }

    fn is_ready(&self) -> bool {
        self.observations >= 12 && self.class_counts.iter().all(|&cnt| cnt > 0)
    }
}

/// Self-supervised multilingual frame learner mapping `(LanguageTag -> LanguageFrameModel)`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SyntacticFrameLearner {
    pub models: HashMap<String, LanguageFrameModel>,
}

impl SyntacticFrameLearner {
    /// Creates an empty learner with no per-language frame models yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when `lang` has observed enough balanced frames across all 4 categories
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
        let model = self.models.entry(lang.as_str().to_string()).or_default();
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
            model.observe_weighted(&feats, target_idx, 0.04, 1.5e-3);
            model.observations += 1;
            model.class_counts[target_idx] += 1;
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
        let mut examples: Vec<(Vec<(String, f32)>, usize)> = Vec::new();
        let mut counts = [0usize; 4];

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

        let model = self.models.entry(lang.as_str().to_string()).or_default();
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
        let mut class_weights = [1.0f32; 4];
        for c in 0..4 {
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
                model.observe_weighted(feats, tgt, base_lr * class_weights[tgt], 1.5e-3);
            }
        }

        model.observations = model.observations.saturating_add(examples.len());
        for c in 0..4 {
            model.class_counts[c] = model.class_counts[c].saturating_add(counts[c]);
        }

        let mut correct = 0usize;
        for (feats, tgt) in &examples {
            let logits = model.score_logits(feats);
            let pred = (0..4)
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

        let feats = extract_frame_features(tokens, resolved_pos, resolved_cat, is_unknown, idx);
        let mut logits = model.score_logits(&feats);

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

        let probs = softmax_4(logits);
        let scores = [
            (SemanticCategory::Location, probs[0]),
            (SemanticCategory::PhysicalObject, probs[1]),
            (SemanticCategory::Action, probs[2]),
            (SemanticCategory::Property, probs[3]),
        ];

        let mut ranked = scores;
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let (best_cat, best_prob) = ranked[0];
        let second_prob = ranked[1].1;
        let margin = best_prob - second_prob;

        if best_prob < 0.42 || margin < 0.10 {
            return None;
        }

        let prev_det = idx
            .checked_sub(1)
            .map(|j| !is_unknown[j] && resolved_pos[j] == PartOfSpeech::Determiner)
            .unwrap_or(false);

        let pos = match best_cat {
            SemanticCategory::Location => {
                if prev_det {
                    PartOfSpeech::Noun
                } else {
                    PartOfSpeech::ProperNoun
                }
            }
            SemanticCategory::PhysicalObject => PartOfSpeech::Noun,
            SemanticCategory::Action => PartOfSpeech::Verb,
            SemanticCategory::Property => PartOfSpeech::Adjective,
            _ => PartOfSpeech::Unknown,
        };

        Some(InductionPrediction {
            surface: surface.to_string(),
            category: best_cat,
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

    /// Loads previously saved language frame weights from JSON.
    pub fn load_json(path: &Path) -> Result<Self, WorkspaceError> {
        let body =
            std::fs::read_to_string(path).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        serde_json::from_str(&body).map_err(|e| WorkspaceError::Store(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema_core::ConceptId;
    use noema_memory::seed_english_lexicon;

    #[test]
    fn frame_learner_acquires_english_and_portuguese_word_order_without_hardcoded_rules() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let bind_same = |m: &mut noema_memory::AssociativeMemory, en_w: &str, pt_w: &str, pos_hint: Option<PartOfSpeech>| {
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
            .join("noema_test_frame_ckpt")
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
}
