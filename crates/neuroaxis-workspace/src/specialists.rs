//! Competitive cognitive specialists (`SyntacticRelational`, `SpatialVisual`,
//! `CausalTemporal`, `SurpriseDetector`) and broad 4-category zero-shot concept induction.

use neuroaxis_core::{
    CategoryId, CognitiveAction, ConceptId, EpisodeActionRole, EpisodeRoles, LanguageTag,
    PartOfSpeech, SemanticCategory, SemanticRelationKind, SensoryInput, SpatialRelationCue,
    blend_unit_vecs, cosine_similarity, l2_norm, l2_normalize, tokenize_words,
};
use crate::frame_learner::{SyntacticFrameLearner, extract_frame_features};
use crate::text_multiview::{TextZoom, rrf_rank};

use neuroaxis_memory::{AssociativeMemory, MemoryError, RelationLearnStatus, RelationSource};

/// Bidirectional POS-resolved representation of an utterance produced prior to concept induction.
#[derive(Debug, Clone)]
pub struct ResolvedUtterance {
    pub tokens: Vec<String>,
    pub resolved_ids: Vec<Option<(ConceptId, f32)>>,
    pub resolved_pos: Vec<PartOfSpeech>,
    pub resolved_cat: Vec<SemanticCategory>,
    pub is_unknown: Vec<bool>,
}

/// Zero-shot induction prediction emitted for an unknown token inside a syntactic/multimodal frame.
#[derive(Debug, Clone)]
pub struct InductionPrediction {
    pub surface: String,
    pub category: SemanticCategory,
    pub emergent_category: Option<CategoryId>,
    pub pos: PartOfSpeech,
    pub confidence: f32,
    pub scores: [(SemanticCategory, f32); 4],
}

/// Result produced by processing an utterance through [`SyntacticRelationalSpecialist`]
/// (or compatibility alias [`SyntacticLocationSpecialist`]).
#[derive(Debug, Clone)]
pub struct UtteranceAnalysis {
    pub active_concepts: Vec<(ConceptId, f32)>,
    pub actions: Vec<CognitiveAction>,
    pub syntactic_vec: Vec<f32>,
    pub unknown_ratio: f32,
    pub predictions: Vec<InductionPrediction>,
    pub episode_roles: EpisodeRoles,
    /// Unknown or low-confidence spans withheld from induction for clarification (`M97`).
    pub uncertain_spans: Vec<(String, f32)>,
    /// Whether an ambiguous word was re-read token by token to pick its sense (`M118`).
    pub zoomed_polysemy: bool,
}

/// Result produced by [`SpatialVisualSpecialist`] on visual or multimodal input.
#[derive(Debug, Clone)]
pub struct VisualAnalysis {
    pub active_concepts: Vec<(ConceptId, f32)>,
    pub actions: Vec<CognitiveAction>,
    pub visual_vec: Vec<f32>,
    pub visual_cat_scores: [(SemanticCategory, f32); 4],
}

fn is_copula_or_linking(word: &str) -> bool {
    matches!(
        word,
        "is" | "was"
            | "were"
            | "are"
            | "am"
            | "be"
            | "been"
            | "seems"
            | "seemed"
            | "seem"
            | "looks"
            | "looked"
            | "look"
            | "feels"
            | "felt"
            | "feel"
            | "became"
            | "become"
            | "remained"
            | "remain"
    )
}

fn is_modal_or_aux(word: &str) -> bool {
    matches!(
        word,
        "can" | "could" | "will" | "would" | "should" | "must" | "did" | "does" | "might" | "may"
    )
}

fn is_degree_adverb(word: &str) -> bool {
    matches!(
        word,
        "very" | "quite" | "extremely" | "so" | "too" | "rather" | "really" | "remarkably"
    )
}

fn is_manner_adverb(word: &str, pos: PartOfSpeech) -> bool {
    matches!(
        word,
        "quickly" | "slowly" | "carefully" | "loudly" | "quietly" | "suddenly"
    ) || (pos == PartOfSpeech::Adverb && !is_degree_adverb(word))
}

fn is_instrumental_prep(word: &str) -> bool {
    matches!(word, "with" | "without" | "using")
}

fn is_direct_location_motion_verb(word: &str) -> bool {
    matches!(
        word,
        "enter"
            | "entered"
            | "entering"
            | "reach"
            | "reached"
            | "reaching"
            | "visit"
            | "visited"
            | "visiting"
            | "leave"
            | "left"
            | "leaving"
            | "explore"
            | "explored"
            | "exploring"
            | "cross"
            | "crossed"
            | "crossing"
            | "approach"
            | "approached"
            | "approaching"
    )
}

fn is_closed_class_pos(pos: PartOfSpeech) -> bool {
    matches!(
        pos,
        PartOfSpeech::Determiner
            | PartOfSpeech::Pronoun
            | PartOfSpeech::SpatialPreposition
            | PartOfSpeech::Preposition
            | PartOfSpeech::Conjunction
    )
}

#[derive(Clone, Copy)]
struct AnchorToken<'a> {
    word: &'a str,
    pos: PartOfSpeech,
    cat: SemanticCategory,
}

fn resolve_anchors_left<'a>(
    tokens: &'a [String],
    pos: &[PartOfSpeech],
    cats: &[SemanticCategory],
    is_unknown: &[bool],
    idx: usize,
) -> (Option<AnchorToken<'a>>, Option<AnchorToken<'a>>, Option<AnchorToken<'a>>, bool) {
    let mut cursor = idx;
    let mut skipped_adj = false;
    while cursor > 0 {
        let prev = cursor - 1;
        if !is_unknown[prev]
            && (pos[prev] == PartOfSpeech::Adjective || is_degree_adverb(tokens[prev].as_str()))
        {
            skipped_adj = true;
            cursor = prev;
        } else {
            break;
        }
    }

    let make = |j: usize| -> Option<AnchorToken<'a>> {
        if j < idx && !is_unknown[j] {
            Some(AnchorToken {
                word: tokens[j].as_str(),
                pos: pos[j],
                cat: cats[j],
            })
        } else {
            None
        }
    };

    let a1 = cursor.checked_sub(1).and_then(make);
    let a2 = cursor.checked_sub(2).and_then(make);
    let a3 = cursor.checked_sub(3).and_then(make);
    (a1, a2, a3, skipped_adj)
}

/// Classifies an unknown token in an utterance across `[Location, PhysicalObject, Action, Property]`
/// using compositional syntactic frame rules, morphology, and optional visual category similarity.
#[allow(clippy::too_many_arguments)]
pub fn classify_unknown_in_frame(
    tokens: &[String],
    resolved_pos: &[PartOfSpeech],
    resolved_cat: &[SemanticCategory],
    is_unknown: &[bool],
    idx: usize,
    visual_cat_scores: Option<&[(SemanticCategory, f32); 4]>,
) -> Option<InductionPrediction> {
    let surface = tokens.get(idx)?.as_str();
    if surface.len() < 2 {
        return None;
    }

    let mut loc = 0.0f32;
    let mut phys = 0.0f32;
    let mut act = 0.0f32;
    let mut prop = 0.0f32;

    let prev1 = idx
        .checked_sub(1)
        .filter(|&j| !is_unknown[j])
        .map(|j| (tokens[j].as_str(), resolved_pos[j], resolved_cat[j]));
    let next1 = (idx + 1 < tokens.len())
        .then(|| idx + 1)
        .filter(|&j| !is_unknown[j])
        .map(|j| (tokens[j].as_str(), resolved_pos[j], resolved_cat[j]));
    let next2 = (idx + 2 < tokens.len())
        .then(|| idx + 2)
        .filter(|&j| !is_unknown[j])
        .map(|j| (tokens[j].as_str(), resolved_pos[j], resolved_cat[j]));

    let (a1, a2, a3, skipped_adj) =
        resolve_anchors_left(tokens, resolved_pos, resolved_cat, is_unknown, idx);

    let next1_is_noun = matches!(
        next1.map(|(_, p, _)| p),
        Some(PartOfSpeech::Noun | PartOfSpeech::ProperNoun)
    );
    let prev1_is_subject_without_det = matches!(
        prev1.map(|(_, p, _)| p),
        Some(PartOfSpeech::Pronoun | PartOfSpeech::ProperNoun)
    ) || matches!(prev1, Some((w, PartOfSpeech::Verb, _)) if is_modal_or_aux(w))
        || matches!(prev1, Some((w, p, _)) if is_manner_adverb(w, p));

    // A. Pre-nominal modifier slot: `[Det | SpatialPrep | Prep | Verb | Adj | DegreeAdv | START] + UNK + [Noun]`
    if next1_is_noun && !prev1_is_subject_without_det {
        let valid_left_for_adj = prev1.is_none()
            || matches!(
                prev1.map(|(_, p, _)| p),
                Some(
                    PartOfSpeech::Determiner
                        | PartOfSpeech::SpatialPreposition
                        | PartOfSpeech::Preposition
                        | PartOfSpeech::Verb
                        | PartOfSpeech::MotionVerb
                        | PartOfSpeech::Adjective
                        | PartOfSpeech::Conjunction
                )
            )
            || matches!(prev1, Some((w, _, _)) if is_degree_adverb(w));
        if valid_left_for_adj {
            prop += 3.6;
            loc -= 2.0;
            phys -= 2.0;
            act -= 1.5;
        }
    }

    // B. Predicative & degree-adverbial adjective frames -> Property
    if let Some((w1, p1, _)) = prev1 {
        if is_degree_adverb(w1) {
            prop += 3.3;
        } else if p1 == PartOfSpeech::Conjunction {
            if let Some(a2_tok) = a2 {
                if a2_tok.pos == PartOfSpeech::Adjective {
                    prop += 2.9;
                }
            } else if idx >= 2 && !is_unknown[idx - 2] && resolved_pos[idx - 2] == PartOfSpeech::Adjective {
                prop += 2.9;
            }
        }
        if is_copula_or_linking(w1) && !next1_is_noun && !matches!(next1.map(|(_, p, _)| p), Some(PartOfSpeech::Determiner)) {
            if matches!(w1, "is" | "was" | "were" | "are" | "am" | "be") && surface.ends_with("ing") {
                act += 3.0;
            } else if surface.ends_with("ing") && next1.map(|(_, p, _)| p == PartOfSpeech::Determiner).unwrap_or(false) {
                act += 3.2;
            } else {
                prop += 3.2;
            }
        }
    }
    // Check `[Copula] + [Manner/Degree Adverb] + UNK`
    if let (Some((w1, p1, _)), Some(a2_tok)) = (prev1, a2) {
        if is_copula_or_linking(a2_tok.word) && is_manner_adverb(w1, p1) {
            if surface.ends_with("ing") {
                act += 3.2;
            } else {
                prop += 2.6;
            }
        } else if is_copula_or_linking(a2_tok.word) && is_degree_adverb(w1) {
            prop += 3.4;
        }
    }

    // C. Nominal NP slot (`!next1_is_noun`) -> Location vs PhysicalObject vs Infinitive Action
    if !next1_is_noun {
        let mut infinitive_to = false;
        if let Some(anch1) = a1 {
            if anch1.word == "to" && !skipped_adj {
                let preceded_by_motion = (idx.saturating_sub(5)..idx).any(|j| {
                    !is_unknown[j] && resolved_pos[j] == PartOfSpeech::MotionVerb
                });
                let followed_by_complement = matches!(
                    next1.map(|(_, p, _)| p),
                    Some(
                        PartOfSpeech::Determiner
                            | PartOfSpeech::Noun
                            | PartOfSpeech::ProperNoun
                            | PartOfSpeech::Pronoun
                            | PartOfSpeech::SpatialPreposition
                            | PartOfSpeech::Adverb
                    )
                );
                if !preceded_by_motion || followed_by_complement {
                    infinitive_to = true;
                    act += 3.7;
                    loc -= 1.6;
                }
            }
        }

        if !infinitive_to {
            match (a1, a2) {
                // Direct SpatialPreposition + UNK or SpatialPreposition + Det + [Adj*] + UNK
                (Some(anch1), anch2) if anch1.pos == PartOfSpeech::SpatialPreposition => {
                    loc += 3.4;
                    if anch2.map(|t| t.pos == PartOfSpeech::MotionVerb).unwrap_or(false) {
                        loc += 0.8;
                    }
                }
                (Some(anch1), Some(anch2))
                    if anch1.pos == PartOfSpeech::Determiner
                        && anch2.pos == PartOfSpeech::SpatialPreposition =>
                {
                    loc += 3.5;
                    if a3.map(|t| t.pos == PartOfSpeech::MotionVerb).unwrap_or(false) {
                        loc += 0.8;
                    }
                }
                // Direct-location motion verbs (`enter`, `reach`, `visit`, `explore`, `cross`, `leave`)
                (Some(anch1), _) if is_direct_location_motion_verb(anch1.word) => {
                    loc += 3.3;
                }
                (Some(anch1), Some(anch2))
                    if anch1.pos == PartOfSpeech::Determiner
                        && is_direct_location_motion_verb(anch2.word) =>
                {
                    loc += 3.2;
                }
                // Predicative countable nominal (`it is a zorbak`)
                (Some(anch1), Some(anch2))
                    if anch1.pos == PartOfSpeech::Determiner && is_copula_or_linking(anch2.word) =>
                {
                    phys += 3.0;
                }
                // Transitive non-motion, non-copula verb object (`she opened the zorbak`, `saw a warm zorbak`)
                (Some(anch1), Some(anch2))
                    if anch1.pos == PartOfSpeech::Determiner
                        && matches!(anch2.pos, PartOfSpeech::Verb | PartOfSpeech::MotionVerb)
                        && !is_copula_or_linking(anch2.word) =>
                {
                    phys += 3.5;
                }
                // Instrumental or associative prepositions (`with a flintor`, `without her brazel`, `using this tovin`)
                (Some(anch1), _) if is_instrumental_prep(anch1.word) => {
                    phys += 3.3;
                }
                (Some(anch1), Some(anch2))
                    if anch1.pos == PartOfSpeech::Determiner && is_instrumental_prep(anch2.word) =>
                {
                    phys += 3.4;
                }
                // Ambiguous spatial-relational `Preposition` (`on the <nonce>` -> balanced between Location & PhysicalObject for visual disambiguation)
                (Some(anch1), Some(anch2))
                    if anch1.pos == PartOfSpeech::Determiner
                        && anch2.pos == PartOfSpeech::Preposition
                        && anch2.cat == SemanticCategory::SpatialRelation =>
                {
                    phys += 1.9;
                    loc += 1.7;
                }
                // Sentence-initial or subject Determiner NP (`that plinthor was near the bridge`)
                (Some(anch1), None) if anch1.pos == PartOfSpeech::Determiner => {
                    if matches!(
                        next1.map(|(_, p, _)| p),
                        Some(
                            PartOfSpeech::Verb
                                | PartOfSpeech::MotionVerb
                                | PartOfSpeech::SpatialPreposition
                                | PartOfSpeech::Preposition
                                | PartOfSpeech::Adverb
                        )
                    ) {
                        phys += 2.8;
                    } else {
                        phys += 1.9;
                    }
                }
                (Some(anch1), _) if anch1.pos == PartOfSpeech::Determiner => {
                    phys += 1.9;
                }
                _ => {}
            }
        }
    }

    // D. Verbal / Predicate slot -> Action
    if let Some((w1, p1, _)) = prev1 {
        let blocked_left = matches!(
            p1,
            PartOfSpeech::Determiner | PartOfSpeech::SpatialPreposition | PartOfSpeech::Preposition
        ) || is_degree_adverb(w1);
        if !blocked_left {
            if is_modal_or_aux(w1) {
                act += 3.8;
            } else if is_manner_adverb(w1, p1) && !a2.map(|t| is_copula_or_linking(t.word)).unwrap_or(false) {
                act += 3.4;
            } else if matches!(
                p1,
                PartOfSpeech::Pronoun | PartOfSpeech::ProperNoun | PartOfSpeech::Noun
            ) {
                let verb_right_clue = matches!(
                    next1.map(|(_, p, _)| p),
                    Some(
                        PartOfSpeech::Determiner
                            | PartOfSpeech::SpatialPreposition
                            | PartOfSpeech::Preposition
                            | PartOfSpeech::Pronoun
                            | PartOfSpeech::Adverb
                    )
                ) || next1.is_none();
                if verb_right_clue {
                    act += 3.1;
                }
            } else if p1 == PartOfSpeech::Conjunction {
                if let Some(a2_tok) = a2 {
                    if matches!(a2_tok.pos, PartOfSpeech::Verb | PartOfSpeech::MotionVerb) {
                        act += 3.3;
                    }
                }
            }
        }
    }
    // Check `[Modal] + [MannerAdverb] + UNK` (`he could quietly flimm`)
    if let (Some((w1, p1, _)), Some(anch2)) = (prev1, a2) {
        if is_manner_adverb(w1, p1) && is_modal_or_aux(anch2.word) {
            act += 1.2;
        }
    }
    if matches!(next1, Some((w, p, _)) if is_manner_adverb(w, p)) {
        let not_det_left = !matches!(
            prev1.map(|(_, p, _)| p),
            Some(PartOfSpeech::Determiner | PartOfSpeech::SpatialPreposition | PartOfSpeech::Preposition)
        );
        if not_det_left {
            act += 2.2;
        }
    }
    if let (Some(n1), Some(n2)) = (next1, next2) {
        if n1.1 == PartOfSpeech::Determiner
            && matches!(n2.1, PartOfSpeech::Noun | PartOfSpeech::ProperNoun)
            && !matches!(
                prev1.map(|(_, p, _)| p),
                Some(PartOfSpeech::Determiner | PartOfSpeech::SpatialPreposition | PartOfSpeech::Preposition)
            )
        {
            act += 0.9;
        }
    }

    // E. Morphological suffixes
    let det_or_spatial_left = matches!(
        prev1.map(|(_, p, _)| p),
        Some(PartOfSpeech::Determiner | PartOfSpeech::SpatialPreposition | PartOfSpeech::Preposition)
    );
    if !det_or_spatial_left && !next1_is_noun
        && (surface.ends_with("ed")
            || surface.ends_with("ing")
            || surface.ends_with("ize")
            || surface.ends_with("ise")
            || surface.ends_with("ify")
            || surface.ends_with("ates"))
    {
        act += 0.9;
    }
    if surface.ends_with("ous")
        || surface.ends_with("ful")
        || surface.ends_with("less")
        || surface.ends_with("ive")
        || surface.ends_with("able")
        || surface.ends_with("ible")
        || surface.ends_with("ish")
        || surface.ends_with("ic")
    {
        prop += 1.0;
    }

    // F. Multimodal visual category similarity signal (steers Location vs PhysicalObject)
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
            loc += margin * 4.0;
            phys -= margin * 4.0;
        }
    }

    let scores = [
        (SemanticCategory::Location, loc),
        (SemanticCategory::PhysicalObject, phys),
        (SemanticCategory::Action, act),
        (SemanticCategory::Property, prop),
    ];

    let mut ranked = scores;
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let (mut best_cat, best_score) = ranked[0];
    let second_score = ranked[1].1;
    let margin = best_score - second_score;

    // Epistemic humility: `[MotionVerb] + <UNK> + [Determiner]` is a relational/prepositional slot
    // (e.g. "she walks glorb the sun"), not a Location noun; leave provisional unless emergent.
    let prev1_is_motion = matches!(prev1.map(|(_, p, _)| p), Some(PartOfSpeech::MotionVerb));
    let next1_is_det = matches!(next1.map(|(_, p, _)| p), Some(PartOfSpeech::Determiner));
    if prev1_is_motion && next1_is_det {
        return None;
    }

    let prev1_is_det = matches!(prev1.map(|(_, p, _)| p), Some(PartOfSpeech::Determiner));
    let a1_is_det = a1.is_some_and(|anch| anch.pos == PartOfSpeech::Determiner);
    let next1_is_unknown = (idx + 1 < tokens.len()) && is_unknown[idx + 1];
    let det_noun_slot = (prev1_is_det || a1_is_det) && !next1_is_noun && !next1_is_unknown;
    let has_strong_visual = visual_cat_scores.is_some_and(|vs| {
        vs.iter().any(|(c, s)| {
            matches!(
                c,
                SemanticCategory::Location | SemanticCategory::PhysicalObject
            ) && *s > 0.25
        })
    });

    if !has_strong_visual
        && det_noun_slot
        && crate::frame_learner::is_abstract_noun_surface(surface)
        && best_score >= 1.2
    {
        best_cat = SemanticCategory::Abstract;
    } else {
        if best_score < 1.6 || margin < 0.25 {
            return None;
        }
        if !has_strong_visual {
            if !next1_is_noun
                && !next1_is_unknown
                && crate::frame_learner::is_abstract_noun_surface(surface)
                && (best_cat == SemanticCategory::PhysicalObject
                    || best_cat == SemanticCategory::Location
                    || (best_cat == SemanticCategory::Property && det_noun_slot))
            {
                best_cat = SemanticCategory::Abstract;
            } else if best_cat == SemanticCategory::Property && det_noun_slot {
                best_cat = SemanticCategory::PhysicalObject;
            }
        }
    }

    let pos = match best_cat {
        SemanticCategory::Location => {
            if prev1_is_det || skipped_adj {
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
        confidence: (best_score / (best_score + second_score.max(0.0) + 1.0)).clamp(0.5, 0.99),
        scores,
    })
}

/// Specialist 1 (`SyntacticRelational`): bidirectional POS-hinted lexical resolution paired
/// with 4-category zero-shot concept induction (`Location`, `PhysicalObject`, `Action`, `Property`).
pub struct SyntacticRelationalSpecialist;

fn is_definitional_copula(word: &str) -> bool {
    matches!(word, "is" | "was" | "are" | "é" | "era" | "são")
}

fn is_indefinite_article(word: &str) -> bool {
    matches!(word, "a" | "an" | "um" | "uma")
}

fn is_pronoun_like(word: &str, pos: PartOfSpeech) -> bool {
    matches!(
        pos,
        PartOfSpeech::Pronoun | PartOfSpeech::Determiner | PartOfSpeech::Conjunction
    ) || matches!(
        word,
        "it" | "this"
            | "that"
            | "these"
            | "those"
            | "she"
            | "he"
            | "they"
            | "we"
            | "i"
            | "you"
            | "isso"
            | "isto"
            | "aquilo"
            | "ela"
            | "ele"
            | "eles"
            | "elas"
            | "the"
            | "a"
            | "an"
            | "o"
            | "os"
            | "as"
            | "um"
            | "uma"
    )
}

#[allow(clippy::too_many_arguments)]
fn try_learn_definitional_relation_with_source(
    memory: &mut AssociativeMemory,
    lang: &LanguageTag,
    resolved: &ResolvedUtterance,
    context_hint: &[f32],
    active_concepts: &mut Vec<(ConceptId, f32)>,
    actions: &mut Vec<CognitiveAction>,
    epoch: u64,
    source: RelationSource,
) -> Result<Option<(usize, usize)>, MemoryError> {
    let tokens = &resolved.tokens;
    let n = tokens.len();
    if !(4..=7).contains(&n) {
        return Ok(None);
    }
    if tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "not" | "never" | "no" | "não" | "nao" | "nunca" | "nem"
        )
    }) {
        return Ok(None);
    }

    let leading_det = (!resolved.is_unknown[0] && resolved.resolved_pos[0] == PartOfSpeech::Determiner)
        || matches!(tokens[0].as_str(), "the" | "a" | "an" | "o" | "um" | "uma");
    let x_idx = if leading_det { 1 } else { 0 };

    let cop_idx = x_idx + 1;
    let art_idx = x_idx + 2;
    if art_idx + 1 >= n {
        return Ok(None);
    }
    if !is_definitional_copula(tokens[cop_idx].as_str())
        || !is_indefinite_article(tokens[art_idx].as_str())
    {
        return Ok(None);
    }

    let y_idx = if art_idx + 3 < n
        && matches!(tokens[art_idx + 1].as_str(), "kind" | "type" | "tipo")
        && matches!(tokens[art_idx + 2].as_str(), "of" | "de")
    {
        art_idx + 3
    } else {
        art_idx + 1
    };
    if y_idx + 1 != n {
        return Ok(None);
    }

    let x_word = tokens[x_idx].as_str();
    let y_word = tokens[y_idx].as_str();
    if x_word.chars().count() < 2 || y_word.chars().count() < 2 || x_word == y_word {
        return Ok(None);
    }
    if is_pronoun_like(x_word, resolved.resolved_pos[x_idx])
        || is_pronoun_like(y_word, resolved.resolved_pos[y_idx])
    {
        return Ok(None);
    }

    let existing_x = resolved.resolved_ids[x_idx]
        .map(|(cid, _)| cid)
        .or_else(|| memory.resolve_lexeme(lang, x_word).first().map(|&(c, _)| c));
    if source == RelationSource::Corpus {
        if let Some(x_cid) = existing_x {
            if memory.is_generic_corpus_surface(x_cid, SemanticRelationKind::Hypernym, y_word) {
                return Ok(None);
            }
        }
    }

    let y_resolved = memory
        .resolve_lexeme_with_hint(lang, y_word, Some(PartOfSpeech::Noun))
        .first()
        .copied();
    let y_id = if let Some((cid, _)) = y_resolved {
        let y_pos = memory
            .concept(cid)
            .map(|c| c.canonical_pos)
            .unwrap_or(PartOfSpeech::Unknown);
        if matches!(
            y_pos,
            PartOfSpeech::Pronoun
                | PartOfSpeech::Determiner
                | PartOfSpeech::Conjunction
                | PartOfSpeech::Adjective
        ) {
            return Ok(None);
        }
        cid
    } else {
        memory.induce_anchor_noun(y_word, lang.clone(), context_hint, epoch)?
    };

    let x_id = if let Some(cid) = existing_x {
        cid
    } else {
        memory.induce_provisional_concept(
            x_word,
            lang.clone(),
            context_hint,
            &[(y_id, 1.0)],
            epoch,
        )?
    };

    let is_generic_or_prov = memory
        .concept(x_id)
        .map(|c| {
            c.provisional
                || c.definition
                    .as_deref()
                    .map(|d| {
                        d.starts_with("Provisional ")
                            || d.starts_with("Induced ")
                            || d.starts_with("English ")
                    })
                    .unwrap_or(true)
        })
        .unwrap_or(true);
    let pull_alpha = if is_generic_or_prov { 0.55 } else { 0.40 };

    let old_x_cat = memory
        .concept(x_id)
        .map(|c| c.category)
        .unwrap_or(SemanticCategory::Unknown);
    let status = memory.learn_relation_with_source_status(
        x_id,
        SemanticRelationKind::Hypernym,
        y_id,
        pull_alpha,
        epoch,
        source,
    );
    match status {
        RelationLearnStatus::Rejected => return Ok(None),
        RelationLearnStatus::Staged => {
            let upsert_active = |list: &mut Vec<(ConceptId, f32)>, cid: ConceptId, w: f32| {
                if let Some(entry) = list.iter_mut().find(|(id, _)| *id == cid) {
                    entry.1 = entry.1.max(w);
                } else {
                    list.push((cid, w));
                }
            };
            upsert_active(active_concepts, x_id, 1.0);
            upsert_active(active_concepts, y_id, 0.90);
            return Ok(Some((x_idx, y_idx)));
        }
        RelationLearnStatus::Confirmed {
            revised_provisional,
        } => {
            let upsert_active = |list: &mut Vec<(ConceptId, f32)>, cid: ConceptId, w: f32| {
                if let Some(entry) = list.iter_mut().find(|(id, _)| *id == cid) {
                    entry.1 = entry.1.max(w);
                } else {
                    list.push((cid, w));
                }
            };
            upsert_active(active_concepts, x_id, 1.0);
            upsert_active(active_concepts, y_id, 0.95);

            let new_x_cat = memory
                .concept(x_id)
                .map(|c| c.category)
                .unwrap_or(old_x_cat);
            if new_x_cat != old_x_cat && new_x_cat != SemanticCategory::Unknown {
                actions.push(CognitiveAction::ReviseBelief {
                    concept: x_id,
                    surface: x_word.to_string(),
                    old_category: old_x_cat,
                    new_category: new_x_cat,
                    reason: format!("definitional_correction('{y_word}')"),
                });
            }

            actions.push(CognitiveAction::LearnRelation {
                subject: x_id,
                subject_surface: x_word.to_string(),
                relation: SemanticRelationKind::Hypernym,
                target: y_id,
                target_surface: y_word.to_string(),
                revised_provisional,
            });
        }
    }

    Ok(Some((x_idx, y_idx)))
}

impl SyntacticRelationalSpecialist {
    /// Performs bidirectional two-pass POS-hinted lexical resolution over `text` in `lang`
    /// without mutating `memory`. Used identically by live perception and [`SyntacticFrameLearner`].
    pub fn resolve_tokens_bidirectional(
        memory: &AssociativeMemory,
        lang: &LanguageTag,
        text: &str,
    ) -> ResolvedUtterance {
        let tokens = tokenize_words(text);
        let n = tokens.len();

        // Pass 1a: left-to-right resolution with left syntactic POS hints.
        let mut resolved_ids: Vec<Option<(ConceptId, f32)>> = vec![None; n];
        let mut resolved_pos: Vec<PartOfSpeech> = vec![PartOfSpeech::Unknown; n];
        let mut resolved_cat: Vec<SemanticCategory> = vec![SemanticCategory::Unknown; n];
        let mut is_unknown: Vec<bool> = vec![true; n];

        for i in 0..n {
            let prev_pos = i
                .checked_sub(1)
                .and_then(|j| (!is_unknown[j]).then_some(resolved_pos[j]));
            let prev_cat = i
                .checked_sub(1)
                .and_then(|j| (!is_unknown[j]).then_some(resolved_cat[j]));
            let prev_word = i.checked_sub(1).map(|j| tokens[j].as_str());

            let left_hint = match prev_pos {
                Some(PartOfSpeech::Determiner | PartOfSpeech::SpatialPreposition) => {
                    Some(PartOfSpeech::Noun)
                }
                Some(PartOfSpeech::Pronoun | PartOfSpeech::ProperNoun | PartOfSpeech::Noun) => {
                    Some(PartOfSpeech::Verb)
                }
                Some(PartOfSpeech::Verb)
                    if prev_cat == Some(SemanticCategory::Abstract)
                        || prev_word.map(is_modal_or_aux).unwrap_or(false) =>
                {
                    Some(PartOfSpeech::Verb)
                }
                Some(PartOfSpeech::Adverb) if prev_cat == Some(SemanticCategory::Property) => {
                    Some(PartOfSpeech::Adjective)
                }
                _ => None,
            };

            let hits = memory.resolve_lexeme_with_hint(lang, &tokens[i], left_hint);
            if let Some(&(cid, conf)) = hits.first() {
                let (pos, cat) = memory
                    .concept(cid)
                    .map(|c| (c.canonical_pos, c.category))
                    .unwrap_or((PartOfSpeech::Unknown, SemanticCategory::Unknown));
                resolved_ids[i] = Some((cid, conf));
                resolved_pos[i] = pos;
                resolved_cat[i] = cat;
                is_unknown[i] = false;
            }
        }

        // Pass 1b: bidirectional lookahead refinement (language-agnostic via POS + Category).
        for i in 0..n {
            if is_unknown[i] {
                continue;
            }
            let prev_p = i.checked_sub(1).map(|j| resolved_pos[j]);
            let prev_c = i.checked_sub(1).map(|j| resolved_cat[j]);
            let prev_w = i.checked_sub(1).map(|j| tokens[j].as_str());
            let next_p = (i + 1 < n).then(|| resolved_pos[i + 1]);
            let next_unk = if i + 1 < n { is_unknown[i + 1] } else { false };
            let cur_w = tokens[i].as_str();
            let cur_is_copula_or_modal = (resolved_pos[i] == PartOfSpeech::Verb
                && resolved_cat[i] == SemanticCategory::Abstract)
                || is_copula_or_linking(cur_w)
                || is_modal_or_aux(cur_w);
            let prev_is_linking = (prev_p == Some(PartOfSpeech::Verb)
                && prev_c == Some(SemanticCategory::Abstract))
                || prev_w.map(is_copula_or_linking).unwrap_or(false);
            let prev_is_modal = (prev_p == Some(PartOfSpeech::Verb)
                && prev_c == Some(SemanticCategory::Abstract))
                || prev_w.map(is_modal_or_aux).unwrap_or(false);
            let prev_is_degree_adv = (prev_p == Some(PartOfSpeech::Adverb)
                && prev_c == Some(SemanticCategory::Property))
                || prev_w.map(is_degree_adverb).unwrap_or(false);

            let refined_hint = if is_closed_class_pos(resolved_pos[i]) {
                None
            } else if matches!(
                prev_p,
                Some(
                    PartOfSpeech::Determiner
                        | PartOfSpeech::SpatialPreposition
                        | PartOfSpeech::Preposition
                )
            ) && (matches!(next_p, Some(PartOfSpeech::Noun | PartOfSpeech::ProperNoun))
                || (next_unk
                    && matches!(
                        resolved_pos[i],
                        PartOfSpeech::Verb | PartOfSpeech::MotionVerb
                    ))
                || (matches!(next_p, Some(PartOfSpeech::Conjunction))
                    && i + 3 < n
                    && matches!(resolved_pos[i + 3], PartOfSpeech::Noun | PartOfSpeech::ProperNoun)))
            {
                Some(PartOfSpeech::Adjective)
            } else if matches!(
                prev_p,
                Some(
                    PartOfSpeech::Determiner
                        | PartOfSpeech::SpatialPreposition
                        | PartOfSpeech::Preposition
                )
            ) && (next_p.is_none()
                || matches!(
                    next_p,
                    Some(
                        PartOfSpeech::Verb
                            | PartOfSpeech::MotionVerb
                            | PartOfSpeech::SpatialPreposition
                            | PartOfSpeech::Preposition
                            | PartOfSpeech::Conjunction
                    )
                ))
            {
                Some(PartOfSpeech::Noun)
            } else if prev_is_degree_adv
                || (prev_is_linking
                    && (next_p.is_none()
                        || matches!(
                            next_p,
                            Some(
                                PartOfSpeech::Conjunction
                                    | PartOfSpeech::Preposition
                                    | PartOfSpeech::SpatialPreposition
                            )
                        ))
                    && memory
                        .resolve_lexeme_with_hint(lang, &tokens[i], Some(PartOfSpeech::Adjective))
                        .first()
                        .and_then(|&(id, _)| memory.concept(id))
                        .map(|c| c.canonical_pos == PartOfSpeech::Adjective)
                        .unwrap_or(false))
            {
                Some(PartOfSpeech::Adjective)
            } else if (matches!(
                prev_p,
                Some(PartOfSpeech::Pronoun | PartOfSpeech::ProperNoun | PartOfSpeech::Noun)
            ) || prev_is_modal
                || is_modal_or_aux(cur_w))
                && !cur_is_copula_or_modal
                && resolved_pos[i] != PartOfSpeech::Adjective
                && (next_unk
                    || next_p.is_none()
                    || matches!(
                        next_p,
                        Some(
                            PartOfSpeech::Determiner
                                | PartOfSpeech::SpatialPreposition
                                | PartOfSpeech::Preposition
                                | PartOfSpeech::Pronoun
                                | PartOfSpeech::Adverb
                                | PartOfSpeech::Verb
                        )
                    ))
            {
                Some(PartOfSpeech::Verb)
            } else {
                None
            };

            if let Some(hint) = refined_hint {
                let hits = memory.resolve_lexeme_with_hint(lang, &tokens[i], Some(hint));
                if let Some(&(cid, conf)) = hits.first() {
                    let (pos, cat) = memory
                        .concept(cid)
                        .map(|c| (c.canonical_pos, c.category))
                        .unwrap_or((PartOfSpeech::Unknown, SemanticCategory::Unknown));
                    resolved_ids[i] = Some((cid, conf));
                    resolved_pos[i] = pos;
                    resolved_cat[i] = cat;
                }
            }
        }

        ResolvedUtterance {
            tokens,
            resolved_ids,
            resolved_pos,
            resolved_cat,
            is_unknown,
        }
    }

    /// Analyzes `text` in `lang` against `memory`, inducing unknown entities using a trained
    /// [`SyntacticFrameLearner`] when available (or English cold-start rules prior to training).
    pub fn analyze_with_learner(
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        text: &str,
        context_hint: &[f32],
        visual_cat_scores: Option<&[(SemanticCategory, f32); 4]>,
        learner: Option<&mut SyntacticFrameLearner>,
        epoch: u64,
    ) -> Result<UtteranceAnalysis, MemoryError> {
        Self::analyze_with_learner_and_source(
            memory,
            lang,
            text,
            context_hint,
            visual_cat_scores,
            learner,
            epoch,
            RelationSource::HumanDirect,
        )
    }

    /// Analyzes `text` in `lang` with explicit typed-relation provenance (`HumanDirect` vs `Corpus`).
    #[allow(clippy::too_many_arguments)]
    pub fn analyze_with_learner_and_source(
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        text: &str,
        context_hint: &[f32],
        visual_cat_scores: Option<&[(SemanticCategory, f32); 4]>,
        learner: Option<&mut SyntacticFrameLearner>,
        epoch: u64,
        source: RelationSource,
    ) -> Result<UtteranceAnalysis, MemoryError> {
        Self::analyze_with_learner_source_and_gate(
            memory,
            lang,
            text,
            context_hint,
            visual_cat_scores,
            learner,
            epoch,
            source,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn analyze_with_learner_source_and_gate(
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        text: &str,
        context_hint: &[f32],
        visual_cat_scores: Option<&[(SemanticCategory, f32); 4]>,
        learner: Option<&mut SyntacticFrameLearner>,
        epoch: u64,
        source: RelationSource,
        dialogue_gate: Option<(
            &neuroaxis_core::SelfModel,
            &crate::grammar_rules::GrammarRuleStore,
        )>,
    ) -> Result<UtteranceAnalysis, MemoryError> {
        Self::analyze_with_learner_source_gate_and_topic(
            memory,
            lang,
            text,
            context_hint,
            visual_cat_scores,
            learner,
            epoch,
            source,
            dialogue_gate,
            &[],
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn analyze_with_learner_source_gate_and_topic(
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        text: &str,
        context_hint: &[f32],
        visual_cat_scores: Option<&[(SemanticCategory, f32); 4]>,
        mut learner: Option<&mut SyntacticFrameLearner>,
        epoch: u64,
        source: RelationSource,
        dialogue_gate: Option<(
            &neuroaxis_core::SelfModel,
            &crate::grammar_rules::GrammarRuleStore,
        )>,
        topic_neighbors: &[(ConceptId, f32)],
        sense_zoom: Option<&TextZoom<'_>>,
    ) -> Result<UtteranceAnalysis, MemoryError> {
        let dim = memory.dim();
        let mut zoomed_polysemy = false;
        let mut resolved = Self::resolve_tokens_bidirectional(memory, lang, text);
        let n = resolved.tokens.len();

        // M97: Homograph guard — 1st/2nd-person deictic pronouns (`eu`, `I`, `você`, `you`, ...)
        // must never resolve to lexical homographs (e.g. PT `eu` -> `európio` in WordNet/OWN-PT),
        // while keeping `PartOfSpeech::Pronoun` intact for Verb-clash polysemy detection (`eu banco`).
        if let Some((_, grammar)) = dialogue_gate {
            for i in 0..n {
                if matches!(
                    grammar.lookup_pronoun(lang, &resolved.tokens[i]),
                    Some((
                        crate::grammar_rules::PronounReferentClass::FirstPersonSpeaker
                            | crate::grammar_rules::PronounReferentClass::SecondPersonSelf,
                        _
                    ))
                ) {
                    resolved.resolved_ids[i] = None;
                    resolved.resolved_pos[i] = PartOfSpeech::Pronoun;
                    resolved.resolved_cat[i] = SemanticCategory::Unknown;
                    resolved.is_unknown[i] = false;
                }
            }
        }

        let is_def_template = {
            let tokens = &resolved.tokens;
            let has_neg = tokens.iter().any(|t| {
                matches!(
                    t.as_str(),
                    "not" | "never" | "no" | "não" | "nao" | "nunca" | "nem"
                )
            });
            if (4..=7).contains(&n) && !has_neg {
                let first_det = (!resolved.is_unknown.first().copied().unwrap_or(true)
                    && resolved.resolved_pos.first().copied() == Some(PartOfSpeech::Determiner))
                    || matches!(
                        tokens.first().map(String::as_str),
                        Some("the" | "a" | "an" | "o" | "um" | "uma")
                    );
                let x_idx = usize::from(first_det);
                let cop_idx = x_idx + 1;
                let art_idx = x_idx + 2;
                tokens
                    .get(cop_idx)
                    .is_some_and(|w| is_definitional_copula(w.as_str()))
                    && tokens
                        .get(art_idx)
                        .is_some_and(|w| is_indefinite_article(w.as_str()))
                    && {
                        let y_idx = if art_idx + 3 < n
                            && tokens
                                .get(art_idx + 1)
                                .is_some_and(|w| matches!(w.as_str(), "kind" | "type" | "tipo"))
                            && tokens
                                .get(art_idx + 2)
                                .is_some_and(|w| matches!(w.as_str(), "of" | "de"))
                        {
                            art_idx + 3
                        } else {
                            art_idx + 1
                        };
                        y_idx + 1 == n
                    }
            } else {
                false
            }
        };

        // Pass 1c: 512d latent-proximity contextual disambiguation & non-definitional sense fission.
        let base_ids = resolved.resolved_ids.clone();
        let base_pos = resolved.resolved_pos.clone();
        let base_cat = resolved.resolved_cat.clone();
        let mut fission_actions: Vec<CognitiveAction> = Vec::new();

        for i in 0..n {
            if resolved.is_unknown.get(i).copied().unwrap_or(true) {
                continue;
            }
            let cur_tok = resolved.tokens.get(i).map(String::as_str).unwrap_or("");
            let cur_pos = base_pos.get(i).copied().unwrap_or(PartOfSpeech::Unknown);
            let cur_cat = base_cat.get(i).copied().unwrap_or(SemanticCategory::Unknown);
            let cur_is_cop_or_aux = (cur_pos == PartOfSpeech::Verb
                && cur_cat == SemanticCategory::Abstract)
                || is_copula_or_linking(cur_tok)
                || is_definitional_copula(cur_tok)
                || is_modal_or_aux(cur_tok);
            if is_closed_class_pos(cur_pos) || cur_is_cop_or_aux {
                continue;
            }

            let mut other_neighbors: Vec<(ConceptId, f32)> = Vec::new();
            for j in 0..n {
                if j == i || resolved.is_unknown.get(j).copied().unwrap_or(true) {
                    continue;
                }
                let n_tok = resolved.tokens.get(j).map(String::as_str).unwrap_or("");
                let n_pos = base_pos.get(j).copied().unwrap_or(PartOfSpeech::Unknown);
                let n_cat = base_cat.get(j).copied().unwrap_or(SemanticCategory::Unknown);
                let n_cop_or_aux = (n_pos == PartOfSpeech::Verb
                    && n_cat == SemanticCategory::Abstract)
                    || is_copula_or_linking(n_tok)
                    || is_definitional_copula(n_tok)
                    || is_modal_or_aux(n_tok);
                if is_closed_class_pos(n_pos) || n_cop_or_aux {
                    continue;
                }
                if let Some((cid_j, _)) = base_ids.get(j).copied().flatten() {
                    if !other_neighbors.iter().any(|(c, _)| *c == cid_j) {
                        other_neighbors.push((cid_j, 0.9));
                    }
                }
            }

            let mut ctx_parts: Vec<(&[f32], f32)> = Vec::new();
            for &(cid_j, _) in &other_neighbors {
                if let Some(emb) = memory.concept_embedding(cid_j) {
                    ctx_parts.push((emb, 1.0));
                }
            }
            let has_multi_sense = memory.all_senses_for(lang, cur_tok).len() >= 2;
            let has_topic_hint = context_hint.len() == dim && l2_norm(context_hint) > 1e-4;
            if has_topic_hint {
                let w_hint = if ctx_parts.is_empty() {
                    1.0
                } else if has_multi_sense {
                    0.55
                } else {
                    0.15
                };
                ctx_parts.push((context_hint, w_hint));
            }
            let local_ctx = if ctx_parts.is_empty() || dim == 0 {
                vec![0.0; dim]
            } else {
                blend_unit_vecs(&ctx_parts, dim)
            };

            let prev_idx = i.checked_sub(1);
            let prev_pos = prev_idx.and_then(|j| base_pos.get(j).copied());
            let prev_cat = prev_idx.and_then(|j| base_cat.get(j).copied());
            let prev_tok = prev_idx.and_then(|j| resolved.tokens.get(j).map(String::as_str));
            let next_pos = (i + 1 < n).then(|| base_pos.get(i + 1).copied()).flatten();
            let next_unk = (i + 1 < n)
                && resolved.is_unknown.get(i + 1).copied().unwrap_or(false);

            let pos_hint_i = if prev_pos == Some(PartOfSpeech::Pronoun)
                || prev_tok.is_some_and(is_modal_or_aux)
                || (prev_pos == Some(PartOfSpeech::Verb)
                    && prev_cat == Some(SemanticCategory::Abstract)
                    && !prev_tok.is_some_and(is_definitional_copula))
            {
                Some(PartOfSpeech::Verb)
            } else if matches!(
                prev_pos,
                Some(
                    PartOfSpeech::Determiner
                        | PartOfSpeech::SpatialPreposition
                        | PartOfSpeech::Preposition
                )
            ) && !next_unk
                && !matches!(
                    next_pos,
                    Some(
                        PartOfSpeech::Noun
                            | PartOfSpeech::ProperNoun
                            | PartOfSpeech::Adjective
                    )
                )
            {
                Some(PartOfSpeech::Noun)
            } else {
                None
            };

            let mut combined_neighbors = other_neighbors.clone();
            if has_multi_sense && !topic_neighbors.is_empty() {
                for &(tid, tw) in topic_neighbors {
                    let tcanon = memory.canonical_id(tid);
                    if !combined_neighbors
                        .iter()
                        .any(|(c, _)| memory.canonical_id(*c) == tcanon)
                    {
                        combined_neighbors.push((tcanon, (tw * 0.7).clamp(0.0, 1.0)));
                    }
                }
            }
            let ranked = if has_multi_sense && (has_topic_hint || !topic_neighbors.is_empty()) {
                memory.resolve_lexeme_with_topic(
                    lang,
                    cur_tok,
                    pos_hint_i,
                    &local_ctx,
                    &combined_neighbors,
                )
            } else {
                memory.resolve_lexeme_in_context(
                    lang,
                    cur_tok,
                    pos_hint_i,
                    &local_ctx,
                    &other_neighbors,
                )
            };
            let mut chosen = ranked.first().map(|&(cid, sc, _)| (cid, sc));
            if !other_neighbors.is_empty() && has_multi_sense {
                let ctx_toks: Vec<String> = resolved
                    .tokens
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != i)
                    .map(|(_, t)| t.clone())
                    .collect();
                let gloss_ranked = memory.disambiguate_sense_with_gloss(
                    lang,
                    cur_tok,
                    pos_hint_i,
                    &ctx_toks,
                    Some(&local_ctx),
                    &other_neighbors,
                );
                if let Some(top) = gloss_ranked.first() {
                    let margin = gloss_ranked
                        .get(1)
                        .map(|s| top.score - s.score)
                        .unwrap_or(0.0);
                    let allow_gloss_override = if has_topic_hint || !topic_neighbors.is_empty() {
                        top.gloss_overlap >= 0.08
                    } else {
                        top.gloss_overlap >= 0.08 || (margin >= 0.12 && top.dense_sim >= 0.15)
                    };
                    if allow_gloss_override {
                        chosen = Some((top.concept_id, (0.75 + top.score).clamp(0.5, 1.0)));
                    }
                    // Filter quarantined senses before deciding whether embedding and gloss disagree
                    // (`M118`), and ignore short/quarantined/provisional tokens in the Zoom lookup.
                    let valid_ranked: Vec<(ConceptId, f32)> = ranked
                        .iter()
                        .filter(|r| !memory.is_quarantined(r.0))
                        .map(|r| (r.0, r.1))
                        .collect();
                    let disputed =
                        allow_gloss_override && valid_ranked.first().is_some_and(|r| r.0 != top.concept_id);
                    if let Some(zoom) = sense_zoom.filter(|_| disputed && !valid_ranked.is_empty()) {
                        let mem: &AssociativeMemory = memory;
                        let senses: Vec<ConceptId> = valid_ranked.iter().map(|r| r.0).collect();
                        let lookup = |w: &str| {
                            if w.chars().count() < 3 {
                                return None;
                            }
                            let cid = mem
                                .resolve_lexeme(lang, w)
                                .into_iter()
                                .map(|(c, _)| mem.canonical_id(c))
                                .find(|&c| {
                                    !mem.is_quarantined(c)
                                        && mem.concept(c).is_some_and(|n| !n.provisional)
                                })?;
                            mem.concept_embedding(cid)
                        };
                        let context = [(resolved.tokens.clone(), Some(i))];
                        if let Some(token_view) = zoom
                            .score_senses(mem, lang, cur_tok, &context, &senses, lookup)
                            .ok()
                            .and_then(|mut rows| rows.pop())
                        {
                            let gloss_view = senses
                                .iter()
                                .map(|c| {
                                    gloss_ranked
                                        .iter()
                                        .find(|g| g.concept_id == *c)
                                        .map_or(f32::NEG_INFINITY, |g| g.score)
                                })
                                .collect();
                            let topic_view = valid_ranked.iter().map(|r| r.1).collect();
                            if let Some(&best) =
                                rrf_rank(&[topic_view, gloss_view, token_view]).first()
                            {
                                let (best_cid, best_topic_score) = valid_ranked[best];
                                let conf = if best_cid == top.concept_id {
                                    (0.75 + top.score).clamp(0.5, 1.0)
                                } else {
                                    best_topic_score
                                };
                                chosen = Some((best_cid, conf));
                                zoomed_polysemy = true;
                            }
                        }
                    }
                }
            }
            if let Some((best_cid, best_score)) = chosen {
                let (best_pos, best_cat) = memory
                    .concept(best_cid)
                    .map(|c| (c.canonical_pos, c.category))
                    .unwrap_or((PartOfSpeech::Unknown, SemanticCategory::Unknown));
                if let Some(slot) = resolved.resolved_ids.get_mut(i) {
                    *slot = Some((best_cid, best_score.clamp(0.5, 1.0)));
                }
                if let Some(slot) = resolved.resolved_pos.get_mut(i) {
                    *slot = best_pos;
                }
                if let Some(slot) = resolved.resolved_cat.get_mut(i) {
                    *slot = best_cat;
                }
                if source != RelationSource::InnerVoice {
                    memory.touch_concept_sighting(best_cid, epoch);
                }
            }

            if source != RelationSource::InnerVoice && !is_def_template && other_neighbors.len() >= 2
            {
                let cat_hint = if pos_hint_i == Some(PartOfSpeech::Verb) {
                    SemanticCategory::Action
                } else {
                    SemanticCategory::Unknown
                };
                let is_corpus = source == RelationSource::Corpus;
                let allow_pos_clash = !is_corpus;
                let min_sightings = if is_corpus { 4 } else { 2 };
                if let Some(new_cid) = memory.evaluate_sense_fission_with_min_sightings(
                    cur_tok,
                    lang,
                    pos_hint_i,
                    cat_hint,
                    &local_ctx,
                    &other_neighbors,
                    epoch,
                    allow_pos_clash,
                    min_sightings,
                )? {
                    let (new_pos, new_cat) = memory
                        .concept(new_cid)
                        .map(|c| (c.canonical_pos, c.category))
                        .unwrap_or((pos_hint_i.unwrap_or(PartOfSpeech::Unknown), cat_hint));
                    if let Some(slot) = resolved.resolved_ids.get_mut(i) {
                        *slot = Some((new_cid, 0.85));
                    }
                    if let Some(slot) = resolved.resolved_pos.get_mut(i) {
                        *slot = new_pos;
                    }
                    if let Some(slot) = resolved.resolved_cat.get_mut(i) {
                        *slot = new_cat;
                    }
                    if n >= 2 {
                        let feats = extract_frame_features(
                            &resolved.tokens,
                            &resolved.resolved_pos,
                            &resolved.resolved_cat,
                            &resolved.is_unknown,
                            i,
                        );
                        memory.record_frame_context(new_cid, lang.clone(), feats, epoch);
                    }
                    fission_actions.push(CognitiveAction::InduceConcept {
                        surface: cur_tok.to_string(),
                        lang: lang.clone(),
                        pos: new_pos,
                        category: new_cat,
                        assigned_id: new_cid,
                    });
                }
            }
        }

        let mut active_concepts: Vec<(ConceptId, f32)> = Vec::new();
        for i in 0..n {
            if let Some((cid, conf)) = resolved.resolved_ids.get(i).copied().flatten() {
                if source == RelationSource::InnerVoice && memory.is_quarantined(cid) {
                    continue;
                }
                let pos_i = resolved.resolved_pos.get(i).copied().unwrap_or(PartOfSpeech::Unknown);
                let weight = match pos_i {
                    PartOfSpeech::Determiner | PartOfSpeech::Conjunction => 0.25,
                    PartOfSpeech::SpatialPreposition | PartOfSpeech::Preposition => 0.55,
                    _ => conf.clamp(0.5, 1.0),
                };
                active_concepts.push((cid, weight));
            }
        }

        let mut actions: Vec<CognitiveAction> = fission_actions;
        let def_handled_pair = if source == RelationSource::InnerVoice
            || (dialogue_gate.is_some() && text.trim_end().ends_with('?'))
        {
            None
        } else {
            try_learn_definitional_relation_with_source(
                memory,
                lang,
                &resolved,
                context_hint,
                &mut active_concepts,
                &mut actions,
                epoch,
                source,
            )?
        };

        // Online self-supervised learning & frame context capture run on natural usage utterances,
        // skipping copular definitional templates (`"X is a Y"`) and `InnerVoice` reflections.
        if source != RelationSource::InnerVoice && def_handled_pair.is_none() {
            if let Some(ref mut l) = learner {
                l.observe_resolved_online(lang, &resolved);
            }
            if n >= 3 {
                for i in 0..n {
                    if resolved.is_unknown[i] {
                        continue;
                    }
                    let Some((cid, _)) = resolved.resolved_ids[i] else {
                        continue;
                    };
                    if matches!(
                        resolved.resolved_pos[i],
                        PartOfSpeech::Determiner
                            | PartOfSpeech::Pronoun
                            | PartOfSpeech::Conjunction
                    ) {
                        continue;
                    }
                    let should_capture = matches!(
                        resolved.resolved_cat[i],
                        SemanticCategory::SpatialRelation
                            | SemanticCategory::Unknown
                            | SemanticCategory::Location
                            | SemanticCategory::PhysicalObject
                            | SemanticCategory::Action
                            | SemanticCategory::Property
                    ) || memory
                        .concept(cid)
                        .map(|c| c.provisional || c.emergent_category.is_some())
                        .unwrap_or(false);
                    if should_capture {
                        let feats = extract_frame_features(
                            &resolved.tokens,
                            &resolved.resolved_pos,
                            &resolved.resolved_cat,
                            &resolved.is_unknown,
                            i,
                        );
                        memory.record_frame_context(cid, lang.clone(), feats, epoch);
                    }
                }
            }
        }

        let novel_count = resolved.is_unknown.iter().filter(|&&u| u).count();
        let unknown_ratio = if n > 0 {
            (novel_count as f32 / n as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let learner_ready = learner
            .as_deref()
            .map(|l| l.is_ready(lang))
            .unwrap_or(false);

        // Pass 1d: Spaced contextual belief reconsolidation (`M36`, `R-049`, `R-050`) for already-known
        // non-foundational concepts when strong contextual/perceptual evidence disagrees with their stored category.
        if source != RelationSource::InnerVoice && def_handled_pair.is_none() && learner_ready {
            if let Some(l) = learner.as_deref() {
                for i in 0..n {
                    if resolved.is_unknown[i] {
                        continue;
                    }
                    let Some((cid, _)) = resolved.resolved_ids[i] else {
                        continue;
                    };
                    if is_closed_class_pos(resolved.resolved_pos[i])
                        || memory.is_grounded_lexicon_concept(cid)
                    {
                        continue;
                    }
                    if let Some(mut pred) = l.predict_unknown(
                        lang,
                        &resolved.tokens,
                        &resolved.resolved_pos,
                        &resolved.resolved_cat,
                        &resolved.is_unknown,
                        i,
                        visual_cat_scores,
                    ) {
                        crate::frame_learner::apply_superordinate_concreteness_veto(
                            memory,
                            cid,
                            &mut pred,
                        );
                        if pred.confidence >= 0.72
                            && pred.category != SemanticCategory::Unknown
                            && pred.emergent_category.is_none()
                        {
                            if let Some((old_cat, new_cat)) = memory.record_category_evidence(
                                cid,
                                pred.category,
                                pred.pos,
                                pred.confidence,
                                source,
                                epoch,
                            ) {
                                actions.push(CognitiveAction::ReviseBelief {
                                    concept: cid,
                                    surface: resolved.tokens[i].clone(),
                                    old_category: old_cat,
                                    new_category: new_cat,
                                    reason: "spaced_contextual_reconsolidation".to_string(),
                                });
                            }
                        }
                    }
                }
            }
        }

        // Pass 2: multi-category zero-shot concept induction (disabled for `InnerVoice` to prevent hallucination writes).
        let mut predictions: Vec<InductionPrediction> = Vec::new();
        let mut uncertain_spans: Vec<(String, f32)> = Vec::new();
        if source != RelationSource::InnerVoice {
        for i in 0..n {
            if !resolved.is_unknown[i] {
                continue;
            }
            if let Some((dx, dy)) = def_handled_pair {
                if i == dx || i == dy {
                    continue;
                }
            }
            // M97/M100: In dialogue mode, never mint pronouns, determiners, conjunctions, negation cues, copulas, or question-cue typos.
            if let Some((_, grammar)) = dialogue_gate {
                let tok = resolved.tokens[i].as_str();
                if grammar.is_pronoun_or_interrogative(lang, tok)
                    || grammar.is_determiner(lang, tok)
                    || grammar.is_negation_cue(lang, tok)
                    || grammar.looks_like_question_cue_typo(lang, tok)
                    || grammar.is_single_token_relation_cue(lang, tok)
                    || grammar.plural_conjunction(lang).is_some_and(|c| c == tok)
                    || is_definitional_copula(tok)
                {
                    if grammar.looks_like_question_cue_typo(lang, tok) {
                        uncertain_spans.push((tok.to_string(), 0.78));
                    }
                    continue;
                }
                if text.trim_end().ends_with('?') {
                    if !neuroaxis_memory::is_non_inducible_function_word(tok) {
                        uncertain_spans.push((tok.to_string(), 0.78));
                    }
                    continue;
                }
            }
            let pred_opt = if learner_ready {
                learner.as_deref().and_then(|l| {
                    l.predict_unknown(
                        lang,
                        &resolved.tokens,
                        &resolved.resolved_pos,
                        &resolved.resolved_cat,
                        &resolved.is_unknown,
                        i,
                        visual_cat_scores,
                    )
                })
            } else if lang.as_str() == "en" {
                classify_unknown_in_frame(
                    &resolved.tokens,
                    &resolved.resolved_pos,
                    &resolved.resolved_cat,
                    &resolved.is_unknown,
                    i,
                    visual_cat_scores,
                )
            } else {
                None
            };

            let feats = if n >= 2 {
                extract_frame_features(
                    &resolved.tokens,
                    &resolved.resolved_pos,
                    &resolved.resolved_cat,
                    &resolved.is_unknown,
                    i,
                )
            } else {
                Vec::new()
            };

            if let Some(pred) = pred_opt.filter(|p| {
                !neuroaxis_memory::is_noise_like_surface(&p.surface)
                    && !neuroaxis_memory::is_non_inducible_function_word(&p.surface)
            }) {
                // M97: Gate unanchored uncertain dialogue predictions behind `SelfModel` before minting,
                // while preserving structurally anchored slots (`Det`, `SpatialPrep`, `MotionVerb`, `Prep`).
                if let Some((self_model, _)) = dialogue_gate {
                    let prev_is_anchor = i.checked_sub(1).is_some_and(|j| {
                        !resolved.is_unknown[j]
                            && matches!(
                                resolved.resolved_pos[j],
                                PartOfSpeech::Determiner
                                    | PartOfSpeech::SpatialPreposition
                                    | PartOfSpeech::MotionVerb
                                    | PartOfSpeech::Preposition
                            )
                    });
                    let next_is_anchor = (i + 1 < n)
                        && !resolved.is_unknown[i + 1]
                        && matches!(
                            resolved.resolved_pos[i + 1],
                            PartOfSpeech::Determiner | PartOfSpeech::SpatialPreposition
                        );
                    let has_structural_anchor =
                        prev_is_anchor || next_is_anchor || visual_cat_scores.is_some();
                    if !has_structural_anchor {
                        if !learner_ready {
                            if n <= 2 {
                                uncertain_spans.push((pred.surface.clone(), 0.72));
                            }
                            continue;
                        }
                        let uncertainty = (1.0 - pred.confidence).clamp(0.10, 0.95);
                        let decision = self_model.evaluate_decision_gate(
                            pred.confidence,
                            0.0,
                            uncertainty,
                            Some("text_io"),
                        );
                        if !matches!(decision.action, neuroaxis_core::KnowDoAbstain::Answer) {
                            uncertain_spans.push((pred.surface.clone(), uncertainty));
                            continue;
                        }
                    }
                }
                let pre_existing = memory
                    .lookup_lexeme(lang, &pred.surface)
                    .is_some_and(|h| !h.is_empty());
                let assigned_id = if let Some(ec_id) = pred.emergent_category {
                    memory.induce_emergent_concept(
                        &pred.surface,
                        lang.clone(),
                        ec_id,
                        context_hint,
                        &active_concepts,
                        epoch,
                    )?
                } else {
                    memory.induce_concept(
                        &pred.surface,
                        lang.clone(),
                        pred.pos,
                        pred.category,
                        context_hint,
                        &active_concepts,
                        epoch,
                    )?
                };
                if !pre_existing && source == RelationSource::Corpus {
                    // Unattended corpus inductions stay quarantined (out of recall) until
                    // corroborated across distinct documents.
                    memory.quarantine_corpus_induced(assigned_id, epoch);
                }
                if !feats.is_empty() {
                    memory.record_frame_context(assigned_id, lang.clone(), feats, epoch);
                }
                active_concepts.push((assigned_id, 1.0));
                if let Some(slot) = resolved.resolved_ids.get_mut(i) {
                    *slot = Some((assigned_id, 1.0));
                }
                actions.push(CognitiveAction::InduceConcept {
                    surface: pred.surface.clone(),
                    lang: lang.clone(),
                    pos: pred.pos,
                    category: pred.category,
                    assigned_id,
                });
                predictions.push(pred);
            } else if dialogue_gate.is_some()
                && (n == 1
                    || (n <= 3
                        && !i.checked_sub(1).is_some_and(|j| {
                            !resolved.is_unknown[j]
                                && matches!(
                                    resolved.resolved_pos[j],
                                    PartOfSpeech::Determiner
                                        | PartOfSpeech::SpatialPreposition
                                        | PartOfSpeech::MotionVerb
                                        | PartOfSpeech::Preposition
                                )
                        })
                        && !((i + 1 < n)
                            && !resolved.is_unknown[i + 1]
                            && matches!(
                                resolved.resolved_pos[i + 1],
                                PartOfSpeech::Determiner | PartOfSpeech::SpatialPreposition
                            ))))
            {
                // M97: Withhold isolated or short unanchored dialogue unknowns from provisional
                // minting. Emit clarification only on isolated unknowns (`n == 1`) or utterances
                // with no resolved content concepts.
                let surface = &resolved.tokens[i];
                if surface.chars().count() >= 2
                    && !neuroaxis_memory::is_non_inducible_function_word(surface)
                    && (n == 1 || active_concepts.is_empty())
                {
                    uncertain_spans.push((surface.clone(), 0.72));
                }
            } else if n >= 2
                && resolved.tokens[i].chars().count() >= 2
                && !neuroaxis_memory::is_non_inducible_function_word(&resolved.tokens[i])
            {
                let surface = &resolved.tokens[i];
                let assigned_id = memory.induce_provisional_concept(
                    surface,
                    lang.clone(),
                    context_hint,
                    &active_concepts,
                    epoch,
                )?;
                if !feats.is_empty() {
                    memory.record_frame_context(assigned_id, lang.clone(), feats, epoch);
                }
                active_concepts.push((assigned_id, 0.85));
                if let Some(slot) = resolved.resolved_ids.get_mut(i) {
                    *slot = Some((assigned_id, 0.85));
                }
                actions.push(CognitiveAction::InduceConcept {
                    surface: surface.clone(),
                    lang: lang.clone(),
                    pos: PartOfSpeech::Unknown,
                    category: SemanticCategory::Unknown,
                    assigned_id,
                });
            }
        }
        }

        let mut owned_parts: Vec<(Vec<f32>, f32)> = Vec::new();
        for &(cid, w) in &active_concepts {
            if let Some(emb) = memory.concept_embedding_vec(cid) {
                owned_parts.push((emb, w));
            }
        }
        let vec_parts: Vec<(&[f32], f32)> = owned_parts
            .iter()
            .map(|(v, w)| (v.as_slice(), *w))
            .collect();
        let syntactic_vec = blend_unit_vecs(&vec_parts, dim);
        let episode_roles = extract_episode_roles(
            memory,
            lang,
            text,
            &resolved.tokens,
            &resolved.resolved_ids,
            &resolved.resolved_pos,
        );

        Ok(UtteranceAnalysis {
            active_concepts,
            actions,
            syntactic_vec,
            unknown_ratio,
            predictions,
            episode_roles,
            uncertain_spans,
            zoomed_polysemy,
        })
    }

    /// Analyzes `text` in `lang` against `memory`, inducing unknown entities grounded in
    /// syntactic and optional multimodal visual context.
    pub fn analyze(
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        text: &str,
        context_hint: &[f32],
        visual_cat_scores: Option<&[(SemanticCategory, f32); 4]>,
        epoch: u64,
    ) -> Result<UtteranceAnalysis, MemoryError> {
        Self::analyze_with_learner(
            memory,
            lang,
            text,
            context_hint,
            visual_cat_scores,
            None,
            epoch,
        )
    }
}

/// Compatibility alias preserving the Milestone 0–3 type name while delegating to
/// [`SyntacticRelationalSpecialist`].
pub struct SyntacticLocationSpecialist;

impl SyntacticLocationSpecialist {
    pub fn analyze(
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        text: &str,
        context_hint: &[f32],
        epoch: u64,
    ) -> Result<UtteranceAnalysis, MemoryError> {
        SyntacticRelationalSpecialist::analyze(memory, lang, text, context_hint, None, epoch)
    }
}

/// Specialist 2 (`SpatialVisual`): visual prototype perception, category similarity cues,
/// and cross-lingual surface word grounding.
pub struct SpatialVisualSpecialist;

impl SpatialVisualSpecialist {
    /// Matches a visual prototype embedding against memory and optionally binds `label_hint`.
    pub fn analyze_visual(
        memory: &mut AssociativeMemory,
        visual_embedding: &[f32],
        label_hint: Option<&(LanguageTag, String)>,
    ) -> VisualAnalysis {
        let dim = memory.dim();
        let vis_norm = l2_normalize(visual_embedding);
        let visual_cat_scores = memory.visual_category_similarities(&vis_norm);
        let matches = memory.match_visual_prototype(&vis_norm, 0.25);

        let mut active_concepts = Vec::new();
        let mut actions = Vec::new();
        let mut owned_parts: Vec<(Vec<f32>, f32)> = Vec::new();
        for &(cid, sim) in matches.iter().take(3) {
            active_concepts.push((cid, sim));
            if let Some(emb) = memory.concept_embedding_vec(cid) {
                owned_parts.push((emb, 0.45 * sim));
            }
        }
        let mut parts: Vec<(&[f32], f32)> = Vec::new();
        if vis_norm.len() == dim && l2_norm(&vis_norm) > 1e-4 {
            parts.push((&vis_norm, 0.75));
        }
        for (emb, w) in &owned_parts {
            parts.push((emb.as_slice(), *w));
        }
        let visual_vec = blend_unit_vecs(&parts, dim);

        if let (Some((lang, word)), Some(&(cid, sim))) = (label_hint, matches.first()) {
            let conf = memory.bind_lexeme_hebbian(word, lang.clone(), cid, 0.85 * sim);
            actions.push(CognitiveAction::BindLexeme {
                surface: word.clone(),
                lang: lang.clone(),
                concept: cid,
                confidence: conf,
            });
        }

        VisualAnalysis {
            active_concepts,
            actions,
            visual_vec,
            visual_cat_scores,
        }
    }

    /// Grounds unknown surface words from `lang` onto visually matched concepts in a
    /// [`SensoryInput::MultimodalEpisode`].
    pub fn ground_multimodal(
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        text: &str,
        visual_embedding: &[f32],
    ) -> VisualAnalysis {
        let analysis = Self::analyze_visual(memory, visual_embedding, None);
        let mut actions = analysis.actions;

        if let Some(&(top_concept, sim)) = analysis.active_concepts.first() {
            let tokens = tokenize_words(text);
            // When paired with a single foreign-language word (e.g. "praia"/"floresta"), or unknown
            // label word in an utterance that does not already match known syntax, bind if unambiguous.
            if tokens.len() <= 2 {
                for tok in tokens {
                    if tok.len() < 2 {
                        continue;
                    }
                    let already_strong_here = memory
                        .lookup_lexeme(lang, &tok)
                        .map(|hits| hits.iter().any(|&(c, w)| c == top_concept && w > 0.8))
                        .unwrap_or(false);
                    if already_strong_here {
                        continue;
                    }
                    if memory.lookup_lexeme(lang, &tok).is_none() {
                        let conf = memory.bind_lexeme_hebbian(
                            &tok,
                            lang.clone(),
                            top_concept,
                            (0.85 * sim).clamp(0.5, 0.95),
                        );
                        actions.push(CognitiveAction::BindLexeme {
                            surface: tok,
                            lang: lang.clone(),
                            concept: top_concept,
                            confidence: conf,
                        });
                    }
                }
            }
        }

        VisualAnalysis {
            active_concepts: analysis.active_concepts,
            actions,
            visual_vec: analysis.visual_vec,
            visual_cat_scores: analysis.visual_cat_scores,
        }
    }
}

/// Compatibility alias preserving Milestone 0–3 type name while delegating to
/// [`SpatialVisualSpecialist`].
pub struct MultimodalLanguageSpecialist;

impl MultimodalLanguageSpecialist {
    pub fn ground(
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        text: &str,
        visual_embedding: &[f32],
    ) -> VisualAnalysis {
        SpatialVisualSpecialist::ground_multimodal(memory, lang, text, visual_embedding)
    }
}

/// Specialist 3 (`CausalTemporal`): maintains temporal scene coherence and memory continuity
/// across active utterances and silent `Idle` ticks.
pub struct CausalTemporalSpecialist;

impl CausalTemporalSpecialist {
    pub fn build_signal(
        context_state: &[f32],
        memory_vec: &[f32],
        workspace_summary: &[f32],
        dim: usize,
    ) -> Vec<f32> {
        blend_unit_vecs(
            &[
                (context_state, 0.55),
                (memory_vec, 0.35),
                (workspace_summary, 0.10),
            ],
            dim,
        )
    }
}

/// Specialist 4 (`SurpriseDetector`): measures latent JEPA prediction residual between
/// predicted $z_{t}$ and observed sensory vector to detect context shifts and novelty.
pub struct SurpriseDetectorSpecialist;

impl SurpriseDetectorSpecialist {
    pub fn build_signal(
        sensory_vec: &[f32],
        prev_pred_vec: &[f32],
        prediction_surprise: f32,
        dim: usize,
    ) -> (Vec<f32>, f32) {
        let surprise_norm = if prediction_surprise.is_finite() {
            (prediction_surprise / 1.5).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if sensory_vec.len() != dim || prev_pred_vec.len() != dim || l2_norm(sensory_vec) <= 1e-4 {
            return (vec![0.0; dim], surprise_norm);
        }
        let residual: Vec<f32> = sensory_vec
            .iter()
            .zip(prev_pred_vec.iter())
            .map(|(&s, &p)| s - p)
            .collect();
        (l2_normalize(&residual), surprise_norm)
    }
}

/// Single test case in the 4-category held-out zero-shot generalization benchmark.
#[derive(Debug, Clone, Copy)]
pub struct ZeroShotTestCase {
    pub frame: &'static str,
    pub target_surface: &'static str,
    pub expected_category: SemanticCategory,
}

/// Summary metrics emitted by [`evaluate_zero_shot_generalization`].
#[derive(Debug, Clone)]
pub struct ZeroShotBenchmarkReport {
    pub total_cases: usize,
    pub correct: usize,
    pub overall_accuracy: f32,
    pub mean_prototype_cosine: f32,
    pub per_category: [(SemanticCategory, usize, usize); 4],
    pub misses: Vec<(String, SemanticCategory, Option<SemanticCategory>)>,
}

/// Returns 40 unseen syntactic test frames (`10 Location`, `10 PhysicalObject`, `10 Action`, `10 Property`)
/// using 40 invented nonce words absent from both starter and WordNet lexicons.
pub fn zero_shot_unseen_test_frames() -> Vec<ZeroShotTestCase> {
    vec![
        // 10 Location frames
        ZeroShotTestCase { frame: "the traveler walked toward valdris", target_surface: "valdris", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "she arrived at the kaldor", target_surface: "kaldor", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "they entered solmara quickly", target_surface: "solmara", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "he traveled into a veridan", target_surface: "veridan", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "the person ran across tarnis", target_surface: "tarnis", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "she went from the city to belkor", target_surface: "belkor", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "the sun was over the mirell", target_surface: "mirell", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "a warm river ran through dravik", target_surface: "dravik", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "he entered the ostrin near the sea", target_surface: "ostrin", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "they walked beyond that lorven", target_surface: "lorven", expected_category: SemanticCategory::Location },
        // 10 PhysicalObject frames
        ZeroShotTestCase { frame: "she opened the zorbak", target_surface: "zorbak", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "the traveler saw a warm kestrelin", target_surface: "kestrelin", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "he opened the house with a flintor", target_surface: "flintor", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "they traveled without her brazel", target_surface: "brazel", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "she entered the forest using this tovin", target_surface: "tovin", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "it is a quendel", target_surface: "quendel", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "the person saw my marvik on the table", target_surface: "marvik", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "that plinthor was near the bridge", target_surface: "plinthor", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "he saw his draxel inside the castle", target_surface: "draxel", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "she opened a vorbin by the river", target_surface: "vorbin", expected_category: SemanticCategory::PhysicalObject },
        // 10 Action frames
        ZeroShotTestCase { frame: "she can vrenn across the plain", target_surface: "vrenn", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "the traveler quickly skarned toward the river", target_surface: "skarned", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "the person was blorping the cup", target_surface: "blorping", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "they would drelk into the kitchen", target_surface: "drelk", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "he could quietly flimm inside the house", target_surface: "flimm", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "the traveler quorbed the fridge carefully", target_surface: "quorbed", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "she was suddenly snarving near the beach", target_surface: "snarving", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "he walked and trelled to the mountain", target_surface: "trelled", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "a traveler might wexen this lamp", target_surface: "wexen", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "they should zantify the bridge", target_surface: "zantify", expected_category: SemanticCategory::Action },
        // 10 Property frames
        ZeroShotTestCase { frame: "the ocean was pluvish", target_surface: "pluvish", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "she walked into the brumish forest", target_surface: "brumish", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "he saw a glintar wave", target_surface: "glintar", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "the water is very varnous", target_surface: "varnous", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "this mountain was extremely zelik", target_surface: "zelik", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "they entered a warm and murkful house", target_surface: "murkful", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "the city is warm and franticous", target_surface: "franticous", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "she traveled across the slorid plain", target_surface: "slorid", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "a remarkably trevial cup was on the table", target_surface: "trevial", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "the sea was quite quorive", target_surface: "quorive", expected_category: SemanticCategory::Property },
    ]
}

fn evaluate_zero_shot_inner(
    base_memory: &AssociativeMemory,
    lang: &LanguageTag,
    cases: &[ZeroShotTestCase],
    learner: Option<&SyntacticFrameLearner>,
) -> Result<ZeroShotBenchmarkReport, MemoryError> {
    let cats = [
        SemanticCategory::Location,
        SemanticCategory::PhysicalObject,
        SemanticCategory::Action,
        SemanticCategory::Property,
    ];
    let mut per_cat = [
        (SemanticCategory::Location, 0usize, 0usize),
        (SemanticCategory::PhysicalObject, 0usize, 0usize),
        (SemanticCategory::Action, 0usize, 0usize),
        (SemanticCategory::Property, 0usize, 0usize),
    ];
    let mut correct = 0usize;
    let mut cos_sum = 0.0f32;
    let mut misses = Vec::new();
    let zero_ctx = vec![0.0; base_memory.dim()];

    for tc in cases {
        let mut mem = base_memory.clone();
        let induced = if let Some(l) = learner {
            let resolved =
                SyntacticRelationalSpecialist::resolve_tokens_bidirectional(&mem, lang, tc.frame);
            resolved.tokens.iter().enumerate().find_map(|(idx, surf)| {
                if !resolved.is_unknown[idx] || surf != tc.target_surface {
                    return None;
                }
                let pred = l.predict_unknown(
                    lang,
                    &resolved.tokens,
                    &resolved.resolved_pos,
                    &resolved.resolved_cat,
                    &resolved.is_unknown,
                    idx,
                    None,
                )?;
                let cid = mem
                    .induce_concept(
                        &pred.surface,
                        lang.clone(),
                        pred.pos,
                        pred.category,
                        &zero_ctx,
                        &[],
                        1,
                    )
                    .ok()?;
                Some((pred.category, cid))
            })
        } else {
            let analysis = SyntacticRelationalSpecialist::analyze(
                &mut mem,
                lang,
                tc.frame,
                &zero_ctx,
                None,
                1,
            )?;
            analysis.actions.iter().find_map(|a| match a {
                CognitiveAction::InduceConcept {
                    surface,
                    category,
                    assigned_id,
                    ..
                } if surface == tc.target_surface => Some((*category, *assigned_id)),
                _ => None,
            })
        };

        let cat_idx = cats
            .iter()
            .position(|&c| c == tc.expected_category)
            .unwrap_or(0);
        per_cat[cat_idx].2 += 1;

        match induced {
            Some((pred_cat, cid)) if pred_cat == tc.expected_category => {
                correct += 1;
                per_cat[cat_idx].1 += 1;
                if let Some(emb) = mem.concept_embedding(cid) {
                    let proto = mem.category_prototype(tc.expected_category);
                    cos_sum += cosine_similarity(emb, &proto);
                }
            }
            other => {
                misses.push((
                    format!("{} ({})", tc.frame, tc.target_surface),
                    tc.expected_category,
                    other.map(|(c, _)| c),
                ));
            }
        }
    }

    let total_cases = cases.len().max(1);
    Ok(ZeroShotBenchmarkReport {
        total_cases: cases.len(),
        correct,
        overall_accuracy: correct as f32 / total_cases as f32,
        mean_prototype_cosine: cos_sum / (correct.max(1) as f32),
        per_category: per_cat,
        misses,
    })
}

/// Evaluates 4-category zero-shot concept induction cleanly on an isolated per-case basis
/// against `base_memory` (returns accuracy, per-category counts, and prototype cosine alignment).
pub fn evaluate_zero_shot_generalization(
    base_memory: &AssociativeMemory,
    cases: &[ZeroShotTestCase],
) -> Result<ZeroShotBenchmarkReport, MemoryError> {
    evaluate_zero_shot_inner(base_memory, &LanguageTag::en(), cases, None)
}

/// Evaluates 4-category zero-shot concept induction in `lang` strictly through the learned
/// [`SyntacticFrameLearner`] (zero hardcoded rule fallbacks).
pub fn evaluate_zero_shot_with_learner(
    base_memory: &AssociativeMemory,
    lang: &LanguageTag,
    learner: &SyntacticFrameLearner,
    cases: &[ZeroShotTestCase],
) -> Result<ZeroShotBenchmarkReport, MemoryError> {
    evaluate_zero_shot_inner(base_memory, lang, cases, Some(learner))
}

/// Evaluates whether a multimodal `SensoryInput` (text + visual prototype) disambiguates an
/// unknown noun via [`SpatialVisualSpecialist`] + [`SyntacticRelationalSpecialist`].
pub fn run_multimodal_induction_step(
    memory: &mut AssociativeMemory,
    input: &SensoryInput,
    context_hint: &[f32],
    epoch: u64,
) -> Result<(UtteranceAnalysis, Option<VisualAnalysis>), MemoryError> {
    match input {
        SensoryInput::Utterance { lang, text } => {
            let syn = SyntacticRelationalSpecialist::analyze(
                memory,
                lang,
                text,
                context_hint,
                None,
                epoch,
            )?;
            Ok((syn, None))
        }
        SensoryInput::MultimodalEpisode {
            lang,
            text,
            visual_embedding,
        } => {
            let vis =
                SpatialVisualSpecialist::ground_multimodal(memory, lang, text, visual_embedding);
            let syn = SyntacticRelationalSpecialist::analyze(
                memory,
                lang,
                text,
                context_hint,
                Some(&vis.visual_cat_scores),
                epoch,
            )?;
            Ok((syn, Some(vis)))
        }
        _ => Ok((
            UtteranceAnalysis {
                active_concepts: Vec::new(),
                actions: Vec::new(),
                syntactic_vec: vec![0.0; memory.dim()],
                unknown_ratio: 0.0,
                predictions: Vec::new(),
                episode_roles: EpisodeRoles::default(),
                uncertain_spans: Vec::new(),
                zoomed_polysemy: false,
            },
            None,
        )),
    }
}

fn is_role_discourse_or_temporal_skip(tok: &str) -> bool {
    matches!(
        tok,
        "the"
            | "a"
            | "an"
            | "this"
            | "that"
            | "these"
            | "those"
            | "my"
            | "his"
            | "her"
            | "their"
            | "our"
            | "o"
            | "os"
            | "as"
            | "um"
            | "uma"
            | "yesterday"
            | "today"
            | "tomorrow"
            | "morning"
            | "afternoon"
            | "evening"
            | "night"
            | "ontem"
            | "hoje"
            | "manhã"
            | "manha"
            | "tarde"
            | "noite"
            | "afterwards"
            | "after"
            | "following"
            | "then"
            | "later"
            | "before"
            | "and"
            | "but"
            | "depois"
            | "então"
            | "entao"
            | "e"
            | "there"
            | "here"
            | "back"
    )
}

fn is_spatial_goal_or_loc_prep(tok: &str) -> bool {
    matches!(
        tok,
        "to" | "into"
            | "toward"
            | "towards"
            | "in"
            | "at"
            | "inside"
            | "onto"
            | "para"
            | "em"
            | "no"
            | "na"
            | "ao"
            | "à"
    )
}

fn classify_construction_verb(
    memory: &AssociativeMemory,
    tok: &str,
    resolved_id: Option<(ConceptId, f32)>,
    resolved_pos: PartOfSpeech,
    has_following_spatial_prep: bool,
) -> EpisodeActionRole {
    if matches!(
        tok,
        "give"
            | "gave"
            | "hand"
            | "handed"
            | "pass"
            | "passed"
            | "deu"
            | "entregou"
            | "passou"
    ) {
        return EpisodeActionRole::Transfer;
    }
    if matches!(
        tok,
        "drop"
            | "dropped"
            | "discard"
            | "discarded"
            | "put"
            | "leave"
            | "left"
            | "release"
            | "released"
            | "soltar"
            | "soltou"
            | "deixar"
            | "deixou"
            | "largar"
            | "largou"
    ) {
        return EpisodeActionRole::Release;
    }
    if matches!(
        tok,
        "get"
            | "got"
            | "grab"
            | "grabbed"
            | "pick"
            | "picked"
            | "take"
            | "took"
            | "carry"
            | "carried"
            | "hold"
            | "held"
            | "pegar"
            | "pegou"
            | "levar"
            | "levou"
    ) {
        return EpisodeActionRole::Acquire;
    }
    if matches!(
        tok,
        "go" | "went"
            | "move"
            | "moved"
            | "walk"
            | "walked"
            | "journey"
            | "journeyed"
            | "travel"
            | "travelled"
            | "traveled"
            | "run"
            | "ran"
            | "enter"
            | "entered"
            | "arrive"
            | "arrived"
            | "return"
            | "returned"
            | "ir"
            | "foi"
            | "andar"
            | "andou"
            | "entrar"
            | "entrou"
            | "chegar"
            | "chegou"
    ) {
        return EpisodeActionRole::Move;
    }
    if has_following_spatial_prep
        && matches!(
            tok,
            "is" | "was" | "were" | "are" | "está" | "esta" | "estava"
        )
    {
        return EpisodeActionRole::Move;
    }
    if resolved_pos == PartOfSpeech::MotionVerb {
        if let Some((cid, _)) = resolved_id {
            if memory
                .concept(memory.canonical_id(cid))
                .is_some_and(|n| n.synset_key.is_some())
            {
                return EpisodeActionRole::Move;
            }
        }
    }
    EpisodeActionRole::Neutral
}

/// Extracts language-general construction-grammar thematic roles (`Agent`, `Object`, `Location`,
/// `EpisodeActionRole`, and `temporal_rank`) directly from the resolved clause (`Fillmore 1968`,
/// `Tulving 1972`, `Goldberg 1995`, `M39`).
pub(crate) fn extract_episode_roles(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    raw_text: &str,
    tokens: &[String],
    resolved_ids: &[Option<(ConceptId, f32)>],
    resolved_pos: &[PartOfSpeech],
) -> EpisodeRoles {
    if tokens.len() < 2 || raw_text.trim_end().ends_with('?') {
        return EpisodeRoles::default();
    }
    if tokens.first().is_some_and(|t| {
        matches!(
            t.as_str(),
            "where"
                | "what"
                | "who"
                | "why"
                | "when"
                | "how"
                | "is"
                | "was"
                | "are"
                | "does"
                | "do"
                | "onde"
                | "qual"
                | "quais"
        )
    }) {
        return EpisodeRoles::default();
    }

    let mut roles = EpisodeRoles::default();
    for tok in tokens {
        let rank = match tok.as_str() {
            "yesterday" | "ontem" => Some(1),
            "morning" | "manhã" | "manha" => Some(2),
            "afternoon" | "tarde" => Some(3),
            "evening" | "night" | "noite" => Some(4),
            _ => None,
        };
        if rank.is_some() {
            roles.temporal_rank = rank;
            break;
        }
    }

    let cid_at = |idx: usize| -> Option<ConceptId> {
        resolved_ids
            .get(idx)
            .copied()
            .flatten()
            .map(|(c, _)| memory.canonical_id(c))
            .or_else(|| {
                tokens.get(idx).and_then(|t| {
                    memory
                        .resolve_lexeme(lang, t)
                        .first()
                        .map(|&(c, _)| memory.canonical_id(c))
                })
            })
    };

    let clean_np_surface = |slice: &[String]| -> (String, Option<ConceptId>) {
        let mut start = 0usize;
        while start < slice.len()
            && matches!(
                slice[start].as_str(),
                "the" | "a" | "an" | "o" | "os" | "as" | "um" | "uma"
            )
        {
            start += 1;
        }
        let mut end = slice.len();
        while end > start && is_role_discourse_or_temporal_skip(&slice[end - 1]) {
            end -= 1;
        }
        if start >= end {
            return (String::new(), None);
        }
        let surf = slice[start..end].join(" ");
        let head_cid = memory
            .resolve_lexeme(lang, &surf)
            .first()
            .map(|&(c, _)| memory.canonical_id(c))
            .or_else(|| {
                memory
                    .resolve_lexeme(lang, &slice[end - 1])
                    .first()
                    .map(|&(c, _)| memory.canonical_id(c))
            });
        (surf, head_cid)
    };

    // Negated clauses (`no longer`, `not`, `never`, `não`) either assert a negated location (`qa9`)
    // or do not assert positive movement/possession.
    let is_negated = tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "not" | "never" | "não" | "nao" | "nunca" | "neither"
        )
    }) || tokens
        .windows(2)
        .any(|w| w[0] == "no" && w[1] == "longer");
    if is_negated {
        if let Some(cop_idx) = tokens.iter().position(|t| {
            matches!(
                t.as_str(),
                "is" | "was" | "are" | "were" | "está" | "esta" | "estava"
            )
        }) {
            if cop_idx >= 1 {
                if let Some(prep_rel) = tokens[cop_idx + 1..]
                    .iter()
                    .position(|t| matches!(t.as_str(), "in" | "at" | "inside" | "em" | "no" | "na"))
                {
                    let prep_idx = cop_idx + 1 + prep_rel;
                    let (subj_surf, subj_cid) = clean_np_surface(&tokens[..cop_idx]);
                    let (loc_surf, loc_cid) = clean_np_surface(&tokens[prep_idx + 1..]);
                    if !subj_surf.is_empty() && !loc_surf.is_empty() {
                        roles.action_role = EpisodeActionRole::NegateLocation;
                        roles.agent = subj_cid.or_else(|| cid_at(cop_idx - 1));
                        roles.agent_surface = Some(subj_surf);
                        roles.location = loc_cid.or_else(|| cid_at(tokens.len() - 1));
                        roles.location_surface = Some(loc_surf);
                        return roles;
                    }
                }
            }
        }
        return roles;
    }

    // 1. Spatial / directional / size-order relations (`qa4`, `qa17`, `qa18`, `qa19`),
    // preserving full multi-word noun phrases (`"pink rectangle"`, `"box of chocolates"`).
    if let Some(fits_idx) = tokens.iter().position(|t| t == "fits" || t == "fit") {
        if fits_idx >= 1
            && fits_idx + 2 < tokens.len()
            && matches!(tokens[fits_idx + 1].as_str(), "inside" | "in")
        {
            let (x_surf, x_cid) = clean_np_surface(&tokens[..fits_idx]);
            let (y_surf, y_cid) = clean_np_surface(&tokens[fits_idx + 2..]);
            if !x_surf.is_empty() && !y_surf.is_empty() {
                roles.action_role = EpisodeActionRole::SpatialRelation;
                roles.spatial_rel = Some(SpatialRelationCue::FitsInside);
                roles.agent = x_cid;
                roles.agent_surface = Some(x_surf);
                roles.location = y_cid;
                roles.location_surface = Some(y_surf);
                return roles;
            }
        }
    }
    if let Some(cop_idx) = tokens
        .iter()
        .position(|t| matches!(t.as_str(), "is" | "was" | "are" | "were"))
    {
        if cop_idx >= 1 && cop_idx + 2 < tokens.len() {
            let rhs = &tokens[cop_idx + 1..];
            let spatial_match: Option<(SpatialRelationCue, usize)> = if rhs.len() >= 3
                && rhs[1] == "of"
                && matches!(rhs[0].as_str(), "north" | "south" | "east" | "west")
            {
                let cue = match rhs[0].as_str() {
                    "north" => SpatialRelationCue::NorthOf,
                    "south" => SpatialRelationCue::SouthOf,
                    "east" => SpatialRelationCue::EastOf,
                    _ => SpatialRelationCue::WestOf,
                };
                Some((cue, 2))
            } else if rhs.len() >= 5
                && rhs[0] == "to"
                && rhs[1] == "the"
                && matches!(rhs[2].as_str(), "left" | "right")
                && rhs[3] == "of"
            {
                let cue = if rhs[2] == "left" {
                    SpatialRelationCue::LeftOf
                } else {
                    SpatialRelationCue::RightOf
                };
                Some((cue, 4))
            } else if rhs.len() >= 3
                && matches!(rhs[0].as_str(), "left" | "right")
                && rhs[1] == "of"
            {
                let cue = if rhs[0] == "left" {
                    SpatialRelationCue::LeftOf
                } else {
                    SpatialRelationCue::RightOf
                };
                Some((cue, 2))
            } else if rhs.len() >= 2 && matches!(rhs[0].as_str(), "above" | "below") {
                let cue = if rhs[0] == "above" {
                    SpatialRelationCue::Above
                } else {
                    SpatialRelationCue::Below
                };
                Some((cue, 1))
            } else if rhs.len() >= 3
                && matches!(rhs[0].as_str(), "bigger" | "larger")
                && rhs[1] == "than"
            {
                Some((SpatialRelationCue::BiggerThan, 2))
            } else {
                None
            };

            if let Some((cue, y_offset)) = spatial_match {
                let (x_surf, x_cid) = clean_np_surface(&tokens[..cop_idx]);
                let (y_surf, y_cid) = clean_np_surface(&rhs[y_offset..]);
                if !x_surf.is_empty() && !y_surf.is_empty() {
                    roles.action_role = EpisodeActionRole::SpatialRelation;
                    roles.spatial_rel = Some(cue);
                    roles.agent = x_cid;
                    roles.agent_surface = Some(x_surf);
                    roles.location = y_cid;
                    roles.location_surface = Some(y_surf);
                    return roles;
                }
            }

            // 2. Disjunctive / uncertain location (`qa10`: `"Bill is either in the school or the office"`).
            if rhs.first().is_some_and(|t| t == "either") {
                if let Some(or_pos) = rhs.iter().position(|t| t == "or") {
                    if or_pos >= 2 && or_pos + 1 < rhs.len() {
                        let mut l1_slice = &rhs[1..or_pos];
                        if l1_slice
                            .first()
                            .is_some_and(|t| matches!(t.as_str(), "in" | "at" | "inside"))
                        {
                            l1_slice = &l1_slice[1..];
                        }
                        let mut l2_slice = &rhs[or_pos + 1..];
                        if l2_slice
                            .first()
                            .is_some_and(|t| matches!(t.as_str(), "in" | "at" | "inside"))
                        {
                            l2_slice = &l2_slice[1..];
                        }
                        let (subj_surf, subj_cid) = clean_np_surface(&tokens[..cop_idx]);
                        let (l1_surf, l1_cid) = clean_np_surface(l1_slice);
                        let (l2_surf, l2_cid) = clean_np_surface(l2_slice);
                        if !subj_surf.is_empty() && !l1_surf.is_empty() && !l2_surf.is_empty() {
                            roles.action_role = EpisodeActionRole::UncertainLocation;
                            roles.agent = subj_cid.or_else(|| cid_at(cop_idx - 1));
                            roles.agent_surface = Some(subj_surf);
                            roles.location = l1_cid;
                            roles.location_surface = Some(l1_surf);
                            roles.alt_location = l2_cid;
                            roles.alt_location_surface = Some(l2_surf);
                            return roles;
                        }
                    }
                }
            }
        }
    }

    // Locate main predicate verb (must follow at least one non-skip subject token).
    let mut verb_match: Option<(usize, EpisodeActionRole)> = None;
    for j in 1..tokens.len() {
        let has_subj_before = (0..j).any(|k| !is_role_discourse_or_temporal_skip(&tokens[k]));
        if !has_subj_before {
            continue;
        }
        let has_spatial_after = ((j + 1)..tokens.len()).any(|k| is_spatial_goal_or_loc_prep(&tokens[k]));
        let r_id = resolved_ids.get(j).copied().flatten();
        let r_pos = resolved_pos.get(j).copied().unwrap_or(PartOfSpeech::Unknown);
        let role = classify_construction_verb(memory, &tokens[j], r_id, r_pos, has_spatial_after);
        if role != EpisodeActionRole::Neutral {
            verb_match = Some((j, role));
            break;
        }
    }

    let Some((verb_idx, action_role)) = verb_match else {
        // 6. Copular class membership (`"Lily is a swan"`, `qa16`) or bare 1-word attribute/state
        // (`"Bernhard is white"`, `"Jason is thirsty"`, `qa16`/`qa20`) — leaves `"afraid of ..."` (`qa15`) untouched.
        if let Some(cop_idx) = tokens
            .iter()
            .position(|t| matches!(t.as_str(), "is" | "was" | "é" | "era"))
        {
            if cop_idx >= 1 && cop_idx + 1 < tokens.len() {
                let rhs = &tokens[cop_idx + 1..];
                let (subj_surf, subj_cid) = clean_np_surface(&tokens[..cop_idx]);
                if !subj_surf.is_empty() {
                    if rhs.len() >= 2
                        && rhs.len() <= 3
                        && matches!(rhs[0].as_str(), "a" | "an" | "um" | "uma")
                    {
                        let (cls_surf, cls_cid) = clean_np_surface(&rhs[1..]);
                        if !cls_surf.is_empty() {
                            roles.action_role = EpisodeActionRole::AssignClass;
                            roles.agent = subj_cid.or_else(|| cid_at(cop_idx - 1));
                            roles.agent_surface = Some(subj_surf);
                            roles.attribute = cls_cid;
                            roles.attribute_surface = Some(cls_surf);
                        }
                    } else if rhs.len() == 1 && !is_role_discourse_or_temporal_skip(&rhs[0]) {
                        let attr_surf = rhs[0].clone();
                        roles.action_role = EpisodeActionRole::AssignAttribute;
                        roles.agent = subj_cid.or_else(|| cid_at(cop_idx - 1));
                        roles.agent_surface = Some(subj_surf);
                        roles.attribute = cid_at(cop_idx + 1);
                        roles.attribute_surface = Some(attr_surf);
                    }
                }
            }
        }
        return roles;
    };
    roles.action_role = action_role;

    // Agent(s): handle coordinated compound subjects (`"John and Mary travelled..."`,
    // `"João e Maria foram..."`) by splitting `0..verb_idx` on coordinating conjunctions and
    // taking the head noun of each conjunct (`M49`). Single-agent spans keep exact behavior.
    let is_coord_conj = |t: &str| matches!(t, "and" | "e" | "und");
    let has_coord = (0..verb_idx).any(|k| is_coord_conj(tokens[k].as_str()));
    if has_coord {
        let mut span_start = 0usize;
        let mut coord_agents: Vec<(ConceptId, String)> = Vec::new();
        for k in 0..=verb_idx {
            let at_sep = k == verb_idx || is_coord_conj(tokens[k].as_str());
            if at_sep {
                for j in (span_start..k).rev() {
                    let t = tokens[j].as_str();
                    if is_role_discourse_or_temporal_skip(t)
                        || is_spatial_goal_or_loc_prep(t)
                        || matches!(
                            t,
                            "the" | "a" | "an" | "o" | "os" | "as" | "um" | "uma"
                        )
                    {
                        continue;
                    }
                    if let Some(cid) = cid_at(j) {
                        if !coord_agents.iter().any(|(c, _)| *c == cid) {
                            coord_agents.push((cid, tokens[j].clone()));
                        }
                        break;
                    }
                }
                span_start = k + 1;
            }
        }
        if let Some((last_cid, last_surf)) = coord_agents.pop() {
            roles.agent = Some(last_cid);
            roles.agent_surface = Some(last_surf);
            roles.extra_agents = coord_agents;
        }
    } else {
        for k in (0..verb_idx).rev() {
            let t = tokens[k].as_str();
            if is_role_discourse_or_temporal_skip(t) || is_spatial_goal_or_loc_prep(t) {
                continue;
            }
            if let Some(cid) = cid_at(k) {
                roles.agent = Some(cid);
                roles.agent_surface = Some(tokens[k].clone());
                break;
            }
        }
    }

    // Ditransitive Transfer (`"Fred gave the football to Jeff"`, `qa5`, `qa7`):
    // Extract object (between verb and `"to"`/`"para"`) and recipient (after `"to"`/`"para"`),
    // and SKIP the `Location` loop so `"to Jeff"` is never parsed as a location.
    if action_role == EpisodeActionRole::Transfer {
        if let Some(to_rel) = tokens[verb_idx + 1..]
            .iter()
            .position(|t| matches!(t.as_str(), "to" | "para"))
        {
            let to_idx = verb_idx + 1 + to_rel;
            let (obj_surf, obj_cid) = clean_np_surface(&tokens[verb_idx + 1..to_idx]);
            // Take the immediate recipient head noun after `"to"`/`"para"` (skipping articles),
            // avoiding any trailing discourse cues appended after sentence punctuation (e.g. `"passed"` -> `"success"`).
            let mut rec_idx = to_idx + 1;
            while rec_idx < tokens.len()
                && matches!(
                    tokens[rec_idx].as_str(),
                    "the" | "a" | "an" | "o" | "os" | "as" | "um" | "uma"
                )
            {
                rec_idx += 1;
            }
            if !obj_surf.is_empty() {
                roles.object = obj_cid.or_else(|| {
                    (verb_idx + 1..to_idx).rev().find_map(cid_at)
                });
                roles.object_surface = Some(obj_surf);
            }
            if rec_idx < tokens.len() && !is_role_discourse_or_temporal_skip(&tokens[rec_idx]) {
                roles.recipient = cid_at(rec_idx);
                roles.recipient_surface = Some(tokens[rec_idx].clone());
            }
        }
        return roles;
    }

    // Location: head noun after spatial goal/locative preposition following `verb_idx`.
    for p_idx in (verb_idx + 1)..tokens.len() {
        if !is_spatial_goal_or_loc_prep(&tokens[p_idx]) {
            continue;
        }
        let mut head_idx: Option<usize> = None;
        for k in (p_idx + 1)..tokens.len() {
            let t = tokens[k].as_str();
            if matches!(
                t,
                "the" | "a" | "an" | "my" | "his" | "her" | "their" | "our" | "o" | "os" | "as" | "um" | "uma"
            ) {
                continue;
            }
            if is_role_discourse_or_temporal_skip(t) || is_spatial_goal_or_loc_prep(t) {
                break;
            }
            head_idx = Some(k);
            // Stop at the first head noun after optional single-word modifiers, or take the last
            // noun before trailing temporal/adverbial phrases.
            if k + 1 < tokens.len()
                && (is_role_discourse_or_temporal_skip(&tokens[k + 1])
                    || is_spatial_goal_or_loc_prep(&tokens[k + 1]))
            {
                break;
            }
        }
        if let Some(l_idx) = head_idx {
            if let Some(cid) = cid_at(l_idx) {
                roles.location = Some(cid);
                roles.location_surface = Some(tokens[l_idx].clone());
                break;
            }
        }
    }

    // Object: direct-object head noun after `Acquire` / `Release` verb.
    if matches!(
        action_role,
        EpisodeActionRole::Acquire | EpisodeActionRole::Release
    ) {
        let mut head_idx: Option<usize> = None;
        for k in (verb_idx + 1)..tokens.len() {
            let t = tokens[k].as_str();
            if matches!(
                t,
                "up" | "down"
                    | "out"
                    | "off"
                    | "away"
                    | "back"
                    | "the"
                    | "a"
                    | "an"
                    | "his"
                    | "her"
                    | "their"
                    | "my"
                    | "o"
                    | "os"
                    | "as"
                    | "um"
                    | "uma"
            ) {
                continue;
            }
            if is_role_discourse_or_temporal_skip(t) || is_spatial_goal_or_loc_prep(t) {
                break;
            }
            head_idx = Some(k);
            if k + 1 < tokens.len()
                && (is_role_discourse_or_temporal_skip(&tokens[k + 1])
                    || is_spatial_goal_or_loc_prep(&tokens[k + 1]))
            {
                break;
            }
        }
        if let Some(o_idx) = head_idx {
            if let Some(cid) = cid_at(o_idx) {
                roles.object = Some(cid);
                roles.object_surface = Some(tokens[o_idx].clone());
            }
        }
    }

    roles
}

#[cfg(test)]
mod m29a_wsd_tests {
    use super::*;
    use neuroaxis_core::deterministic_unit_vec;

    #[test]
    fn live_pass1c_disambiguates_river_bank_vs_money_bank_via_gloss() {
        let mut mem = AssociativeMemory::new(64);
        let en = LanguageTag::en();

        let seed = |m: &mut AssociativeMemory, w: &str, cat: SemanticCategory, pos: PartOfSpeech, def: &str, s: u64| -> ConceptId {
            let cid = m
                .insert_concept_with_synset(
                    cat,
                    pos,
                    Some(def.to_string()),
                    Some(format!("n:{s:08}")),
                    deterministic_unit_vec(s, 64),
                    None,
                    0,
                )
                .expect("insert");
            m.bind_lexeme_hebbian(w, en.clone(), cid, 0.94);
            m.set_canonical_label(cid, en.clone(), w);
            cid
        };

        let _the = seed(&mut mem, "the", SemanticCategory::Abstract, PartOfSpeech::Determiner, "definite article", 9001);
        let _walk = seed(&mut mem, "walked", SemanticCategory::Action, PartOfSpeech::MotionVerb, "move along on foot", 9002);
        let _along = seed(&mut mem, "along", SemanticCategory::SpatialRelation, PartOfSpeech::SpatialPreposition, "following the length", 9003);
        let _river = seed(&mut mem, "river", SemanticCategory::Location, PartOfSpeech::Noun, "large natural stream of water", 9004);
        let _deposit = seed(&mut mem, "deposited", SemanticCategory::Action, PartOfSpeech::Verb, "put money into a financial account", 9005);
        let _money = seed(&mut mem, "money", SemanticCategory::Abstract, PartOfSpeech::Noun, "currency funds cash", 9006);
        let _at = seed(&mut mem, "at", SemanticCategory::SpatialRelation, PartOfSpeech::Preposition, "in location", 9007);

        let shared = deterministic_unit_vec(9010, 64);
        let bank_river = mem
            .insert_concept_with_synset(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("sloping land beside a river stream or body of water".to_string()),
                Some("n:09213565".to_string()),
                shared.clone(),
                None,
                0,
            )
            .expect("bank river");
        let bank_finance = mem
            .insert_concept_with_synset(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("financial institution that accepts money deposits and loans currency".to_string()),
                Some("n:08420278".to_string()),
                shared,
                None,
                0,
            )
            .expect("bank finance");
        mem.bind_lexeme_hebbian("bank", en.clone(), bank_river, 0.94);
        mem.bind_lexeme_hebbian("bank", en.clone(), bank_finance, 0.80);

        let ctx = vec![0.0f32; 64];
        let a1 = SyntacticRelationalSpecialist::analyze(
            &mut mem,
            &en,
            "walked along the river bank",
            &ctx,
            None,
            1,
        )
        .expect("analyze river bank");
        let a2 = SyntacticRelationalSpecialist::analyze(
            &mut mem,
            &en,
            "deposited money at the bank",
            &ctx,
            None,
            2,
        )
        .expect("analyze money bank");

        assert!(
            a1.active_concepts.iter().any(|&(c, _)| c == bank_river),
            "expected river-bank sense in active_concepts: {:?}",
            a1.active_concepts
        );
        assert!(
            a2.active_concepts.iter().any(|&(c, _)| c == bank_finance),
            "expected finance-bank sense in active_concepts: {:?}",
            a2.active_concepts
        );
    }

    #[test]
    fn extract_episode_roles_handles_non_location_places_mis_tagged_names_and_left_release() {
        let mut mem = AssociativeMemory::new(32);
        let en = LanguageTag::en();

        let seed = |m: &mut AssociativeMemory, w: &str, cat: SemanticCategory, pos: PartOfSpeech, s: u64| -> ConceptId {
            let cid = m
                .insert_concept_with_synset(
                    cat,
                    pos,
                    Some(format!("{w} def")),
                    Some(format!("n:{s:08}")),
                    deterministic_unit_vec(s, 32),
                    None,
                    0,
                )
                .expect("insert");
            m.bind_lexeme_hebbian(w, en.clone(), cid, 0.94);
            cid
        };

        let _the = seed(&mut mem, "the", SemanticCategory::Abstract, PartOfSpeech::Determiner, 9101);
        let _to = seed(&mut mem, "to", SemanticCategory::SpatialRelation, PartOfSpeech::SpatialPreposition, 9102);
        let _went = seed(&mut mem, "went", SemanticCategory::Action, PartOfSpeech::MotionVerb, 9103);
        let _this = seed(&mut mem, "this", SemanticCategory::Abstract, PartOfSpeech::Determiner, 9104);
        // Simulate real-world noisy WordNet / pre-fix live-session categories:
        let mary = seed(&mut mem, "mary", SemanticCategory::Action, PartOfSpeech::Verb, 9105);
        let john = seed(&mut mem, "john", SemanticCategory::Location, PartOfSpeech::Noun, 9106);
        let office = seed(&mut mem, "office", SemanticCategory::PhysicalObject, PartOfSpeech::Noun, 9107);
        let cinema = seed(&mut mem, "cinema", SemanticCategory::Abstract, PartOfSpeech::Noun, 9108);
        mem.set_canonical_label(cinema, en.clone(), "film");
        let _left_loc = seed(&mut mem, "left", SemanticCategory::Location, PartOfSpeech::Noun, 9109);
        let football = seed(&mut mem, "football", SemanticCategory::PhysicalObject, PartOfSpeech::Noun, 9110);
        let _evening_verb = seed(&mut mem, "evening", SemanticCategory::Action, PartOfSpeech::Verb, 9111);

        let ctx = vec![0.0f32; 32];
        let a1 = SyntacticRelationalSpecialist::analyze(
            &mut mem,
            &en,
            "This evening Mary went to the cinema",
            &ctx,
            None,
            1,
        )
        .expect("analyze move");
        assert_eq!(a1.episode_roles.action_role, EpisodeActionRole::Move);
        assert_eq!(a1.episode_roles.agent, Some(mary));
        assert_eq!(a1.episode_roles.agent_surface.as_deref(), Some("mary"));
        assert_eq!(a1.episode_roles.location, Some(cinema));
        assert_eq!(a1.episode_roles.location_surface.as_deref(), Some("cinema"));
        assert_eq!(a1.episode_roles.temporal_rank, Some(4));

        let a2 = SyntacticRelationalSpecialist::analyze(
            &mut mem,
            &en,
            "John left the football",
            &ctx,
            None,
            2,
        )
        .expect("analyze release");
        assert_eq!(a2.episode_roles.action_role, EpisodeActionRole::Release);
        assert_eq!(a2.episode_roles.agent, Some(john));
        assert_eq!(a2.episode_roles.object, Some(football));
        assert_eq!(a2.episode_roles.location, None, "'left' must not be parsed as Location");
        let _ = office;
    }
}
