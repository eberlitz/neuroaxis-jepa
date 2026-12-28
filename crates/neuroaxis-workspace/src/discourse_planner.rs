//! Milestone 103 (`DIALOGUE-7`): Preverbal Multi-Proposition Discourse Planner.
//!
//! Selects `2`–`3` non-redundant, grounded propositions per turn from `AssociativeMemory`
//! and the active global workspace (`[Definition, DistinguishingProperty, RelationDetail]`),
//! ranked by `HumanDirect` provenance, relation weight, workspace relevance, active-topic
//! similarity, and novelty against the user prompt / previous system claim.

use std::collections::HashSet;

use neuroaxis_core::{
    AffectSnapshot, AffectToneHint, ConceptId, ConceptUnfoldDefinition, ConceptUnfoldResolver,
    DEFAULT_UNFOLD_MAX_DEPTH, LanguageTag, PartOfSpeech, RelationalDerivation, RelationalMotif,
    SemanticRelationKind, THOUGHT_IR_SCHEMA_VERSION, ThoughtIR, ThoughtNode, ThoughtSpeechAct,
    ThoughtState, cosine_similarity, is_raw_unnamed_id_surface, l2_norm, unfold_for_listener,
};
use neuroaxis_memory::{AssociativeMemory, RelationSource};

use crate::construction_bank::ClauseRole;
use crate::discourse::DialogueAct;
use crate::engine::CognitiveEngine;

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
    toks.iter().all(|t| {
        matches!(
            *t,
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
                | "o" | "os" | "as" | "um" | "uma" | "uns" | "umas" | "de" | "da"
                | "dos" | "das" | "em" | "na" | "nos" | "nas" | "por" | "para"
                | "com" | "sem" | "e" | "ou" | "mas" | "não" | "nao"
                | "quem" | "que" | "qual" | "quais" | "onde" | "quando" | "como" | "porque"
                | "oque" | "pode" | "poderia" | "deve" | "sou" | "é" | "são" | "sao"
                | "foi" | "era" | "ser" | "estar" | "está" | "esta" | "nesta" | "neste"
                | "eu" | "tu" | "você" | "voce" | "ele" | "ela" | "eles" | "elas"
                | "isso" | "isto" | "aquilo" | "meu" | "minha" | "seu" | "sua"
                | "el" | "la" | "los" | "las" | "un" | "una" | "unos" | "unas" | "del"
                | "en" | "con" | "sin" | "y" | "pero" | "quien" | "quién" | "qué" | "cual"
                | "cuál" | "dónde" | "donde" | "cuando" | "cuándo" | "puede" | "debe"
                | "es" | "son" | "soy" | "yo" | "tú" | "él" | "ella" | "eso" | "esto"
                | "der" | "die" | "ein" | "eine" | "einen" | "einem" | "einer"
                | "von" | "mit" | "für" | "fur" | "und" | "oder" | "aber" | "nicht"
                | "wer" | "wie" | "wo" | "wann" | "warum" | "welche" | "welcher"
                | "kann" | "könnte" | "soll" | "muss" | "ist" | "sind" | "bin" | "war"
                | "ich" | "du" | "er" | "sie" | "wir" | "ihr" | "bitte"
        )
    })
}

fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let n = l2_norm(v);
    if n <= 1e-6 {
        v.to_vec()
    } else {
        v.iter().map(|&x| x / n).collect()
    }
}

/// A single grounded proposition planned for one `B=16` `TextVocoder` clause block.
#[derive(Debug, Clone)]
pub struct PlannedProposition {
    pub role: ClauseRole,
    pub relation: Option<SemanticRelationKind>,
    pub subject_id: ConceptId,
    pub subject_span: String,
    pub object_id: Option<ConceptId>,
    pub object_span: Option<String>,
    pub relevance_score: f32,
    pub novelty_score: f32,
    pub copy_spans: Vec<String>,
    pub copy_keys: Vec<Vec<f32>>,
}

/// Complete multi-proposition preverbal discourse plan for a turn.
#[derive(Debug, Clone)]
pub struct PreverbalDiscoursePlan {
    pub propositions: Vec<PlannedProposition>,
    pub primary_subject: Option<ConceptId>,
    pub act: DialogueAct,
    pub lang: String,
}

#[derive(Debug, Clone)]
struct CandidateRelation {
    relation: SemanticRelationKind,
    target_id: ConceptId,
    target_span: String,
    is_human_direct: bool,
    weight: f32,
    relevance: f32,
    novelty: f32,
    total_score: f32,
}

fn clause_role_for_relation(rel: SemanticRelationKind) -> ClauseRole {
    match rel {
        SemanticRelationKind::Hypernym => ClauseRole::Definition,
        SemanticRelationKind::HasProperty
        | SemanticRelationKind::Similar
        | SemanticRelationKind::Antonym => ClauseRole::DistinguishingProperty,
        _ => ClauseRole::RelationDetail,
    }
}

/// Plans up to `max_clauses` (`2`–`3`) grounded, non-redundant propositions for `thought`.
///
/// Returns `propositions.len() <= 1` when:
/// - `max_clauses <= 1`,
/// - the dialogue act is not `Query`, `FollowUp`, or `Assert` (preserving exact `M97`/`M101`/`M102`
///   behavior for clarifications, repairs, teaching, and acknowledgements), or
/// - fewer than `2` distinct grounded facts exist for the primary subject.
pub fn plan_preverbal_propositions(
    engine: &CognitiveEngine,
    thought: &ThoughtState,
    act: DialogueAct,
    raw_user_text: &str,
    max_clauses: usize,
) -> PreverbalDiscoursePlan {
    let lang = thought.preferred_lang.clone();
    let empty_plan = PreverbalDiscoursePlan {
        propositions: Vec::new(),
        primary_subject: None,
        act,
        lang: lang.as_str().to_string(),
    };
    if max_clauses <= 1
        || !matches!(
            act,
            DialogueAct::Query | DialogueAct::FollowUp | DialogueAct::Assert
        )
    {
        return empty_plan;
    }

    let mem = engine.memory();
    let ws_summary = engine.workspace_summary();
    let topic_vec = engine.discourse_memory().active_topic_vec();
    let dim = mem.dim().max(1);
    let speaker_id = engine.discourse_memory().current_speaker().map(|(c, _)| *c);
    let self_id = engine.discourse_memory().self_agent().map(|(c, _)| *c);

    let has_human_direct_relation = |canon: ConceptId| -> bool {
        mem.all_relations_for(canon)
            .iter()
            .any(|r| r.is_confirmed() && r.source == RelationSource::HumanDirect)
    };
    let is_content_pos = |canon: ConceptId| -> bool {
        if speaker_id == Some(canon) || self_id == Some(canon) {
            return true;
        }
        !matches!(
            mem.concept(canon).map(|c| c.canonical_pos),
            Some(
                PartOfSpeech::Pronoun
                    | PartOfSpeech::Determiner
                    | PartOfSpeech::Preposition
                    | PartOfSpeech::SpatialPreposition
                    | PartOfSpeech::Conjunction
            )
        )
    };

    // Select primary subject using the same content + HumanDirect + topic ranking as `vocoder_pipeline`.
    let mut ranked_subjects: Vec<(bool, bool, f32, f32, ConceptId, String)> = Vec::new();
    let mut seen_subjects: HashSet<ConceptId> = HashSet::new();
    for (cid, _, _) in thought.telemetry.active_concepts.iter().take(6) {
        let canon = mem.canonical_id(*cid);
        if !seen_subjects.insert(canon) {
            continue;
        }
        let Some(lbl) = mem.preferred_label(canon, &lang) else {
            continue;
        };
        let clean = lbl.replace('_', " ").trim().to_string();
        if clean.is_empty() || is_closed_class_or_modal_span(&clean) {
            continue;
        }
        let is_content = is_content_pos(canon);
        let is_hd = has_human_direct_relation(canon);
        let topic_sim = if !topic_vec.is_empty() {
            mem.sense_neighborhood_similarity(canon, topic_vec)
        } else {
            0.0
        };
        ranked_subjects.push((is_content, is_hd, 1.0, topic_sim, canon, clean));
    }
    if ranked_subjects.is_empty() {
        if let Some((last_topic, _)) = engine.discourse_memory().last_topic() {
            let canon = mem.canonical_id(*last_topic);
            if let Some(lbl) = mem.preferred_label(canon, &lang) {
                let clean = lbl.replace('_', " ").trim().to_string();
                if !clean.is_empty() && !is_closed_class_or_modal_span(&clean) {
                    ranked_subjects.push((true, has_human_direct_relation(canon), 1.0, 0.0, canon, clean));
                }
            }
        }
    }
    ranked_subjects.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| (b.2 + 0.35 * b.3).total_cmp(&(a.2 + 0.35 * a.3)))
    });

    let Some((_, _, _, _, subject_id, subject_span)) = ranked_subjects.into_iter().next() else {
        return empty_plan;
    };

    let user_lc = raw_user_text.to_lowercase();
    let prev_claim_lc = engine
        .discourse_memory()
        .recent_turns()
        .back()
        .and_then(|t| t.last_system_claim)
        .and_then(|(_, _, obj)| mem.preferred_label(mem.canonical_id(obj), &lang))
        .unwrap_or("")
        .to_lowercase();

    // Gather all confirmed, non-closed-class, non-self relation candidates.
    let subj_lc = subject_span.to_lowercase();
    let mut best_by_target: Vec<CandidateRelation> = Vec::new();
    let mut seen_target_ids: HashSet<ConceptId> = HashSet::new();
    let mut seen_target_spans: HashSet<String> = HashSet::new();
    seen_target_ids.insert(subject_id);
    seen_target_spans.insert(subj_lc);

    let mut raw_candidates: Vec<CandidateRelation> = Vec::new();
    for rel in mem.all_relations_for(subject_id) {
        if !rel.is_confirmed() || rel.weight <= 0.2 {
            continue;
        }
        let tgt_id = mem.canonical_id(rel.target);
        if tgt_id == subject_id {
            continue;
        }
        let (Some(tgt_lbl), Some(tgt_emb)) = (
            mem.preferred_label(tgt_id, &lang),
            mem.concept_embedding(tgt_id),
        ) else {
            continue;
        };
        let clean = tgt_lbl.replace('_', " ").trim().to_string();
        if clean.is_empty() || is_closed_class_or_modal_span(&clean) {
            continue;
        }
        let clean_lc = clean.to_lowercase();
        let is_hd = rel.source == RelationSource::HumanDirect;
        let ws_sim = if ws_summary.len() == tgt_emb.len() && l2_norm(ws_summary) > 1e-6 {
            cosine_similarity(tgt_emb, ws_summary).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let topic_sim = if !topic_vec.is_empty() {
            mem.sense_neighborhood_similarity(tgt_id, topic_vec)
        } else {
            0.0
        };
        let relevance = (ws_sim + 0.5 * topic_sim).clamp(-1.0, 1.5);
        let mut novelty = 1.0f32;
        if user_lc.contains(&clean_lc) {
            novelty -= 0.45;
        }
        if !prev_claim_lc.is_empty() && prev_claim_lc.contains(&clean_lc) {
            novelty -= 0.30;
        }
        novelty = novelty.clamp(0.1, 1.0);
        let hd_bonus = if is_hd { 1.0 } else { 0.0 };
        let total_score = hd_bonus + rel.weight + 0.35 * relevance + 0.30 * novelty;
        raw_candidates.push(CandidateRelation {
            relation: rel.relation,
            target_id: tgt_id,
            target_span: clean,
            is_human_direct: is_hd,
            weight: rel.weight,
            relevance,
            novelty,
            total_score,
        });
    }

    raw_candidates.sort_by(|a, b| {
        b.is_human_direct
            .cmp(&a.is_human_direct)
            .then_with(|| b.total_score.total_cmp(&a.total_score))
    });
    for cand in raw_candidates {
        let lc = cand.target_span.to_lowercase();
        if seen_target_ids.contains(&cand.target_id) || seen_target_spans.contains(&lc) {
            continue;
        }
        seen_target_ids.insert(cand.target_id);
        seen_target_spans.insert(lc);
        best_by_target.push(cand);
    }

    if best_by_target.len() < 2 {
        return PreverbalDiscoursePlan {
            propositions: Vec::new(),
            primary_subject: Some(subject_id),
            act,
            lang: lang.as_str().to_string(),
        };
    }

    // Select ordered clauses:
    // 1. Definition: top Hypernym (or top overall relation if none).
    // 2. DistinguishingProperty / RelationDetail: highest-ranked distinct target preferring a new relation kind.
    // 3. Optional 3rd clause (if max_clauses >= 3): highest-ranked remaining distinct target requiring HD or weight >= 0.45.
    let mut chosen: Vec<(ClauseRole, CandidateRelation)> = Vec::with_capacity(max_clauses.min(3));
    let mut used_indices: HashSet<usize> = HashSet::new();
    let mut used_rels: HashSet<SemanticRelationKind> = HashSet::new();

    let first_idx = best_by_target
        .iter()
        .position(|c| c.relation == SemanticRelationKind::Hypernym)
        .unwrap_or(0);
    let first = best_by_target[first_idx].clone();
    used_indices.insert(first_idx);
    used_rels.insert(first.relation);
    chosen.push((ClauseRole::Definition, first));

    let cap = max_clauses.min(3);
    while chosen.len() < cap {
        let next_idx = best_by_target
            .iter()
            .enumerate()
            .filter(|(i, c)| {
                !used_indices.contains(i)
                    && (chosen.len() < 2 || c.is_human_direct || c.weight >= 0.45)
            })
            .max_by(|(_, a), (_, b)| {
                let a_new_rel = !used_rels.contains(&a.relation);
                let b_new_rel = !used_rels.contains(&b.relation);
                let a_pref_prop = chosen.len() == 1
                    && clause_role_for_relation(a.relation) == ClauseRole::DistinguishingProperty;
                let b_pref_prop = chosen.len() == 1
                    && clause_role_for_relation(b.relation) == ClauseRole::DistinguishingProperty;
                a_new_rel
                    .cmp(&b_new_rel)
                    .then_with(|| a_pref_prop.cmp(&b_pref_prop))
                    .then_with(|| a.total_score.total_cmp(&b.total_score))
            })
            .map(|(i, _)| i);
        let Some(idx) = next_idx else {
            break;
        };
        let c = best_by_target[idx].clone();
        used_indices.insert(idx);
        used_rels.insert(c.relation);
        let role = clause_role_for_relation(c.relation);
        let mapped_role = if role == ClauseRole::Definition {
            ClauseRole::RelationDetail
        } else {
            role
        };
        chosen.push((mapped_role, c));
    }

    // Batch-encode unique copy spans via ContextualTextEncoder (falling back to concept embeddings).
    let mut unique_spans: Vec<String> = vec![subject_span.clone()];
    for (_, c) in &chosen {
        if !unique_spans.contains(&c.target_span) {
            unique_spans.push(c.target_span.clone());
        }
    }
    let mut span_vecs: Vec<Vec<f32>> = if let Some(ctx_enc) = engine.contextual_text_encoder() {
        let topic_neighbors = engine.discourse_memory().active_topic_concepts();
        ctx_enc
            .encode_sentences_with_lookup(
                &unique_spans,
                |w| {
                    mem.resolve_lexeme_with_topic(&lang, w, None, topic_vec, topic_neighbors)
                        .first()
                        .and_then(|&(cid, _, _)| mem.concept_embedding(mem.canonical_id(cid)))
                },
                engine.device(),
            )
            .ok()
            .filter(|vs| vs.len() == unique_spans.len())
            .map(|vs| vs.into_iter().map(|v| l2_normalize(&v)).collect())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    if span_vecs.len() != unique_spans.len() {
        span_vecs.clear();
            let subj_emb = mem
                .concept_embedding(subject_id)
                .map(l2_normalize)
                .unwrap_or_else(|| vec![0.0; dim]);
        span_vecs.push(subj_emb);
        for (_, c) in &chosen {
            if span_vecs.len() >= unique_spans.len() {
                break;
            }
            let e = mem
                .concept_embedding(c.target_id)
                .map(l2_normalize)
                .unwrap_or_else(|| vec![0.0; dim]);
            span_vecs.push(e);
        }
    }

    let lookup_vec = |sp: &str| -> Vec<f32> {
        unique_spans
            .iter()
            .position(|u| u == sp)
            .and_then(|idx| span_vecs.get(idx))
            .cloned()
            .unwrap_or_else(|| vec![0.0; dim])
    };
    let subj_key = lookup_vec(&subject_span);

    let propositions = chosen
        .into_iter()
        .map(|(role, c)| {
            let obj_key = lookup_vec(&c.target_span);
            PlannedProposition {
                role,
                relation: Some(c.relation),
                subject_id,
                subject_span: subject_span.clone(),
                object_id: Some(c.target_id),
                object_span: Some(c.target_span.clone()),
                relevance_score: c.relevance,
                novelty_score: c.novelty,
                copy_spans: vec![subject_span.clone(), c.target_span],
                copy_keys: vec![subj_key.clone(), obj_key],
            }
        })
        .collect();

    PreverbalDiscoursePlan {
        propositions,
        primary_subject: Some(subject_id),
        act,
        lang: lang.as_str().to_string(),
    }
}

/// High-level communicative move chosen by the preverbal pragmatic planner (`M108`, `R-264`).
/// Decoupled from surface realization while keeping `WERNICKE_ACTS` frozen in `wernicke_512d.bpk`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommunicativeMove {
    SocialGreeting,
    ExpressAffect,
    ExplainConcept,
    CompareEntities,
    ExplainCause,
    RecallEpisode,
    VerifyPolarity,
    ReconcileBelief,
    CuriosityFollowUp,
    AcknowledgeTeach,
    AskClarification,
    FollowUpElaborate,
}

/// Grammatical/discourse tense for an open-vocabulary [`EventPragmaticFrame`] (`M108`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventTense {
    Past,
    Present,
    Future,
    Timeless,
}

/// Recursive nested proposition link allowing `EventPragmaticFrame` to express
/// Theory-of-Mind beliefs (`belief(agent, prop)`) and causal chains (`causes(prop_a, prop_b)`)
/// beyond the closed 10-verb `EpisodeActionRole` bottleneck (`M108`, `adcfbde`).
#[derive(Debug, Clone)]
pub enum NestedProposition {
    Belief {
        agent: Option<ConceptId>,
        agent_label: String,
        proposition: Box<EventPragmaticFrame>,
    },
    CausalLink {
        cause: Box<EventPragmaticFrame>,
        effect: Box<EventPragmaticFrame>,
        posterior_strength: f32,
    },
}

/// Pragmatic stance conveyed alongside an [`EventPragmaticFrame`] (`M108`, `R-264`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PragmaticStance {
    Neutral,
    Warm,
    Affirmative,
    Negative,
    Curious,
    Cautious,
}

/// Structured open-vocabulary event & pragmatic frame passed from the discourse planner to
/// surface realization (`M108`, `R-264`, `adcfbde`).
/// Reads ONLY public `thought.telemetry.affect` (`AffectSnapshot`, Invariant 4).
#[derive(Debug, Clone)]
pub struct EventPragmaticFrame {
    pub move_kind: CommunicativeMove,
    pub lang: String,
    pub stance: PragmaticStance,
    pub certainty: f32,
    pub affect_valence: f32,
    pub affect_arousal: f32,
    /// Open-vocabulary predicate concept (`None` when the move is purely pragmatic/social).
    pub predicate: Option<ConceptId>,
    pub predicate_label: Option<String>,
    pub negated: bool,
    pub tense: EventTense,
    pub event_epoch: Option<u64>,
    pub epistemic_gap_target: Option<ConceptId>,
    pub nested: Option<Box<NestedProposition>>,
    pub primary_subject: Option<String>,
    pub secondary_subject: Option<String>,
    pub causal_source: Option<String>,
    pub causal_target: Option<String>,
    pub polarity: Option<bool>,
    pub shared_features: Vec<String>,
    pub contrasting_features: Vec<String>,
    pub episodic_items: Vec<String>,
    pub grounded_answer: Option<String>,
    pub copy_spans: Vec<String>,
    pub propositions: Vec<PlannedProposition>,
}

impl EventPragmaticFrame {
    pub fn empty(lang: &str) -> Self {
        Self {
            move_kind: CommunicativeMove::ExplainConcept,
            lang: lang.to_string(),
            stance: PragmaticStance::Neutral,
            certainty: 0.5,
            affect_valence: 0.0,
            affect_arousal: 0.0,
            predicate: None,
            predicate_label: None,
            negated: false,
            tense: EventTense::Present,
            event_epoch: None,
            epistemic_gap_target: None,
            nested: None,
            primary_subject: None,
            secondary_subject: None,
            causal_source: None,
            causal_target: None,
            polarity: None,
            shared_features: Vec::new(),
            contrasting_features: Vec::new(),
            episodic_items: Vec::new(),
            grounded_answer: None,
            copy_spans: Vec::new(),
            propositions: Vec::new(),
        }
    }

    pub fn is_specialized_move(&self) -> bool {
        matches!(
            self.move_kind,
            CommunicativeMove::SocialGreeting
                | CommunicativeMove::ExpressAffect
                | CommunicativeMove::CompareEntities
                | CommunicativeMove::ExplainCause
                | CommunicativeMove::RecallEpisode
                | CommunicativeMove::VerifyPolarity
                | CommunicativeMove::ReconcileBelief
                | CommunicativeMove::AcknowledgeTeach
        )
    }
}

/// Plans a structured [`EventPragmaticFrame`] for the current turn (`M108`, `R-264`).
/// Specialized moves (`social_affect`, `compare`, `causal`, `episodic`, `verify_polarity`,
/// `acknowledge_teach`) are populated directly from grounded engine state and `engine.last_qa_result()`;
/// `ExplainConcept` / `FollowUpElaborate` delegate verbatim to [`plan_preverbal_propositions`].
pub fn plan_event_pragmatic_frame(
    engine: &CognitiveEngine,
    thought: &ThoughtState,
    act: DialogueAct,
    raw_user_text: &str,
    max_clauses: usize,
) -> EventPragmaticFrame {
    let lang = thought.preferred_lang.clone();
    let lang_str = lang.as_str().to_string();
    // Invariant 4: read ONLY public `AffectSnapshot` telemetry.
    let aff = &thought.telemetry.affect;
    let affect_valence = aff.valence;
    let affect_arousal = (aff.pain.max(aff.joy).max(aff.boredom)).clamp(0.0, 1.0);
    let certainty = (1.0 - thought.telemetry.epistemic_dispersion).clamp(0.0, 1.0);
    let mem = engine.memory();

    let base_frame = |move_kind: CommunicativeMove, stance: PragmaticStance| EventPragmaticFrame {
        move_kind,
        lang: lang_str.clone(),
        stance,
        certainty,
        affect_valence,
        affect_arousal,
        predicate: None,
        predicate_label: None,
        negated: false,
        tense: EventTense::Present,
        event_epoch: Some(thought.epoch),
        epistemic_gap_target: None,
        nested: None,
        primary_subject: None,
        secondary_subject: None,
        causal_source: None,
        causal_target: None,
        polarity: None,
        shared_features: Vec::new(),
        contrasting_features: Vec::new(),
        episodic_items: Vec::new(),
        grounded_answer: None,
        copy_spans: Vec::new(),
        propositions: Vec::new(),
    };

    // 1. Social greeting / wellbeing check-in via declarative GrammarRuleStore or Wernicke act
    //    (zero hardcoded 4-language phrase lists, M124-7 / Invariant 1).
    let is_social = engine.grammar_rules().is_social_or_greeting(&lang, raw_user_text)
        || (act == DialogueAct::Acknowledge
            && engine.last_qa_result().is_none()
            && raw_user_text.split_whitespace().count() <= 12
            && thought.telemetry.active_concepts.is_empty());
    if is_social {
        let is_wellbeing = engine.grammar_rules().is_wellbeing_query(&lang, raw_user_text)
            || (raw_user_text.contains('?') && act == DialogueAct::Acknowledge);
        let mv = if is_wellbeing {
            CommunicativeMove::ExpressAffect
        } else {
            CommunicativeMove::SocialGreeting
        };
        return base_frame(mv, PragmaticStance::Warm);
    }

    // 2. Uncertainty-gated clarification action takes precedence when emitted.
    if let Some(q) = thought.telemetry.actions.iter().find_map(|a| match a {
        neuroaxis_core::CognitiveAction::AskQuestion { question, .. }
            if !question.trim().is_empty() =>
        {
            Some(question.trim().to_string())
        }
        _ => None,
    }) {
        let mut f = base_frame(CommunicativeMove::AskClarification, PragmaticStance::Curious);
        f.grounded_answer = Some(q);
        return f;
    }

    // 3. Specialized grounded QA results exposed by `CognitiveEngine::last_qa_result()`.
    if let Some(qa) = engine.last_qa_result() {
        match &qa.kind {
            crate::qa::MemoryQueryKind::ConnectConcepts {
                a_surface,
                a,
                b_surface,
                b,
            } if qa.grounded => {
                let mut f = base_frame(CommunicativeMove::CompareEntities, PragmaticStance::Neutral);
                let a_lbl = a
                    .map(|c| mem.label_for(mem.canonical_id(c), &lang).replace('_', " "))
                    .unwrap_or_else(|| a_surface.clone());
                let b_lbl = b
                    .map(|c| mem.label_for(mem.canonical_id(c), &lang).replace('_', " "))
                    .unwrap_or_else(|| b_surface.clone());
                if let (Some(raw_a), Some(raw_b)) = (a, b) {
                    let ca = mem.canonical_id(*raw_a);
                    let cb = mem.canonical_id(*raw_b);
                    let collect_rels = |cid: neuroaxis_core::ConceptId| -> Vec<(
                        neuroaxis_core::SemanticRelationKind,
                        neuroaxis_core::ConceptId,
                        String,
                    )> {
                        let mut out = Vec::new();
                        for r in mem.all_relations_for(cid) {
                            if !r.is_confirmed() || mem.canonical_id(r.subject) != cid {
                                continue;
                            }
                            if !matches!(
                                r.relation,
                                neuroaxis_core::SemanticRelationKind::Hypernym
                                    | neuroaxis_core::SemanticRelationKind::HasProperty
                                    | neuroaxis_core::SemanticRelationKind::LocatedIn
                                    | neuroaxis_core::SemanticRelationKind::UsedFor
                                    | neuroaxis_core::SemanticRelationKind::PartOf
                            ) {
                                continue;
                            }
                            let tid = mem.canonical_id(r.target);
                            if tid == cid {
                                continue;
                            }
                            let lbl = mem.label_for(tid, &lang).replace('_', " ").trim().to_string();
                            if !lbl.is_empty() && !out.iter().any(|(_, id, _)| *id == tid) {
                                out.push((r.relation, tid, lbl));
                            }
                        }
                        out
                    };
                    let rels_a = collect_rels(ca);
                    let rels_b = collect_rels(cb);
                    for (rel_a, tid_a, lbl_a) in &rels_a {
                        if rels_b
                            .iter()
                            .any(|(rel_b, tid_b, _)| tid_b == tid_a && rel_b == rel_a)
                        {
                            if f.shared_features.len() < 3
                                && !f
                                    .shared_features
                                    .iter()
                                    .any(|e| e.eq_ignore_ascii_case(lbl_a))
                            {
                                f.shared_features.push(lbl_a.clone());
                            }
                        } else if f.contrasting_features.len() < 2 {
                            f.contrasting_features.push(format!("{a_lbl}: {lbl_a}"));
                        }
                    }
                    let mut only_b_added = 0usize;
                    for (rel_b, tid_b, lbl_b) in &rels_b {
                        if !rels_a
                            .iter()
                            .any(|(rel_a, tid_a, _)| tid_a == tid_b && rel_a == rel_b)
                            && only_b_added < 2
                        {
                            f.contrasting_features.push(format!("{b_lbl}: {lbl_b}"));
                            only_b_added += 1;
                        }
                    }
                }
                f.primary_subject = Some(a_lbl.clone());
                f.secondary_subject = Some(b_lbl.clone());
                f.copy_spans = vec![a_lbl, b_lbl];
                f.grounded_answer = Some(qa.answer.clone());
                return f;
            }
            crate::qa::MemoryQueryKind::WhyCauses { surface, target } if qa.grounded => {
                let mut f = base_frame(CommunicativeMove::ExplainCause, PragmaticStance::Neutral);
                f.predicate_label = Some("causes".to_string());
                f.tense = EventTense::Timeless;
                let tgt_lbl = target
                    .map(|c| mem.label_for(mem.canonical_id(c), &lang).replace('_', " "))
                    .unwrap_or_else(|| surface.clone());
                let src_cid = qa
                    .active_concepts
                    .iter()
                    .find(|(c, _)| target.map(|t| mem.canonical_id(*c) != mem.canonical_id(t)).unwrap_or(true))
                    .map(|(c, _)| mem.canonical_id(*c));
                let src_lbl = src_cid
                    .map(|c| mem.label_for(c, &lang).replace('_', " "));
                // Multi-hop `CausalPosterior` strength proxy from `scientist.rs`.
                let posterior = neuroaxis_core::scientist::CausalPosterior {
                    probs: [
                        certainty.clamp(0.1, 0.95),
                        ((1.0 - certainty) * 0.5).clamp(0.0, 0.5),
                        ((1.0 - certainty) * 0.25).clamp(0.0, 0.3),
                        ((1.0 - certainty) * 0.25).clamp(0.0, 0.3),
                    ],
                };
                if let Some(ref sl) = src_lbl {
                    let mut cause_prop = base_frame(CommunicativeMove::ExplainConcept, PragmaticStance::Neutral);
                    cause_prop.primary_subject = Some(sl.clone());
                    let mut effect_prop = base_frame(CommunicativeMove::ExplainConcept, PragmaticStance::Neutral);
                    effect_prop.primary_subject = Some(tgt_lbl.clone());
                    f.nested = Some(Box::new(NestedProposition::CausalLink {
                        cause: Box::new(cause_prop),
                        effect: Box::new(effect_prop),
                        posterior_strength: posterior.probs[0],
                    }));
                }
                f.causal_target = Some(tgt_lbl.clone());
                f.causal_source = src_lbl.clone();
                f.copy_spans = src_lbl
                    .into_iter()
                    .chain(std::iter::once(tgt_lbl))
                    .collect();
                f.grounded_answer = Some(qa.answer.clone());
                return f;
            }
            crate::qa::MemoryQueryKind::RecallEpisodic { .. } if qa.grounded => {
                let mut f = base_frame(CommunicativeMove::RecallEpisode, PragmaticStance::Neutral);
                f.tense = EventTense::Past;
                let mut items: Vec<String> = qa
                    .active_concepts
                    .iter()
                    .take(5)
                    .map(|(c, _)| mem.label_for(mem.canonical_id(*c), &lang).replace('_', " "))
                    .filter(|s| !s.is_empty())
                    .collect();
                // Wire `EpisodicTrace` (`M15`) and compressed `EpisodicChapter` (`M61`).
                if let Some(ep) = mem.episodes().back() {
                    f.event_epoch = Some(ep.origin_epoch);
                } else if let Some(ch) = mem.episodic_chapters().last() {
                    f.event_epoch = Some(ch.end_epoch);
                    for &(cid, _) in ch.key_concepts.iter().take(3) {
                        let lbl = mem.label_for(mem.canonical_id(cid), &lang).replace('_', " ");
                        if !lbl.is_empty() && !items.contains(&lbl) {
                            items.push(lbl);
                        }
                    }
                }
                f.copy_spans = items.clone();
                f.episodic_items = items;
                f.grounded_answer = Some(qa.answer.clone());
                return f;
            }
            crate::qa::MemoryQueryKind::VerifyYesNoRelation {
                subject_surface,
                subject,
                target_surface,
                ..
            } => {
                let pol = qa.polarity;
                let stance = match pol {
                    Some(true) => PragmaticStance::Affirmative,
                    Some(false) => PragmaticStance::Negative,
                    None => PragmaticStance::Cautious,
                };
                let mut f = base_frame(CommunicativeMove::VerifyPolarity, stance);
                f.negated = pol == Some(false);
                f.tense = EventTense::Timeless;
                let subj_lbl = subject
                    .map(|c| mem.label_for(mem.canonical_id(c), &lang).replace('_', " "))
                    .unwrap_or_else(|| subject_surface.clone());
                f.primary_subject = Some(subj_lbl.clone());
                f.secondary_subject = Some(target_surface.clone());
                f.polarity = pol;
                f.copy_spans = vec![subj_lbl, target_surface.clone()];
                f.grounded_answer = Some(qa.answer.clone());
                return f;
            }
            _ => {}
        }
    }

    // 3b. `EpistemicWorldState` belief reconciliation (`tom.rs`: `scoped_beliefs` vs `world_truth`).
    if let Some((speaker_cid, _)) = engine.discourse_memory().current_speaker() {
        let speaker_scope = neuroaxis_core::BeliefScope::Agent(*speaker_cid);
        let speaker_lbl = mem
            .label_for(mem.canonical_id(*speaker_cid), &lang)
            .replace('_', " ");
        let ep = mem.epistemic_state();
        for &(cid, _, _) in thought.telemetry.active_concepts.iter().take(3) {
            let subj = mem.canonical_id(cid);
            for rel in [
                SemanticRelationKind::LocatedIn,
                SemanticRelationKind::Hypernym,
                SemanticRelationKind::HasProperty,
                SemanticRelationKind::Causes,
            ] {
                if let (Some((agent_tgt, agent_op, _)), Some((world_tgt, _, _))) = (
                    ep.query_belief(speaker_scope, subj, rel, thought.epoch, 200.0),
                    ep.query_world_truth(subj, rel, thought.epoch, 200.0),
                ) {
                    if agent_op.belief >= 0.45
                        && mem.canonical_id(agent_tgt) != mem.canonical_id(world_tgt)
                    {
                        let s_lbl = mem.label_for(subj, &lang).replace('_', " ");
                        let a_lbl = mem
                            .label_for(mem.canonical_id(agent_tgt), &lang)
                            .replace('_', " ");
                        let w_lbl = mem
                            .label_for(mem.canonical_id(world_tgt), &lang)
                            .replace('_', " ");
                        let mut believed_prop =
                            base_frame(CommunicativeMove::ExplainConcept, PragmaticStance::Cautious);
                        believed_prop.primary_subject = Some(s_lbl.clone());
                        believed_prop.secondary_subject = Some(a_lbl.clone());
                        believed_prop.predicate_label = Some(rel.label_en().to_string());
                        let mut f =
                            base_frame(CommunicativeMove::ReconcileBelief, PragmaticStance::Cautious);
                        f.primary_subject = Some(s_lbl.clone());
                        f.secondary_subject = Some(w_lbl.clone());
                        f.predicate_label = Some(rel.label_en().to_string());
                        f.copy_spans = vec![s_lbl.clone(), a_lbl.clone(), w_lbl.clone()];
                        f.nested = Some(Box::new(NestedProposition::Belief {
                            agent: Some(*speaker_cid),
                            agent_label: speaker_lbl,
                            proposition: Box::new(believed_prop),
                        }));
                        f.grounded_answer = Some(
                            engine
                                .grammar_rules()
                                .status_phrase(&lang, "reconcile_belief")
                                .map(|tpl| {
                                    tpl.replace("{subj}", &s_lbl)
                                        .replace("{believed}", &a_lbl)
                                        .replace("{truth}", &w_lbl)
                                })
                                .unwrap_or_else(|| format!("{s_lbl}: {a_lbl} -> {w_lbl}.")),
                        );
                        return f;
                    }
                }
            }
        }
    }

    // 4. Declarative teach acknowledgment (never intercepts contrast repairs or queries).
    if !matches!(
        act,
        DialogueAct::Query | DialogueAct::LexicalCorrect | DialogueAct::FactualCorrect
    ) && !engine.grammar_rules().is_followup_elaborate(&lang, raw_user_text)
    {
        if let Some((subj_lbl, tgt_lbl)) = thought.telemetry.actions.iter().find_map(|a| match a {
            neuroaxis_core::CognitiveAction::LearnRelation {
                subject_surface,
                target_surface,
                ..
            } if !subject_surface.trim().is_empty() && !target_surface.trim().is_empty() => {
                Some((subject_surface.trim().to_string(), target_surface.trim().to_string()))
            }
            _ => None,
        }) {
            let mut f = base_frame(CommunicativeMove::AcknowledgeTeach, PragmaticStance::Affirmative);
            f.primary_subject = Some(subj_lbl.clone());
            f.secondary_subject = Some(tgt_lbl.clone());
            f.copy_spans = vec![subj_lbl, tgt_lbl];
            return f;
        }
    }

    // 5. Default: delegate to M103 `plan_preverbal_propositions` untouched, wiring
    //    `GoalKind::EpistemicGap`-style curiosity target when uncertainty is elevated.
    let mv = if act == DialogueAct::FollowUp
        || engine.grammar_rules().is_followup_elaborate(&lang, raw_user_text)
    {
        CommunicativeMove::FollowUpElaborate
    } else {
        CommunicativeMove::ExplainConcept
    };
    let plan = plan_preverbal_propositions(engine, thought, act, raw_user_text, max_clauses);
    let mut f = base_frame(mv, PragmaticStance::Neutral);
    f.primary_subject = plan
        .primary_subject
        .map(|c| mem.label_for(mem.canonical_id(c), &lang).replace('_', " "));
    if certainty < 0.65 {
        f.epistemic_gap_target = plan.primary_subject;
    }
    f.propositions = plan.propositions;
    f
}

// ---------------------------------------------------------------------------
// M125-1: Memory/ToM-backed recursive ThoughtIR unfolding & builders
// ---------------------------------------------------------------------------

/// Read-only resolver binding `neuroaxis-core`'s recursive [`unfold_for_listener`] to
/// `AssociativeMemory`'s lexical tables, `ProceduralSkillLibrary`, confirmed relations,
/// and `M62` Theory-of-Mind (`EpistemicWorldState`).
pub struct MemoryTomUnfoldResolver<'a> {
    pub memory: &'a AssociativeMemory,
}

impl<'a> MemoryTomUnfoldResolver<'a> {
    pub fn new(memory: &'a AssociativeMemory) -> Self {
        Self { memory }
    }

    fn clean_surface_for(&self, cid: ConceptId, lang: &LanguageTag) -> Option<String> {
        let canon = self.memory.canonical_id(cid);
        if self.memory.is_nameless(canon) {
            return None;
        }
        let raw = self.memory.label_for(canon, lang).replace('_', " ");
        let trimmed = raw.trim();
        if trimmed.is_empty() || is_raw_unnamed_id_surface(trimmed) {
            return None;
        }
        Some(trimmed.to_string())
    }

    fn has_compositional_definition(&self, cid: ConceptId, lang: &LanguageTag) -> bool {
        let canon = self.memory.canonical_id(cid);
        if self
            .memory
            .procedural_skills()
            .skill_by_concept_id(canon)
            .is_some()
        {
            return true;
        }
        if let Some(surface) = self.clean_surface_for(canon, lang) {
            let norm = surface.to_ascii_lowercase();
            if self
                .memory
                .procedural_skills()
                .skills
                .iter()
                .any(|s| s.name.eq_ignore_ascii_case(&norm))
            {
                return true;
            }
        }
        if self
            .memory
            .relational_abstraction_by_concept_id(canon)
            .is_some()
        {
            return true;
        }
        self.memory.all_relations_for(canon).iter().any(|r| {
            r.is_confirmed()
                && self.memory.canonical_id(r.subject) == canon
                && self.memory.canonical_id(r.target) != canon
                && matches!(
                    r.relation,
                    SemanticRelationKind::DependsOn | SemanticRelationKind::Holonym
                )
        })
    }
}

impl ConceptUnfoldResolver for MemoryTomUnfoldResolver<'_> {
    fn listener_known_surface(
        &self,
        concept: ConceptId,
        lang: &LanguageTag,
        listener: Option<ConceptId>,
    ) -> Option<String> {
        let canon = self.memory.canonical_id(concept);
        let surface = self.clean_surface_for(canon, lang)?;
        if let Some(listener_cid) = listener {
            let listener_canon = self.memory.canonical_id(listener_cid);
            match self
                .memory
                .epistemic_state()
                .agent_knows_concept(listener_canon, canon)
            {
                Some(false) => return None,
                Some(true) => return Some(surface),
                None => {
                    if self.has_compositional_definition(canon, lang) {
                        return None;
                    }
                    return Some(surface);
                }
            }
        }
        Some(surface)
    }

    fn concept_definition(
        &self,
        concept: ConceptId,
        lang: &LanguageTag,
    ) -> Option<ConceptUnfoldDefinition> {
        let canon = self.memory.canonical_id(concept);
        let mut component_steps = Vec::new();
        let mut definitional_relations = Vec::new();
        let mut abstraction_level = 0u8;

        // 1. Check procedural skills by direct concept_id first (M125-4), then label fallback.
        let matched_skill = self
            .memory
            .procedural_skills()
            .skill_by_concept_id(canon)
            .or_else(|| {
                let surface = self.clean_surface_for(canon, lang)?;
                self.memory
                    .procedural_skills()
                    .skills
                    .iter()
                    .find(|s| s.name.eq_ignore_ascii_case(&surface))
            });
        if let Some(skill) = matched_skill {
            abstraction_level = skill.abstraction_level.max(1);
            for st in &skill.steps {
                let step_cid = self.memory.canonical_id(st.action_kind);
                if step_cid != canon {
                    component_steps.push(step_cid);
                }
            }
        }

        // 1b. Check invented relational abstractions (M125-6).
        if let Some(rel_abs) = self.memory.relational_abstraction_by_concept_id(canon) {
            abstraction_level = abstraction_level.max(rel_abs.abstraction_level.max(1));
            match &rel_abs.motif {
                RelationalMotif::PropertyBundle { properties } => {
                    for &(rel, target) in properties {
                        let pred_lbl = if lang.as_str().eq_ignore_ascii_case("pt") {
                            rel.label_pt()
                        } else {
                            rel.label_en()
                        };
                        definitional_relations.push((
                            synthetic_relation_concept_id(rel),
                            pred_lbl.to_string(),
                            self.memory.canonical_id(target),
                        ));
                    }
                    return Some(ConceptUnfoldDefinition {
                        abstraction_level,
                        args: Vec::new(),
                        component_steps,
                        definitional_relations,
                        fallback_descriptor: Some("shared property concept".to_string()),
                    });
                }
                RelationalMotif::Chain2Hop { rel1, rel2 } => {
                    let l1 = if lang.as_str().eq_ignore_ascii_case("pt") {
                        rel1.label_pt()
                    } else {
                        rel1.label_en()
                    };
                    let l2 = if lang.as_str().eq_ignore_ascii_case("pt") {
                        rel2.label_pt()
                    } else {
                        rel2.label_en()
                    };
                    return Some(ConceptUnfoldDefinition {
                        abstraction_level,
                        args: Vec::new(),
                        component_steps,
                        definitional_relations,
                        fallback_descriptor: Some(format!("{l1} then {l2}")),
                    });
                }
                RelationalMotif::ComposedChain {
                    first_predicate,
                    second_predicate,
                } => {
                    component_steps.push(self.memory.canonical_id(*first_predicate));
                    component_steps.push(self.memory.canonical_id(*second_predicate));
                    return Some(ConceptUnfoldDefinition {
                        abstraction_level,
                        args: Vec::new(),
                        component_steps,
                        definitional_relations,
                        fallback_descriptor: Some("composed relational concept".to_string()),
                    });
                }
            }
        }

        // 2. Collect confirmed compositional (DependsOn/Holonym) and definitional relations.
        for r in self.memory.all_relations_for(canon) {
            if !r.is_confirmed() || self.memory.canonical_id(r.subject) != canon {
                continue;
            }
            let tgt = self.memory.canonical_id(r.target);
            if tgt == canon {
                continue;
            }
            if matches!(
                r.relation,
                SemanticRelationKind::DependsOn | SemanticRelationKind::Holonym
            ) {
                abstraction_level = abstraction_level.max(1);
                if !component_steps.contains(&tgt) && component_steps.len() < 8 {
                    component_steps.push(tgt);
                }
            } else if matches!(
                r.relation,
                SemanticRelationKind::Hypernym
                    | SemanticRelationKind::HasProperty
                    | SemanticRelationKind::UsedFor
                    | SemanticRelationKind::LocatedIn
                    | SemanticRelationKind::Causes
                    | SemanticRelationKind::PartOf
            ) && definitional_relations.len() < 4
            {
                let pred_lbl = if lang.as_str().eq_ignore_ascii_case("pt") {
                    r.relation.label_pt()
                } else {
                    r.relation.label_en()
                };
                let pred_id = synthetic_relation_concept_id(r.relation);
                definitional_relations.push((pred_id, pred_lbl.to_string(), tgt));
            }
        }

        let fallback_descriptor = self
            .memory
            .concept(canon)
            .and_then(|node| {
                node.origin_modality.as_ref().map(|m| match m.as_str() {
                    "vision" => "visual entity".to_string(),
                    "audio" => "sound event".to_string(),
                    "tactile" => "tactile stimulus".to_string(),
                    "motor" => "motor action".to_string(),
                    _ => "entity".to_string(),
                })
            })
            .or_else(|| {
                let cat = self.memory.category_display_name(canon);
                if !cat.trim().is_empty()
                    && !is_raw_unnamed_id_surface(&cat)
                    && !cat.eq_ignore_ascii_case("unknown")
                {
                    Some(cat.replace('_', " "))
                } else {
                    None
                }
            });

        if component_steps.is_empty()
            && definitional_relations.is_empty()
            && fallback_descriptor.is_none()
        {
            None
        } else {
            Some(ConceptUnfoldDefinition {
                abstraction_level,
                args: Vec::new(),
                component_steps,
                definitional_relations,
                fallback_descriptor,
            })
        }
    }

    fn concept_program(&self, concept: ConceptId) -> Option<&neuroaxis_core::ConceptProgram> {
        self.memory
            .concept_program_by_concept_id(self.memory.canonical_id(concept))
    }
}

fn rel_label_for_lang(rel: SemanticRelationKind, lang: &LanguageTag) -> &'static str {
    if lang.as_str().eq_ignore_ascii_case("pt") {
        rel.label_pt()
    } else {
        rel.label_en()
    }
}

#[allow(clippy::too_many_arguments)]
fn expected_relational_via_len(
    memory: &AssociativeMemory,
    pred_id: ConceptId,
    depth: usize,
    max_depth: usize,
    visiting: &mut HashSet<ConceptId>,
) -> Option<usize> {
    if depth >= max_depth || !visiting.insert(pred_id) {
        return None;
    }
    let res = match memory.relational_abstraction_by_concept_id(pred_id).map(|a| &a.motif) {
        Some(RelationalMotif::Chain2Hop { .. }) => Some(1),
        Some(RelationalMotif::PropertyBundle { .. }) => Some(0),
        Some(RelationalMotif::ComposedChain {
            first_predicate,
            second_predicate,
        }) => {
            let l1 = expected_relational_via_len(memory, *first_predicate, depth + 1, max_depth, visiting)?;
            let l2 = expected_relational_via_len(memory, *second_predicate, depth + 1, max_depth, visiting)?;
            Some(l1 + 1 + l2)
        }
        None => None,
    };
    visiting.remove(&pred_id);
    res
}

#[allow(clippy::too_many_arguments)]
fn expand_relational_derivation_node(
    memory: &AssociativeMemory,
    pred_id: ConceptId,
    subject: ConceptId,
    object: Option<ConceptId>,
    via: &[ConceptId],
    confidence: f32,
    lang: &LanguageTag,
    listener_id: Option<ConceptId>,
    resolver: &MemoryTomUnfoldResolver<'_>,
    depth: usize,
    max_depth: usize,
) -> ThoughtNode {
    if let Some(surface) = resolver.listener_known_surface(pred_id, lang, listener_id) {
        let subj_node =
            neuroaxis_core::unfold_concept_for_listener(subject, lang, listener_id, resolver, 2);
        let obj_node = match object {
            Some(obj) => {
                neuroaxis_core::unfold_concept_for_listener(obj, lang, listener_id, resolver, 2)
            }
            None => ThoughtNode::EpistemicState {
                known: true,
                uncertainty: 0.0,
                gap: Some("category".to_string()),
            },
        };
        return ThoughtNode::Proposition {
            predicate: pred_id,
            predicate_label: surface,
            subject: Box::new(subj_node),
            object: Box::new(obj_node),
            polarity: true,
            confidence,
        };
    }

    let Some(abs) = memory.relational_abstraction_by_concept_id(pred_id) else {
        return neuroaxis_core::unfold_concept_for_listener(
            pred_id,
            lang,
            listener_id,
            resolver,
            max_depth.saturating_sub(depth),
        );
    };

    if depth >= max_depth {
        return ThoughtNode::EpistemicState {
            known: false,
            uncertainty: 0.7,
            gap: Some("relational concept".to_string()),
        };
    }

    let subj_node =
        neuroaxis_core::unfold_concept_for_listener(subject, lang, listener_id, resolver, 2);
    let mut children = Vec::new();
    match &abs.motif {
        RelationalMotif::Chain2Hop { rel1, rel2 } => {
            if let (Some(&mid), Some(obj)) = (via.first(), object) {
                let mid_node = neuroaxis_core::unfold_concept_for_listener(
                    mid,
                    lang,
                    listener_id,
                    resolver,
                    2,
                );
                let obj_node = neuroaxis_core::unfold_concept_for_listener(
                    obj,
                    lang,
                    listener_id,
                    resolver,
                    2,
                );
                children.push(ThoughtNode::Proposition {
                    predicate: synthetic_relation_concept_id(*rel1),
                    predicate_label: rel_label_for_lang(*rel1, lang).to_string(),
                    subject: Box::new(subj_node.clone()),
                    object: Box::new(mid_node.clone()),
                    polarity: true,
                    confidence,
                });
                children.push(ThoughtNode::Proposition {
                    predicate: synthetic_relation_concept_id(*rel2),
                    predicate_label: rel_label_for_lang(*rel2, lang).to_string(),
                    subject: Box::new(mid_node),
                    object: Box::new(obj_node),
                    polarity: true,
                    confidence,
                });
            } else {
                let l1 = rel_label_for_lang(*rel1, lang);
                let l2 = rel_label_for_lang(*rel2, lang);
                children.push(ThoughtNode::EpistemicState {
                    known: true,
                    uncertainty: 0.2,
                    gap: Some(format!("{l1} then {l2}")),
                });
            }
        }
        RelationalMotif::PropertyBundle { properties } => {
            for &(rel, target) in properties {
                let target_node = neuroaxis_core::unfold_concept_for_listener(
                    target,
                    lang,
                    listener_id,
                    resolver,
                    2,
                );
                children.push(ThoughtNode::Proposition {
                    predicate: synthetic_relation_concept_id(rel),
                    predicate_label: rel_label_for_lang(rel, lang).to_string(),
                    subject: Box::new(subj_node.clone()),
                    object: Box::new(target_node),
                    polarity: true,
                    confidence,
                });
            }
        }
        RelationalMotif::ComposedChain {
            first_predicate,
            second_predicate,
        } => {
            let mut visiting = HashSet::new();
            let split = expected_relational_via_len(
                memory,
                *first_predicate,
                depth + 1,
                max_depth,
                &mut visiting,
            );
            if let Some(l1) = split.filter(|&idx| idx < via.len()) {
                let mid = via[l1];
                let first_via = &via[..l1];
                let second_via = &via[l1 + 1..];
                children.push(expand_relational_derivation_node(
                    memory,
                    *first_predicate,
                    subject,
                    Some(mid),
                    first_via,
                    confidence,
                    lang,
                    listener_id,
                    resolver,
                    depth + 1,
                    max_depth,
                ));
                children.push(expand_relational_derivation_node(
                    memory,
                    *second_predicate,
                    mid,
                    object,
                    second_via,
                    confidence,
                    lang,
                    listener_id,
                    resolver,
                    depth + 1,
                    max_depth,
                ));
            } else {
                children.push(neuroaxis_core::unfold_concept_for_listener(
                    *first_predicate,
                    lang,
                    listener_id,
                    resolver,
                    max_depth.saturating_sub(depth + 1),
                ));
                children.push(neuroaxis_core::unfold_concept_for_listener(
                    *second_predicate,
                    lang,
                    listener_id,
                    resolver,
                    max_depth.saturating_sub(depth + 1),
                ));
            }
        }
    }

    ThoughtNode::Unfold {
        id: pred_id,
        level: abs.abstraction_level.max(1),
        args: vec![subj_node],
        children,
    }
}

/// Builds a ToM-unfolded [`ThoughtIR`] from an inferred [`RelationalDerivation`] (`M125-6`).
/// Guarantees zero raw unnamed `#id` leaks before naming and differentiates informed vs.
/// uninformed listeners via `EpistemicWorldState`.
pub fn build_thought_ir_from_relational_derivation(
    memory: &AssociativeMemory,
    derivation: &RelationalDerivation,
    lang: &LanguageTag,
    listener_id: Option<ConceptId>,
    epoch: u64,
) -> ThoughtIR {
    let resolver = MemoryTomUnfoldResolver::new(memory);
    let node = expand_relational_derivation_node(
        memory,
        derivation.predicate_concept,
        derivation.subject,
        derivation.object,
        &derivation.via_intermediates,
        derivation.confidence,
        lang,
        listener_id,
        &resolver,
        0,
        DEFAULT_UNFOLD_MAX_DEPTH,
    );
    let mut verbatim_spans = Vec::new();
    node.collect_grounding_spans(&mut verbatim_spans);
    ThoughtIR {
        schema_version: THOUGHT_IR_SCHEMA_VERSION,
        speech_act: ThoughtSpeechAct::Answer,
        target_lang: lang.clone(),
        listener_id,
        nodes: vec![node],
        verbatim_spans,
        affect_tone_hint: AffectToneHint::default(),
        expected_polarity: Some(true),
        epoch,
    }
}

fn synthetic_relation_concept_id(rel: SemanticRelationKind) -> ConceptId {
    let idx = match rel {
        SemanticRelationKind::Hypernym => 1,
        SemanticRelationKind::HasProperty => 2,
        SemanticRelationKind::LocatedIn => 3,
        SemanticRelationKind::UsedFor => 4,
        SemanticRelationKind::PartOf => 5,
        SemanticRelationKind::Causes => 6,
        SemanticRelationKind::DependsOn => 7,
        SemanticRelationKind::Holonym => 8,
        _ => 9,
    };
    ConceptId(0xFFFF_0000u32 + idx)
}

fn lookup_concept_or_placeholder(
    mem: &AssociativeMemory,
    lang: &LanguageTag,
    surface: &str,
) -> (ConceptId, String) {
    let clean = surface.replace('_', " ").trim().to_string();
    if let Some(&(cid, _)) = mem.resolve_lexeme(lang, &clean).first() {
        let canon = mem.canonical_id(cid);
        let lbl = mem.label_for(canon, lang).replace('_', " ");
        let final_lbl = if is_raw_unnamed_id_surface(&lbl) {
            clean
        } else {
            lbl
        };
        return (canon, final_lbl);
    }
    (ConceptId(0), clean)
}

fn node_from_surface(mem: &AssociativeMemory, lang: &LanguageTag, surface: &str) -> ThoughtNode {
    let clean = surface.trim();
    if clean.is_empty() || is_raw_unnamed_id_surface(clean) {
        return ThoughtNode::EpistemicState {
            known: false,
            uncertainty: 0.75,
            gap: Some("unnamed concept".to_string()),
        };
    }
    let (cid, lbl) = lookup_concept_or_placeholder(mem, lang, clean);
    if is_raw_unnamed_id_surface(&lbl) {
        ThoughtNode::EpistemicState {
            known: false,
            uncertainty: 0.75,
            gap: Some("unnamed concept".to_string()),
        }
    } else {
        ThoughtNode::NamedConcept {
            id: cid,
            surface: lbl,
        }
    }
}

fn push_verbatim_clean(spans: &mut Vec<String>, candidate: &str) {
    let clean = candidate.trim();
    if !clean.is_empty()
        && !is_raw_unnamed_id_surface(clean)
        && !spans.iter().any(|s| s.eq_ignore_ascii_case(clean))
    {
        spans.push(clean.to_string());
    }
}

fn tone_label_from_stance(stance: PragmaticStance, certainty: f32) -> &'static str {
    if certainty < 0.55 {
        return "uncertain";
    }
    match stance {
        PragmaticStance::Warm => "warm",
        PragmaticStance::Neutral => "neutral",
        PragmaticStance::Curious => "curious",
        PragmaticStance::Cautious => "cautious",
        PragmaticStance::Affirmative => "affirmative",
        PragmaticStance::Negative => "negative",
    }
}

/// Converts an [`EventPragmaticFrame`] into a ToM-unfolded [`ThoughtIR`] (`M125-1`).
pub fn build_thought_ir_from_frame(
    engine: &CognitiveEngine,
    frame: &EventPragmaticFrame,
    listener_id: Option<ConceptId>,
    epoch: u64,
) -> ThoughtIR {
    let mem = engine.memory();
    let lang = LanguageTag::new(&frame.lang);
    let mut nodes = Vec::new();
    let mut verbatim_spans = Vec::new();
    for sp in &frame.copy_spans {
        push_verbatim_clean(&mut verbatim_spans, sp);
    }

    let speech_act = match frame.move_kind {
        CommunicativeMove::SocialGreeting => {
            nodes.push(ThoughtNode::NamedConcept {
                id: ConceptId(0),
                surface: "greeting".to_string(),
            });
            ThoughtSpeechAct::SocialGreeting
        }
        CommunicativeMove::ExpressAffect => {
            let tone_word = if frame.affect_valence > 0.2 {
                "positive"
            } else if frame.affect_valence < -0.2 {
                "strained"
            } else {
                "calm"
            };
            nodes.push(ThoughtNode::EpistemicState {
                known: true,
                uncertainty: (1.0 - frame.certainty).clamp(0.0, 1.0),
                gap: Some(tone_word.to_string()),
            });
            ThoughtSpeechAct::ExpressAffect
        }
        CommunicativeMove::AskClarification => {
            nodes.push(ThoughtNode::EpistemicState {
                known: false,
                uncertainty: (1.0 - frame.certainty).clamp(0.35, 1.0),
                gap: frame.grounded_answer.clone().or_else(|| {
                    frame
                        .epistemic_gap_target
                        .map(|cid| mem.label_for(mem.canonical_id(cid), &lang).replace('_', " "))
                        .filter(|s| !is_raw_unnamed_id_surface(s))
                }),
            });
            ThoughtSpeechAct::AskClarification
        }
        CommunicativeMove::ExplainCause => {
            let cause_lbl = frame.causal_source.as_deref().unwrap_or("");
            let effect_lbl = frame.causal_target.as_deref().unwrap_or("");
            let cause = node_from_surface(mem, &lang, cause_lbl);
            let effect = node_from_surface(mem, &lang, effect_lbl);
            if !cause_lbl.is_empty() {
                push_verbatim_clean(&mut verbatim_spans, cause_lbl);
            }
            if !effect_lbl.is_empty() {
                push_verbatim_clean(&mut verbatim_spans, effect_lbl);
            }
            nodes.push(ThoughtNode::Causal {
                cause: Box::new(cause),
                effect: Box::new(effect),
            });
            ThoughtSpeechAct::ExplainCause
        }
        CommunicativeMove::CompareEntities => {
            let a_lbl = frame.primary_subject.as_deref().unwrap_or("");
            let b_lbl = frame.secondary_subject.as_deref().unwrap_or("");
            if !a_lbl.is_empty() {
                push_verbatim_clean(&mut verbatim_spans, a_lbl);
            }
            if !b_lbl.is_empty() {
                push_verbatim_clean(&mut verbatim_spans, b_lbl);
            }
            let left = node_from_surface(mem, &lang, a_lbl);
            let right = node_from_surface(mem, &lang, b_lbl);
            nodes.push(ThoughtNode::Contrast {
                left: Box::new(left),
                right: Box::new(right),
            });
            for shared in &frame.shared_features {
                nodes.push(ThoughtNode::Proposition {
                    predicate: synthetic_relation_concept_id(SemanticRelationKind::HasProperty),
                    predicate_label: "shared".to_string(),
                    subject: Box::new(node_from_surface(mem, &lang, a_lbl)),
                    object: Box::new(node_from_surface(mem, &lang, shared)),
                    polarity: true,
                    confidence: frame.certainty,
                });
            }
            ThoughtSpeechAct::Compare
        }
        CommunicativeMove::VerifyPolarity => {
            let pol = frame.polarity.unwrap_or(!frame.negated);
            let subj = frame
                .primary_subject
                .as_deref()
                .map(|s| node_from_surface(mem, &lang, s))
                .unwrap_or(ThoughtNode::EpistemicState {
                    known: true,
                    uncertainty: (1.0 - frame.certainty).clamp(0.0, 1.0),
                    gap: None,
                });
            let obj = frame
                .secondary_subject
                .as_deref()
                .or(frame.grounded_answer.as_deref())
                .map(|s| node_from_surface(mem, &lang, s))
                .unwrap_or(ThoughtNode::EpistemicState {
                    known: pol,
                    uncertainty: (1.0 - frame.certainty).clamp(0.0, 1.0),
                    gap: None,
                });
            nodes.push(ThoughtNode::Proposition {
                predicate: frame
                    .predicate
                    .unwrap_or_else(|| synthetic_relation_concept_id(SemanticRelationKind::HasProperty)),
                predicate_label: frame
                    .predicate_label
                    .clone()
                    .unwrap_or_else(|| "is".to_string()),
                subject: Box::new(subj),
                object: Box::new(obj),
                polarity: pol,
                confidence: frame.certainty,
            });
            ThoughtSpeechAct::VerifyPolarity
        }
        CommunicativeMove::ReconcileBelief => {
            let subj_lbl = frame.primary_subject.as_deref().unwrap_or("");
            let truth_lbl = frame.secondary_subject.as_deref().unwrap_or("");
            let believed_lbl = frame
                .nested
                .as_deref()
                .and_then(|n| match n {
                    NestedProposition::Belief { proposition, .. } => {
                        proposition.secondary_subject.as_deref()
                    }
                    _ => None,
                })
                .unwrap_or("");
            let pred_lbl = frame
                .predicate_label
                .clone()
                .unwrap_or_else(|| "relates to".to_string());
            let left = ThoughtNode::Proposition {
                predicate: synthetic_relation_concept_id(SemanticRelationKind::Hypernym),
                predicate_label: pred_lbl.clone(),
                subject: Box::new(node_from_surface(mem, &lang, subj_lbl)),
                object: Box::new(node_from_surface(mem, &lang, believed_lbl)),
                polarity: false,
                confidence: frame.certainty,
            };
            let right = ThoughtNode::Proposition {
                predicate: synthetic_relation_concept_id(SemanticRelationKind::Hypernym),
                predicate_label: pred_lbl,
                subject: Box::new(node_from_surface(mem, &lang, subj_lbl)),
                object: Box::new(node_from_surface(mem, &lang, truth_lbl)),
                polarity: true,
                confidence: frame.certainty.max(0.8),
            };
            nodes.push(ThoughtNode::Contrast {
                left: Box::new(left),
                right: Box::new(right),
            });
            ThoughtSpeechAct::ReconcileBelief
        }
        CommunicativeMove::RecallEpisode => {
            let items: Vec<ThoughtNode> = frame
                .episodic_items
                .iter()
                .map(|s| node_from_surface(mem, &lang, s))
                .collect();
            if !items.is_empty() {
                nodes.push(ThoughtNode::Sequence(items));
            } else {
                nodes.push(ThoughtNode::EpistemicState {
                    known: false,
                    uncertainty: 0.7,
                    gap: Some("no matching episode".to_string()),
                });
            }
            ThoughtSpeechAct::RecallEpisode
        }
        CommunicativeMove::AcknowledgeTeach => {
            if let (Some(subj), Some(tgt)) = (
                frame.primary_subject.as_deref(),
                frame.secondary_subject.as_deref(),
            ) {
                nodes.push(ThoughtNode::Proposition {
                    predicate: synthetic_relation_concept_id(SemanticRelationKind::HasProperty),
                    predicate_label: "learned".to_string(),
                    subject: Box::new(node_from_surface(mem, &lang, subj)),
                    object: Box::new(node_from_surface(mem, &lang, tgt)),
                    polarity: true,
                    confidence: 1.0,
                });
            }
            ThoughtSpeechAct::AcknowledgeTeach
        }
        CommunicativeMove::CuriosityFollowUp => {
            nodes.push(ThoughtNode::EpistemicState {
                known: false,
                uncertainty: (1.0 - frame.certainty).clamp(0.4, 1.0),
                gap: frame.primary_subject.clone(),
            });
            ThoughtSpeechAct::AskClarification
        }
        CommunicativeMove::ExplainConcept | CommunicativeMove::FollowUpElaborate => {
            for prop in &frame.propositions {
                let rel = prop.relation.unwrap_or(SemanticRelationKind::HasProperty);
                let pred_lbl = if lang.as_str().eq_ignore_ascii_case("pt") {
                    rel.label_pt()
                } else {
                    rel.label_en()
                };
                push_verbatim_clean(&mut verbatim_spans, &prop.subject_span);
                let obj_node = if let (Some(oid), Some(ospan)) =
                    (prop.object_id, prop.object_span.as_deref())
                {
                    push_verbatim_clean(&mut verbatim_spans, ospan);
                    ThoughtNode::NamedConcept {
                        id: oid,
                        surface: ospan.to_string(),
                    }
                } else {
                    ThoughtNode::EpistemicState {
                        known: true,
                        uncertainty: 0.2,
                        gap: None,
                    }
                };
                nodes.push(ThoughtNode::Proposition {
                    predicate: synthetic_relation_concept_id(rel),
                    predicate_label: pred_lbl.to_string(),
                    subject: Box::new(ThoughtNode::NamedConcept {
                        id: prop.subject_id,
                        surface: prop.subject_span.clone(),
                    }),
                    object: Box::new(obj_node),
                    polarity: true,
                    confidence: prop.relevance_score.clamp(0.0, 1.0),
                });
            }
            if nodes.is_empty() {
                if let Some(ref subj) = frame.primary_subject {
                    push_verbatim_clean(&mut verbatim_spans, subj);
                    nodes.push(node_from_surface(mem, &lang, subj));
                } else if let Some(ref ans) = frame.grounded_answer {
                    nodes.push(ThoughtNode::EpistemicState {
                        known: true,
                        uncertainty: (1.0 - frame.certainty).clamp(0.0, 1.0),
                        gap: Some(ans.clone()),
                    });
                }
            }
            if frame.move_kind == CommunicativeMove::ExplainConcept && !frame.propositions.is_empty()
            {
                ThoughtSpeechAct::Answer
            } else {
                ThoughtSpeechAct::Assert
            }
        }
    };

    let raw_ir = ThoughtIR {
        schema_version: THOUGHT_IR_SCHEMA_VERSION,
        speech_act,
        target_lang: lang,
        listener_id,
        nodes,
        verbatim_spans,
        affect_tone_hint: AffectToneHint {
            valence: frame.affect_valence,
            arousal: frame.affect_arousal,
            certainty: frame.certainty,
            tone: tone_label_from_stance(frame.stance, frame.certainty).to_string(),
        },
        expected_polarity: frame.polarity,
        epoch,
    };

    let resolver = MemoryTomUnfoldResolver::new(mem);
    unfold_for_listener(&raw_ir, &resolver, DEFAULT_UNFOLD_MAX_DEPTH)
}

/// Converts a [`crate::qa::MemoryQaResult`] (including abstentions) into a ToM-unfolded
/// [`ThoughtIR`] (`M125-1`).
pub fn build_thought_ir_from_qa(
    engine: &CognitiveEngine,
    qa: &crate::qa::MemoryQaResult,
    lang: &LanguageTag,
    listener_id: Option<ConceptId>,
    affect: &AffectSnapshot,
    epistemic_dispersion: f32,
    epoch: u64,
) -> ThoughtIR {
    let mem = engine.memory();
    let certainty = (1.0 - epistemic_dispersion).clamp(0.0, 1.0);
    let mut nodes = Vec::new();
    let mut verbatim_spans = Vec::new();

    if !qa.grounded {
        if let Some(best) = engine.last_relational_derivations().first() {
            let matches_qa = qa
                .target_concept
                .map(|c| mem.canonical_id(c) == mem.canonical_id(best.subject))
                .or_else(|| {
                    qa.active_concepts
                        .first()
                        .map(|(c, _)| mem.canonical_id(*c) == mem.canonical_id(best.subject))
                })
                .unwrap_or(false);
            if matches_qa {
                return build_thought_ir_from_relational_derivation(
                    mem,
                    best,
                    lang,
                    listener_id,
                    epoch,
                );
            }
        }
        let gap = qa
            .target_concept
            .map(|c| mem.label_for(mem.canonical_id(c), lang).replace('_', " "))
            .filter(|s| !is_raw_unnamed_id_surface(s))
            .unwrap_or_else(|| "insufficient grounded evidence".to_string());
        nodes.push(ThoughtNode::EpistemicState {
            known: false,
            uncertainty: epistemic_dispersion.max(0.75).clamp(0.0, 1.0),
            gap: Some(gap),
        });
        let ir = ThoughtIR {
            schema_version: THOUGHT_IR_SCHEMA_VERSION,
            speech_act: ThoughtSpeechAct::Abstain,
            target_lang: lang.clone(),
            listener_id,
            nodes,
            verbatim_spans,
            affect_tone_hint: AffectToneHint::from_public_affect(affect, certainty, "uncertain"),
            expected_polarity: None,
            epoch,
        };
        return unfold_for_listener(
            &ir,
            &MemoryTomUnfoldResolver::new(mem),
            DEFAULT_UNFOLD_MAX_DEPTH,
        );
    }

    let speech_act = match &qa.kind {
        crate::qa::MemoryQueryKind::WhyCauses { surface, target } => {
            let tgt = target
                .map(|c| {
                    let canon = mem.canonical_id(c);
                    let lbl = mem.label_for(canon, lang).replace('_', " ");
                    push_verbatim_clean(&mut verbatim_spans, &lbl);
                    ThoughtNode::NamedConcept {
                        id: canon,
                        surface: lbl,
                    }
                })
                .unwrap_or_else(|| {
                    push_verbatim_clean(&mut verbatim_spans, surface);
                    node_from_surface(mem, lang, surface)
                });
            let src = qa
                .active_concepts
                .iter()
                .find(|(c, _)| {
                    target
                        .map(|t| mem.canonical_id(*c) != mem.canonical_id(t))
                        .unwrap_or(true)
                })
                .map(|(c, _)| {
                    let canon = mem.canonical_id(*c);
                    let lbl = mem.label_for(canon, lang).replace('_', " ");
                    push_verbatim_clean(&mut verbatim_spans, &lbl);
                    ThoughtNode::NamedConcept {
                        id: canon,
                        surface: lbl,
                    }
                })
                .unwrap_or(ThoughtNode::EpistemicState {
                    known: false,
                    uncertainty: 0.6,
                    gap: Some("unknown cause".to_string()),
                });
            nodes.push(ThoughtNode::Causal {
                cause: Box::new(src),
                effect: Box::new(tgt),
            });
            ThoughtSpeechAct::ExplainCause
        }
        crate::qa::MemoryQueryKind::ConnectConcepts {
            a_surface,
            a,
            b_surface,
            b,
        } => {
            let left = a
                .map(|c| ThoughtNode::NamedConcept {
                    id: mem.canonical_id(c),
                    surface: mem.label_for(mem.canonical_id(c), lang).replace('_', " "),
                })
                .unwrap_or_else(|| node_from_surface(mem, lang, a_surface));
            let right = b
                .map(|c| ThoughtNode::NamedConcept {
                    id: mem.canonical_id(c),
                    surface: mem.label_for(mem.canonical_id(c), lang).replace('_', " "),
                })
                .unwrap_or_else(|| node_from_surface(mem, lang, b_surface));
            push_verbatim_clean(&mut verbatim_spans, a_surface);
            push_verbatim_clean(&mut verbatim_spans, b_surface);
            nodes.push(ThoughtNode::Contrast {
                left: Box::new(left),
                right: Box::new(right),
            });
            if let (Some(raw_a), Some(raw_b)) = (a, b) {
                let ca = mem.canonical_id(*raw_a);
                let cb = mem.canonical_id(*raw_b);
                let is_shared_kind = |r: SemanticRelationKind| {
                    matches!(
                        r,
                        SemanticRelationKind::Hypernym
                            | SemanticRelationKind::HasProperty
                            | SemanticRelationKind::LocatedIn
                            | SemanticRelationKind::UsedFor
                            | SemanticRelationKind::PartOf
                    )
                };
                let rels_a: Vec<(SemanticRelationKind, ConceptId)> = mem
                    .all_relations_for(ca)
                    .into_iter()
                    .filter(|r| r.is_confirmed() && mem.canonical_id(r.subject) == ca && is_shared_kind(r.relation))
                    .map(|r| (r.relation, mem.canonical_id(r.target)))
                    .filter(|&(_, tid)| tid != ca)
                    .collect();
                let rels_b: HashSet<(SemanticRelationKind, ConceptId)> = mem
                    .all_relations_for(cb)
                    .into_iter()
                    .filter(|r| r.is_confirmed() && mem.canonical_id(r.subject) == cb && is_shared_kind(r.relation))
                    .map(|r| (r.relation, mem.canonical_id(r.target)))
                    .filter(|&(_, tid)| tid != cb)
                    .collect();
                let mut shared_added = 0usize;
                for (rel, tid) in rels_a {
                    if shared_added >= 3 {
                        break;
                    }
                    if rels_b.contains(&(rel, tid)) {
                        let t_lbl = mem.label_for(tid, lang).replace('_', " ");
                        if !t_lbl.trim().is_empty() && !is_raw_unnamed_id_surface(&t_lbl) {
                            let a_lbl = mem.label_for(ca, lang).replace('_', " ");
                            push_verbatim_clean(&mut verbatim_spans, &t_lbl);
                            nodes.push(ThoughtNode::Proposition {
                                predicate: synthetic_relation_concept_id(rel),
                                predicate_label: rel_label_for_lang(rel, lang).to_string(),
                                subject: Box::new(ThoughtNode::NamedConcept {
                                    id: ca,
                                    surface: a_lbl,
                                }),
                                object: Box::new(ThoughtNode::NamedConcept {
                                    id: tid,
                                    surface: t_lbl,
                                }),
                                polarity: true,
                                confidence: certainty,
                            });
                            shared_added += 1;
                        }
                    }
                }
            }
            ThoughtSpeechAct::Compare
        }
        crate::qa::MemoryQueryKind::RecallEpisodic { .. } => {
            let items: Vec<ThoughtNode> = qa
                .active_concepts
                .iter()
                .take(5)
                .map(|(c, _)| {
                    let canon = mem.canonical_id(*c);
                    let lbl = mem.label_for(canon, lang).replace('_', " ");
                    push_verbatim_clean(&mut verbatim_spans, &lbl);
                    ThoughtNode::NamedConcept {
                        id: canon,
                        surface: lbl,
                    }
                })
                .collect();
            if !items.is_empty() {
                nodes.push(ThoughtNode::Sequence(items));
            } else if let Some(cid) = qa.target_concept.map(|c| mem.canonical_id(c)) {
                let lbl = mem.label_for(cid, lang).replace('_', " ");
                push_verbatim_clean(&mut verbatim_spans, &lbl);
                nodes.push(ThoughtNode::NamedConcept {
                    id: cid,
                    surface: lbl,
                });
            } else {
                nodes.push(ThoughtNode::EpistemicState {
                    known: true,
                    uncertainty: epistemic_dispersion.clamp(0.0, 1.0),
                    gap: Some(qa.answer.clone()),
                });
            }
            ThoughtSpeechAct::RecallEpisode
        }
        crate::qa::MemoryQueryKind::VerifyYesNoRelation {
            subject_surface,
            subject,
            target_surface,
            target,
        } if qa.polarity.is_some() => {
            let pol = qa.polarity.unwrap_or(true);
            let subj = subject
                .map(|c| {
                    let canon = mem.canonical_id(c);
                    let lbl = mem.label_for(canon, lang).replace('_', " ");
                    push_verbatim_clean(&mut verbatim_spans, &lbl);
                    ThoughtNode::NamedConcept {
                        id: canon,
                        surface: lbl,
                    }
                })
                .unwrap_or_else(|| {
                    push_verbatim_clean(&mut verbatim_spans, subject_surface);
                    node_from_surface(mem, lang, subject_surface)
                });
            let obj = target
                .map(|c| {
                    let canon = mem.canonical_id(c);
                    let lbl = mem.label_for(canon, lang).replace('_', " ");
                    push_verbatim_clean(&mut verbatim_spans, &lbl);
                    ThoughtNode::NamedConcept {
                        id: canon,
                        surface: lbl,
                    }
                })
                .unwrap_or_else(|| {
                    push_verbatim_clean(&mut verbatim_spans, target_surface);
                    node_from_surface(mem, lang, target_surface)
                });
            nodes.push(ThoughtNode::Proposition {
                predicate: synthetic_relation_concept_id(SemanticRelationKind::HasProperty),
                predicate_label: "is".to_string(),
                subject: Box::new(subj),
                object: Box::new(obj),
                polarity: pol,
                confidence: certainty,
            });
            ThoughtSpeechAct::VerifyPolarity
        }
        _ if qa.polarity.is_some() => {
            let pol = qa.polarity.unwrap_or(true);
            let subj = qa
                .active_concepts
                .first()
                .map(|(c, _)| mem.canonical_id(*c))
                .or(qa.target_concept.map(|c| mem.canonical_id(c)))
                .map(|cid| {
                    let lbl = mem.label_for(cid, lang).replace('_', " ");
                    push_verbatim_clean(&mut verbatim_spans, &lbl);
                    ThoughtNode::NamedConcept {
                        id: cid,
                        surface: lbl,
                    }
                })
                .unwrap_or(ThoughtNode::EpistemicState {
                    known: true,
                    uncertainty: 0.2,
                    gap: None,
                });
            let obj = qa
                .target_concept
                .map(|c| mem.canonical_id(c))
                .map(|cid| {
                    let lbl = mem.label_for(cid, lang).replace('_', " ");
                    push_verbatim_clean(&mut verbatim_spans, &lbl);
                    ThoughtNode::NamedConcept {
                        id: cid,
                        surface: lbl,
                    }
                })
                .unwrap_or(ThoughtNode::EpistemicState {
                    known: pol,
                    uncertainty: 0.2,
                    gap: None,
                });
            nodes.push(ThoughtNode::Proposition {
                predicate: synthetic_relation_concept_id(SemanticRelationKind::HasProperty),
                predicate_label: "is".to_string(),
                subject: Box::new(subj),
                object: Box::new(obj),
                polarity: pol,
                confidence: certainty,
            });
            ThoughtSpeechAct::VerifyPolarity
        }
        _ => {
            if let Some(cid) = qa.target_concept.map(|c| mem.canonical_id(c)) {
                if let Some(deriv) = engine
                    .last_relational_derivations()
                    .iter()
                    .find(|d| mem.canonical_id(d.subject) == cid)
                {
                    let rel_ir = build_thought_ir_from_relational_derivation(
                        mem,
                        deriv,
                        lang,
                        listener_id,
                        epoch,
                    );
                    for sp in rel_ir.verbatim_spans {
                        push_verbatim_clean(&mut verbatim_spans, &sp);
                    }
                    nodes.extend(rel_ir.nodes);
                }

                let subj_lbl = mem.label_for(cid, lang).replace('_', " ");
                let mut added_props = 0usize;
                match &qa.kind {
                    crate::qa::MemoryQueryKind::ExamplesOfCategory { .. } => {
                        for r in mem.all_relations_for(cid) {
                            if added_props >= 3 {
                                break;
                            }
                            if r.is_confirmed()
                                && r.relation == SemanticRelationKind::Hypernym
                                && mem.canonical_id(r.target) == cid
                            {
                                let child = mem.canonical_id(r.subject);
                                if child == cid {
                                    continue;
                                }
                                let c_lbl = mem.label_for(child, lang).replace('_', " ");
                                if c_lbl.trim().is_empty() || is_raw_unnamed_id_surface(&c_lbl) {
                                    continue;
                                }
                                push_verbatim_clean(&mut verbatim_spans, &c_lbl);
                                push_verbatim_clean(&mut verbatim_spans, &subj_lbl);
                                nodes.push(ThoughtNode::Proposition {
                                    predicate: synthetic_relation_concept_id(r.relation),
                                    predicate_label: rel_label_for_lang(r.relation, lang).to_string(),
                                    subject: Box::new(ThoughtNode::NamedConcept {
                                        id: child,
                                        surface: c_lbl,
                                    }),
                                    object: Box::new(ThoughtNode::NamedConcept {
                                        id: cid,
                                        surface: subj_lbl.clone(),
                                    }),
                                    polarity: true,
                                    confidence: r.weight.clamp(0.1, 1.0),
                                });
                                added_props += 1;
                            }
                        }
                    }
                    _ => {
                        for r in mem.all_relations_for(cid) {
                            if added_props >= 3 {
                                break;
                            }
                            if !r.is_confirmed() || mem.canonical_id(r.subject) != cid {
                                continue;
                            }
                            let keep = match &qa.kind {
                                crate::qa::MemoryQueryKind::WhereLocated { .. } => matches!(
                                    r.relation,
                                    SemanticRelationKind::LocatedIn
                                        | SemanticRelationKind::PartOf
                                        | SemanticRelationKind::Meronym
                                ),
                                crate::qa::MemoryQueryKind::WhatHas { .. } => {
                                    r.relation == SemanticRelationKind::HasProperty
                                }
                                crate::qa::MemoryQueryKind::WhatUsedFor { .. } => {
                                    r.relation == SemanticRelationKind::UsedFor
                                }
                                _ => matches!(
                                    r.relation,
                                    SemanticRelationKind::Hypernym
                                        | SemanticRelationKind::HasProperty
                                        | SemanticRelationKind::UsedFor
                                        | SemanticRelationKind::LocatedIn
                                        | SemanticRelationKind::PartOf
                                        | SemanticRelationKind::Causes
                                ),
                            };
                            if !keep {
                                continue;
                            }
                            let tgt = mem.canonical_id(r.target);
                            if tgt == cid {
                                continue;
                            }
                            let t_lbl = mem.label_for(tgt, lang).replace('_', " ");
                            if t_lbl.trim().is_empty() || is_raw_unnamed_id_surface(&t_lbl) {
                                continue;
                            }
                            push_verbatim_clean(&mut verbatim_spans, &subj_lbl);
                            push_verbatim_clean(&mut verbatim_spans, &t_lbl);
                            nodes.push(ThoughtNode::Proposition {
                                predicate: synthetic_relation_concept_id(r.relation),
                                predicate_label: rel_label_for_lang(r.relation, lang).to_string(),
                                subject: Box::new(ThoughtNode::NamedConcept {
                                    id: cid,
                                    surface: subj_lbl.clone(),
                                }),
                                object: Box::new(ThoughtNode::NamedConcept {
                                    id: tgt,
                                    surface: t_lbl,
                                }),
                                polarity: true,
                                confidence: r.weight.clamp(0.1, 1.0),
                            });
                            added_props += 1;
                        }
                    }
                }
                if nodes.is_empty() {
                    push_verbatim_clean(&mut verbatim_spans, &subj_lbl);
                    nodes.push(ThoughtNode::NamedConcept {
                        id: cid,
                        surface: subj_lbl,
                    });
                }
            } else if !qa.active_concepts.is_empty() {
                let items: Vec<ThoughtNode> = qa
                    .active_concepts
                    .iter()
                    .take(4)
                    .map(|(c, _)| {
                        let canon = mem.canonical_id(*c);
                        let lbl = mem.label_for(canon, lang).replace('_', " ");
                        push_verbatim_clean(&mut verbatim_spans, &lbl);
                        ThoughtNode::NamedConcept {
                            id: canon,
                            surface: lbl,
                        }
                    })
                    .collect();
                nodes.push(ThoughtNode::Sequence(items));
            }
            ThoughtSpeechAct::Answer
        }
    };

    let raw_ir = ThoughtIR {
        schema_version: THOUGHT_IR_SCHEMA_VERSION,
        speech_act,
        target_lang: lang.clone(),
        listener_id,
        nodes,
        verbatim_spans,
        affect_tone_hint: AffectToneHint::from_public_affect(affect, certainty, "neutral"),
        expected_polarity: qa.polarity,
        epoch,
    };
    unfold_for_listener(
        &raw_ir,
        &MemoryTomUnfoldResolver::new(mem),
        DEFAULT_UNFOLD_MAX_DEPTH,
    )
}

/// Converts a [`crate::scientist::SymbolicPlanOutcome`] into a ToM-unfolded [`ThoughtIR`]
/// (`M125-1`), recursively unfolding any skill/action `ConceptId` unknown to `listener_id`.
pub fn build_thought_ir_from_symbolic_plan(
    engine: &CognitiveEngine,
    outcome: &crate::scientist::SymbolicPlanOutcome,
    lang: &LanguageTag,
    listener_id: Option<ConceptId>,
    epoch: u64,
) -> ThoughtIR {
    let mem = engine.memory();
    let resolver = MemoryTomUnfoldResolver::new(mem);
    let mut nodes = Vec::new();
    let speech_act = if !outcome.solved {
        nodes.push(ThoughtNode::EpistemicState {
            known: false,
            uncertainty: 0.9,
            gap: Some("no plan found".to_string()),
        });
        ThoughtSpeechAct::Abstain
    } else {
        let steps: Vec<ThoughtNode> = outcome
            .actions
            .iter()
            .map(|step| {
                let args: Vec<ThoughtNode> = step
                    .args
                    .iter()
                    .map(|a| {
                        neuroaxis_core::unfold_concept_for_listener(
                            mem.canonical_id(*a),
                            lang,
                            listener_id,
                            &resolver,
                            DEFAULT_UNFOLD_MAX_DEPTH,
                        )
                    })
                    .collect();
                let action_node = neuroaxis_core::unfold_concept_for_listener(
                    mem.canonical_id(step.action_kind),
                    lang,
                    listener_id,
                    &resolver,
                    DEFAULT_UNFOLD_MAX_DEPTH,
                );
                if args.is_empty() {
                    action_node
                } else {
                    ThoughtNode::Unfold {
                        id: mem.canonical_id(step.action_kind),
                        level: 1,
                        args,
                        children: vec![action_node],
                    }
                }
            })
            .collect();
        nodes.push(ThoughtNode::Sequence(steps));
        ThoughtSpeechAct::DescribePlan
    };
    let raw_ir = ThoughtIR {
        schema_version: THOUGHT_IR_SCHEMA_VERSION,
        speech_act,
        target_lang: lang.clone(),
        listener_id,
        nodes,
        verbatim_spans: Vec::new(),
        affect_tone_hint: AffectToneHint::default(),
        expected_polarity: None,
        epoch,
    };
    unfold_for_listener(&raw_ir, &resolver, DEFAULT_UNFOLD_MAX_DEPTH)
}

/// Top-level helper building a ToM-unfolded [`ThoughtIR`] from a [`ThoughtState`] and optional
/// raw user text (`M125-1`).
fn infer_dialogue_act_for_thought(
    engine: &CognitiveEngine,
    thought: &ThoughtState,
    raw_user_text: &str,
) -> DialogueAct {
    if let Some(turn) = engine
        .discourse_memory()
        .recent_turns()
        .iter()
        .rev()
        .find(|t| !t.is_system && t.epoch == thought.epoch && t.parsed_act != DialogueAct::Unknown)
    {
        return turn.parsed_act;
    }
    if let Some(w_act) = engine.predict_dialogue_act_with_wernicke(&thought.preferred_lang, raw_user_text) {
        return w_act;
    }
    if engine
        .grammar_rules()
        .is_social_or_greeting(&thought.preferred_lang, raw_user_text)
    {
        DialogueAct::Acknowledge
    } else if engine
        .grammar_rules()
        .is_followup_elaborate(&thought.preferred_lang, raw_user_text)
    {
        DialogueAct::FollowUp
    } else if raw_user_text.trim_end().ends_with('?') {
        DialogueAct::Query
    } else {
        DialogueAct::Assert
    }
}

/// Telemetry summarizing one pure-latent `M109` `DiscourseDirector` trajectory (`ThoughtIR`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ThoughtTrajectorySummary {
    pub steps_taken: usize,
    pub think_more_count: usize,
    pub speak_clause_count: usize,
    pub dynamic_elaborations: usize,
    pub reanchored_count: usize,
    pub sketches_accepted: usize,
    pub halted_by_yield: bool,
    pub used_director: bool,
}

/// Output of [`plan_thought_ir_trajectory_for_thought`]: ToM-unfolded [`ThoughtIR`] plus
/// trajectory metadata and any accepted quarantined `M124-6` mental sketch.
#[derive(Debug, Clone)]
pub struct PlannedThoughtTrajectory {
    pub ir: ThoughtIR,
    pub summary: ThoughtTrajectorySummary,
    pub last_sketch: Option<(crate::multimodal_monitor::SketchModality, neuroaxis_core::SensoryFrame)>,
}

#[derive(Debug, Clone)]
struct PlannedThoughtClause {
    nodes: Vec<ThoughtNode>,
    copy_spans: Vec<String>,
    anchor_vec: Option<Vec<f32>>,
}

fn push_unique_span_ci(spans: &mut Vec<String>, candidate: &str) {
    let trimmed = candidate.trim();
    if trimmed.is_empty() || is_raw_unnamed_id_surface(trimmed) {
        return;
    }
    if !spans.iter().any(|s| s.eq_ignore_ascii_case(trimmed)) {
        spans.push(trimmed.to_string());
    }
}

fn blend_clause_anchor(
    engine: &CognitiveEngine,
    ids: &[ConceptId],
    spans: &[String],
    dim: usize,
) -> Option<Vec<f32>> {
    let mem = engine.memory();
    let mut acc = vec![0.0f32; dim];
    let mut count = 0usize;
    for &cid in ids {
        let canon = mem.canonical_id(cid);
        if let Some(emb) = mem.concept_embedding(canon) {
            if emb.len() == dim && l2_norm(emb) > 1e-6 {
                let n = l2_normalize(emb);
                for (a, v) in acc.iter_mut().zip(n.iter()) {
                    *a += *v;
                }
                count += 1;
            }
        }
    }
    if count > 0 && l2_norm(&acc) > 1e-6 {
        return Some(l2_normalize(&acc));
    }
    if !spans.is_empty() {
        if let Some(enc) = engine.contextual_text_encoder() {
            let q = spans.join(" ");
            if let Ok(mut vs) = enc.encode_sentences(&[q], engine.device()) {
                if let Some(v) = vs.pop() {
                    if v.len() == dim && l2_norm(&v) > 1e-6 {
                        return Some(l2_normalize(&v));
                    }
                }
            }
        }
    }
    None
}

fn build_proposition_clause(
    engine: &CognitiveEngine,
    lang: &LanguageTag,
    subj: (ConceptId, &str),
    rel: SemanticRelationKind,
    obj: (ConceptId, &str),
    confidence: f32,
) -> PlannedThoughtClause {
    let (subj_id, subj_span) = subj;
    let (obj_id, obj_span) = obj;
    let dim = engine.workspace_config().dim.max(1);
    let pred_lbl = if lang.as_str().eq_ignore_ascii_case("pt") {
        rel.label_pt()
    } else {
        rel.label_en()
    };
    let mut copy_spans = Vec::new();
    push_unique_span_ci(&mut copy_spans, subj_span);
    push_unique_span_ci(&mut copy_spans, obj_span);
    let node = ThoughtNode::Proposition {
        predicate: synthetic_relation_concept_id(rel),
        predicate_label: pred_lbl.to_string(),
        subject: Box::new(ThoughtNode::NamedConcept {
            id: subj_id,
            surface: subj_span.to_string(),
        }),
        object: Box::new(ThoughtNode::NamedConcept {
            id: obj_id,
            surface: obj_span.to_string(),
        }),
        polarity: true,
        confidence: confidence.clamp(0.0, 1.0),
    };
    let anchor_vec = blend_clause_anchor(engine, &[subj_id, obj_id], &copy_spans, dim);
    PlannedThoughtClause {
        nodes: vec![node],
        copy_spans,
        anchor_vec,
    }
}

fn decompose_frame_into_clauses(
    engine: &CognitiveEngine,
    frame: &EventPragmaticFrame,
    listener_id: Option<ConceptId>,
    epoch: u64,
) -> (
    ThoughtSpeechAct,
    Option<bool>,
    AffectToneHint,
    Vec<PlannedThoughtClause>,
    bool,
) {
    let mem = engine.memory();
    let lang = LanguageTag::new(&frame.lang);
    let dim = engine.workspace_config().dim.max(1);
    let tone_hint = AffectToneHint {
        valence: frame.affect_valence,
        arousal: frame.affect_arousal,
        certainty: frame.certainty,
        tone: tone_label_from_stance(frame.stance, frame.certainty).to_string(),
    };
    let can_elaborate = matches!(
        frame.move_kind,
        CommunicativeMove::ExplainConcept
            | CommunicativeMove::FollowUpElaborate
            | CommunicativeMove::CompareEntities
            | CommunicativeMove::ExplainCause
    );

    if matches!(
        frame.move_kind,
        CommunicativeMove::ExplainConcept | CommunicativeMove::FollowUpElaborate
    ) && !frame.propositions.is_empty()
    {
        let mut clauses = Vec::with_capacity(frame.propositions.len());
        for prop in &frame.propositions {
            let rel = prop.relation.unwrap_or(SemanticRelationKind::HasProperty);
            let pred_lbl = if lang.as_str().eq_ignore_ascii_case("pt") {
                rel.label_pt()
            } else {
                rel.label_en()
            };
            let mut copy_spans = Vec::new();
            let mut ids = vec![prop.subject_id];
            push_unique_span_ci(&mut copy_spans, &prop.subject_span);
            let obj_node = if let (Some(oid), Some(ospan)) =
                (prop.object_id, prop.object_span.as_deref())
            {
                ids.push(oid);
                push_unique_span_ci(&mut copy_spans, ospan);
                ThoughtNode::NamedConcept {
                    id: oid,
                    surface: ospan.to_string(),
                }
            } else {
                ThoughtNode::EpistemicState {
                    known: true,
                    uncertainty: 0.2,
                    gap: None,
                }
            };
            let node = ThoughtNode::Proposition {
                predicate: synthetic_relation_concept_id(rel),
                predicate_label: pred_lbl.to_string(),
                subject: Box::new(ThoughtNode::NamedConcept {
                    id: prop.subject_id,
                    surface: prop.subject_span.clone(),
                }),
                object: Box::new(obj_node),
                polarity: true,
                confidence: prop.relevance_score.clamp(0.0, 1.0),
            };
            let anchor_vec = blend_clause_anchor(engine, &ids, &copy_spans, dim);
            clauses.push(PlannedThoughtClause {
                nodes: vec![node],
                copy_spans,
                anchor_vec,
            });
        }
        let act = if frame.move_kind == CommunicativeMove::ExplainConcept {
            ThoughtSpeechAct::Answer
        } else {
            ThoughtSpeechAct::Assert
        };
        return (act, frame.polarity, tone_hint, clauses, can_elaborate);
    }

    if matches!(frame.move_kind, CommunicativeMove::CompareEntities)
        && (frame.shared_features.len() > 1 || !frame.contrasting_features.is_empty())
    {
        let a_lbl = frame.primary_subject.as_deref().unwrap_or("").trim();
        let b_lbl = frame.secondary_subject.as_deref().unwrap_or("").trim();
        let mut c0_spans = Vec::new();
        push_unique_span_ci(&mut c0_spans, a_lbl);
        push_unique_span_ci(&mut c0_spans, b_lbl);
        let mut c0_nodes = vec![ThoughtNode::Contrast {
            left: Box::new(node_from_surface(mem, &lang, a_lbl)),
            right: Box::new(node_from_surface(mem, &lang, b_lbl)),
        }];
        if let Some(shared0) = frame.shared_features.first() {
            push_unique_span_ci(&mut c0_spans, shared0);
            c0_nodes.push(ThoughtNode::Proposition {
                predicate: synthetic_relation_concept_id(SemanticRelationKind::HasProperty),
                predicate_label: "shared".to_string(),
                subject: Box::new(node_from_surface(mem, &lang, a_lbl)),
                object: Box::new(node_from_surface(mem, &lang, shared0)),
                polarity: true,
                confidence: frame.certainty,
            });
        }
        let mut clauses = vec![PlannedThoughtClause {
            nodes: c0_nodes,
            anchor_vec: blend_clause_anchor(engine, &[], &c0_spans, dim),
            copy_spans: c0_spans,
        }];
        for shared in frame.shared_features.iter().skip(1) {
            let mut spans = Vec::new();
            push_unique_span_ci(&mut spans, a_lbl);
            push_unique_span_ci(&mut spans, b_lbl);
            push_unique_span_ci(&mut spans, shared);
            clauses.push(PlannedThoughtClause {
                nodes: vec![ThoughtNode::Proposition {
                    predicate: synthetic_relation_concept_id(SemanticRelationKind::HasProperty),
                    predicate_label: "shared".to_string(),
                    subject: Box::new(node_from_surface(mem, &lang, a_lbl)),
                    object: Box::new(node_from_surface(mem, &lang, shared)),
                    polarity: true,
                    confidence: frame.certainty,
                }],
                anchor_vec: blend_clause_anchor(engine, &[], &spans, dim),
                copy_spans: spans,
            });
        }
        for entry in frame.contrasting_features.iter().take(2) {
            let (subj, feat) = entry
                .split_once(": ")
                .map(|(s, f)| (s.trim(), f.trim()))
                .unwrap_or((a_lbl, entry.trim()));
            if subj.is_empty() || feat.is_empty() {
                continue;
            }
            let mut spans = Vec::new();
            push_unique_span_ci(&mut spans, subj);
            push_unique_span_ci(&mut spans, feat);
            clauses.push(PlannedThoughtClause {
                nodes: vec![ThoughtNode::Proposition {
                    predicate: synthetic_relation_concept_id(SemanticRelationKind::HasProperty),
                    predicate_label: "contrast".to_string(),
                    subject: Box::new(node_from_surface(mem, &lang, subj)),
                    object: Box::new(node_from_surface(mem, &lang, feat)),
                    polarity: true,
                    confidence: frame.certainty,
                }],
                anchor_vec: blend_clause_anchor(engine, &[], &spans, dim),
                copy_spans: spans,
            });
        }
        return (
            ThoughtSpeechAct::Compare,
            frame.polarity,
            tone_hint,
            clauses,
            can_elaborate,
        );
    }

    let single = build_thought_ir_from_frame(engine, frame, listener_id, epoch);
    let anchor_vec = blend_clause_anchor(engine, &[], &single.verbatim_spans, dim);
    let clause = PlannedThoughtClause {
        nodes: single.nodes,
        copy_spans: single.verbatim_spans,
        anchor_vec,
    };
    (
        single.speech_act,
        single.expected_polarity,
        single.affect_tone_hint,
        vec![clause],
        can_elaborate,
    )
}

fn try_recall_novel_elaboration_clause(
    engine: &CognitiveEngine,
    lang: &LanguageTag,
    preferred_subj: Option<ConceptId>,
    recalled_cid: ConceptId,
    used_spans: &[String],
) -> Option<PlannedThoughtClause> {
    let mem = engine.memory();
    let subj_cid = preferred_subj
        .map(|c| mem.canonical_id(c))
        .unwrap_or_else(|| mem.canonical_id(recalled_cid));
    let subj_lbl = mem
        .label_for(subj_cid, lang)
        .replace('_', " ")
        .trim()
        .to_string();
    if subj_lbl.is_empty() || is_raw_unnamed_id_surface(&subj_lbl) {
        return None;
    }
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
            .label_for(tid, lang)
            .replace('_', " ")
            .trim()
            .to_string();
        if tgt_lbl.is_empty()
            || is_raw_unnamed_id_surface(&tgt_lbl)
            || is_closed_class_or_modal_span(&tgt_lbl)
        {
            continue;
        }
        if used_spans.iter().any(|s| s.eq_ignore_ascii_case(&tgt_lbl)) {
            continue;
        }
        return Some(build_proposition_clause(
            engine,
            lang,
            (subj_cid, &subj_lbl),
            r.relation,
            (tid, &tgt_lbl),
            r.weight.clamp(0.3, 1.0),
        ));
    }
    None
}

/// Runs the pure-latent `M109` bounded Cortex (`JEPA-2` + `DiscourseDirector`) ↔ Hippocampus
/// trajectory (`ThinkMore` + optional `M124-6` `MentalSketchpad` → `SpeakClause` re-anchoring
/// all `16` slots via [`crate::discourse_director::advance_clause_slots_quarantined`] → `Yield`),
/// steered by `M112` `halting_prefs`, and builds a multi-clause ToM-unfolded [`ThoughtIR`].
///
/// Strictly read-only on `engine` (zero memory or weight mutations; sketches remain quarantined
/// with `is_imagination == true`). Independent of `TextVocoderPipeline` (`M134-4`).
pub fn plan_thought_ir_trajectory_for_thought(
    engine: &CognitiveEngine,
    thought: &ThoughtState,
    raw_user_text: &str,
    listener_id: Option<ConceptId>,
    mut sketchpad_opt: Option<&mut crate::multimodal_monitor::MentalSketchpad>,
    mut sketch_renderer_opt: Option<&mut crate::discourse_director::ThinkMoreSketchRenderer>,
) -> PlannedThoughtTrajectory {
    let lang = thought.preferred_lang.clone();
    let lang_str = lang.as_str();
    let dim = engine.workspace_config().dim.max(1);
    let num_slots = engine.workspace_config().num_slots.max(1);
    let halting_prefs = engine.halting_prefs();
    let has_director = engine.discourse_director().is_some();

    let (speech_act, expected_polarity, affect_tone_hint, mut active_clauses, can_elaborate, primary_subj_cid) =
        if let Some(qa) = engine.last_qa_result() {
            let base_ir = build_thought_ir_from_qa(
                engine,
                qa,
                &lang,
                listener_id,
                &thought.telemetry.affect,
                thought.telemetry.epistemic_dispersion,
                thought.epoch,
            );
            let is_elaborative_qa = qa.grounded
                && matches!(
                    qa.kind,
                    crate::qa::MemoryQueryKind::DefineConcept { .. }
                        | crate::qa::MemoryQueryKind::ConnectConcepts { .. }
                );
            if !is_elaborative_qa || !has_director || engine.is_corpus_study_mode() {
                return PlannedThoughtTrajectory {
                    summary: ThoughtTrajectorySummary {
                        steps_taken: 1,
                        speak_clause_count: usize::from(!base_ir.nodes.is_empty()),
                        ..ThoughtTrajectorySummary::default()
                    },
                    ir: base_ir,
                    last_sketch: None,
                };
            }
            let anchor_vec = blend_clause_anchor(
                engine,
                &qa.target_concept.into_iter().collect::<Vec<_>>(),
                &base_ir.verbatim_spans,
                dim,
            );
            let c0 = PlannedThoughtClause {
                nodes: base_ir.nodes,
                copy_spans: base_ir.verbatim_spans,
                anchor_vec,
            };
            (
                base_ir.speech_act,
                base_ir.expected_polarity,
                base_ir.affect_tone_hint,
                vec![c0],
                true,
                qa.target_concept,
            )
        } else {
            let act = infer_dialogue_act_for_thought(engine, thought, raw_user_text);
            let frame = plan_event_pragmatic_frame(engine, thought, act, raw_user_text, 3);
            let subj_cid = frame
                .primary_subject
                .as_deref()
                .and_then(|s| engine.memory().resolve_lexeme(&lang, s).first().map(|&(c, _)| c))
                .or_else(|| frame.propositions.first().map(|p| p.subject_id));
            let (s_act, exp_pol, tone, clauses, elab) =
                decompose_frame_into_clauses(engine, &frame, listener_id, thought.epoch);
            (s_act, exp_pol, tone, clauses, elab, subj_cid)
        };

    let effective_clause_cap = halting_prefs
        .effective_max_clauses(lang_str, 3.max(active_clauses.len()))
        .max(1);

    // Fast path for bare engines (no DiscourseDirector, single clause, non-ThinkMore steering).
    if !has_director && active_clauses.len() <= 1 {
        let mut nodes = Vec::new();
        let mut verbatim_spans = Vec::new();
        if let Some(c0) = active_clauses.into_iter().next() {
            nodes.extend(c0.nodes);
            for sp in c0.copy_spans {
                push_unique_span_ci(&mut verbatim_spans, &sp);
            }
        }
        let raw_ir = ThoughtIR {
            schema_version: THOUGHT_IR_SCHEMA_VERSION,
            speech_act,
            target_lang: lang,
            listener_id,
            nodes,
            verbatim_spans,
            affect_tone_hint,
            expected_polarity,
            epoch: thought.epoch,
        };
        let ir = unfold_for_listener(
            &raw_ir,
            &MemoryTomUnfoldResolver::new(engine.memory()),
            DEFAULT_UNFOLD_MAX_DEPTH,
        );
        return PlannedThoughtTrajectory {
            summary: ThoughtTrajectorySummary {
                steps_taken: 1,
                speak_clause_count: usize::from(!ir.nodes.is_empty()),
                ..ThoughtTrajectorySummary::default()
            },
            ir,
            last_sketch: None,
        };
    }

    let cached_flat = engine.cached_slots_flat();
    let mut live_slots: Vec<Vec<f32>> = (0..num_slots)
        .map(|i| {
            let start = i * dim;
            let end = start + dim;
            if end <= cached_flat.len() {
                cached_flat[start..end].to_vec()
            } else {
                vec![0.0f32; dim]
            }
        })
        .collect();
    let z_anchor = active_clauses
        .first()
        .and_then(|c| c.anchor_vec.clone())
        .or_else(|| {
            let ws = engine.workspace_summary();
            (ws.len() == dim && l2_norm(ws) > 1e-6).then(|| l2_normalize(ws))
        })
        .or_else(|| {
            live_slots
                .first()
                .filter(|v| v.len() == dim && l2_norm(v) > 1e-6)
                .map(|v| l2_normalize(v))
        })
        .unwrap_or_else(|| vec![0.0f32; dim]);
    let mut z_curr = l2_normalize(&z_anchor);

    let mut summary = ThoughtTrajectorySummary {
        used_director: has_director,
        ..ThoughtTrajectorySummary::default()
    };
    let mut last_sketch: Option<(
        crate::multimodal_monitor::SketchModality,
        neuroaxis_core::SensoryFrame,
    )> = None;
    let mut emitted_nodes: Vec<ThoughtNode> = Vec::new();
    let mut emitted_spans: Vec<String> = Vec::new();
    let mut emitted_clauses = 0usize;
    let mut clause_idx = 0usize;
    let mut consecutive_think = 0usize;

    for step in 0..crate::discourse_director::DISCOURSE_DIRECTOR_MAX_HORIZON {
        if clause_idx >= active_clauses.len()
            && !(has_director && can_elaborate && emitted_clauses < effective_clause_cap)
        {
            break;
        }
        if emitted_clauses >= effective_clause_cap {
            summary.halted_by_yield = true;
            break;
        }
        summary.steps_taken = summary.steps_taken.saturating_add(1);

        let (z_pred, mut action) = if let Some(dir) = engine.discourse_director() {
            let dir_slots = dir.num_slots();
            let dir_dim = dir.dim();
            let mut flat = vec![0.0f32; dir_slots * dir_dim];
            for s in 0..dir_slots.min(live_slots.len()) {
                let n = dir_dim.min(live_slots[s].len());
                flat[s * dir_dim..s * dir_dim + n].copy_from_slice(&live_slots[s][..n]);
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
            dir.predict_step(&flat, &zc, &za, step, engine.device())
                .map(|(zp, _, probs)| {
                    let steered = halting_prefs.apply_to_action_probs(
                        lang_str,
                        step,
                        emitted_clauses,
                        probs,
                    );
                    (zp, steered)
                })
                .unwrap_or((z_curr.clone(), crate::discourse_director::DirectorAction::SpeakClause))
        } else {
            let probs = [0.05, 0.70, 0.25];
            let steered =
                halting_prefs.apply_to_action_probs(lang_str, step, emitted_clauses, probs);
            (z_curr.clone(), steered)
        };

        if action == crate::discourse_director::DirectorAction::ThinkMore
            && consecutive_think >= crate::discourse_director::DISCOURSE_DIRECTOR_MAX_THINK_CONSECUTIVE
        {
            action = crate::discourse_director::DirectorAction::SpeakClause;
        }
        if action == crate::discourse_director::DirectorAction::Yield && emitted_clauses == 0 {
            action = crate::discourse_director::DirectorAction::SpeakClause;
        }

        match action {
            crate::discourse_director::DirectorAction::ThinkMore => {
                consecutive_think += 1;
                summary.think_more_count = summary.think_more_count.saturating_add(1);
                for s in live_slots.iter_mut().take(2) {
                    for (d, x) in s.iter_mut().enumerate() {
                        if let Some(&zp) = z_pred.get(d) {
                            *x = 0.85 * *x + 0.15 * zp;
                        }
                    }
                }
                // Read-only Cortex <-> Hippocampus recall around `z_pred` (`M109`).
                let mut recalled_emb: Option<Vec<f32>> = None;
                let hits = engine.recall_semantic_readonly(&z_pred, 3, 0.15);
                if let Some(&(cid, _sim)) = hits.first() {
                    let canon = engine.memory().canonical_id(cid);
                    if let Some(emb) = engine.memory().concept_embedding(canon) {
                        if l2_norm(emb) > 1e-6 {
                            recalled_emb = Some(l2_normalize(emb));
                        }
                    }
                    if can_elaborate
                        && active_clauses.len() < effective_clause_cap
                        && clause_idx + 1 >= active_clauses.len()
                    {
                        let mut used_spans = emitted_spans.clone();
                        for c in &active_clauses {
                            for sp in &c.copy_spans {
                                push_unique_span_ci(&mut used_spans, sp);
                            }
                        }
                        if let Some(extra) = try_recall_novel_elaboration_clause(
                            engine,
                            &lang,
                            primary_subj_cid,
                            canon,
                            &used_spans,
                        ) {
                            active_clauses.push(extra);
                            summary.dynamic_elaborations =
                                summary.dynamic_elaborations.saturating_add(1);
                        }
                    }
                }
                // M124-6: Read-only deliberative mental sketch inside `ThinkMore`.
                // Hard-blocked in latent rollouts (`false` here), cooldown-gated, OutputRouter-gated,
                // and strictly quarantined (`is_imagination == true`) with compile-time `&CognitiveEngine`.
                if let Some(pad) = sketchpad_opt.as_deref_mut() {
                    let has_local = sketch_renderer_opt.is_some();
                    let has_engine = engine.has_think_more_sketch_renderer();
                    if has_local || has_engine {
                        let slots_flat: Vec<f32> = live_slots.iter().flatten().copied().collect();
                        let empty_decision = || {
                            crate::multimodal_monitor::MultimodalMonitorDecision {
                                winner: None,
                                scores: Vec::new(),
                                candidates_evaluated: 0,
                                rejected: true,
                                elapsed_ms: 0.0,
                            }
                        };
                        let sketch_res = engine.maybe_deliberative_mental_sketch_readonly(
                            pad,
                            thought.epoch,
                            thought.telemetry.epistemic_dispersion,
                            false,
                            &z_pred,
                            |modality| {
                                if let Some(renderer) = sketch_renderer_opt.as_deref_mut() {
                                    renderer(modality, &slots_flat, &z_pred, thought.epoch)
                                } else {
                                    engine
                                        .invoke_think_more_sketch_renderer(
                                            modality,
                                            &slots_flat,
                                            &z_pred,
                                            thought.epoch,
                                        )
                                        .unwrap_or_else(empty_decision)
                                }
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
                                summary.sketches_accepted =
                                    summary.sketches_accepted.saturating_add(1);
                                last_sketch = Some((modality, frame.clone()));
                                let sketch_vec = hits
                                    .first()
                                    .and_then(|(cid, _, _)| {
                                        engine
                                            .memory()
                                            .concept_embedding(engine.memory().canonical_id(*cid))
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
                if l2_norm(&z_pred) > 1e-6 {
                    z_curr = l2_normalize(&z_pred);
                }
            }
            crate::discourse_director::DirectorAction::SpeakClause => {
                consecutive_think = 0;
                if clause_idx >= active_clauses.len()
                    && can_elaborate
                    && emitted_clauses < effective_clause_cap
                {
                    let hits = engine.recall_semantic_readonly(&z_pred, 3, 0.15);
                    if let Some(&(cid, _)) = hits.first() {
                        let canon = engine.memory().canonical_id(cid);
                        let mut used_spans = emitted_spans.clone();
                        for c in &active_clauses {
                            for sp in &c.copy_spans {
                                push_unique_span_ci(&mut used_spans, sp);
                            }
                        }
                        if let Some(extra) = try_recall_novel_elaboration_clause(
                            engine,
                            &lang,
                            primary_subj_cid,
                            canon,
                            &used_spans,
                        ) {
                            active_clauses.push(extra);
                            summary.dynamic_elaborations =
                                summary.dynamic_elaborations.saturating_add(1);
                        }
                    }
                }
                if clause_idx >= active_clauses.len() {
                    break;
                }
                let cl = active_clauses[clause_idx].clone();
                emitted_nodes.extend(cl.nodes);
                for sp in cl.copy_spans {
                    push_unique_span_ci(&mut emitted_spans, &sp);
                }
                let zen = cl
                    .anchor_vec
                    .filter(|v| v.len() == dim && l2_norm(v) > 1e-6)
                    .map(|v| l2_normalize(&v))
                    .unwrap_or_else(|| {
                        if z_pred.len() == dim && l2_norm(&z_pred) > 1e-6 {
                            l2_normalize(&z_pred)
                        } else {
                            z_curr.clone()
                        }
                    });
                crate::discourse_director::advance_clause_slots_quarantined(
                    &mut live_slots,
                    &zen,
                    Some(engine.model()),
                    engine.device(),
                );
                z_curr = zen;
                summary.reanchored_count = summary.reanchored_count.saturating_add(1);
                summary.speak_clause_count = summary.speak_clause_count.saturating_add(1);
                emitted_clauses += 1;
                clause_idx += 1;
            }
            crate::discourse_director::DirectorAction::Yield => {
                summary.halted_by_yield = true;
                break;
            }
        }
    }

    let raw_ir = ThoughtIR {
        schema_version: THOUGHT_IR_SCHEMA_VERSION,
        speech_act,
        target_lang: lang,
        listener_id,
        nodes: emitted_nodes,
        verbatim_spans: emitted_spans,
        affect_tone_hint,
        expected_polarity,
        epoch: thought.epoch,
    };
    let ir = unfold_for_listener(
        &raw_ir,
        &MemoryTomUnfoldResolver::new(engine.memory()),
        DEFAULT_UNFOLD_MAX_DEPTH,
    );
    PlannedThoughtTrajectory {
        ir,
        summary,
        last_sketch,
    }
}

pub fn build_thought_ir_for_thought(
    engine: &CognitiveEngine,
    thought: &ThoughtState,
    raw_user_text: &str,
    listener_id: Option<ConceptId>,
) -> ThoughtIR {
    plan_thought_ir_trajectory_for_thought(engine, thought, raw_user_text, listener_id, None, None)
        .ir
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::WorkspaceConfig;
    use neuroaxis_core::deterministic_unit_vec;
    use neuroaxis_core::{LanguageTag, RuntimeMemoryStats, SemanticCategory};
    use neuroaxis_memory::AssociativeMemory;

    #[test]
    fn m103_preverbal_planner_selects_non_redundant_multiclause_and_falls_back_single_fact() {
        let device = burn::prelude::Device::flex();
        let dim = 64;
        let lang = LanguageTag::new("en");
        let mut mem = AssociativeMemory::new(dim);

        let subj = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(1, dim),
                None,
                0,
            )
            .expect("subj");
        mem.bind_lexeme_hebbian("falcon", lang.clone(), subj, 0.95);
        mem.set_canonical_label(subj, lang.clone(), "falcon");

        let raptor = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(2, dim),
                None,
                0,
            )
            .expect("raptor");
        mem.bind_lexeme_hebbian("raptor", lang.clone(), raptor, 0.95);
        mem.set_canonical_label(raptor, lang.clone(), "raptor");
        mem.learn_relation_with_source_status(
            subj,
            SemanticRelationKind::Hypernym,
            raptor,
            0.95,
            0,
            RelationSource::HumanDirect,
        );

        let swift = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Adjective,
                None,
                deterministic_unit_vec(3, dim),
                None,
                0,
            )
            .expect("swift");
        mem.bind_lexeme_hebbian("swift", lang.clone(), swift, 0.95);
        mem.set_canonical_label(swift, lang.clone(), "swift");
        mem.learn_relation_with_source_status(
            subj,
            SemanticRelationKind::HasProperty,
            swift,
            0.90,
            0,
            RelationSource::HumanDirect,
        );

        let cliff = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(4, dim),
                None,
                0,
            )
            .expect("cliff");
        mem.bind_lexeme_hebbian("cliff", lang.clone(), cliff, 0.95);
        mem.set_canonical_label(cliff, lang.clone(), "cliff");
        mem.learn_relation_with_source_status(
            subj,
            SemanticRelationKind::LocatedIn,
            cliff,
            0.85,
            0,
            RelationSource::HumanDirect,
        );

        // Single-fact control concept
        let cedar = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(5, dim),
                None,
                0,
            )
            .expect("cedar");
        mem.bind_lexeme_hebbian("cedar", lang.clone(), cedar, 0.95);
        mem.set_canonical_label(cedar, lang.clone(), "cedar");
        let conifer = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(6, dim),
                None,
                0,
            )
            .expect("conifer");
        mem.bind_lexeme_hebbian("conifer", lang.clone(), conifer, 0.95);
        mem.set_canonical_label(conifer, lang.clone(), "conifer");
        mem.learn_relation_with_source_status(
            cedar,
            SemanticRelationKind::Hypernym,
            conifer,
            0.95,
            0,
            RelationSource::HumanDirect,
        );

        let wcfg = WorkspaceConfig {
            dim,
            ..WorkspaceConfig::default()
        };
        let model = crate::model::WorkspaceModel::new(&wcfg, &device);
        let engine = CognitiveEngine::new(model, mem, wcfg, device);

        let tel = neuroaxis_core::EpochTelemetry {
            epoch: 1,
            input_summary: "What is a falcon?".to_string(),
            active_concepts: vec![(subj, "falcon".to_string(), 1.0)],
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
            actions: Vec::new(),
        };
        let thought = ThoughtState {
            epoch: 1,
            elapsed_ms: 0,
            step_latency_ms: 0.0,
            preferred_lang: lang.clone(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: 0,
            context_state: vec![0.0; dim],
            telemetry: tel.clone(),
            memory_stats: RuntimeMemoryStats::default(),
        };

        let plan = plan_preverbal_propositions(&engine, &thought, DialogueAct::Query, "What is a falcon?", 3);
        assert_eq!(plan.propositions.len(), 3);
        assert_eq!(plan.propositions[0].role, ClauseRole::Definition);
        assert_eq!(plan.propositions[0].object_span.as_deref(), Some("raptor"));
        assert_eq!(plan.propositions[1].role, ClauseRole::DistinguishingProperty);
        assert_eq!(plan.propositions[1].object_span.as_deref(), Some("swift"));
        assert_eq!(plan.propositions[2].role, ClauseRole::RelationDetail);
        assert_eq!(plan.propositions[2].object_span.as_deref(), Some("cliff"));

        // Clarify act must not trigger multi-clause planning.
        let clar = plan_preverbal_propositions(&engine, &thought, DialogueAct::Clarify, "What?", 3);
        assert!(clar.propositions.is_empty());

        // Single-fact subject falls back cleanly (< 2 propositions).
        let mut tel_single = tel;
        tel_single.active_concepts = vec![(cedar, "cedar".to_string(), 1.0)];
        let thought_single = ThoughtState {
            telemetry: tel_single,
            ..thought
        };
        let single_plan = plan_preverbal_propositions(&engine, &thought_single, DialogueAct::Query, "What is a cedar?", 3);
        assert!(single_plan.propositions.is_empty());
    }

    #[test]
    fn m108_event_pragmatic_frame_routes_social_and_causal_moves() {
        let device = burn::prelude::Device::flex();
        let dim = 64;
        let lang = LanguageTag::new("en");
        let mut mem = AssociativeMemory::new(dim);
        let monsoon = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("Monsoon".into()),
                deterministic_unit_vec(101, dim),
                None,
                0,
            )
            .expect("monsoon");
        let mudslide = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("Mudslide".into()),
                deterministic_unit_vec(202, dim),
                None,
                0,
            )
            .expect("mudslide");
        mem.bind_lexeme_hebbian("monsoon", lang.clone(), monsoon, 0.95);
        mem.set_canonical_label(monsoon, lang.clone(), "monsoon");
        mem.bind_lexeme_hebbian("mudslide", lang.clone(), mudslide, 0.95);
        mem.set_canonical_label(mudslide, lang.clone(), "mudslide");
        mem.learn_relation_with_source_status(
            monsoon,
            SemanticRelationKind::Causes,
            mudslide,
            0.95,
            0,
            RelationSource::HumanDirect,
        );

        let wcfg = WorkspaceConfig {
            dim,
            ..WorkspaceConfig::default()
        };
        let model = crate::model::WorkspaceModel::new(&wcfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, wcfg, device);
        let soc_tel = engine
            .step_with_source(
                neuroaxis_core::SensoryInput::Utterance {
                    lang: lang.clone(),
                    text: "Hello! How are you feeling today?".into(),
                },
                RelationSource::HumanDirect,
            )
            .expect("social step");
        let soc_thought = ThoughtState {
            epoch: soc_tel.epoch,
            elapsed_ms: 0,
            step_latency_ms: 0.0,
            preferred_lang: lang.clone(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: 0,
            context_state: vec![0.0; dim],
            telemetry: soc_tel,
            memory_stats: RuntimeMemoryStats::default(),
        };
        let soc_frame = plan_event_pragmatic_frame(
            &engine,
            &soc_thought,
            DialogueAct::Acknowledge,
            "Hello! How are you feeling today?",
            3,
        );
        assert_eq!(soc_frame.move_kind, CommunicativeMove::ExpressAffect);
        assert_eq!(soc_frame.stance, PragmaticStance::Warm);

        let cau_tel = engine
            .step_with_source(
                neuroaxis_core::SensoryInput::Utterance {
                    lang: lang.clone(),
                    text: "What causes mudslide?".into(),
                },
                RelationSource::HumanDirect,
            )
            .expect("causal step");
        let cau_thought = ThoughtState {
            epoch: cau_tel.epoch,
            elapsed_ms: 0,
            step_latency_ms: 0.0,
            preferred_lang: lang.clone(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: 0,
            context_state: vec![0.0; dim],
            telemetry: cau_tel,
            memory_stats: RuntimeMemoryStats::default(),
        };
        let cau_frame = plan_event_pragmatic_frame(
            &engine,
            &cau_thought,
            DialogueAct::Query,
            "What causes mudslide?",
            3,
        );
        assert_eq!(cau_frame.move_kind, CommunicativeMove::ExplainCause);
        assert_eq!(cau_frame.causal_source.as_deref(), Some("monsoon"));
        assert_eq!(cau_frame.causal_target.as_deref(), Some("mudslide"));
        assert_eq!(cau_frame.predicate_label.as_deref(), Some("causes"));
        assert_eq!(cau_frame.tense, EventTense::Timeless);
        assert!(matches!(
            cau_frame.nested.as_deref(),
            Some(NestedProposition::CausalLink { posterior_strength, .. }) if *posterior_strength > 0.0
        ));
    }

    #[test]
    fn m124_7_invariant1_pragmatic_cues_polarity_and_reconcile_belief_zero_hardcoded() {
        use crate::grammar_rules::{GrammarRuleKind, GrammarRuleStore};
        use crate::qa::{MemoryQaResult, MemoryQueryKind};

        // 1. Empty GrammarRuleStore has zero hardcoded pragmatic cues or reconcile_belief phrases.
        let empty = GrammarRuleStore::new_empty();
        for tag in ["en", "pt", "es", "de", "fr"] {
            let l = LanguageTag::new(tag);
            assert!(!empty.is_social_or_greeting(&l, "hello how are you"));
            assert!(!empty.is_wellbeing_query(&l, "how are you"));
            assert!(!empty.is_followup_elaborate(&l, "tell me more"));
            assert!(empty.status_phrase(&l, "reconcile_belief").is_none());
        }

        // 2. Teach a 5th language ("fr") online via declarative rules only (zero Rust hardcoding).
        let fr = LanguageTag::new("fr");
        let mut fr_rules = GrammarRuleStore::new_empty();
        fr_rules.add_rule(
            fr.clone(),
            GrammarRuleKind::PragmaticCueRule {
                phrase: "bonjour".to_string(),
                intent: "social_greeting".to_string(),
            },
            1,
        );
        fr_rules.add_rule(
            fr.clone(),
            GrammarRuleKind::PragmaticCueRule {
                phrase: "comment ça va".to_string(),
                intent: "wellbeing_query".to_string(),
            },
            1,
        );
        fr_rules.add_rule(
            fr.clone(),
            GrammarRuleKind::StatusPhraseRule {
                key: "reconcile_belief".to_string(),
                template: "Tu pensais que {subj} était {believed}, mais c'est {truth}.".to_string(),
            },
            1,
        );
        assert!(fr_rules.is_social_or_greeting(&fr, "Bonjour!"));
        assert!(fr_rules.is_wellbeing_query(&fr, "Comment ça va?"));
        assert_eq!(
            fr_rules.status_phrase(&fr, "reconcile_belief"),
            Some("Tu pensais que {subj} était {believed}, mais c'est {truth}.")
        );

        // 3. Wernicke Acknowledge triggers ExpressAffect on an unseen language without hardcoded words.
        let device = burn::prelude::Device::flex();
        let dim = 32usize;
        let wcfg = WorkspaceConfig { dim, ..WorkspaceConfig::default() };
        let mem = AssociativeMemory::new(dim);
        let mut engine = CognitiveEngine::new(
            crate::model::WorkspaceModel::new(&wcfg, &device),
            mem,
            wcfg,
            device,
        );
        *engine.grammar_rules_mut() = GrammarRuleStore::new_empty();
        let thought = ThoughtState {
            epoch: 1,
            elapsed_ms: 0,
            step_latency_ms: 0.0,
            preferred_lang: fr.clone(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: 0,
            context_state: vec![0.0; dim],
            telemetry: neuroaxis_core::EpochTelemetry {
                epoch: 1,
                input_summary: "Bonjour! Comment ça va?".to_string(),
                active_concepts: Vec::new(),
                recalled_associations: Vec::new(),
                workspace_energy: 0.0,
                slot_energies: Vec::new(),
                prediction_surprise: 0.0,
                active_specialists: Vec::new(),
                active_dynamic_specialists: Vec::new(),
                policy_probs: [
                    (neuroaxis_core::PolicyActionKind::InternalRuminate, 0.1),
                    (neuroaxis_core::PolicyActionKind::FocusAssociation, 0.1),
                    (neuroaxis_core::PolicyActionKind::StoreEpisode, 0.1),
                    (neuroaxis_core::PolicyActionKind::EmitConceptualResponse, 0.7),
                ],
                free_energy: 0.0,
                epistemic_dispersion: 0.1,
                elapsed_dt_secs: 0.1,
                subjective_time_density: 1.0,
                timestamp_unix_secs: 0,
                router_gates: Vec::new(),
                is_inner_voice: false,
                is_imagination: false,
                affect: neuroaxis_core::AffectSnapshot::default(),
                thought_ir: None,
                actions: Vec::new(),
            },
            memory_stats: RuntimeMemoryStats::default(),
        };
        let fr_frame = plan_event_pragmatic_frame(
            &engine,
            &thought,
            DialogueAct::Acknowledge,
            "Bonjour! Comment ça va?",
            2,
        );
        assert_eq!(fr_frame.move_kind, CommunicativeMove::ExpressAffect);

        // 4. VerifyPolarity reads `MemoryQaResult.polarity` directly (independent of answer text prefix!).
        engine.set_last_qa_result_for_test(Some(MemoryQaResult {
            kind: MemoryQueryKind::VerifyYesNoRelation {
                subject_surface: "chat".to_string(),
                subject: None,
                target_surface: "oiseau".to_string(),
                target: None,
            },
            answer: "zzz arbitrary non-english text".to_string(),
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: true,
            polarity: Some(false),
        }));
        let pol_frame = plan_event_pragmatic_frame(
            &engine,
            &thought,
            DialogueAct::Query,
            "Est-ce que le chat est un oiseau?",
            2,
        );
        assert_eq!(pol_frame.move_kind, CommunicativeMove::VerifyPolarity);
        assert_eq!(pol_frame.polarity, Some(false));
        assert!(pol_frame.negated);
        assert_eq!(pol_frame.stance, PragmaticStance::Negative);

        // 5. `merge_missing_multilingual_dialogue_rules` never injects L3 rules into empty or EN/PT-only stores.
        let mut en_pt = GrammarRuleStore::with_seeded_en_pt_defaults();
        assert_eq!(en_pt.merge_missing_multilingual_dialogue_rules(), 0);
        assert!(en_pt.rules_for_lang(&LanguageTag::new("es")).is_empty());
        assert!(en_pt.rules_for_lang(&LanguageTag::new("de")).is_empty());
    }

    #[test]
    fn m125_1_thought_ir_builds_qa_causal_belief_revision_abstention_and_plan() {
        let device = burn::prelude::Device::flex();
        let dim = 64;
        let lang = LanguageTag::en();
        let mut mem = AssociativeMemory::new(dim);
        let add_word = |mem: &mut AssociativeMemory,
                        word: &str,
                        pos: PartOfSpeech,
                        cat: SemanticCategory,
                        seed: u64|
         -> ConceptId {
            let cid = mem
                .insert_concept(cat, pos, None, deterministic_unit_vec(seed, dim), None, 0)
                .expect("concept");
            mem.bind_lexeme_hebbian(word, lang.clone(), cid, 0.95);
            mem.set_canonical_label(cid, lang.clone(), word);
            cid
        };
        let rain = add_word(&mut mem, "rain", PartOfSpeech::Noun, SemanticCategory::PhysicalObject, 101);
        let wet = add_word(&mut mem, "wet_ground", PartOfSpeech::Noun, SemanticCategory::PhysicalObject, 102);
        let pick = add_word(&mut mem, "pick_up", PartOfSpeech::Verb, SemanticCategory::Action, 103);
        let cube = add_word(&mut mem, "cube", PartOfSpeech::Noun, SemanticCategory::PhysicalObject, 104);
        let wcfg = WorkspaceConfig {
            dim,
            ..WorkspaceConfig::default()
        };
        let model = crate::model::WorkspaceModel::new(&wcfg, &device);
        let engine = CognitiveEngine::new(model, mem, wcfg, device);
        let aff = AffectSnapshot::default();

        // 1. Grounded causal Q&A.
        let causal_qa = crate::qa::MemoryQaResult {
            kind: crate::qa::MemoryQueryKind::WhyCauses {
                surface: "wet ground".to_string(),
                target: Some(wet),
            },
            answer: "Rain causes wet ground.".to_string(),
            active_concepts: vec![(rain, 0.9), (wet, 0.8)],
            target_concept: Some(wet),
            grounded: true,
            polarity: None,
        };
        let ir_causal = build_thought_ir_from_qa(&engine, &causal_qa, &lang, None, &aff, 0.1, 1);
        assert_eq!(ir_causal.speech_act, ThoughtSpeechAct::ExplainCause);
        assert!(!ir_causal.has_raw_unnamed_id_leak());
        assert!(ir_causal.to_sexpr().contains("(causal :cause \"rain\""));

        // 2. Abstention on ungrounded Q&A.
        let abstain_qa = crate::qa::MemoryQaResult {
            kind: crate::qa::MemoryQueryKind::DefineConcept {
                surface: "glorb".to_string(),
                target: None,
            },
            answer: "I do not know.".to_string(),
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: false,
            polarity: None,
        };
        let ir_abstain = build_thought_ir_from_qa(&engine, &abstain_qa, &lang, None, &aff, 0.9, 2);
        assert_eq!(ir_abstain.speech_act, ThoughtSpeechAct::Abstain);
        assert!(!ir_abstain.has_raw_unnamed_id_leak());
        assert!(ir_abstain.to_sexpr().contains("(epistemic :known false"));

        // 3. Belief revision frame.
        let mut believed_prop = EventPragmaticFrame::empty(lang.as_str());
        believed_prop.move_kind = CommunicativeMove::ExplainConcept;
        believed_prop.stance = PragmaticStance::Cautious;
        believed_prop.primary_subject = Some("rain".to_string());
        believed_prop.secondary_subject = Some("dry".to_string());
        let mut rev_frame = EventPragmaticFrame::empty(lang.as_str());
        rev_frame.move_kind = CommunicativeMove::ReconcileBelief;
        rev_frame.stance = PragmaticStance::Cautious;
        rev_frame.primary_subject = Some("rain".to_string());
        rev_frame.secondary_subject = Some("wet ground".to_string());
        rev_frame.predicate_label = Some("causes".to_string());
        rev_frame.nested = Some(Box::new(NestedProposition::Belief {
            agent: None,
            agent_label: "alice".to_string(),
            proposition: Box::new(believed_prop),
        }));
        let ir_rev = build_thought_ir_from_frame(&engine, &rev_frame, None, 3);
        assert_eq!(ir_rev.speech_act, ThoughtSpeechAct::ReconcileBelief);
        assert!(!ir_rev.has_raw_unnamed_id_leak());
        assert!(ir_rev.to_sexpr().contains("(contrast :left"));

        // 4. Multi-step symbolic plan.
        let plan_outcome = crate::scientist::SymbolicPlanOutcome {
            solved: true,
            actions: vec![neuroaxis_core::GroundedActionStep {
                action_kind: pick,
                args: vec![cube],
                pre: Vec::new(),
                add: Vec::new(),
                del: Vec::new(),
            }],
            skill_invocations: 0,
            nodes_expanded: 1,
            match_checks: 1,
            total_deliberation_cost: 0.1,
        };
        let ir_plan = build_thought_ir_from_symbolic_plan(&engine, &plan_outcome, &lang, None, 4);
        assert_eq!(ir_plan.speech_act, ThoughtSpeechAct::DescribePlan);
        assert!(!ir_plan.has_raw_unnamed_id_leak());
        assert!(ir_plan.to_sexpr().contains("pick up"));
        assert!(ir_plan.to_sexpr().contains("cube"));
    }

    #[test]
    fn m125_1_tom_gated_unfolding_compresses_for_informed_and_unfolds_for_uninformed() {
        let device = burn::prelude::Device::flex();
        let dim = 64;
        let lang = LanguageTag::en();
        let mut mem = AssociativeMemory::new(dim);

        let add_word = |mem: &mut AssociativeMemory,
                        word: &str,
                        pos: PartOfSpeech,
                        cat: SemanticCategory,
                        seed: u64|
         -> ConceptId {
            let cid = mem
                .insert_concept(cat, pos, None, deterministic_unit_vec(seed, dim), None, 0)
                .expect("concept");
            mem.bind_lexeme_hebbian(word, lang.clone(), cid, 0.95);
            mem.set_canonical_label(cid, lang.clone(), word);
            cid
        };
        let alice = add_word(&mut mem, "alice", PartOfSpeech::Noun, SemanticCategory::LivingBeing, 200);
        let bob = add_word(&mut mem, "bob", PartOfSpeech::Noun, SemanticCategory::LivingBeing, 201);
        let grasp = add_word(&mut mem, "grasp", PartOfSpeech::Verb, SemanticCategory::Action, 202);
        let lift = add_word(&mut mem, "lift", PartOfSpeech::Verb, SemanticCategory::Action, 203);
        let place = add_word(&mut mem, "place", PartOfSpeech::Verb, SemanticCategory::Action, 204);
        let l1_pick = add_word(&mut mem, "pick_cube", PartOfSpeech::Verb, SemanticCategory::Action, 205);
        let l2_stack = add_word(&mut mem, "stack_tower", PartOfSpeech::Verb, SemanticCategory::Action, 206);

        // L1 -> (grasp, lift), L2 -> (L1, place).
        let _ = mem.learn_relation_with_source(
            l1_pick,
            SemanticRelationKind::DependsOn,
            grasp,
            0.95,
            1,
            RelationSource::HumanDirect,
        );
        let _ = mem.learn_relation_with_source(
            l1_pick,
            SemanticRelationKind::DependsOn,
            lift,
            0.95,
            1,
            RelationSource::HumanDirect,
        );
        let _ = mem.learn_relation_with_source(
            l2_stack,
            SemanticRelationKind::DependsOn,
            l1_pick,
            0.95,
            1,
            RelationSource::HumanDirect,
        );
        let _ = mem.learn_relation_with_source(
            l2_stack,
            SemanticRelationKind::DependsOn,
            place,
            0.95,
            1,
            RelationSource::HumanDirect,
        );

        // Alice knows `stack_tower` (`l2_stack`); Bob does not.
        mem.epistemic_state_mut()
            .record_agent_knows_concept(alice, l2_stack);
        mem.epistemic_state_mut()
            .record_agent_lacks_concept(bob, l2_stack);

        let resolver = MemoryTomUnfoldResolver::new(&mem);
        let base_ir = ThoughtIR {
            speech_act: ThoughtSpeechAct::DescribePlan,
            target_lang: lang.clone(),
            listener_id: Some(alice),
            nodes: vec![ThoughtNode::NamedConcept {
                id: l2_stack,
                surface: "stack tower".to_string(),
            }],
            ..Default::default()
        };
        let alice_ir = unfold_for_listener(&base_ir, &resolver, DEFAULT_UNFOLD_MAX_DEPTH);
        assert_eq!(alice_ir.node_count(), 1);
        assert!(matches!(
            alice_ir.nodes.first(),
            Some(ThoughtNode::NamedConcept { id, .. }) if *id == l2_stack
        ));
        assert!(!alice_ir.has_raw_unnamed_id_leak());

        let mut bob_base = base_ir;
        bob_base.listener_id = Some(bob);
        let bob_ir = unfold_for_listener(&bob_base, &resolver, DEFAULT_UNFOLD_MAX_DEPTH);
        assert!(
            bob_ir.node_count() > alice_ir.node_count(),
            "expected Bob's unfolded IR ({}) to be larger than Alice's compressed IR ({})",
            bob_ir.node_count(),
            alice_ir.node_count()
        );
        assert!(!bob_ir.has_raw_unnamed_id_leak());
        let bob_sexpr = bob_ir.to_sexpr();
        assert!(bob_sexpr.contains("(unfold"));
        assert!(bob_sexpr.contains("grasp"));
        assert!(bob_sexpr.contains("lift"));
        assert!(bob_sexpr.contains("place"));

        // Ensure JSON snapshot roundtrip preserves ToM listener vocabulary.
        let snap = mem.epistemic_state().to_snapshot();
        let json = serde_json::to_string(&snap).unwrap();
        let decoded: neuroaxis_memory::EpistemicWorldSnapshot =
            serde_json::from_str(&json).unwrap();
        let restored = neuroaxis_memory::EpistemicWorldState::from_snapshot(decoded);
        assert_eq!(restored.agent_knows_concept(alice, l2_stack), Some(true));
        assert_eq!(restored.agent_knows_concept(bob, l2_stack), Some(false));

        let _ = device;
    }

    #[test]
    fn m125_live_thought_ir_routes_grounded_qa_and_uses_recorded_dialogue_act() {
        let device = burn::prelude::Device::flex();
        let dim = 64;
        let lang = LanguageTag::en();
        let mut mem = AssociativeMemory::new(dim);
        let add_word = |mem: &mut AssociativeMemory,
                        word: &str,
                        pos: PartOfSpeech,
                        cat: SemanticCategory,
                        seed: u64|
         -> ConceptId {
            let cid = mem
                .insert_concept(cat, pos, None, deterministic_unit_vec(seed, dim), None, 0)
                .expect("concept");
            mem.bind_lexeme_hebbian(word, lang.clone(), cid, 0.95);
            mem.set_canonical_label(cid, lang.clone(), word);
            cid
        };
        let granite = add_word(&mut mem, "granite", PartOfSpeech::Noun, SemanticCategory::PhysicalObject, 201);
        let rock = add_word(&mut mem, "rock", PartOfSpeech::Noun, SemanticCategory::PhysicalObject, 202);
        mem.learn_relation_with_source(
            granite,
            SemanticRelationKind::Hypernym,
            rock,
            0.0,
            0,
            RelationSource::HumanDirect,
        );
        let wcfg = WorkspaceConfig {
            dim,
            ..WorkspaceConfig::default()
        };
        let model = crate::model::WorkspaceModel::new(&wcfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, wcfg, device);
        let aff = AffectSnapshot::default();
        let make_thought = |epoch: u64| ThoughtState {
            epoch,
            elapsed_ms: 0,
            step_latency_ms: 0.0,
            preferred_lang: lang.clone(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: 0,
            telemetry: neuroaxis_core::EpochTelemetry {
                epoch,
                input_summary: String::new(),
                active_concepts: Vec::new(),
                recalled_associations: Vec::new(),
                workspace_energy: 0.0,
                slot_energies: Vec::new(),
                prediction_surprise: 0.0,
                active_specialists: Vec::new(),
                active_dynamic_specialists: Vec::new(),
                policy_probs: [
                    (neuroaxis_core::PolicyActionKind::InternalRuminate, 0.1),
                    (neuroaxis_core::PolicyActionKind::FocusAssociation, 0.1),
                    (neuroaxis_core::PolicyActionKind::StoreEpisode, 0.1),
                    (neuroaxis_core::PolicyActionKind::EmitConceptualResponse, 0.7),
                ],
                free_energy: 0.0,
                epistemic_dispersion: 0.1,
                elapsed_dt_secs: 0.1,
                subjective_time_density: 1.0,
                timestamp_unix_secs: 0,
                router_gates: Vec::new(),
                is_inner_voice: false,
                is_imagination: false,
                affect: aff,
                thought_ir: None,
                actions: Vec::new(),
            },
            context_state: Vec::new(),
            memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
        };

        // 1. Grounded DefineConcept QA routes through build_thought_ir_from_qa with Proposition node.
        engine.set_last_qa_result_for_test(Some(crate::qa::MemoryQaResult {
            kind: crate::qa::MemoryQueryKind::DefineConcept {
                surface: "granite".to_string(),
                target: Some(granite),
            },
            answer: "Granite is a rock.".to_string(),
            active_concepts: vec![(granite, 0.9), (rock, 0.8)],
            target_concept: Some(granite),
            grounded: true,
            polarity: None,
        }));
        let ir_def = build_thought_ir_for_thought(&engine, &make_thought(1), "what is granite", None);
        assert_eq!(ir_def.speech_act, ThoughtSpeechAct::Answer);
        assert!(ir_def.to_sexpr().contains("(prop"), "expected Proposition in {}", ir_def.to_sexpr());
        assert!(ir_def.to_sexpr().contains("rock"));

        // 2. Grounded VerifyYesNoRelation routes through build_thought_ir_from_qa as VerifyPolarity.
        engine.set_last_qa_result_for_test(Some(crate::qa::MemoryQaResult {
            kind: crate::qa::MemoryQueryKind::VerifyYesNoRelation {
                subject_surface: "granite".to_string(),
                subject: Some(granite),
                target_surface: "rock".to_string(),
                target: Some(rock),
            },
            answer: "Yes, granite is a rock.".to_string(),
            active_concepts: vec![(granite, 0.9), (rock, 0.8)],
            target_concept: Some(rock),
            grounded: true,
            polarity: Some(true),
        }));
        let ir_vp = build_thought_ir_for_thought(&engine, &make_thought(2), "is granite a rock", None);
        assert_eq!(ir_vp.speech_act, ThoughtSpeechAct::VerifyPolarity);
        assert_eq!(ir_vp.expected_polarity, Some(true));
        assert!(ir_vp.to_sexpr().contains("\"granite\"") && ir_vp.to_sexpr().contains("\"rock\""));

        // 3. Non-QA turn without '?' uses recorded Wernicke/turn DialogueAct instead of ends_with('?').
        engine.set_last_qa_result_for_test(None);
        engine.discourse_memory_mut().record_turn(crate::discourse::DialogueTurn {
            epoch: 3,
            speaker: None,
            is_system: false,
            lang: lang.clone(),
            raw_text: "tell me more".to_string(),
            parsed_act: DialogueAct::FollowUp,
            active_concepts: vec![granite],
            primed_surfaces: Vec::new(),
            last_system_claim: None,
        });
        assert_eq!(
            infer_dialogue_act_for_thought(&engine, &make_thought(3), "tell me more"),
            DialogueAct::FollowUp
        );
    }

    #[test]
    fn m109_thought_ir_trajectory_runs_director_think_more_sketchpad_reanchor_and_yield() {
        use crate::discourse_director::{DiscourseDirector, DiscourseDirectorConfig};
        use crate::multimodal_monitor::{
            MultimodalCandidateScore, MultimodalMonitorDecision, SketchModality,
        };
        use crate::output_router::{HostOutputRouterCache, OutputRouterConfig, OutputRouterModule};
        use neuroaxis_core::DecoderChannelKind;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dev = burn::prelude::Device::flex();
        let dim = 64;
        let lang = LanguageTag::en();
        let mut mem = AssociativeMemory::new(dim);
        let add = |mem: &mut AssociativeMemory, word: &str, seed: u64| -> ConceptId {
            let cid = mem
                .insert_concept(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    None,
                    deterministic_unit_vec(seed, dim),
                    None,
                    0,
                )
                .expect("concept");
            mem.bind_lexeme_hebbian(word, lang.clone(), cid, 0.95);
            mem.set_canonical_label(cid, lang.clone(), word);
            cid
        };
        let granite = add(&mut mem, "granite", 501);
        let rock = add(&mut mem, "rock", 502);
        let hard = add(&mut mem, "hard", 503);
        let quarry = add(&mut mem, "quarry", 504);
        mem.learn_relation_with_source(
            granite,
            SemanticRelationKind::Hypernym,
            rock,
            0.0,
            0,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            granite,
            SemanticRelationKind::HasProperty,
            hard,
            0.0,
            0,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            granite,
            SemanticRelationKind::LocatedIn,
            quarry,
            0.0,
            0,
            RelationSource::HumanDirect,
        );
        let target_z = mem.concept_embedding(granite).expect("granite emb").to_vec();

        let wcfg = WorkspaceConfig {
            dim,
            num_slots: 4,
            ..WorkspaceConfig::default()
        };
        let model = crate::model::WorkspaceModel::new(&wcfg, &dev);
        let mut engine = CognitiveEngine::new(model, mem, wcfg, dev.clone());

        let r_cfg = OutputRouterConfig::for_dim(dim);
        let r_mod = OutputRouterModule::new(&r_cfg, &dev);
        let mut vis_router =
            HostOutputRouterCache::from_module(&r_mod, r_cfg).expect("vis router");
        let mut vis_bias = [0.0f32; neuroaxis_core::NUM_DECODER_CHANNELS];
        vis_bias[DecoderChannelKind::VisualImagination.index()] = 12.0;
        vis_router.head_b_mut_for_test().copy_from_slice(&vis_bias);
        engine.set_output_router(Some(vis_router));

        let mut dir = DiscourseDirector::new(
            &DiscourseDirectorConfig {
                dim,
                num_slots: 4,
                hidden_dim: 32,
                max_horizon: 6,
                num_actions: 3,
            },
            &dev,
        );
        dir.force_action_for_test(0, &dev); // ThinkMore -> hits consecutive cap -> SpeakClause
        engine = engine.with_discourse_director(dir);

        let sketch_calls = Arc::new(AtomicUsize::new(0));
        let calls_cb = Arc::clone(&sketch_calls);
        let tz_cb = target_z.clone();
        engine = engine.with_think_more_sketch_renderer(Box::new(move |modality, _slots, _tz, seed| {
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

        let concepts_before = engine.memory().concept_count();
        let synapses_before = engine.memory().total_synapse_count();
        let episodes_before = engine.memory().episode_count();

        let telemetry = neuroaxis_core::EpochTelemetry {
            epoch: 12,
            input_summary: "granite".to_string(),
            active_concepts: vec![(granite, "granite".to_string(), 1.0)],
            recalled_associations: Vec::new(),
            workspace_energy: 0.5,
            slot_energies: Vec::new(),
            prediction_surprise: 0.2,
            active_specialists: Vec::new(),
            active_dynamic_specialists: Vec::new(),
            policy_probs: [
                (neuroaxis_core::PolicyActionKind::InternalRuminate, 0.1),
                (neuroaxis_core::PolicyActionKind::FocusAssociation, 0.1),
                (neuroaxis_core::PolicyActionKind::StoreEpisode, 0.1),
                (neuroaxis_core::PolicyActionKind::EmitConceptualResponse, 0.7),
            ],
            free_energy: 0.0,
            epistemic_dispersion: 0.75,
            elapsed_dt_secs: 0.1,
            subjective_time_density: 1.0,
            timestamp_unix_secs: 0,
            router_gates: Vec::new(),
            is_inner_voice: false,
            is_imagination: false,
            affect: AffectSnapshot::default(),
            thought_ir: None,
            actions: Vec::new(),
        };

        let planned = engine.build_thought_ir_trajectory(&telemetry, "tell me about granite", None);
        assert!(planned.summary.used_director);
        assert!(planned.summary.think_more_count >= 1);
        assert!(planned.summary.speak_clause_count >= 1);
        assert!(planned.summary.reanchored_count >= 1);
        assert_eq!(planned.summary.sketches_accepted, 1);
        assert_eq!(sketch_calls.load(Ordering::SeqCst), 1);
        let (sk_mod, sk_frame) = planned.last_sketch.expect("accepted sketch");
        assert_eq!(sk_mod, SketchModality::Visual);
        assert!(sk_frame.is_imagination);
        assert!(!planned.ir.has_raw_unnamed_id_leak());
        assert_eq!(engine.last_thought_trajectory(), Some(planned.summary));
        assert_eq!(engine.memory().concept_count(), concepts_before);
        assert_eq!(engine.memory().total_synapse_count(), synapses_before);
        assert_eq!(engine.memory().episode_count(), episodes_before);
    }

    #[test]
    fn m109_thought_ir_halting_prefs_caps_clauses_and_steers_yield() {
        let dev = burn::prelude::Device::flex();
        let dim = 64;
        let lang = LanguageTag::en();
        let mut mem = AssociativeMemory::new(dim);
        let add = |mem: &mut AssociativeMemory, word: &str, seed: u64| -> ConceptId {
            let cid = mem
                .insert_concept(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    None,
                    deterministic_unit_vec(seed, dim),
                    None,
                    0,
                )
                .expect("concept");
            mem.bind_lexeme_hebbian(word, lang.clone(), cid, 0.95);
            mem.set_canonical_label(cid, lang.clone(), word);
            cid
        };
        let basalt = add(&mut mem, "basalt", 601);
        let rock = add(&mut mem, "rock", 602);
        let dark = add(&mut mem, "dark", 603);
        let dense = add(&mut mem, "dense", 604);
        for (rel, tgt) in [
            (SemanticRelationKind::Hypernym, rock),
            (SemanticRelationKind::HasProperty, dark),
            (SemanticRelationKind::HasProperty, dense),
        ] {
            mem.learn_relation_with_source(basalt, rel, tgt, 0.0, 0, RelationSource::HumanDirect);
        }
        let wcfg = WorkspaceConfig {
            dim,
            num_slots: 4,
            ..WorkspaceConfig::default()
        };
        let model = crate::model::WorkspaceModel::new(&wcfg, &dev);
        let mut engine = CognitiveEngine::new(model, mem, wcfg, dev);
        engine
            .style_recast_state_mut()
            .halting_prefs
            .apply_mode("en", crate::style_consolidation::HaltingStyleMode::Detailed);

        let telemetry = neuroaxis_core::EpochTelemetry {
            epoch: 20,
            input_summary: "basalt".to_string(),
            active_concepts: vec![(basalt, "basalt".to_string(), 1.0)],
            recalled_associations: Vec::new(),
            workspace_energy: 0.5,
            slot_energies: Vec::new(),
            prediction_surprise: 0.1,
            active_specialists: Vec::new(),
            active_dynamic_specialists: Vec::new(),
            policy_probs: [
                (neuroaxis_core::PolicyActionKind::InternalRuminate, 0.1),
                (neuroaxis_core::PolicyActionKind::FocusAssociation, 0.1),
                (neuroaxis_core::PolicyActionKind::StoreEpisode, 0.1),
                (neuroaxis_core::PolicyActionKind::EmitConceptualResponse, 0.7),
            ],
            free_energy: 0.0,
            epistemic_dispersion: 0.1,
            elapsed_dt_secs: 0.1,
            subjective_time_density: 1.0,
            timestamp_unix_secs: 0,
            router_gates: Vec::new(),
            is_inner_voice: false,
            is_imagination: false,
            affect: AffectSnapshot::default(),
            thought_ir: None,
            actions: Vec::new(),
        };
        let detailed = engine.build_thought_ir_trajectory(&telemetry, "tell me about basalt", None);
        assert!(
            detailed.summary.speak_clause_count >= 2,
            "expected Detailed mode to emit >=2 clauses, got {:?}",
            detailed.summary
        );
        assert!(detailed.ir.nodes.len() >= 2);
        assert!(!detailed.ir.has_raw_unnamed_id_leak());

        engine
            .style_recast_state_mut()
            .halting_prefs
            .apply_mode("en", crate::style_consolidation::HaltingStyleMode::Concise);
        let concise = engine.build_thought_ir_trajectory(&telemetry, "tell me about basalt", None);
        assert_eq!(concise.summary.speak_clause_count, 1);
        assert!(concise.summary.halted_by_yield);
        assert_eq!(concise.ir.nodes.len(), 1);
        assert!(!concise.ir.has_raw_unnamed_id_leak());
    }
}
