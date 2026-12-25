//! Milestone 103 (`DIALOGUE-7`): Preverbal Multi-Proposition Discourse Planner.
//!
//! Selects `2`–`3` non-redundant, grounded propositions per turn from `AssociativeMemory`
//! and the active global workspace (`[Definition, DistinguishingProperty, RelationDetail]`),
//! ranked by `HumanDirect` provenance, relation weight, workspace relevance, active-topic
//! similarity, and novelty against the user prompt / previous system claim.

use std::collections::HashSet;

use neuroaxis_core::{
    ConceptId, PartOfSpeech, SemanticRelationKind, ThoughtState, cosine_similarity, l2_norm,
};
use neuroaxis_memory::RelationSource;

use crate::construction_bank::ClauseRole;
use crate::discourse::DialogueAct;
use crate::engine::CognitiveEngine;
use crate::vocoder_pipeline::is_closed_class_or_modal_span;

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
}
