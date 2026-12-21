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
}
