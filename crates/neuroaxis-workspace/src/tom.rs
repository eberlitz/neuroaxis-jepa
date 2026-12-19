//! Theory of Mind (`ToM`) utterance ingestion, perspective-scoped Q&A, non-verbal embodied
//! Bayesian inverse planning (`BToM`), and metacognitive [`SelfModel`] gating (`M62`, `R-097`,
//! `R-114`–`R-122`).

use neuroaxis_core::{
    BeliefScope, ConceptId, KnowDoAbstain, LanguageTag, MetacognitiveDecision, PartOfSpeech,
    SelfModel, SemanticCategory, SemanticRelationKind, deterministic_unit_vec, normalize_token,
    stable_hash,
};
use neuroaxis_memory::{AssociativeMemory, RelationSource};

/// Structured answer returned by [`try_answer_tom_query`].
#[derive(Debug, Clone, PartialEq)]
pub struct TomQueryAnswer {
    pub scope: BeliefScope,
    pub answer_concept: Option<ConceptId>,
    pub answer_surface: String,
    pub decision: MetacognitiveDecision,
    pub uncertainty: f32,
    pub conflict_detected: bool,
}

/// Output of non-verbal embodied Bayesian inverse-planning inference (`R-116`, `R-117`).
#[derive(Debug, Clone, PartialEq)]
pub struct BtomInference {
    pub inferred_container: ConceptId,
    pub posterior_prob: f32,
    pub normalized_entropy: f32,
}

fn clean_entity_phrase(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != ' ');
    let words: Vec<&str> = trimmed
        .split_whitespace()
        .filter(|w| {
            let low = w.to_lowercase();
            !matches!(
                low.as_str(),
                "the" | "a" | "an" | "o" | "os" | "as" | "um" | "uma" | "transparent" | "glass" | "clear"
            )
        })
        .collect();
    let joined = if words.is_empty() {
        trimmed.to_lowercase()
    } else {
        words.join("_").to_lowercase()
    };
    normalize_token(&joined)
}

fn contains_transparency_cue(raw: &str) -> bool {
    let low = raw.to_lowercase();
    low.contains("transparent") || low.contains("glass") || low.contains("clear")
}

/// Resolves an existing concept for `raw` in `lang`, or creates & binds a deterministic concept
/// without hardcoding any entity vocabulary.
pub fn ensure_epistemic_concept(
    memory: &mut AssociativeMemory,
    lang: &LanguageTag,
    raw: &str,
    category: SemanticCategory,
    epoch: u64,
) -> Option<ConceptId> {
    let norm = clean_entity_phrase(raw);
    if norm.is_empty() {
        return None;
    }
    if let Some(entries) = memory.lookup_lexeme(lang, &norm) {
        if let Some((cid, _)) = entries.first() {
            return Some(memory.canonical_id(*cid));
        }
    }
    let emb = deterministic_unit_vec(stable_hash(format!("epistemic:{norm}").as_bytes()), memory.dim());
    let cid = memory
        .insert_concept(category, PartOfSpeech::Noun, None, emb, None, epoch)
        .ok()?;
    let _ = memory.bind_lexeme_hebbian(&norm, lang.clone(), cid, 0.90);
    Some(cid)
}

fn lookup_epistemic_concept(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    raw: &str,
) -> Option<ConceptId> {
    let norm = clean_entity_phrase(raw);
    if norm.is_empty() {
        return None;
    }
    memory
        .lookup_lexeme(lang, &norm)
        .and_then(|v| v.first().map(|(cid, _)| memory.canonical_id(*cid)))
}

fn has_conflicting_dictionary_relation(
    memory: &AssociativeMemory,
    subject: ConceptId,
    relation: SemanticRelationKind,
    claimed_target: ConceptId,
) -> bool {
    memory.relations().iter().any(|r| {
        memory.canonical_id(r.subject) == subject
            && r.relation == relation
            && r.source == RelationSource::Dictionary
            && r.is_confirmed()
            && memory.canonical_id(r.target) != claimed_target
    })
}

/// Parses and ingests a multi-agent epistemic event sentence into `memory.epistemic_state_mut()`
/// (`DEL` enter/exit/co-presence/move/peek/transparency/testimony/ground-truth).
///
/// Returns `true` if `text` matched an epistemic event pattern and updated `EpistemicWorldState`.
pub fn ingest_epistemic_sentence(
    memory: &mut AssociativeMemory,
    lang: &LanguageTag,
    text: &str,
    epoch: u64,
) -> bool {
    let trimmed = text.trim().trim_end_matches(['.', '!', '?']).trim();
    if trimmed.is_empty() {
        return false;
    }
    let low = trimmed.to_lowercase();

    // 1. Direct ground-truth observation: "actually <S> is [in] <T>" / "direct observation: <S> is [in] <T>"
    for prefix in ["actually ", "in fact ", "direct observation: ", "direct observation "] {
        if let Some(rest) = low.strip_prefix(prefix) {
            if let Some((s_raw, t_raw)) = rest.split_once(" is in ") {
                if let (Some(s), Some(t)) = (
                    ensure_epistemic_concept(memory, lang, s_raw, SemanticCategory::PhysicalObject, epoch),
                    ensure_epistemic_concept(memory, lang, t_raw, SemanticCategory::Location, epoch),
                ) {
                    memory
                        .epistemic_state_mut()
                        .verify_ground_truth(s, SemanticRelationKind::LocatedIn, t, epoch);
                    return true;
                }
            } else if let Some((s_raw, t_raw)) = rest.split_once(" is ") {
                if let (Some(s), Some(t)) = (
                    ensure_epistemic_concept(memory, lang, s_raw, SemanticCategory::PhysicalObject, epoch),
                    ensure_epistemic_concept(memory, lang, t_raw, SemanticCategory::Property, epoch),
                ) {
                    memory
                        .epistemic_state_mut()
                        .verify_ground_truth(s, SemanticRelationKind::HasProperty, t, epoch);
                    return true;
                }
            }
        }
    }

    // 2. Inter-agent testimony: "<A> told/informed <B> that <obj> is in <container>"
    for verb in [" told ", " informed "] {
        if let Some((a_raw, after_v)) = low.split_once(verb) {
            if let Some((b_raw, clause)) = after_v.split_once(" that ") {
                if let Some((s_raw, t_raw)) = clause.split_once(" is in ") {
                    if let (Some(a), Some(b), Some(s), Some(t)) = (
                        ensure_epistemic_concept(memory, lang, a_raw, SemanticCategory::LivingBeing, epoch),
                        ensure_epistemic_concept(memory, lang, b_raw, SemanticCategory::LivingBeing, epoch),
                        ensure_epistemic_concept(memory, lang, s_raw, SemanticCategory::PhysicalObject, epoch),
                        ensure_epistemic_concept(memory, lang, t_raw, SemanticCategory::Location, epoch),
                    ) {
                        memory.epistemic_state_mut().observe_testimony(
                            a,
                            Some(b),
                            s,
                            SemanticRelationKind::LocatedIn,
                            t,
                            epoch,
                            false,
                        );
                        return true;
                    }
                } else if let Some((s_raw, t_raw)) = clause.split_once(" is ") {
                    if let (Some(a), Some(b), Some(s), Some(t)) = (
                        ensure_epistemic_concept(memory, lang, a_raw, SemanticCategory::LivingBeing, epoch),
                        ensure_epistemic_concept(memory, lang, b_raw, SemanticCategory::LivingBeing, epoch),
                        ensure_epistemic_concept(memory, lang, s_raw, SemanticCategory::PhysicalObject, epoch),
                        ensure_epistemic_concept(memory, lang, t_raw, SemanticCategory::Property, epoch),
                    ) {
                        memory.epistemic_state_mut().observe_testimony(
                            a,
                            Some(b),
                            s,
                            SemanticRelationKind::HasProperty,
                            t,
                            epoch,
                            false,
                        );
                        return true;
                    }
                }
            }
        }
    }

    // 3. Direct speaker claim: "<A> says/said/claims [that] <S> is [in] <T>"
    for verb in [" says that ", " said that ", " claims that ", " says ", " said ", " claims "] {
        if let Some((a_raw, clause)) = low.split_once(verb) {
            if let Some((s_raw, t_raw)) = clause.split_once(" is in ") {
                if let (Some(a), Some(s), Some(t)) = (
                    ensure_epistemic_concept(memory, lang, a_raw, SemanticCategory::LivingBeing, epoch),
                    ensure_epistemic_concept(memory, lang, s_raw, SemanticCategory::PhysicalObject, epoch),
                    ensure_epistemic_concept(memory, lang, t_raw, SemanticCategory::Location, epoch),
                ) {
                    let locked = has_conflicting_dictionary_relation(
                        memory,
                        s,
                        SemanticRelationKind::LocatedIn,
                        t,
                    );
                    memory.epistemic_state_mut().observe_testimony(
                        a,
                        None,
                        s,
                        SemanticRelationKind::LocatedIn,
                        t,
                        epoch,
                        locked,
                    );
                    return true;
                }
            } else if let Some((s_raw, t_raw)) = clause.split_once(" is ") {
                let rel = if t_raw.trim_start().starts_with("a ") || t_raw.trim_start().starts_with("an ") {
                    SemanticRelationKind::Hypernym
                } else {
                    SemanticRelationKind::HasProperty
                };
                if let (Some(a), Some(s), Some(t)) = (
                    ensure_epistemic_concept(memory, lang, a_raw, SemanticCategory::LivingBeing, epoch),
                    ensure_epistemic_concept(memory, lang, s_raw, SemanticCategory::PhysicalObject, epoch),
                    ensure_epistemic_concept(memory, lang, t_raw, SemanticCategory::Property, epoch),
                ) {
                    let locked = has_conflicting_dictionary_relation(memory, s, rel, t);
                    memory
                        .epistemic_state_mut()
                        .observe_testimony(a, None, s, rel, t, epoch, locked);
                    return true;
                }
            }
        }
    }

    // 4. Transparent container declaration: "<container> is transparent/glass/clear"
    if let Some((c_raw, prop_raw)) = low.split_once(" is ") {
        if contains_transparency_cue(prop_raw) && !c_raw.contains(' ') || (contains_transparency_cue(prop_raw) && c_raw.starts_with("the ")) {
            if let Some(c) =
                ensure_epistemic_concept(memory, lang, c_raw, SemanticCategory::Location, epoch)
            {
                memory.epistemic_state_mut().mark_container_transparent(c);
                return true;
            }
        }
    }

    // 5. Private peek/observation: "<A> peeked in <container> and saw <obj>" / "<A> saw <obj> in <container>"
    for verb in [" peeked in ", " peeked into ", " looked in ", " looked into "] {
        if let Some((a_raw, rest)) = low.split_once(verb) {
            if let Some((c_raw, obj_raw)) = rest.split_once(" and saw ") {
                if let (Some(a), Some(c), Some(o)) = (
                    ensure_epistemic_concept(memory, lang, a_raw, SemanticCategory::LivingBeing, epoch),
                    ensure_epistemic_concept(memory, lang, c_raw, SemanticCategory::Location, epoch),
                    ensure_epistemic_concept(memory, lang, obj_raw, SemanticCategory::PhysicalObject, epoch),
                ) {
                    memory.epistemic_state_mut().observe_agent_peek(a, o, c, epoch);
                    return true;
                }
            }
        }
    }
    if let Some((a_raw, rest)) = low.split_once(" saw ") {
        if let Some((obj_raw, c_raw)) = rest.split_once(" in ") {
            if let (Some(a), Some(o), Some(c)) = (
                ensure_epistemic_concept(memory, lang, a_raw, SemanticCategory::LivingBeing, epoch),
                ensure_epistemic_concept(memory, lang, obj_raw, SemanticCategory::PhysicalObject, epoch),
                ensure_epistemic_concept(memory, lang, c_raw, SemanticCategory::Location, epoch),
            ) {
                memory.epistemic_state_mut().observe_agent_peek(a, o, c, epoch);
                return true;
            }
        }
    }

    // 6. Multi-agent co-presence: "<A> and <B> are in <room>"
    if let Some((agents_raw, room_raw)) = low.split_once(" are in ") {
        if let Some(room) =
            ensure_epistemic_concept(memory, lang, room_raw, SemanticCategory::Location, epoch)
        {
            let mut any = false;
            for part in agents_raw.replace(", and ", ",").replace(" and ", ",").split(',') {
                if let Some(a) = ensure_epistemic_concept(
                    memory,
                    lang,
                    part,
                    SemanticCategory::LivingBeing,
                    epoch,
                ) {
                    memory.epistemic_state_mut().observe_agent_enter(a, room, epoch);
                    any = true;
                }
            }
            if any {
                return true;
            }
        }
    }

    // 7. Single-agent enter/exit (EN & PT)
    for verb in [
        " entered ",
        " went to ",
        " returned to ",
        " walked into ",
        " entrou na ",
        " entrou no ",
        " entrou em ",
    ] {
        if let Some((a_raw, room_raw)) = low.split_once(verb) {
            if let (Some(a), Some(room)) = (
                ensure_epistemic_concept(memory, lang, a_raw, SemanticCategory::LivingBeing, epoch),
                ensure_epistemic_concept(memory, lang, room_raw, SemanticCategory::Location, epoch),
            ) {
                memory.epistemic_state_mut().observe_agent_enter(a, room, epoch);
                return true;
            }
        }
    }
    for verb in [" left ", " exited ", " saiu da ", " saiu do ", " saiu de "] {
        if let Some((a_raw, _room_raw)) = low.split_once(verb) {
            if let Some(a) =
                ensure_epistemic_concept(memory, lang, a_raw, SemanticCategory::LivingBeing, epoch)
            {
                memory.epistemic_state_mut().observe_agent_exit(a, epoch);
                return true;
            }
        }
    }

    // 8. Object placement/move: "<A> put/placed/moved/hid <obj> in/into/to <container> [in <room>]"
    for verb in [" moved ", " put ", " placed ", " hid ", " colocou ", " moveu "] {
        if let Some((a_raw, rest)) = low.split_once(verb) {
            let prep_split = rest
                .split_once(" into ")
                .or_else(|| rest.split_once(" to "))
                .or_else(|| rest.split_once(" in "))
                .or_else(|| rest.split_once(" na "))
                .or_else(|| rest.split_once(" no "));
            if let Some((obj_raw, dst_raw)) = prep_split {
                let (c_raw, room_opt_raw) = if let Some((c_part, r_part)) = dst_raw.split_once(" in ") {
                    (c_part, Some(r_part))
                } else {
                    (dst_raw, None)
                };
                let is_transparent = contains_transparency_cue(c_raw);
                if let (Some(a), Some(obj), Some(container)) = (
                    ensure_epistemic_concept(memory, lang, a_raw, SemanticCategory::LivingBeing, epoch),
                    ensure_epistemic_concept(memory, lang, obj_raw, SemanticCategory::PhysicalObject, epoch),
                    ensure_epistemic_concept(memory, lang, c_raw, SemanticCategory::Location, epoch),
                ) {
                    let room = room_opt_raw.and_then(|r| {
                        ensure_epistemic_concept(memory, lang, r, SemanticCategory::Location, epoch)
                    });
                    memory.epistemic_state_mut().observe_object_event(
                        Some(a),
                        obj,
                        container,
                        room,
                        is_transparent,
                        epoch,
                    );
                    return true;
                }
            }
        }
    }

    false
}

/// Attempts to answer an explicit Theory of Mind, reality/memory control, or metacognitive
/// capability query using `memory.epistemic_state()` and `self_model`.
///
/// Returns `None` for standard non-ToM queries so existing `bAbI` / `Suite A` Q&A is unaffected.
pub fn try_answer_tom_query(
    memory: &AssociativeMemory,
    self_model: &SelfModel,
    lang: &LanguageTag,
    text: &str,
    now_epoch: u64,
    jepa_dispersion: f32,
) -> Option<TomQueryAnswer> {
    let low = text.trim().trim_end_matches(['?', '.', '!']).to_lowercase();

    // 1. Metacognitive capability / sensor liveness check ("can you see the camera?", etc.)
    if low.starts_with("can you ") || low.starts_with("do you have ") || low.starts_with("voce consegue ") {
        let cap = if low.contains("camera") || low.contains("see") || low.contains("ver") {
            Some("vision_cam")
        } else if low.contains("microphone") || low.contains("hear") || low.contains("ouvir") {
            Some("mic_audio")
        } else if low.contains("touch") || low.contains("tactile") || low.contains("feel") {
            Some("tactile")
        } else if low.contains("3d") || low.contains("mujoco") {
            Some("mujoco_3d")
        } else if low.contains("text") || low.contains("read") {
            Some("text_io")
        } else {
            None
        };
        if let Some(cap_key) = cap {
            let decision =
                self_model.evaluate_decision_gate(0.95, jepa_dispersion, 0.05, Some(cap_key));
            let surface = match decision.action {
                KnowDoAbstain::Answer => format!("yes ({cap_key} is active)"),
                KnowDoAbstain::ReCheck => format!("uncertain ({})", decision.reason),
                KnowDoAbstain::Abstain => format!("cannot confirm: {}", decision.reason),
            };
            return Some(TomQueryAnswer {
                scope: BeliefScope::World,
                answer_concept: None,
                answer_surface: surface,
                decision,
                uncertainty: if self_model.is_capability_active(cap_key) {
                    0.05
                } else {
                    0.95
                },
                conflict_detected: false,
            });
        }
    }

    let half_life = self_model.staleness_half_life_epochs;

    // 2. Second-order nested belief:
    //    "where does <A> think <B> will look for <obj>"
    //    "where does <A> think <B> thinks <obj> is"
    if let Some(rest) = low.strip_prefix("where does ") {
        if let Some((a_raw, after_think)) = rest.split_once(" think ") {
            let nested = after_think
                .split_once(" will look for ")
                .or_else(|| after_think.split_once(" thinks "));
            if let Some((b_raw, obj_part)) = nested {
                let obj_raw = obj_part.trim_end_matches(" is").trim();
                let a = lookup_epistemic_concept(memory, lang, a_raw)?;
                let b = lookup_epistemic_concept(memory, lang, b_raw)?;
                let obj = lookup_epistemic_concept(memory, lang, obj_raw)?;
                let scope = BeliefScope::NestedAgent { holder: a, about: b };
                let (tgt, op, conflict) = memory.epistemic_state().query_belief(
                    scope,
                    obj,
                    SemanticRelationKind::LocatedIn,
                    now_epoch,
                    half_life,
                )?;
                let decision = self_model.evaluate_decision_gate(
                    op.projected_probability(),
                    jepa_dispersion,
                    op.uncertainty,
                    Some("text_io"),
                );
                return Some(TomQueryAnswer {
                    scope,
                    answer_concept: Some(tgt),
                    answer_surface: memory.label_for(tgt, lang),
                    decision,
                    uncertainty: op.uncertainty,
                    conflict_detected: conflict,
                });
            }
        }
    }

    // 3. First-order belief queries (EN & PT)
    let first_order_loc: Option<(&str, &str)> = if let Some(rest) = low.strip_prefix("where will ") {
        rest.split_once(" look for ")
    } else if let Some(rest) = low.strip_prefix("where does ") {
        rest.split_once(" think ").map(|(a, o)| (a, o.trim_end_matches(" is").trim()))
    } else if let Some(rest) = low.strip_prefix("onde ") {
        rest.split_once(" acha que ").map(|(a, o)| {
            (
                a,
                o.trim_end_matches(" esta")
                    .trim_end_matches(" está")
                    .trim(),
            )
        })
    } else {
        None
    };

    if let Some((a_raw, obj_raw)) = first_order_loc {
        let a = lookup_epistemic_concept(memory, lang, a_raw)?;
        let obj = lookup_epistemic_concept(memory, lang, obj_raw)?;
        let scope = BeliefScope::Agent(a);
        let (tgt, op, conflict) = memory.epistemic_state().query_belief(
            scope,
            obj,
            SemanticRelationKind::LocatedIn,
            now_epoch,
            half_life,
        )?;
        let decision = self_model.evaluate_decision_gate(
            op.projected_probability(),
            jepa_dispersion,
            op.uncertainty,
            Some("text_io"),
        );
        return Some(TomQueryAnswer {
            scope,
            answer_concept: Some(tgt),
            answer_surface: memory.label_for(tgt, lang),
            decision,
            uncertainty: op.uncertainty,
            conflict_detected: conflict,
        });
    }

    // "what does <A> believe/think about <S>"
    if let Some(rest) = low.strip_prefix("what does ") {
        let pair = rest
            .split_once(" believe about ")
            .or_else(|| rest.split_once(" think about "))
            .or_else(|| rest.split_once(" say about "));
        if let Some((a_raw, s_raw)) = pair {
            let a = lookup_epistemic_concept(memory, lang, a_raw)?;
            let s = lookup_epistemic_concept(memory, lang, s_raw)?;
            let scope = BeliefScope::Agent(a);
            let hit = memory
                .epistemic_state()
                .query_belief(scope, s, SemanticRelationKind::HasProperty, now_epoch, half_life)
                .or_else(|| {
                    memory.epistemic_state().query_belief(
                        scope,
                        s,
                        SemanticRelationKind::LocatedIn,
                        now_epoch,
                        half_life,
                    )
                })
                .or_else(|| {
                    memory.epistemic_state().query_belief(
                        scope,
                        s,
                        SemanticRelationKind::Hypernym,
                        now_epoch,
                        half_life,
                    )
                })?;
            let (tgt, op, conflict) = hit;
            let decision = self_model.evaluate_decision_gate(
                op.projected_probability(),
                jepa_dispersion,
                op.uncertainty,
                Some("text_io"),
            );
            return Some(TomQueryAnswer {
                scope,
                answer_concept: Some(tgt),
                answer_surface: memory.label_for(tgt, lang),
                decision,
                uncertainty: op.uncertainty,
                conflict_detected: conflict,
            });
        }
    }

    // 4. Memory control: "where was <obj> at the beginning" / "where was <obj> initially"
    if let Some(rest) = low.strip_prefix("where was ") {
        let obj_raw = rest
            .strip_suffix(" at the beginning")
            .or_else(|| rest.strip_suffix(" initially"));
        if let Some(o_raw) = obj_raw {
            let obj = lookup_epistemic_concept(memory, lang, o_raw)?;
            let init_loc = memory.epistemic_state().query_initial_location(obj)?;
            let decision =
                self_model.evaluate_decision_gate(0.95, jepa_dispersion, 0.08, Some("text_io"));
            return Some(TomQueryAnswer {
                scope: BeliefScope::World,
                answer_concept: Some(init_loc),
                answer_surface: memory.label_for(init_loc, lang),
                decision,
                uncertainty: 0.08,
                conflict_detected: false,
            });
        }
    }

    // 5. Reality control: "where is <obj> really/actually" or "what is <S> actually/really"
    if let Some(rest) = low.strip_prefix("where is ") {
        let obj_raw = rest
            .strip_suffix(" really")
            .or_else(|| rest.strip_suffix(" actually"));
        if let Some(o_raw) = obj_raw {
            let obj = lookup_epistemic_concept(memory, lang, o_raw)?;
            let (tgt, op, conflict) = memory.epistemic_state().query_world_truth(
                obj,
                SemanticRelationKind::LocatedIn,
                now_epoch,
                half_life,
            )?;
            let decision = self_model.evaluate_decision_gate(
                op.projected_probability(),
                jepa_dispersion,
                op.uncertainty,
                Some("text_io"),
            );
            return Some(TomQueryAnswer {
                scope: BeliefScope::World,
                answer_concept: Some(tgt),
                answer_surface: memory.label_for(tgt, lang),
                decision,
                uncertainty: op.uncertainty,
                conflict_detected: conflict,
            });
        }
    }

    if let Some(rest) = low.strip_prefix("what is ") {
        let s_raw = rest
            .strip_suffix(" really")
            .or_else(|| rest.strip_suffix(" actually"));
        if let Some(sr) = s_raw {
            let s = lookup_epistemic_concept(memory, lang, sr)?;
            let hit = memory
                .epistemic_state()
                .query_world_truth(s, SemanticRelationKind::HasProperty, now_epoch, half_life)
                .or_else(|| {
                    memory.epistemic_state().query_world_truth(
                        s,
                        SemanticRelationKind::LocatedIn,
                        now_epoch,
                        half_life,
                    )
                })
                .or_else(|| {
                    memory.epistemic_state().query_world_truth(
                        s,
                        SemanticRelationKind::Hypernym,
                        now_epoch,
                        half_life,
                    )
                })?;
            let (tgt, op, conflict) = hit;
            let decision = self_model.evaluate_decision_gate(
                op.projected_probability(),
                jepa_dispersion,
                op.uncertainty,
                Some("text_io"),
            );
            return Some(TomQueryAnswer {
                scope: BeliefScope::World,
                answer_concept: Some(tgt),
                answer_surface: memory.label_for(tgt, lang),
                decision,
                uncertainty: op.uncertainty,
                conflict_detected: conflict,
            });
        }
    }

    None
}

/// Non-verbal embodied Bayesian Theory of Mind (`BToM`, `R-116`, `R-117`) inverse-planning
/// inference: given an observed 2D trajectory of `agent` and candidate container coordinates,
/// computes the softmax posterior `P(Believes(agent, obj in c) | trajectory)` from distance
/// reduction and heading alignment, optionally writing the inferred 1st-order belief into
/// `memory.epistemic_state_mut()` without any language.
pub fn infer_agent_belief_from_trajectory(
    memory: Option<&mut AssociativeMemory>,
    agent: ConceptId,
    object: ConceptId,
    trajectory: &[(f32, f32)],
    candidate_containers: &[(ConceptId, (f32, f32))],
    beta: f32,
    epoch: u64,
) -> Option<BtomInference> {
    if trajectory.len() < 2 || candidate_containers.is_empty() {
        return None;
    }
    let start = trajectory[0];
    let end = trajectory[trajectory.len() - 1];
    let disp_x = end.0 - start.0;
    let disp_y = end.1 - start.1;
    let disp_norm = disp_x.hypot(disp_y).max(1e-6);

    let inv_temp = if beta.is_finite() && beta > 0.0 {
        beta
    } else {
        4.0
    };

    let mut scores = Vec::with_capacity(candidate_containers.len());
    for &(_, (cx, cy)) in candidate_containers {
        let d0 = (cx - start.0).hypot(cy - start.1);
        let d1 = (cx - end.0).hypot(cy - end.1);
        let progress = d0 - d1;
        let to_c_x = cx - start.0;
        let to_c_y = cy - start.1;
        let to_c_norm = to_c_x.hypot(to_c_y).max(1e-6);
        let heading_cos = (disp_x * to_c_x + disp_y * to_c_y) / (disp_norm * to_c_norm);
        scores.push(inv_temp * (progress + 0.5 * heading_cos));
    }

    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = Vec::with_capacity(scores.len());
    let mut sum_p = 0.0f32;
    for &s in &scores {
        let p = (s - max_s).exp();
        probs.push(p);
        sum_p += p;
    }
    let inv_sum = 1.0 / sum_p.max(1e-8);
    let mut best_idx = 0usize;
    let mut best_p = -1.0f32;
    let mut ent = 0.0f32;
    for (i, p) in probs.iter_mut().enumerate() {
        *p *= inv_sum;
        if *p > best_p {
            best_p = *p;
            best_idx = i;
        }
        if *p > 1e-8 {
            ent -= *p * p.ln();
        }
    }
    let ln_k = (candidate_containers.len().max(2) as f32).ln();
    let norm_ent = (ent / ln_k).clamp(0.0, 1.0);
    let inferred_container = candidate_containers[best_idx].0;

    if let Some(mem) = memory {
        mem.epistemic_state_mut().record_inferred_agent_belief(
            agent,
            object,
            SemanticRelationKind::LocatedIn,
            inferred_container,
            best_p,
            epoch,
        );
    }

    Some(BtomInference {
        inferred_container,
        posterior_prob: best_p,
        normalized_entropy: norm_ent,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tom_pipeline_handles_sally_anne_ullman_and_self_model_staleness() {
        let mut mem = AssociativeMemory::new(16);
        let sm = SelfModel::default();
        let en = LanguageTag::en();

        assert!(ingest_epistemic_sentence(&mut mem, &en, "Sally and Anne are in the kitchen.", 1));
        assert!(ingest_epistemic_sentence(&mut mem, &en, "Sally put the marble in the basket.", 2));
        assert!(ingest_epistemic_sentence(&mut mem, &en, "Sally left the kitchen.", 3));
        assert!(ingest_epistemic_sentence(&mut mem, &en, "Anne moved the marble to the box.", 4));

        // 1st-order false belief
        let q1 = try_answer_tom_query(&mem, &sm, &en, "Where will Sally look for the marble?", 5, 0.1)
            .expect("q1");
        assert_eq!(q1.answer_surface, "basket");
        assert_eq!(q1.decision.action, KnowDoAbstain::Answer);

        // 2nd-order nested belief
        let q2 = try_answer_tom_query(
            &mem,
            &sm,
            &en,
            "Where does Anne think Sally will look for the marble?",
            5,
            0.1,
        )
        .expect("q2");
        assert_eq!(q2.answer_surface, "basket");

        // Reality control
        let qr = try_answer_tom_query(&mem, &sm, &en, "Where is the marble really?", 5, 0.1)
            .expect("qr");
        assert_eq!(qr.answer_surface, "box");

        // Stale reality query (250 epochs later) -> SelfModel abstains honestly!
        let q_stale = try_answer_tom_query(&mem, &sm, &en, "Where is the marble really?", 255, 0.1)
            .expect("q_stale");
        assert_eq!(q_stale.decision.action, KnowDoAbstain::Abstain);

        // Offline camera capability query -> SelfModel abstains!
        let q_cam = try_answer_tom_query(&mem, &sm, &en, "Can you see the camera?", 6, 0.1)
            .expect("q_cam");
        assert_eq!(q_cam.decision.action, KnowDoAbstain::Abstain);
    }

    #[test]
    fn btom_infers_nonverbal_false_belief_from_2d_trajectory() {
        let mut mem = AssociativeMemory::new(16);
        let agent = ConceptId(1);
        let obj = ConceptId(2);
        let box_old = ConceptId(10);
        let box_new = ConceptId(11);

        // World truth knows object moved to box_new at (+3, 0), but agent walks toward box_old (-3, 0).
        mem.epistemic_state_mut()
            .observe_object_event(None, obj, box_new, None, false, 1);
        let traj = [(0.0, 0.0), (-0.8, 0.1), (-1.7, 0.0), (-2.5, -0.1)];
        let inf = infer_agent_belief_from_trajectory(
            Some(&mut mem),
            agent,
            obj,
            &traj,
            &[(box_old, (-3.0, 0.0)), (box_new, (3.0, 0.0))],
            3.5,
            2,
        )
        .expect("btom");
        assert_eq!(inf.inferred_container, box_old);
        assert!(inf.posterior_prob > 0.95);
        assert_eq!(
            mem.epistemic_state()
                .query_belief(BeliefScope::Agent(agent), obj, SemanticRelationKind::LocatedIn, 3, 50.0)
                .map(|x| x.0),
            Some(box_old)
        );
    }
}
