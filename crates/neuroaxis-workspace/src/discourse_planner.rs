//! Milestone 103 (`DIALOGUE-7`): Preverbal Multi-Proposition Discourse Planner.
//!
//! Selects `2`–`3` non-redundant, grounded propositions per turn from `AssociativeMemory`
//! and the active global workspace (`[Definition, DistinguishingProperty, RelationDetail]`),
//! ranked by `HumanDirect` provenance, relation weight, workspace relevance, active-topic
//! similarity, and novelty against the user prompt / previous system claim.

use std::collections::HashSet;

use neuroaxis_core::{
    AffectSnapshot, AffectToneHint, ConceptId, ConceptUnfoldDefinition, ConceptUnfoldResolver,
    DEFAULT_UNFOLD_MAX_DEPTH, DiscourseLink, LanguageTag, RelationalDerivation, RelationalMotif,
    SemanticRelationKind, SpeakAct, SpeakContext, SpeakIntent, SpeechRegister,
    THOUGHT_IR_SCHEMA_VERSION, ThoughtIR, ThoughtNode, ThoughtSpeechAct, ThoughtState,
    ThoughtStepAction, TurnSpeechPlan, canonical_relation_tag,
    honest_affect_mood_label, is_raw_unnamed_id_surface, is_strict_verbatim_candidate, l2_norm,
    unfold_for_listener, unfold_turn_speech_plan,
};
use neuroaxis_memory::AssociativeMemory;

use crate::discourse::DialogueAct;
use crate::engine::CognitiveEngine;
use crate::speak_planner::{
    SpeakerSelfQuery, build_clean_abstain_intent, build_clean_clarification_intent,
    build_compare_intents, build_correction_intents, build_empathize_intent,
    build_greet_intent, build_meta_dialogue_recap_intent, build_share_affect_intent,
    clean_exact_lang_label, detect_affect_query, detect_compare_query,
    detect_followup_request, detect_greeting_clause, detect_meta_dialogue_recap,
    detect_personal_statement, detect_speaker_self_query, enforce_non_empty_speak_intent,
    extract_abstain_topic, extract_clean_gap_entity, next_novel_fact_for_subject,
};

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
                | "mein" | "meine" | "meinem" | "meinen" | "meiner" | "dein" | "deine"
                | "sein" | "seine" | "unser" | "unsere" | "mi" | "mis" | "tus"
                | "su" | "sus" | "mais" | "more" | "less" | "just" | "very"
                | "muito" | "muy" | "sehr" | "hier" | "aqui" | "aquí" | "here"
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

pub struct MemoryTomUnfoldResolver<'a> {
    pub memory: &'a AssociativeMemory,
}

impl<'a> MemoryTomUnfoldResolver<'a> {
    pub fn new(memory: &'a AssociativeMemory) -> Self {
        Self { memory }
    }

    fn clean_surface_for(&self, cid: ConceptId, lang: &LanguageTag) -> Option<String> {
        let canon = self.memory.canonical_id(cid);
        if let Some(prim) = neuroaxis_core::EpistemicPrimitive::from_concept_id(canon) {
            return Some(prim.structural_description().to_string());
        }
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
        if self.memory.concept_program_by_concept_id(canon).is_some() {
            return true;
        }
        if self
            .memory
            .concept_programs()
            .skill_by_concept_id(canon)
            .is_some()
        {
            return true;
        }
        if let Some(surface) = self.clean_surface_for(canon, lang) {
            let norm = surface.to_ascii_lowercase();
            if self
                .memory
                .concept_programs()
                .procedural_skills()
                .any(|s| s.name.eq_ignore_ascii_case(&norm))
            {
                return true;
            }
        }
        if self
            .memory
            .relational_program_by_concept_id(canon)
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
            .concept_programs()
            .skill_by_concept_id(canon)
            .or_else(|| {
                let surface = self.clean_surface_for(canon, lang)?;
                self.memory
                    .concept_programs()
                    .procedural_skills()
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

        // 1b. Check invented relational motifs inside the unified library (M125-6, M148-2).
        if let Some(rel_abs) = self.memory.relational_program_by_concept_id(canon) {
            abstraction_level = abstraction_level.max(rel_abs.abstraction_level.max(1));
            if let Some(ref motif) = rel_abs.relational_motif {
                match motif {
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
                    RelationalMotif::RoleGraphSchema { relations } => {
                        let labels: Vec<&str> = relations
                            .iter()
                            .map(|r| {
                                if lang.as_str().eq_ignore_ascii_case("pt") {
                                    r.label_pt()
                                } else {
                                    r.label_en()
                                }
                            })
                            .collect();
                        return Some(ConceptUnfoldDefinition {
                            abstraction_level,
                            args: Vec::new(),
                            component_steps,
                            definitional_relations,
                            fallback_descriptor: Some(format!("role schema ({})", labels.join(", "))),
                        });
                    }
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
                let pred_lbl = canonical_relation_tag(r.relation);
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

fn rel_label_for_lang(rel: SemanticRelationKind, _lang: &LanguageTag) -> &'static str {
    canonical_relation_tag(rel)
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
    let res = match memory
        .relational_program_by_concept_id(pred_id)
        .and_then(|a| a.relational_motif.as_ref())
    {
        Some(RelationalMotif::Chain2Hop { .. }) => Some(1),
        Some(RelationalMotif::PropertyBundle { .. })
        | Some(RelationalMotif::RoleGraphSchema { .. }) => Some(0),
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

    let Some(abs) = memory.relational_program_by_concept_id(pred_id) else {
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
    let Some(ref motif) = abs.relational_motif else {
        return ThoughtNode::Unfold {
            id: pred_id,
            level: abs.abstraction_level.max(1),
            args: vec![subj_node],
            children,
        };
    };
    match motif {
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
        RelationalMotif::RoleGraphSchema { relations } => {
            let joined = relations
                .iter()
                .map(|r| rel_label_for_lang(*r, lang))
                .collect::<Vec<_>>()
                .join("+");
            children.push(ThoughtNode::EpistemicState {
                known: true,
                uncertainty: 0.2,
                gap: Some(joined),
            });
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
            .and_then(|c| clean_exact_lang_label(mem, mem.canonical_id(c), lang))
            .or_else(|| extract_abstain_topic(&qa.answer, ""))
            .unwrap_or_else(|| "requested fact".to_string());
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
                    gap: extract_clean_gap_entity(&qa.answer, ""),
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
                            let Some(t_lbl) = clean_exact_lang_label(mem, tgt, lang) else {
                                continue;
                            };
                            if is_strict_verbatim_candidate(&subj_lbl) {
                                push_verbatim_clean(&mut verbatim_spans, &subj_lbl);
                            }
                            if is_strict_verbatim_candidate(&t_lbl) {
                                push_verbatim_clean(&mut verbatim_spans, &t_lbl);
                            }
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
        affect_tone_hint: AffectToneHint::from_public_affect(affect, certainty, honest_affect_mood_label(affect)),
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
#[allow(dead_code)]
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
    pub plan: TurnSpeechPlan,
    pub summary: ThoughtTrajectorySummary,
    pub last_sketch: Option<(crate::multimodal_monitor::SketchModality, neuroaxis_core::SensoryFrame)>,
}

#[derive(Debug, Clone)]
struct PlannedThoughtClause {
    nodes: Vec<ThoughtNode>,
    copy_spans: Vec<String>,
    anchor_vec: Option<Vec<f32>>,
    explicit_act: Option<SpeakAct>,
    explicit_link: Option<DiscourseLink>,
    explicit_tone: Option<AffectToneHint>,
    explicit_polarity: Option<bool>,
    allow_dynamic_elaboration: bool,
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
    _lang: &LanguageTag,
    subj: (ConceptId, &str),
    rel: SemanticRelationKind,
    obj: (ConceptId, &str),
    confidence: f32,
) -> PlannedThoughtClause {
    let (subj_id, subj_span) = subj;
    let (obj_id, obj_span) = obj;
    let dim = engine.workspace_config().dim.max(1);
    let pred_lbl = canonical_relation_tag(rel);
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
        explicit_act: None,
        explicit_link: None,
        explicit_tone: None,
        explicit_polarity: Some(true),
        allow_dynamic_elaboration: true,
    }
}

fn find_multihop_causal_consequence_clause(
    engine: &CognitiveEngine,
    lang: &LanguageTag,
    cause_cid: Option<ConceptId>,
    effect_cid: ConceptId,
    used_spans: &[String],
) -> Option<PlannedThoughtClause> {
    let mem = engine.memory();
    let eff = mem.canonical_id(effect_cid);
    let eff_lbl = clean_exact_lang_label(mem, eff, lang)
        .unwrap_or_else(|| mem.label_for(eff, lang).replace('_', " "));
    if eff_lbl.trim().is_empty() || is_raw_unnamed_id_surface(&eff_lbl) {
        return None;
    }
    let dim = engine.workspace_config().dim.max(1);
    // Prefer forward causal consequence (`effect -Causes-> consequence`); fall back to upstream root cause.
    for r in mem.all_relations_for(eff) {
        if !r.is_confirmed() || r.relation != SemanticRelationKind::Causes {
            continue;
        }
        let sub = mem.canonical_id(r.subject);
        let tgt = mem.canonical_id(r.target);
        if sub == eff && tgt != eff && Some(tgt) != cause_cid.map(|c| mem.canonical_id(c)) {
            if engine
                .discourse_memory()
                .was_triple_spoken(eff, SemanticRelationKind::Causes, tgt)
            {
                continue;
            }
            let Some(conseq_lbl) = clean_exact_lang_label(mem, tgt, lang) else {
                continue;
            };
            if used_spans
                .iter()
                .any(|s| s.eq_ignore_ascii_case(&conseq_lbl))
            {
                continue;
            }
            let mut strict = Vec::new();
            if is_strict_verbatim_candidate(&eff_lbl) {
                strict.push(eff_lbl.clone());
            }
            if is_strict_verbatim_candidate(&conseq_lbl) {
                strict.push(conseq_lbl.clone());
            }
            let anchor_vec = blend_clause_anchor(engine, &[eff, tgt], &strict, dim);
            return Some(PlannedThoughtClause {
                nodes: vec![ThoughtNode::Causal {
                    cause: Box::new(ThoughtNode::NamedConcept {
                        id: eff,
                        surface: eff_lbl,
                    }),
                    effect: Box::new(ThoughtNode::NamedConcept {
                        id: tgt,
                        surface: conseq_lbl,
                    }),
                }],
                copy_spans: strict,
                anchor_vec,
                explicit_act: Some(SpeakAct::ExplainCause),
                explicit_link: Some(DiscourseLink::Cause),
                explicit_tone: None,
                explicit_polarity: Some(true),
                allow_dynamic_elaboration: true,
            });
        }
    }
    None
}



fn try_recall_novel_elaboration_clause(
    engine: &CognitiveEngine,
    lang: &LanguageTag,
    preferred_subj: Option<ConceptId>,
    z_pred: &[f32],
    recalled_hits: &[(ConceptId, f32)],
    used_spans: &[String],
) -> Option<(PlannedThoughtClause, (ConceptId, SemanticRelationKind, ConceptId))> {
    let mem = engine.memory();
    let dim = engine.workspace_config().dim.max(1);
    let zp_norm = if z_pred.len() == dim && l2_norm(z_pred) > 1e-6 {
        Some(l2_normalize(z_pred))
    } else {
        None
    };

    let mut candidate_subjects: Vec<ConceptId> = Vec::new();
    if let Some(p) = preferred_subj {
        candidate_subjects.push(mem.canonical_id(p));
    }
    for &(rcid, _) in recalled_hits {
        let canon = mem.canonical_id(rcid);
        if candidate_subjects.contains(&canon) {
            continue;
        }
        if let Some(ps) = preferred_subj {
            let ps_canon = mem.canonical_id(ps);
            let linked = mem.all_relations_for(ps_canon).into_iter().any(|r| {
                r.is_confirmed()
                    && ((mem.canonical_id(r.subject) == ps_canon
                        && mem.canonical_id(r.target) == canon)
                        || (mem.canonical_id(r.target) == ps_canon
                            && mem.canonical_id(r.subject) == canon))
            });
            if !linked {
                continue;
            }
        }
        candidate_subjects.push(canon);
        if candidate_subjects.len() >= 4 {
            break;
        }
    }

    let mut best: Option<(
        f32,
        ConceptId,
        ConceptId,
        SemanticRelationKind,
        String,
        String,
        f32,
    )> = None;
    for subj_cid in candidate_subjects {
        let Some(subj_lbl) = clean_exact_lang_label(mem, subj_cid, lang) else {
            continue;
        };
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
            if tid == subj_cid || mem.is_quarantined(tid) {
                continue;
            }
            if engine
                .discourse_memory()
                .was_triple_spoken(subj_cid, r.relation, tid)
            {
                continue;
            }
            let Some(tgt_lbl) = clean_exact_lang_label(mem, tid, lang) else {
                continue;
            };
            if used_spans.iter().any(|s| s.eq_ignore_ascii_case(&tgt_lbl)) {
                continue;
            }
            let z_cos = match (zp_norm.as_deref(), mem.concept_embedding(tid)) {
                (Some(zp), Some(emb)) if emb.len() == dim && l2_norm(emb) > 1e-6 => {
                    neuroaxis_core::cosine_similarity(zp, emb)
                }
                _ => 0.0,
            };
            let w = r.weight.clamp(0.3, 1.0);
            let score = 0.75 * z_cos + 0.25 * w;
            let replace = match &best {
                None => true,
                Some((b_sc, _, b_tid, _, _, _, _)) => {
                    score > *b_sc + 1e-6 || ((score - *b_sc).abs() <= 1e-6 && tid.0 < b_tid.0)
                }
            };
            if replace {
                best = Some((score, subj_cid, tid, r.relation, subj_lbl.clone(), tgt_lbl, w));
            }
        }
    }

    let (_, subj_cid, tid, rel, subj_lbl, tgt_lbl, w) = best?;
    let clause = build_proposition_clause(
        engine,
        lang,
        (subj_cid, &subj_lbl),
        rel,
        (tid, &tgt_lbl),
        w,
    );
    Some((clause, (subj_cid, rel, tid)))
}

fn finish_trajectory_from_intents(
    engine: &CognitiveEngine,
    listener_id: Option<ConceptId>,
    raw_user_text: &str,
    mut intents: Vec<SpeakIntent>,
    mut think_focus: Vec<ConceptId>,
    used_director: bool,
    last_sketch: Option<(crate::multimodal_monitor::SketchModality, neuroaxis_core::SensoryFrame)>,
) -> PlannedThoughtTrajectory {
    let mem = engine.memory();
    let resolver = MemoryTomUnfoldResolver::new(mem);
    for (idx, it) in intents.iter_mut().enumerate() {
        it.listener_id = listener_id;
        if idx > 0 && it.link == DiscourseLink::Start {
            it.link = DiscourseLink::Continue;
        }
        if it.context.user_cue.is_none() && !raw_user_text.trim().is_empty() {
            it.context.user_cue = Some(raw_user_text.trim().to_string());
        }
        enforce_non_empty_speak_intent(it, raw_user_text);
    }
    let mut steps = Vec::with_capacity(intents.len() + 2);
    if !think_focus.is_empty() {
        think_focus.truncate(4);
        steps.push(ThoughtStepAction::ThinkMore {
            focus_concepts: think_focus,
            sketch_accepted: last_sketch.is_some(),
        });
    }
    let speak_count = intents.len();
    for it in intents {
        steps.push(ThoughtStepAction::Speak(it));
    }
    steps.push(ThoughtStepAction::Yield);

    let plan = unfold_turn_speech_plan(&TurnSpeechPlan { steps }, &resolver, DEFAULT_UNFOLD_MAX_DEPTH);
    let ir = plan.primary_thought_ir();
    let summary = ThoughtTrajectorySummary {
        steps_taken: plan.steps.len(),
        think_more_count: usize::from(plan.steps.iter().any(|s| matches!(s, ThoughtStepAction::ThinkMore { .. }))),
        speak_clause_count: speak_count,
        dynamic_elaborations: 0,
        reanchored_count: speak_count,
        sketches_accepted: usize::from(last_sketch.is_some()),
        halted_by_yield: true,
        used_director,
    };
    PlannedThoughtTrajectory {
        ir,
        plan,
        summary,
        last_sketch,
    }
}

/// Outcome of interleaved mid-turn `DiscourseDirector` planning + re-entrant `InnerVoice`
/// realization (`M140-3`). Realized sentence `k` is quarantined-encoded and advances `live_slots`
/// **before** `DiscourseDirector` predicts `(z_pred, action)` for step `k + 1`.
pub struct InterleavedTurnRealization {
    pub trajectory: PlannedThoughtTrajectory,
    pub utterances: Vec<crate::thought_realizer::RealizedUtterance>,
    pub inner_voice_anchors: Vec<Vec<f32>>,
    pub final_live_slots: Vec<Vec<f32>>,
    pub step_z_preds: Vec<Vec<f32>>,
}

/// Plans and realizes a turn with true mid-turn re-entrant `InnerVoice` slot steering (`M140-3`).
#[allow(clippy::too_many_arguments)]
pub fn plan_and_realize_turn_reentrant_readonly(
    engine: &CognitiveEngine,
    thought: &ThoughtState,
    raw_user_text: &str,
    listener_id: Option<ConceptId>,
    sketchpad_opt: Option<&mut crate::multimodal_monitor::MentalSketchpad>,
    sketch_renderer_opt: Option<&mut crate::discourse_director::ThinkMoreSketchRenderer>,
    realizer: &dyn crate::thought_realizer::ThoughtIrRealizer,
    on_sentence: &mut dyn FnMut(usize, &SpeakIntent, &crate::thought_realizer::RealizedUtterance),
) -> Result<InterleavedTurnRealization, crate::WorkspaceError> {
    let mut hook = Some((realizer, on_sentence));
    let mut utterances = Vec::new();
    let mut inner_voice_anchors = Vec::new();
    let mut final_live_slots = Vec::new();
    let mut step_z_preds = Vec::new();
    let traj = plan_thought_ir_trajectory_core(
        engine,
        thought,
        raw_user_text,
        listener_id,
        sketchpad_opt,
        sketch_renderer_opt,
        &mut hook,
        &mut utterances,
        &mut inner_voice_anchors,
        &mut final_live_slots,
        &mut step_z_preds,
    )?;
    if utterances.is_empty() && traj.plan.speak_intents().next().is_some() {
        let (uts, anchors) = crate::thought_realizer::realize_speak_plan_reentrant_readonly(
            realizer,
            engine,
            &traj.plan,
            hook.take().map(|(_, cb)| cb).unwrap_or(&mut |_, _, _| {}),
        )?;
        utterances = uts;
        inner_voice_anchors = anchors;
    }
    Ok(InterleavedTurnRealization {
        trajectory: traj,
        utterances,
        inner_voice_anchors,
        final_live_slots,
        step_z_preds,
    })
}

/// Plans a clean, unflattened [`TurnSpeechPlan`] (`ThinkMore` -> `Speak(SpeakIntent)` -> `Yield`)
/// for a single turn, keeping `DiscourseDirector`'s sequential loop unflattened (`M138`).
type RealizerHook<'a, 'b> = (
    &'a dyn crate::thought_realizer::ThoughtIrRealizer,
    &'b mut dyn FnMut(usize, &SpeakIntent, &crate::thought_realizer::RealizedUtterance),
);

pub fn plan_thought_ir_trajectory_for_thought(
    engine: &CognitiveEngine,
    thought: &ThoughtState,
    raw_user_text: &str,
    listener_id: Option<ConceptId>,
    sketchpad_opt: Option<&mut crate::multimodal_monitor::MentalSketchpad>,
    sketch_renderer_opt: Option<&mut crate::discourse_director::ThinkMoreSketchRenderer>,
) -> PlannedThoughtTrajectory {
    let mut no_hook: Option<RealizerHook<'_, '_>> = None;
    let mut utterances = Vec::new();
    let mut anchors = Vec::new();
    let mut final_slots = Vec::new();
    let mut step_z_preds = Vec::new();
    match plan_thought_ir_trajectory_core(
        engine,
        thought,
        raw_user_text,
        listener_id,
        sketchpad_opt,
        sketch_renderer_opt,
        &mut no_hook,
        &mut utterances,
        &mut anchors,
        &mut final_slots,
        &mut step_z_preds,
    ) {
        Ok(traj) => traj,
        Err(_) => PlannedThoughtTrajectory {
            ir: ThoughtIR::default(),
            plan: TurnSpeechPlan::default(),
            summary: ThoughtTrajectorySummary::default(),
            last_sketch: None,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_thought_ir_trajectory_core(
    engine: &CognitiveEngine,
    thought: &ThoughtState,
    raw_user_text: &str,
    listener_id: Option<ConceptId>,
    sketchpad_opt: Option<&mut crate::multimodal_monitor::MentalSketchpad>,
    sketch_renderer_opt: Option<&mut crate::discourse_director::ThinkMoreSketchRenderer>,
    realizer_hook: &mut Option<RealizerHook<'_, '_>>,
    out_utterances: &mut Vec<crate::thought_realizer::RealizedUtterance>,
    out_anchors: &mut Vec<Vec<f32>>,
    out_final_slots: &mut Vec<Vec<f32>>,
    out_step_z_preds: &mut Vec<Vec<f32>>,
) -> Result<PlannedThoughtTrajectory, crate::WorkspaceError> {
    let mem = engine.memory();
    let lang = thought.preferred_lang.clone();
    let affect = &thought.telemetry.affect;
    let epoch = thought.epoch;
    let dim = engine.workspace_config().dim.max(1);
    let has_director = engine.discourse_director().is_some();
    let user_trim = raw_user_text.trim();

    // 1. Structured contrast belief correction (never emits empty IR!).
    if let Some(ref corr) = thought.telemetry.contrast_correction {
        let intents = build_correction_intents(corr, &lang, affect, user_trim, epoch);
        return Ok(finish_trajectory_from_intents(engine, listener_id, user_trim, intents, vec![], has_director, None));
    }

    // 2. Meta-dialogue recap ("What did we just talk about?", PT/ES/DE equivalents).
    if detect_meta_dialogue_recap(&lang, user_trim, engine.grammar_rules()) {
        let it = build_meta_dialogue_recap_intent(mem, engine.discourse_memory(), &lang, affect, user_trim, epoch);
        return Ok(finish_trajectory_from_intents(engine, listener_id, user_trim, vec![it], vec![], has_director, None));
    }

    // 3. First-person speaker self-fact questions ("Where do I live?", "What is my name?").
    if let Some(sq) = detect_speaker_self_query(&lang, user_trim, engine.grammar_rules()) {
        let speaker_cid = engine.discourse_memory().current_speaker().map(|(c, _)| mem.canonical_id(*c));
        let intent = match (sq, speaker_cid) {
            (SpeakerSelfQuery::Name, Some(scid)) => {
                if let Some((tid, name)) = mem
                    .all_relations_for(scid)
                    .into_iter()
                    .find(|r| r.is_confirmed() && r.relation == SemanticRelationKind::Associated && mem.canonical_id(r.subject) == scid)
                    .and_then(|r| {
                        let tid = mem.canonical_id(r.target);
                        let lbl = clean_exact_lang_label(mem, tid, &lang)
                            .unwrap_or_else(|| mem.label_for(tid, &lang));
                        (!lbl.trim().is_empty() && !is_raw_unnamed_id_surface(&lbl)).then_some((tid, lbl))
                    })
                {
                    let strict = vec![name.clone()];
                    SpeakIntent {
                        act: SpeakAct::Answer,
                        link: DiscourseLink::Start,
                        target_lang: lang.clone(),
                        register: SpeechRegister::Conversational,
                        nodes: vec![ThoughtNode::Proposition {
                            predicate: synthetic_relation_concept_id(SemanticRelationKind::Associated),
                            predicate_label: "name-is".to_string(),
                            subject: Box::new(ThoughtNode::NamedConcept {
                                id: scid,
                                surface: "you".to_string(),
                            }),
                            object: Box::new(ThoughtNode::NamedConcept {
                                id: tid,
                                surface: name,
                            }),
                            polarity: true,
                            confidence: 0.95,
                        }],
                        strict_verbatim: strict,
                        affect_tone_hint: AffectToneHint::from_public_affect(affect, 0.95, honest_affect_mood_label(affect)),
                        epoch,
                        context: SpeakContext {
                            user_cue: Some(user_trim.to_string()),
                            prev_spoken: Vec::new(),
                        },
                        ..SpeakIntent::default()
                    }
                } else {
                    build_clean_abstain_intent("missing-fact", "your name", &lang, affect, user_trim, epoch)
                }
            }
            (SpeakerSelfQuery::Location, Some(scid)) => {
                if let Some((tid, loc_lbl)) = mem
                    .all_relations_for(scid)
                    .into_iter()
                    .find(|r| r.is_confirmed() && r.relation == SemanticRelationKind::LocatedIn && mem.canonical_id(r.subject) == scid)
                    .and_then(|r| {
                        let tid = mem.canonical_id(r.target);
                        let lbl = clean_exact_lang_label(mem, tid, &lang)
                            .unwrap_or_else(|| mem.label_for(tid, &lang));
                        (!lbl.trim().is_empty() && !is_raw_unnamed_id_surface(&lbl)).then_some((tid, lbl))
                    })
                {
                    let strict = vec![loc_lbl.clone()];
                    SpeakIntent {
                        act: SpeakAct::Answer,
                        link: DiscourseLink::Start,
                        target_lang: lang.clone(),
                        register: SpeechRegister::Conversational,
                        nodes: vec![ThoughtNode::Proposition {
                            predicate: synthetic_relation_concept_id(SemanticRelationKind::LocatedIn),
                            predicate_label: canonical_relation_tag(SemanticRelationKind::LocatedIn).to_string(),
                            subject: Box::new(ThoughtNode::NamedConcept {
                                id: scid,
                                surface: "you".to_string(),
                            }),
                            object: Box::new(ThoughtNode::NamedConcept {
                                id: tid,
                                surface: loc_lbl,
                            }),
                            polarity: true,
                            confidence: 0.95,
                        }],
                        strict_verbatim: strict,
                        affect_tone_hint: AffectToneHint::from_public_affect(affect, 0.95, honest_affect_mood_label(affect)),
                        epoch,
                        context: SpeakContext {
                            user_cue: Some(user_trim.to_string()),
                            prev_spoken: Vec::new(),
                        },
                        ..SpeakIntent::default()
                    }
                } else {
                    build_clean_abstain_intent("missing-fact", "where you live", &lang, affect, user_trim, epoch)
                }
            }
            (SpeakerSelfQuery::Name, None) => {
                build_clean_abstain_intent("missing-fact", "your name", &lang, affect, user_trim, epoch)
            }
            (SpeakerSelfQuery::Location, None) => {
                build_clean_abstain_intent("missing-fact", "where you live", &lang, affect, user_trim, epoch)
            }
        };
        return Ok(finish_trajectory_from_intents(engine, listener_id, user_trim, vec![intent], vec![], has_director, None));
    }

    // 4. First-person personal/emotional statements -> Empathize (zero WordNet hypernym fallback!).
    if let Some((feeling, topic)) =
        detect_personal_statement(&lang, user_trim, engine.grammar_rules())
    {
        let it = build_empathize_intent(&lang, &feeling, topic.as_deref(), affect, user_trim, epoch);
        return Ok(finish_trajectory_from_intents(engine, listener_id, user_trim, vec![it], vec![], has_director, None));
    }

    // 5. Explicit compare queries across EN/PT/ES/DE (even if QA didn't match German phrasing).
    if let Some((a_surf, b_surf)) = detect_compare_query(&lang, user_trim, engine.grammar_rules()) {
        let intents = build_compare_intents(mem, &lang, &a_surf, None, &b_surf, None, affect, user_trim, epoch);
        return Ok(finish_trajectory_from_intents(engine, listener_id, user_trim, intents, vec![], has_director, None));
    }

    // 6. Compound greeting + affect check inside single utterance/paragraph.
    let has_greet = detect_greeting_clause(&lang, user_trim, engine.grammar_rules())
        || engine.grammar_rules().is_social_or_greeting(&lang, user_trim);
    let has_affect_q = detect_affect_query(&lang, user_trim, engine.grammar_rules());
    if has_greet && has_affect_q {
        let intents = vec![
            build_greet_intent(&lang, affect, user_trim, epoch),
            build_share_affect_intent(&lang, affect, DiscourseLink::Continue, user_trim, epoch),
        ];
        return Ok(finish_trajectory_from_intents(engine, listener_id, user_trim, intents, vec![], has_director, None));
    }
    if has_affect_q {
        let it = build_share_affect_intent(&lang, affect, DiscourseLink::Start, user_trim, epoch);
        return Ok(finish_trajectory_from_intents(engine, listener_id, user_trim, vec![it], vec![], has_director, None));
    }
    if has_greet {
        let it = build_greet_intent(&lang, affect, user_trim, epoch);
        return Ok(finish_trajectory_from_intents(engine, listener_id, user_trim, vec![it], vec![], has_director, None));
    }

    // 7. Follow-up elaboration ("Tell me more about it.") with HARD spoken-triple exclusion!
    if detect_followup_request(&lang, user_trim, engine.grammar_rules()) {
        let topic_cid = engine
            .discourse_memory()
            .last_topic()
            .map(|(c, _)| mem.canonical_id(*c))
            .filter(|&c| {
                clean_exact_lang_label(mem, c, &lang)
                    .is_some_and(|l| !is_closed_class_or_modal_span(&l))
            })
            .or_else(|| {
                engine
                    .discourse_memory()
                    .active_topic_concepts()
                    .iter()
                    .map(|(c, _)| mem.canonical_id(*c))
                    .find(|&c| {
                        clean_exact_lang_label(mem, c, &lang)
                            .is_some_and(|l| !is_closed_class_or_modal_span(&l))
                    })
            })
            .or_else(|| {
                thought
                    .telemetry
                    .active_concepts
                    .iter()
                    .map(|(c, _, _)| mem.canonical_id(*c))
                    .find(|&c| {
                        clean_exact_lang_label(mem, c, &lang)
                            .is_some_and(|l| !is_closed_class_or_modal_span(&l))
                    })
            });
        let intent = if let Some(cid) = topic_cid {
            let skip = HashSet::new();
            if let Some((rel, tid, subj_lbl, tgt_lbl, w)) =
                next_novel_fact_for_subject(mem, engine.discourse_memory(), cid, &lang, &skip)
            {
                let mut strict = Vec::new();
                if is_strict_verbatim_candidate(&subj_lbl) {
                    strict.push(subj_lbl.clone());
                }
                if is_strict_verbatim_candidate(&tgt_lbl) {
                    strict.push(tgt_lbl.clone());
                }
                SpeakIntent {
                    act: SpeakAct::Elaborate,
                    link: DiscourseLink::Elaborate,
                    target_lang: lang.clone(),
                    register: SpeechRegister::Conversational,
                    nodes: vec![ThoughtNode::Proposition {
                        predicate: synthetic_relation_concept_id(rel),
                        predicate_label: canonical_relation_tag(rel).to_string(),
                        subject: Box::new(ThoughtNode::NamedConcept {
                            id: cid,
                            surface: subj_lbl,
                        }),
                        object: Box::new(ThoughtNode::NamedConcept {
                            id: tid,
                            surface: tgt_lbl,
                        }),
                        polarity: true,
                        confidence: w,
                    }],
                    strict_verbatim: strict,
                    affect_tone_hint: AffectToneHint::from_public_affect(
                        affect,
                        w,
                        honest_affect_mood_label(affect),
                    ),
                    epoch,
                    context: SpeakContext {
                        user_cue: Some(user_trim.to_string()),
                        prev_spoken: engine.discourse_memory().last_spoken_sentences(),
                    },
                    ..SpeakIntent::default()
                }
            } else {
                let topic_lbl = clean_exact_lang_label(mem, cid, &lang).unwrap_or_default();
                build_clean_abstain_intent("exhausted-topic", &topic_lbl, &lang, affect, user_trim, epoch)
            }
        } else {
            build_clean_abstain_intent("exhausted-topic", "", &lang, affect, user_trim, epoch)
        };
        return Ok(finish_trajectory_from_intents(engine, listener_id, user_trim, vec![intent], topic_cid.into_iter().collect(), has_director, None));
    }

    // 8. Check explicit AskQuestion actions with sentence-gap scrubbing.
    for action in &thought.telemetry.actions {
        if let neuroaxis_core::CognitiveAction::AskQuestion { question, .. } = action {
            if let Some(ent) = extract_clean_gap_entity(question, user_trim) {
                let it = build_clean_clarification_intent(&ent, &lang, affect, user_trim, epoch);
                return Ok(finish_trajectory_from_intents(engine, listener_id, user_trim, vec![it], vec![], has_director, None));
            }
        }
    }

    // 9. Grounded / ungrounded QA result -> clean sequential SpeakIntents!
    if let Some(qa) = engine.last_qa_result() {
        let use_director_loop = !engine.is_corpus_study_mode()
            && (has_director
                || engine.halting_prefs().mode_for(lang.as_str())
                    != crate::style_consolidation::HaltingStyleMode::Balanced
                || sketch_renderer_opt.is_some()
                || engine.has_think_more_sketch_renderer());

        if let crate::qa::MemoryQueryKind::ConnectConcepts {
            a_surface,
            a,
            b_surface,
            b,
        } = &qa.kind
        {
            if qa.grounded {
                let intents =
                    build_compare_intents(mem, &lang, a_surface, *a, b_surface, *b, affect, user_trim, epoch);
                if use_director_loop && !intents.is_empty() {
                    let cmp_ids: Vec<ConceptId> =
                        [a.map(|c| mem.canonical_id(c)), b.map(|c| mem.canonical_id(c))]
                            .into_iter()
                            .flatten()
                            .collect();
                    let min_req = intents.len();
                    let tone = intents
                        .first()
                        .map(|i| i.affect_tone_hint.clone())
                        .unwrap_or_else(|| {
                            AffectToneHint::from_public_affect(
                                affect,
                                0.85,
                                honest_affect_mood_label(affect),
                            )
                        });
                    let clauses: Vec<PlannedThoughtClause> = intents
                        .into_iter()
                        .map(|it| {
                            let anchor_vec =
                                blend_clause_anchor(engine, &cmp_ids, &it.strict_verbatim, dim);
                            PlannedThoughtClause {
                                nodes: it.nodes,
                                copy_spans: it.strict_verbatim,
                                anchor_vec,
                                explicit_act: Some(it.act),
                                explicit_link: Some(it.link),
                                explicit_tone: Some(it.affect_tone_hint),
                                explicit_polarity: it.expected_polarity,
                                allow_dynamic_elaboration: false,
                            }
                        })
                        .collect();
                    return run_director_speak_loop_core(
                        engine,
                        thought,
                        &lang,
                        listener_id,
                        user_trim,
                        cmp_ids.first().copied(),
                        clauses,
                        min_req,
                        tone,
                        Some(true),
                        sketchpad_opt,
                        sketch_renderer_opt,
                        realizer_hook,
                        out_utterances,
                        out_anchors,
                        out_final_slots,
                        out_step_z_preds,
                    );
                }
                return Ok(finish_trajectory_from_intents(
                    engine,
                    listener_id,
                    user_trim,
                    intents,
                    vec![],
                    has_director,
                    None,
                ));
            }
        }
        let base_ir = build_thought_ir_from_qa(
            engine,
            qa,
            &lang,
            listener_id,
            affect,
            thought.telemetry.epistemic_dispersion,
            epoch,
        );
        let is_deliberative_qa = qa.grounded
            && matches!(
                qa.kind,
                crate::qa::MemoryQueryKind::DefineConcept { .. }
                    | crate::qa::MemoryQueryKind::WhyCauses { .. }
                    | crate::qa::MemoryQueryKind::ExamplesOfCategory { .. }
                    | crate::qa::MemoryQueryKind::RecallEpisodic { .. }
            );
        if !is_deliberative_qa || !use_director_loop {
            let mut it = SpeakIntent::from_thought_ir(&base_ir);
            if it.act == SpeakAct::AskClarification {
                if let Some(ent) = extract_clean_gap_entity(&qa.answer, user_trim) {
                    it = build_clean_clarification_intent(&ent, &lang, affect, user_trim, epoch);
                }
            }
            if it.act == SpeakAct::Abstain {
                let topic = qa
                    .target_concept
                    .and_then(|c| clean_exact_lang_label(mem, mem.canonical_id(c), &lang))
                    .or_else(|| extract_abstain_topic(&qa.answer, user_trim))
                    .unwrap_or_default();
                it = build_clean_abstain_intent("missing-fact", &topic, &lang, affect, user_trim, epoch);
            }
            return Ok(finish_trajectory_from_intents(engine, listener_id, user_trim, vec![it], qa.target_concept.into_iter().collect(), has_director, None));
        }

        // Unflattened M109 DiscourseDirector sequential ThinkMore -> SpeakIntent -> Yield loop!
        let primary_subj_cid = qa.target_concept.map(|c| mem.canonical_id(c));
        let base_intent = SpeakIntent::from_thought_ir(&base_ir);
        let allow_elab = matches!(
            qa.kind,
            crate::qa::MemoryQueryKind::DefineConcept { .. }
                | crate::qa::MemoryQueryKind::WhyCauses { .. }
        );
        let mut active_clauses: Vec<PlannedThoughtClause> = Vec::new();
        let mut used_spans_seed: Vec<String> = Vec::new();
        // Split flat QA propositions into focused 1-prop clauses (avoiding 3-prop flat dumps!).
        if !base_ir.nodes.is_empty() {
            for (idx, node) in base_ir.nodes.iter().enumerate() {
                let mut sp = Vec::new();
                node.collect_grounding_spans(&mut sp);
                for s in &sp {
                    push_unique_span_ci(&mut used_spans_seed, s);
                }
                let strict: Vec<String> = sp.into_iter().filter(|s| is_strict_verbatim_candidate(s)).collect();
                let anchor_vec = blend_clause_anchor(
                    engine,
                    &primary_subj_cid.into_iter().collect::<Vec<_>>(),
                    &strict,
                    dim,
                );
                let explicit_act = if idx == 0 {
                    Some(base_intent.act)
                } else {
                    Some(SpeakAct::Elaborate)
                };
                let explicit_link = if idx == 0 {
                    Some(DiscourseLink::Start)
                } else {
                    Some(DiscourseLink::Elaborate)
                };
                active_clauses.push(PlannedThoughtClause {
                    nodes: vec![node.clone()],
                    copy_spans: strict,
                    anchor_vec,
                    explicit_act,
                    explicit_link,
                    explicit_tone: None,
                    explicit_polarity: base_ir.expected_polarity,
                    allow_dynamic_elaboration: allow_elab,
                });
            }
        }
        // Multi-hop causal line of thinking: `cause -> effect` followed by `effect -> consequence`.
        let mut min_req = 1usize;
        if let crate::qa::MemoryQueryKind::WhyCauses { target: Some(eff_raw), .. } = &qa.kind {
            let cause_cid = qa
                .active_concepts
                .iter()
                .map(|(c, _)| mem.canonical_id(*c))
                .find(|&c| c != mem.canonical_id(*eff_raw));
            if let Some(conseq_clause) = find_multihop_causal_consequence_clause(
                engine,
                &lang,
                cause_cid,
                *eff_raw,
                &used_spans_seed,
            ) {
                active_clauses.push(conseq_clause);
                min_req = 2;
            }
        }
        return run_director_speak_loop_core(
            engine,
            thought,
            &lang,
            listener_id,
            user_trim,
            primary_subj_cid,
            active_clauses,
            min_req,
            base_ir.affect_tone_hint,
            base_ir.expected_polarity,
            sketchpad_opt,
            sketch_renderer_opt,
            realizer_hook,
            out_utterances,
            out_anchors,
            out_final_slots,
            out_step_z_preds,
        );
    }

    // 10. Active concept fallback -> when the Director loop is active, seed ONLY Clause 0 as
    // the primary anchor so subsequent clauses are dynamically retrieved step-by-step from
    // `z_pred -> Hippocampus` against the evolving 16 live_slots (`M140-3`).
    if let Some((cid, _, _)) = thought.telemetry.active_concepts.first() {
        let canon = mem.canonical_id(*cid);
        let use_loop = !engine.is_corpus_study_mode()
            && (has_director
                || engine.halting_prefs().mode_for(lang.as_str())
                    != crate::style_consolidation::HaltingStyleMode::Balanced
                || sketch_renderer_opt.is_some()
                || engine.has_think_more_sketch_renderer());
        let seed_cap = if use_loop { 1 } else { 3 };
        let mut skip = HashSet::new();
        let mut active_clauses: Vec<PlannedThoughtClause> = Vec::new();
        let mut last_w = 0.7f32;
        for _ in 0..seed_cap {
            let Some((rel, tid, subj_lbl, tgt_lbl, w)) =
                next_novel_fact_for_subject(mem, engine.discourse_memory(), canon, &lang, &skip)
            else {
                break;
            };
            skip.insert(tid);
            last_w = w;
            let mut strict = Vec::new();
            if is_strict_verbatim_candidate(&subj_lbl) {
                strict.push(subj_lbl.clone());
            }
            if is_strict_verbatim_candidate(&tgt_lbl) {
                strict.push(tgt_lbl.clone());
            }
            let anchor_vec = blend_clause_anchor(engine, &[canon, tid], &strict, dim);
            active_clauses.push(PlannedThoughtClause {
                nodes: vec![ThoughtNode::Proposition {
                    predicate: synthetic_relation_concept_id(rel),
                    predicate_label: canonical_relation_tag(rel).to_string(),
                    subject: Box::new(ThoughtNode::NamedConcept {
                        id: canon,
                        surface: subj_lbl,
                    }),
                    object: Box::new(ThoughtNode::NamedConcept {
                        id: tid,
                        surface: tgt_lbl,
                    }),
                    polarity: true,
                    confidence: w,
                }],
                copy_spans: strict,
                anchor_vec,
                explicit_act: None,
                explicit_link: None,
                explicit_tone: None,
                explicit_polarity: Some(true),
                allow_dynamic_elaboration: true,
            });
        }
        if !active_clauses.is_empty() {
            let tone = AffectToneHint::from_public_affect(
                affect,
                last_w,
                honest_affect_mood_label(affect),
            );
            if use_loop {
                return run_director_speak_loop_core(
                    engine,
                    thought,
                    &lang,
                    listener_id,
                    user_trim,
                    Some(canon),
                    active_clauses,
                    1,
                    tone,
                    Some(true),
                    sketchpad_opt,
                    sketch_renderer_opt,
                    realizer_hook,
                    out_utterances,
                    out_anchors,
                    out_final_slots,
                    out_step_z_preds,
                );
            }
            let first = active_clauses.remove(0);
            let it = SpeakIntent {
                act: SpeakAct::Answer,
                link: DiscourseLink::Start,
                target_lang: lang.clone(),
                register: SpeechRegister::Conversational,
                nodes: first.nodes,
                strict_verbatim: first.copy_spans,
                affect_tone_hint: tone,
                epoch,
                context: SpeakContext {
                    user_cue: (!user_trim.is_empty()).then(|| user_trim.to_string()),
                    prev_spoken: Vec::new(),
                },
                ..SpeakIntent::default()
            };
            return Ok(finish_trajectory_from_intents(engine, listener_id, user_trim, vec![it], vec![canon], has_director, None));
        }
    }

    if let Some(ent) = extract_clean_gap_entity("", user_trim) {
        let it = build_clean_clarification_intent(&ent, &lang, affect, user_trim, epoch);
        return Ok(finish_trajectory_from_intents(engine, listener_id, user_trim, vec![it], vec![], has_director, None));
    }

    let fallback_topic = extract_abstain_topic("", user_trim).unwrap_or_default();
    let it = build_clean_abstain_intent("missing-fact", &fallback_topic, &lang, affect, user_trim, epoch);
    Ok(finish_trajectory_from_intents(engine, listener_id, user_trim, vec![it], vec![], has_director, None))
}

#[allow(clippy::too_many_arguments)]
fn run_director_speak_loop_core(
    engine: &CognitiveEngine,
    thought: &ThoughtState,
    lang: &LanguageTag,
    listener_id: Option<ConceptId>,
    user_trim: &str,
    primary_subj_cid: Option<ConceptId>,
    mut active_clauses: Vec<PlannedThoughtClause>,
    min_required_clauses: usize,
    affect_tone_hint: AffectToneHint,
    expected_polarity: Option<bool>,
    mut sketchpad_opt: Option<&mut crate::multimodal_monitor::MentalSketchpad>,
    mut sketch_renderer_opt: Option<&mut crate::discourse_director::ThinkMoreSketchRenderer>,
    realizer_hook: &mut Option<RealizerHook<'_, '_>>,
    out_utterances: &mut Vec<crate::thought_realizer::RealizedUtterance>,
    out_anchors: &mut Vec<Vec<f32>>,
    out_final_slots: &mut Vec<Vec<f32>>,
    out_step_z_preds: &mut Vec<Vec<f32>>,
) -> Result<PlannedThoughtTrajectory, crate::WorkspaceError> {
    let mem = engine.memory();
    let epoch = thought.epoch;
    let dim = engine.workspace_config().dim.max(1);
    let num_slots = engine.workspace_config().num_slots.max(1);
    let has_director = engine.discourse_director().is_some();
    let halting_prefs = engine.halting_prefs();
    let effective_clause_cap = halting_prefs
        .effective_max_clauses(lang.as_str(), 2.max(active_clauses.len()).min(3))
        .max(1);
    let min_clauses = min_required_clauses.max(1).min(effective_clause_cap);
    let allow_elab = active_clauses
        .first()
        .is_none_or(|c| c.allow_dynamic_elaboration);
    let slots_flat = engine.cached_slots_flat();
    let mut live_slots: Vec<Vec<f32>> = (0..num_slots)
        .map(|s| {
            let start = s * dim;
            let end = start + dim;
            if end <= slots_flat.len() {
                slots_flat[start..end].to_vec()
            } else {
                vec![0.0f32; dim]
            }
        })
        .collect();
    let z_anchor = active_clauses
        .first()
        .and_then(|c| c.anchor_vec.clone())
        .unwrap_or_else(|| vec![0.0f32; dim]);
    let mut z_curr = l2_normalize(&z_anchor);
    let mut summary = ThoughtTrajectorySummary {
        used_director: has_director,
        ..ThoughtTrajectorySummary::default()
    };
    let mut last_sketch = None;
    let mut steps: Vec<ThoughtStepAction> = Vec::new();
    let mut emitted_clauses = 0usize;
    let mut clause_idx = 0usize;
    let mut consecutive_think = 0usize;
    let mut used_spans: Vec<String> = Vec::new();
    for c in &active_clauses {
        for sp in &c.copy_spans {
            push_unique_span_ci(&mut used_spans, sp);
        }
    }
    let mut spoken_intents: Vec<SpeakIntent> = Vec::new();
    let mut prev_spoken: Vec<String> = Vec::new();
    let mut prev_act: Option<SpeakAct> = None;
    let resolver = MemoryTomUnfoldResolver::new(mem);

    for step in 0..crate::discourse_director::DISCOURSE_DIRECTOR_MAX_HORIZON {
        if emitted_clauses >= effective_clause_cap {
            summary.halted_by_yield = true;
            steps.push(ThoughtStepAction::Yield);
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
            let zc = if z_curr.len() == dir_dim { z_curr.clone() } else { vec![0.0f32; dir_dim] };
            let za = if z_anchor.len() == dir_dim { z_anchor.clone() } else { vec![0.0f32; dir_dim] };
            dir.predict_step(&flat, &zc, &za, step, engine.device())
                .map(|(zp, _, probs)| {
                    let steered = halting_prefs.apply_to_action_probs(
                        lang.as_str(),
                        step,
                        emitted_clauses,
                        probs,
                    );
                    (zp, steered)
                })
                .unwrap_or((z_curr.clone(), crate::discourse_director::DirectorAction::SpeakClause))
        } else {
            let steered = halting_prefs.apply_to_action_probs(
                lang.as_str(),
                step,
                emitted_clauses,
                [0.15, 0.70, 0.15],
            );
            (z_curr.clone(), steered)
        };

        out_step_z_preds.push(z_pred.clone());

        if action == crate::discourse_director::DirectorAction::ThinkMore
            && consecutive_think >= crate::discourse_director::DISCOURSE_DIRECTOR_MAX_THINK_CONSECUTIVE
        {
            action = crate::discourse_director::DirectorAction::SpeakClause;
        }
        if action == crate::discourse_director::DirectorAction::Yield
            && emitted_clauses < min_clauses
            && clause_idx < active_clauses.len()
        {
            action = crate::discourse_director::DirectorAction::SpeakClause;
        }

        match action {
            crate::discourse_director::DirectorAction::ThinkMore => {
                consecutive_think += 1;
                summary.think_more_count = summary.think_more_count.saturating_add(1);
                let mut sketch_accepted = false;
                let hits = engine.recall_semantic_readonly(&z_pred, 5, 0.15);
                let focus: Vec<ConceptId> = hits.iter().map(|&(c, _)| mem.canonical_id(c)).collect();
                if allow_elab
                    && active_clauses.len() < effective_clause_cap
                    && clause_idx + 1 >= active_clauses.len()
                {
                    if let Some((extra, _)) = try_recall_novel_elaboration_clause(
                        engine,
                        lang,
                        primary_subj_cid,
                        &z_pred,
                        &hits,
                        &used_spans,
                    ) {
                        for sp in &extra.copy_spans {
                            push_unique_span_ci(&mut used_spans, sp);
                        }
                        active_clauses.push(extra);
                        summary.dynamic_elaborations = summary.dynamic_elaborations.saturating_add(1);
                    }
                }
                if let Some(pad) = sketchpad_opt.as_deref_mut() {
                    if sketch_renderer_opt.is_some() || engine.has_think_more_sketch_renderer() {
                        let sf: Vec<f32> = live_slots.iter().flatten().copied().collect();
                        let empty_dec = || crate::multimodal_monitor::MultimodalMonitorDecision {
                            winner: None,
                            scores: Vec::new(),
                            candidates_evaluated: 0,
                            rejected: true,
                            elapsed_ms: 0.0,
                        };
                        let sketch_res = engine.maybe_deliberative_mental_sketch_readonly(
                            pad,
                            epoch,
                            thought.telemetry.epistemic_dispersion,
                            false,
                            &z_pred,
                            |modality| {
                                if let Some(renderer) = sketch_renderer_opt.as_deref_mut() {
                                    renderer(modality, &sf, &z_pred, epoch)
                                } else {
                                    engine
                                        .invoke_think_more_sketch_renderer(modality, &sf, &z_pred, epoch)
                                        .unwrap_or_else(empty_dec)
                                }
                            },
                        );
                        if let Some((
                            modality,
                            crate::multimodal_monitor::MentalSketchOutcome::Recalled {
                                frame, ..
                            },
                        )) = sketch_res
                        {
                            sketch_accepted = true;
                            summary.sketches_accepted = summary.sketches_accepted.saturating_add(1);
                            last_sketch = Some((modality, frame));
                        }
                    }
                }
                steps.push(ThoughtStepAction::ThinkMore {
                    focus_concepts: focus,
                    sketch_accepted,
                });
                if l2_norm(&z_pred) > 1e-6 {
                    z_curr = l2_normalize(&z_pred);
                }
            }
            crate::discourse_director::DirectorAction::SpeakClause => {
                consecutive_think = 0;
                if allow_elab
                    && clause_idx >= active_clauses.len()
                    && emitted_clauses < effective_clause_cap
                {
                    let hits = engine.recall_semantic_readonly(&z_pred, 5, 0.15);
                    if let Some((extra, _)) = try_recall_novel_elaboration_clause(
                        engine,
                        lang,
                        primary_subj_cid,
                        &z_pred,
                        &hits,
                        &used_spans,
                    ) {
                        for sp in &extra.copy_spans {
                            push_unique_span_ci(&mut used_spans, sp);
                        }
                        active_clauses.push(extra);
                        summary.dynamic_elaborations = summary.dynamic_elaborations.saturating_add(1);
                    }
                }
                if clause_idx >= active_clauses.len() {
                    break;
                }
                let cl = active_clauses[clause_idx].clone();
                let link = cl.explicit_link.unwrap_or(if emitted_clauses == 0 {
                    DiscourseLink::Start
                } else {
                    DiscourseLink::Elaborate
                });
                let act = cl.explicit_act.unwrap_or(if emitted_clauses == 0 {
                    SpeakAct::Answer
                } else {
                    SpeakAct::Elaborate
                });
                let tone = cl
                    .explicit_tone
                    .unwrap_or_else(|| affect_tone_hint.clone());
                let pol = cl.explicit_polarity.or(expected_polarity);
                let mut it = SpeakIntent {
                    act,
                    link,
                    target_lang: lang.clone(),
                    register: SpeechRegister::Conversational,
                    listener_id,
                    nodes: cl.nodes,
                    strict_verbatim: cl.copy_spans,
                    affect_tone_hint: tone,
                    expected_polarity: pol,
                    epoch,
                    context: SpeakContext {
                        user_cue: (!user_trim.is_empty()).then(|| user_trim.to_string()),
                        prev_spoken: Vec::new(),
                    },
                    ..SpeakIntent::default()
                };
                enforce_non_empty_speak_intent(&mut it, user_trim);
                spoken_intents.push(it.clone());
                steps.push(ThoughtStepAction::Speak(it.clone()));

                // M140-3: When running interleaved with a realizer, realize sentence `k` NOW,
                // quarantined-encode `utterance_k` via `InnerVoice`, and advance `live_slots`
                // **before** `DiscourseDirector::predict_step` predicts step `k + 1`!
                let mut reentrant_anchor: Option<Vec<f32>> = None;
                if let Some((realizer, on_sentence)) = realizer_hook.as_mut() {
                    let unfolded_one = unfold_turn_speech_plan(
                        &TurnSpeechPlan {
                            steps: vec![ThoughtStepAction::Speak(it)],
                        },
                        &resolver,
                        DEFAULT_UNFOLD_MAX_DEPTH,
                    );
                    let first_cur = unfolded_one.speak_intents().next().cloned();
                    if let Some(mut cur_it) = first_cur {
                        let suppress_carryover = cur_it.act == SpeakAct::AcknowledgeTeach
                            && prev_act == Some(SpeakAct::AcknowledgeTeach);
                        if !suppress_carryover && !prev_spoken.is_empty() {
                            for s in &prev_spoken {
                                if cur_it.context.prev_spoken.last() != Some(s) {
                                    cur_it.context.prev_spoken.push(s.clone());
                                }
                            }
                            if cur_it.context.prev_spoken.len() > 2 {
                                let drop_n = cur_it.context.prev_spoken.len() - 2;
                                cur_it.context.prev_spoken.drain(..drop_n);
                            }
                        }
                        let ut = realizer.realize_speak_intent(&cur_it)?;
                        if !ut.text.trim().is_empty() {
                            prev_spoken.push(ut.text.trim().to_string());
                            if prev_spoken.len() > 2 {
                                prev_spoken.remove(0);
                            }
                        }
                        prev_act = Some(cur_it.act);
                        // Deliver sentence `k` immediately before running step `k + 1`
                        // quarantined `InnerVoice` encoding so streaming TTFS is unblocked (`M140-3`).
                        on_sentence(emitted_clauses, &cur_it, &ut);
                        reentrant_anchor =
                            crate::thought_realizer::encode_inner_voice_quarantined_anchor(
                                engine, &cur_it, &ut,
                            );
                        if let Some(ref z_iv) = reentrant_anchor {
                            out_anchors.push(z_iv.clone());
                        }
                        out_utterances.push(ut);
                    }
                }

                let zen = reentrant_anchor
                    .filter(|v| v.len() == dim && l2_norm(v) > 1e-6)
                    .or_else(|| {
                        cl.anchor_vec
                            .filter(|v| v.len() == dim && l2_norm(v) > 1e-6)
                            .map(|v| l2_normalize(&v))
                    })
                    .unwrap_or_else(|| z_curr.clone());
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
                steps.push(ThoughtStepAction::Yield);
                break;
            }
        }
    }
    if !matches!(steps.last(), Some(ThoughtStepAction::Yield)) {
        steps.push(ThoughtStepAction::Yield);
    }
    *out_final_slots = live_slots;
    let plan = unfold_turn_speech_plan(&TurnSpeechPlan { steps }, &resolver, DEFAULT_UNFOLD_MAX_DEPTH);
    let ir = plan.primary_thought_ir();
    Ok(PlannedThoughtTrajectory {
        ir,
        plan,
        summary,
        last_sketch,
    })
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
    use neuroaxis_core::{LanguageTag, SemanticCategory, PartOfSpeech};
    use neuroaxis_memory::{AssociativeMemory, RelationSource};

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
                aleatoric_spread: 0.0,
                elapsed_dt_secs: 0.1,
                subjective_time_density: 1.0,
                timestamp_unix_secs: 0,
                router_gates: Vec::new(),
                is_inner_voice: false,
                is_imagination: false,
                affect: aff,
                thought_ir: None,
                turn_speech_plan: None,
                contrast_correction: None,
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
            aleatoric_spread: 0.0,
            elapsed_dt_secs: 0.1,
            subjective_time_density: 1.0,
            timestamp_unix_secs: 0,
            router_gates: Vec::new(),
            is_inner_voice: false,
            is_imagination: false,
            affect: AffectSnapshot::default(),
            thought_ir: None,
            turn_speech_plan: None,
            contrast_correction: None,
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
            aleatoric_spread: 0.0,
            elapsed_dt_secs: 0.1,
            subjective_time_density: 1.0,
            timestamp_unix_secs: 0,
            router_gates: Vec::new(),
            is_inner_voice: false,
            is_imagination: false,
            affect: AffectSnapshot::default(),
            thought_ir: None,
            turn_speech_plan: None,
            contrast_correction: None,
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

    #[test]
    fn multihop_causal_why_and_compare_route_through_director_speak_loop() {
        let dev = burn::prelude::Device::flex();
        let dim = 64;
        let en = LanguageTag::en();
        let mut mem = AssociativeMemory::new(dim);
        let add = |mem: &mut AssociativeMemory, word: &str, seed: u64| -> ConceptId {
            let cid = mem
                .insert_concept(
                    SemanticCategory::Abstract,
                    PartOfSpeech::Noun,
                    None,
                    deterministic_unit_vec(seed, dim),
                    None,
                    0,
                )
                .expect("concept");
            mem.bind_lexeme_hebbian(word, en.clone(), cid, 0.95);
            mem.set_canonical_label(cid, en.clone(), word);
            cid
        };
        let winter = add(&mut mem, "winter", 701);
        let scarcity = add(&mut mem, "scarcity", 702);
        let migration = add(&mut mem, "migration", 703);
        mem.learn_relation_with_source(
            winter,
            SemanticRelationKind::Causes,
            scarcity,
            0.0,
            0,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            scarcity,
            SemanticRelationKind::Causes,
            migration,
            0.0,
            0,
            RelationSource::HumanDirect,
        );
        let wcfg = WorkspaceConfig {
            dim,
            num_slots: 4,
            ..WorkspaceConfig::default()
        };
        let model = crate::model::WorkspaceModel::new(&wcfg, &dev);
        let engine = CognitiveEngine::new(model, mem, wcfg, dev);

        let conseq = find_multihop_causal_consequence_clause(
            &engine,
            &en,
            Some(winter),
            scarcity,
            &["winter".to_string(), "scarcity".to_string()],
        );
        assert!(
            conseq.is_some(),
            "expected downstream scarcity -> migration causal consequence"
        );
        let cl = conseq.unwrap();
        assert_eq!(cl.explicit_act, Some(SpeakAct::ExplainCause));
        assert_eq!(cl.explicit_link, Some(DiscourseLink::Cause));
    }

    #[test]
    fn m140_3_mid_turn_reentrant_inner_voice_steers_subsequent_director_step_zero_leaks() {
        use crate::thought_realizer::{
            FaithfulnessReport, RealizedUtterance, ThoughtIrRealizer, ThoughtRealizerBackend,
        };

        struct SteerableMockRealizer {
            first_word: &'static str,
        }
        impl ThoughtIrRealizer for SteerableMockRealizer {
            fn name(&self) -> &str {
                "steerable_mock"
            }
            fn backend_kind(&self) -> ThoughtRealizerBackend {
                ThoughtRealizerBackend::DebugSexpr
            }
            fn realize(&self, ir: &ThoughtIR) -> Result<RealizedUtterance, crate::WorkspaceError> {
                Ok(RealizedUtterance {
                    text: self.first_word.to_string(),
                    language: ir.target_lang.clone(),
                    backend: ThoughtRealizerBackend::DebugSexpr,
                    latency_ms: 0.5,
                    faithfulness: FaithfulnessReport {
                        faithful: true,
                        polarity_ok: true,
                        missing_spans: Vec::new(),
                        extra_entities: Vec::new(),
                        warnings: Vec::new(),
                    },
                    fallback_reason: None,
                })
            }
            fn realize_speak_intent(
                &self,
                intent: &SpeakIntent,
            ) -> Result<RealizedUtterance, crate::WorkspaceError> {
                let text = if intent.link == DiscourseLink::Start {
                    self.first_word.to_string()
                } else {
                    "consequence".to_string()
                };
                Ok(RealizedUtterance {
                    text,
                    language: intent.target_lang.clone(),
                    backend: ThoughtRealizerBackend::DebugSexpr,
                    latency_ms: 0.5,
                    faithfulness: FaithfulnessReport {
                        faithful: true,
                        polarity_ok: true,
                        missing_spans: Vec::new(),
                        extra_entities: Vec::new(),
                        warnings: Vec::new(),
                    },
                    fallback_reason: None,
                })
            }
        }

        let dev = burn::prelude::Device::flex();
        dev.seed(1403);
        let dim = 32usize;
        let en = LanguageTag::en();
        let mut mem = AssociativeMemory::new(dim);
        let add = |mem: &mut AssociativeMemory, word: &str, seed: u64| -> ConceptId {
            let cid = mem
                .insert_concept(
                    SemanticCategory::Abstract,
                    PartOfSpeech::Noun,
                    None,
                    deterministic_unit_vec(seed, dim),
                    None,
                    0,
                )
                .expect("concept");
            mem.bind_lexeme_hebbian(word, en.clone(), cid, 0.95);
            mem.set_canonical_label(cid, en.clone(), word);
            cid
        };
        let winter = add(&mut mem, "winter", 101);
        let scarcity = add(&mut mem, "scarcity", 202);
        let migration = add(&mut mem, "migration", 303);
        let _alpha = add(&mut mem, "volcano", 404);
        let _beta = add(&mut mem, "glacier", 505);
        mem.learn_relation_with_source(
            winter,
            SemanticRelationKind::Causes,
            scarcity,
            0.0,
            0,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            scarcity,
            SemanticRelationKind::Causes,
            migration,
            0.0,
            0,
            RelationSource::HumanDirect,
        );
        let wcfg = WorkspaceConfig {
            dim,
            num_slots: 4,
            ..WorkspaceConfig::default()
        };
        let dcfg = crate::discourse_director::DiscourseDirectorConfig {
            dim,
            num_slots: 4,
            hidden_dim: 32,
            max_horizon: 6,
            num_actions: crate::discourse_director::DISCOURSE_DIRECTOR_NUM_ACTIONS,
        };
        let director = crate::discourse_director::DiscourseDirector::new(&dcfg, &dev);
        let mut engine = CognitiveEngine::new(
            crate::model::WorkspaceModel::new(&wcfg, &dev),
            mem,
            wcfg,
            dev,
        )
        .with_discourse_director(director);
        let tel = engine
            .step(neuroaxis_core::SensoryInput::Utterance {
                lang: en.clone(),
                text: "tell me about winter".to_string(),
            })
            .expect("qa step");
        let thought = ThoughtState {
            epoch: tel.epoch,
            elapsed_ms: 0,
            step_latency_ms: 0.0,
            preferred_lang: en.clone(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: 0,
            telemetry: tel,
            context_state: engine.context_state().to_vec(),
            memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
        };

        let c0 = engine.memory().concept_count();
        let r0 = engine.memory().relations().len();
        let s0 = engine.memory().total_synapse_count();
        let e0 = engine.memory().episode_count();

        let r_a = SteerableMockRealizer { first_word: "volcano" };
        let r_b = SteerableMockRealizer { first_word: "glacier" };
        let res_a = plan_and_realize_turn_reentrant_readonly(
            &engine,
            &thought,
            "tell me about winter",
            None,
            None,
            None,
            &r_a,
            &mut |_, _, _| {},
        )
        .expect("interleaved A");
        let res_b = plan_and_realize_turn_reentrant_readonly(
            &engine,
            &thought,
            "tell me about winter",
            None,
            None,
            None,
            &r_b,
            &mut |_, _, _| {},
        )
        .expect("interleaved B");

        assert!(
            res_a.trajectory.summary.used_director && !res_a.final_live_slots.is_empty(),
            "expected interleaved Director loop to populate final_live_slots, summary={:?}",
            res_a.trajectory.summary
        );
        assert!(res_a.trajectory.summary.reanchored_count >= 1);

        assert!(!res_a.inner_voice_anchors.is_empty());
        assert!(!res_b.inner_voice_anchors.is_empty());
        let anchor_diff: f32 = res_a.inner_voice_anchors[0]
            .iter()
            .zip(res_b.inner_voice_anchors[0].iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            anchor_diff > 1e-3,
            "expected altered sentence 0 wording to shift inner_voice_anchors[0], diff={anchor_diff}"
        );
        let slot_diff: f32 = res_a
            .final_live_slots
            .iter()
            .flatten()
            .zip(res_b.final_live_slots.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            slot_diff > 1e-3,
            "expected inner-voice re-entry to steer live_slots, diff={slot_diff}"
        );
        // If Director ran >= 2 steps, step_z_preds at the next step after Speak(0) must diverge.
        if res_a.step_z_preds.len() >= 2 && res_b.step_z_preds.len() >= 2 {
            let max_z_diff: f32 = res_a
                .step_z_preds
                .iter()
                .zip(res_b.step_z_preds.iter())
                .map(|(za, zb)| {
                    za.iter()
                        .zip(zb.iter())
                        .map(|(a, b)| (a - b).abs())
                        .sum::<f32>()
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_z_diff > 1e-4,
                "expected sentence 0 re-entry to steer subsequent Director z_pred, max_z_diff={max_z_diff}"
            );
        }
        assert_eq!(engine.memory().concept_count(), c0, "zero_mem_writes concepts");
        assert_eq!(engine.memory().relations().len(), r0, "zero_mem_writes relations");
        assert_eq!(engine.memory().total_synapse_count(), s0, "zero_mem_writes synapses");
        assert_eq!(engine.memory().episode_count(), e0, "zero_mem_writes episodes");
    }
}
