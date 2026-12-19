//! Compositional language generator translating active workspace concepts,
//! syntactic/semantic roles, and associative recalls into grounded natural phrases
//! in English (`Adj + Noun`) and Portuguese (`Noun + Adj`).

use neuroaxis_core::{CognitiveAction, ConceptId, LanguageTag, PartOfSpeech, SemanticCategory};
use neuroaxis_memory::AssociativeMemory;

use crate::grammar_rules::{GrammarRuleStore, default_grammar_rule_store};

fn clean_label(raw: &str) -> String {
    raw.replace('_', " ")
}

fn pt_category_label(cat: SemanticCategory) -> &'static str {
    match cat {
        SemanticCategory::Location => "lugar",
        SemanticCategory::PhysicalObject => "objeto",
        SemanticCategory::Action => "ação",
        SemanticCategory::Property => "propriedade",
        SemanticCategory::LivingBeing => "ser",
        SemanticCategory::SpatialRelation => "relação espacial",
        SemanticCategory::Abstract | SemanticCategory::Unknown => "conceito",
    }
}

fn build_recall_tail(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    recalled: &[(ConceptId, String, f32)],
    excluded: &[ConceptId],
    grammar: &GrammarRuleStore,
) -> String {
    let mut rec_words: Vec<String> = Vec::new();
    for &(cid, ref raw_label, _) in recalled {
        if excluded.contains(&cid) {
            continue;
        }
        let label = clean_label(&{
            let l = memory.label_for(cid, lang);
            if l.starts_with('#') {
                raw_label.clone()
            } else {
                l
            }
        });
        if !label.is_empty() && !rec_words.contains(&label) {
            rec_words.push(label);
            if rec_words.len() >= 2 {
                break;
            }
        }
    }
    if rec_words.is_empty() {
        return String::new();
    }
    let joined = rec_words.join(", ");
    if let Some(tmpl) = grammar.status_phrase(lang, "recalling") {
        tmpl.replace("{words}", &joined)
    } else {
        format!("; {joined}")
    }
}

fn compose_np(
    noun: Option<&str>,
    adj: Option<&str>,
    lang: &LanguageTag,
    grammar: &GrammarRuleStore,
) -> Option<String> {
    match (noun, adj) {
        (Some(n), Some(a)) => {
            if grammar.is_post_nominal(lang) {
                Some(format!("{n} {a}"))
            } else {
                Some(format!("{a} {n}"))
            }
        }
        (Some(n), None) => Some(n.to_string()),
        (None, Some(a)) => Some(a.to_string()),
        (None, None) => None,
    }
}

/// Generates a grounded compositional response from active workspace concepts,
/// associative recalls, and cognitive actions in `lang` (`"en"` pre-nominal `Adj + Noun`
/// vs `"pt"` post-nominal `Noun + Adj`).
pub fn generate_conceptual_response(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    active: &[(ConceptId, String, f32)],
    recalled: &[(ConceptId, String, f32)],
    epoch_actions: &[CognitiveAction],
    surprise: f32,
) -> String {
    generate_conceptual_response_with_grammar(
        memory,
        lang,
        active,
        recalled,
        epoch_actions,
        surprise,
        default_grammar_rule_store(),
    )
}

/// Generates conceptual verbalizations parameterized by an explicit [`GrammarRuleStore`] (`M65b`).
pub fn generate_conceptual_response_with_grammar(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    active: &[(ConceptId, String, f32)],
    recalled: &[(ConceptId, String, f32)],
    epoch_actions: &[CognitiveAction],
    _surprise: f32,
    grammar: &GrammarRuleStore,
) -> String {
    let active_ids: Vec<ConceptId> = active.iter().map(|(id, _, _)| *id).collect();
    let is_pt = lang.as_str() == "pt";

    // -1. Verbalize dynamic RIM specialist neurogenesis & homeostatic pruning during sleep.
    if let Some(CognitiveAction::AskQuestion { question, .. }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::AskQuestion { .. }))
    {
        return question.clone();
    }

    if let Some(CognitiveAction::SpawnSpecialist {
        specialist_id,
        name,
        cluster_size,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::SpawnSpecialist { .. }))
    {
        if is_pt {
            return format!(
                "sono criou novo especialista neural {} ('{}', {} experiências).",
                specialist_id,
                clean_label(name),
                cluster_size
            );
        } else {
            return format!(
                "sleep spawned new specialist {} ('{}', {} episodes).",
                specialist_id,
                clean_label(name),
                cluster_size
            );
        }
    }

    if let Some(CognitiveAction::PruneSpecialist {
        specialist_id,
        name,
        reason,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::PruneSpecialist { .. }))
    {
        if is_pt {
            return format!(
                "sono podou especialista {} ('{}', {}).",
                specialist_id,
                clean_label(name),
                reason
            );
        } else {
            return format!(
                "sleep pruned specialist {} ('{}', {}).",
                specialist_id,
                clean_label(name),
                reason
            );
        }
    }

    // 0. Verbalize emergent categories materialized during offline sleep.
    if let Some(CognitiveAction::MaterializeCategory {
        name,
        member_count,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::MaterializeCategory { .. }))
    {
        if is_pt {
            return format!(
                "sono materializou nova categoria '{}' ({} conceitos).",
                clean_label(name),
                member_count
            );
        } else {
            return format!(
                "sleep materialized new category '{}' ({} concepts).",
                clean_label(name),
                member_count
            );
        }
    }

    if let Some(CognitiveAction::ConsolidateNeuralWeights {
        jepa_windows,
        policy_samples,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::ConsolidateNeuralWeights { .. }))
    {
        if is_pt {
            return format!(
                "sono consolidou pesos neurais (JEPA {} janelas, política {} traços).",
                jepa_windows, policy_samples
            );
        } else {
            return format!(
                "sleep consolidated neural weights (JEPA {} windows, policy {} traces).",
                jepa_windows, policy_samples
            );
        }
    }

    if let Some(CognitiveAction::ConsolidatePerceptualAdapter {
        modality,
        samples,
        anchor_retention,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::ConsolidatePerceptualAdapter { .. }))
    {
        let pct = anchor_retention * 100.0;
        if is_pt {
            return format!(
                "sono adaptou encoder {} ({} amostras, retenção {:.0}%).",
                modality, samples, pct
            );
        } else {
            return format!(
                "sleep adapted {} encoder ({} samples, retention {:.0}%).",
                modality, samples, pct
            );
        }
    }

    if let Some(CognitiveAction::UnifyConcepts {
        absorbed,
        keep_label,
        modalities_merged,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::UnifyConcepts { .. }))
    {
        let mods = modalities_merged
            .iter()
            .map(|m| m.as_str())
            .collect::<Vec<_>>()
            .join("+");
        if is_pt {
            return format!(
                "sono unificou {} no conceito '{}' ({}).",
                absorbed,
                clean_label(keep_label),
                mods
            );
        } else {
            return format!(
                "sleep unified {} into concept '{}' ({}).",
                absorbed,
                clean_label(keep_label),
                mods
            );
        }
    }

    if let Some(CognitiveAction::InducePerceptualConcept {
        modality,
        assigned_id,
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::InducePerceptualConcept { .. }))
    {
        let tail = build_recall_tail(memory, lang, recalled, &[*assigned_id], grammar);
        if is_pt {
            return format!(
                "percebendo estímulo inédito de {} (conceito sem nome {}){}.",
                modality, assigned_id, tail
            );
        } else {
            return format!(
                "noticing unfamiliar {} stimulus (nameless {}){}.",
                modality, assigned_id, tail
            );
        }
    }

    // 0b. Verbalize natural-language definitional & typed relations (`"X is a Y"`, `"X causes Y"`, etc.).
    if let Some(CognitiveAction::LearnRelation {
        subject,
        subject_surface,
        relation,
        target,
        target_surface,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::LearnRelation { .. }))
    {
        let subj_lbl = clean_label(&{
            let l = memory.label_for(*subject, lang);
            if l.starts_with('#') || l == format!("{subject}") {
                subject_surface.clone()
            } else {
                l
            }
        });
        let tgt_lbl = clean_label(&{
            let l = memory.label_for(*target, lang);
            if l.starts_with('#') || l == format!("{target}") {
                target_surface.clone()
            } else {
                l
            }
        });
        let tail = build_recall_tail(memory, lang, recalled, &[*subject, *target], grammar);
        let rel_pred = if is_pt {
            relation.label_pt()
        } else {
            relation.label_en()
        };
        if is_pt {
            return format!("aprendi que '{}' {} '{}'{}.", subj_lbl, rel_pred, tgt_lbl, tail);
        } else {
            return format!("learned that '{}' {} '{}'{}.", subj_lbl, rel_pred, tgt_lbl, tail);
        }
    }

    // 1. Verbalize newly induced zero-shot / provisional / emergent concepts.
    if let Some(CognitiveAction::InduceConcept {
        surface,
        category,
        assigned_id,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::InduceConcept { .. }))
    {
        let mut excl = vec![*assigned_id];
        let anchor_label = active
            .iter()
            .find(|&&(cid, _, _)| {
                cid != *assigned_id
                    && memory
                        .concept(cid)
                        .map(|c| {
                            !matches!(
                                c.canonical_pos,
                                PartOfSpeech::Determiner | PartOfSpeech::Conjunction
                            )
                        })
                        .unwrap_or(true)
            })
            .map(|(cid, raw, _)| {
                excl.push(*cid);
                clean_label(&{
                    let l = memory.label_for(*cid, lang);
                    if l.starts_with('#') { raw.clone() } else { l }
                })
            })
            .unwrap_or_else(|| {
                if is_pt {
                    "contexto".to_string()
                } else {
                    "context".to_string()
                }
            });
        let tail = build_recall_tail(memory, lang, recalled, &excl, grammar);
        let node = memory.concept(*assigned_id);
        let is_provisional = node.map(|c| c.provisional).unwrap_or(false);
        let emergent_name = node
            .and_then(|c| c.emergent_category)
            .and_then(|ec_id| memory.emergent_category(ec_id))
            .map(|ec| clean_label(&ec.name));

        if let Some(ec_name) = emergent_name {
            if is_pt {
                return format!(
                    "aprendi novo '{}' '{}' ligado a {}{}.",
                    ec_name,
                    clean_label(surface),
                    anchor_label,
                    tail
                );
            } else {
                return format!(
                    "learned new '{}' concept '{}' linked to {}{}.",
                    ec_name,
                    clean_label(surface),
                    anchor_label,
                    tail
                );
            }
        }
        if is_provisional {
            if is_pt {
                return format!(
                    "anotei conceito provisório '{}' ligado a {}{}.",
                    clean_label(surface),
                    anchor_label,
                    tail
                );
            } else {
                return format!(
                    "noted provisional concept '{}' linked to {}{}.",
                    clean_label(surface),
                    anchor_label,
                    tail
                );
            }
        }
        if is_pt {
            return format!(
                "aprendi novo {} '{}' ligado a {}{}.",
                pt_category_label(*category),
                clean_label(surface),
                anchor_label,
                tail
            );
        } else {
            return format!(
                "learned new {:?} '{}' linked to {}{}.",
                category,
                clean_label(surface),
                anchor_label,
                tail
            );
        }
    }

    // 2. Verbalize cross-lingual multimodal or contextual binding.
    if let Some(CognitiveAction::BindLexeme {
        surface,
        lang: bound_lang,
        concept,
        ..
    }) = epoch_actions
        .iter()
        .find(|a| matches!(a, CognitiveAction::BindLexeme { .. }))
    {
        let concept_label = clean_label(&memory.label_for(*concept, lang));
        let tail = build_recall_tail(memory, lang, recalled, &[*concept], grammar);
        if is_pt {
            return format!(
                "vinculei '{}' ({}) ao conceito {}{}.",
                clean_label(surface),
                bound_lang,
                concept_label,
                tail
            );
        } else {
            return format!(
                "bound '{}' ({}) to concept {}{}.",
                clean_label(surface),
                bound_lang,
                concept_label,
                tail
            );
        }
    }

    // 3. Collect roles from active workspace concepts.
    let mut subj: Option<(ConceptId, String)> = None;
    let mut verb: Option<(ConceptId, String)> = None;
    let mut fallback_verb: Option<(ConceptId, String)> = None;
    let mut direct_obj: Option<(ConceptId, String)> = None;
    let mut direct_obj_adj: Option<String> = None;
    let mut prep: Option<(ConceptId, String)> = None;
    let mut loc_or_obj: Option<(ConceptId, String)> = None;
    let mut adj: Option<(ConceptId, String)> = None;
    let mut extras: Vec<String> = Vec::new();

    for &(cid, ref raw_label, _) in active {
        let label = clean_label(&{
            let l = memory.label_for(cid, lang);
            if l.starts_with('#') {
                raw_label.clone()
            } else {
                l
            }
        });
        let (pos, cat) = memory
            .concept(cid)
            .map(|c| (c.canonical_pos, c.category))
            .unwrap_or((PartOfSpeech::Unknown, SemanticCategory::Unknown));

        match pos {
            PartOfSpeech::Determiner | PartOfSpeech::Conjunction => {}
            PartOfSpeech::Pronoun => {
                if subj.is_none() {
                    subj = Some((cid, label));
                }
            }
            PartOfSpeech::MotionVerb => {
                if verb.is_none() {
                    verb = Some((cid, label));
                }
            }
            PartOfSpeech::Verb => {
                if cat != SemanticCategory::Abstract && verb.is_none() {
                    verb = Some((cid, label));
                } else if fallback_verb.is_none() {
                    fallback_verb = Some((cid, label));
                }
            }
            PartOfSpeech::SpatialPreposition | PartOfSpeech::Preposition => {
                if prep.is_none() {
                    prep = Some((cid, label));
                }
            }
            PartOfSpeech::Adjective => {
                if adj.is_none() {
                    adj = Some((cid, label));
                } else {
                    extras.push(label);
                }
            }
            _ if cat == SemanticCategory::LivingBeing => {
                if subj.is_none() {
                    subj = Some((cid, label));
                } else if direct_obj.is_none() {
                    direct_obj = Some((cid, label));
                    if prep.is_none() && direct_obj_adj.is_none() {
                        if let Some((_, a)) = adj.take() {
                            direct_obj_adj = Some(a);
                        }
                    }
                } else {
                    extras.push(label);
                }
            }
            _ if matches!(cat, SemanticCategory::Location | SemanticCategory::PhysicalObject) => {
                if cat == SemanticCategory::PhysicalObject
                    && (verb.is_some() || fallback_verb.is_some())
                    && prep.is_none()
                    && direct_obj.is_none()
                {
                    direct_obj = Some((cid, label));
                    if direct_obj_adj.is_none() {
                        if let Some((_, a)) = adj.take() {
                            direct_obj_adj = Some(a);
                        }
                    }
                } else if loc_or_obj.is_none() {
                    loc_or_obj = Some((cid, label));
                } else {
                    extras.push(label);
                }
            }
            _ => {
                if cat == SemanticCategory::Property && pos != PartOfSpeech::Adverb && adj.is_none()
                {
                    adj = Some((cid, label));
                } else {
                    extras.push(label);
                }
            }
        }
    }

    let chosen_verb = verb.or(fallback_verb);
    let tail = build_recall_tail(memory, lang, recalled, &active_ids, grammar);

    // 4. Narrative / relational compositional clause when a predicate or location relation exists.
    if let Some((_, ref v)) = chosen_verb {
        let mut parts: Vec<String> = Vec::new();
        if let Some((_, ref s)) = subj {
            parts.push(s.clone());
        }
        parts.push(v.clone());
        if let Some(obj_np) = compose_np(
            direct_obj.as_ref().map(|(_, s)| s.as_str()),
            direct_obj_adj.as_deref(),
            lang,
            grammar,
        ) {
            parts.push(obj_np);
        }
        if let Some((_, ref p)) = prep {
            parts.push(p.clone());
        }
        if let Some(np) = compose_np(
            loc_or_obj.as_ref().map(|(_, s)| s.as_str()),
            adj.as_ref().map(|(_, s)| s.as_str()),
            lang,
            grammar,
        ) {
            parts.push(np);
        }
        if !parts.is_empty() {
            return format!("{}{}.", parts.join(" "), tail);
        }
    }

    // 5. Visual / noun-centric perceptual summary.
    let mut head_np = compose_np(
        loc_or_obj.as_ref().map(|(_, s)| s.as_str()),
        adj.as_ref().map(|(_, s)| s.as_str()),
        lang,
        grammar,
    );
    if head_np.is_none() {
        head_np = compose_np(
            direct_obj.as_ref().map(|(_, s)| s.as_str()),
            direct_obj_adj.as_deref(),
            lang,
            grammar,
        );
    }
    if head_np.is_none() {
        head_np = subj.map(|(_, s)| s);
    }

    if let Some(np) = head_np {
        let mut rem: Vec<String> = Vec::new();
        for w in extras {
            if w != np && !rem.contains(&w) {
                rem.push(w);
                if rem.len() >= 2 {
                    break;
                }
            }
        }
        if is_pt {
            if rem.is_empty() {
                return format!("percebendo {}{}.", np, tail);
            } else {
                return format!("percebendo {} (com {}){}.", np, rem.join(", "), tail);
            }
        } else if rem.is_empty() {
            return format!("perceiving {}{}.", np, tail);
        } else {
            return format!("perceiving {} (with {}){}.", np, rem.join(", "), tail);
        }
    }

    let raw_labels: Vec<String> = active
        .iter()
        .take(4)
        .map(|(_, l, _)| clean_label(l))
        .collect();
    if raw_labels.is_empty() {
        if is_pt {
            "pensamento silencioso.".to_string()
        } else {
            "quiet thought.".to_string()
        }
    } else {
        format!("{}{}.", raw_labels.join(", "), tail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_memory::seed_english_lexicon;

    #[test]
    fn generator_respects_en_and_pt_adjective_word_order() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let forest_id = mem
            .bind_translation_online(&en, "forest", &pt, "floresta", Some(PartOfSpeech::Noun))
            .unwrap();
        let warm_id = mem
            .bind_translation_online(&en, "warm", &pt, "quente", Some(PartOfSpeech::Adjective))
            .unwrap();
        let walk_id = mem
            .bind_translation_online(&en, "walk", &pt, "caminhar", Some(PartOfSpeech::MotionVerb))
            .unwrap();
        let river_id = mem
            .bind_translation_online(&en, "river", &pt, "rio", Some(PartOfSpeech::Noun))
            .unwrap();

        let active = vec![
            (walk_id, "walk".to_string(), 0.9),
            (forest_id, "forest".to_string(), 0.9),
            (warm_id, "warm".to_string(), 0.8),
        ];
        let recalled = vec![(river_id, "river".to_string(), 0.7)];

        let en_out = generate_conceptual_response(&mem, &en, &active, &recalled, &[], 0.2);
        assert!(
            en_out.contains("warm forest") && en_out.contains("recalling river"),
            "unexpected EN response: {en_out}"
        );

        let pt_out = generate_conceptual_response(&mem, &pt, &active, &recalled, &[], 0.2);
        assert!(
            pt_out.contains("floresta quente") && pt_out.contains("lembrando rio"),
            "unexpected PT response: {pt_out}"
        );
    }

    #[test]
    fn generator_verbalizes_induction_and_visual_perception() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let beach_id = mem
            .bind_translation_online(&en, "beach", &pt, "praia", Some(PartOfSpeech::Noun))
            .unwrap();
        let ocean_id = mem
            .bind_translation_online(&en, "ocean", &pt, "oceano", Some(PartOfSpeech::Noun))
            .unwrap();

        let vis_resp = generate_conceptual_response(
            &mem,
            &pt,
            &[(beach_id, "praia".to_string(), 0.95)],
            &[(ocean_id, "oceano".to_string(), 0.82)],
            &[],
            0.1,
        );
        assert!(
            vis_resp.starts_with("percebendo praia") && vis_resp.contains("lembrando oceano"),
            "unexpected visual PT response: {vis_resp}"
        );

        let valdris_id = ConceptId(999);
        let ind_resp = generate_conceptual_response(
            &mem,
            &pt,
            &[(beach_id, "praia".to_string(), 0.9)],
            &[(ocean_id, "oceano".to_string(), 0.7)],
            &[CognitiveAction::InduceConcept {
                surface: "valdris".to_string(),
                lang: pt.clone(),
                pos: PartOfSpeech::ProperNoun,
                category: SemanticCategory::Location,
                assigned_id: valdris_id,
            }],
            0.8,
        );
        assert!(
            ind_resp.contains("aprendi novo lugar 'valdris'") && ind_resp.contains("praia"),
            "unexpected PT induction response: {ind_resp}"
        );
    }

    #[test]
    fn generator_preserves_agent_verb_patient_location_clause() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();

        let add = |m: &mut neuroaxis_memory::AssociativeMemory, w: &str, cat, pos, seed: u64| {
            let emb = neuroaxis_core::l2_normalize(&[if seed.is_multiple_of(2) { 1.0 } else { -1.0 }; 32]);
            let cid = m.insert_concept(cat, pos, None, emb, None, 0).unwrap();
            m.bind_lexeme_hebbian(w, LanguageTag::en(), cid, 0.94);
            cid
        };

        let bird = add(&mut mem, "bird", SemanticCategory::LivingBeing, PartOfSpeech::Noun, 1);
        let cat = add(&mut mem, "cat", SemanticCategory::LivingBeing, PartOfSpeech::Noun, 2);
        let chase = add(&mut mem, "chase", SemanticCategory::Action, PartOfSpeech::Verb, 3);
        let small = add(&mut mem, "small", SemanticCategory::Property, PartOfSpeech::Adjective, 4);
        let in_prep = add(&mut mem, "in", SemanticCategory::SpatialRelation, PartOfSpeech::SpatialPreposition, 5);
        let garden = add(&mut mem, "garden", SemanticCategory::Location, PartOfSpeech::Noun, 6);

        assert!(bird.0 < cat.0);
        let active = vec![
            (cat, "cat".to_string(), 0.94),
            (chase, "chase".to_string(), 0.94),
            (small, "small".to_string(), 0.94),
            (bird, "bird".to_string(), 0.94),
            (in_prep, "in".to_string(), 0.55),
            (garden, "garden".to_string(), 0.94),
        ];

        let out = generate_conceptual_response(&mem, &en, &active, &[], &[], 0.1);
        assert_eq!(out, "cat chase small bird in garden.");
    }
}
