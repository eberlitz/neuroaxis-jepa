//! Modular cognitive specialists competing to interpret sensory input and induce concepts.

use noema_core::{
    CognitiveAction, ConceptId, LanguageTag, PartOfSpeech, SemanticCategory, tokenize_words,
};
use noema_memory::{AssociativeMemory, MemoryError};

/// Result produced by processing an utterance through [`SyntacticLocationSpecialist`].
#[derive(Debug, Clone)]
pub struct UtteranceAnalysis {
    pub active_concepts: Vec<(ConceptId, f32)>,
    pub actions: Vec<CognitiveAction>,
}

/// Infers unknown location concepts from compositional POS patterns without labeled NER samples.
///
/// Recognizes patterns such as:
/// - `[MotionVerb | Verb] + [SpatialPreposition] + [Determiner?] + [Unknown]`
/// - `[SpatialPreposition] + [Determiner?] + [Unknown]`
pub struct SyntacticLocationSpecialist;

impl SyntacticLocationSpecialist {
    pub fn analyze(
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        text: &str,
        context_hint: &[f32],
        epoch: u64,
    ) -> Result<UtteranceAnalysis, MemoryError> {
        let tokens = tokenize_words(text);
        let mut active_concepts: Vec<(ConceptId, f32)> = Vec::new();
        let mut actions: Vec<CognitiveAction> = Vec::new();

        // Pass 1: resolve known lexemes and their parts of speech.
        let mut resolved_pos: Vec<PartOfSpeech> = Vec::with_capacity(tokens.len());
        let mut is_unknown: Vec<bool> = Vec::with_capacity(tokens.len());

        for tok in &tokens {
            let pos_hint = match resolved_pos.last().copied() {
                Some(PartOfSpeech::Determiner | PartOfSpeech::SpatialPreposition) => {
                    Some(PartOfSpeech::Noun)
                }
                Some(PartOfSpeech::Noun | PartOfSpeech::ProperNoun | PartOfSpeech::Pronoun) => {
                    Some(PartOfSpeech::Verb)
                }
                _ => None,
            };
            let hits = memory.resolve_lexeme_with_hint(lang, tok, pos_hint);
            if let Some(&(cid, conf)) = hits.first() {
                let pos = memory
                    .concept(cid)
                    .map(|c| c.canonical_pos)
                    .unwrap_or(PartOfSpeech::Unknown);
                let weight = match pos {
                    PartOfSpeech::Determiner | PartOfSpeech::Conjunction => 0.25,
                    PartOfSpeech::SpatialPreposition | PartOfSpeech::Preposition => 0.55,
                    _ => conf.clamp(0.5, 1.0),
                };
                active_concepts.push((cid, weight));
                resolved_pos.push(pos);
                is_unknown.push(false);
                continue;
            }
            resolved_pos.push(PartOfSpeech::Unknown);
            is_unknown.push(true);
        }

        // Pass 2: check syntactic location frames for unknown surface tokens.
        for i in 0..tokens.len() {
            if !is_unknown[i] {
                continue;
            }
            let preceded_by_spatial_frame = match i {
                0 => false,
                1 => resolved_pos[0] == PartOfSpeech::SpatialPreposition,
                2 => {
                    resolved_pos[1] == PartOfSpeech::SpatialPreposition
                        || (resolved_pos[0] == PartOfSpeech::SpatialPreposition
                            && resolved_pos[1] == PartOfSpeech::Determiner)
                }
                _ => {
                    let p1 = resolved_pos[i - 1];
                    let p2 = resolved_pos[i - 2];
                    let p3 = resolved_pos[i - 3];
                    (p1 == PartOfSpeech::SpatialPreposition
                        && matches!(p2, PartOfSpeech::MotionVerb | PartOfSpeech::Verb))
                        || (p1 == PartOfSpeech::Determiner
                            && p2 == PartOfSpeech::SpatialPreposition
                            && matches!(p3, PartOfSpeech::MotionVerb | PartOfSpeech::Verb | PartOfSpeech::Unknown))
                        || p1 == PartOfSpeech::SpatialPreposition
                }
            };

            if preceded_by_spatial_frame {
                let assigned_id = memory.induce_concept(
                    &tokens[i],
                    lang.clone(),
                    PartOfSpeech::ProperNoun,
                    SemanticCategory::Location,
                    context_hint,
                    &active_concepts,
                    epoch,
                )?;
                active_concepts.push((assigned_id, 1.0));
                actions.push(CognitiveAction::InduceConcept {
                    surface: tokens[i].clone(),
                    lang: lang.clone(),
                    pos: PartOfSpeech::ProperNoun,
                    category: SemanticCategory::Location,
                    assigned_id,
                });
            }
        }

        Ok(UtteranceAnalysis {
            active_concepts,
            actions,
        })
    }
}

/// Grounds surface words from any language onto existing visual concepts when
/// presented together in a `MultimodalEpisode`.
pub struct MultimodalLanguageSpecialist;

impl MultimodalLanguageSpecialist {
    pub fn ground(
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        text: &str,
        visual_embedding: &[f32],
    ) -> UtteranceAnalysis {
        let mut active_concepts: Vec<(ConceptId, f32)> = Vec::new();
        let mut actions: Vec<CognitiveAction> = Vec::new();

        let visual_matches = memory.match_visual_prototype(visual_embedding, 0.25);
        for &(cid, sim) in visual_matches.iter().take(3) {
            active_concepts.push((cid, sim));
        }

        if let Some(&(top_concept, sim)) = visual_matches.first() {
            let tokens = tokenize_words(text);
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

                // Skip trivial English articles when grounding another language unless unknown.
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

        UtteranceAnalysis {
            active_concepts,
            actions,
        }
    }
}
