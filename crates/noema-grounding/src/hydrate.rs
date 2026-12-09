//! Hydrates [`AssociativeMemory`] with trained `256d` WordNet concepts, visual prototypes,
//! WordNet relations, irregular morphology tables, and functional grammar words.

use std::collections::{HashSet, VecDeque};

use burn::prelude::*;
use noema_core::{ConceptId, LanguageTag, PartOfSpeech, SemanticCategory, blend_unit_vecs};
use noema_ingest::{Cifar100Split, WordNetCorpus, WordNetSynset};
use noema_memory::AssociativeMemory;

use crate::GroundingError;
use crate::eval::encode_concepts_matrix;
use crate::features::build_image_batch;
use crate::lexicon::SelectedLexicon;
use crate::model::ConceptualGroundingModel;

fn refine_hydrated_category(wn: &WordNetCorpus, syn: &WordNetSynset) -> SemanticCategory {
    if syn.pos != PartOfSpeech::Noun
        || syn.category == SemanticCategory::Location
        || syn.category == SemanticCategory::LivingBeing
    {
        return syn.category;
    }

    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(syn.key);
    queue.push_back((syn.key, 0usize));

    while let Some((key, depth)) = queue.pop_front() {
        let Some(anc) = wn.synsets.get(&key) else {
            continue;
        };
        if anc.lex_filenum == 15
            || anc.lemmas.iter().any(|lemma| {
                matches!(
                    lemma.as_str(),
                    "location"
                        | "region"
                        | "geographic_area"
                        | "geographical_area"
                        | "body_of_water"
                        | "geological_formation"
                        | "land"
                        | "tract"
                        | "forest"
                        | "woodland"
                        | "building"
                        | "edifice"
                        | "room"
                        | "dwelling"
                        | "housing"
                        | "bridge"
                        | "municipality"
                        | "urban_area"
                        | "thoroughfare"
                        | "road"
                )
            })
        {
            return SemanticCategory::Location;
        }
        if depth < 6 {
            for ptr in &anc.pointers {
                if (ptr.symbol == "@" || ptr.symbol == "@i") && visited.insert(ptr.target) {
                    queue.push_back((ptr.target, depth + 1));
                }
            }
        }
    }

    syn.category
}

/// Computes normalized `256d` visual prototype vectors per CIFAR-100 class from `VisionBackbone`.
pub fn compute_visual_prototypes(
    model: &ConceptualGroundingModel,
    split: &Cifar100Split,
    num_classes: usize,
    samples_per_class: usize,
    device: &Device,
) -> Result<Vec<Vec<f32>>, GroundingError> {
    let dim = model.dim();
    let infer_device = device.clone().without_autodiff();
    let valid_model = model.clone().valid().to_device(&infer_device);

    let mut protos = Vec::with_capacity(num_classes);
    for class_idx in 0..num_classes {
        let mut indices = split.indices_for_fine_class(class_idx);
        indices.truncate(samples_per_class);
        if indices.is_empty() {
            protos.push(vec![0.0; dim]);
            continue;
        }
        let slices: Vec<&[u8]> = indices
            .iter()
            .filter_map(|&i| split.image_slice(i))
            .collect();
        let emb = valid_model
            .vision
            .forward(build_image_batch(&slices, None, &infer_device));
        let vecs = emb
            .try_into_data()
            .map_err(|e| GroundingError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| GroundingError::TensorRead(e.to_string()))?;

        let parts: Vec<(&[f32], f32)> = vecs.chunks_exact(dim).map(|r| (r, 1.0)).collect();
        protos.push(blend_unit_vecs(&parts, dim));
    }

    Ok(protos)
}

/// Hydrates a fresh [`AssociativeMemory`] (`dim = model.dim()`) from the trained
/// [`ConceptualGroundingModel`], WordNet [`SelectedLexicon`], and CIFAR-100 prototypes.
pub fn hydrate_grounded_memory(
    model: &ConceptualGroundingModel,
    wn: &WordNetCorpus,
    lexicon: &SelectedLexicon,
    train_split: &Cifar100Split,
    device: &Device,
) -> Result<AssociativeMemory, GroundingError> {
    let dim = model.dim();
    let mut mem = AssociativeMemory::new(dim);
    mem.set_max_episodes(2048);
    let en = LanguageTag::en();

    let syn_refs: Vec<&WordNetSynset> = lexicon.concepts.iter().collect();
    let concept_vecs = encode_concepts_matrix(model, &syn_refs, false, device)?;
    let visual_protos = compute_visual_prototypes(
        model,
        train_split,
        lexicon.cifar_indices.len(),
        32,
        device,
    )?;

    let mut cifar_lookup = vec![None; lexicon.concepts.len()];
    for (vis_class, &lex_idx) in lexicon.cifar_indices.iter().enumerate() {
        cifar_lookup[lex_idx] = Some(vis_class);
    }

    let mut lex_to_cid: Vec<ConceptId> = Vec::with_capacity(lexicon.concepts.len());

    for (lex_idx, syn) in lexicon.concepts.iter().enumerate() {
        let emb = concept_vecs[lex_idx * dim..(lex_idx + 1) * dim].to_vec();
        let vis_proto = cifar_lookup[lex_idx].map(|c| visual_protos[c].clone());

        let cid = mem.insert_concept_with_synset(
            refine_hydrated_category(wn, syn),
            syn.pos,
            Some(syn.gloss.clone()),
            Some(syn.key.to_string()),
            emb,
            vis_proto,
            0,
        )?;
        lex_to_cid.push(cid);

        for lemma in &syn.lemmas {
            let is_primary = mem.lookup_lexeme(&en, lemma).is_none();
            let base_conf: f32 = if cifar_lookup[lex_idx].is_some() {
                0.96
            } else if is_primary {
                0.90
            } else {
                0.76
            };
            let base_conf = if syn.pos == PartOfSpeech::MotionVerb
                && matches!(
                    lemma.as_str(),
                    "enter" | "walk" | "go" | "run" | "arrive" | "travel"
                ) {
                base_conf.max(0.93)
            } else {
                base_conf
            };
            mem.bind_lexeme_hebbian(lemma, en.clone(), cid, base_conf);
            if lemma.contains('_') {
                let spaced = lemma.replace('_', " ");
                mem.bind_lexeme_hebbian(&spaced, en.clone(), cid, (base_conf - 0.04).max(0.5));
            }
            if lemma == "refrigerator" || lemma == "electric_refrigerator" {
                mem.bind_lexeme_hebbian("fridge", en.clone(), cid, 0.85);
            }
        }
    }

    // Wire WordNet hypernym / meronym / holonym / similar relations as initial Hebbian links.
    for &(u, v, _) in &lexicon.relation_edges {
        let cu = lex_to_cid[u];
        let cv = lex_to_cid[v];
        let prev = mem.synapse_weight(cu, cv);
        if prev < 0.72 {
            mem.add_synapse(cu, cv, 0.72);
        }
    }

    // Register official WordNet irregular morphology exceptions.
    for (_pos, inflected, base) in &wn.exceptions {
        mem.register_inflection(en.clone(), inflected, base);
    }

    // Seed closed-class English function words (determiners, copulas, auxiliaries,
    // degree/manner adverbs, prepositions, pronouns) omitted or underspecified in WordNet.
    let function_words: &[(&str, PartOfSpeech, SemanticCategory)] = &[
        ("the", PartOfSpeech::Determiner, SemanticCategory::Abstract),
        ("a", PartOfSpeech::Determiner, SemanticCategory::Abstract),
        ("an", PartOfSpeech::Determiner, SemanticCategory::Abstract),
        ("this", PartOfSpeech::Determiner, SemanticCategory::Abstract),
        ("that", PartOfSpeech::Determiner, SemanticCategory::Abstract),
        ("my", PartOfSpeech::Determiner, SemanticCategory::Abstract),
        ("her", PartOfSpeech::Determiner, SemanticCategory::Abstract),
        ("his", PartOfSpeech::Determiner, SemanticCategory::Abstract),
        ("their", PartOfSpeech::Determiner, SemanticCategory::Abstract),
        ("our", PartOfSpeech::Determiner, SemanticCategory::Abstract),
        ("its", PartOfSpeech::Determiner, SemanticCategory::Abstract),
        ("she", PartOfSpeech::Pronoun, SemanticCategory::LivingBeing),
        ("he", PartOfSpeech::Pronoun, SemanticCategory::LivingBeing),
        ("they", PartOfSpeech::Pronoun, SemanticCategory::LivingBeing),
        ("it", PartOfSpeech::Pronoun, SemanticCategory::Abstract),
        ("is", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("was", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("were", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("are", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("am", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("be", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("can", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("could", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("will", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("would", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("should", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("must", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("did", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("does", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("might", PartOfSpeech::Verb, SemanticCategory::Abstract),
        ("very", PartOfSpeech::Adverb, SemanticCategory::Property),
        ("quite", PartOfSpeech::Adverb, SemanticCategory::Property),
        ("extremely", PartOfSpeech::Adverb, SemanticCategory::Property),
        ("so", PartOfSpeech::Adverb, SemanticCategory::Property),
        ("too", PartOfSpeech::Adverb, SemanticCategory::Property),
        ("rather", PartOfSpeech::Adverb, SemanticCategory::Property),
        ("really", PartOfSpeech::Adverb, SemanticCategory::Property),
        ("remarkably", PartOfSpeech::Adverb, SemanticCategory::Property),
        ("quickly", PartOfSpeech::Adverb, SemanticCategory::Action),
        ("slowly", PartOfSpeech::Adverb, SemanticCategory::Action),
        ("carefully", PartOfSpeech::Adverb, SemanticCategory::Action),
        ("loudly", PartOfSpeech::Adverb, SemanticCategory::Action),
        ("quietly", PartOfSpeech::Adverb, SemanticCategory::Action),
        ("suddenly", PartOfSpeech::Adverb, SemanticCategory::Action),
        ("and", PartOfSpeech::Conjunction, SemanticCategory::Abstract),
        ("or", PartOfSpeech::Conjunction, SemanticCategory::Abstract),
        ("but", PartOfSpeech::Conjunction, SemanticCategory::Abstract),
        ("with", PartOfSpeech::Preposition, SemanticCategory::Abstract),
        ("without", PartOfSpeech::Preposition, SemanticCategory::Abstract),
        ("using", PartOfSpeech::Preposition, SemanticCategory::Abstract),
        ("on", PartOfSpeech::Preposition, SemanticCategory::SpatialRelation),
        ("by", PartOfSpeech::Preposition, SemanticCategory::Abstract),
        ("for", PartOfSpeech::Preposition, SemanticCategory::Abstract),
        ("of", PartOfSpeech::Preposition, SemanticCategory::Abstract),
        ("to", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("toward", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("towards", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("into", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("in", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("near", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("at", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("from", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("across", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("through", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("inside", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("outside", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("beyond", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("beside", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("around", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("over", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("under", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
    ];

    for &(word, pos, cat) in function_words {
        let already_has_pos = mem
            .lookup_lexeme(&en, word)
            .map(|hits| {
                hits.iter().any(|&(cid, _)| {
                    mem.concept(cid)
                        .map(|c| c.canonical_pos == pos)
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false);
        if !already_has_pos {
            let emb = noema_core::deterministic_unit_vec(
                noema_core::stable_hash(word.as_bytes()),
                dim,
            );
            let cid = mem.insert_concept(cat, pos, Some(format!("English {pos:?}")), emb, None, 0)?;
            let bind_conf = match pos {
                PartOfSpeech::Determiner
                | PartOfSpeech::Pronoun
                | PartOfSpeech::SpatialPreposition
                | PartOfSpeech::Preposition
                | PartOfSpeech::Conjunction => 0.97,
                // Keep modal/copula verbs slightly below 0.96 so CIFAR nouns (e.g. "can") remain primary under Noun hints, while Verb hints promote them cleanly.
                _ => 0.88,
            };
            mem.bind_lexeme_hebbian(word, en.clone(), cid, bind_conf);
        }
    }

    // Ensure canonical spatial anchor `"place"` resolves to a Location Noun rather than a WordNet
    // job/post homograph (`lex=4`), keeping Location concept induction anchored cleanly.
    let loc_place_cid = mem.lookup_lexeme(&en, "place").and_then(|hits| {
        hits.iter().find_map(|&(cid, _)| {
            mem.concept(cid).and_then(|c| {
                (c.canonical_pos == PartOfSpeech::Noun && c.category == SemanticCategory::Location)
                    .then_some(cid)
            })
        })
    });
    if let Some(cid) = loc_place_cid {
        mem.bind_lexeme_hebbian("place", en.clone(), cid, 0.94);
    } else {
        let place_emb = mem.location_prototype().to_vec();
        let cid = mem.insert_concept(
            SemanticCategory::Location,
            PartOfSpeech::Noun,
            Some("a particular position or region in space".to_string()),
            place_emb,
            None,
            0,
        )?;
        mem.bind_lexeme_hebbian("place", en, cid, 0.94);
    }

    Ok(mem)
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema_ingest::SynsetKey;

    #[test]
    fn refines_spatial_noun_categories_via_wordnet_hypernyms() {
        let noun_data = "\
            09217230 17 n 01 beach 0 001 @ 09287968 n 0000 | sandy shore\n\
            09287968 17 n 01 geological_formation 0 000 | natural geological feature\n\
            03619890 06 n 01 kitchen 0 001 @ 04105893 n 0000 | room for cooking\n\
            04105893 06 n 01 room 0 000 | enclosed space in a building\n\
            03147509 06 n 01 cup 0 001 @ 03094503 n 0000 | small open container\n\
            03094503 06 n 01 container 0 000 | object that holds things\n";

        let wn = WordNetCorpus::from_data_chunks(&[(noun_data, 'n')]).expect("parse WN chunk");

        let beach = &wn.synsets[&SynsetKey::new('n', 9217230)];
        let kitchen = &wn.synsets[&SynsetKey::new('n', 3619890)];
        let cup = &wn.synsets[&SynsetKey::new('n', 3147509)];

        assert_eq!(beach.category, SemanticCategory::PhysicalObject);
        assert_eq!(refine_hydrated_category(&wn, beach), SemanticCategory::Location);
        assert_eq!(refine_hydrated_category(&wn, kitchen), SemanticCategory::Location);
        assert_eq!(refine_hydrated_category(&wn, cup), SemanticCategory::PhysicalObject);
    }
}
