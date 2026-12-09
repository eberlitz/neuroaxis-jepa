//! Hydrates [`AssociativeMemory`] with trained `256d` WordNet concepts, visual prototypes,
//! WordNet relations, irregular morphology tables, and functional grammar words.

use burn::prelude::*;
use noema_core::{ConceptId, LanguageTag, PartOfSpeech, SemanticCategory, blend_unit_vecs};
use noema_ingest::{Cifar100Split, WordNetCorpus, WordNetSynset};
use noema_memory::AssociativeMemory;

use crate::GroundingError;
use crate::eval::encode_concepts_matrix;
use crate::features::build_image_batch;
use crate::lexicon::SelectedLexicon;
use crate::model::ConceptualGroundingModel;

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
            syn.category,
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
            let base_conf = if cifar_lookup[lex_idx].is_some() {
                0.96
            } else if is_primary {
                0.90
            } else {
                0.76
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

    // Seed closed-class English function words (determiners, spatial prepositions, pronouns)
    // which WordNet deliberately omits as open-class entries.
    let function_words: &[(&str, PartOfSpeech, SemanticCategory)] = &[
        ("the", PartOfSpeech::Determiner, SemanticCategory::Abstract),
        ("a", PartOfSpeech::Determiner, SemanticCategory::Abstract),
        ("an", PartOfSpeech::Determiner, SemanticCategory::Abstract),
        ("she", PartOfSpeech::Pronoun, SemanticCategory::LivingBeing),
        ("he", PartOfSpeech::Pronoun, SemanticCategory::LivingBeing),
        ("they", PartOfSpeech::Pronoun, SemanticCategory::LivingBeing),
        ("and", PartOfSpeech::Conjunction, SemanticCategory::Abstract),
        ("with", PartOfSpeech::Preposition, SemanticCategory::Abstract),
        ("to", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("toward", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("towards", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("into", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("in", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("near", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("at", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
        ("from", PartOfSpeech::SpatialPreposition, SemanticCategory::SpatialRelation),
    ];

    for &(word, pos, cat) in function_words {
        if mem.lookup_lexeme(&en, word).is_none() {
            let emb = noema_core::deterministic_unit_vec(
                noema_core::stable_hash(word.as_bytes()),
                dim,
            );
            let cid = mem.insert_concept(cat, pos, Some(format!("English {pos:?}")), emb, None, 0)?;
            mem.bind_lexeme_hebbian(word, en.clone(), cid, 0.95);
        }
    }

    Ok(mem)
}
