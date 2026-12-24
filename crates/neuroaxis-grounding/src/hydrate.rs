//! Hydrates [`AssociativeMemory`] with trained `512d` WordNet concepts, optional visual prototypes,
//! WordNet relations, irregular morphology tables, and functional grammar words.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;
use std::time::UNIX_EPOCH;

use burn::prelude::*;
use neuroaxis_core::{
    ConceptId, DEFAULT_CONCEPT_DIM, LanguageTag, PartOfSpeech, SemanticCategory,
    SemanticRelationKind, blend_unit_vecs,
};
use neuroaxis_ingest::{
    OpenWordNetPt, SynsetKey, WordNetCorpus, WordNetSynset, ensure_wordnet30,
    extended_pointer_to_relation, pointer_to_relation,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::GroundingError;
use crate::eval::encode_concepts_matrix;
use crate::features::build_image_batch;
use crate::lexicon::SelectedLexicon;
use crate::model::ConceptualGroundingModel;
use crate::train::VisualGroundingSplit;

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

/// Computes normalized visual prototype vectors per visual concept class from `VisionBackbone`.
pub fn compute_visual_prototypes(
    model: &ConceptualGroundingModel,
    split: &VisualGroundingSplit,
    num_classes: usize,
    samples_per_class: usize,
    device: &Device,
) -> Result<Vec<Vec<f32>>, GroundingError> {
    let dim = model.dim();
    let infer_device = device.clone().without_autodiff();
    let valid_model = model.clone().valid().to_device(&infer_device);

    let mut protos = Vec::with_capacity(num_classes);
    for class_idx in 0..num_classes {
        let mut indices = split.indices_for_class(class_idx);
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
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| GroundingError::TensorRead(e.to_string()))?;

        let parts: Vec<(&[f32], f32)> = vecs.chunks_exact(dim).map(|r| (r, 1.0)).collect();
        protos.push(blend_unit_vecs(&parts, dim));
    }

    Ok(protos)
}

/// Default WordNet concept capacity hydrated for interactive `neuroaxis chat` / Inspector sessions.
pub const DEFAULT_INTERACTIVE_CONCEPTS: usize = 30_000;

const LEXICON_CACHE_SCHEMA_VERSION: u32 = 5;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct LexiconCacheMeta {
    schema_version: u32,
    max_concepts: usize,
    dim: usize,
    ckpt_size: u64,
    ckpt_mtime_secs: u64,
}

fn preferred_display_lemma(lemmas: &[String]) -> Option<&str> {
    let first = lemmas.first()?;
    if first.contains('_') {
        if let Some(single) = lemmas.iter().find(|l| !l.contains('_') && l.len() >= 2) {
            return Some(single.as_str());
        }
    }
    Some(first.as_str())
}

/// Hydrates a fresh [`AssociativeMemory`] (`dim = model.dim()`) from the trained
/// [`ConceptualGroundingModel`], WordNet [`SelectedLexicon`], and optional visual prototypes.
pub fn hydrate_grounded_memory(
    model: &ConceptualGroundingModel,
    wn: &WordNetCorpus,
    lexicon: &SelectedLexicon,
    visual_split: Option<&VisualGroundingSplit>,
    device: &Device,
) -> Result<AssociativeMemory, GroundingError> {
    let dim = model.dim();
    let mut mem = AssociativeMemory::new(dim);
    mem.set_max_episodes(2048);
    let en = LanguageTag::en();

    let syn_refs: Vec<&WordNetSynset> = lexicon.concepts.iter().collect();
    let concept_vecs = encode_concepts_matrix(model, &syn_refs, false, device)?;
    let visual_protos = match visual_split {
        Some(split) if split.num_images > 0 && !lexicon.visual_indices.is_empty() => {
            compute_visual_prototypes(model, split, lexicon.visual_indices.len(), 32, device)?
        }
        _ => Vec::new(),
    };

    let mut vis_lookup = vec![None; lexicon.concepts.len()];
    if !visual_protos.is_empty() {
        for (vis_class, &lex_idx) in lexicon.visual_indices.iter().enumerate() {
            vis_lookup[lex_idx] = Some(vis_class);
        }
    }

    let mut lex_to_cid: Vec<ConceptId> = Vec::with_capacity(lexicon.concepts.len());

    for (lex_idx, syn) in lexicon.concepts.iter().enumerate() {
        let emb = concept_vecs[lex_idx * dim..(lex_idx + 1) * dim].to_vec();
        let vis_proto = vis_lookup[lex_idx].map(|c| visual_protos[c].clone());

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

        if let Some(primary_display) = preferred_display_lemma(&syn.lemmas) {
            mem.set_canonical_label(cid, en.clone(), primary_display);
        }

        for (lemma_idx, lemma) in syn.lemmas.iter().enumerate() {
            let wn_rank = wn.sense_rank(lemma, syn.key);
            let is_primary_wn = wn_rank == Some(0);
            let is_primary = mem
                .lookup_lexeme(&en, lemma)
                .map(|hits| hits.iter().all(|&(_, w)| w < 0.90))
                .unwrap_or(true);
            let base_conf: f32 = if lemma_idx == 0 {
                let head_conf: f32 = if vis_lookup[lex_idx].is_some() {
                    0.96
                } else if is_primary_wn {
                    0.94
                } else if wn_rank.is_some() {
                    // Explicit secondary WordNet senses stay below Sense #1 even if visited first in BFS.
                    0.84
                } else if is_primary {
                    0.92
                } else {
                    0.86
                };
                if syn.pos == PartOfSpeech::MotionVerb
                    && matches!(
                        lemma.as_str(),
                        "enter" | "walk" | "go" | "run" | "arrive" | "travel"
                    )
                {
                    head_conf.max(0.93)
                } else {
                    head_conf
                }
            } else if is_primary_wn {
                0.90
            } else if lemma.contains('_') {
                0.72
            } else {
                0.78
            };
            mem.bind_lexeme_hebbian(lemma, en.clone(), cid, base_conf);
            if lemma.contains('_') {
                let spaced = lemma.replace('_', " ");
                mem.bind_lexeme_hebbian(&spaced, en.clone(), cid, (base_conf - 0.04).max(0.50));
            }
            if lemma == "refrigerator" || lemma == "electric_refrigerator" {
                mem.bind_lexeme_hebbian("fridge", en.clone(), cid, 0.85);
            }
        }
    }

    // Wire WordNet hypernym / meronym / holonym / similar relations as initial Hebbian links,
    // and seed confirmed Dictionary typed Hypernym / PartOf edges protected from corpus pruning.
    let mut dict_edges: Vec<(ConceptId, SemanticRelationKind, ConceptId, f32)> = Vec::new();
    for &(u, v, rel) in &lexicon.relation_edges {
        let (Some(&cu), Some(&cv)) = (lex_to_cid.get(u), lex_to_cid.get(v)) else {
            continue;
        };
        if rel != SemanticRelationKind::Antonym {
            let prev = mem.synapse_weight(cu, cv);
            if prev < 0.72 {
                mem.add_synapse(cu, cv, 0.72);
            }
        }
        match rel {
            SemanticRelationKind::Hypernym => {
                dict_edges.push((cu, SemanticRelationKind::Hypernym, cv, 0.85));
            }
            SemanticRelationKind::Holonym => {
                dict_edges.push((cu, SemanticRelationKind::PartOf, cv, 0.80));
            }
            SemanticRelationKind::Similar => {
                dict_edges.push((cu, SemanticRelationKind::Similar, cv, 0.88));
            }
            SemanticRelationKind::Antonym => {
                dict_edges.push((cu, SemanticRelationKind::Antonym, cv, 0.90));
            }
            _ => {}
        }
    }
    let _ = mem.seed_dictionary_relations_bulk(&dict_edges);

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
            let emb = neuroaxis_core::deterministic_unit_vec(
                neuroaxis_core::stable_hash(word.as_bytes()),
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

fn checkpoint_fingerprint(ckpt_path: &Path) -> Result<(u64, u64), GroundingError> {
    let meta = fs::metadata(ckpt_path).map_err(|e| {
        GroundingError::Store(format!(
            "failed reading metadata for '{}': {e}",
            ckpt_path.display()
        ))
    })?;
    let mtime_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    Ok((meta.len(), mtime_secs))
}

/// Loads a cached hydrated [`AssociativeMemory`] for `(max_concepts, DEFAULT_CONCEPT_DIM)`
/// from `cache_dir`, or delegates to [`load_or_hydrate_cached_memory_for_dim`].
///
/// Returns `(memory, cache_hit)`.
pub fn load_or_hydrate_cached_memory(
    cache_dir: &Path,
    ckpt_path: &Path,
    max_concepts: usize,
    device: &Device,
) -> Result<(AssociativeMemory, bool), GroundingError> {
    load_or_hydrate_cached_memory_for_dim(
        cache_dir,
        ckpt_path,
        max_concepts,
        DEFAULT_CONCEPT_DIM,
        device,
    )
}

/// Loads a cached hydrated [`AssociativeMemory`] for explicit `(max_concepts, dim)` from
/// `cache_dir` when its checkpoint fingerprint matches, or hydrates from WordNet + CIFAR-100 +
/// `ckpt_path` and writes the fast CBOR v4 cache atomically.
///
/// Returns `(memory, cache_hit)`.
pub fn load_or_hydrate_cached_memory_for_dim(
    cache_dir: &Path,
    ckpt_path: &Path,
    max_concepts: usize,
    dim: usize,
    device: &Device,
) -> Result<(AssociativeMemory, bool), GroundingError> {
    let dim = dim.max(1);
    let (ckpt_size, ckpt_mtime_secs) = checkpoint_fingerprint(ckpt_path)?;
    let expected_meta = LexiconCacheMeta {
        schema_version: LEXICON_CACHE_SCHEMA_VERSION,
        max_concepts,
        dim,
        ckpt_size,
        ckpt_mtime_secs,
    };

    let cbor_path = cache_dir.join(format!(
        "hydrated_memory_{max_concepts}_{dim}d_v{LEXICON_CACHE_SCHEMA_VERSION}.cbor"
    ));
    let meta_path = cache_dir.join(format!(
        "hydrated_memory_{max_concepts}_{dim}d_v{LEXICON_CACHE_SCHEMA_VERSION}.meta.json"
    ));

    if cbor_path.is_file() && meta_path.is_file() {
        if let Ok(meta_bytes) = fs::read(&meta_path) {
            if let Ok(disk_meta) = serde_json::from_slice::<LexiconCacheMeta>(&meta_bytes) {
                if disk_meta == expected_meta {
                    if let Ok(mem) = AssociativeMemory::load_cbor(&cbor_path) {
                        return Ok((mem, true));
                    }
                }
            }
        }
    }

    let infer_device = device.clone().without_autodiff();
    let paths = ensure_wordnet30(cache_dir)?;
    let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)?;
    let lexicon = SelectedLexicon::build(&wn, &[], max_concepts);
    let grounding_model = ConceptualGroundingModel::new(dim, &infer_device).load_checkpoint(ckpt_path)?;
    let mut mem = hydrate_grounded_memory(&grounding_model, &wn, &lexicon, None, &infer_device)?;

    if let Some(data_root) = cache_dir.parent() {
        let train_dir = data_root.join("train");
        let eval_dir = data_root.join("eval");
        let eval_opt = eval_dir.is_dir().then_some(eval_dir.as_path());
        let pt_tab = train_dir.join("wordnet_pt").join("wn-data-por.tab");
        if pt_tab.is_file() {
            if let Ok(own_pt) = OpenWordNetPt::load(&pt_tab) {
                let _ = hydrate_openwordnet_pt(&mut mem, &own_pt);
            }
        }
        let atomic_tsv = train_dir.join("atomic2020").join("train.tsv");
        if atomic_tsv.is_file() {
            let _ = crate::atomic2020_hydrate::hydrate_atomic2020(
                &mut mem,
                &atomic_tsv,
                eval_opt,
                &crate::atomic2020_hydrate::Atomic2020HydrationConfig::default(),
            );
        }
        let vg_dir = train_dir.join("visual_genome");
        if vg_dir.join("relationships.json").is_file() && vg_dir.join("image_data.json").is_file() {
            let coco_val_ids = neuroaxis_ingest::load_coco_val_image_ids(
                &eval_dir.join("coco2017").join("annotations").join("captions_val2017.json"),
            );
            let empty_dhash = HashSet::new();
            let _ = crate::visual_genome_hydrate::hydrate_visual_genome(
                &mut mem,
                &vg_dir,
                &coco_val_ids,
                &empty_dhash,
                eval_opt,
                &crate::visual_genome_hydrate::VgHydrationConfig::default(),
            );
        }
    }

    if fs::create_dir_all(cache_dir).is_ok() && mem.save_cbor(&cbor_path).is_ok() {
        if let Ok(meta_json) = serde_json::to_vec(&expected_meta) {
            let tmp_meta = meta_path.with_extension("json.part");
            if fs::write(&tmp_meta, meta_json).is_ok() {
                let _ = fs::rename(&tmp_meta, &meta_path);
            }
        }
    }

    Ok((mem, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_ingest::SynsetKey;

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

    #[test]
    fn canonical_display_prefers_headwords_over_secondary_synonyms() {
        let noun_data = "\
            01133281 04 n 02 management 0 direction 0 000 | the act of managing something\n\
            13827426 24 n 01 direction 0 000 | spatial course along which something points\n";
        let verb_data = "\
            01346003 35 v 02 open 0 open_up 0 000 | cause to open or to become open\n\
            01904930 38 v 02 walk 0 take_the_air 0 000 | use one's feet to advance\n\
            01920000 38 v 02 take_the_air 0 walk 0 000 | take a brief stroll outside\n";

        let wn = WordNetCorpus::from_data_chunks(&[(noun_data, 'n'), (verb_data, 'v')])
            .expect("parse synthetic WN chunk");
        let lexicon = SelectedLexicon::build(&wn, &[], 32);
        let device = Device::flex();
        let model = ConceptualGroundingModel::new(64, &device);
        let mem = hydrate_grounded_memory(&model, &wn, &lexicon, None, &device)
            .expect("hydrate synthetic memory");
        let en = LanguageTag::en();

        let dir_hits = mem.resolve_lexeme_with_hint(&en, "direction", Some(PartOfSpeech::Noun));
        let top_dir = dir_hits.first().expect("direction resolves").0;
        assert_eq!(mem.label_for(top_dir, &en), "direction");
        assert_eq!(
            mem.concept(top_dir).and_then(|c| c.synset_key.as_deref()),
            Some("n:13827426")
        );

        let open_id = mem
            .resolve_lexeme_with_hint(&en, "open", Some(PartOfSpeech::Verb))
            .first()
            .expect("open resolves")
            .0;
        assert_eq!(mem.label_for(open_id, &en), "open");

        let walk_id = mem
            .resolve_lexeme_with_hint(&en, "walk", Some(PartOfSpeech::MotionVerb))
            .first()
            .expect("walk resolves")
            .0;
        assert_eq!(mem.label_for(walk_id, &en), "walk");
    }

    #[test]
    fn wordnet_sense_one_beats_earlier_visited_secondary_sense() {
        let noun_data = "\
            010153414 18 n 01 cat 0 000 | a spiteful woman gossip\n\
            002121620 05 n 02 cat 0 true_cat 0 000 | feline mammal usually having thick soft fur\n";
        let noun_index = "cat n 2 0 2 1 02121620 10153414\n";
        let wn = WordNetCorpus::from_data_and_index_chunks(&[(noun_data, 'n')], &[(noun_index, 'n')])
            .expect("parse WN data + index");
        let mut lexicon = SelectedLexicon::build(&wn, &[], 16);
        // Force secondary sense first in lexicon order to simulate BFS visiting a secondary sense first.
        lexicon.concepts = vec![
            wn.synsets[&SynsetKey::new('n', 10153414)].clone(),
            wn.synsets[&SynsetKey::new('n', 2121620)].clone(),
        ];

        let device = Device::flex();
        let model = ConceptualGroundingModel::new(64, &device);
        let mem = hydrate_grounded_memory(&model, &wn, &lexicon, None, &device)
            .expect("hydrate memory");
        let en = LanguageTag::en();
        let cat_id = mem
            .resolve_lexeme_with_hint(&en, "cat", Some(PartOfSpeech::Noun))
            .first()
            .expect("cat resolves")
            .0;
        assert_eq!(
            mem.concept(cat_id).and_then(|c| c.synset_key.as_deref()),
            Some("n:02121620"),
            "Sense #1 feline mammal must beat earlier secondary sense"
        );
    }

    #[test]
    fn wordnet_dictionary_relations_hydrate_and_survive_sleep_pruning() {
        let noun_data = "\
            02121620 05 n 01 cat 0 002 @ 02120997 n 0000 #m 02120000 n 0000 | feline mammal\n\
            02120997 05 n 01 feline 0 000 | any of various lithe-bodied carnivorous mammals\n\
            02120000 05 n 01 felidae 0 000 | family of cats\n";
        let noun_index = "cat n 1 0 1 1 02121620\nfeline n 1 0 1 1 02120997\nfelidae n 1 0 1 1 02120000\n";
        let wn = WordNetCorpus::from_data_and_index_chunks(&[(noun_data, 'n')], &[(noun_index, 'n')])
            .expect("parse WN");
        let lexicon = SelectedLexicon::build(&wn, &[], 16);
        let device = Device::flex();
        let model = ConceptualGroundingModel::new(64, &device);
        let mut mem = hydrate_grounded_memory(&model, &wn, &lexicon, None, &device)
            .expect("hydrate memory");
        let en = LanguageTag::en();
        let cat_id = mem.resolve_lexeme_with_hint(&en, "cat", Some(PartOfSpeech::Noun))[0].0;
        let feline_id = mem.resolve_lexeme_with_hint(&en, "feline", Some(PartOfSpeech::Noun))[0].0;

        let rels = mem.all_relations_for(cat_id);
        assert!(
            rels.iter().any(|r| {
                r.relation == SemanticRelationKind::Hypernym
                    && r.target == feline_id
                    && r.source == neuroaxis_memory::RelationSource::Dictionary
            }),
            "expected Dictionary Hypernym edge cat -> feline, got {rels:?}"
        );
        assert!(
            rels.iter()
                .any(|r| r.relation == SemanticRelationKind::PartOf),
            "expected Holonym pointer hydrated as PartOf, got {rels:?}"
        );

        for step in 0..8 {
            mem.prune_relations_in_sleep(100 + step * 50);
        }
        assert_eq!(
            mem.hypernym_chain(cat_id, 2),
            vec![(feline_id, SemanticRelationKind::Hypernym)]
        );
    }

    #[test]
    fn hydrate_openwordnet_pt_binds_zero_duplicate_concepts_with_headword_priority() {
        let mut mem = AssociativeMemory::new(32);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();
        let c1 = mem
            .insert_concept_with_synset(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("domestic canine".to_string()),
                Some("n:02084071".to_string()),
                neuroaxis_core::deterministic_unit_vec(11, 32),
                None,
                0,
            )
            .expect("insert c1");
        mem.bind_lexeme_hebbian("dog", en.clone(), c1, 0.96);
        let c2 = mem
            .insert_concept_with_synset(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("secondary sense".to_string()),
                Some("n:09999999".to_string()),
                neuroaxis_core::deterministic_unit_vec(22, 32),
                None,
                0,
            )
            .expect("insert c2");
        mem.bind_lexeme_hebbian("hound", en, c2, 0.90);

        let own = OpenWordNetPt::from_tab_str(
            "02084071-n\tlemma\tcão\n02084071-n\tlemma\tcachorro\n09999999-n\tlemma\tcão\n",
        );
        let before = mem.concept_count();
        let rep = hydrate_openwordnet_pt(&mut mem, &own);

        assert_eq!(mem.concept_count(), before, "must create zero duplicate concepts");
        assert_eq!(rep.concepts_matched, 2);
        assert!(rep.pt_lemmas_bound >= 3);
        assert_eq!(mem.canonical_label(c1, &pt), Some("cão"));
        let hits = mem.resolve_lexeme(&pt, "cão");
        assert_eq!(hits.first().map(|&(cid, _)| cid), Some(c1));
        assert!(hits.len() >= 2);
    }

    #[test]
    fn hydrate_wordnet_lexical_relations_seeds_similar_and_antonym_with_zero_new_concepts() {
        let adj_data = "\
            01247240 00 a 01 hot 0 002 ! 01251128 a 0101 & 01247999 a 0000 | having a high temperature\n\
            01251128 00 a 01 cold 0 001 ! 01247240 a 0101 | having a low temperature\n\
            01247999 00 a 01 warm 0 001 & 01247240 a 0000 | moderately hot\n";
        let wn = WordNetCorpus::from_data_chunks(&[(adj_data, 'a')]).expect("parse adj");
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();
        let mut ids = Vec::new();
        for (i, (w, key)) in [
            ("hot", "a:01247240"),
            ("cold", "a:01251128"),
            ("warm", "a:01247999"),
        ]
        .iter()
        .enumerate()
        {
            let cid = mem
                .insert_concept_with_synset(
                    SemanticCategory::Property,
                    PartOfSpeech::Adjective,
                    Some(format!("{w} gloss")),
                    Some((*key).to_string()),
                    neuroaxis_core::deterministic_unit_vec((i + 1) as u64, 16),
                    None,
                    0,
                )
                .expect("insert");
            mem.bind_lexeme_hebbian(w, en.clone(), cid, 0.94);
            ids.push(cid);
        }

        let before = mem.concept_count();
        let rep = hydrate_wordnet_lexical_relations(&mut mem, &wn);
        assert_eq!(mem.concept_count(), before);
        assert_eq!(rep.concepts_matched, 3);
        assert!(rep.antonym_edges_added >= 2);
        assert!(rep.similar_edges_added >= 2);
        assert!(
            mem.relations_for(ids[0])
                .iter()
                .any(|&(k, t, _)| k == SemanticRelationKind::Antonym && t == ids[1])
        );
        assert!(
            mem.relations_for(ids[0])
                .iter()
                .any(|&(k, t, _)| k == SemanticRelationKind::Similar && t == ids[2])
        );
        assert_eq!(
            mem.synapse_weight(ids[0], ids[1]),
            0.0,
            "antonyms must not receive positive Hebbian synapses"
        );
    }
}

/// Summary returned by [`hydrate_wordnet_lexical_relations`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WordNetLexicalRelationsReport {
    pub concepts_matched: usize,
    pub similar_edges_added: usize,
    pub antonym_edges_added: usize,
    pub hypernym_edges_added: usize,
}

/// Enriches an existing [`AssociativeMemory`] with WordNet 3.0 `Hypernym` (`@`), `Similar` (`&`/`$`),
/// and `Antonym` (`!`) `Dictionary`-provenance typed relations between already-hydrated `synset_key`
/// concepts, creating **zero** new concepts.
pub fn hydrate_wordnet_lexical_relations(
    mem: &mut AssociativeMemory,
    wn: &WordNetCorpus,
) -> WordNetLexicalRelationsReport {
    let mut key_to_cid: HashMap<String, ConceptId> = HashMap::new();
    for &cid in mem.concept_order() {
        let Some(node) = mem.concept(cid) else {
            continue;
        };
        if node.provisional || node.nameless || mem.is_quarantined(cid) {
            continue;
        }
        if let Some(ref key) = node.synset_key {
            key_to_cid.entry(key.clone()).or_insert(cid);
        }
    }

    let mut report = WordNetLexicalRelationsReport {
        concepts_matched: key_to_cid.len(),
        ..WordNetLexicalRelationsReport::default()
    };
    let mut dict_edges: Vec<(ConceptId, SemanticRelationKind, ConceptId, f32)> = Vec::new();
    let mut seen: HashSet<(ConceptId, SemanticRelationKind, ConceptId)> = HashSet::new();

    for (key, syn) in &wn.synsets {
        let Some(&cu) = key_to_cid.get(&key.to_string()) else {
            continue;
        };
        let mut hyponyms_for_cu = 0usize;
        for ptr in &syn.pointers {
            let sym = ptr.symbol.as_str();
            if let Some(&cv) = key_to_cid.get(&ptr.target.to_string()) {
                if cu == cv {
                    continue;
                }
                match sym {
                    "@" | "@i" => {
                        if seen.insert((cu, SemanticRelationKind::Hypernym, cv)) {
                            dict_edges.push((cu, SemanticRelationKind::Hypernym, cv, 0.85));
                            report.hypernym_edges_added += 1;
                        }
                    }
                    "~" | "~i" => {
                        if hyponyms_for_cu < 8 && seen.insert((cu, SemanticRelationKind::Hyponym, cv)) {
                            dict_edges.push((cu, SemanticRelationKind::Hyponym, cv, 0.78));
                            hyponyms_for_cu += 1;
                        }
                    }
                    "&" | "$" => {
                        if seen.insert((cu, SemanticRelationKind::Similar, cv)) {
                            dict_edges.push((cu, SemanticRelationKind::Similar, cv, 0.88));
                            report.similar_edges_added += 1;
                        }
                        if seen.insert((cv, SemanticRelationKind::Similar, cu)) {
                            dict_edges.push((cv, SemanticRelationKind::Similar, cu, 0.88));
                            report.similar_edges_added += 1;
                        }
                    }
                    "!" => {
                        if seen.insert((cu, SemanticRelationKind::Antonym, cv)) {
                            dict_edges.push((cu, SemanticRelationKind::Antonym, cv, 0.90));
                            report.antonym_edges_added += 1;
                        }
                        if seen.insert((cv, SemanticRelationKind::Antonym, cu)) {
                            dict_edges.push((cv, SemanticRelationKind::Antonym, cu, 0.90));
                            report.antonym_edges_added += 1;
                        }
                    }
                    other => {
                        if let Some(ext_rel) = extended_pointer_to_relation(other) {
                            if seen.insert((cu, ext_rel, cv)) {
                                dict_edges.push((cu, ext_rel, cv, 0.78));
                            }
                        }
                    }
                }
            } else if let Some(mid) = wn.synsets.get(&ptr.target) {
                // Bridge across un-hydrated intermediate WordNet synsets (+0 new concepts).
                match sym {
                    "@" | "@i" => {
                        let mut frontier = vec![mid];
                        for _hop in 0..2 {
                            let mut next_frontier = Vec::new();
                            let mut found_here = false;
                            for m in frontier {
                                for mp in &m.pointers {
                                    if matches!(mp.symbol.as_str(), "@" | "@i") {
                                        if let Some(&cv) = key_to_cid.get(&mp.target.to_string()) {
                                            if cu != cv
                                                && seen.insert((
                                                    cu,
                                                    SemanticRelationKind::Hypernym,
                                                    cv,
                                                ))
                                            {
                                                dict_edges.push((
                                                    cu,
                                                    SemanticRelationKind::Hypernym,
                                                    cv,
                                                    0.78,
                                                ));
                                                report.hypernym_edges_added += 1;
                                                found_here = true;
                                            }
                                        } else if let Some(m2) = wn.synsets.get(&mp.target) {
                                            next_frontier.push(m2);
                                        }
                                    }
                                }
                            }
                            if found_here || next_frontier.is_empty() {
                                break;
                            }
                            frontier = next_frontier;
                        }
                    }
                    "&" | "$" => {
                        for mp in &mid.pointers {
                            let ms = mp.symbol.as_str();
                            if matches!(ms, "&" | "$") {
                                if let Some(&cv) = key_to_cid.get(&mp.target.to_string()) {
                                    if cu != cv {
                                        if seen.insert((cu, SemanticRelationKind::Similar, cv)) {
                                            dict_edges.push((
                                                cu,
                                                SemanticRelationKind::Similar,
                                                cv,
                                                0.82,
                                            ));
                                            report.similar_edges_added += 1;
                                        }
                                        if seen.insert((cv, SemanticRelationKind::Similar, cu)) {
                                            dict_edges.push((
                                                cv,
                                                SemanticRelationKind::Similar,
                                                cu,
                                                0.82,
                                            ));
                                            report.similar_edges_added += 1;
                                        }
                                    }
                                }
                            } else if ms == "!" && sym == "&" {
                                if let Some(&cv) = key_to_cid.get(&mp.target.to_string()) {
                                    if cu != cv {
                                        if seen.insert((cu, SemanticRelationKind::Antonym, cv)) {
                                            dict_edges.push((
                                                cu,
                                                SemanticRelationKind::Antonym,
                                                cv,
                                                0.85,
                                            ));
                                            report.antonym_edges_added += 1;
                                        }
                                        if seen.insert((cv, SemanticRelationKind::Antonym, cu)) {
                                            dict_edges.push((
                                                cv,
                                                SemanticRelationKind::Antonym,
                                                cu,
                                                0.85,
                                            ));
                                            report.antonym_edges_added += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "!" => {
                        for mp in &mid.pointers {
                            if mp.symbol.as_str() == "&" {
                                if let Some(&cv) = key_to_cid.get(&mp.target.to_string()) {
                                    if cu != cv {
                                        if seen.insert((cu, SemanticRelationKind::Antonym, cv)) {
                                            dict_edges.push((
                                                cu,
                                                SemanticRelationKind::Antonym,
                                                cv,
                                                0.85,
                                            ));
                                            report.antonym_edges_added += 1;
                                        }
                                        if seen.insert((cv, SemanticRelationKind::Antonym, cu)) {
                                            dict_edges.push((
                                                cv,
                                                SemanticRelationKind::Antonym,
                                                cu,
                                                0.85,
                                            ));
                                            report.antonym_edges_added += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let _ = mem.seed_dictionary_relations_bulk(&dict_edges);
    report
}

/// Summary returned by [`hydrate_openwordnet_pt`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpenWordNetPtHydrationReport {
    pub concepts_matched: usize,
    pub pt_lemmas_bound: usize,
    pub canonical_pt_labels_set: usize,
}

/// Binds OpenWordNet-PT lemmas directly onto existing Princeton WordNet 3.0 `ConceptId`s
/// via `ConceptNode::synset_key` without creating any duplicate concepts.
pub fn hydrate_openwordnet_pt(
    mem: &mut AssociativeMemory,
    own_pt: &OpenWordNetPt,
) -> OpenWordNetPtHydrationReport {
    hydrate_openwordnet_lang(mem, own_pt, &LanguageTag::pt())
}

/// Binds any OMW-formatted `.tab` lexicon directly onto existing WordNet 3.0 `ConceptId`s
/// under target `lang` without creating any duplicate concepts (`M65b`).
pub fn hydrate_openwordnet_lang(
    mem: &mut AssociativeMemory,
    omw: &OpenWordNetPt,
    lang: &LanguageTag,
) -> OpenWordNetPtHydrationReport {
    let mut targets: Vec<(ConceptId, String)> = mem
        .concept_order()
        .iter()
        .filter_map(|&cid| {
            let node = mem.concept(cid)?;
            if node.provisional || node.nameless || mem.is_quarantined(cid) {
                return None;
            }
            node.synset_key.as_ref().map(|k| (cid, k.clone()))
        })
        .collect();
    // Lowest ConceptId corresponds to highest WordNet frequency/BFS priority.
    targets.sort_by_key(|(cid, _)| cid.0);

    let mut report = OpenWordNetPtHydrationReport::default();
    for (cid, key) in targets {
        let Some(lemmas) = omw.lemmas_for_synset_key(&key) else {
            continue;
        };
        if lemmas.is_empty() {
            continue;
        }
        report.concepts_matched += 1;

        if mem.canonical_label(cid, lang).is_none() {
            let preferred = lemmas
                .iter()
                .find(|l| !l.contains(' ') && l.chars().count() >= 2)
                .or_else(|| lemmas.first());
            if let Some(pref) = preferred {
                mem.set_canonical_label(cid, lang.clone(), pref);
                report.canonical_pt_labels_set += 1;
            }
        }

        for (idx, lemma) in lemmas.iter().enumerate() {
            let trimmed = lemma.trim();
            if trimmed.is_empty() || trimmed.chars().count() > 48 {
                continue;
            }
            let existing = mem.lookup_lexeme(lang, trimmed);
            let already_on_cid = existing
                .map(|hits| hits.iter().any(|&(c, w)| c == cid && w >= 0.80))
                .unwrap_or(false);
            if already_on_cid {
                continue;
            }
            let has_primary_elsewhere = existing
                .map(|hits| hits.iter().any(|&(c, w)| c != cid && w >= 0.90))
                .unwrap_or(false);
            let conf = if idx == 0 && !has_primary_elsewhere {
                0.94
            } else if !has_primary_elsewhere {
                0.88
            } else {
                0.82
            };
            mem.bind_lexeme_hebbian(trimmed, lang.clone(), cid, conf);
            report.pt_lemmas_bound += 1;
        }
    }
    report
}

/// Summary returned by [`expand_wordnet_multisense_coverage`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MultiSenseExpansionReport {
    pub synsets_added: usize,
    pub lemmas_bound: usize,
    pub relations_added: usize,
    pub pt_lemmas_bound: usize,
}

/// Computes exact `DefinitionProjector` anchor embeddings (`E_0`) for all grounded WordNet
/// synsets currently present in `mem`, so repeated spectral / Attract-Repel runs remain
/// strictly anchored to the true `512d` multimodal manifold (idempotent VSP).
pub fn compute_wordnet_anchor_embeddings(
    mem: &AssociativeMemory,
    model: &ConceptualGroundingModel,
    wn: &WordNetCorpus,
    device: &Device,
) -> Result<HashMap<ConceptId, Vec<f32>>, GroundingError> {
    let dim = model.dim();
    let mut key_str_to_syn: HashMap<String, &WordNetSynset> = HashMap::with_capacity(wn.synsets.len());
    for syn in wn.synsets.values() {
        key_str_to_syn.insert(syn.key.to_string(), syn);
    }

    let mut cids: Vec<ConceptId> = Vec::new();
    let mut syns: Vec<&WordNetSynset> = Vec::new();
    for &cid in mem.concept_order() {
        let Some(node) = mem.concept(cid) else {
            continue;
        };
        if node.provisional || node.nameless || mem.is_quarantined(cid) {
            continue;
        }
        if let Some(ref key_s) = node.synset_key {
            if let Some(&syn) = key_str_to_syn.get(key_s) {
                cids.push(cid);
                syns.push(syn);
            }
        }
    }
    if syns.is_empty() {
        return Ok(HashMap::new());
    }

    let flat = encode_concepts_matrix(model, &syns, false, device)?;
    let mut anchors = HashMap::with_capacity(cids.len());
    for (idx, cid) in cids.into_iter().enumerate() {
        let start = idx * dim;
        if start + dim <= flat.len() {
            anchors.insert(cid, flat[start..start + dim].to_vec());
        }
    }
    Ok(anchors)
}

/// Expands an existing [`AssociativeMemory`] with missing WordNet 3.0 primary and polysemous
/// secondary senses using a strictly benchmark-blind linguistic priority:
/// - Pass 1: Missing primary senses (`sense_rank == 0`) of single-word English `v/a/n/r` lemmas
///   (closing verb/adjective coverage gaps from the CIFAR-100 noun-seeded BFS).
/// - Pass 2: Missing secondary polysemous senses (`sense_rank 1..=7` for `n/v`, `1..=4` for `a/r`),
///   ordered by `(sense_rank, desc lemma_polysemy_count)`.
///
/// Stores strictly clean definitions (`syn.gloss`, NEVER `raw_gloss` example sentences) so `WiC`
/// remains 100% leak-free, preserves existing primary senses, encodes new synsets with the
/// existing `DefinitionProjector`, and optionally binds `OpenWordNetPt` Portuguese lemmas.
pub fn expand_wordnet_multisense_coverage(
    mem: &mut AssociativeMemory,
    model: &ConceptualGroundingModel,
    wn: &WordNetCorpus,
    own_pt: Option<&OpenWordNetPt>,
    max_new_synsets: usize,
    device: &Device,
) -> Result<MultiSenseExpansionReport, GroundingError> {
    if max_new_synsets == 0 {
        return Ok(MultiSenseExpansionReport::default());
    }

    let mut existing_keys: HashSet<String> = HashSet::new();
    for &cid in mem.concept_order() {
        if let Some(node) = mem.concept(cid) {
            if let Some(ref k) = node.synset_key {
                existing_keys.insert(k.clone());
            }
        }
    }

    // Rank missing WordNet synsets strictly by general single-word POS/polysemy statistics.
    // Tuple: (pass_tier, sense_rank, pos_prio, neg_polysemy_cnt, SynsetKey)
    let mut best_prio: HashMap<SynsetKey, (u8, u16, u8, usize)> = HashMap::new();
    for (lemma, keys) in &wn.lemma_index {
        if lemma.len() < 2
            || lemma.contains('_')
            || lemma.contains('-')
            || !lemma.chars().all(|c| c.is_ascii_alphabetic())
        {
            continue;
        }
        let poly_cnt = keys.len();
        for &k in keys {
            if existing_keys.contains(&k.to_string()) {
                continue;
            }
            let rank = wn.sense_rank(lemma, k).unwrap_or(99);
            let max_rank = match k.pos_code {
                'n' | 'v' => 7u16,
                'a' | 'r' => 4u16,
                _ => 2u16,
            };
            if rank > max_rank {
                continue;
            }
            let pass_tier = if rank == 0 && (k.pos_code != 'n' || poly_cnt >= 2) {
                0u8
            } else if rank >= 1 && poly_cnt >= 2 {
                1u8
            } else {
                2u8
            };
            let pos_prio = match k.pos_code {
                'v' => 0u8,
                'n' => 1u8,
                'a' => 2u8,
                'r' => 3u8,
                _ => 4u8,
            };
            let cand = (pass_tier, rank, pos_prio, usize::MAX - poly_cnt);
            best_prio
                .entry(k)
                .and_modify(|prev| {
                    if cand < *prev {
                        *prev = cand;
                    }
                })
                .or_insert(cand);
        }
    }

    let mut ranked: Vec<((u8, u16, u8, usize), SynsetKey)> =
        best_prio.into_iter().map(|(k, p)| (p, k)).collect();
    ranked.sort_unstable();
    ranked.truncate(max_new_synsets);

    let selected_syns: Vec<&WordNetSynset> = ranked
        .iter()
        .filter_map(|(_, k)| wn.synsets.get(k))
        .collect();
    if selected_syns.is_empty() {
        return Ok(MultiSenseExpansionReport::default());
    }

    let dim = model.dim();
    let encoded = encode_concepts_matrix(model, &selected_syns, false, device)?;
    let en = LanguageTag::en();
    let mut report = MultiSenseExpansionReport::default();
    let mut key_to_cid: HashMap<String, ConceptId> = HashMap::new();
    for &cid in mem.concept_order() {
        if let Some(node) = mem.concept(cid) {
            if !node.provisional && !node.nameless && !mem.is_quarantined(cid) {
                if let Some(ref k) = node.synset_key {
                    key_to_cid.entry(k.clone()).or_insert(cid);
                }
            }
        }
    }

    for (idx, syn) in selected_syns.iter().enumerate() {
        let start = idx * dim;
        if start + dim > encoded.len() {
            break;
        }
        let emb = encoded[start..start + dim].to_vec();
        let key_str = syn.key.to_string();
        // Store strictly `syn.gloss` (clean definition, NO `; "example"` quotes -> zero WiC leak).
        let cid = mem.insert_concept_with_synset(
            refine_hydrated_category(wn, syn),
            syn.pos,
            Some(syn.gloss.clone()),
            Some(key_str.clone()),
            emb,
            None,
            0,
        )?;
        key_to_cid.insert(key_str, cid);
        report.synsets_added += 1;

        if let Some(primary_display) = preferred_display_lemma(&syn.lemmas) {
            mem.set_canonical_label(cid, en.clone(), primary_display);
        }

        for (lemma_idx, lemma) in syn.lemmas.iter().enumerate() {
            let wn_rank = wn.sense_rank(lemma, syn.key);
            let existing_top_wn = mem.lookup_lexeme(&en, lemma).and_then(|hits| {
                hits.iter()
                    .filter(|&&(cid, w)| {
                        w >= 0.80
                            && !mem.is_quarantined(cid)
                            && mem
                                .concept(cid)
                                .is_some_and(|n| !n.provisional && n.synset_key.is_some())
                    })
                    .map(|&(_, w)| w)
                    .fold(None, |acc: Option<f32>, w| Some(acc.map_or(w, |a| a.max(w))))
            });
            let mut conf: f32 = if wn_rank == Some(0) && existing_top_wn.is_none() {
                if lemma_idx == 0 { 0.94 } else { 0.90 }
            } else if let Some(r) = wn_rank {
                (0.84 - 0.01 * (r.min(10) as f32)).max(0.72)
            } else if lemma.contains('_') {
                0.72
            } else {
                0.78
            };
            if let Some(top_w) = existing_top_wn {
                conf = conf.min((top_w - 0.02).max(0.65));
            }
            mem.bind_lexeme_hebbian(lemma, en.clone(), cid, conf);
            report.lemmas_bound += 1;
            if lemma.contains('_') {
                let spaced = lemma.replace('_', " ");
                mem.bind_lexeme_hebbian(&spaced, en.clone(), cid, (conf - 0.04).max(0.50));
            }
        }
    }

    // Wire WordNet pointers touching newly added synsets.
    let mut dict_edges: Vec<(ConceptId, SemanticRelationKind, ConceptId, f32)> = Vec::new();
    let mut seen: HashSet<(ConceptId, SemanticRelationKind, ConceptId)> = HashSet::new();
    for syn in &selected_syns {
        let Some(&cu) = key_to_cid.get(&syn.key.to_string()) else {
            continue;
        };
        for ptr in &syn.pointers {
            let Some(&cv) = key_to_cid.get(&ptr.target.to_string()) else {
                continue;
            };
            if cu == cv {
                continue;
            }
            let rel_opt = pointer_to_relation(&ptr.symbol)
                .or_else(|| extended_pointer_to_relation(&ptr.symbol));
            let Some(rel) = rel_opt else {
                continue;
            };
            let mapped = match rel {
                SemanticRelationKind::Holonym => SemanticRelationKind::PartOf,
                other => other,
            };
            if seen.insert((cu, mapped, cv)) {
                let w = match mapped {
                    SemanticRelationKind::Antonym => 0.90,
                    SemanticRelationKind::Similar => 0.88,
                    SemanticRelationKind::Hypernym => 0.85,
                    _ => 0.78,
                };
                dict_edges.push((cu, mapped, cv, w));
                report.relations_added += 1;
            }
            if matches!(
                mapped,
                SemanticRelationKind::Similar | SemanticRelationKind::Antonym
            ) && seen.insert((cv, mapped, cu))
            {
                dict_edges.push((cv, mapped, cu, 0.88));
                report.relations_added += 1;
            }
        }
    }
    let _ = mem.seed_dictionary_relations_bulk(&dict_edges);

    if let Some(pt_dict) = own_pt {
        let pt_rep = hydrate_openwordnet_pt(mem, pt_dict);
        report.pt_lemmas_bound = pt_rep.pt_lemmas_bound;
    }

    Ok(report)
}

#[cfg(test)]
mod multisense_tests {
    use super::*;
    use neuroaxis_core::deterministic_unit_vec;

    #[test]
    fn expand_wordnet_multisense_preserves_primary_strips_examples_and_binds_pt() {
        let noun_data = "\
            00001000 06 n 01 board 0 000 | stout length of sawn timber; \"he nailed boards\"\n\
            00002000 14 n 01 board 0 000 | committee having supervisory powers; \"board of directors\"\n";
        let noun_index = "board n 2 0 2 1 00001000 00002000\n";
        let wn = WordNetCorpus::from_data_and_index_chunks(&[(noun_data, 'n')], &[(noun_index, 'n')])
            .expect("parse wn");
        let own_pt = OpenWordNetPt::from_tab_str("00002000-n\tlemma\tconselho\n");

        let device = Device::flex();
        let model = ConceptualGroundingModel::new(64, &device);
        let mut mem = AssociativeMemory::new(64);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let primary = mem
            .insert_concept_with_synset(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("stout length of sawn timber".to_string()),
                Some("n:00001000".to_string()),
                deterministic_unit_vec(1, 64),
                None,
                0,
            )
            .expect("insert");
        mem.bind_lexeme_hebbian("board", en.clone(), primary, 0.94);

        let rep = expand_wordnet_multisense_coverage(&mut mem, &model, &wn, Some(&own_pt), 10, &device)
            .expect("expand");
        assert_eq!(rep.synsets_added, 1);
        assert!(rep.pt_lemmas_bound >= 1);

        let hits = mem.resolve_lexeme(&en, "board");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, primary, "existing primary sense must stay ranked first");

        let sec_node = mem.concept(hits[1].0).expect("secondary sense");
        let def = sec_node.definition.as_deref().unwrap_or("");
        assert!(!def.contains("board of directors"), "example quote must be stripped: {def}");
        assert!(mem.lookup_lexeme(&pt, "conselho").is_some());
    }
}
