//! Sense-linked ConceptNet 5.7.0 hydration and typed PPMI feature collection (`M29b`,
//! `Speer, Chin & Havasi, AAAI 2017`, `R-062`; `Pilehvar & Navigli, 2016`, `R-065`).
//!
//! Streams ConceptNet 5 assertions (`en` + `pt`), links untagged edges to the best-matching
//! WordNet sense when polysemous, seeds capped `Dictionary`-provenance typed relations (with
//! zero positive Hebbian synapses on `Antonym`/`DistinctFrom`), binds high-confidence cross-lingual
//! EN↔PT synonyms, and collects sparse typed non-antonym context features for PPMI-SVD.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use neuroaxis_core::{
    ConceptId, LanguageTag, PartOfSpeech, SemanticRelationKind, cosine_similarity,
};
use neuroaxis_ingest::{
    ConceptNetEdge, ConceptNetNode, ConceptNetRel, ConceptNetStreamStats,
    stream_conceptnet_edges,
};
use neuroaxis_memory::AssociativeMemory;

use crate::GroundingError;

/// Configuration for [`hydrate_conceptnet_and_collect_features`].
#[derive(Debug, Clone)]
pub struct ConceptNetHydrationConfig {
    pub min_weight: f32,
    pub max_relations_per_concept_kind: usize,
    pub max_ppmi_features_per_concept: usize,
    pub cross_lingual_pt_min_weight: f32,
}

impl Default for ConceptNetHydrationConfig {
    fn default() -> Self {
        Self {
            min_weight: 1.0,
            max_relations_per_concept_kind: 24,
            max_ppmi_features_per_concept: 64,
            cross_lingual_pt_min_weight: 1.5,
        }
    }
}

/// Summary report returned by [`hydrate_conceptnet_and_collect_features`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConceptNetHydrationReport {
    pub stream_stats: ConceptNetStreamStats,
    pub similar_edges_added: usize,
    pub hypernym_edges_added: usize,
    pub antonym_edges_added: usize,
    pub commonsense_edges_added: usize,
    pub pt_cross_lingual_bindings_added: usize,
    pub ppmi_triples_collected: usize,
    pub sense_disambiguated_edges: usize,
}

fn pos_matches_cn(pos: PartOfSpeech, cn_pos: Option<char>) -> bool {
    match cn_pos {
        None => true,
        Some('n') => matches!(pos, PartOfSpeech::Noun | PartOfSpeech::ProperNoun),
        Some('v') => matches!(pos, PartOfSpeech::Verb | PartOfSpeech::MotionVerb),
        Some('a') => pos == PartOfSpeech::Adjective,
        Some('r') => pos == PartOfSpeech::Adverb,
        _ => true,
    }
}

type LexEntry = (ConceptId, PartOfSpeech, f32);

fn build_lexicon_lookup(
    mem: &AssociativeMemory,
    allowed_langs: &[LanguageTag],
) -> HashMap<(String, String), Vec<LexEntry>> {
    let mut map: HashMap<(String, String), Vec<LexEntry>> = HashMap::new();
    for &cid in mem.concept_order() {
        let Some(node) = mem.concept(cid) else {
            continue;
        };
        if node.provisional || node.nameless || mem.is_quarantined(cid) {
            continue;
        }
        let canon = mem.canonical_id(cid);
        let pos = node.canonical_pos;
        for lang in allowed_langs {
            for (lemma, conf) in mem.lexemes_for_concept(canon, lang) {
                let low = lemma.trim().replace('_', " ").to_lowercase();
                if low.is_empty() {
                    continue;
                }
                let list = map.entry((lang.as_str().to_string(), low)).or_default();
                if let Some(ex) = list.iter_mut().find(|(c, _, _)| *c == canon) {
                    ex.2 = ex.2.max(*conf);
                } else {
                    list.push((canon, pos, *conf));
                }
            }
        }
    }
    for list in map.values_mut() {
        list.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    }
    map
}

fn resolve_primary(
    lookup: &HashMap<(String, String), Vec<LexEntry>>,
    node: &ConceptNetNode,
) -> Option<ConceptId> {
    let list = lookup.get(&(node.lang.clone(), node.lemma.clone()))?;
    if let Some(p) = node.pos {
        if let Some(&(cid, _, _)) = list.iter().find(|&&(_, pos, _)| pos_matches_cn(pos, Some(p))) {
            return Some(cid);
        }
    }
    list.first().map(|&(cid, _, _)| cid)
}

fn resolve_sense_selective(
    mem: &AssociativeMemory,
    lookup: &HashMap<(String, String), Vec<LexEntry>>,
    node: &ConceptNetNode,
    other_lemma: &str,
    other_emb: Option<&[f32]>,
    is_commonsense: bool,
) -> (Option<ConceptId>, bool) {
    let Some(list) = lookup.get(&(node.lang.clone(), node.lemma.clone())) else {
        return (None, false);
    };
    let filtered: Vec<LexEntry> = if let Some(p) = node.pos {
        let m: Vec<LexEntry> = list
            .iter()
            .copied()
            .filter(|&(_, pos, _)| pos_matches_cn(pos, Some(p)))
            .collect();
        if m.is_empty() { list.clone() } else { m }
    } else {
        list.clone()
    };
    let Some(&(primary, _, _)) = filtered.first() else {
        return (None, false);
    };
    if filtered.len() <= 1 {
        return (Some(primary), false);
    }

    let other_low = other_lemma.trim().to_lowercase();
    let other_stem: String = if other_low.len() >= 5 {
        other_low.chars().take(5).collect()
    } else {
        other_low.clone()
    };

    let mut best_cid = primary;
    let mut best_score = f32::NEG_INFINITY;
    let mut second_score = f32::NEG_INFINITY;
    for &(cid, _, _) in filtered.iter().take(12) {
        let mut sc = other_emb
            .and_then(|o_emb| mem.concept_embedding(cid).map(|emb| cosine_similarity(emb, o_emb)))
            .unwrap_or(0.0);
        if other_low.len() >= 3 {
            if let Some(def) = mem.concept(cid).and_then(|n| n.definition.as_deref()) {
                let def_low = def.to_lowercase();
                if def_low
                    .split(|c: char| !c.is_alphanumeric())
                    .any(|tok| tok == other_low || (other_stem.len() >= 5 && tok.starts_with(&other_stem)))
                {
                    sc += 0.35;
                }
            }
        }
        if sc > best_score {
            second_score = best_score;
            best_score = sc;
            best_cid = cid;
        } else if sc > second_score {
            second_score = sc;
        }
    }

    let margin = if second_score.is_finite() {
        best_score - second_score
    } else {
        0.0
    };
    if is_commonsense {
        if margin >= 0.03 {
            (Some(best_cid), best_cid != primary)
        } else {
            // Do not dump undisambiguated commonsense edges onto Sense #1 (avoids hidden MFS bias).
            (None, false)
        }
    } else if best_cid != primary && margin >= 0.04 {
        (Some(best_cid), true)
    } else {
        (Some(primary), false)
    }
}

/// Sparse typed ConceptNet/WordNet context feature `(concept_id, feature_id, weight)`.
pub type PpmiFeatureTriple = (ConceptId, u32, f32);

/// Streams ConceptNet 5.7.0 assertions (`en` + `pt`), hydrates sense-linked `Dictionary`-provenance
/// typed relations and cross-lingual EN↔PT synonyms onto `mem` (`+0` new concepts), and returns
/// sparse typed [`PpmiFeatureTriple`]s for [`AssociativeMemory::specialize_with_spectral_features`].
pub fn hydrate_conceptnet_and_collect_features(
    mem: &mut AssociativeMemory,
    conceptnet_path: &Path,
    cfg: &ConceptNetHydrationConfig,
) -> Result<(ConceptNetHydrationReport, Vec<PpmiFeatureTriple>), GroundingError> {
    hydrate_conceptnet_for_langs(
        mem,
        conceptnet_path,
        cfg,
        &[LanguageTag::en(), LanguageTag::pt()],
    )
}

/// Alias for [`hydrate_conceptnet_and_collect_features`] hydrating default `[en, pt]`.
pub fn hydrate_conceptnet_en_pt(
    mem: &mut AssociativeMemory,
    conceptnet_path: &Path,
    cfg: &ConceptNetHydrationConfig,
) -> Result<(ConceptNetHydrationReport, Vec<PpmiFeatureTriple>), GroundingError> {
    hydrate_conceptnet_for_langs(
        mem,
        conceptnet_path,
        cfg,
        &[LanguageTag::en(), LanguageTag::pt()],
    )
}

/// Streams ConceptNet 5.7.0 assertions restricted to `allowed_langs`, hydrating sense-linked
/// `Dictionary`-provenance typed relations and cross-lingual synonyms onto `mem` (`+0` concepts),
/// and returns sparse typed [`PpmiFeatureTriple`]s.
pub fn hydrate_conceptnet_for_langs(
    mem: &mut AssociativeMemory,
    conceptnet_path: &Path,
    cfg: &ConceptNetHydrationConfig,
    allowed_langs: &[LanguageTag],
) -> Result<(ConceptNetHydrationReport, Vec<PpmiFeatureTriple>), GroundingError> {
    let lookup = build_lexicon_lookup(mem, allowed_langs);
    let mut report = ConceptNetHydrationReport::default();
    let lang_strs: Vec<&str> = allowed_langs.iter().map(|l| l.as_str()).collect();
    let allowed_set: HashSet<&str> = lang_strs.iter().copied().collect();

    // Per (subject, relation_kind) -> Vec<(target, weight)> (capped after sorting by weight).
    let mut rel_buckets: HashMap<(ConceptId, SemanticRelationKind), Vec<(ConceptId, f32)>> =
        HashMap::new();
    // Cross-lingual synonym bindings across allowed languages: (cid, target_lang, lemma, weight).
    let mut cross_bindings: Vec<(ConceptId, LanguageTag, String, f32)> = Vec::new();

    // Feature interning for sparse typed PPMI triples: (rel_bucket, direction, neighbor_term_key) -> u32.
    let mut feat_intern: HashMap<(u8, u8, String), u32> = HashMap::new();
    let mut per_cid_feats: HashMap<ConceptId, Vec<(u32, f32)>> = HashMap::new();

    let mut intern_feat = |bucket: u8, dir: u8, key: String| -> u32 {
        let next_id = feat_intern.len() as u32;
        *feat_intern.entry((bucket, dir, key)).or_insert(next_id)
    };

    let push_rel = |buckets: &mut HashMap<(ConceptId, SemanticRelationKind), Vec<(ConceptId, f32)>>,
                    s: ConceptId,
                    kind: SemanticRelationKind,
                    t: ConceptId,
                    w: f32| {
        if s == t {
            return;
        }
        buckets.entry((s, kind)).or_default().push((t, w));
    };

    let stream_stats = stream_conceptnet_edges(
        conceptnet_path,
        cfg.min_weight,
        &lang_strs,
        |edge: ConceptNetEdge| {
            let (sem_rel, invert) = edge.rel.to_semantic_relation();
            let is_ant = edge.rel.is_antonym_like();
            let is_commonsense = !matches!(
                sem_rel,
                SemanticRelationKind::Similar
                    | SemanticRelationKind::Hypernym
                    | SemanticRelationKind::Antonym
            );

            let p_start = resolve_primary(&lookup, &edge.start);
            let p_end = resolve_primary(&lookup, &edge.end);
            let start_emb = p_start.and_then(|c| mem.concept_embedding(c));
            let end_emb = p_end.and_then(|c| mem.concept_embedding(c));

            let (cid_start, disamb_s) = if is_commonsense {
                resolve_sense_selective(
                    mem,
                    &lookup,
                    &edge.start,
                    &edge.end.lemma,
                    end_emb,
                    true,
                )
            } else {
                (p_start, false)
            };
            let (cid_end, disamb_e) = if is_commonsense {
                resolve_sense_selective(
                    mem,
                    &lookup,
                    &edge.end,
                    &edge.start.lemma,
                    start_emb,
                    true,
                )
            } else {
                (p_end, false)
            };
            if disamb_s {
                report.sense_disambiguated_edges += 1;
            }
            if disamb_e {
                report.sense_disambiguated_edges += 1;
            }

            // Cross-lingual synonym binding across allowed languages when one side is grounded.
            if edge.rel == ConceptNetRel::Synonym
                && edge.weight >= cfg.cross_lingual_pt_min_weight
                && edge.start.lang != edge.end.lang
            {
                if let Some(cs) = p_start {
                    if allowed_set.contains(edge.end.lang.as_str()) {
                        cross_bindings.push((
                            cs,
                            LanguageTag::new(edge.end.lang.clone()),
                            edge.end.lemma.clone(),
                            edge.weight,
                        ));
                    }
                } else if let Some(ce) = p_end {
                    if allowed_set.contains(edge.start.lang.as_str()) {
                        cross_bindings.push((
                            ce,
                            LanguageTag::new(edge.start.lang.clone()),
                            edge.start.lemma.clone(),
                            edge.weight,
                        ));
                    }
                }
            }

            // Collect typed ConceptNet relations between hydrated concepts.
            // Taxonomic/Synonym/Antonym edges stay concentrated on POS-matched primary senses;
            // commonsense edges use strict sense-selective disambiguation.
            if let (Some(cs), Some(ce)) = (cid_start, cid_end) {
                if cs != ce {
                    let (subj, obj) = if invert { (ce, cs) } else { (cs, ce) };
                    push_rel(&mut rel_buckets, subj, sem_rel, obj, edge.weight);
                    if matches!(
                        sem_rel,
                        SemanticRelationKind::Similar | SemanticRelationKind::Antonym
                    ) {
                        push_rel(&mut rel_buckets, obj, sem_rel, subj, edge.weight);
                    }
                }
            }

            // Collect typed non-antonym PPMI context features on POS-matched primary senses
            // (and additionally on cleanly disambiguated secondary senses when distinct).
            if !is_ant {
                let bucket = edge.rel.ppmi_bucket();
                let rel_scale = match edge.rel {
                    ConceptNetRel::Synonym | ConceptNetRel::SimilarTo => 2.0f32,
                    ConceptNetRel::IsA | ConceptNetRel::MannerOf => 1.6f32,
                    ConceptNetRel::UsedFor
                    | ConceptNetRel::CapableOf
                    | ConceptNetRel::HasProperty
                    | ConceptNetRel::AtLocation
                    | ConceptNetRel::PartOf
                    | ConceptNetRel::HasA
                    | ConceptNetRel::MadeOf => 1.25f32,
                    ConceptNetRel::RelatedTo => 0.65f32,
                    _ => 0.90f32,
                };
                let fw = (edge.weight.min(10.0).ln_1p() + 0.5) * rel_scale;
                if let Some(ps) = p_start {
                    let key = format!("{}:{}", edge.end.lang, edge.end.lemma);
                    let fid = intern_feat(bucket, 0, key);
                    per_cid_feats.entry(ps).or_default().push((fid, fw));
                    if let Some(cs) = cid_start {
                        if cs != ps {
                            per_cid_feats.entry(cs).or_default().push((fid, fw * 0.85));
                        }
                    }
                }
                if let Some(pe) = p_end {
                    let key = format!("{}:{}", edge.start.lang, edge.start.lemma);
                    let fid = intern_feat(bucket, 1, key);
                    per_cid_feats.entry(pe).or_default().push((fid, fw));
                    if let Some(ce) = cid_end {
                        if ce != pe {
                            per_cid_feats.entry(ce).or_default().push((fid, fw * 0.85));
                        }
                    }
                }
            }
        },
    )?;
    report.stream_stats = stream_stats;

    // Add WordNet taxonomic/synonym context features for all grounded concepts so WordNet-only
    // concepts participate cleanly in the same PPMI-SVD space.
    for &cid in mem.concept_order() {
        let Some(node) = mem.concept(cid) else {
            continue;
        };
        if node.provisional || node.nameless || node.synset_key.is_none() || mem.is_quarantined(cid)
        {
            continue;
        }
        for (rk, tgt, w) in mem.relations_for(cid) {
            if rk == SemanticRelationKind::Antonym {
                continue;
            }
            let (bucket, scale) = match rk {
                SemanticRelationKind::Similar => (1u8, 1.8f32),
                SemanticRelationKind::Hypernym => (3u8, 1.5f32),
                SemanticRelationKind::PartOf | SemanticRelationKind::Meronym => (5u8, 1.1f32),
                _ => continue,
            };
            let tc = mem.canonical_id(tgt);
            let fid = intern_feat(bucket, 2, format!("wn:{}", tc.0));
            per_cid_feats
                .entry(cid)
                .or_default()
                .push((fid, w * scale));
        }
    }

    // Deduplicate and cap typed relations per (subject, kind), then bulk-seed into AssociativeMemory.
    let mut dict_edges: Vec<(ConceptId, SemanticRelationKind, ConceptId, f32)> = Vec::new();
    for ((subj, kind), mut targets) in rel_buckets {
        targets.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut seen_tgt: HashSet<ConceptId> = HashSet::new();
        let mut kept = 0usize;
        for (tgt, raw_w) in targets {
            if kept >= cfg.max_relations_per_concept_kind {
                break;
            }
            if !seen_tgt.insert(tgt) {
                continue;
            }
            let conf = (0.72 + 0.08 * raw_w.min(6.0).ln_1p()).clamp(0.72, 0.92);
            dict_edges.push((subj, kind, tgt, conf));
            kept += 1;
            match kind {
                SemanticRelationKind::Similar => report.similar_edges_added += 1,
                SemanticRelationKind::Hypernym => report.hypernym_edges_added += 1,
                SemanticRelationKind::Antonym => report.antonym_edges_added += 1,
                _ => report.commonsense_edges_added += 1,
            }
        }
    }
    let _ = mem.seed_dictionary_relations_bulk(&dict_edges);

    // Apply cross-lingual synonym bindings without overriding stronger existing bindings.
    cross_bindings.sort_by(|a, b| b.3.total_cmp(&a.3));
    let mut seen_cross: HashSet<(ConceptId, LanguageTag, String)> = HashSet::new();
    for (cid, tgt_lang, lemma, _w) in cross_bindings {
        if !seen_cross.insert((cid, tgt_lang.clone(), lemma.clone())) {
            continue;
        }
        let already_bound = mem
            .lookup_lexeme(&tgt_lang, &lemma)
            .map(|hits| hits.iter().any(|&(c, conf)| c == cid && conf >= 0.78))
            .unwrap_or(false);
        if already_bound {
            continue;
        }
        let has_primary = mem
            .lookup_lexeme(&tgt_lang, &lemma)
            .map(|hits| hits.iter().any(|&(_, conf)| conf >= 0.90))
            .unwrap_or(false);
        let conf = if has_primary { 0.80 } else { 0.86 };
        mem.bind_lexeme_hebbian(&lemma, tgt_lang, cid, conf);
        report.pt_cross_lingual_bindings_added += 1;
    }

    // Cap per-concept PPMI features to top-K by weight to keep SVD memory bounded.
    let mut ppmi_triples: Vec<(ConceptId, u32, f32)> = Vec::new();
    for (cid, mut fvec) in per_cid_feats {
        if fvec.len() > cfg.max_ppmi_features_per_concept {
            fvec.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            fvec.truncate(cfg.max_ppmi_features_per_concept);
        }
        for (fid, w) in fvec {
            ppmi_triples.push((cid, fid, w));
        }
    }
    report.ppmi_triples_collected = ppmi_triples.len();

    Ok((report, ppmi_triples))
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{SemanticCategory, blend_unit_vecs, deterministic_unit_vec};
    use std::fs;

    #[test]
    fn hydrates_conceptnet_with_sense_linking_zero_antonym_synapses_and_pt_binding() {
        let mut mem = AssociativeMemory::new(64);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let wood_dir = deterministic_unit_vec(10, 64);
        let food_dir = deterministic_unit_vec(20, 64);
        let eps1 = deterministic_unit_vec(11, 64);
        let eps2 = deterministic_unit_vec(21, 64);

        let board_plank = mem
            .insert_concept_with_synset(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("stout length of sawn timber".to_string()),
                Some("n:00000001".to_string()),
                blend_unit_vecs(&[(&wood_dir, 0.9), (&eps1, 0.4)], 64),
                None,
                0,
            )
            .expect("plank");
        let board_meal = mem
            .insert_concept_with_synset(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("daily meals provided for pay".to_string()),
                Some("n:00000002".to_string()),
                blend_unit_vecs(&[(&food_dir, 0.9), (&eps2, 0.4)], 64),
                None,
                0,
            )
            .expect("meal");
        let wood = mem
            .insert_concept_with_synset(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("hard fibrous lignified substance".to_string()),
                Some("n:00000003".to_string()),
                wood_dir.clone(),
                None,
                0,
            )
            .expect("wood");
        let hot = mem
            .insert_concept_with_synset(
                SemanticCategory::Property,
                PartOfSpeech::Adjective,
                Some("high temperature".to_string()),
                Some("a:00000004".to_string()),
                deterministic_unit_vec(30, 64),
                None,
                0,
            )
            .expect("hot");
        let cold = mem
            .insert_concept_with_synset(
                SemanticCategory::Property,
                PartOfSpeech::Adjective,
                Some("low temperature".to_string()),
                Some("a:00000005".to_string()),
                deterministic_unit_vec(31, 64),
                None,
                0,
            )
            .expect("cold");

        // Make board_meal primary so sense-selective linking must pick board_plank for wood!
        mem.bind_lexeme_hebbian("board", en.clone(), board_meal, 0.94);
        mem.bind_lexeme_hebbian("board", en.clone(), board_plank, 0.84);
        mem.bind_lexeme_hebbian("wood", en.clone(), wood, 0.94);
        mem.bind_lexeme_hebbian("hot", en.clone(), hot, 0.94);
        mem.bind_lexeme_hebbian("cold", en.clone(), cold, 0.94);

        let sample = "\
/a/1\t/r/MadeOf\t/c/en/board/n\t/c/en/wood/n\t{\"weight\": 2.5}\n\
/a/2\t/r/Antonym\t/c/en/hot/a\t/c/en/cold/a\t{\"weight\": 3.0}\n\
/a/3\t/r/Synonym\t/c/en/hot/a\t/c/pt/quente/a\t{\"weight\": 2.2}\n";
        let tmp = std::env::temp_dir().join("neuroaxis_test_cn_hydrate.csv");
        fs::write(&tmp, sample).expect("write");

        let (rep, triples) =
            hydrate_conceptnet_and_collect_features(&mut mem, &tmp, &ConceptNetHydrationConfig::default())
                .expect("hydrate");
        let _ = fs::remove_file(&tmp);

        assert!(rep.sense_disambiguated_edges >= 1);
        assert!(rep.antonym_edges_added >= 2);
        assert_eq!(mem.synapse_weight(hot, cold), 0.0, "antonyms must have 0 synapse weight");
        assert!(
            mem.relations_for(board_plank)
                .iter()
                .any(|&(rk, t, _)| rk == SemanticRelationKind::Associated && t == wood),
            "board --MadeOf--> wood should attach to board_plank sense"
        );
        assert!(
            mem.lookup_lexeme(&pt, "quente")
                .is_some_and(|hits| hits.iter().any(|&(c, _)| c == hot)),
            "cross-lingual Synonym should bind PT 'quente' onto 'hot'"
        );
        assert!(!triples.is_empty());
    }
}
