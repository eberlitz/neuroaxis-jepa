//! Bootstrapped Visual Genome triple & attribute hydration (`M74`).
//!
//! Zero hardcoded predicate vocabulary (invariant 1): relation-kind prototypes are learned
//! strictly from existing non-quarantined typed relations in `AssociativeMemory`, and every
//! Visual Genome predicate string (plus the attribute relation) is bound via cosine similarity
//! against those prototypes under `StasisGate` alignment/support thresholds and per-concept
//! degree caps. Zero new concepts are minted (`+0.0%` `VRAM_idx`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use neuroaxis_core::{ConceptId, SemanticRelationKind};
use neuroaxis_ingest::{
    EvalLeakIndex, VgStreamStats, build_vg_coco_exclusions, stream_vg_attributes,
    stream_vg_relationships,
};
use neuroaxis_memory::AssociativeMemory;

use crate::GroundingError;
use crate::atomic2020_hydrate::{build_surface_lookup, resolve_phrase_concept};

/// Configuration for bootstrapped Visual Genome relation/attribute hydration.
#[derive(Debug, Clone)]
pub struct VgHydrationConfig {
    pub max_relations_per_concept_kind: usize,
    pub min_pair_support: usize,
    pub min_predicate_support: usize,
    pub min_proto_cos: f32,
    pub max_total_edges: usize,
    pub edge_weight: f32,
    pub dry_run: bool,
}

impl Default for VgHydrationConfig {
    fn default() -> Self {
        Self {
            max_relations_per_concept_kind: 8,
            min_pair_support: 3,
            min_predicate_support: 10,
            min_proto_cos: 0.25,
            max_total_edges: 50_000,
            edge_weight: 0.68,
            dry_run: false,
        }
    }
}

/// Summary of a learned predicate -> `SemanticRelationKind` binding.
#[derive(Debug, Clone)]
pub struct VgPredicateBinding {
    pub predicate: String,
    pub kind: SemanticRelationKind,
    pub cosine: f32,
    pub occurrences: usize,
}

/// Telemetry emitted by [`hydrate_visual_genome`].
#[derive(Debug, Clone, Default)]
pub struct VgHydrationReport {
    pub eval_items_indexed: usize,
    pub eval_ngrams_indexed: usize,
    pub coco_val_ids_count: usize,
    pub coco_id_overlaps: usize,
    pub dhash_overlaps: usize,
    pub concepts_before: usize,
    pub concepts_after: usize,
    pub prototypes_built: usize,
    pub unique_predicates_seen: usize,
    pub predicates_bound: usize,
    pub existing_overlap_edges: usize,
    pub edges_added: usize,
    pub skipped_unresolved: usize,
    pub skipped_stasis_predicate: usize,
    pub skipped_stasis_support: usize,
    pub skipped_degree_cap: usize,
    pub skipped_total_cap: usize,
    pub attr_bound_kind: Option<SemanticRelationKind>,
    pub attr_bound_cos: f32,
    pub top_predicate_bindings: Vec<VgPredicateBinding>,
    pub edges_by_kind: BTreeMap<String, usize>,
    pub rel_stats: VgStreamStats,
    pub attr_stats: VgStreamStats,
}

fn l2_normalize_in_place(v: &mut [f32]) -> bool {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq <= 1e-12 {
        return false;
    }
    let inv = norm_sq.sqrt().recip();
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}

fn accumulate_normalized_diff(
    acc: &mut [f32],
    subj_emb: &[f32],
    obj_emb: &[f32],
) -> bool {
    if subj_emb.len() != acc.len() || obj_emb.len() != acc.len() {
        return false;
    }
    let mut norm_sq = 0.0f32;
    for (s, o) in subj_emb.iter().zip(obj_emb.iter()) {
        let d = o - s;
        norm_sq += d * d;
    }
    if norm_sq <= 1e-12 {
        return false;
    }
    let inv = norm_sq.sqrt().recip();
    for ((a, s), o) in acc.iter_mut().zip(subj_emb.iter()).zip(obj_emb.iter()) {
        *a += (o - s) * inv;
    }
    true
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn best_kind_match(
    proto: &[f32],
    kind_protos: &[(SemanticRelationKind, Vec<f32>)],
) -> Option<(SemanticRelationKind, f32)> {
    let mut best: Option<(SemanticRelationKind, f32)> = None;
    for (kind, kproto) in kind_protos {
        let c = dot(proto, kproto);
        if best.is_none_or(|(_, bc)| c > bc) {
            best = Some((*kind, c));
        }
    }
    best
}

/// Build unit-norm relation-difference prototypes `E[normalize(emb(o) - emb(s))]` strictly from
/// existing non-quarantined typed relations in `memory` (excluding `Antonym`).
fn build_relation_kind_prototypes(
    memory: &AssociativeMemory,
    min_edges_per_kind: usize,
) -> (usize, Vec<(SemanticRelationKind, Vec<f32>)>) {
    let dim = memory.dim();
    let mut accum: HashMap<SemanticRelationKind, (Vec<f32>, usize)> = HashMap::new();
    for &raw_cid in memory.concept_order() {
        let cid = memory.canonical_id(raw_cid);
        if memory.is_quarantined(cid) {
            continue;
        }
        let Some(s_emb) = memory.concept_embedding(cid) else {
            continue;
        };
        for (kind, tgt, _w) in memory.relations_for(cid) {
            if kind == SemanticRelationKind::Antonym {
                continue;
            }
            let tc = memory.canonical_id(tgt);
            if tc == cid || memory.is_quarantined(tc) {
                continue;
            }
            let Some(o_emb) = memory.concept_embedding(tc) else {
                continue;
            };
            let entry = accum
                .entry(kind)
                .or_insert_with(|| (vec![0.0f32; dim], 0usize));
            if accumulate_normalized_diff(&mut entry.0, s_emb, o_emb) {
                entry.1 += 1;
            }
        }
    }

    let mut out = Vec::new();
    for (kind, (mut vec, count)) in accum {
        if count >= min_edges_per_kind && l2_normalize_in_place(&mut vec) {
            out.push((kind, vec));
        }
    }
    out.sort_by_key(|(k, _)| format!("{k:?}"));
    (dim, out)
}

/// Hydrate Visual Genome `(subject, predicate, object)` relationships and `(object, attribute)`
/// pairs into `memory` as typed relations using bootstrapped prototype binding (zero hardcoded
/// predicate vocabulary, zero new concepts minted).
pub fn hydrate_visual_genome(
    memory: &mut AssociativeMemory,
    vg_dir: &Path,
    coco_val_ids: &HashSet<u64>,
    dhash_excluded_vg_ids: &HashSet<u64>,
    eval_dir: Option<&Path>,
    cfg: &VgHydrationConfig,
) -> Result<VgHydrationReport, GroundingError> {
    let image_data_json = vg_dir.join("image_data.json");
    let relationships_json = vg_dir.join("relationships.json");
    let attributes_json = vg_dir.join("attributes.json");
    for p in [&image_data_json, &relationships_json] {
        if !p.is_file() {
            return Err(GroundingError::InvalidConfig(format!(
                "missing Visual Genome file '{}'",
                p.display()
            )));
        }
    }

    let mut report = VgHydrationReport {
        coco_val_ids_count: coco_val_ids.len(),
        concepts_before: memory.concept_count(),
        ..VgHydrationReport::default()
    };

    let dedup = if let Some(ed) = eval_dir {
        if ed.is_dir() {
            let idx = EvalLeakIndex::from_eval_dir(ed)
                .map_err(|e| GroundingError::InvalidConfig(e.to_string()))?;
            report.eval_items_indexed = idx.eval_items_indexed();
            report.eval_ngrams_indexed = idx.ngram_count();
            Some(idx)
        } else {
            None
        }
    } else {
        None
    };

    let excl = build_vg_coco_exclusions(&image_data_json, coco_val_ids, dhash_excluded_vg_ids)
        .map_err(|e| GroundingError::InvalidConfig(e.to_string()))?;
    report.coco_id_overlaps = excl.coco_id_overlaps;
    report.dhash_overlaps = excl.dhash_overlaps;

    let mut coco_only_vg_ids = excl.vg_excluded_image_ids;
    for id in dhash_excluded_vg_ids {
        coco_only_vg_ids.remove(id);
    }

    let (dim, kind_protos) = build_relation_kind_prototypes(memory, 8);
    report.prototypes_built = kind_protos.len();
    if kind_protos.is_empty() {
        report.concepts_after = memory.concept_count();
        return Ok(report);
    }

    let lexicon = build_surface_lookup(memory);

    // Pre-index existing typed relations and per-(subject, kind) degrees.
    let mut existing_edges: HashSet<(ConceptId, SemanticRelationKind, ConceptId)> = HashSet::new();
    let mut existing_deg: HashMap<(ConceptId, SemanticRelationKind), usize> = HashMap::new();
    for &raw_cid in memory.concept_order() {
        let cid = memory.canonical_id(raw_cid);
        if memory.is_quarantined(cid) {
            continue;
        }
        for (kind, tgt, _w) in memory.relations_for(cid) {
            let tc = memory.canonical_id(tgt);
            if existing_edges.insert((cid, kind, tc)) {
                *existing_deg.entry((cid, kind)).or_insert(0) += 1;
            }
        }
    }

    // Pass 1: accumulate per-predicate difference prototypes and candidate pair counts.
    let mut pred_ids: HashMap<String, usize> = HashMap::new();
    let mut pred_names: Vec<String> = Vec::new();
    let mut pred_protos: Vec<Vec<f32>> = Vec::new();
    let mut pred_counts: Vec<usize> = Vec::new();
    let mut rel_pair_support: HashMap<(ConceptId, usize, ConceptId), usize> = HashMap::new();

    let rel_stats = stream_vg_relationships(
        &relationships_json,
        &coco_only_vg_ids,
        dhash_excluded_vg_ids,
        dedup.as_ref(),
        |t| {
            let (Some(subj), Some(obj)) = (
                resolve_phrase_concept(&t.subject, &lexicon),
                resolve_phrase_concept(&t.object, &lexicon),
            ) else {
                report.skipped_unresolved += 1;
                return;
            };
            if subj == obj {
                report.skipped_unresolved += 1;
                return;
            }
            let (Some(s_emb), Some(o_emb)) = (
                memory.concept_embedding(subj),
                memory.concept_embedding(obj),
            ) else {
                report.skipped_unresolved += 1;
                return;
            };
            let pid = if let Some(&id) = pred_ids.get(&t.predicate) {
                id
            } else {
                let id = pred_names.len();
                pred_ids.insert(t.predicate.clone(), id);
                pred_names.push(t.predicate);
                pred_protos.push(vec![0.0f32; dim]);
                pred_counts.push(0usize);
                id
            };
            if accumulate_normalized_diff(&mut pred_protos[pid], s_emb, o_emb) {
                pred_counts[pid] += 1;
                *rel_pair_support.entry((subj, pid, obj)).or_insert(0) += 1;
            }
        },
    )
    .map_err(|e| GroundingError::InvalidConfig(e.to_string()))?;
    report.rel_stats = rel_stats;
    report.unique_predicates_seen = pred_names.len();

    // Optional attributes.json pass: learn attribute relation prototype without hardcoding kind.
    let mut attr_proto = vec![0.0f32; dim];
    let mut attr_count = 0usize;
    let mut attr_pair_support: HashMap<(ConceptId, ConceptId), usize> = HashMap::new();
    if attributes_json.is_file() {
        let attr_stats = stream_vg_attributes(
            &attributes_json,
            &coco_only_vg_ids,
            dhash_excluded_vg_ids,
            dedup.as_ref(),
            |p| {
                let (Some(obj), Some(attr)) = (
                    resolve_phrase_concept(&p.object, &lexicon),
                    resolve_phrase_concept(&p.attribute, &lexicon),
                ) else {
                    report.skipped_unresolved += 1;
                    return;
                };
                if obj == attr {
                    report.skipped_unresolved += 1;
                    return;
                }
                let (Some(o_emb), Some(a_emb)) = (
                    memory.concept_embedding(obj),
                    memory.concept_embedding(attr),
                ) else {
                    report.skipped_unresolved += 1;
                    return;
                };
                if accumulate_normalized_diff(&mut attr_proto, o_emb, a_emb) {
                    attr_count += 1;
                    *attr_pair_support.entry((obj, attr)).or_insert(0) += 1;
                }
            },
        )
        .map_err(|e| GroundingError::InvalidConfig(e.to_string()))?;
        report.attr_stats = attr_stats;
    }

    // Pass 2: bind VG predicates & attribute relation strictly via cosine to learned prototypes.
    let mut pred_binding: Vec<Option<(SemanticRelationKind, f32)>> = vec![None; pred_names.len()];
    let mut bindings_summary: Vec<VgPredicateBinding> = Vec::new();
    for (pid, mut pvec) in pred_protos.into_iter().enumerate() {
        let count = pred_counts[pid];
        if count < cfg.min_predicate_support || !l2_normalize_in_place(&mut pvec) {
            continue;
        }
        if let Some((kind, cos)) = best_kind_match(&pvec, &kind_protos) {
            if cos >= cfg.min_proto_cos {
                pred_binding[pid] = Some((kind, cos));
                bindings_summary.push(VgPredicateBinding {
                    predicate: pred_names[pid].clone(),
                    kind,
                    cosine: cos,
                    occurrences: count,
                });
            }
        }
    }
    bindings_summary.sort_by_key(|a| std::cmp::Reverse(a.occurrences));
    report.predicates_bound = bindings_summary.len();
    report.top_predicate_bindings = bindings_summary.into_iter().take(15).collect();

    if attr_count >= cfg.min_predicate_support && l2_normalize_in_place(&mut attr_proto) {
        if let Some((kind, cos)) = best_kind_match(&attr_proto, &kind_protos) {
            report.attr_bound_cos = cos;
            if cos >= cfg.min_proto_cos {
                report.attr_bound_kind = Some(kind);
            }
        }
    }

    // Merge candidate edges by (subj, kind, obj) summing support.
    let mut candidates_map: HashMap<(ConceptId, SemanticRelationKind, ConceptId), usize> =
        HashMap::new();
    for ((subj, pid, obj), support) in rel_pair_support {
        let Some((kind, _cos)) = pred_binding[pid] else {
            report.skipped_stasis_predicate += 1;
            continue;
        };
        *candidates_map.entry((subj, kind, obj)).or_insert(0) += support;
    }
    if let Some(attr_kind) = report.attr_bound_kind {
        for ((obj, attr), support) in attr_pair_support {
            *candidates_map.entry((obj, attr_kind, attr)).or_insert(0) += support;
        }
    }

    let mut ranked: Vec<((ConceptId, SemanticRelationKind, ConceptId), usize)> =
        candidates_map.into_iter().collect();
    ranked.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| a.0.0.0.cmp(&b.0.0.0))
            .then_with(|| a.0.2.0.cmp(&b.0.2.0))
    });

    let mut added_deg: HashMap<(ConceptId, SemanticRelationKind), usize> = HashMap::new();
    let mut new_edges: Vec<(ConceptId, SemanticRelationKind, ConceptId, f32)> = Vec::new();
    for ((subj, kind, obj), support) in ranked {
        if support < cfg.min_pair_support {
            report.skipped_stasis_support += 1;
            continue;
        }
        if existing_edges.contains(&(subj, kind, obj)) {
            report.existing_overlap_edges += 1;
            continue;
        }
        if new_edges.len() >= cfg.max_total_edges {
            report.skipped_total_cap += 1;
            continue;
        }
        let cur = existing_deg.get(&(subj, kind)).copied().unwrap_or(0)
            + added_deg.get(&(subj, kind)).copied().unwrap_or(0);
        if cur >= cfg.max_relations_per_concept_kind {
            report.skipped_degree_cap += 1;
            continue;
        }
        *added_deg.entry((subj, kind)).or_insert(0) += 1;
        *report.edges_by_kind.entry(format!("{kind:?}")).or_insert(0) += 1;
        new_edges.push((subj, kind, obj, cfg.edge_weight));
    }

    report.edges_added = new_edges.len();
    if !cfg.dry_run && !new_edges.is_empty() {
        let _ = memory.seed_dictionary_relations_bulk(&new_edges);
    }
    report.concepts_after = memory.concept_count();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{LanguageTag, PartOfSpeech, SemanticCategory};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(prefix: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = std::env::temp_dir().join(format!("{prefix}_{nanos}"));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn m74_vg_hydration_binds_predicates_from_memory_prototypes_without_hardcoded_vocab_and_enforces_stasis_and_degree_caps()
    {
        let dir = tmp_dir("m74_vg_hydrate");
        let en = LanguageTag::en();
        let dim = 8usize;
        let mut mem = AssociativeMemory::new(dim);
        let mut seq = 0usize;

        let mut add_word = |w: &str, emb: Vec<f32>| -> ConceptId {
            seq += 1;
            let cid = mem
                .insert_concept_with_synset(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    Some(w.to_string()),
                    Some(format!("n:{seq:08}")),
                    emb,
                    None,
                    0,
                )
                .expect("insert concept");
            let _ = mem.bind_lexeme_hebbian(w, en.clone(), cid, 1.0);
            cid
        };

        // Construct 8 LocatedIn pairs with consistent +axis[0] shift.
        let mut seed_edges = Vec::new();
        for i in 0..8 {
            let s = add_word(&format!("src{i}"), vec![0.0, (i as f32) * 0.05, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0]);
            let o = add_word(&format!("dst{i}"), vec![1.0, (i as f32) * 0.05, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0]);
            seed_edges.push((s, SemanticRelationKind::LocatedIn, o, 0.8));
        }
        // Construct 8 HasProperty pairs with consistent +axis[1] shift.
        for i in 0..8 {
            let s = add_word(&format!("obj{i}"), vec![0.2, 0.0, (i as f32) * 0.05, 0.0, 0.0, 0.0, 0.0, 0.0]);
            let o = add_word(&format!("prp{i}"), vec![0.2, 1.0, (i as f32) * 0.05, 0.0, 0.0, 0.0, 0.0, 0.0]);
            seed_edges.push((s, SemanticRelationKind::HasProperty, o, 0.8));
        }
        // Add orthogonal noise concept.
        let _ = add_word("cat", vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let _ = add_word("mat", vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let _ = add_word("rug", vec![1.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let _ = add_word("soft", vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let _ = add_word("weird", vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        let _ = mem.seed_dictionary_relations_bulk(&seed_edges);

        std::fs::write(
            dir.join("image_data.json"),
            r#"[{"image_id": 10, "coco_id": null},{"image_id": 11, "coco_id": null},{"image_id": 12, "coco_id": 42}]"#,
        )
        .unwrap();
        // Arbitrary predicate "zorbon" aligns with +axis[0] (LocatedIn),
        // "noise_pred" aligns with +axis[3] (rejected by min_proto_cos).
        std::fs::write(
            dir.join("relationships.json"),
            r#"[
                {"image_id": 10, "relationships": [
                    {"predicate": "zorbon", "subject": {"name": "cat"}, "object": {"name": "mat"}},
                    {"predicate": "zorbon", "subject": {"name": "cat"}, "object": {"name": "rug"}},
                    {"predicate": "noise_pred", "subject": {"name": "cat"}, "object": {"name": "weird"}}
                ]},
                {"image_id": 11, "relationships": [
                    {"predicate": "zorbon", "subject": {"name": "cat"}, "object": {"name": "mat"}},
                    {"predicate": "zorbon", "subject": {"name": "cat"}, "object": {"name": "rug"}},
                    {"predicate": "noise_pred", "subject": {"name": "cat"}, "object": {"name": "weird"}}
                ]},
                {"image_id": 12, "relationships": [
                    {"predicate": "zorbon", "subject": {"name": "cat"}, "object": {"name": "mat"}}
                ]}
            ]"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("attributes.json"),
            r#"[
                {"image_id": 10, "attributes": [{"names": ["cat"], "attributes": ["soft"]}]},
                {"image_id": 11, "attributes": [{"names": ["cat"], "attributes": ["soft"]}]}
            ]"#,
        )
        .unwrap();

        let mut coco_val_ids = HashSet::new();
        coco_val_ids.insert(42u64);
        let cfg = VgHydrationConfig {
            max_relations_per_concept_kind: 1, // cap forces cat->rug dropped
            min_pair_support: 2,
            min_predicate_support: 2,
            min_proto_cos: 0.50,
            max_total_edges: 100,
            edge_weight: 0.70,
            dry_run: false,
        };
        let rep = hydrate_visual_genome(
            &mut mem,
            &dir,
            &coco_val_ids,
            &HashSet::new(),
            None,
            &cfg,
        )
        .unwrap();

        assert_eq!(rep.coco_id_overlaps, 1);
        assert_eq!(rep.concepts_before, rep.concepts_after);
        assert_eq!(rep.prototypes_built, 2);
        assert_eq!(rep.predicates_bound, 1);
        assert_eq!(rep.top_predicate_bindings[0].predicate, "zorbon");
        assert_eq!(rep.top_predicate_bindings[0].kind, SemanticRelationKind::LocatedIn);
        assert_eq!(rep.attr_bound_kind, Some(SemanticRelationKind::HasProperty));
        assert_eq!(rep.skipped_stasis_predicate, 1);
        assert_eq!(rep.skipped_degree_cap, 1);
        assert_eq!(rep.edges_added, 2); // cat-LocatedIn->mat + cat-HasProperty->soft

        let _ = std::fs::remove_dir_all(&dir);
    }
}
