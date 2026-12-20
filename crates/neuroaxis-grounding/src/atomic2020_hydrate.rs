//! Data-driven ATOMIC2020 (`R-180`) event-causality & physical-affordance hydration
//! into `AssociativeMemory` typed relations (`M71`).
//!
//! - Maps dataset relation tags at load time into `SemanticRelationKind` (no hardcoded concept
//!   vocabulary; concepts resolve strictly through existing `AssociativeMemory` lexical bindings).
//! - Applies `EvalLeakIndex` deduplication against `data/eval/{piqa,csqa,arc}` so `0` overlapping
//!   eval items are ingested.
//! - Tracks exact overlap against already-hydrated ConceptNet/WordNet relations and enforces
//!   per-`(ConceptId, SemanticRelationKind)` degree caps.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use neuroaxis_core::{ConceptId, LanguageTag, SemanticRelationKind};
use neuroaxis_ingest::{
    Atomic2020StreamStats, EvalLeakIndex, clean_atomic_text, stream_atomic2020_edges,
};
use neuroaxis_memory::AssociativeMemory;

use crate::GroundingError;

/// Configuration for ATOMIC2020 typed-relation hydration.
#[derive(Debug, Clone)]
pub struct Atomic2020HydrationConfig {
    pub max_relations_per_concept_kind: usize,
    pub edge_weight: f32,
    pub dry_run: bool,
}

impl Default for Atomic2020HydrationConfig {
    fn default() -> Self {
        Self {
            max_relations_per_concept_kind: 12,
            edge_weight: 0.72,
            dry_run: false,
        }
    }
}

/// Summary report returned by [`hydrate_atomic2020`].
#[derive(Debug, Clone, Default)]
pub struct Atomic2020HydrationReport {
    pub stream_stats: Atomic2020StreamStats,
    pub eval_items_indexed: usize,
    pub eval_ngrams_indexed: usize,
    pub edges_added: usize,
    pub conceptnet_overlap_edges: usize,
    pub skipped_unmapped_relation: usize,
    pub skipped_unresolved_concepts: usize,
    pub skipped_degree_cap: usize,
    pub edges_by_kind: BTreeMap<String, usize>,
}

/// Load-time mapping from ATOMIC2020 relation tags to `SemanticRelationKind`.
///
/// Negative / inhibitory relations (`NotDesires`, `HinderedBy`) return `None` so they are
/// never injected as positive causal or associative edges.
pub fn map_atomic2020_relation(rel: &str) -> Option<SemanticRelationKind> {
    match rel.trim() {
        "ObjectUse" | "CapableOf" => Some(SemanticRelationKind::UsedFor),
        "AtLocation" => Some(SemanticRelationKind::LocatedIn),
        "MadeUpOf" => Some(SemanticRelationKind::PartOf),
        "HasProperty" | "xAttr" => Some(SemanticRelationKind::HasProperty),
        "Causes" | "xEffect" | "oEffect" | "isAfter" | "xReason" | "xIntent" | "xReact"
        | "oReact" | "xWant" | "oWant" => Some(SemanticRelationKind::Causes),
        "xNeed" | "isBefore" | "HasSubEvent" => Some(SemanticRelationKind::DependsOn),
        "Desires" => Some(SemanticRelationKind::Associated),
        _ => None,
    }
}

/// Build a lowercase surface-form -> canonical `ConceptId` lookup strictly from existing
/// non-provisional lexical bindings in `memory` (zero hardcoded vocabulary).
pub(crate) fn build_surface_lookup(memory: &AssociativeMemory) -> HashMap<String, ConceptId> {
    let en = LanguageTag::en();
    let mut map: HashMap<String, (ConceptId, f32)> = HashMap::new();
    for &raw_cid in memory.concept_order() {
        let cid = memory.canonical_id(raw_cid);
        if memory.is_quarantined(cid) {
            continue;
        }
        let Some(node) = memory.concept(cid) else {
            continue;
        };
        if node.provisional || node.nameless {
            continue;
        }
        for (lemma, conf) in memory.lexemes_for_concept(cid, &en) {
            let key = lemma.trim().to_ascii_lowercase().replace('_', " ");
            if key.len() >= 2 {
                map.entry(key)
                    .and_modify(|e| {
                        if *conf > e.1 {
                            *e = (cid, *conf);
                        }
                    })
                    .or_insert((cid, *conf));
            }
        }
    }
    map.into_iter().map(|(k, (cid, _))| (k, cid)).collect()
}

/// Resolve a short ATOMIC2020 phrase to an existing `ConceptId` via `lexicon`:
/// 1. Exact cleaned phrase match,
/// 2. Longest contiguous bigram present in `lexicon`,
/// 3. Longest single content token (>= 3 chars, excluding generic placeholder tokens) present in `lexicon`.
pub(crate) fn resolve_phrase_concept(
    raw: &str,
    lexicon: &HashMap<String, ConceptId>,
) -> Option<ConceptId> {
    let cleaned = clean_atomic_text(raw).to_ascii_lowercase();
    let norm: String = cleaned
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
        .collect();
    let toks: Vec<&str> = norm.split_whitespace().collect();
    if toks.is_empty() {
        return None;
    }

    let full = toks.join(" ");
    if let Some(&cid) = lexicon.get(&full) {
        return Some(cid);
    }

    // Try bigrams (prefer longest).
    let mut best_bi: Option<(usize, ConceptId)> = None;
    for win in toks.windows(2) {
        if matches!(
            win[0],
            "someone" | "another" | "person" | "something" | "the" | "a" | "an" | "to"
        ) {
            continue;
        }
        let bi = format!("{} {}", win[0], win[1]);
        if let Some(&cid) = lexicon.get(&bi) {
            let len = bi.len();
            if best_bi.is_none_or(|(bl, _)| len > bl) {
                best_bi = Some((len, cid));
            }
        }
    }
    if let Some((_, cid)) = best_bi {
        return Some(cid);
    }

    // Fallback: longest single content token in lexicon.
    let mut best_tok: Option<(usize, ConceptId)> = None;
    for &tok in &toks {
        if tok.len() < 3
            || matches!(
                tok,
                "someone"
                    | "another"
                    | "person"
                    | "something"
                    | "third"
                    | "the"
                    | "and"
                    | "for"
                    | "with"
                    | "from"
                    | "that"
                    | "this"
                    | "have"
                    | "will"
                    | "they"
                    | "their"
            )
        {
            continue;
        }
        if let Some(&cid) = lexicon.get(tok) {
            if best_tok.is_none_or(|(bl, _)| tok.len() > bl) {
                best_tok = Some((tok.len(), cid));
            }
        }
    }
    best_tok.map(|(_, cid)| cid)
}

/// Stream `atomic_tsv` (`data/train/atomic2020/train.tsv`), filter out any eval-overlapping
/// rows via `eval_dir`, measure overlap against already-hydrated relations in `memory`,
/// and bulk-seed new typed relations (unless `cfg.dry_run` is true).
pub fn hydrate_atomic2020(
    memory: &mut AssociativeMemory,
    atomic_tsv: &Path,
    eval_dir: Option<&Path>,
    cfg: &Atomic2020HydrationConfig,
) -> Result<Atomic2020HydrationReport, GroundingError> {
    let mut report = Atomic2020HydrationReport::default();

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

    let lexicon = build_surface_lookup(memory);

    // Pre-index existing typed relations in `memory` to measure exact ConceptNet/WordNet overlap
    // and current per-(subject, kind) degree.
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

    let mut new_edges: Vec<(ConceptId, SemanticRelationKind, ConceptId, f32)> = Vec::new();
    let mut seen_new: HashSet<(ConceptId, SemanticRelationKind, ConceptId)> = HashSet::new();
    let mut added_deg: HashMap<(ConceptId, SemanticRelationKind), usize> = HashMap::new();

    let stream_stats = stream_atomic2020_edges(atomic_tsv, dedup.as_ref(), |edge| {
        let Some(kind) = map_atomic2020_relation(&edge.relation) else {
            report.skipped_unmapped_relation += 1;
            return;
        };
        let Some(subj) = resolve_phrase_concept(&edge.head, &lexicon) else {
            report.skipped_unresolved_concepts += 1;
            return;
        };
        let Some(obj) = resolve_phrase_concept(&edge.tail, &lexicon) else {
            report.skipped_unresolved_concepts += 1;
            return;
        };
        if subj == obj {
            report.skipped_unresolved_concepts += 1;
            return;
        }

        if existing_edges.contains(&(subj, kind, obj)) {
            report.conceptnet_overlap_edges += 1;
            return;
        }
        if !seen_new.insert((subj, kind, obj)) {
            return;
        }

        let cur = existing_deg.get(&(subj, kind)).copied().unwrap_or(0)
            + added_deg.get(&(subj, kind)).copied().unwrap_or(0);
        if cur >= cfg.max_relations_per_concept_kind {
            report.skipped_degree_cap += 1;
            return;
        }

        *added_deg.entry((subj, kind)).or_insert(0) += 1;
        *report.edges_by_kind.entry(format!("{kind:?}")).or_insert(0) += 1;
        report.edges_added += 1;
        new_edges.push((subj, kind, obj, cfg.edge_weight));
    })
    .map_err(|e| GroundingError::InvalidConfig(e.to_string()))?;

    report.stream_stats = stream_stats;

    if !cfg.dry_run && !new_edges.is_empty() {
        let _ = memory.seed_dictionary_relations_bulk(&new_edges);
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{PartOfSpeech, SemanticCategory};
    use std::fs::File;
    use std::io::Write;

    #[test]
    fn m71_hydrates_atomic2020_into_typed_relations_with_conceptnet_overlap_and_zero_eval_leak() {
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();
        let mut add = |w: &str, idx: usize| -> ConceptId {
            let mut v = vec![0.0f32; 16];
            v[idx % 16] = 1.0;
            let cid = mem
                .insert_concept_with_synset(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    Some(w.to_string()),
                    Some(format!("n:{idx:08}")),
                    v,
                    None,
                    0,
                )
                .expect("insert concept");
            let _ = mem.bind_lexeme_hebbian(w, en.clone(), cid, 1.0);
            cid
        };
        let c_hammer = add("hammer", 0);
        let c_nail = add("nail", 1);
        let c_glass = add("glass", 2);
        let c_shard = add("shard", 3);
        let c_coffee = add("coffee", 4);
        let c_water = add("water", 5);

        // Pre-seed a ConceptNet edge (hammer UsedFor nail) to verify overlap counting.
        let _ = mem.seed_dictionary_relations_bulk(&[(
            c_hammer,
            SemanticRelationKind::UsedFor,
            c_nail,
            0.85,
        )]);

        let dir = std::env::temp_dir().join(format!("neuroaxis_m71_hyd_{}", std::process::id()));
        let piqa_dir = dir.join("eval").join("piqa");
        std::fs::create_dir_all(&piqa_dir).expect("mkdir piqa");
        std::fs::write(
            piqa_dir.join("valid.jsonl"),
            r#"{"goal":"Remove soap scum from shower door.","sol1":"Rub hard with dryer sheets.","sol2":"Rub hard with bed sheets."}"#,
        )
        .expect("write piqa");

        let tsv = dir.join("train.tsv");
        {
            let mut f = File::create(&tsv).expect("create tsv");
            writeln!(f, "head\trelation\ttail").expect("w");
            // Overlap with pre-existing ConceptNet edge:
            writeln!(f, "hammer\tObjectUse\tnail").expect("w");
            // New causal edge:
            writeln!(f, "PersonX drops glass\txEffect\tshard").expect("w");
            // New prerequisite edge:
            writeln!(f, "coffee\txNeed\twater").expect("w");
            // Inhibitory relation must be skipped:
            writeln!(f, "glass\tNotDesires\thammer").expect("w");
            // Eval-overlapping row must be dropped:
            writeln!(f, "Remove soap scum from shower door\txNeed\twater").expect("w");
        }

        let rep = hydrate_atomic2020(
            &mut mem,
            &tsv,
            Some(&dir.join("eval")),
            &Atomic2020HydrationConfig::default(),
        )
        .expect("hydrate atomic2020");

        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(rep.stream_stats.skipped_eval_overlap, 1);
        assert_eq!(rep.conceptnet_overlap_edges, 1);
        assert_eq!(rep.skipped_unmapped_relation, 1);
        assert_eq!(rep.edges_added, 2);
        assert!(mem
            .relations_for(c_glass)
            .iter()
            .any(|&(k, t, _)| k == SemanticRelationKind::Causes && t == c_shard));
        assert!(mem
            .relations_for(c_coffee)
            .iter()
            .any(|&(k, t, _)| k == SemanticRelationKind::DependsOn && t == c_water));
    }
}
