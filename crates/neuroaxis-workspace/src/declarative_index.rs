//! Milestone 53a / H2: Leak-Free Long-Term Declarative Semantic Memory Index (`DeclarativeMemoryIndex`).
//!
//! Pure non-LLM content-addressable associative retrieval over `neuroaxis`'s permissive
//! world-knowledge corpora (strictly 0% eval-benchmark leakage, 0% Share-Alike / NC data):
//! 1. **Permissive Commonsense Cache** (`permissive_commonsense_en.tsv`): compiled from
//!    `ATOMIC 2020` (`CC BY 4.0`) + `Visual Genome` scene graphs (`CC BY 4.0`) + `WordNet 3.0`.
//! 2. **Permissive Prose JSONLs** (`art_idx % 10 != 0`): `common_pile_m122` (`libretexts`,
//!    `pressbooks`, `oercommons`) + `cosmopedia_m122` (`openstax`, `khanacademy`, `wikihow`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use neuroaxis_core::{SemanticRelationKind, singularize_en_lemma};
use neuroaxis_ingest::{
    EvalLeakIndex, WordNetCorpus, clean_atomic_text, load_coco_val_image_ids,
    stream_atomic2020_edges, stream_vg_attributes, stream_vg_relationships,
};
use neuroaxis_memory::is_non_inducible_function_word;
use serde::{Deserialize, Serialize};

use crate::model::WorkspaceError;

const DECLARATIVE_INDEX_CACHE_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SourceFileStamp {
    path: String,
    len: u64,
    mtime_secs: u64,
    mtime_nanos: u32,
}

#[derive(Debug, Serialize, Deserialize)]
struct DeclarativeIndexCacheEnvelope {
    version: u32,
    stamps: Vec<SourceFileStamp>,
    index: DeclarativeMemoryIndex,
}

fn source_file_stamp(path: &Path) -> Option<SourceFileStamp> {
    let meta = fs::metadata(path).ok()?;
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let (mtime_secs, mtime_nanos) = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| (d.as_secs(), d.subsec_nanos()))
        .unwrap_or((0, 0));
    Some(SourceFileStamp {
        path: canon.display().to_string(),
        len: meta.len(),
        mtime_secs,
        mtime_nanos,
    })
}

/// Returns the default on-disk cache path for [`DeclarativeMemoryIndex`] (`~/.cache/neuroaxis/declarative_index_v1.cbor`).
pub fn default_declarative_index_cache_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("neuroaxis").join("declarative_index_v1.cbor"));
        }
    }
    std::env::var_os("HOME").map(|h| {
        PathBuf::from(h)
            .join(".cache")
            .join("neuroaxis")
            .join("declarative_index_v1.cbor")
    })
}

/// Semantic relation type stored in `permissive_commonsense_en.tsv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CommonsenseRel {
    AtLocation,
    UsedFor,
    Causes,
    CausesDesire,
    CapableOf,
    HasPrerequisite,
    HasSubevent,
    MotivatedByGoal,
    HasProperty,
    PartOf,
    HasA,
    ReceivesAction,
    MadeOf,
    IsA,
    MannerOf,
    Antonym,
    DistinctFrom,
    Synonym,
    SimilarTo,
    RelatedTo,
}

impl CommonsenseRel {
    pub const fn is_antonym_like(self) -> bool {
        matches!(self, Self::Antonym | Self::DistinctFrom)
    }
}

/// Compact numeric code for commonsense relations stored in `permissive_commonsense_en.tsv`.
fn rel_to_code(rel: CommonsenseRel) -> u8 {
    match rel {
        CommonsenseRel::AtLocation => 1,
        CommonsenseRel::UsedFor => 2,
        CommonsenseRel::Causes => 3,
        CommonsenseRel::CausesDesire => 4,
        CommonsenseRel::CapableOf => 5,
        CommonsenseRel::HasPrerequisite => 6,
        CommonsenseRel::HasSubevent => 7,
        CommonsenseRel::MotivatedByGoal => 8,
        CommonsenseRel::HasProperty => 9,
        CommonsenseRel::PartOf => 10,
        CommonsenseRel::HasA => 11,
        CommonsenseRel::ReceivesAction => 12,
        CommonsenseRel::MadeOf => 13,
        CommonsenseRel::IsA => 14,
        CommonsenseRel::MannerOf => 15,
        CommonsenseRel::Antonym => 16,
        CommonsenseRel::DistinctFrom => 17,
        CommonsenseRel::Synonym => 18,
        CommonsenseRel::SimilarTo => 19,
        CommonsenseRel::RelatedTo => 20,
    }
}

fn code_to_rel(code: u8) -> Option<CommonsenseRel> {
    match code {
        1 => Some(CommonsenseRel::AtLocation),
        2 => Some(CommonsenseRel::UsedFor),
        3 => Some(CommonsenseRel::Causes),
        4 => Some(CommonsenseRel::CausesDesire),
        5 => Some(CommonsenseRel::CapableOf),
        6 => Some(CommonsenseRel::HasPrerequisite),
        7 => Some(CommonsenseRel::HasSubevent),
        8 => Some(CommonsenseRel::MotivatedByGoal),
        9 => Some(CommonsenseRel::HasProperty),
        10 => Some(CommonsenseRel::PartOf),
        11 => Some(CommonsenseRel::HasA),
        12 => Some(CommonsenseRel::ReceivesAction),
        13 => Some(CommonsenseRel::MadeOf),
        14 => Some(CommonsenseRel::IsA),
        15 => Some(CommonsenseRel::MannerOf),
        16 => Some(CommonsenseRel::Antonym),
        17 => Some(CommonsenseRel::DistinctFrom),
        18 => Some(CommonsenseRel::Synonym),
        19 => Some(CommonsenseRel::SimilarTo),
        20 => Some(CommonsenseRel::RelatedTo),
        _ => None,
    }
}

fn atomic_rel_to_cs(rel: &str) -> Option<CommonsenseRel> {
    match rel {
        "AtLocation" => Some(CommonsenseRel::AtLocation),
        "ObjectUse" => Some(CommonsenseRel::UsedFor),
        "xEffect" | "oEffect" | "Causes" => Some(CommonsenseRel::Causes),
        "xWant" | "oWant" | "CausesDesire" => Some(CommonsenseRel::CausesDesire),
        "CapableOf" => Some(CommonsenseRel::CapableOf),
        "xNeed" | "HasPrerequisite" => Some(CommonsenseRel::HasPrerequisite),
        "isBefore" | "isAfter" | "HasSubevent" => Some(CommonsenseRel::HasSubevent),
        "xIntent" | "MotivatedByGoal" => Some(CommonsenseRel::MotivatedByGoal),
        "xAttr" | "xReact" | "oReact" | "HasProperty" => Some(CommonsenseRel::HasProperty),
        "PartOf" => Some(CommonsenseRel::PartOf),
        "HasA" => Some(CommonsenseRel::HasA),
        "MadeUpOf" | "MadeOf" => Some(CommonsenseRel::MadeOf),
        "IsA" => Some(CommonsenseRel::IsA),
        "ReceivesAction" => Some(CommonsenseRel::ReceivesAction),
        _ => None,
    }
}

fn normalize_content_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '\'') {
        let tok = raw.trim_matches('\'').to_ascii_lowercase();
        if tok.len() < 2 || is_non_inducible_function_word(&tok) {
            continue;
        }
        let sing = singularize_en_lemma(&tok);
        out.push(if sing.len() >= 2 { sing } else { tok });
    }
    out
}

fn extract_candidate_phrases(text: &str) -> Vec<String> {
    let raw_words: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|w| w.trim_matches('\'').to_ascii_lowercase())
        .filter(|w| w.len() >= 2)
        .collect();
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for win in [3usize, 2] {
        if raw_words.len() >= win {
            for w in raw_words.windows(win) {
                let p = w.join(" ");
                if seen.insert(p.clone()) {
                    out.push(p);
                }
            }
        }
    }
    for w in &raw_words {
        if is_non_inducible_function_word(w) {
            continue;
        }
        if seen.insert(w.clone()) {
            out.push(w.clone());
        }
        let sing = singularize_en_lemma(w);
        if sing.len() >= 2 && sing != *w && seen.insert(sing.clone()) {
            out.push(sing);
        }
    }
    out
}

fn cs_relation_affinity(prompt_lower: &str, rel: CommonsenseRel) -> f32 {
    let padded = format!(" {prompt_lower} ");
    let is_where =
        padded.contains(" where ") || padded.contains(" location ") || padded.contains(" place ");
    let is_why = padded.contains(" why ")
        || padded.contains(" cause")
        || padded.contains(" result")
        || padded.contains(" explain")
        || padded.contains(" effect ");
    let is_used = padded.contains(" used ")
        || padded.contains(" tool ")
        || padded.contains(" equipment ")
        || padded.contains(" for ")
        || padded.contains(" how ");
    let is_kind =
        padded.contains(" kind ") || padded.contains(" type ") || padded.contains(" example ");
    let is_part =
        padded.contains(" made ") || padded.contains(" part ") || padded.contains(" consist");

    match rel {
        CommonsenseRel::AtLocation if is_where => 1.8,
        CommonsenseRel::PartOf | CommonsenseRel::HasA if is_where || is_part => 1.5,
        CommonsenseRel::MadeOf | CommonsenseRel::HasProperty if is_part => 1.6,
        CommonsenseRel::Causes
        | CommonsenseRel::CausesDesire
        | CommonsenseRel::MotivatedByGoal
        | CommonsenseRel::HasPrerequisite
        | CommonsenseRel::HasSubevent
            if is_why =>
        {
            1.7
        }
        CommonsenseRel::UsedFor | CommonsenseRel::CapableOf | CommonsenseRel::ReceivesAction
            if is_used =>
        {
            1.7
        }
        CommonsenseRel::IsA | CommonsenseRel::MannerOf if is_kind => 1.6,
        CommonsenseRel::RelatedTo => 0.70,
        _ => 1.0,
    }
}

/// Ensures the compact English permissive commonsense cache TSV exists at `cache_tsv_path`,
/// compiling edges from `ATOMIC 2020` (`CC BY 4.0`), `Visual Genome` scene graphs (`CC BY 4.0`),
/// and `WordNet 3.0`. Returns `Ok(true)` if the TSV is ready on disk.
pub fn ensure_permissive_commonsense_cache(
    train_dir: &Path,
    wordnet_dir: Option<&Path>,
    eval_dir: Option<&Path>,
    cache_tsv_path: &Path,
) -> Result<bool, WorkspaceError> {
    if cache_tsv_path.is_file() {
        return Ok(true);
    }
    let atomic_tsv = train_dir.join("atomic2020").join("train.tsv");
    let vg_dir = train_dir.join("visual_genome");
    let vg_rels = vg_dir.join("relationships.json");
    let vg_attrs = vg_dir.join("attributes.json");
    let has_wn = wordnet_dir.is_some_and(|p| p.is_dir());
    if !atomic_tsv.is_file() && !vg_rels.is_file() && !vg_attrs.is_file() && !has_wn {
        return Ok(false);
    }
    if let Some(parent) = cache_tsv_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| WorkspaceError::Store(format!("create cache dir: {e}")))?;
    }

    let tmp_path = cache_tsv_path.with_extension("tsv.tmp");
    let out_file = File::create(&tmp_path)
        .map_err(|e| WorkspaceError::Store(format!("create commonsense cache: {e}")))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, out_file);
    let mut write_err: Option<std::io::Error> = None;
    let mut total_written = 0usize;

    let mut emit = |rel: CommonsenseRel, head: &str, tail: &str, weight: f32| {
        if write_err.is_some() {
            return;
        }
        let s = head.replace(['_', '\t', '\n', '\r'], " ");
        let e = tail.replace(['_', '\t', '\n', '\r'], " ");
        let s = s.trim();
        let e = e.trim();
        if s.len() < 2 || e.len() < 2 || s.eq_ignore_ascii_case(e) {
            return;
        }
        let code = rel_to_code(rel);
        if let Err(err) = writeln!(writer, "{code}\t{s}\t{e}\t{weight:.2}") {
            write_err = Some(err);
        } else {
            total_written += 1;
        }
    };

    let eval_dedup = eval_dir
        .filter(|d| d.is_dir())
        .and_then(|d| EvalLeakIndex::from_eval_dir(d).ok());

    // 1. ATOMIC 2020 (CC BY 4.0)
    if atomic_tsv.is_file() {
        let _ = stream_atomic2020_edges(&atomic_tsv, eval_dedup.as_ref(), |edge| {
            let Some(rel) = atomic_rel_to_cs(&edge.relation) else {
                return;
            };
            let h = clean_atomic_text(&edge.head);
            let t = clean_atomic_text(&edge.tail);
            emit(rel, &h, &t, 2.0);
        });
    }

    // 2. Visual Genome scene graphs (CC BY 4.0, JSON only — capped for compact cache)
    let coco_val_ids = eval_dir
        .map(|ed| load_coco_val_image_ids(&ed.join("coco2017").join("annotations").join("captions_val2017.json")))
        .unwrap_or_default();
    let empty_dhash = HashSet::new();
    const VG_CAP: usize = 120_000;
    let mut vg_count = 0usize;
    if vg_rels.is_file() {
        let _ = stream_vg_relationships(&vg_rels, &coco_val_ids, &empty_dhash, eval_dedup.as_ref(), |t| {
            if vg_count >= VG_CAP {
                return;
            }
            let pred = t.predicate.to_ascii_lowercase();
            let rel = if pred.contains("in") || pred.contains("on") || pred.contains("at") || pred.contains("near") {
                CommonsenseRel::AtLocation
            } else if pred.contains("has") || pred.contains("with") || pred.contains("holding") || pred.contains("wearing") {
                CommonsenseRel::HasA
            } else if pred.contains("part") {
                CommonsenseRel::PartOf
            } else {
                CommonsenseRel::RelatedTo
            };
            emit(rel, &t.subject, &t.object, 1.5);
            vg_count += 1;
        });
    }
    if vg_attrs.is_file() && vg_count < VG_CAP {
        let _ = stream_vg_attributes(&vg_attrs, &coco_val_ids, &empty_dhash, eval_dedup.as_ref(), |a| {
            if vg_count >= VG_CAP {
                return;
            }
            emit(CommonsenseRel::HasProperty, &a.object, &a.attribute, 1.5);
            vg_count += 1;
        });
    }

    // 3. WordNet 3.0 relations
    if let Some(wn_dir) = wordnet_dir {
        if let Ok(wn) = WordNetCorpus::load_from_dir(wn_dir) {
            for syn in wn.synsets.values() {
                let Some(head) = syn.lemmas.first() else {
                    continue;
                };
                for ptr in &syn.pointers {
                    let Some(target_syn) = wn.synsets.get(&ptr.target) else {
                        continue;
                    };
                    let Some(tail) = target_syn.lemmas.first() else {
                        continue;
                    };
                    let cs_rel = match neuroaxis_ingest::pointer_to_relation(&ptr.symbol) {
                        Some(SemanticRelationKind::Hypernym) => CommonsenseRel::IsA,
                        Some(SemanticRelationKind::Holonym) => CommonsenseRel::PartOf,
                        Some(SemanticRelationKind::Meronym) => CommonsenseRel::HasA,
                        Some(SemanticRelationKind::Similar) => CommonsenseRel::SimilarTo,
                        Some(SemanticRelationKind::Antonym) => CommonsenseRel::Antonym,
                        _ => continue,
                    };
                    emit(cs_rel, head, tail, 2.5);
                }
            }
        }
    }

    if let Some(err) = write_err {
        let _ = fs::remove_file(&tmp_path);
        return Err(WorkspaceError::Store(format!(
            "write commonsense cache: {err}"
        )));
    }
    writer
        .flush()
        .map_err(|e| WorkspaceError::Store(format!("flush commonsense cache: {e}")))?;
    drop(writer);
    if total_written == 0 {
        let _ = fs::remove_file(&tmp_path);
        return Ok(false);
    }
    fs::rename(&tmp_path, cache_tsv_path)
        .map_err(|e| WorkspaceError::Store(format!("rename commonsense cache: {e}")))?;
    Ok(true)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CsProposition {
    rel: CommonsenseRel,
    weight: f32,
}

/// Read-only, leak-free long-term declarative memory index combining permissive commonsense
/// assertions (`ATOMIC 2020`, `Visual Genome` graphs, `WordNet 3.0`) and permissive prose JSONLs
/// (`art_idx % 10 != 0`).
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct DeclarativeMemoryIndex {
    // Commonsense multi-word graph & cross-side proposition postings
    cn_edges_by_phrase: HashMap<String, Vec<(CommonsenseRel, String, f32)>>,
    cn_props: Vec<CsProposition>,
    cn_start_postings: HashMap<String, Vec<u32>>,
    cn_end_postings: HashMap<String, Vec<u32>>,
    // Permissive prose (art_idx % 10 != 0) BM25 sentence inverted index
    wiki_vocab: HashMap<String, u32>,
    wiki_idf: Vec<f32>,
    wiki_postings: Vec<Vec<u32>>,
    wiki_sent_len: Vec<u16>,
    wiki_avg_len: f32,
}

impl DeclarativeMemoryIndex {
    /// Builds the declarative index from optional permissive commonsense cache TSV and prose JSONLs.
    /// Strictly skips `art_idx % 10 == 0` in prose JSONLs for leak-free eval hygiene.
    pub fn load_from_paths(
        commonsense_tsv: Option<&Path>,
        prose_jsonls: &[&Path],
    ) -> Result<Self, WorkspaceError> {
        let mut idx = Self::default();
        if let Some(p) = commonsense_tsv {
            if p.is_file() {
                idx.load_commonsense_tsv(p)?;
            }
        }
        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut postings: Vec<Vec<u32>> = Vec::new();
        let mut sent_len: Vec<u16> = Vec::new();
        let mut total_len: u64 = 0;
        for &p in prose_jsonls {
            if p.is_file() {
                idx.load_permissive_prose_jsonl_into(
                    p,
                    &mut vocab,
                    &mut postings,
                    &mut sent_len,
                    &mut total_len,
                )?;
            }
        }
        if !sent_len.is_empty() {
            let n_docs = sent_len.len().max(1) as f32;
            let max_df = (sent_len.len() / 8).clamp(50, 25_000);
            let mut idf = vec![0.0_f32; postings.len()];
            for (tid, plist) in postings.iter_mut().enumerate() {
                let df = plist.len();
                if df == 0 || df > max_df {
                    plist.clear();
                    plist.shrink_to_fit();
                    idf[tid] = 0.0;
                } else {
                    idf[tid] = (1.0 + n_docs / (1.0 + df as f32)).ln();
                }
            }
            idx.wiki_vocab = vocab;
            idx.wiki_idf = idf;
            idx.wiki_postings = postings;
            idx.wiki_sent_len = sent_len;
            idx.wiki_avg_len = (total_len as f32) / n_docs;
        }
        Ok(idx)
    }

    /// Loads [`DeclarativeMemoryIndex`] via the default user cache (`~/.cache/neuroaxis/declarative_index_v1.cbor`),
    /// rebuilding atomically whenever source file stamps differ or the cache is absent/corrupt.
    pub fn load_from_paths_cached(
        commonsense_tsv: Option<&Path>,
        prose_jsonls: &[&Path],
    ) -> Result<Self, WorkspaceError> {
        let cache_path = default_declarative_index_cache_path();
        Self::load_from_paths_with_cache(commonsense_tsv, prose_jsonls, cache_path.as_deref())
    }

    /// Loads [`DeclarativeMemoryIndex`] using an explicit CBOR cache file validated by version
    /// and source file stamps `(canonical_path, len, mtime_secs, mtime_nanos)`.
    pub fn load_from_paths_with_cache(
        commonsense_tsv: Option<&Path>,
        prose_jsonls: &[&Path],
        cache_path: Option<&Path>,
    ) -> Result<Self, WorkspaceError> {
        let mut expected_stamps = Vec::new();
        if let Some(p) = commonsense_tsv {
            if p.is_file() {
                if let Some(st) = source_file_stamp(p) {
                    expected_stamps.push(st);
                }
            }
        }
        for &p in prose_jsonls {
            if p.is_file() {
                if let Some(st) = source_file_stamp(p) {
                    expected_stamps.push(st);
                }
            }
        }

        if let Some(cp) = cache_path {
            if cp.is_file() {
                if let Ok(file) = File::open(cp) {
                    let reader = BufReader::with_capacity(1024 * 1024, file);
                    if let Ok(env) =
                        ciborium::from_reader::<DeclarativeIndexCacheEnvelope, _>(reader)
                    {
                        if env.version == DECLARATIVE_INDEX_CACHE_VERSION
                            && env.stamps == expected_stamps
                        {
                            return Ok(env.index);
                        }
                    }
                }
            }
        }

        let idx = Self::load_from_paths(commonsense_tsv, prose_jsonls)?;
        if !idx.is_empty() {
            if let Some(cp) = cache_path {
                if let Some(parent) = cp.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let tmp_path = cp.with_extension(format!("cbor.tmp.{}", std::process::id()));
                let env = DeclarativeIndexCacheEnvelope {
                    version: DECLARATIVE_INDEX_CACHE_VERSION,
                    stamps: expected_stamps,
                    index: idx,
                };
                let write_ok = File::create(&tmp_path).ok().and_then(|file| {
                    let mut writer = BufWriter::with_capacity(1024 * 1024, file);
                    ciborium::into_writer(&env, &mut writer).ok()?;
                    writer.flush().ok()
                });
                if write_ok.is_some() {
                    if fs::rename(&tmp_path, cp).is_err() {
                        let _ = fs::remove_file(&tmp_path);
                    }
                } else {
                    let _ = fs::remove_file(&tmp_path);
                }
                return Ok(env.index);
            }
        }
        Ok(idx)
    }

    pub fn is_empty(&self) -> bool {
        self.cn_edges_by_phrase.is_empty() && self.wiki_sent_len.is_empty()
    }

    pub fn commonsense_edge_count(&self) -> usize {
        self.cn_props.len()
    }

    pub fn prose_sentence_count(&self) -> usize {
        self.wiki_sent_len.len()
    }

    fn load_commonsense_tsv(&mut self, path: &Path) -> Result<(), WorkspaceError> {
        let file = File::open(path)
            .map_err(|e| WorkspaceError::Store(format!("open commonsense cache: {e}")))?;
        let reader = BufReader::with_capacity(256 * 1024, file);
        let mut raw_start_postings: HashMap<String, Vec<(u32, f32)>> = HashMap::new();
        let mut raw_end_postings: HashMap<String, Vec<(u32, f32)>> = HashMap::new();

        for line in reader.lines().map_while(Result::ok) {
            let mut cols = line.split('\t');
            let Some(code_s) = cols.next() else { continue };
            let Some(start) = cols.next() else { continue };
            let Some(end) = cols.next() else { continue };
            let Some(w_s) = cols.next() else { continue };
            let Ok(code) = code_s.parse::<u8>() else { continue };
            let Some(rel) = code_to_rel(code) else { continue };
            let weight = w_s.parse::<f32>().unwrap_or(1.0).clamp(0.5, 20.0);

            let s_low = start.to_ascii_lowercase();
            let e_low = end.to_ascii_lowercase();
            let prop_id = self.cn_props.len() as u32;
            self.cn_props.push(CsProposition { rel, weight });

            self.cn_edges_by_phrase
                .entry(s_low.clone())
                .or_default()
                .push((rel, e_low.clone(), weight));
            self.cn_edges_by_phrase
                .entry(e_low.clone())
                .or_default()
                .push((rel, s_low.clone(), weight));

            if !rel.is_antonym_like()
                && !matches!(
                    rel,
                    CommonsenseRel::RelatedTo | CommonsenseRel::Synonym | CommonsenseRel::SimilarTo
                )
            {
                let mut s_toks = normalize_content_tokens(&s_low);
                s_toks.sort();
                s_toks.dedup();
                for t in s_toks {
                    raw_start_postings.entry(t).or_default().push((prop_id, weight));
                }
                let mut e_toks = normalize_content_tokens(&e_low);
                e_toks.sort();
                e_toks.dedup();
                for t in e_toks {
                    raw_end_postings.entry(t).or_default().push((prop_id, weight));
                }
            }
        }

        for (tok, mut list) in raw_start_postings {
            if list.len() > 1500 {
                list.sort_by(|a, b| b.1.total_cmp(&a.1));
                list.truncate(1500);
            }
            self.cn_start_postings
                .insert(tok, list.into_iter().map(|(id, _)| id).collect());
        }
        for (tok, mut list) in raw_end_postings {
            if list.len() > 1500 {
                list.sort_by(|a, b| b.1.total_cmp(&a.1));
                list.truncate(1500);
            }
            self.cn_end_postings
                .insert(tok, list.into_iter().map(|(id, _)| id).collect());
        }
        Ok(())
    }

    fn load_permissive_prose_jsonl_into(
        &self,
        path: &Path,
        vocab: &mut HashMap<String, u32>,
        postings: &mut Vec<Vec<u32>>,
        sent_len: &mut Vec<u16>,
        total_len: &mut u64,
    ) -> Result<(), WorkspaceError> {
        let file = File::open(path)
            .map_err(|e| WorkspaceError::Store(format!("open permissive prose: {e}")))?;
        let reader = BufReader::with_capacity(256 * 1024, file);

        for (art_idx, line) in reader.lines().map_while(Result::ok).enumerate() {
            if art_idx.is_multiple_of(10) {
                continue;
            }
            if sent_len.len() >= 450_000 {
                break;
            }
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
                continue;
            };
            let title = val.get("title").and_then(|v| v.as_str()).unwrap_or("");
            let combined_pr;
            let text = if let Some(t) = val.get("text").and_then(|v| v.as_str()) {
                t
            } else if let Some(c) = val.get("content").and_then(|v| v.as_str()) {
                c
            } else if let Some(b) = val.get("body").and_then(|v| v.as_str()) {
                b
            } else if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
                if let Some(r) = val.get("response").and_then(|v| v.as_str()) {
                    combined_pr = format!("{p} {r}");
                    combined_pr.as_str()
                } else {
                    p
                }
            } else {
                continue;
            };
            let mut title_toks = normalize_content_tokens(title);
            title_toks.truncate(4);

            let mut art_sents = 0usize;
            for raw in text.split(['.', '!', '?', '\n']) {
                let s = raw.trim();
                if s.len() < 20 || s.len() > 280 {
                    continue;
                }
                let mut toks = normalize_content_tokens(s);
                if toks.len() < 4 || toks.len() > 42 {
                    continue;
                }
                if art_sents < 2 && !title_toks.is_empty() {
                    toks.extend(title_toks.iter().cloned());
                }
                art_sents += 1;
                toks.sort();
                toks.dedup();
                if toks.len() < 4 {
                    continue;
                }

                let doc_id = sent_len.len() as u32;
                let dlen = toks.len().min(u16::MAX as usize) as u16;
                sent_len.push(dlen);
                *total_len += dlen as u64;

                for t in toks {
                    let tid = if let Some(&id) = vocab.get(&t) {
                        id
                    } else {
                        let id = postings.len() as u32;
                        vocab.insert(t, id);
                        postings.push(Vec::new());
                        id
                    };
                    postings[tid as usize].push(doc_id);
                }

                if sent_len.len() >= 450_000 {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Computes read-only permissive prose (`art_idx % 10 != 0`) co-evidence BM25 support between
    /// `prompt_text` and `choice_text`: only credits sentences containing BOTH prompt and choice
    /// content tokens, weighted by rare-term IDF and normalized against choice length bias.
    pub fn score_prose_coevidence(&self, prompt_text: &str, choice_text: &str) -> f32 {
        if self.wiki_sent_len.is_empty() {
            return 0.0;
        }
        let mut p_terms: Vec<(u32, f32)> = Vec::new();
        let mut p_seen = HashSet::new();
        for tok in normalize_content_tokens(prompt_text) {
            if let Some(&tid) = self.wiki_vocab.get(&tok) {
                let idf = self.wiki_idf[tid as usize];
                if idf > 0.0 && p_seen.insert(tid) {
                    p_terms.push((tid, idf));
                }
            }
        }
        p_terms.sort_by(|a, b| b.1.total_cmp(&a.1));
        p_terms.truncate(14);

        let mut c_terms: Vec<(u32, f32)> = Vec::new();
        let mut c_seen = HashSet::new();
        for tok in normalize_content_tokens(choice_text) {
            if let Some(&tid) = self.wiki_vocab.get(&tok) {
                let idf = self.wiki_idf[tid as usize];
                if idf > 0.0 && c_seen.insert(tid) {
                    c_terms.push((tid, idf));
                }
            }
        }
        c_terms.sort_by(|a, b| b.1.total_cmp(&a.1));
        c_terms.truncate(8);

        if p_terms.is_empty() || c_terms.is_empty() {
            return 0.0;
        }

        let mut p_mass: HashMap<u32, f32> = HashMap::with_capacity(512);
        for &(tid, idf) in &p_terms {
            for &doc in &self.wiki_postings[tid as usize] {
                *p_mass.entry(doc).or_insert(0.0) += idf;
            }
        }
        if p_mass.is_empty() {
            return 0.0;
        }

        let mut c_mass: HashMap<u32, f32> = HashMap::with_capacity(128);
        for &(tid, idf) in &c_terms {
            for &doc in &self.wiki_postings[tid as usize] {
                if p_mass.contains_key(&doc) {
                    *c_mass.entry(doc).or_insert(0.0) += idf;
                }
            }
        }
        if c_mass.is_empty() {
            return 0.0;
        }

        let avg_len = self.wiki_avg_len.max(1.0);
        let mut top3 = [0.0_f32; 3];
        for (doc, cm) in c_mass {
            let Some(&pm) = p_mass.get(&doc) else {
                continue;
            };
            let dlen = self.wiki_sent_len[doc as usize] as f32;
            let bm25_len = 2.2 / (1.2 * (0.5 + 0.5 * (dlen / avg_len)) + 1.0);
            let s = (pm * cm).sqrt() * bm25_len;
            if s > top3[0] {
                top3[2] = top3[1];
                top3[1] = top3[0];
                top3[0] = s;
            } else if s > top3[1] {
                top3[2] = top3[1];
                top3[1] = s;
            } else if s > top3[2] {
                top3[2] = s;
            }
        }
        let denom = (c_terms.len() as f32).sqrt().max(1.0);
        (top3[0] + 0.65 * top3[1] + 0.40 * top3[2]) / denom
    }

    /// Computes full multi-word permissive commonsense support (direct 1-hop, 2-hop hub-damped bridge,
    /// and partial-phrase proposition BM25 overlap) between `prompt_text` and `choice_text`.
    pub fn score_commonsense_support(
        &self,
        prompt_text: &str,
        prompt_lower: &str,
        choice_text: &str,
    ) -> f32 {
        if self.cn_edges_by_phrase.is_empty() {
            return 0.0;
        }
        let p_phrases = extract_candidate_phrases(prompt_text);
        let c_phrases = extract_candidate_phrases(choice_text);
        if p_phrases.is_empty() || c_phrases.is_empty() {
            return 0.0;
        }
        let c_set: HashSet<&str> = c_phrases.iter().map(String::as_str).collect();
        let mut p_neighbors: HashMap<&str, (f32, u8)> = HashMap::new();
        let mut direct_score = 0.0_f32;
        let mut direct_prompt_hits = 0usize;

        for p in &p_phrases {
            let Some(edges) = self.cn_edges_by_phrase.get(p) else {
                continue;
            };
            let deg_damp = 1.0 / (2.0 + edges.len() as f32).ln();
            let multi_boost = if p.contains(' ') { 1.35 } else { 1.0 };
            let mut matched_direct_for_p = false;
            let mut seen_mid_for_p: HashSet<&str> = HashSet::new();
            for (rel, target, w) in edges {
                let pol = if rel.is_antonym_like() { -1.0 } else { 1.0 };
                let aff = cs_relation_affinity(prompt_lower, *rel);
                let edge_s = w.ln_1p() * pol * deg_damp * aff * multi_boost;
                if c_set.contains(target.as_str()) {
                    direct_score += edge_s * 1.8;
                    if pol > 0.0 {
                        matched_direct_for_p = true;
                    }
                } else if pol > 0.0 {
                    // Damped multi-cue accumulation across distinct prompt phrases
                    let entry = p_neighbors.entry(target.as_str()).or_insert((0.0, 0));
                    entry.0 = (entry.0 + edge_s).min(3.0);
                    if seen_mid_for_p.insert(target.as_str()) {
                        entry.1 = entry.1.saturating_add(1);
                    }
                }
            }
            if matched_direct_for_p {
                direct_prompt_hits += 1;
            }
        }
        if direct_prompt_hits > 1 {
            direct_score *= 1.0 + 0.45 * ((direct_prompt_hits - 1) as f32);
        }

        let mut bridge_score = 0.0_f32;
        for c in &c_phrases {
            let Some(edges) = self.cn_edges_by_phrase.get(c) else {
                continue;
            };
            let deg_damp = 1.0 / (2.0 + edges.len() as f32).ln();
            let multi_boost = if c.contains(' ') { 1.35 } else { 1.0 };
            for (rel, target, w) in edges {
                if rel.is_antonym_like() {
                    continue;
                }
                if let Some(&(pw, p_hits)) = p_neighbors.get(target.as_str()) {
                    let mid_deg = self
                        .cn_edges_by_phrase
                        .get(target)
                        .map(|v| v.len())
                        .unwrap_or(1);
                    let mid_damp = 1.0 / (2.0 + mid_deg as f32).ln();
                    let aff = cs_relation_affinity(prompt_lower, *rel);
                    let cw = w.ln_1p() * deg_damp * aff * multi_boost;
                    let multi_cue = 1.0 + 0.35 * (p_hits.saturating_sub(1) as f32);
                    bridge_score += (pw * cw).sqrt() * mid_damp * multi_cue * 0.90;
                }
            }
        }

        // Cross-side partial-phrase overlap over multi-word ConceptNet commonsense propositions:
        // prompt must match `start` while choice matches `end` (or vice versa), preventing same-side noise.
        let p_toks: HashSet<String> = normalize_content_tokens(prompt_text).into_iter().collect();
        let c_toks: HashSet<String> = normalize_content_tokens(choice_text).into_iter().collect();
        let mut p_start: HashMap<u32, u8> = HashMap::new();
        let mut p_end: HashMap<u32, u8> = HashMap::new();
        for t in &p_toks {
            if let Some(list) = self.cn_start_postings.get(t) {
                for &pid in list {
                    let cnt = p_start.entry(pid).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                }
            }
            if let Some(list) = self.cn_end_postings.get(t) {
                for &pid in list {
                    let cnt = p_end.entry(pid).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                }
            }
        }
        let mut prop_best = [0.0_f32; 3];
        if !p_start.is_empty() || !p_end.is_empty() {
            let mut cross_hits: HashMap<u32, (u8, u8)> = HashMap::new();
            for t in &c_toks {
                if let Some(list) = self.cn_end_postings.get(t) {
                    for &pid in list {
                        if let Some(&pc) = p_start.get(&pid) {
                            let e = cross_hits.entry(pid).or_insert((pc, 0));
                            e.0 = e.0.max(pc);
                            e.1 = e.1.saturating_add(1);
                        }
                    }
                }
                if let Some(list) = self.cn_start_postings.get(t) {
                    for &pid in list {
                        if let Some(&pc) = p_end.get(&pid) {
                            let e = cross_hits.entry(pid).or_insert((pc, 0));
                            e.0 = e.0.max(pc);
                            e.1 = e.1.saturating_add(1);
                        }
                    }
                }
            }
            for (pid, (pc, cc)) in cross_hits {
                let prop = &self.cn_props[pid as usize];
                let aff = cs_relation_affinity(prompt_lower, prop.rel);
                let s = ((pc as f32) * (cc as f32)).sqrt() * prop.weight.ln_1p() * aff * 0.35;
                if s > prop_best[0] {
                    prop_best[2] = prop_best[1];
                    prop_best[1] = prop_best[0];
                    prop_best[0] = s;
                } else if s > prop_best[1] {
                    prop_best[2] = prop_best[1];
                    prop_best[1] = s;
                } else if s > prop_best[2] {
                    prop_best[2] = s;
                }
            }
        }
        let prop_score = prop_best[0] + 0.55 * prop_best[1] + 0.30 * prop_best[2];

        let denom = (c_phrases.len() as f32).sqrt().max(1.0);
        (direct_score + bridge_score + prop_score) / denom
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declarative_index_enforces_prose_holdout_and_scores_coevidence_and_commonsense() {
        let tmp = std::env::temp_dir().join(format!("neuroaxis_decl_idx_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        let prose_p = tmp.join("prose.jsonl");
        let cs_p = tmp.join("cs.tsv");

        // Article 0 MUST be held out (art_idx % 10 == 0); Articles 1-2 are indexed.
        let prose_content = concat!(
            "{\"title\":\"SecretHoldout\",\"text\":\"SecretHoldout contains forbidden zebra_quantum tokens for holdout verification.\"}\n",
            "{\"title\":\"Photosynthesis\",\"content\":\"Photosynthesis is the process where plants capture sunlight energy to sustain ecosystems and food webs.\"}\n",
            "{\"title\":\"Meiosis\",\"body\":\"Meiosis is cell division producing haploid germ cells inside ovary cells and testes.\"}\n",
        );
        fs::write(&prose_p, prose_content).expect("write prose");

        let cs_content = "1\trevolving door\tbank\t3.50\n1\tmagazine\tbookstore\t4.00\n2\tbreathing mask\tmold spores\t2.50\n";
        fs::write(&cs_p, cs_content).expect("write cs");

        let idx = DeclarativeMemoryIndex::load_from_paths(Some(&cs_p), &[prose_p.as_path()])
            .expect("load index");
        assert_eq!(idx.prose_sentence_count(), 2);
        assert_eq!(
            idx.score_prose_coevidence("SecretHoldout", "zebra_quantum"),
            0.0
        );
        let s_good = idx.score_prose_coevidence(
            "Why is photosynthesis the foundation of food webs?",
            "Sunlight is the source of energy for ecosystems",
        );
        let s_bad = idx.score_prose_coevidence(
            "Why is photosynthesis the foundation of food webs?",
            "Concrete bricks are heavy building materials",
        );
        assert!(s_good > s_bad && s_good > 0.0, "good={s_good} bad={s_bad}");

        let cs_good = idx.score_commonsense_support(
            "A revolving door serves as a security measure at a what?",
            "a revolving door serves as a security measure at a what?",
            "bank",
        );
        let cs_bad = idx.score_commonsense_support(
            "A revolving door serves as a security measure at a what?",
            "a revolving door serves as a security measure at a what?",
            "mortuary",
        );
        assert!(cs_good > cs_bad && cs_good > 0.0, "good={cs_good} bad={cs_bad}");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn m_speedup_declarative_index_cbor_cache_roundtrip_and_invalidation() {
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_decl_cache_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir tmp");
        let prose_p = tmp.join("prose.jsonl");
        let cs_p = tmp.join("cs.tsv");
        let cache_p = tmp.join("declarative_index_v1.cbor");

        let prose_content = concat!(
            "{\"title\":\"Holdout\",\"text\":\"Holdout holds hidden zebra_token values never indexed.\"}\n",
            "{\"title\":\"Water\",\"content\":\"Water molecules evaporate into vapor when heated by sunlight energy over warm oceans.\"}\n",
        );
        fs::write(&prose_p, prose_content).expect("write prose");
        fs::write(&cs_p, "1\trevolving door\tbank\t3.50\n").expect("write cs");

        // 1. Miss -> builds & writes cache
        let fresh = DeclarativeMemoryIndex::load_from_paths(Some(&cs_p), &[prose_p.as_path()])
            .expect("fresh load");
        let first = DeclarativeMemoryIndex::load_from_paths_with_cache(
            Some(&cs_p),
            &[prose_p.as_path()],
            Some(&cache_p),
        )
        .expect("miss load");
        assert!(cache_p.is_file(), "cache file should be created");

        // 2. Hit -> bit-for-bit scoring parity
        let cached = DeclarativeMemoryIndex::load_from_paths_with_cache(
            Some(&cs_p),
            &[prose_p.as_path()],
            Some(&cache_p),
        )
        .expect("hit load");
        assert_eq!(fresh.commonsense_edge_count(), first.commonsense_edge_count());
        assert_eq!(fresh.commonsense_edge_count(), cached.commonsense_edge_count());
        assert_eq!(fresh.prose_sentence_count(), cached.prose_sentence_count());
        assert_eq!(
            fresh.score_prose_coevidence("evaporate vapor", "sunlight energy oceans").to_bits(),
            cached.score_prose_coevidence("evaporate vapor", "sunlight energy oceans").to_bits()
        );
        assert_eq!(
            fresh.score_commonsense_support("revolving door", "revolving door", "bank").to_bits(),
            cached.score_commonsense_support("revolving door", "revolving door", "bank").to_bits()
        );

        // 3. Source change -> invalidates cache and reloads updated content
        fs::write(
            &cs_p,
            "1\trevolving door\tbank\t3.50\n1\tmagazine\tbookstore\t4.00\n",
        )
        .expect("rewrite cs");
        let updated = DeclarativeMemoryIndex::load_from_paths_with_cache(
            Some(&cs_p),
            &[prose_p.as_path()],
            Some(&cache_p),
        )
        .expect("stale rebuild");
        assert_eq!(updated.commonsense_edge_count(), 2);

        let _ = fs::remove_dir_all(&tmp);
    }
}
