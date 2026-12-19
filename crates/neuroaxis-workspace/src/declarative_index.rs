//! Milestone 53a: Leak-Free Long-Term Declarative Semantic Memory Index (`DeclarativeMemoryIndex`).
//!
//! Pure non-LLM content-addressable associative retrieval over `neuroaxis`'s two offline general
//! world-knowledge corpora (strictly 0% eval-benchmark leakage):
//! 1. **ConceptNet 5.7.0 English Commonsense Assertions** (`conceptnet_commonsense_en.tsv`,
//!    preserving full multi-word phrases like `"revolving door"`, `"complete job"`, `"keep dry"`
//!    that single-synset WordNet hydration drops).
//! 2. **SimpleWiki EN (`art_idx % 10 != 0`) Encyclopedic Sentences** (`simplewiki_en.jsonl`,
//!    strictly holding out `art_idx % 10 == 0` to match M41/M50 hygiene).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use neuroaxis_core::singularize_en_lemma;
use neuroaxis_ingest::{ConceptNetRel, stream_conceptnet_edges};
use neuroaxis_memory::is_non_inducible_function_word;

use crate::model::WorkspaceError;

/// Compact numeric code for ConceptNet relations stored in `conceptnet_commonsense_en.tsv`.
fn rel_to_code(rel: ConceptNetRel) -> Option<u8> {
    match rel {
        ConceptNetRel::AtLocation => Some(1),
        ConceptNetRel::UsedFor => Some(2),
        ConceptNetRel::Causes => Some(3),
        ConceptNetRel::CausesDesire => Some(4),
        ConceptNetRel::CapableOf => Some(5),
        ConceptNetRel::HasPrerequisite => Some(6),
        ConceptNetRel::HasSubevent => Some(7),
        ConceptNetRel::MotivatedByGoal => Some(8),
        ConceptNetRel::HasProperty => Some(9),
        ConceptNetRel::PartOf => Some(10),
        ConceptNetRel::HasA => Some(11),
        ConceptNetRel::ReceivesAction => Some(12),
        ConceptNetRel::MadeOf => Some(13),
        ConceptNetRel::IsA => Some(14),
        ConceptNetRel::MannerOf => Some(15),
        ConceptNetRel::Antonym => Some(16),
        ConceptNetRel::DistinctFrom => Some(17),
        ConceptNetRel::Synonym => Some(18),
        ConceptNetRel::SimilarTo => Some(19),
        ConceptNetRel::RelatedTo => Some(20),
        _ => None,
    }
}

fn code_to_rel(code: u8) -> Option<ConceptNetRel> {
    match code {
        1 => Some(ConceptNetRel::AtLocation),
        2 => Some(ConceptNetRel::UsedFor),
        3 => Some(ConceptNetRel::Causes),
        4 => Some(ConceptNetRel::CausesDesire),
        5 => Some(ConceptNetRel::CapableOf),
        6 => Some(ConceptNetRel::HasPrerequisite),
        7 => Some(ConceptNetRel::HasSubevent),
        8 => Some(ConceptNetRel::MotivatedByGoal),
        9 => Some(ConceptNetRel::HasProperty),
        10 => Some(ConceptNetRel::PartOf),
        11 => Some(ConceptNetRel::HasA),
        12 => Some(ConceptNetRel::ReceivesAction),
        13 => Some(ConceptNetRel::MadeOf),
        14 => Some(ConceptNetRel::IsA),
        15 => Some(ConceptNetRel::MannerOf),
        16 => Some(ConceptNetRel::Antonym),
        17 => Some(ConceptNetRel::DistinctFrom),
        18 => Some(ConceptNetRel::Synonym),
        19 => Some(ConceptNetRel::SimilarTo),
        20 => Some(ConceptNetRel::RelatedTo),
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

fn cn_relation_affinity(prompt_lower: &str, rel: ConceptNetRel) -> f32 {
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
        ConceptNetRel::AtLocation if is_where => 1.8,
        ConceptNetRel::PartOf | ConceptNetRel::HasA if is_where || is_part => 1.5,
        ConceptNetRel::MadeOf | ConceptNetRel::HasProperty if is_part => 1.6,
        ConceptNetRel::Causes
        | ConceptNetRel::CausesDesire
        | ConceptNetRel::MotivatedByGoal
        | ConceptNetRel::HasPrerequisite
        | ConceptNetRel::HasSubevent
            if is_why =>
        {
            1.7
        }
        ConceptNetRel::UsedFor | ConceptNetRel::CapableOf | ConceptNetRel::ReceivesAction
            if is_used =>
        {
            1.7
        }
        ConceptNetRel::IsA | ConceptNetRel::MannerOf if is_kind => 1.6,
        ConceptNetRel::RelatedTo => 0.70,
        _ => 1.0,
    }
}

/// Ensures the compact English ConceptNet 5.7.0 commonsense cache TSV exists at `cache_tsv_path`,
/// streaming `cn_gz_path` once when missing. Returns `Ok(true)` if the TSV is ready on disk.
pub fn ensure_conceptnet_commonsense_cache(
    cn_gz_path: &Path,
    cache_tsv_path: &Path,
) -> Result<bool, WorkspaceError> {
    if cache_tsv_path.is_file() {
        return Ok(true);
    }
    if !cn_gz_path.is_file() {
        return Ok(false);
    }
    if let Some(parent) = cache_tsv_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| WorkspaceError::Store(format!("create cache dir: {e}")))?;
    }
    let tmp_path = cache_tsv_path.with_extension("tsv.tmp");
    let out_file = File::create(&tmp_path)
        .map_err(|e| WorkspaceError::Store(format!("create conceptnet cache: {e}")))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, out_file);

    let mut write_err: Option<std::io::Error> = None;
    let _ = stream_conceptnet_edges(cn_gz_path, 1.0, &["en"], |edge| {
        if write_err.is_some() {
            return;
        }
        if edge.start.lang != "en" || edge.end.lang != "en" {
            return;
        }
        let Some(code) = rel_to_code(edge.rel) else {
            return;
        };
        // High-volume lexical/generic edges require weight >= 2.0 to keep cache compact & sharp.
        if matches!(
            edge.rel,
            ConceptNetRel::Synonym | ConceptNetRel::SimilarTo | ConceptNetRel::RelatedTo
        ) && edge.weight < 2.0
        {
            return;
        }
        let s = edge.start.lemma.replace(['_', '\t', '\n', '\r'], " ");
        let e = edge.end.lemma.replace(['_', '\t', '\n', '\r'], " ");
        let s = s.trim();
        let e = e.trim();
        if s.len() < 2 || e.len() < 2 || s.eq_ignore_ascii_case(e) {
            return;
        }
        if let Err(err) = writeln!(writer, "{code}\t{s}\t{e}\t{:.2}", edge.weight) {
            write_err = Some(err);
        }
    })
    .map_err(|e| WorkspaceError::Store(format!("stream conceptnet: {e}")))?;

    if let Some(err) = write_err {
        let _ = fs::remove_file(&tmp_path);
        return Err(WorkspaceError::Store(format!(
            "write conceptnet cache: {err}"
        )));
    }
    writer
        .flush()
        .map_err(|e| WorkspaceError::Store(format!("flush conceptnet cache: {e}")))?;
    drop(writer);
    fs::rename(&tmp_path, cache_tsv_path)
        .map_err(|e| WorkspaceError::Store(format!("rename conceptnet cache: {e}")))?;
    Ok(true)
}

#[derive(Debug, Clone)]
struct CnProposition {
    rel: ConceptNetRel,
    weight: f32,
}

/// Read-only, leak-free long-term declarative memory index combining full multi-word ConceptNet 5.7
/// assertions and SimpleWiki (`art_idx % 10 != 0`) encyclopedic sentences.
#[derive(Debug, Default)]
pub struct DeclarativeMemoryIndex {
    // ConceptNet multi-word graph & cross-side proposition postings
    cn_edges_by_phrase: HashMap<String, Vec<(ConceptNetRel, String, f32)>>,
    cn_props: Vec<CnProposition>,
    cn_start_postings: HashMap<String, Vec<u32>>,
    cn_end_postings: HashMap<String, Vec<u32>>,
    // SimpleWiki (art_idx % 10 != 0) BM25 sentence inverted index
    wiki_vocab: HashMap<String, u32>,
    wiki_idf: Vec<f32>,
    wiki_postings: Vec<Vec<u32>>,
    wiki_sent_len: Vec<u16>,
    wiki_avg_len: f32,
}

impl DeclarativeMemoryIndex {
    /// Builds the declarative index from optional ConceptNet cache TSV and SimpleWiki JSONL.
    /// Strictly skips `art_idx % 10 == 0` in SimpleWiki for leak-free eval hygiene.
    pub fn load_from_paths(
        cn_cache_tsv: Option<&Path>,
        simplewiki_jsonl: Option<&Path>,
    ) -> Result<Self, WorkspaceError> {
        let mut idx = Self::default();
        if let Some(p) = cn_cache_tsv {
            if p.is_file() {
                idx.load_conceptnet_tsv(p)?;
            }
        }
        if let Some(p) = simplewiki_jsonl {
            if p.is_file() {
                idx.load_simplewiki_jsonl(p)?;
            }
        }
        Ok(idx)
    }

    pub fn is_empty(&self) -> bool {
        self.cn_edges_by_phrase.is_empty() && self.wiki_sent_len.is_empty()
    }

    pub fn conceptnet_edge_count(&self) -> usize {
        self.cn_props.len()
    }

    pub fn wiki_sentence_count(&self) -> usize {
        self.wiki_sent_len.len()
    }

    fn load_conceptnet_tsv(&mut self, path: &Path) -> Result<(), WorkspaceError> {
        let file = File::open(path)
            .map_err(|e| WorkspaceError::Store(format!("open conceptnet cache: {e}")))?;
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
            self.cn_props.push(CnProposition { rel, weight });

            // Store both directions in phrase adjacency for fast 1-hop & 2-hop lookup
            self.cn_edges_by_phrase
                .entry(s_low.clone())
                .or_default()
                .push((rel, e_low.clone(), weight));
            self.cn_edges_by_phrase
                .entry(e_low.clone())
                .or_default()
                .push((rel, s_low.clone(), weight));

            // Index multi-word & commonsense propositions separately by start vs end side
            // so partial-phrase matching requires cross-side alignment (never same-side noise).
            if !rel.is_antonym_like()
                && !matches!(
                    rel,
                    ConceptNetRel::RelatedTo | ConceptNetRel::Synonym | ConceptNetRel::SimilarTo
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

        // Cap per-token proposition postings to top 1,500 highest-weight assertions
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

    fn load_simplewiki_jsonl(&mut self, path: &Path) -> Result<(), WorkspaceError> {
        let file = File::open(path)
            .map_err(|e| WorkspaceError::Store(format!("open simplewiki: {e}")))?;
        let reader = BufReader::with_capacity(256 * 1024, file);
        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(90_000);
        let mut postings: Vec<Vec<u32>> = Vec::with_capacity(90_000);
        let mut sent_len: Vec<u16> = Vec::with_capacity(320_000);
        let mut total_len: u64 = 0;

        for (art_idx, line) in reader.lines().map_while(Result::ok).enumerate() {
            // Strictly hold out art_idx % 10 == 0 (matching M41/M50 SimpleWiki eval hygiene)
            if art_idx.is_multiple_of(10) {
                continue;
            }
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
                continue;
            };
            let title = val.get("title").and_then(|v| v.as_str()).unwrap_or("");
            let Some(text) = val.get("text").and_then(|v| v.as_str()) else {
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
                // Prepend compact article title tokens to lead sentences only (avoiding cross-sentence smearing).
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
                total_len += dlen as u64;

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
            if sent_len.len() >= 450_000 {
                break;
            }
        }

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

        self.wiki_vocab = vocab;
        self.wiki_idf = idf;
        self.wiki_postings = postings;
        self.wiki_sent_len = sent_len;
        self.wiki_avg_len = (total_len as f32) / n_docs;
        Ok(())
    }

    /// Computes read-only SimpleWiki (`art_idx % 10 != 0`) co-evidence BM25 support between
    /// `prompt_text` and `choice_text`: only credits sentences containing BOTH prompt and choice
    /// content tokens, weighted by rare-term IDF and normalized against choice length bias.
    pub fn score_wiki_coevidence(&self, prompt_text: &str, choice_text: &str) -> f32 {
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

    /// Computes full multi-word ConceptNet 5.7.0 support (direct 1-hop, 2-hop hub-damped bridge,
    /// and partial-phrase proposition BM25 overlap) between `prompt_text` and `choice_text`.
    pub fn score_conceptnet_support(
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
                let aff = cn_relation_affinity(prompt_lower, *rel);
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
                    let aff = cn_relation_affinity(prompt_lower, *rel);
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
                let aff = cn_relation_affinity(prompt_lower, prop.rel);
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
    fn declarative_index_enforces_wiki_holdout_and_scores_coevidence_and_conceptnet() {
        let tmp = std::env::temp_dir().join(format!("neuroaxis_decl_idx_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        let wiki_p = tmp.join("wiki.jsonl");
        let cn_p = tmp.join("cn.tsv");

        // Article 0 MUST be held out (art_idx % 10 == 0); Article 1 is indexed.
        let wiki_content = concat!(
            "{\"title\":\"SecretHoldout\",\"text\":\"SecretHoldout contains forbidden zebra_quantum tokens for holdout verification.\"}\n",
            "{\"title\":\"Photosynthesis\",\"text\":\"Photosynthesis is the process where plants capture sunlight energy to sustain ecosystems and food webs.\"}\n",
            "{\"title\":\"Meiosis\",\"text\":\"Meiosis is cell division producing haploid germ cells inside ovary cells and testes.\"}\n",
        );
        fs::write(&wiki_p, wiki_content).expect("write wiki");

        // ConceptNet TSV: code 1 = AtLocation, code 2 = UsedFor, code 16 = Antonym
        let cn_content = "1\trevolving door\tbank\t3.50\n1\tmagazine\tbookstore\t4.00\n2\tbreathing mask\tmold spores\t2.50\n";
        fs::write(&cn_p, cn_content).expect("write cn");

        let idx = DeclarativeMemoryIndex::load_from_paths(Some(&cn_p), Some(&wiki_p))
            .expect("load index");
        assert_eq!(idx.wiki_sentence_count(), 2);
        // Article 0 (art_idx % 10 == 0) must NOT be indexed
        assert_eq!(
            idx.score_wiki_coevidence("SecretHoldout", "zebra_quantum"),
            0.0
        );
        // Article 1 & 2 co-evidence should beat unrelated distractors
        let s_good = idx.score_wiki_coevidence(
            "Why is photosynthesis the foundation of food webs?",
            "Sunlight is the source of energy for ecosystems",
        );
        let s_bad = idx.score_wiki_coevidence(
            "Why is photosynthesis the foundation of food webs?",
            "Concrete bricks are heavy building materials",
        );
        assert!(s_good > s_bad && s_good > 0.0, "good={s_good} bad={s_bad}");

        // Multi-word ConceptNet assertion matching
        let cn_good = idx.score_conceptnet_support(
            "A revolving door serves as a security measure at a what?",
            "a revolving door serves as a security measure at a what?",
            "bank",
        );
        let cn_bad = idx.score_conceptnet_support(
            "A revolving door serves as a security measure at a what?",
            "a revolving door serves as a security measure at a what?",
            "mortuary",
        );
        assert!(cn_good > cn_bad && cn_good > 0.0, "good={cn_good} bad={cn_bad}");

        let _ = fs::remove_dir_all(&tmp);
    }
}
