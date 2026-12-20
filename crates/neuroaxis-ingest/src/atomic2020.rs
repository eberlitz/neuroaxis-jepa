//! Streaming ATOMIC2020 (`R-180`, CC BY 4.0) train-split reader and strict
//! `data/eval/{piqa,csqa,arc}` lexical n-gram deduplication index (`M71`).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::IngestError;

/// A single ATOMIC2020 `(head, relation, tail)` triple from `train.tsv`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Atomic2020Edge {
    pub head: String,
    pub relation: String,
    pub tail: String,
}

/// Streaming & deduplication statistics for an ATOMIC2020 pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Atomic2020StreamStats {
    pub rows_seen: usize,
    pub rows_emitted: usize,
    pub skipped_none: usize,
    pub skipped_empty: usize,
    pub skipped_eval_overlap: usize,
    pub piqa_overlaps: usize,
    pub csqa_overlaps: usize,
    pub arc_overlaps: usize,
}

/// Lexical n-gram & exact-string deduplication index built from held-out
/// `data/eval/{piqa,csqa,arc}` files so zero overlapping eval items enter
/// ATOMIC2020 ingestion or `PlausibilityScorer` training.
#[derive(Debug, Clone, Default)]
pub struct EvalLeakIndex {
    exact_texts: HashMap<String, &'static str>,
    ngrams: HashMap<String, &'static str>,
    eval_items_indexed: usize,
}

const DEDUP_NGRAM_LEN: usize = 5;

/// Normalize text for lexical overlap comparison: strip ATOMIC placeholders,
/// lowercase ASCII, keep alphanumeric tokens separated by single spaces.
pub fn normalize_for_dedup(raw: &str) -> String {
    let cleaned = clean_atomic_text(raw);
    let mut out = String::with_capacity(cleaned.len());
    let mut prev_space = true;
    for ch in cleaned.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

/// Clean ATOMIC2020 surface text by replacing `PersonX`/`PersonY`/`PersonZ`
/// placeholders with generic pronouns and collapsing `___` / extra spaces.
pub fn clean_atomic_text(raw: &str) -> String {
    let s = raw
        .replace("PersonX's", "someone's")
        .replace("PersonY's", "another person's")
        .replace("PersonZ's", "a third person's")
        .replace("PersonX", "someone")
        .replace("PersonY", "another person")
        .replace("PersonZ", "a third person")
        .replace("___", "something");
    let mut out = String::with_capacity(s.len());
    for word in s.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

impl EvalLeakIndex {
    /// Build an `EvalLeakIndex` from `eval_dir` (`piqa/`, `csqa/`, `arc/`).
    /// Missing benchmark files are skipped gracefully.
    pub fn from_eval_dir(eval_dir: &Path) -> Result<Self, IngestError> {
        let mut idx = Self::default();

        // 1. PIQA (`valid.jsonl`: goal, sol1, sol2)
        let piqa_path = eval_dir.join("piqa").join("valid.jsonl");
        if piqa_path.is_file() {
            idx.index_jsonl(&piqa_path, "piqa", |val| {
                let mut texts = Vec::with_capacity(3);
                for key in ["goal", "sol1", "sol2"] {
                    if let Some(s) = val.get(key).and_then(|v| v.as_str()) {
                        texts.push(s.to_string());
                    }
                }
                texts
            })?;
        }

        // 2. CSQA (`dev_rand_split.jsonl`: question.stem, question.choices[].text)
        let csqa_path = eval_dir.join("csqa").join("dev_rand_split.jsonl");
        if csqa_path.is_file() {
            idx.index_jsonl(&csqa_path, "csqa", |val| {
                let mut texts = Vec::new();
                if let Some(q) = val.get("question") {
                    if let Some(stem) = q.get("stem").and_then(|v| v.as_str()) {
                        texts.push(stem.to_string());
                    }
                    if let Some(choices) = q.get("choices").and_then(|v| v.as_array()) {
                        for c in choices {
                            if let Some(t) = c.get("text").and_then(|v| v.as_str()) {
                                texts.push(t.to_string());
                            }
                        }
                    }
                }
                texts
            })?;
        }

        // 3. ARC-Challenge + ARC-Easy (`arc_challenge_test.jsonl`, `arc_easy_test.jsonl`)
        for fname in ["arc_challenge_test.jsonl", "arc_easy_test.jsonl"] {
            let arc_path = eval_dir.join("arc").join(fname);
            if arc_path.is_file() {
                idx.index_jsonl(&arc_path, "arc", |val| {
                    let mut texts = Vec::new();
                    if let Some(q) = val.get("question").and_then(|v| v.as_str()) {
                        texts.push(q.to_string());
                    }
                    if let Some(choices) = val
                        .get("choices")
                        .and_then(|c| c.get("text"))
                        .and_then(|v| v.as_array())
                    {
                        for c in choices {
                            if let Some(t) = c.as_str() {
                                texts.push(t.to_string());
                            }
                        }
                    }
                    texts
                })?;
            }
        }

        Ok(idx)
    }

    fn index_jsonl<F>(&mut self, path: &Path, source: &'static str, extract: F) -> Result<(), IngestError>
    where
        F: Fn(&serde_json::Value) -> Vec<String>,
    {
        let file = File::open(path).map_err(|source| IngestError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let reader = BufReader::new(file);
        for line in reader.lines() {
            let line = line.map_err(|source| IngestError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                continue;
            };
            self.eval_items_indexed += 1;
            for text in extract(&val) {
                self.insert_text(&text, source);
            }
        }
        Ok(())
    }

    /// Insert a single evaluation text into the exact-match and 5-gram shingle tables.
    pub fn insert_text(&mut self, text: &str, source: &'static str) {
        let norm = normalize_for_dedup(text);
        if norm.is_empty() {
            return;
        }
        let toks: Vec<&str> = norm.split_whitespace().collect();
        if toks.len() >= 3 {
            self.exact_texts.entry(norm.clone()).or_insert(source);
        }
        if toks.len() >= DEDUP_NGRAM_LEN {
            for win in toks.windows(DEDUP_NGRAM_LEN) {
                let ng = win.join(" ");
                self.ngrams.entry(ng).or_insert(source);
            }
        }
    }

    pub fn eval_items_indexed(&self) -> usize {
        self.eval_items_indexed
    }

    pub fn ngram_count(&self) -> usize {
        self.ngrams.len()
    }

    /// Returns `Some("piqa" | "csqa" | "arc")` if `head`, `tail`, or `"{head} {tail}"`
    /// shares an exact normalized phrase (>= 3 tokens) or any 5-gram shingle with
    /// the indexed evaluation sets.
    pub fn check_overlap(&self, head: &str, tail: &str) -> Option<&'static str> {
        if self.exact_texts.is_empty() && self.ngrams.is_empty() {
            return None;
        }
        let combined = format!("{head} {tail}");
        for cand in [head, tail, combined.as_str()] {
            let norm = normalize_for_dedup(cand);
            if norm.is_empty() {
                continue;
            }
            let toks: Vec<&str> = norm.split_whitespace().collect();
            if toks.len() >= 3 {
                if let Some(&src) = self.exact_texts.get(&norm) {
                    return Some(src);
                }
            }
            if toks.len() >= DEDUP_NGRAM_LEN {
                for win in toks.windows(DEDUP_NGRAM_LEN) {
                    let ng = win.join(" ");
                    if let Some(&src) = self.ngrams.get(&ng) {
                        return Some(src);
                    }
                }
            }
        }
        None
    }
}

/// Stream ATOMIC2020 `train.tsv` edges, skipping `"none"`/empty tails and any row
/// overlapping `dedup` (`EvalLeakIndex`).
pub fn stream_atomic2020_edges<F>(
    path: &Path,
    dedup: Option<&EvalLeakIndex>,
    mut on_edge: F,
) -> Result<Atomic2020StreamStats, IngestError>
where
    F: FnMut(Atomic2020Edge),
{
    let file = File::open(path).map_err(|source| IngestError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let reader = BufReader::new(file);
    let mut stats = Atomic2020StreamStats::default();

    for (line_idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|source| IngestError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            continue;
        }
        let mut cols = trimmed.split('\t');
        let Some(head_raw) = cols.next() else {
            continue;
        };
        let Some(rel_raw) = cols.next() else {
            continue;
        };
        let Some(tail_raw) = cols.next() else {
            continue;
        };

        // Skip optional TSV header row.
        if line_idx == 0
            && head_raw.eq_ignore_ascii_case("head")
            && rel_raw.eq_ignore_ascii_case("relation")
        {
            continue;
        }

        stats.rows_seen += 1;
        let head = head_raw.trim();
        let rel = rel_raw.trim();
        let tail = tail_raw.trim();

        if head.is_empty() || rel.is_empty() || tail.is_empty() {
            stats.skipped_empty += 1;
            continue;
        }
        if tail.eq_ignore_ascii_case("none") || head.eq_ignore_ascii_case("none") {
            stats.skipped_none += 1;
            continue;
        }

        if let Some(idx) = dedup {
            if let Some(src) = idx.check_overlap(head, tail) {
                stats.skipped_eval_overlap += 1;
                match src {
                    "piqa" => stats.piqa_overlaps += 1,
                    "csqa" => stats.csqa_overlaps += 1,
                    "arc" => stats.arc_overlaps += 1,
                    _ => {}
                }
                continue;
            }
        }

        stats.rows_emitted += 1;
        on_edge(Atomic2020Edge {
            head: head.to_string(),
            relation: rel.to_string(),
            tail: tail.to_string(),
        });
    }

    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn m71_atomic2020_streams_tsv_and_filters_none_and_eval_overlaps() {
        let dir = std::env::temp_dir().join(format!("neuroaxis_m71_ingest_{}", std::process::id()));
        let piqa_dir = dir.join("eval").join("piqa");
        let csqa_dir = dir.join("eval").join("csqa");
        std::fs::create_dir_all(&piqa_dir).expect("mkdir piqa");
        std::fs::create_dir_all(&csqa_dir).expect("mkdir csqa");

        std::fs::write(
            piqa_dir.join("valid.jsonl"),
            r#"{"goal":"Remove soap scum from shower door.","sol1":"Rub hard with dryer sheets, then rinse.","sol2":"Rub hard with bed sheets."}"#,
        )
        .expect("write piqa");
        std::fs::write(
            csqa_dir.join("dev_rand_split.jsonl"),
            r#"{"question":{"stem":"Where would you find magazines along side many other printed works?","choices":[{"label":"A","text":"bookstore"}]}}"#,
        )
        .expect("write csqa");

        let dedup = EvalLeakIndex::from_eval_dir(&dir.join("eval")).expect("build dedup");
        assert_eq!(dedup.eval_items_indexed(), 2);
        assert!(dedup.ngram_count() > 0);

        let tsv_path = dir.join("train.tsv");
        {
            let mut f = File::create(&tsv_path).expect("create tsv");
            writeln!(f, "head\trelation\ttail").expect("w");
            writeln!(f, "hammer\tObjectUse\tdrive nails into wood").expect("w");
            writeln!(f, "PersonX drops glass\txEffect\tglass breaks").expect("w");
            writeln!(f, "PersonX sleeps\txNeed\tnone").expect("w");
            // Exact/5-gram PIQA overlap must be dropped.
            writeln!(
                f,
                "Remove soap scum from shower door\txNeed\tdryer sheets"
            )
            .expect("w");
            // 5-gram CSQA overlap must be dropped.
            writeln!(
                f,
                "PersonX asks where would you find magazines\txEffect\tgo to bookstore"
            )
            .expect("w");
        }

        let mut emitted = Vec::new();
        let stats = stream_atomic2020_edges(&tsv_path, Some(&dedup), |e| emitted.push(e))
            .expect("stream atomic2020");

        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(stats.rows_seen, 5);
        assert_eq!(stats.rows_emitted, 2);
        assert_eq!(stats.skipped_none, 1);
        assert_eq!(stats.skipped_eval_overlap, 2);
        assert_eq!(stats.piqa_overlaps, 1);
        assert_eq!(stats.csqa_overlaps, 1);
        assert_eq!(emitted[0].head, "hammer");
        assert_eq!(emitted[1].relation, "xEffect");
    }
}
