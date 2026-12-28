//! Pure-Rust Invertible Byte-Level BPE Tokenizer (`M57` / `M58`, `D-044`).
//!
//! Shared byte-level BPE tokenizer utilities (`M57` / `M58` legacy lineage).
//! - IDs `0..16`: reserved special tokens (`[PAD]`, `[MASK]`, `[BOS]`, `[EOS]`, `[EOB]`,
//!   `[LANG_EN]`, `[LANG_PT]`, `[LANG_CODE]`, and `[COPY_0]..[COPY_7]` for Plane-3 pointer-copy).
//! - IDs `16..272`: all `256` raw UTF-8 bytes (`0x00..=0xFF`), guaranteeing 100% lossless
//!   roundtrip for English, Portuguese accents, numbers, symbols, and Rust/Python code with
//!   zero `[UNK]` tokens ever.
//! - IDs `272..vocab_size`: greedy BPE merges (`default = 8,192`).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::GroundingError;

pub const BPE_PAD_ID: u16 = 0;
pub const BPE_MASK_ID: u16 = 1;
pub const BPE_BOS_ID: u16 = 2;
pub const BPE_EOS_ID: u16 = 3;
pub const BPE_EOB_ID: u16 = 4;
pub const BPE_LANG_EN_ID: u16 = 5;
pub const BPE_LANG_PT_ID: u16 = 6;
pub const BPE_LANG_CODE_ID: u16 = 7;
pub const BPE_COPY_BASE_ID: u16 = 8;
pub const BPE_MAX_COPY_SLOTS: usize = 8;
pub const BPE_BYTE_BASE_ID: u16 = 16;
pub const BPE_MERGES_BASE_ID: u16 = BPE_BYTE_BASE_ID + 256; // 272
pub const BPE_DEFAULT_VOCAB_SIZE: usize = 8_192;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ByteBpeFile {
    vocab_size: usize,
    merges: Vec<(u16, u16)>,
}

/// Pure-Rust invertible byte-level BPE tokenizer with explicit Plane-3 `[COPY_0..7]` sentinels.
#[derive(Debug, Clone)]
pub struct ByteBpeTokenizer {
    vocab_size: usize,
    merges: Vec<(u16, u16)>,
    merge_rank: HashMap<(u16, u16), u16>,
    id_to_bytes: Vec<Vec<u8>>,
}

/// Losslessly splits `text` into space-prefixed word / punctuation / whitespace chunks so
/// concatenating all chunks reproduces `text` byte-for-byte.
fn pretokenize_lossless(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let bytes = text.as_bytes();
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let n = bytes.len();

    while i < n {
        // Optional single leading space attached to the following word/number run (GPT-2 style).
        let chunk_start = i;
        if bytes[i] == b' ' && i + 1 < n && bytes[i + 1] != b' ' && bytes[i + 1] != b'\n' {
            i += 1;
        }
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b >= 0x80 {
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] >= 0x80 || bytes[i] == b'_')
            {
                i += 1;
            }
        } else if b.is_ascii_digit() {
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
        } else if b == b' ' || b == b'\t' {
            while i < n && (bytes[i] == b' ' || bytes[i] == b'\t') {
                i += 1;
            }
        } else {
            // Single punctuation / newline / operator byte (UTF-8 safe: ASCII here since b < 0x80).
            i += 1;
        }
        if i > chunk_start {
            chunks.push(&text[chunk_start..i]);
            start = i;
        } else {
            i += 1;
        }
    }
    if start < n {
        chunks.push(&text[start..n]);
    }
    chunks
}

impl ByteBpeTokenizer {
    /// Builds a base byte-level tokenizer (`272` tokens, zero merges) that is already 100%
    /// invertible on arbitrary UTF-8 strings.
    pub fn byte_only() -> Self {
        Self::from_merges(BPE_MERGES_BASE_ID as usize, Vec::new())
    }

    fn from_merges(vocab_size: usize, merges: Vec<(u16, u16)>) -> Self {
        let eff_vocab = vocab_size.max(BPE_MERGES_BASE_ID as usize);
        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); eff_vocab];
        for b in 0u16..256 {
            id_to_bytes[(BPE_BYTE_BASE_ID + b) as usize] = vec![b as u8];
        }
        let mut merge_rank: HashMap<(u16, u16), u16> = HashMap::with_capacity(merges.len());
        for (idx, &(a, b)) in merges.iter().enumerate() {
            let new_id = BPE_MERGES_BASE_ID + (idx as u16);
            if (new_id as usize) >= eff_vocab {
                break;
            }
            merge_rank.insert((a, b), new_id);
            let mut combined = Vec::new();
            if let Some(ba) = id_to_bytes.get(a as usize) {
                combined.extend_from_slice(ba);
            }
            if let Some(bb) = id_to_bytes.get(b as usize) {
                combined.extend_from_slice(bb);
            }
            id_to_bytes[new_id as usize] = combined;
        }
        Self {
            vocab_size: eff_vocab,
            merges,
            merge_rank,
            id_to_bytes,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    /// Trains a deterministic byte-level BPE tokenizer from `texts` up to `target_vocab_size`.
    pub fn train_from_texts(texts: &[String], target_vocab_size: usize) -> Self {
        let target = target_vocab_size.max(BPE_MERGES_BASE_ID as usize);
        let max_merges = target.saturating_sub(BPE_MERGES_BASE_ID as usize);

        // Count unique pre-token byte sequences -> frequency.
        let mut word_counts: HashMap<Vec<u16>, usize> = HashMap::new();
        for text in texts {
            for chunk in pretokenize_lossless(text) {
                if chunk.is_empty() || chunk.len() > 64 {
                    continue;
                }
                let seq: Vec<u16> = chunk
                    .as_bytes()
                    .iter()
                    .map(|&b| BPE_BYTE_BASE_ID + (b as u16))
                    .collect();
                *word_counts.entry(seq).or_insert(0) += 1;
            }
        }

        // Convert to mutable Vec for fast in-place merge updates.
        let mut vocab_words: Vec<(Vec<u16>, usize)> = word_counts.into_iter().collect();
        vocab_words.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        // Keep top 40,000 most frequent unique pre-tokens so training runs in < 3s.
        vocab_words.truncate(40_000);

        let mut pair_counts: HashMap<(u16, u16), usize> = HashMap::new();
        let mut pair_to_words: HashMap<(u16, u16), HashSet<usize>> = HashMap::new();
        for (wi, (seq, freq)) in vocab_words.iter().enumerate() {
            for w in seq.windows(2) {
                let p = (w[0], w[1]);
                *pair_counts.entry(p).or_insert(0) += *freq;
                pair_to_words.entry(p).or_default().insert(wi);
            }
        }

        // Lazy max-heap ordered by `(count desc, pair asc)` matching exact deterministic tie-breaking.
        let mut heap: BinaryHeap<(usize, Reverse<(u16, u16)>)> = BinaryHeap::with_capacity(pair_counts.len());
        for (&pair, &cnt) in &pair_counts {
            if cnt >= 2 {
                heap.push((cnt, Reverse(pair)));
            }
        }

        let mut merges: Vec<(u16, u16)> = Vec::with_capacity(max_merges);
        for step in 0..max_merges {
            let mut chosen: Option<(u16, u16)> = None;
            while let Some((cnt, Reverse(pair))) = heap.pop() {
                let cur = pair_counts.get(&pair).copied().unwrap_or(0);
                if cur == cnt && cur >= 2 {
                    chosen = Some(pair);
                    break;
                }
            }
            let Some((a, b)) = chosen else {
                break;
            };
            let new_id = BPE_MERGES_BASE_ID + (step as u16);
            merges.push((a, b));
            pair_counts.remove(&(a, b));
            let Some(affected_words) = pair_to_words.remove(&(a, b)) else {
                continue;
            };

            let mut touched_pairs: HashSet<(u16, u16)> = HashSet::new();
            for wi in affected_words {
                let (ref mut seq, freq) = vocab_words[wi];
                if seq.len() < 2 {
                    continue;
                }
                let mut has_pair = false;
                for w in seq.windows(2) {
                    if w[0] == a && w[1] == b {
                        has_pair = true;
                        break;
                    }
                }
                if !has_pair {
                    continue;
                }
                for w in seq.windows(2) {
                    let p = (w[0], w[1]);
                    if let Some(c) = pair_counts.get_mut(&p) {
                        *c = c.saturating_sub(freq);
                        touched_pairs.insert(p);
                    }
                }
                let mut next = Vec::with_capacity(seq.len());
                let mut idx = 0usize;
                while idx < seq.len() {
                    if idx + 1 < seq.len() && seq[idx] == a && seq[idx + 1] == b {
                        next.push(new_id);
                        idx += 2;
                    } else {
                        next.push(seq[idx]);
                        idx += 1;
                    }
                }
                *seq = next;
                for w in seq.windows(2) {
                    let p = (w[0], w[1]);
                    *pair_counts.entry(p).or_insert(0) += freq;
                    pair_to_words.entry(p).or_default().insert(wi);
                    touched_pairs.insert(p);
                }
            }
            for p in touched_pairs {
                if let Some(&cnt) = pair_counts.get(&p) {
                    if cnt >= 2 {
                        heap.push((cnt, Reverse(p)));
                    }
                }
            }
        }

        Self::from_merges(target, merges)
    }

    fn encode_chunk(&self, chunk: &str, out: &mut Vec<u16>) {
        if chunk.is_empty() {
            return;
        }
        let mut syms: Vec<u16> = chunk
            .as_bytes()
            .iter()
            .map(|&b| BPE_BYTE_BASE_ID + (b as u16))
            .collect();
        while syms.len() >= 2 {
            let mut best_rank = u16::MAX;
            let mut best_pair = (0u16, 0u16);
            for w in syms.windows(2) {
                if let Some(&new_id) = self.merge_rank.get(&(w[0], w[1])) {
                    if new_id < best_rank {
                        best_rank = new_id;
                        best_pair = (w[0], w[1]);
                    }
                }
            }
            if best_rank == u16::MAX {
                break;
            }
            let mut next = Vec::with_capacity(syms.len());
            let mut i = 0usize;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == best_pair.0 && syms[i + 1] == best_pair.1 {
                    next.push(best_rank);
                    i += 2;
                } else {
                    next.push(syms[i]);
                    i += 1;
                }
            }
            syms = next;
        }
        out.extend_from_slice(&syms);
    }

    /// Losslessly encodes `text` into BPE token IDs (`>= 16`).
    pub fn encode(&self, text: &str) -> Vec<u16> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        for chunk in pretokenize_lossless(text) {
            self.encode_chunk(chunk, &mut out);
        }
        out
    }

    /// Encodes `text` while replacing non-overlapping exact occurrences of `copy_spans[k]`
    /// (`k < BPE_MAX_COPY_SLOTS`) with single sentinel token `BPE_COPY_BASE_ID + k`.
    pub fn encode_with_copy_spans(&self, text: &str, copy_spans: &[String]) -> Vec<u16> {
        if copy_spans.is_empty() || text.is_empty() {
            return self.encode(text);
        }
        let limit = copy_spans.len().min(BPE_MAX_COPY_SLOTS);
        // Find non-overlapping matches, prioritizing longest spans first.
        let mut order: Vec<usize> = (0..limit)
            .filter(|&k| !copy_spans[k].is_empty())
            .collect();
        order.sort_by(|&a, &b| copy_spans[b].len().cmp(&copy_spans[a].len()).then_with(|| a.cmp(&b)));

        let is_ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let text_bytes = text.as_bytes();
        let mut matches: Vec<(usize, usize, usize)> = Vec::new(); // (start, end, slot_idx)
        let mut occupied = vec![false; text.len()];
        for slot_idx in order {
            let needle = &copy_spans[slot_idx];
            let n_bytes = needle.as_bytes();
            let starts_ident = n_bytes.first().is_some_and(|&b| is_ident_byte(b));
            let ends_ident = n_bytes.last().is_some_and(|&b| is_ident_byte(b));
            let mut search_from = 0usize;
            while search_from < text.len() {
                let Some(rel) = text[search_from..].find(needle.as_str()) else {
                    break;
                };
                let s = search_from + rel;
                let e = s + needle.len();
                let left_ok = !starts_ident || s == 0 || !is_ident_byte(text_bytes[s - 1]);
                let right_ok = !ends_ident || e == text_bytes.len() || !is_ident_byte(text_bytes[e]);
                let next_after_s = s + text[s..].chars().next().map_or(1, char::len_utf8);
                if left_ok && right_ok && !occupied[s..e].iter().any(|&x| x) {
                    for flag in &mut occupied[s..e] {
                        *flag = true;
                    }
                    matches.push((s, e, slot_idx));
                    search_from = e.max(next_after_s);
                } else {
                    search_from = next_after_s;
                }
            }
        }
        if matches.is_empty() {
            return self.encode(text);
        }
        matches.sort_by_key(|m| m.0);

        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        let mut cursor = 0usize;
        for (s, e, slot_idx) in matches {
            if s > cursor {
                for chunk in pretokenize_lossless(&text[cursor..s]) {
                    self.encode_chunk(chunk, &mut out);
                }
            }
            out.push(BPE_COPY_BASE_ID + (slot_idx as u16));
            cursor = e;
        }
        if cursor < text.len() {
            for chunk in pretokenize_lossless(&text[cursor..]) {
                self.encode_chunk(chunk, &mut out);
            }
        }
        out
    }

    /// Decodes token IDs back into a UTF-8 string (stopping at `[EOS]` or `[EOB]`).
    pub fn decode(&self, ids: &[u16]) -> String {
        self.decode_with_copy_spans(ids, &[])
    }

    /// Decodes token IDs, substituting `[COPY_k]` sentinels (`8..16`) with exact verbatim
    /// `copy_spans[k]` strings (stopping at `[EOS]` or `[EOB]`).
    pub fn decode_with_copy_spans(&self, ids: &[u16], copy_spans: &[String]) -> String {
        self.decode_with_copy_spans_and_offsets(ids, copy_spans).0
    }

    /// Decode `ids` with Plane-3 `copy_spans` and also return the exact UTF-8 byte range
    /// `Option<(start_byte, end_byte)>` emitted by each token position in `ids` (`None` for
    /// skipped control/PAD tokens or tokens after `[EOS]`/`[EOB]`).
    pub fn decode_with_copy_spans_and_offsets(
        &self,
        ids: &[u16],
        copy_spans: &[String],
    ) -> (String, Vec<Option<(usize, usize)>>) {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        let mut offsets: Vec<Option<(usize, usize)>> = vec![None; ids.len()];
        let mut prev_copy_len = 0usize;
        for (idx, &id) in ids.iter().enumerate() {
            if id == BPE_EOS_ID || id == BPE_EOB_ID {
                break;
            }
            if id < BPE_COPY_BASE_ID {
                // Skip [PAD], [MASK], [BOS], [LANG_*].
                continue;
            }
            if id < BPE_BYTE_BASE_ID {
                let slot = (id - BPE_COPY_BASE_ID) as usize;
                if let Some(span) = copy_spans.get(slot) {
                    if !span.is_empty() {
                        // Add a space boundary if the previous byte is alphanumeric and the span
                        // starts with alphanumeric, preserving clean word spacing.
                        if let (Some(&prev), Some(&first)) = (bytes.last(), span.as_bytes().first())
                        {
                            if prev.is_ascii_alphanumeric() && first.is_ascii_alphanumeric() {
                                bytes.push(b' ');
                            }
                        }
                        let start = bytes.len();
                        bytes.extend_from_slice(span.as_bytes());
                        let end = bytes.len();
                        offsets[idx] = Some((start, end));
                        prev_copy_len = span.chars().count();
                    }
                }
                continue;
            }
            if let Some(tok_bytes) = self.id_to_bytes.get(id as usize) {
                // M124-1: Prevent trailing subword gluing right after a multi-char COPY_i span
                // (e.g. COPY("ignea") + "ham" -> "ignea ham") while preserving single-char UTF-8
                // spans and code adjacency (e.g. COPY("foo") + ".bar", "(x)", "_2", ",").
                if prev_copy_len >= 2 {
                    if let (Some(&prev), Some(&first)) = (bytes.last(), tok_bytes.first()) {
                        let prev_alnum = prev.is_ascii_alphanumeric() || prev >= 0x80;
                        let first_alnum = first.is_ascii_alphanumeric() || first >= 0x80;
                        if prev_alnum && first_alnum {
                            bytes.push(b' ');
                        }
                    }
                }
                let start = bytes.len();
                bytes.extend_from_slice(tok_bytes);
                let end = bytes.len();
                if end > start {
                    offsets[idx] = Some((start, end));
                }
                prev_copy_len = 0;
            }
        }
        (String::from_utf8_lossy(&bytes).into_owned(), offsets)
    }

    pub fn save_json(&self, path: &Path) -> Result<(), GroundingError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| GroundingError::Store(format!("bpe mkdir failed: {e}")))?;
            }
        }
        let payload = ByteBpeFile {
            vocab_size: self.vocab_size,
            merges: self.merges.clone(),
        };
        let json = serde_json::to_string(&payload)
            .map_err(|e| GroundingError::Store(format!("bpe serialize failed: {e}")))?;
        let tmp = path.with_extension("json.tmp");
        let mut f = File::create(&tmp)
            .map_err(|e| GroundingError::Store(format!("bpe create failed: {e}")))?;
        f.write_all(json.as_bytes())
            .map_err(|e| GroundingError::Store(format!("bpe write failed: {e}")))?;
        f.sync_data()
            .map_err(|e| GroundingError::Store(format!("bpe sync failed: {e}")))?;
        fs::rename(&tmp, path)
            .map_err(|e| GroundingError::Store(format!("bpe rename failed: {e}")))
    }

    pub fn load_json(path: &Path) -> Result<Self, GroundingError> {
        let raw = fs::read_to_string(path)
            .map_err(|e| GroundingError::Store(format!("bpe read failed: {e}")))?;
        let payload: ByteBpeFile = serde_json::from_str(&raw)
            .map_err(|e| GroundingError::Store(format!("bpe parse failed: {e}")))?;
        Ok(Self::from_merges(payload.vocab_size, payload.merges))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_bpe_lossless_roundtrip_en_pt_code_and_json() {
        let corpus = vec![
            "The quick brown fox jumps over the lazy dog in São Paulo.".to_string(),
            "O coração da ação científica mede 47.829 unidades no laboratório.".to_string(),
            "fn compute_energy(x: f32) -> f32 { x * x + 1.0 }".to_string(),
            "The quick brown fox runs swiftly through the green forest.".to_string(),
            "O laboratório científico em São Paulo registra ação rápida.".to_string(),
        ];
        let tok = ByteBpeTokenizer::train_from_texts(&corpus, 400);
        assert!(tok.num_merges() > 10);

        for sample in &[
            "The quick brown fox jumps over the lazy dog!",
            "ação, coração, São Paulo, 47.829 — café & pão",
            "pub fn add_pair(a: usize, b: usize) -> usize { a + b }",
        ] {
            let ids = tok.encode(sample);
            assert!(!ids.is_empty());
            let decoded = tok.decode(&ids);
            assert_eq!(&decoded, sample, "lossless roundtrip failed for '{sample}'");
        }

        let path = std::env::temp_dir().join(format!("neuroaxis_bpe_test_{}.json", std::process::id()));
        tok.save_json(&path).expect("save bpe json");
        let reloaded = ByteBpeTokenizer::load_json(&path).expect("load bpe json");
        let _ = fs::remove_file(&path);
        assert_eq!(reloaded.vocab_size(), tok.vocab_size());
        assert_eq!(reloaded.num_merges(), tok.num_merges());
        let s = "ação, coração, São Paulo, 47.829";
        assert_eq!(reloaded.decode(&reloaded.encode(s)), s);
    }

    #[test]
    fn byte_bpe_copy_spans_preserve_exact_verbatim_tokens() {
        let tok = ByteBpeTokenizer::byte_only();
        let spans = vec![
            "Kaelen-Voss".to_string(),
            "47.829".to_string(),
            "reactor_core_v9".to_string(),
        ];
        let text = "Engineer Kaelen-Voss logged 47.829 on reactor_core_v9 today.";
        let ids = tok.encode_with_copy_spans(text, &spans);
        assert!(ids.contains(&BPE_COPY_BASE_ID));
        assert!(ids.contains(&(BPE_COPY_BASE_ID + 1)));
        assert!(ids.contains(&(BPE_COPY_BASE_ID + 2)));
        let decoded = tok.decode_with_copy_spans(&ids, &spans);
        assert_eq!(decoded, text);
        let (decoded2, offsets) = tok.decode_with_copy_spans_and_offsets(&ids, &spans);
        assert_eq!(decoded2, decoded);
        assert_eq!(offsets.len(), ids.len());
        let copy0_pos = ids.iter().position(|&id| id == BPE_COPY_BASE_ID).unwrap();
        let (s, e) = offsets[copy0_pos].expect("copy0 offset");
        assert_eq!(&decoded2[s..e], "Kaelen-Voss");
    }

    #[test]
    fn byte_bpe_16k_target_handles_accented_portuguese_and_english_losslessly() {
        let mut corpus = Vec::new();
        for i in 0..40 {
            corpus.push(format!(
                "Conversação natural #{i}: A água flui pela montanha com precisão científica e atenção."
            ));
            corpus.push(format!(
                "Natural conversation #{i}: Clear explanations connect concepts, memory, and evidence."
            ));
        }
        let tok = ByteBpeTokenizer::train_from_texts(&corpus, 16_384);
        let sample = "A atenção científica explica a relação entre água, memória e evidência!";
        let ids = tok.encode(sample);
        assert_eq!(tok.decode(&ids), sample);
        assert!(ids.len() < sample.len(), "BPE should compress repeated EN/PT prose");
    }

    #[test]
    fn m115_copy_spans_respect_identifier_boundaries() {
        let tok = ByteBpeTokenizer::train_from_texts(
            &["package main\nfunc f(p int) int { return p }\n".repeat(10)],
            512,
        );
        let src = "package main\nfunc f(p int) int { return p }";
        let syms = vec!["p".to_string()];
        let ids = tok.encode_with_copy_spans(src, &syms);
        let copy_hits = ids.iter().filter(|&&id| id == BPE_COPY_BASE_ID).count();
        assert_eq!(copy_hits, 2, "must replace only standalone `p` params, never `package`: {ids:?}");
        assert_eq!(tok.decode_with_copy_spans(&ids, &syms), src);
    }

    #[test]
    fn copy_spans_multibyte_utf8_no_panic() {
        let tok = ByteBpeTokenizer::train_from_texts(
            &["A página está disponível em vários idiomas.\n".repeat(10)],
            512,
        );
        let src = "A página está disponível em vários idiomas com água e ação.";
        let syms = vec!["á".to_string(), "página".to_string(), "ç".to_string()];
        let ids = tok.encode_with_copy_spans(src, &syms);
        assert_eq!(tok.decode_with_copy_spans(&ids, &syms), src);
    }

    #[test]
    fn m124_copy_span_trailing_boundary_spaces_prose_but_preserves_code_adjacency() {
        let tok = ByteBpeTokenizer::byte_only();
        let copy_spans = vec!["ignea".to_string(), "foo".to_string()];
        // Prose: COPY("ignea") + "ham" -> "ignea ham"
        let mut ids_prose = vec![BPE_COPY_BASE_ID];
        ids_prose.extend(tok.encode("ham"));
        assert_eq!(tok.decode_with_copy_spans(&ids_prose, &copy_spans), "ignea ham");

        // Code: COPY("foo") + ".bar", "(x)", "_2", "," -> untouched
        for suffix in [".bar", "(x)", "_2", ","] {
            let mut ids_code = vec![BPE_COPY_BASE_ID + 1];
            ids_code.extend(tok.encode(suffix));
            assert_eq!(
                tok.decode_with_copy_spans(&ids_code, &copy_spans),
                format!("foo{suffix}")
            );
        }
    }
}
