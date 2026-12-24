//! 3-Plane Text Architecture: Plane 2 (On-Demand Syntactic/Morphological Focus),
//! Plane 3 (Detached Verbatim `TextDetailBank`), and Multi-Turn Clarification (`M41`, `R-076..R-078`).
//!
//! Mirrors M31's 3-Plane Audio design (`audio_spatial.rs`):
//! - **Plane 1 (Lossy Contextual JEPA Gist):** [`neuroaxis_grounding::ContextualTextEncoder`] projects
//!   clauses into `512d` semantic gist vectors for `WorkspaceModel` JEPA (discarding unpredictable
//!   surface noise).
//! - **Plane 2 (On-Demand Syntactic Focus — "Reading Fovea"):** [`maybe_run_text_focus`] activates
//!   selectively on high epistemic dispersion, unknowns, polysemy, or verbatim tokens. When recall is
//!   uncertain it zooms: stored text is re-read token by token (`M118`, [`crate::text_multiview`]).
//! - **Plane 3 (Detached `TextDetailBank`):** Stores exact verbatim spans (numbers, code
//!   identifiers, quoted strings, dates/versions, paths/URLs, proper names) outside JEPA autodiff,
//!   keyed by Plane-1 semantic vectors with 24-probe coverage-preserving eviction and `rekey_all`,
//!   enabling Pointer-Generator style exact copy into Q&A, Broca, Talker, and commands.

use neuroaxis_core::{ConceptId, LanguageTag, cosine_similarity, l2_norm, l2_normalize, tokenize_words};
use serde::{Deserialize, Serialize};

use crate::text_multiview::{
    ByteTrigramIndex, RRF_WEIGHTS_2VIEW_SOFT, RRF_WEIGHTS_3VIEW, rrf_rank, rrf_rank_weighted,
};

/// Default capacity of [`TextDetailBank`] (detached from JEPA autodiff).
pub const DEFAULT_TEXT_DETAIL_CAPACITY: usize = 512;
/// Candidates re-read by one Plane-2 zoom.
const ZOOM_CANDIDATES: usize = 16;

/// Category of an exact verbatim span stored in Plane 3 [`TextDetailBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VerbatimSpanKind {
    Number,
    CodeIdentifier,
    QuotedString,
    ProperName,
    DateOrVersion,
    PathOrUrl,
}

impl VerbatimSpanKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Number => "number",
            Self::CodeIdentifier => "code",
            Self::QuotedString => "quote",
            Self::ProperName => "name",
            Self::DateOrVersion => "date_version",
            Self::PathOrUrl => "path_url",
        }
    }
}

/// One exact, un-normalized verbatim span extracted from raw text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerbatimSpan {
    pub kind: VerbatimSpanKind,
    pub text: String,
    pub context_label: String,
}

/// Detached Plane-3 verbatim memory entry keyed by its Plane-1 `512d` semantic vector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextDetailEntry {
    pub semantic_key: Vec<f32>,
    pub concept_ids: Vec<ConceptId>,
    pub raw_text: String,
    pub exact_spans: Vec<VerbatimSpan>,
    pub lang: LanguageTag,
    pub epoch: u64,
    pub document_seq: u64,
}

/// Triggers that caused Plane 2 ("Reading Fovea") to engage on an utterance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextFocusTrigger {
    pub high_dispersion: bool,
    pub high_unknown_ratio: bool,
    pub has_verbatim_spans: bool,
    pub has_polysemy: bool,
}

impl TextFocusTrigger {
    pub fn any(self) -> bool {
        self.high_dispersion
            || self.high_unknown_ratio
            || self.has_verbatim_spans
            || self.has_polysemy
    }
}

/// Fine-grained token inspection emitted by Plane 2 [`maybe_run_text_focus`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextTokenFocus {
    pub index: usize,
    pub raw: String,
    pub normalized: String,
    pub suffix3: Option<String>,
    pub span_kind: Option<VerbatimSpanKind>,
}

/// Output of Plane 2 on-demand syntactic/morphological focus.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextFocusOutput {
    pub trigger: TextFocusTrigger,
    pub tokens: Vec<TextTokenFocus>,
    pub exact_spans: Vec<VerbatimSpan>,
}

/// Pending multi-turn clarification state recorded when `CognitiveEngine` emits `AskQuestion`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingClarification {
    pub concept_id: ConceptId,
    pub surface: String,
    pub lang: LanguageTag,
    pub asked_epoch: u64,
}

fn trim_edge_punct(s: &str) -> &str {
    s.trim_matches(|c: char| matches!(c, ',' | '.' | ';' | '!' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '\''))
}

fn is_date_or_version(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    // YYYY-MM-DD
    if bytes.len() == 10
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && bytes[0..4].iter().all(|b| b.is_ascii_digit())
        && bytes[5..7].iter().all(|b| b.is_ascii_digit())
        && bytes[8..10].iter().all(|b| b.is_ascii_digit())
    {
        return true;
    }
    // Semver like v1.2.3 or 0.22.1
    let stripped = tok.strip_prefix('v').unwrap_or(tok);
    let parts: Vec<&str> = stripped.split('.').collect();
    parts.len() == 3 && parts.iter().all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
}

fn is_path_or_url(tok: &str) -> bool {
    tok.starts_with("http://")
        || tok.starts_with("https://")
        || (tok.starts_with('/') && tok.len() >= 3 && tok.chars().any(|c| c.is_ascii_alphabetic()))
        || tok.contains("::")
        || tok.contains(".rs:")
        || tok.ends_with(".rs")
        || tok.ends_with(".py")
        || tok.ends_with(".json")
        || tok.ends_with(".md")
        || tok.ends_with(".toml")
}

fn is_number_span(tok: &str) -> bool {
    let cleaned = tok
        .trim_start_matches(['$', '€', '£', '+', '-'])
        .trim_end_matches(['%', 'x', 'X']);
    if cleaned.is_empty() {
        return false;
    }
    let digit_count = cleaned.chars().filter(|c| c.is_ascii_digit()).count();
    let all_num_chars = cleaned
        .chars()
        .all(|c| c.is_ascii_digit() || c == '.' || c == ',' || c == '_');
    all_num_chars && (digit_count >= 2 || tok.starts_with('$') || tok.contains('.') || tok.ends_with('%'))
}

fn is_code_identifier(tok: &str) -> bool {
    if tok.len() < 3 {
        return false;
    }
    if tok.contains('_') && tok.chars().any(|c| c.is_ascii_alphabetic()) {
        return true;
    }
    // Internal uppercase (CamelCase like VramMemoryIndex, CognitiveEngine).
    let mut chars = tok.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphabetic() {
        return false;
    }
    let has_lower = tok.chars().any(|c| c.is_ascii_lowercase());
    let has_internal_upper = chars.any(|c| c.is_ascii_uppercase());
    has_lower && has_internal_upper
}

fn is_proper_name_token(tok: &str, idx: usize) -> bool {
    if idx == 0 || tok.len() < 3 {
        return false;
    }
    let mut chars = tok.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_uppercase() || !chars.all(|c| c.is_lowercase() || c == '-') {
        return false;
    }
    !matches!(
        tok,
        "The" | "This" | "That" | "These" | "Those" | "Monday" | "Tuesday" | "Wednesday"
            | "Thursday" | "Friday" | "Saturday" | "Sunday"
    )
}

/// Pure-Rust deterministic extractor of exact verbatim spans (quotes, URLs/paths, dates/versions,
/// numbers/currency, code identifiers, and proper names) for Plane 3 [`TextDetailBank`].
pub fn extract_verbatim_spans(raw_text: &str) -> Vec<VerbatimSpan> {
    let mut spans = Vec::new();
    let mut seen = std::collections::HashSet::new();

    // 1. Exact double-quoted strings ("...").
    let mut rest = raw_text;
    while let Some(start) = rest.find('"') {
        let after_open = &rest[start + 1..];
        let Some(end) = after_open.find('"') else {
            break;
        };
        let quoted = after_open[..end].trim();
        if quoted.len() >= 2 && quoted.len() <= 96 && seen.insert(quoted.to_string()) {
            spans.push(VerbatimSpan {
                kind: VerbatimSpanKind::QuotedString,
                text: quoted.to_string(),
                context_label: "quote".to_string(),
            });
        }
        rest = &after_open[end + 1..];
    }

    // 1b. Backtick-delimited inline code/command spans (`...`).
    let mut bt_rest = raw_text;
    while let Some(start) = bt_rest.find('`') {
        let after_open = &bt_rest[start + 1..];
        let Some(end) = after_open.find('`') else {
            break;
        };
        let code = after_open[..end].trim();
        if code.len() >= 2 && code.len() <= 96 && seen.insert(code.to_string()) {
            spans.push(VerbatimSpan {
                kind: VerbatimSpanKind::CodeIdentifier,
                text: code.to_string(),
                context_label: "command".to_string(),
            });
        }
        bt_rest = &after_open[end + 1..];
    }

    // 2. Token-level structured verbatim spans.
    let raw_tokens: Vec<&str> = raw_text.split_whitespace().collect();
    for (idx, raw_tok) in raw_tokens.iter().enumerate() {
        let tok = trim_edge_punct(raw_tok).trim_matches('"');
        if tok.is_empty() {
            continue;
        }
        let kind = if is_path_or_url(tok) {
            Some(VerbatimSpanKind::PathOrUrl)
        } else if is_date_or_version(tok) {
            Some(VerbatimSpanKind::DateOrVersion)
        } else if is_number_span(tok) {
            Some(VerbatimSpanKind::Number)
        } else if is_code_identifier(tok) {
            Some(VerbatimSpanKind::CodeIdentifier)
        } else if is_proper_name_token(tok, idx) {
            Some(VerbatimSpanKind::ProperName)
        } else {
            None
        };
        if let Some(k) = kind {
            if seen.insert(tok.to_string()) {
                let prev_ctx = idx
                    .checked_sub(1)
                    .and_then(|p| raw_tokens.get(p))
                    .map(|s| trim_edge_punct(s).to_ascii_lowercase())
                    .unwrap_or_else(|| k.label().to_string());
                spans.push(VerbatimSpan {
                    kind: k,
                    text: tok.to_string(),
                    context_label: prev_ctx,
                });
            }
        }
    }

    spans
}

/// Plane 2 on-demand syntactic/morphological focus ("Reading Fovea").
///
/// Returns `None` on simple familiar text (zero overhead), engaging only when high epistemic
/// dispersion, unknown vocabulary, polysemy, or exact verbatim spans warrant fine inspection.
pub fn maybe_run_text_focus(
    raw_text: &str,
    high_dispersion: bool,
    unknown_ratio: f32,
    has_polysemy: bool,
) -> Option<TextFocusOutput> {
    let exact_spans = extract_verbatim_spans(raw_text);
    let trigger = TextFocusTrigger {
        high_dispersion,
        high_unknown_ratio: unknown_ratio > 0.0,
        has_verbatim_spans: !exact_spans.is_empty(),
        has_polysemy,
    };
    if !trigger.any() {
        return None;
    }

    let mut span_lookup: std::collections::HashMap<&str, VerbatimSpanKind> =
        std::collections::HashMap::new();
    for sp in &exact_spans {
        span_lookup.insert(sp.text.as_str(), sp.kind);
    }

    let tokens: Vec<TextTokenFocus> = raw_text
        .split_whitespace()
        .enumerate()
        .map(|(index, raw)| {
            let trimmed = trim_edge_punct(raw).trim_matches('"');
            let normalized = trimmed.to_lowercase();
            let chars: Vec<char> = normalized.chars().collect();
            let suffix3 = if chars.len() >= 5 {
                Some(chars[chars.len() - 3..].iter().collect())
            } else {
                None
            };
            let span_kind = span_lookup.get(trimmed).copied();
            TextTokenFocus {
                index,
                raw: raw.to_string(),
                normalized,
                suffix3,
                span_kind,
            }
        })
        .collect();

    Some(TextFocusOutput {
        trigger,
        tokens,
        exact_spans,
    })
}

/// Parses a concise multi-turn clarification reply (e.g., `"it is a bird"`, `"a bird"`, `"bird"`,
/// `"é um pássaro"`) answering a recent `AskQuestion`. Returns `None` for questions or long clauses.
pub fn try_parse_clarification_reply(text: &str, lang: &LanguageTag) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.ends_with('?') {
        return None;
    }
    let toks = tokenize_words(trimmed);
    if toks.is_empty() || toks.len() > 6 {
        return None;
    }
    let is_pt = lang.as_str() == "pt";
    let mut slice: &[String] = &toks;

    // Strip leading pronominal copula prefixes ("it is", "that is", "that's", "isso é", "ele é").
    if !is_pt {
        if slice.len() >= 3
            && matches!(slice[0].as_str(), "it" | "that" | "this" | "he" | "she")
            && matches!(slice[1].as_str(), "is" | "was")
        {
            slice = &slice[2..];
        } else if slice.len() >= 2 && matches!(slice[0].as_str(), "its" | "thats") {
            slice = &slice[1..];
        }
    } else if slice.len() >= 3
        && matches!(slice[0].as_str(), "isso" | "isto" | "ele" | "ela")
        && matches!(slice[1].as_str(), "é" | "e" | "era")
    {
        slice = &slice[2..];
    } else if slice.len() >= 2 && matches!(slice[0].as_str(), "é" | "e") {
        slice = &slice[1..];
    }

    // Strip leading determiner ("a", "an", "the", "um", "uma", "o", "a").
    if slice.len() >= 2
        && matches!(
            slice[0].as_str(),
            "a" | "an" | "the" | "um" | "uma" | "o" | "os" | "as"
        )
    {
        slice = &slice[1..];
    }
    // Strip "kind of" / "type of" / "tipo de".
    if slice.len() >= 3
        && matches!(slice[0].as_str(), "kind" | "type" | "sort" | "tipo")
        && matches!(slice[1].as_str(), "of" | "de")
    {
        slice = &slice[2..];
    }

    if slice.is_empty() || slice.len() > 2 {
        return None;
    }
    // Reject obvious non-answers like "yes", "no", "ok", "sim", "não".
    if slice.len() == 1
        && matches!(
            slice[0].as_str(),
            "yes" | "no" | "ok" | "okay" | "sim" | "não" | "nao" | "maybe" | "unknown"
        )
    {
        return None;
    }
    Some(slice.join(" "))
}

/// Detects whether a user query is requesting exact verbatim recall from Plane 3 [`TextDetailBank`].
pub fn detect_verbatim_query_kind(query_text: &str) -> Option<Option<VerbatimSpanKind>> {
    let low = query_text.trim().to_lowercase();
    if low.contains("what number")
        || low.contains("what was the number")
        || low.contains("what value")
        || low.contains("what price")
        || low.contains("what was the price")
        || low.contains("how much")
        || low.contains("qual número")
        || low.contains("qual numero")
        || low.contains("qual valor")
    {
        return Some(Some(VerbatimSpanKind::Number));
    }
    if low.contains("what code")
        || low.contains("what command")
        || low.contains("exact command")
        || low.contains("what identifier")
        || low.contains("what function")
        || low.contains("what struct")
        || low.contains("qual código")
        || low.contains("qual codigo")
    {
        return Some(Some(VerbatimSpanKind::CodeIdentifier));
    }
    if low.contains("what quote")
        || low.contains("exact quote")
        || low.contains("quote what")
        || low.contains("what did i quote")
        || low.contains("what did i say")
    {
        return Some(Some(VerbatimSpanKind::QuotedString));
    }
    if low.contains("what date") || low.contains("what version") || low.contains("qual data") {
        return Some(Some(VerbatimSpanKind::DateOrVersion));
    }
    if low.contains("what file")
        || low.contains("file path")
        || low.contains("what path")
        || low.contains("what url")
        || low.contains("the url")
        || low.contains("what was the url")
        || low.contains("what link")
        || low.contains("qual arquivo")
    {
        return Some(Some(VerbatimSpanKind::PathOrUrl));
    }
    if low.contains("verbatim") || low.contains("what exact") || low.contains("exact text") {
        return Some(None);
    }
    None
}

/// Detached Plane-3 Verbatim Text Detail Bank (`M41`, `See et al. 2017` Pointer-Generator /
/// `Kintsch 1988` Surface Code / `Brainerd & Reyna` Verbatim Trace).
///
/// Uses 24-probe coverage-preserving eviction (`1.5×` novelty hysteresis) so distinct verbatim
/// memories persist while repetitive boilerplate is filtered.
#[derive(Debug, Clone)]
pub struct TextDetailBank {
    capacity: usize,
    entries: Vec<TextDetailEntry>,
    evictions: u64,
    rejected_redundant: u64,
}

impl Default for TextDetailBank {
    fn default() -> Self {
        Self::new(DEFAULT_TEXT_DETAIL_CAPACITY)
    }
}

impl TextDetailBank {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(4),
            entries: Vec::new(),
            evictions: 0,
            rejected_redundant: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn entries(&self) -> &[TextDetailEntry] {
        &self.entries
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Inserts a verbatim [`TextDetailEntry`] using coverage-preserving eviction when at capacity.
    pub fn insert(&mut self, mut entry: TextDetailEntry) -> bool {
        if entry.exact_spans.is_empty() {
            return false;
        }
        if l2_norm(&entry.semantic_key) > 1e-6 {
            entry.semantic_key = l2_normalize(&entry.semantic_key);
        }
        // Deduplicate identical raw_text by updating epoch in place.
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.raw_text == entry.raw_text)
        {
            existing.epoch = entry.epoch;
            existing.semantic_key = entry.semantic_key;
            return true;
        }
        if self.entries.len() < self.capacity {
            self.entries.push(entry);
            return true;
        }

        // Coverage-preserving eviction (24-probe nearest-neighbor redundancy + 1.5× hysteresis).
        let n = self.entries.len();
        let probe_step = (n / 24).max(1);
        let new_max_sim = self
            .entries
            .iter()
            .step_by(probe_step)
            .map(|e| cosine_similarity(&entry.semantic_key, &e.semantic_key))
            .fold(-1.0f32, f32::max);
        let new_novelty = (1.0 - new_max_sim).max(0.0);

        let mut victim_idx = 0usize;
        let mut worst_novelty = f32::INFINITY;
        for (idx, cand) in self.entries.iter().enumerate().step_by(probe_step) {
            let mut max_s = -1.0f32;
            for (j, other) in self.entries.iter().enumerate().step_by(probe_step) {
                if idx != j {
                    max_s = max_s.max(cosine_similarity(&cand.semantic_key, &other.semantic_key));
                }
            }
            let nov = (1.0 - max_s).max(0.0);
            if nov < worst_novelty {
                worst_novelty = nov;
                victim_idx = idx;
            }
        }

        if new_novelty >= worst_novelty * 1.5 || worst_novelty < 0.05 {
            self.entries[victim_idx] = entry;
            self.evictions = self.evictions.saturating_add(1);
            true
        } else {
            self.rejected_redundant = self.rejected_redundant.saturating_add(1);
            false
        }
    }

    /// Retrieves top-`k` entries ranked by Plane-1 semantic key cosine similarity.
    pub fn retrieve(&self, query_key: &[f32], top_k: usize) -> Vec<(f32, &TextDetailEntry)> {
        if self.entries.is_empty() || query_key.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let q = l2_normalize(query_key);
        let mut scored: Vec<(f32, &TextDetailEntry)> = self
            .entries
            .iter()
            .filter(|e| e.semantic_key.len() == q.len())
            .map(|e| (cosine_similarity(&q, &e.semantic_key), e))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.epoch.cmp(&a.1.epoch)));
        scored.truncate(top_k);
        scored
    }

    /// Re-keys every stored entry after an encoder swap while preserving verbatim spans untouched.
    pub fn rekey_all<F>(&mut self, mut map_key: F)
    where
        F: FnMut(&[f32]) -> Vec<f32>,
    {
        for entry in &mut self.entries {
            let new_key = map_key(&entry.semantic_key);
            if l2_norm(&new_key) > 1e-6 {
                entry.semantic_key = l2_normalize(&new_key);
            }
        }
    }

    /// Pointer-Generator style verbatim lookup matching requested `kind`.
    ///
    /// Entries are ranked by lexical/concept/key score. If byte trigrams pick another best entry, or
    /// `uncertain` is set, `zoom` re-reads the leading candidates (query, texts -> one score each)
    /// and the three rankings are fused. Without a zoom result the first ranking stands.
    pub fn lookup_verbatim_for_query<F>(
        &self,
        query_text: &str,
        query_key: &[f32],
        active_concepts: &[ConceptId],
        wanted_kind: Option<VerbatimSpanKind>,
        uncertain: bool,
        zoom: Option<F>,
    ) -> Option<(VerbatimSpan, String)>
    where
        F: FnOnce(&str, &[&str]) -> Option<Vec<f32>>,
    {
        if self.entries.is_empty() {
            return None;
        }
        let q_toks: std::collections::HashSet<String> = tokenize_words(query_text)
            .into_iter()
            .filter(|t| t.len() >= 3)
            .collect();
        let q_norm = if l2_norm(query_key) > 1e-6 {
            Some(l2_normalize(query_key))
        } else {
            None
        };

        // Newest first, so equal scores resolve to the most recent mention.
        let mut entries: Vec<&TextDetailEntry> = self.entries.iter().collect();
        entries.sort_by_key(|e| std::cmp::Reverse(e.epoch));
        let mut found: Vec<(f32, &VerbatimSpan, &str)> = Vec::new();
        for entry in entries {
            let mut best: Option<(f32, &VerbatimSpan)> = None;
            let matching_spans: Vec<&VerbatimSpan> = entry
                .exact_spans
                .iter()
                .filter(|s| wanted_kind.is_none_or(|k| s.kind == k))
                .collect();
            if matching_spans.is_empty() {
                continue;
            }
            let e_toks: std::collections::HashSet<String> = tokenize_words(&entry.raw_text)
                .into_iter()
                .filter(|t| t.len() >= 3)
                .collect();
            let lex_overlap = q_toks.intersection(&e_toks).count() as f32;
            let cid_overlap = active_concepts
                .iter()
                .filter(|c| entry.concept_ids.contains(c))
                .count() as f32;
            let key_sim = q_norm
                .as_deref()
                .filter(|q| q.len() == entry.semantic_key.len())
                .map(|q| cosine_similarity(q, &entry.semantic_key).max(0.0))
                .unwrap_or(0.0);

            let q_low = query_text.to_lowercase();
            let wants_url = q_low.contains("url") || q_low.contains("link") || q_low.contains("http");
            let wants_file_path =
                !wants_url && (q_low.contains("file") || q_low.contains("path") || q_low.contains("arquivo"));
            for sp in matching_spans {
                let ctx_bonus = if q_toks.contains(&sp.context_label) {
                    1.2
                } else {
                    0.0
                };
                let subtype_bonus = if wanted_kind == Some(VerbatimSpanKind::PathOrUrl) {
                    let is_http = sp.text.starts_with("http://") || sp.text.starts_with("https://");
                    if (wants_url && is_http) || (wants_file_path && !is_http) {
                        1.5
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let score =
                    1.5 * lex_overlap + 1.0 * cid_overlap + 0.8 * key_sim + ctx_bonus + subtype_bonus;
                if best.is_none_or(|(bs, _)| score > bs + 1e-5) {
                    best = Some((score, sp));
                }
            }
            if let Some((score, span)) = best {
                found.push((score, span, &entry.raw_text));
            }
        }

        if found.is_empty() {
            return None;
        }
        if found.len() == 1 {
            let (_, span, raw) = &found[0];
            return Some(((*span).clone(), (*raw).to_string()));
        }

        // shortcut: the trigram index is rebuilt per lookup, fine for a 512-entry bank; keep it
        // incrementally if DEFAULT_TEXT_DETAIL_CAPACITY grows.
        let index = ByteTrigramIndex::build(found.iter().map(|f| f.2));
        // Scores within 1e-5 count as equal, so the most recent mention wins when views agree.
        let base: Vec<f32> = found.iter().map(|f| (f.0 * 1e5).round()).collect();
        let tri_scores = index.scores(query_text);
        let max_base = base.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_base = base.iter().copied().fold(f32::INFINITY, f32::min);
        let max_tri = tri_scores.iter().copied().fold(0.0f32, f32::max);
        let views = [base, tri_scores];
        let mut order = rrf_rank(&views[..1]);
        let confident = order.first() == rrf_rank(&views[1..]).first();
        if uncertain || !confident {
            let weights_2view = if max_base - min_base <= 1.0 && max_tri > 0.0 {
                [0.35, 1.0]
            } else {
                RRF_WEIGHTS_2VIEW_SOFT
            };
            let mut leading = rrf_rank_weighted(&views, &weights_2view);
            order = leading.clone();
            if let Some(zoom_fn) = zoom {
                leading.truncate(ZOOM_CANDIDATES);
                let texts: Vec<&str> = leading.iter().map(|&i| found[i].2).collect();
                if let Some(zoomed) = zoom_fn(query_text, &texts).filter(|z| z.len() == texts.len())
                {
                    let pick = |v: &Vec<f32>| leading.iter().map(|&i| v[i]).collect();
                    let fused = [pick(&views[0]), pick(&views[1]), zoomed];
                    order = rrf_rank_weighted(&fused, &RRF_WEIGHTS_3VIEW)
                        .into_iter()
                        .map(|r| leading[r])
                        .collect();
                }
            }
        }
        let (_, span, raw) = found.get(*order.first()?)?;
        Some(((*span).clone(), (*raw).to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::deterministic_unit_vec;

    #[test]
    fn extract_verbatim_spans_captures_numbers_code_quotes_dates_and_paths() {
        let txt = r#"On 2026-12-13 VramMemoryIndex in crates/neuroaxis-workspace/src/engine.rs:1795 cost $42.95 with pi 3.14159 and quote "stay hungry"."#;
        let spans = extract_verbatim_spans(txt);
        assert!(spans.iter().any(|s| s.kind == VerbatimSpanKind::DateOrVersion && s.text == "2026-12-13"));
        assert!(spans.iter().any(|s| s.kind == VerbatimSpanKind::CodeIdentifier && s.text == "VramMemoryIndex"));
        assert!(spans.iter().any(|s| s.kind == VerbatimSpanKind::PathOrUrl && s.text.contains("engine.rs:1795")));
        assert!(spans.iter().any(|s| s.kind == VerbatimSpanKind::Number && s.text == "$42.95"));
        assert!(spans.iter().any(|s| s.kind == VerbatimSpanKind::Number && s.text == "3.14159"));
        assert!(spans.iter().any(|s| s.kind == VerbatimSpanKind::QuotedString && s.text == "stay hungry"));

        let cmd_txt = "Deploy https://docs.neuroaxis.ai/spec and /var/home/neuroaxis/config.toml with `cargo test --offline`";
        let cmd_spans = extract_verbatim_spans(cmd_txt);
        assert!(cmd_spans.iter().any(|s| s.kind == VerbatimSpanKind::CodeIdentifier && s.text == "cargo test --offline"));
        assert_eq!(detect_verbatim_query_kind("what was the url?"), Some(Some(VerbatimSpanKind::PathOrUrl)));
        assert_eq!(detect_verbatim_query_kind("repeat the exact command"), Some(Some(VerbatimSpanKind::CodeIdentifier)));
    }

    #[test]
    fn text_focus_is_dormant_on_simple_text_and_activates_selectively() {
        assert!(maybe_run_text_focus("the dog runs fast", false, 0.0, false).is_none());
        let f1 = maybe_run_text_focus("the price is $42.95", false, 0.0, false)
            .expect("verbatim triggers focus");
        assert!(f1.trigger.has_verbatim_spans);
        let f2 = maybe_run_text_focus("the dog runs fast", true, 0.0, false)
            .expect("high dispersion triggers focus");
        assert!(f2.trigger.high_dispersion);
    }

    #[test]
    fn text_detail_bank_retrieves_exact_spans_and_rekeys_preserving_verbatim_text() {
        let mut bank = TextDetailBank::new(8);
        let k1 = deterministic_unit_vec(11, 32);
        let k2 = deterministic_unit_vec(22, 32);
        assert!(bank.insert(TextDetailEntry {
            semantic_key: k1.clone(),
            concept_ids: vec![ConceptId(1)],
            raw_text: "the budget value is $42.95".to_string(),
            exact_spans: extract_verbatim_spans("the budget value is $42.95"),
            lang: LanguageTag::en(),
            epoch: 1,
            document_seq: 0,
        }));
        assert!(bank.insert(TextDetailEntry {
            semantic_key: k2.clone(),
            concept_ids: vec![ConceptId(2)],
            raw_text: "inspect VramMemoryIndex in engine.rs:1795".to_string(),
            exact_spans: extract_verbatim_spans("inspect VramMemoryIndex in engine.rs:1795"),
            lang: LanguageTag::en(),
            epoch: 2,
            document_seq: 0,
        }));

        let (num_sp, _) = bank
            .lookup_verbatim_for_query(
                "what value for budget?",
                &k1,
                &[ConceptId(1)],
                Some(VerbatimSpanKind::Number),
                false,
                None::<fn(&str, &[&str]) -> Option<Vec<f32>>>,
            )
            .expect("number recall");
        assert_eq!(num_sp.text, "$42.95");

        let (code_sp, _) = bank
            .lookup_verbatim_for_query(
                "what code identifier?",
                &k2,
                &[ConceptId(2)],
                Some(VerbatimSpanKind::CodeIdentifier),
                false,
                None::<fn(&str, &[&str]) -> Option<Vec<f32>>>,
            )
            .expect("code recall");
        assert_eq!(code_sp.text, "VramMemoryIndex");

        bank.rekey_all(|k| k.iter().rev().copied().collect());
        let rev_k1: Vec<f32> = k1.iter().rev().copied().collect();
        let top = bank.retrieve(&rev_k1, 1);
        assert!(top[0].0 > 0.99);
        assert_eq!(top[0].1.raw_text, "the budget value is $42.95");
    }

    #[test]
    fn verbatim_lookup_zooms_only_when_views_disagree_or_the_reader_is_uncertain() {
        let mut bank = TextDetailBank::new(8);
        for (epoch, text) in [
            (1, "Katarzyna paid $64.20 for the train"),
            (2, "the hotel in Kraków costs $120.50"),
            (3, "the museum in Gdańsk costs $18.75"),
        ] {
            assert!(bank.insert(TextDetailEntry {
                semantic_key: deterministic_unit_vec(epoch, 32),
                concept_ids: Vec::new(),
                raw_text: text.to_string(),
                exact_spans: extract_verbatim_spans(text),
                lang: LanguageTag::en(),
                epoch,
                document_seq: 0,
            }));
        }
        let ask = |query: &str, uncertain: bool, winner: &str| {
            let mut zoomed = false;
            let (span, _) = bank
                .lookup_verbatim_for_query(
                    query,
                    &[],
                    &[],
                    Some(VerbatimSpanKind::Number),
                    uncertain,
                    Some(|_: &str, texts: &[&str]| {
                        zoomed = true;
                        Some(texts.iter().map(|t| f32::from(t.contains(winner))).collect())
                    }),
                )
                .expect("a number is stored");
            (span.text, zoomed)
        };

        // Word overlap and trigrams both pick the museum: no zoom needed.
        assert_eq!(ask("how much is the museum in Gdańsk", false, "hotel"), ("$18.75".to_string(), false));
        // Same question while the reader is uncertain: re-read, and two of three views still win.
        assert_eq!(ask("how much is the museum in Gdańsk", true, "museum"), ("$18.75".to_string(), true));
        // The misspelled name matches no whole word, so the views disagree and the zoom decides.
        assert_eq!(ask("how much did Katarzina pay", false, "Katarzyna"), ("$64.20".to_string(), true));
    }

    #[test]
    fn verbatim_lookup_uses_byte_trigrams_without_sense_head() {
        let mut bank = TextDetailBank::new(8);
        for (epoch, text) in [
            (1, "Katarzyna paid $64.20 for the train"),
            (2, "the hotel in Kraków costs $120.50"),
            (3, "the museum in Gdańsk costs $18.75"),
        ] {
            assert!(bank.insert(TextDetailEntry {
                semantic_key: deterministic_unit_vec(epoch, 32),
                concept_ids: Vec::new(),
                raw_text: text.to_string(),
                exact_spans: extract_verbatim_spans(text),
                lang: LanguageTag::en(),
                epoch,
                document_seq: 0,
            }));
        }
        let (span, _) = bank
            .lookup_verbatim_for_query(
                "how much did Katarzina pay",
                &[],
                &[],
                Some(VerbatimSpanKind::Number),
                false,
                None::<fn(&str, &[&str]) -> Option<Vec<f32>>>,
            )
            .expect("a number is stored");
        assert_eq!(span.text, "$64.20");
    }

    #[test]
    fn clarification_reply_parser_extracts_target_term_en_and_pt() {
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();
        assert_eq!(try_parse_clarification_reply("it is a bird", &en).as_deref(), Some("bird"));
        assert_eq!(try_parse_clarification_reply("a small bird", &en).as_deref(), Some("small bird"));
        assert_eq!(try_parse_clarification_reply("é um pássaro", &pt).as_deref(), Some("pássaro"));
        assert_eq!(try_parse_clarification_reply("what is that?", &en), None);
        assert_eq!(try_parse_clarification_reply("yes", &en), None);
    }
}
