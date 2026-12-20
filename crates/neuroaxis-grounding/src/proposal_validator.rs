//! M86 (`CODE-3`): Language-agnostic `ProposalValidator` trait, pure-Rust
//! `DelimiterTreeValidator` driven by M70 `CodeLangSpec`, and byte-span-to-hole-token
//! localization for CDC-style (`R-176`) + ReMDM (`R-132`) localized remasking.
//!
//! Core crates stay 100% pure-Rust and C/FFI-free; optional `tree-sitter` AST
//! validation lives in the isolated `neuroaxis-treesitter` crate (`D-064`).

use std::path::Path;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::code_lang_spec::{CodeLangRegistry, CodeLangSpec};

/// A UTF-8 byte span in a proposed code block that violates syntax or structural validity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InvalidSpan {
    /// Inclusive UTF-8 byte start offset in the validated proposal text.
    pub start_byte: usize,
    /// Exclusive UTF-8 byte end offset in the validated proposal text.
    pub end_byte: usize,
    /// Concise diagnostic label (e.g. `"unmatched_closing_paren"`, `"tree_sitter_error"`).
    pub reason: String,
}

/// Structured errors returned by [`ProposalValidator`] implementations.
/// Parser failures MUST return `Err(...)` and never panic.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum ProposalValidationError {
    #[error("unsupported language id: '{0}'")]
    UnsupportedLanguage(String),
    #[error("parser unavailable for language '{lang}': {detail}")]
    ParserUnavailable { lang: String, detail: String },
    #[error("parser failed on language '{lang}': {detail}")]
    ParseFailed { lang: String, detail: String },
}

/// Language-agnostic proposal validator (`M86`, `R-176` CDC-style).
///
/// Inspects a full materialized proposal (or block text) and returns any syntax-violating
/// UTF-8 byte spans. An empty `Vec` indicates a syntactically valid proposal.
pub trait ProposalValidator: Send + Sync {
    /// Human-readable validator identifier (e.g. `"delimiter_tree"`, `"tree_sitter"`).
    fn name(&self) -> &'static str;

    /// Validate `code` for `lang_id` and return all syntax-violating UTF-8 byte spans.
    fn validate_proposal(
        &self,
        lang_id: &str,
        code: &str,
    ) -> Result<Vec<InvalidSpan>, ProposalValidationError>;
}

static DEFAULT_PROPOSAL_VALIDATOR: OnceLock<Arc<dyn ProposalValidator>> = OnceLock::new();

/// Register a process-wide default [`ProposalValidator`] (e.g. `FallbackProposalValidator`
/// backed by `tree-sitter` from `neuroaxis-treesitter`) while keeping core crates 100% C/FFI-free.
pub fn set_default_proposal_validator(validator: Arc<dyn ProposalValidator>) {
    let _ = DEFAULT_PROPOSAL_VALIDATOR.set(validator);
}

/// Return the registered process-wide default [`ProposalValidator`], or fall back to
/// pure-Rust [`DelimiterTreeValidator`] driven by `registry`.
pub fn default_proposal_validator(registry: CodeLangRegistry) -> Arc<dyn ProposalValidator> {
    if let Some(val) = DEFAULT_PROPOSAL_VALIDATOR.get() {
        Arc::clone(val)
    } else {
        Arc::new(DelimiterTreeValidator::new(registry))
    }
}

/// Pure-Rust default [`ProposalValidator`] driven by M70 [`CodeLangRegistry`] / [`CodeLangSpec`].
///
/// Performs a lexer-aware delimiter/bracket-tree pass (respecting line/block comments and
/// string literals with escapes), HTML tag/angle-bracket matching for angle-delimited specs,
/// required structure token checks, and expression-level dangling/duplicate binary operator
/// checks.
#[derive(Debug, Clone)]
pub struct DelimiterTreeValidator {
    registry: CodeLangRegistry,
}

impl Default for DelimiterTreeValidator {
    fn default() -> Self {
        Self {
            registry: CodeLangRegistry::bootstrap(),
        }
    }
}

impl DelimiterTreeValidator {
    pub fn new(registry: CodeLangRegistry) -> Self {
        Self { registry }
    }

    pub fn from_json_file(path: &Path) -> Result<Self, ProposalValidationError> {
        let registry = CodeLangRegistry::from_json_file(path).map_err(|e| {
            ProposalValidationError::ParseFailed {
                lang: "<registry>".to_string(),
                detail: e,
            }
        })?;
        Ok(Self { registry })
    }

    pub fn registry(&self) -> &CodeLangRegistry {
        &self.registry
    }
}

impl ProposalValidator for DelimiterTreeValidator {
    fn name(&self) -> &'static str {
        "delimiter_tree"
    }

    fn validate_proposal(
        &self,
        lang_id: &str,
        code: &str,
    ) -> Result<Vec<InvalidSpan>, ProposalValidationError> {
        let Some(spec) = self.registry.get(lang_id) else {
            return Err(ProposalValidationError::UnsupportedLanguage(
                lang_id.to_string(),
            ));
        };
        Ok(validate_with_delimiter_tree(spec, code))
    }
}

/// Merge overlapping or adjacent `InvalidSpan`s, preserving deterministic byte order.
pub fn merge_invalid_spans(mut spans: Vec<InvalidSpan>, max_len: usize) -> Vec<InvalidSpan> {
    for s in &mut spans {
        s.start_byte = s.start_byte.min(max_len);
        s.end_byte = s.end_byte.min(max_len);
        if s.end_byte < s.start_byte {
            std::mem::swap(&mut s.start_byte, &mut s.end_byte);
        }
    }
    spans.sort_by(|a, b| {
        a.start_byte
            .cmp(&b.start_byte)
            .then_with(|| a.end_byte.cmp(&b.end_byte))
            .then_with(|| a.reason.cmp(&b.reason))
    });
    let mut merged: Vec<InvalidSpan> = Vec::with_capacity(spans.len());
    for span in spans {
        if let Some(last) = merged.last_mut() {
            if span.start_byte <= last.end_byte {
                if span.end_byte > last.end_byte {
                    last.end_byte = span.end_byte;
                }
                continue;
            }
        }
        merged.push(span);
    }
    merged
}

fn validate_with_delimiter_tree(spec: &CodeLangSpec, code: &str) -> Vec<InvalidSpan> {
    let mut spans = Vec::new();
    let len = code.len();
    if code.trim().is_empty() {
        spans.push(InvalidSpan {
            start_byte: 0,
            end_byte: len,
            reason: "empty_code".to_string(),
        });
        return spans;
    }

    // 1. Detect unexpanded hole or mask markers with exact byte spans.
    for marker in ["/*HOLE:", "<!--HOLE:", "[MASK]"] {
        let mut search_from = 0usize;
        while let Some(rel) = code[search_from..].find(marker) {
            let start = search_from + rel;
            let end = if marker == "/*HOLE:" {
                code[start..]
                    .find("*/")
                    .map(|e| start + e + 2)
                    .unwrap_or(start + marker.len())
            } else if marker == "<!--HOLE:" {
                code[start..]
                    .find("-->")
                    .map(|e| start + e + 3)
                    .unwrap_or(start + marker.len())
            } else {
                start + marker.len()
            };
            spans.push(InvalidSpan {
                start_byte: start,
                end_byte: end.min(len),
                reason: "unexpanded_hole_or_mask".to_string(),
            });
            search_from = end.max(start + 1).min(len);
        }
    }

    // 2. Angle-bracket markup (e.g. HTML) vs C/Python/Go/TS/JS/CSS bracket-tree scan.
    let is_angle_markup = spec.block_delims.0 == "<" && spec.block_delims.1 == ">";
    if is_angle_markup {
        validate_angle_markup(code, &mut spans);
    } else {
        validate_bracket_tree_and_expr(spec, code, &mut spans);
    }

    // 3. Required structural tokens from the M70 spec.
    for req in &spec.required_structure_tokens {
        if !req.is_empty() && !code.contains(req.as_str()) {
            spans.push(InvalidSpan {
                start_byte: 0,
                end_byte: len.min(1),
                reason: format!("missing_{}_structure_{}", spec.id, req.trim()),
            });
        }
    }

    merge_invalid_spans(spans, len)
}

fn is_html_void_tag(tag: &str) -> bool {
    matches!(
        tag,
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

fn validate_angle_markup(code: &str, spans: &mut Vec<InvalidSpan>) {
    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut tag_stack: Vec<(String, usize, usize)> = Vec::new();
    let mut open_angle: Option<usize> = None;

    while i < len {
        // HTML comment `<!-- ... -->`
        if open_angle.is_none() && code[i..].starts_with("<!--") {
            if let Some(end_rel) = code[i + 4..].find("-->") {
                i = i + 4 + end_rel + 3;
                continue;
            } else {
                spans.push(InvalidSpan {
                    start_byte: i,
                    end_byte: len,
                    reason: "unclosed_html_comment".to_string(),
                });
                return;
            }
        }

        let b = bytes[i];
        if let Some(angle_start) = open_angle {
            if b == b'"' || b == b'\'' {
                let quote = b;
                let q_start = i;
                i += 1;
                let mut closed = false;
                while i < len {
                    if bytes[i] == quote {
                        closed = true;
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                if !closed {
                    spans.push(InvalidSpan {
                        start_byte: q_start,
                        end_byte: len,
                        reason: "unterminated_string".to_string(),
                    });
                    return;
                }
                continue;
            } else if b == b'<' {
                spans.push(InvalidSpan {
                    start_byte: angle_start,
                    end_byte: i,
                    reason: "unclosed_angle_bracket".to_string(),
                });
                open_angle = Some(i);
                i += 1;
                continue;
            } else if b == b'>' {
                let inner = code[angle_start + 1..i].trim();
                let tag_end = i + 1;
                if !inner.is_empty() && !inner.starts_with('!') && !inner.starts_with('?') {
                    let is_closing = inner.starts_with('/');
                    let is_self_closing = inner.ends_with('/');
                    let name_src = if is_closing {
                        inner[1..].trim_start()
                    } else {
                        inner
                    };
                    let tag_name: String = name_src
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
                        .collect::<String>()
                        .to_ascii_lowercase();
                    if !tag_name.is_empty() {
                        if is_closing {
                            match tag_stack.pop() {
                                Some((open_name, _, _)) if open_name == tag_name => {}
                                Some((open_name, o_start, o_end)) => {
                                    spans.push(InvalidSpan {
                                        start_byte: angle_start,
                                        end_byte: tag_end,
                                        reason: format!(
                                            "mismatched_closing_tag_{tag_name}_expected_{open_name}"
                                        ),
                                    });
                                    // Restore if outer tag matches later
                                    tag_stack.push((open_name, o_start, o_end));
                                }
                                None => {
                                    spans.push(InvalidSpan {
                                        start_byte: angle_start,
                                        end_byte: tag_end,
                                        reason: format!("unmatched_closing_tag_{tag_name}"),
                                    });
                                }
                            }
                        } else if !is_self_closing && !is_html_void_tag(&tag_name) {
                            tag_stack.push((tag_name, angle_start, tag_end));
                        }
                    }
                }
                open_angle = None;
                i += 1;
                continue;
            }
            i += 1;
        } else if b == b'<' {
            open_angle = Some(i);
            i += 1;
        } else if b == b'>' {
            spans.push(InvalidSpan {
                start_byte: i,
                end_byte: i + 1,
                reason: "unbalanced_angle_bracket".to_string(),
            });
            i += 1;
        } else {
            i += 1;
        }
    }

    if let Some(angle_start) = open_angle {
        spans.push(InvalidSpan {
            start_byte: angle_start,
            end_byte: len,
            reason: "unclosed_angle_bracket".to_string(),
        });
    }
    for (tag_name, o_start, o_end) in tag_stack {
        spans.push(InvalidSpan {
            start_byte: o_start,
            end_byte: o_end,
            reason: format!("unclosed_tag_{tag_name}"),
        });
    }
}

fn validate_bracket_tree_and_expr(
    spec: &CodeLangSpec,
    code: &str,
    spans: &mut Vec<InvalidSpan>,
) {
    let bytes = code.as_bytes();
    let len = bytes.len();
    let line_comment = spec.line_comment.as_str();
    let supports_backtick = matches!(spec.id.as_str(), "javascript" | "typescript" | "go");
    let supports_c_block_comment =
        line_comment == "//" || line_comment == "/*" || spec.id == "css";

    let mut stack: Vec<(u8, usize)> = Vec::new();
    // Track last non-whitespace, non-comment token for dangling binary operator checks:
    // `(is_binary_only_op, start_byte, end_byte)`
    let mut last_tok: Option<(bool, usize, usize)> = None;
    let mut i = 0usize;

    while i < len {
        let b = bytes[i];

        // Skip whitespace
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        // Line comment (`//` or `#`)
        if !line_comment.is_empty()
            && line_comment != "/*"
            && code[i..].starts_with(line_comment)
        {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        // C-style block comment `/* ... */`
        if supports_c_block_comment && code[i..].starts_with("/*") {
            if let Some(end_rel) = code[i + 2..].find("*/") {
                i = i + 2 + end_rel + 2;
                continue;
            } else {
                spans.push(InvalidSpan {
                    start_byte: i,
                    end_byte: len,
                    reason: "unclosed_block_comment".to_string(),
                });
                return;
            }
        }

        // String literals (`"`, `'`, and `` ` `` for JS/TS/Go)
        // Note: in Rust, `'` can be a lifetime (`'a`) or char literal (`'x'`, `'\n'`);
        // only treat `'` as a string in Rust if it's a char literal, never flag `'a` lifetimes.
        if b == b'"' || (b == b'`' && supports_backtick) || (b == b'\'' && spec.id != "rust") {
            let quote = b;
            let q_start = i;
            i += 1;
            let mut prev_escape = false;
            let mut closed = false;
            while i < len {
                let c = bytes[i];
                if prev_escape {
                    prev_escape = false;
                } else if c == b'\\' && quote != b'`' {
                    prev_escape = true;
                } else if c == quote {
                    closed = true;
                    i += 1;
                    break;
                } else if c == b'\n' && quote != b'`' {
                    // Unterminated single-line string
                    break;
                }
                i += 1;
            }
            if !closed {
                spans.push(InvalidSpan {
                    start_byte: q_start,
                    end_byte: i.min(len),
                    reason: "unterminated_string".to_string(),
                });
            }
            last_tok = Some((false, q_start, i.min(len)));
            continue;
        }

        // Opening delimiters
        if b == b'(' || b == b'[' || b == b'{' {
            stack.push((b, i));
            last_tok = Some((false, i, i + 1));
            i += 1;
            continue;
        }

        // Closing delimiters
        if b == b')' || b == b']' || b == b'}' {
            // Dangling binary-only operator immediately before a closing delimiter (e.g. `a + }`, `x && )`)
            if let Some((true, op_s, op_e)) = last_tok {
                spans.push(InvalidSpan {
                    start_byte: op_s,
                    end_byte: op_e,
                    reason: "dangling_binary_operator".to_string(),
                });
            }
            let expected = match b {
                b')' => b'(',
                b']' => b'[',
                _ => b'{',
            };
            match stack.pop() {
                Some((open, _)) if open == expected => {}
                Some((open, open_idx)) => {
                    spans.push(InvalidSpan {
                        start_byte: i,
                        end_byte: i + 1,
                        reason: match b {
                            b')' => "mismatched_closing_paren",
                            b']' => "mismatched_closing_bracket",
                            _ => "mismatched_closing_brace",
                        }
                        .to_string(),
                    });
                    // Keep the unmatched opener on stack in case its real closer follows
                    stack.push((open, open_idx));
                }
                None => {
                    spans.push(InvalidSpan {
                        start_byte: i,
                        end_byte: i + 1,
                        reason: match b {
                            b')' => "unbalanced_paren",
                            b']' => "unbalanced_bracket",
                            _ => "unbalanced_brace",
                        }
                        .to_string(),
                    });
                }
            }
            last_tok = Some((false, i, i + 1));
            i += 1;
            continue;
        }

        // Multi-char / single-char operator tokenizing (for binary-only operator sanity)
        if is_ascii_op_byte(b) {
            let op_start = i;
            let op_end = advance_operator(bytes, i);
            let op_str = &code[op_start..op_end];
            let is_bin_only = is_strictly_binary_operator(op_str);
            if is_bin_only {
                if let Some((true, prev_s, _)) = last_tok {
                    spans.push(InvalidSpan {
                        start_byte: prev_s,
                        end_byte: op_end,
                        reason: "duplicate_binary_operator".to_string(),
                    });
                }
            }
            last_tok = Some((is_bin_only, op_start, op_end));
            i = op_end;
            continue;
        }

        // Identifier / number / other token
        let tok_start = i;
        if b.is_ascii_alphanumeric() || b == b'_' {
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
        } else {
            // Advance one UTF-8 character safely
            i += code[i..]
                .chars()
                .next()
                .map(|c| c.len_utf8())
                .unwrap_or(1);
        }
        last_tok = Some((false, tok_start, i));
    }

    // Dangling binary-only operator at EOF
    if let Some((true, op_s, op_e)) = last_tok {
        spans.push(InvalidSpan {
            start_byte: op_s,
            end_byte: op_e,
            reason: "dangling_binary_operator".to_string(),
        });
    }

    // Unclosed openers left on stack
    for (open, open_idx) in stack {
        spans.push(InvalidSpan {
            start_byte: open_idx,
            end_byte: (open_idx + 1).min(len),
            reason: match open {
                b'(' => "unclosed_paren",
                b'[' => "unclosed_bracket",
                _ => "unclosed_brace",
            }
            .to_string(),
        });
    }
}

fn is_ascii_op_byte(b: u8) -> bool {
    matches!(
        b,
        b'+' | b'-' | b'*' | b'/' | b'%' | b'=' | b'<' | b'>' | b'&' | b'|' | b'^' | b'!'
    )
}

fn advance_operator(bytes: &[u8], start: usize) -> usize {
    let len = bytes.len();
    if start + 2 <= len {
        let two = &bytes[start..start + 2];
        if matches!(
            two,
            b"=="
                | b"!="
                | b"<="
                | b">="
                | b"&&"
                | b"||"
                | b"+="
                | b"-="
                | b"*="
                | b"/="
                | b"%="
                | b"->"
                | b"=>"
                | b"++"
                | b"--"
                | b"**"
                | b"//"
                | b"<<"
                | b">>"
        ) {
            // Check 3-char JS/TS `===` / `!==`
            if start + 3 <= len && (two == b"==" || two == b"!=") && bytes[start + 2] == b'=' {
                return start + 3;
            }
            return start + 2;
        }
    }
    start + 1
}

/// Returns `true` only for operators that CANNOT appear in unary prefix/postfix position
/// and CANNOT validly appear consecutively or right before a closing delimiter.
fn is_strictly_binary_operator(op: &str) -> bool {
    matches!(
        op,
        "+" | "/" | "%" | "&&" | "||" | "==" | "!=" | "===" | "!==" | "<=" | ">=" | "<<" | ">>"
    )
}

/// Map full-code [`InvalidSpan`] byte ranges to sorted, deduplicated token indices inside
/// the active block, strictly restricted to `hole_mask[pos] == true`.
///
/// Locked surrounding template tokens (`hole_mask[pos] == false`) are NEVER returned.
pub fn map_invalid_spans_to_hole_positions(
    token_offsets: &[Option<(usize, usize)>],
    hole_mask: &[bool],
    block_byte_offset: usize,
    invalid_spans: &[InvalidSpan],
) -> Vec<usize> {
    if invalid_spans.is_empty() || hole_mask.is_empty() {
        return Vec::new();
    }
    let hole_positions: Vec<usize> = hole_mask
        .iter()
        .enumerate()
        .filter_map(|(pos, &is_h)| is_h.then_some(pos))
        .collect();
    if hole_positions.is_empty() {
        return Vec::new();
    }

    // Compute the byte end of the active block in full-code coordinates.
    let block_byte_end = token_offsets
        .iter()
        .filter_map(|opt| *opt)
        .map(|(_, e)| block_byte_offset + e)
        .max()
        .unwrap_or(block_byte_offset);

    let mut out: Vec<usize> = Vec::new();
    for span in invalid_spans {
        let mut matched_any = false;
        let is_point = span.start_byte == span.end_byte;

        for &pos in &hole_positions {
            if let Some((tok_s, tok_e)) = token_offsets.get(pos).copied().flatten() {
                let abs_s = block_byte_offset + tok_s;
                let abs_e = block_byte_offset + tok_e;
                let overlaps = if is_point {
                    span.start_byte >= abs_s && span.start_byte <= abs_e
                } else {
                    abs_s < span.end_byte && span.start_byte < abs_e
                };
                if overlaps {
                    out.push(pos);
                    matched_any = true;
                }
            }
        }

        // If a parser error landed in `locked_tail` (e.g. unexpected `}` caused by an unclosed
        // `(` or dangling operator inside the hole) or at the end of the hole, map it to the
        // last non-empty hole token so localized remasking repairs the hole boundary.
        if !matched_any {
            if span.start_byte >= block_byte_end {
                if let Some(&last_non_empty) = hole_positions
                    .iter()
                    .rev()
                    .find(|&&p| token_offsets.get(p).copied().flatten().is_some())
                    .or_else(|| hole_positions.last())
                {
                    out.push(last_non_empty);
                }
            } else if span.end_byte <= block_byte_offset {
                if let Some(&first_non_empty) = hole_positions
                    .iter()
                    .find(|&&p| token_offsets.get(p).copied().flatten().is_some())
                    .or_else(|| hole_positions.first())
                {
                    out.push(first_non_empty);
                }
            } else {
                // Nearest hole token by byte distance
                let target = span.start_byte;
                if let Some(&nearest) = hole_positions.iter().min_by_key(|&&p| {
                    if let Some((s, e)) = token_offsets.get(p).copied().flatten() {
                        let abs_s = block_byte_offset + s;
                        let abs_e = block_byte_offset + e;
                        if target < abs_s {
                            abs_s - target
                        } else {
                            target.saturating_sub(abs_e)
                        }
                    } else {
                        usize::MAX
                    }
                }) {
                    out.push(nearest);
                }
            }
        }
    }

    out.sort_unstable();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn load_repo_registry() -> CodeLangRegistry {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("config")
            .join("code_langs.json");
        CodeLangRegistry::from_json_file(&path).expect("load config/code_langs.json")
    }

    #[test]
    fn m86_delimiter_tree_validator_covers_all_seven_languages_without_panics() {
        let val = DelimiterTreeValidator::new(load_repo_registry());

        let valid_cases = [
            ("rust", "pub fn add(a: i32, b: i32) -> i32 {\n    if a < b { b } else { a + b }\n}"),
            ("python", "def gap(a: int, b: int) -> int:\n    return a - b"),
            ("go", "package main\nfunc sum(a int, b int) int {\n    return a + b\n}"),
            ("typescript", "export function add(a: number, b: number): number {\n  return a + b;\n}"),
            ("javascript", "function add(a, b) {\n  return (a + b);\n}"),
            ("html", "<div class=\"card\"><span>hello</span><br><img src=\"a.png\"></div>"),
            ("css", ".card { color: red; padding: 8px; }"),
        ];
        for (lang, code) in valid_cases {
            let spans = val
                .validate_proposal(lang, code)
                .unwrap_or_else(|e| panic!("valid {lang} failed: {e}"));
            assert!(
                spans.is_empty(),
                "expected 0 invalid spans for valid {lang}, got {spans:?}"
            );
        }

        let invalid_cases = [
            ("rust", "pub fn add(a: i32, b: i32) -> i32 {\n    (a + b\n}", "unclosed_paren"),
            ("python", "def gap(a: int, b: int) -> int:\n    return a + )", "unbalanced_paren"),
            ("go", "package main\nfunc sum(a int, b int) int {\n    return a + \n}", "dangling_binary_operator"),
            ("typescript", "export function f(x: number): number { return [x + 1); }", "mismatched_closing_paren"),
            ("javascript", "function f(x) { return \"unterminated; }", "unterminated_string"),
            ("html", "<div><span>hello</div>", "mismatched_closing_tag"),
            ("css", ".card { color: red; ", "unclosed_brace"),
        ];
        for (lang, code, expected_substr) in invalid_cases {
            let spans = val
                .validate_proposal(lang, code)
                .unwrap_or_else(|e| panic!("invalid {lang} errored: {e}"));
            assert!(
                !spans.is_empty(),
                "expected invalid spans for broken {lang}"
            );
            assert!(
                spans.iter().any(|s| s.reason.contains(expected_substr)),
                "expected reason containing '{expected_substr}' for {lang}, got {spans:?}"
            );
        }

        // Unknown language must return structured Err, never panic.
        let err = val.validate_proposal("brainfuck_unknown", "+++");
        assert!(matches!(
            err,
            Err(ProposalValidationError::UnsupportedLanguage(_))
        ));
    }

    #[test]
    fn m86_map_invalid_spans_strictly_respects_hole_mask_and_tail_errors() {
        // Block tokens: [0]: "a ", [1]: "+ ", [2]: "(b", [3]: "\n}"
        let offsets = vec![
            Some((0, 2)),
            Some((2, 4)),
            Some((4, 6)),
            Some((6, 8)),
        ];
        // Only positions 0, 1, 2 are hole positions; position 3 is locked!
        let hole_mask = vec![true, true, true, false];
        let locked_head_len = 20;

        // Direct overlap with token 2 (`(b` at bytes 24..26)
        let mapped = map_invalid_spans_to_hole_positions(
            &offsets,
            &hole_mask,
            locked_head_len,
            &[InvalidSpan {
                start_byte: 24,
                end_byte: 25,
                reason: "unclosed_paren".to_string(),
            }],
        );
        assert_eq!(mapped, vec![2]);

        // Error reported in locked_tail (byte 30 >= block_byte_end 28) -> maps to last hole token (2), never 3!
        let mapped_tail = map_invalid_spans_to_hole_positions(
            &offsets,
            &hole_mask,
            locked_head_len,
            &[InvalidSpan {
                start_byte: 30,
                end_byte: 31,
                reason: "unexpected_brace".to_string(),
            }],
        );
        assert_eq!(mapped_tail, vec![2]);
        assert!(mapped_tail.iter().all(|&p| hole_mask[p]));
    }
}
