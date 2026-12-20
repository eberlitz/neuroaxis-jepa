//! Isolated optional `tree-sitter` [`ProposalValidator`] for `neuroaxis` (`M86`, `D-064`).
//!
//! Core crates (`neuroaxis-core`, `neuroaxis-memory`, `neuroaxis-ingest`, `neuroaxis-grounding`,
//! `neuroaxis-workspace`) stay 100% pure-Rust and C/FFI-free. When built with
//! `--features treesitter`, [`TreeSitterValidator`] parses Rust, Python, Go, TypeScript,
//! JavaScript, HTML, and CSS proposals into incremental ASTs and returns exact `ERROR`/`MISSING`
//! UTF-8 byte spans for CDC-style (`R-176`) localized remasking.
//!
//! When built without `--features treesitter`, [`TreeSitterValidator`] returns a structured
//! [`ProposalValidationError::ParserUnavailable`] without panicking, and
//! [`FallbackProposalValidator`] transparently delegates to [`DelimiterTreeValidator`].

use neuroaxis_grounding::{
    CodeLangRegistry, DelimiterTreeValidator, InvalidSpan, ProposalValidationError,
    ProposalValidator,
};

/// Whether this binary was compiled with `--features treesitter`.
pub fn is_treesitter_enabled() -> bool {
    cfg!(feature = "treesitter")
}

/// AST-backed [`ProposalValidator`] using `tree-sitter` grammars for Rust, Python, Go,
/// TypeScript, JavaScript, HTML, and CSS (`D-064`).
#[derive(Debug, Default, Clone, Copy)]
pub struct TreeSitterValidator;

impl TreeSitterValidator {
    pub fn new() -> Self {
        Self
    }
}

#[cfg(feature = "treesitter")]
fn resolve_ts_language(lang_id: &str) -> Option<tree_sitter::Language> {
    let norm = lang_id.trim().to_ascii_lowercase();
    match norm.as_str() {
        "rust" | "rs" => Some(tree_sitter_rust::LANGUAGE.into()),
        "python" | "py" => Some(tree_sitter_python::LANGUAGE.into()),
        "go" | "golang" => Some(tree_sitter_go::LANGUAGE.into()),
        "typescript" | "ts" => Some(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()),
        "javascript" | "js" | "mjs" => Some(tree_sitter_javascript::LANGUAGE.into()),
        "html" | "htm" => Some(tree_sitter_html::LANGUAGE.into()),
        "css" => Some(tree_sitter_css::LANGUAGE.into()),
        _ => None,
    }
}

impl ProposalValidator for TreeSitterValidator {
    fn name(&self) -> &'static str {
        "tree_sitter"
    }

    #[cfg(feature = "treesitter")]
    fn validate_proposal(
        &self,
        lang_id: &str,
        code: &str,
    ) -> Result<Vec<InvalidSpan>, ProposalValidationError> {
        let Some(language) = resolve_ts_language(lang_id) else {
            return Err(ProposalValidationError::UnsupportedLanguage(
                lang_id.to_string(),
            ));
        };

        let len = code.len();
        if code.trim().is_empty() {
            return Ok(vec![InvalidSpan {
                start_byte: 0,
                end_byte: len,
                reason: "empty_code".to_string(),
            }]);
        }

        let mut spans: Vec<InvalidSpan> = Vec::new();
        for marker in ["/*HOLE:", "<!--HOLE:", "[MASK]"] {
            let mut search_from = 0usize;
            while let Some(rel) = code[search_from..].find(marker) {
                let start = search_from + rel;
                let end = (start + marker.len()).min(len);
                spans.push(InvalidSpan {
                    start_byte: start,
                    end_byte: end,
                    reason: "unexpanded_hole_or_mask".to_string(),
                });
                search_from = end.max(start + 1).min(len);
            }
        }

        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&language)
            .map_err(|e| ProposalValidationError::ParseFailed {
                lang: lang_id.to_string(),
                detail: e.to_string(),
            })?;
        let Some(tree) = parser.parse(code, None) else {
            return Err(ProposalValidationError::ParseFailed {
                lang: lang_id.to_string(),
                detail: "tree-sitter returned no syntax tree".to_string(),
            });
        };

        let root = tree.root_node();
        if root.has_error() {
            // Iterative cursor traversal (zero recursion stack-overflow risk).
            let mut cursor = tree.walk();
            let mut visited_children = false;
            loop {
                let node = cursor.node();
                if !visited_children {
                    if node.is_error() {
                        spans.push(InvalidSpan {
                            start_byte: node.start_byte(),
                            end_byte: node.end_byte(),
                            reason: "tree_sitter_error".to_string(),
                        });
                        // Skip descending into children of an ERROR node to avoid redundant spans.
                        visited_children = true;
                        continue;
                    }
                    if node.is_missing() {
                        spans.push(InvalidSpan {
                            start_byte: node.start_byte(),
                            end_byte: node.end_byte(),
                            reason: format!("tree_sitter_missing_{}", node.kind()),
                        });
                        visited_children = true;
                        continue;
                    }
                    if node.has_error() && cursor.goto_first_child() {
                        continue;
                    }
                }
                if cursor.goto_next_sibling() {
                    visited_children = false;
                } else if cursor.goto_parent() {
                    visited_children = true;
                } else {
                    break;
                }
            }
        }

        Ok(neuroaxis_grounding::merge_invalid_spans(spans, len))
    }

    #[cfg(not(feature = "treesitter"))]
    fn validate_proposal(
        &self,
        lang_id: &str,
        _code: &str,
    ) -> Result<Vec<InvalidSpan>, ProposalValidationError> {
        Err(ProposalValidationError::ParserUnavailable {
            lang: lang_id.to_string(),
            detail: "neuroaxis-treesitter built without --features treesitter".to_string(),
        })
    }
}

/// Composite validator that prefers [`TreeSitterValidator`] when compiled with
/// `--features treesitter` and transparently falls back to pure-Rust [`DelimiterTreeValidator`]
/// when `treesitter` is disabled or a custom language in `config/code_langs.json` has no
/// compiled tree-sitter grammar.
#[derive(Debug, Clone)]
pub struct FallbackProposalValidator {
    ts: TreeSitterValidator,
    fallback: DelimiterTreeValidator,
}

impl FallbackProposalValidator {
    pub fn new(registry: CodeLangRegistry) -> Self {
        Self {
            ts: TreeSitterValidator::new(),
            fallback: DelimiterTreeValidator::new(registry),
        }
    }
}

impl Default for FallbackProposalValidator {
    fn default() -> Self {
        Self {
            ts: TreeSitterValidator::new(),
            fallback: DelimiterTreeValidator::default(),
        }
    }
}

impl ProposalValidator for FallbackProposalValidator {
    fn name(&self) -> &'static str {
        if is_treesitter_enabled() {
            "tree_sitter_with_fallback"
        } else {
            "delimiter_tree"
        }
    }

    fn validate_proposal(
        &self,
        lang_id: &str,
        code: &str,
    ) -> Result<Vec<InvalidSpan>, ProposalValidationError> {
        match self.ts.validate_proposal(lang_id, code) {
            Ok(spans) => Ok(spans),
            Err(
                ProposalValidationError::ParserUnavailable { .. }
                | ProposalValidationError::UnsupportedLanguage(_),
            ) => self.fallback.validate_proposal(lang_id, code),
            Err(e) => Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m86_treesitter_fallback_never_panics_in_default_or_enabled_mode() {
        let fb = FallbackProposalValidator::default();
        let ok = fb
            .validate_proposal("rust", "pub fn f(x: i32) -> i32 { x + 1 }")
            .expect("valid rust");
        assert!(ok.is_empty());

        let bad = fb
            .validate_proposal("rust", "pub fn f(x: i32) -> i32 { (x + 1 }")
            .expect("invalid rust");
        assert!(!bad.is_empty());

        let unknown = fb.validate_proposal("nonexistent_lang", "hello");
        assert!(matches!(
            unknown,
            Err(ProposalValidationError::UnsupportedLanguage(_))
        ));
    }

    #[cfg(not(feature = "treesitter"))]
    #[test]
    fn m86_treesitter_disabled_returns_structured_parser_unavailable() {
        let ts = TreeSitterValidator::new();
        let err = ts.validate_proposal("rust", "fn main() {}");
        assert!(matches!(
            err,
            Err(ProposalValidationError::ParserUnavailable { .. })
        ));
    }

    #[cfg(feature = "treesitter")]
    #[test]
    fn m86_treesitter_validates_all_seven_languages_with_localized_spans() {
        let ts = TreeSitterValidator::new();

        let valid_cases = [
            ("rust", "pub fn add(a: i32, b: i32) -> i32 {\n    if a < b { b } else { a + b }\n}"),
            ("python", "def gap(a: int, b: int) -> int:\n    return a - b\n"),
            ("go", "package main\nfunc sum(a int, b int) int {\n    return a + b\n}\n"),
            ("typescript", "export function add(a: number, b: number): number {\n  return a + b;\n}\n"),
            ("javascript", "function add(a, b) {\n  return a + b;\n}\n"),
            ("html", "<div class=\"card\"><span>hello</span><br></div>"),
            ("css", ".card { color: red; padding: 8px; }"),
        ];
        for (lang, code) in valid_cases {
            let spans = ts
                .validate_proposal(lang, code)
                .unwrap_or_else(|e| panic!("valid {lang} errored: {e}"));
            assert!(
                spans.is_empty(),
                "expected 0 tree-sitter spans for valid {lang}, got {spans:?}"
            );
        }

        let invalid_cases = [
            ("rust", "pub fn add(a: i32, b: i32) -> i32 {\n    (a + b\n}"),
            ("python", "def gap(a: int, b: int) -> int:\n    return a + )\n"),
            ("go", "package main\nfunc sum(a int, b int) int {\n    return a + \n}\n"),
            ("typescript", "export function f(x: number): number { return [x + 1); }"),
            ("javascript", "function f(x) { return (x + ; }"),
            ("html", "<div><span class=\"unterminated></div>"),
            ("css", ".card { color: ;;; } }"),
        ];
        for (lang, code) in invalid_cases {
            let spans = ts
                .validate_proposal(lang, code)
                .unwrap_or_else(|e| panic!("invalid {lang} errored: {e}"));
            assert!(
                !spans.is_empty(),
                "expected tree-sitter invalid spans for broken {lang}"
            );
        }

        let err = ts.validate_proposal("unknown_xyz", "foo");
        assert!(matches!(
            err,
            Err(ProposalValidationError::UnsupportedLanguage(_))
        ));
    }
}
