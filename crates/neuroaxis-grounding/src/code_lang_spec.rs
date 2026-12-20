//! Data-driven programming & markup language specifications, JSON registry,
//! and zero-dependency diagnostic regex matcher (Milestone 70).

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// Explicit command template for a language toolchain (no shell invocation).
///
/// Arguments support `{src}` (temporary source file path) and `{bin}` (temporary
/// compiled binary path).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolchainSpec {
    pub program: String,
    #[serde(default)]
    pub args: Vec<String>,
}

/// Data-driven specification for a programming or markup language (M70).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeLangSpec {
    pub id: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub file_ext: String,
    pub line_comment: String,
    pub block_delims: (String, String),
    pub hole_marker_style: String,
    #[serde(default)]
    pub compile_cmd: Option<ToolchainSpec>,
    #[serde(default)]
    pub run_cmd: Option<ToolchainSpec>,
    #[serde(default)]
    pub parse_only: bool,
    #[serde(default)]
    pub diag_regex_file_line_col: String,
    #[serde(default)]
    pub diag_scan_reverse: bool,
    #[serde(default)]
    pub test_harness_template: String,
    #[serde(default)]
    pub syntax_error_markers: Vec<String>,
    #[serde(default)]
    pub expr_keywords: Vec<String>,
    #[serde(default)]
    pub type_names: Vec<String>,
    #[serde(default)]
    pub bool_ops: Vec<String>,
    #[serde(default)]
    pub expr_atoms: Vec<String>,
    #[serde(default)]
    pub fn_header_prefixes: Vec<String>,
    #[serde(default)]
    pub return_prefix: Option<String>,
    #[serde(default)]
    pub required_structure_tokens: Vec<String>,
    #[serde(default)]
    pub return_type_mismatch_code: Option<String>,
}

/// Extracted diagnostic location from compiler/runtime stderr.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagMatch {
    pub file: Option<String>,
    pub line: usize,
    pub col: Option<usize>,
}

/// Data-driven registry of `CodeLangSpec` entries loaded from JSON or bootstrap defaults.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CodeLangRegistry {
    specs: Vec<CodeLangSpec>,
}

#[derive(Debug, Deserialize)]
struct CodeLangRegistryFile {
    languages: Vec<CodeLangSpec>,
}

impl CodeLangRegistry {
    /// Bootstrap registry containing Rust and Python entries matching legacy M58b semantics.
    pub fn bootstrap() -> Self {
        Self {
            specs: vec![Self::rust_bootstrap_spec(), Self::python_bootstrap_spec()],
        }
    }

    /// Bootstrap `CodeLangSpec` for Rust (`rustc` + `{bin}`).
    pub fn rust_bootstrap_spec() -> CodeLangSpec {
        CodeLangSpec {
            id: "rust".to_string(),
            aliases: vec!["rs".to_string()],
            file_ext: ".rs".to_string(),
            line_comment: "//".to_string(),
            block_delims: ("{".to_string(), "}".to_string()),
            hole_marker_style: "/*HOLE:{kind}*/".to_string(),
            compile_cmd: Some(ToolchainSpec {
                program: "rustc".to_string(),
                args: vec![
                    "--test".to_string(),
                    "{src}".to_string(),
                    "-o".to_string(),
                    "{bin}".to_string(),
                ],
            }),
            run_cmd: Some(ToolchainSpec {
                program: "{bin}".to_string(),
                args: Vec::new(),
            }),
            parse_only: false,
            diag_regex_file_line_col: r"([^:\s]+\.rs):(\d+)(?::(\d+))?".to_string(),
            diag_scan_reverse: false,
            test_harness_template: "{code}\n\n{test_harness}\n".to_string(),
            syntax_error_markers: Vec::new(),
            expr_keywords: vec![
                "if".to_string(),
                "else".to_string(),
                "return".to_string(),
                "true".to_string(),
                "false".to_string(),
                "abs".to_string(),
                "min".to_string(),
                "max".to_string(),
            ],
            type_names: vec![
                " i32".to_string(),
                " i64".to_string(),
                " usize".to_string(),
                " f32".to_string(),
                " f64".to_string(),
                " bool".to_string(),
                "i32".to_string(),
                "i64".to_string(),
                "usize".to_string(),
                "f32".to_string(),
                "f64".to_string(),
                "bool".to_string(),
            ],
            bool_ops: vec![
                " && ".to_string(),
                " || ".to_string(),
                "&&".to_string(),
                "||".to_string(),
                "&".to_string(),
                "|".to_string(),
            ],
            expr_atoms: vec![
                "0".to_string(),
                "1".to_string(),
                "2".to_string(),
                "0.0".to_string(),
                "1.0".to_string(),
                "true".to_string(),
                "false".to_string(),
            ],
            fn_header_prefixes: vec!["pub fn ".to_string(), "fn ".to_string()],
            return_prefix: None,
            required_structure_tokens: vec!["fn ".to_string(), "{".to_string(), "}".to_string()],
            return_type_mismatch_code: Some("E0308".to_string()),
        }
    }

    /// Bootstrap `CodeLangSpec` for Python (`python3`).
    pub fn python_bootstrap_spec() -> CodeLangSpec {
        CodeLangSpec {
            id: "python".to_string(),
            aliases: vec!["py".to_string()],
            file_ext: ".py".to_string(),
            line_comment: "#".to_string(),
            block_delims: (":".to_string(), "".to_string()),
            hole_marker_style: "/*HOLE:{kind}*/".to_string(),
            compile_cmd: None,
            run_cmd: Some(ToolchainSpec {
                program: "python3".to_string(),
                args: vec!["{src}".to_string()],
            }),
            parse_only: false,
            diag_regex_file_line_col: r#"File "([^"]+)", line (\d+)"#.to_string(),
            diag_scan_reverse: true,
            test_harness_template: "{code}\n\n{test_harness}\n".to_string(),
            syntax_error_markers: vec![
                "SyntaxError".to_string(),
                "IndentationError".to_string(),
            ],
            expr_keywords: vec![
                "if".to_string(),
                "else".to_string(),
                "return".to_string(),
                "True".to_string(),
                "False".to_string(),
                "and".to_string(),
                "or".to_string(),
                "not".to_string(),
                "abs".to_string(),
                "min".to_string(),
                "max".to_string(),
            ],
            type_names: vec![
                " int".to_string(),
                " float".to_string(),
                " bool".to_string(),
                " str".to_string(),
                "int".to_string(),
                "float".to_string(),
                "bool".to_string(),
                "str".to_string(),
            ],
            bool_ops: vec![
                " and".to_string(),
                " or".to_string(),
                "and".to_string(),
                "or".to_string(),
            ],
            expr_atoms: vec![
                "0".to_string(),
                "1".to_string(),
                "2".to_string(),
                "0.0".to_string(),
                "1.0".to_string(),
                "True".to_string(),
                "False".to_string(),
            ],
            fn_header_prefixes: vec!["def ".to_string()],
            return_prefix: Some("return ".to_string()),
            required_structure_tokens: vec!["def ".to_string(), ":".to_string()],
            return_type_mismatch_code: None,
        }
    }

    pub fn from_specs(specs: Vec<CodeLangSpec>) -> Self {
        Self { specs }
    }

    /// Parse a registry from JSON (either `[CodeLangSpec, ...]` or `{ "languages": [...] }`).
    pub fn from_json_str(json: &str) -> Result<Self, String> {
        if let Ok(specs) = serde_json::from_str::<Vec<CodeLangSpec>>(json) {
            return Ok(Self { specs });
        }
        let wrapped: CodeLangRegistryFile = serde_json::from_str(json)
            .map_err(|e| format!("failed to parse CodeLangRegistry JSON: {e}"))?;
        Ok(Self {
            specs: wrapped.languages,
        })
    }

    pub fn from_json_file(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed to read CodeLangRegistry '{}': {e}", path.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn get(&self, id_or_alias: &str) -> Option<&CodeLangSpec> {
        let needle = id_or_alias.trim().to_ascii_lowercase();
        if needle.is_empty() {
            return None;
        }
        self.specs.iter().find(|spec| {
            spec.id.eq_ignore_ascii_case(&needle)
                || spec
                    .aliases
                    .iter()
                    .any(|alias| alias.eq_ignore_ascii_case(&needle))
        })
    }

    pub fn specs(&self) -> &[CodeLangSpec] {
        &self.specs
    }

    pub fn register(&mut self, spec: CodeLangSpec) {
        if let Some(existing) = self
            .specs
            .iter_mut()
            .find(|s| s.id.eq_ignore_ascii_case(&spec.id))
        {
            *existing = spec;
        } else {
            self.specs.push(spec);
        }
    }

    /// Returns true if `program` is a shell interpreter, path, empty, or contains
    /// shell metacharacters. Shells are never allowed in `SandboxedCodeVerifier`.
    pub fn is_forbidden_shell_program(program: &str) -> bool {
        let p = program.trim();
        if p.is_empty() || p.contains('/') || p.contains('\\') {
            return true;
        }
        if p.chars().any(|c| {
            matches!(
                c,
                ';' | '|' | '&' | '$' | '`' | '>' | '<' | '\n' | '\r' | ' ' | '\t'
            )
        }) {
            return true;
        }
        let lower = p.to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "sh" | "bash"
                | "dash"
                | "zsh"
                | "fish"
                | "csh"
                | "tcsh"
                | "ksh"
                | "cmd"
                | "cmd.exe"
                | "powershell"
                | "powershell.exe"
                | "pwsh"
                | "env"
        )
    }
}

// ---------------------------------------------------------------------------
// Zero-dependency bounded-backtracking regex matcher for `diag_regex_file_line_col`
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum CharClassItem {
    Single(char),
    Range(char, char),
    Digit,
    NonDigit,
    Space,
    NonSpace,
    Word,
    NonWord,
}

#[derive(Debug, Clone)]
enum Atom {
    Literal(char),
    Any,
    Digit,
    NonDigit,
    Space,
    NonSpace,
    Word,
    NonWord,
    Class {
        negated: bool,
        items: Vec<CharClassItem>,
    },
    StartAnchor,
    EndAnchor,
    Group {
        capture_idx: Option<usize>,
        branches: Vec<Vec<Node>>,
    },
}

#[derive(Debug, Clone)]
struct Node {
    atom: Atom,
    min: usize,
    max: Option<usize>,
    lazy: bool,
}

struct RegexParser<'a> {
    chars: Vec<char>,
    pos: usize,
    next_capture: usize,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> RegexParser<'a> {
    fn new(pattern: &'a str) -> Self {
        Self {
            chars: pattern.chars().collect(),
            pos: 0,
            next_capture: 0,
            _marker: std::marker::PhantomData,
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.chars.get(self.pos).copied()?;
        self.pos += 1;
        Some(ch)
    }

    fn parse_alternation(&mut self) -> Result<Vec<Vec<Node>>, String> {
        let mut branches = Vec::new();
        branches.push(self.parse_sequence()?);
        while self.peek() == Some('|') {
            self.bump();
            branches.push(self.parse_sequence()?);
        }
        Ok(branches)
    }

    fn parse_sequence(&mut self) -> Result<Vec<Node>, String> {
        let mut nodes = Vec::new();
        while let Some(ch) = self.peek() {
            if ch == ')' || ch == '|' {
                break;
            }
            let atom = self.parse_atom()?;
            let (min, max, lazy) = self.parse_quantifier();
            nodes.push(Node {
                atom,
                min,
                max,
                lazy,
            });
        }
        Ok(nodes)
    }

    fn parse_quantifier(&mut self) -> (usize, Option<usize>, bool) {
        let (min, max) = match self.peek() {
            Some('*') => {
                self.bump();
                (0, None)
            }
            Some('+') => {
                self.bump();
                (1, None)
            }
            Some('?') => {
                self.bump();
                (0, Some(1))
            }
            _ => return (1, Some(1), false),
        };
        let lazy = if self.peek() == Some('?') {
            self.bump();
            true
        } else {
            false
        };
        (min, max, lazy)
    }

    fn parse_atom(&mut self) -> Result<Atom, String> {
        let ch = self
            .bump()
            .ok_or_else(|| "unexpected end of regex".to_string())?;
        match ch {
            '.' => Ok(Atom::Any),
            '^' => Ok(Atom::StartAnchor),
            '$' => Ok(Atom::EndAnchor),
            '\\' => self.parse_escape(),
            '[' => self.parse_class(),
            '(' => {
                let capture_idx = if self.peek() == Some('?')
                    && self.chars.get(self.pos + 1).copied() == Some(':')
                {
                    self.pos += 2;
                    None
                } else {
                    let idx = self.next_capture;
                    self.next_capture += 1;
                    Some(idx)
                };
                let branches = self.parse_alternation()?;
                if self.bump() != Some(')') {
                    return Err("unclosed regex group '('".to_string());
                }
                Ok(Atom::Group {
                    capture_idx,
                    branches,
                })
            }
            other => Ok(Atom::Literal(other)),
        }
    }

    fn parse_escape(&mut self) -> Result<Atom, String> {
        let esc = self
            .bump()
            .ok_or_else(|| "trailing backslash in regex".to_string())?;
        Ok(match esc {
            'd' => Atom::Digit,
            'D' => Atom::NonDigit,
            's' => Atom::Space,
            'S' => Atom::NonSpace,
            'w' => Atom::Word,
            'W' => Atom::NonWord,
            'n' => Atom::Literal('\n'),
            'r' => Atom::Literal('\r'),
            't' => Atom::Literal('\t'),
            other => Atom::Literal(other),
        })
    }

    fn parse_class(&mut self) -> Result<Atom, String> {
        let negated = if self.peek() == Some('^') {
            self.bump();
            true
        } else {
            false
        };
        let mut items = Vec::new();
        while let Some(ch) = self.bump() {
            if ch == ']' && !items.is_empty() {
                return Ok(Atom::Class { negated, items });
            }
            if ch == '\\' {
                let esc = self
                    .bump()
                    .ok_or_else(|| "trailing backslash in char class".to_string())?;
                match esc {
                    'd' => items.push(CharClassItem::Digit),
                    'D' => items.push(CharClassItem::NonDigit),
                    's' => items.push(CharClassItem::Space),
                    'S' => items.push(CharClassItem::NonSpace),
                    'w' => items.push(CharClassItem::Word),
                    'W' => items.push(CharClassItem::NonWord),
                    'n' => items.push(CharClassItem::Single('\n')),
                    'r' => items.push(CharClassItem::Single('\r')),
                    't' => items.push(CharClassItem::Single('\t')),
                    other => items.push(CharClassItem::Single(other)),
                }
            } else if self.peek() == Some('-')
                && self.chars.get(self.pos + 1).copied().is_some_and(|c| c != ']')
            {
                self.bump(); // consume '-'
                if let Some(end_ch) = self.bump() {
                    items.push(CharClassItem::Range(ch, end_ch));
                }
            } else {
                items.push(CharClassItem::Single(ch));
            }
        }
        Err("unclosed regex character class '['".to_string())
    }
}

fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn atom_matches_char(atom: &Atom, c: char) -> bool {
    match atom {
        Atom::Literal(lit) => c == *lit,
        Atom::Any => c != '\n',
        Atom::Digit => c.is_ascii_digit(),
        Atom::NonDigit => !c.is_ascii_digit(),
        Atom::Space => c.is_whitespace(),
        Atom::NonSpace => !c.is_whitespace(),
        Atom::Word => is_word_char(c),
        Atom::NonWord => !is_word_char(c),
        Atom::Class { negated, items } => {
            let matched = items.iter().any(|it| match it {
                CharClassItem::Single(s) => c == *s,
                CharClassItem::Range(lo, hi) => c >= *lo && c <= *hi,
                CharClassItem::Digit => c.is_ascii_digit(),
                CharClassItem::NonDigit => !c.is_ascii_digit(),
                CharClassItem::Space => c.is_whitespace(),
                CharClassItem::NonSpace => !c.is_whitespace(),
                CharClassItem::Word => is_word_char(c),
                CharClassItem::NonWord => !is_word_char(c),
            });
            if *negated { !matched } else { matched }
        }
        Atom::StartAnchor | Atom::EndAnchor | Atom::Group { .. } => false,
    }
}

type CaptureSpans = Vec<Option<(usize, usize)>>;

struct Matcher<'a> {
    chars: &'a [char],
    steps: usize,
    max_steps: usize,
}

impl<'a> Matcher<'a> {
    fn match_branches(
        &mut self,
        branches: &[Vec<Node>],
        pos: usize,
        caps: &mut [Option<(usize, usize)>],
    ) -> Option<usize> {
        for branch in branches {
            let saved = caps.to_vec();
            if let Some(end) = self.match_seq(branch, 0, pos, caps) {
                return Some(end);
            }
            caps.copy_from_slice(&saved);
        }
        None
    }

    fn match_seq(
        &mut self,
        seq: &[Node],
        idx: usize,
        pos: usize,
        caps: &mut [Option<(usize, usize)>],
    ) -> Option<usize> {
        if self.steps >= self.max_steps {
            return None;
        }
        self.steps += 1;
        let Some(node) = seq.get(idx) else {
            return Some(pos);
        };

        // Zero-width anchors.
        match &node.atom {
            Atom::StartAnchor => {
                if pos == 0 {
                    return self.match_seq(seq, idx + 1, pos, caps);
                }
                return None;
            }
            Atom::EndAnchor => {
                if pos == self.chars.len() {
                    return self.match_seq(seq, idx + 1, pos, caps);
                }
                return None;
            }
            _ => {}
        }

        // Collect all reachable end positions for repetitions of `node`.
        let mut states: Vec<(usize, CaptureSpans)> = Vec::new();
        self.collect_reps(node, 0, pos, caps, &mut states);

        if !node.lazy {
            states.reverse();
        }
        for (next_pos, next_caps) in states {
            let mut trial = next_caps;
            if let Some(end) = self.match_seq(seq, idx + 1, next_pos, &mut trial) {
                caps.copy_from_slice(&trial);
                return Some(end);
            }
        }
        None
    }

    fn collect_reps(
        &mut self,
        node: &Node,
        count: usize,
        pos: usize,
        caps: &[Option<(usize, usize)>],
        out: &mut Vec<(usize, CaptureSpans)>,
    ) {
        if self.steps >= self.max_steps {
            return;
        }
        if count >= node.min {
            out.push((pos, caps.to_vec()));
        }
        if let Some(max) = node.max {
            if count >= max {
                return;
            }
        }

        match &node.atom {
            Atom::Group {
                capture_idx,
                branches,
            } => {
                let mut next_caps = caps.to_vec();
                if let Some(end) = self.match_branches(branches, pos, &mut next_caps) {
                    if let Some(ci) = capture_idx {
                        if let Some(slot) = next_caps.get_mut(*ci) {
                            *slot = Some((pos, end));
                        }
                    }
                    // Guard against empty-match infinite loop.
                    if end > pos || count < node.min {
                        self.collect_reps(node, count + 1, end, &next_caps, out);
                    }
                }
            }
            _ => {
                if let Some(&ch) = self.chars.get(pos) {
                    if atom_matches_char(&node.atom, ch) {
                        self.collect_reps(node, count + 1, pos + 1, caps, out);
                    }
                }
            }
        }
    }
}

/// Match `pattern` anywhere inside a single line `text` and extract `(file, line, col)`
/// from capture groups:
/// - 3+ groups: `(file, line, col)`
/// - 2 groups: `(file, line, None)`
/// - 1 group: `(None, line, None)`
pub fn match_diag_regex(pattern: &str, text: &str) -> Option<DiagMatch> {
    if pattern.trim().is_empty() {
        return None;
    }
    let mut parser = RegexParser::new(pattern);
    let branches = parser.parse_alternation().ok()?;
    let num_caps = parser.next_capture;
    if num_caps == 0 {
        return None;
    }
    let chars: Vec<char> = text.chars().collect();
    let mut matcher = Matcher {
        chars: &chars,
        steps: 0,
        max_steps: 100_000,
    };

    for start in 0..=chars.len() {
        let mut caps = vec![None; num_caps];
        if matcher.match_branches(&branches, start, &mut caps).is_some() {
            let group_str = |idx: usize| -> Option<String> {
                let (s, e) = caps.get(idx).copied().flatten()?;
                Some(chars[s..e].iter().collect())
            };
            if num_caps >= 3 {
                let file = group_str(0);
                let line = group_str(1)?.trim().parse::<usize>().ok()?;
                let col = group_str(2).and_then(|c| c.trim().parse::<usize>().ok());
                return Some(DiagMatch { file, line, col });
            } else if num_caps == 2 {
                let file = group_str(0);
                let line = group_str(1)?.trim().parse::<usize>().ok()?;
                return Some(DiagMatch {
                    file,
                    line,
                    col: None,
                });
            } else {
                let line = group_str(0)?.trim().parse::<usize>().ok()?;
                return Some(DiagMatch {
                    file: None,
                    line,
                    col: None,
                });
            }
        }
    }
    None
}

/// Scan `stderr` line-by-line (or in reverse when `reverse == true`, e.g. Python tracebacks)
/// using `pattern` and return the first matching `DiagMatch`.
pub fn extract_diag_line(pattern: &str, stderr: &str, reverse: bool) -> Option<DiagMatch> {
    if pattern.trim().is_empty() {
        return None;
    }
    if reverse {
        stderr
            .lines()
            .rev()
            .find_map(|ln| match_diag_regex(pattern, ln))
    } else {
        stderr.lines().find_map(|ln| match_diag_regex(pattern, ln))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m70_diag_regex_parses_rust_python_typescript_javascript_go() {
        let rs_spec = CodeLangRegistry::rust_bootstrap_spec();
        let rs_err =
            "error[E0308]: mismatched types\n --> /tmp/test.rs:12:5\n  |\n12 |     a + 1\n";
        let rs_m = extract_diag_line(&rs_spec.diag_regex_file_line_col, rs_err, rs_spec.diag_scan_reverse)
            .expect("rust diag");
        assert_eq!(rs_m.line, 12);
        assert_eq!(rs_m.col, Some(5));

        let py_spec = CodeLangRegistry::python_bootstrap_spec();
        let py_err = "Traceback (most recent call last):\n  File \"/tmp/a.py\", line 1, in <module>\n  File \"/tmp/a.py\", line 4, in broken\n";
        let py_m = extract_diag_line(&py_spec.diag_regex_file_line_col, py_err, py_spec.diag_scan_reverse)
            .expect("python diag");
        assert_eq!(py_m.line, 4);

        let ts_pat = r"([^\s(]+\.ts):(\d+)(?::(\d+))?";
        let ts_syntax = "file:///tmp/neuroaxis_probe_syntax_err.ts:2\nfunction add(a: number, b: number): number {\n  return a + ;\n";
        let ts_m1 = extract_diag_line(ts_pat, ts_syntax, false).expect("ts syntax diag");
        assert_eq!(ts_m1.line, 2);
        assert_eq!(ts_m1.col, None);

        let ts_runtime = "Error: mismatch\n    at Object.<anonymous> (file:///tmp/neuroaxis_probe_runtime_err.ts:5:9)\n";
        let ts_m2 = extract_diag_line(ts_pat, ts_runtime, false).expect("ts runtime diag");
        assert_eq!(ts_m2.line, 5);
        assert_eq!(ts_m2.col, Some(9));

        let js_pat = r"([^\s(]+\.m?js):(\d+)(?::(\d+))?";
        let js_err = "    at add (/tmp/test.js:7:3)\n";
        let js_m = extract_diag_line(js_pat, js_err, false).expect("js diag");
        assert_eq!(js_m.line, 7);
        assert_eq!(js_m.col, Some(3));

        let go_pat = r"([^:\s]+\.go):(\d+)(?::(\d+))?";
        let go_err = "./main.go:9:14: undefined: foo\n";
        let go_m = extract_diag_line(go_pat, go_err, false).expect("go diag");
        assert_eq!(go_m.line, 9);
        assert_eq!(go_m.col, Some(14));
    }
}
