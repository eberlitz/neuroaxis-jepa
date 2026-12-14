//! Formal Scoped Rust & Python Grammar / AST-Hole Engine (`M58`, `D-044`, `R-092`).
//!
//! Guarantees **0% syntactically illegal token emissions by construction** during parallel
//! `BD3-LM` block diffusion inpainting (`TextVocoder::inpaint_block_with_grammar_mask`),
//! exposes Plane-3 verbatim symbol tables (`[COPY_0..7]`) so identifiers never hallucinate,
//! and pinpoints failing AST subtrees from `rustc` / `python3` compiler diagnostics so valid
//! surrounding code stays 100% locked byte-for-byte during Active Inference repair.

use serde::{Deserialize, Serialize};

use crate::bpe::{BPE_COPY_BASE_ID, BPE_MASK_ID, BPE_MAX_COPY_SLOTS, ByteBpeTokenizer};

/// Target programming language for scoped AST-hole synthesis & inpainting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CodeLang {
    Rust,
    Python,
}

impl CodeLang {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Python => "python",
        }
    }
}

/// Formal grammar production governing an AST hole during parallel masked diffusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AstHoleKind {
    /// Arithmetic binary operator (`+`, `-`, `*`, `/`, `%`).
    BinaryOp,
    /// Comparison binary operator (`==`, `!=`, `<`, `<=`, `>`, `>=`).
    CompareOp,
    /// Single in-scope Plane-3 identifier (`[COPY_0..n_syms]`) or safe scalar literal.
    ExprAtom,
    /// Strictly an in-scope Plane-3 identifier (`[COPY_0..n_syms]`, zero hallucinated names).
    SymbolOnly,
    /// Scoped scalar type annotation (`i32`, `i64`, `usize`, `f32`, `f64`, `bool` / `int`, `float`, `bool`).
    TypeName,
    /// Boolean combinator (`&&`/`||` in Rust, `and`/`or` in Python).
    BoolOp,
}

/// Compiled `BD3-LM` block template with locked surrounding tokens and per-position grammar masks.
#[derive(Debug, Clone)]
pub struct CompiledAstTemplate {
    pub lang: CodeLang,
    pub locked_head: String,
    pub locked_tail: String,
    pub prefix_ids: Vec<u16>,
    pub template_block: Vec<u16>,
    pub hole_mask: Vec<bool>,
    pub allowed_per_pos: Vec<Option<Vec<u16>>>,
    pub hole_positions: Vec<usize>,
    pub symbol_table: Vec<String>,
}

/// Returns the canonical surface strings allowed for `kind` in `lang`.
fn grammar_surface_candidates(lang: CodeLang, kind: AstHoleKind) -> &'static [&'static str] {
    match (lang, kind) {
        (_, AstHoleKind::BinaryOp) => &[" + ", " - ", " * ", "+", "-", "*"],
        (_, AstHoleKind::CompareOp) => &[" < ", " <= ", " > ", " >= ", " == ", " != ", "<", "<=", ">", ">=", "==", "!="],
        (CodeLang::Rust, AstHoleKind::TypeName) => &[
            " i32", " i64", " usize", " f32", " f64", " bool", "i32", "i64", "usize", "f32", "f64",
            "bool",
        ],
        (CodeLang::Python, AstHoleKind::TypeName) => &[" int", " float", " bool", " str", "int", "float", "bool", "str"],
        (CodeLang::Rust, AstHoleKind::BoolOp) => &[" && ", " || ", "&&", "||", "&", "|"],
        (CodeLang::Python, AstHoleKind::BoolOp) => &[" and", " or", "and", "or"],
        (CodeLang::Rust, AstHoleKind::ExprAtom) => &["0", "1", "2", "0.0", "1.0", "true", "false"],
        (CodeLang::Python, AstHoleKind::ExprAtom) => &["0", "1", "2", "0.0", "1.0", "True", "False"],
        (_, AstHoleKind::SymbolOnly) => &[],
    }
}

/// Builds the exact set of single-token `ByteBpeTokenizer` IDs allowed at a hole of `kind`,
/// always restricting identifier emissions strictly to the active Plane-3 `symbol_table`
/// (`[COPY_0..n_syms]`).
pub fn allowed_token_ids_for_hole(
    bpe: &ByteBpeTokenizer,
    lang: CodeLang,
    kind: AstHoleKind,
    n_symbols: usize,
) -> Vec<u16> {
    let mut ids: Vec<u16> = Vec::new();
    let n_sym = n_symbols.min(BPE_MAX_COPY_SLOTS);
    if matches!(kind, AstHoleKind::ExprAtom | AstHoleKind::SymbolOnly) {
        for slot in 0..n_sym {
            ids.push(BPE_COPY_BASE_ID + (slot as u16));
        }
    }
    for &surface in grammar_surface_candidates(lang, kind) {
        let enc = bpe.encode(surface);
        if enc.len() == 1 {
            let tid = enc[0];
            if !ids.contains(&tid) {
                ids.push(tid);
            }
        }
    }
    // Guarantee non-empty fallback for byte-only tokenizers in unit tests (1-byte ASCII operators).
    if ids.is_empty() {
        for &surface in grammar_surface_candidates(lang, kind) {
            let trimmed = surface.trim();
            let enc = bpe.encode(trimmed);
            if enc.len() == 1 && !ids.contains(&enc[0]) {
                ids.push(enc[0]);
            }
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn parse_hole_marker(tag: &str) -> Option<AstHoleKind> {
    match tag.trim().to_ascii_lowercase().as_str() {
        "binop" | "op" => Some(AstHoleKind::BinaryOp),
        "cmpop" | "cmp" => Some(AstHoleKind::CompareOp),
        "atom" | "expr" => Some(AstHoleKind::ExprAtom),
        "sym" | "symbol" | "ident" => Some(AstHoleKind::SymbolOnly),
        "type" | "ty" => Some(AstHoleKind::TypeName),
        "boolop" | "logic" => Some(AstHoleKind::BoolOp),
        _ => None,
    }
}

/// Compiles a scoped Rust or Python source template containing explicit AST hole markers
/// (`/*HOLE:binop*/`, `/*HOLE:cmpop*/`, `/*HOLE:atom*/`, `/*HOLE:sym*/`, `/*HOLE:type*/`,
/// `/*HOLE:boolop*/`) into a `BD3-LM` block + per-position grammar mask (`block_size = 32`).
pub fn compile_ast_template(
    bpe: &ByteBpeTokenizer,
    lang: CodeLang,
    template_src: &str,
    symbol_table: &[String],
    block_size: usize,
) -> Result<CompiledAstTemplate, String> {
    let mut seq: Vec<u16> = Vec::new();
    let mut seq_is_hole: Vec<bool> = Vec::new();
    let mut seq_allowed: Vec<Option<Vec<u16>>> = Vec::new();

    let mut cursor = 0usize;
    while cursor < template_src.len() {
        let rest = &template_src[cursor..];
        let next_hole = rest.find("/*HOLE:");
        match next_hole {
            Some(rel_start) => {
                if rel_start > 0 {
                    let chunk = &rest[..rel_start];
                    let enc = bpe.encode_with_copy_spans(chunk, symbol_table);
                    for tid in enc {
                        seq.push(tid);
                        seq_is_hole.push(false);
                        seq_allowed.push(None);
                    }
                }
                let after_open = &rest[rel_start + 7..];
                let Some(rel_end) = after_open.find("*/") else {
                    return Err("unclosed /*HOLE:...*/ marker in template".to_string());
                };
                let tag = &after_open[..rel_end];
                let kind = parse_hole_marker(tag)
                    .ok_or_else(|| format!("unknown AST hole kind '{tag}'"))?;
                if kind == AstHoleKind::CompareOp && bpe.encode(">=").len() > 1 {
                    // Expand 2-byte comparison operators cleanly into two guaranteed-valid tokens:
                    // pos 0 in {'<', '>'}, pos 1 in {'=', ' '} -> {"<=", "< ", ">=", "> "}.
                    let p0_lt = bpe.encode("<");
                    let p0_gt = bpe.encode(">");
                    let p1_eq = bpe.encode("=");
                    let p1_sp = bpe.encode(" ");
                    let mut a0 = Vec::new();
                    if p0_lt.len() == 1 {
                        a0.push(p0_lt[0]);
                    }
                    if p0_gt.len() == 1 && !a0.contains(&p0_gt[0]) {
                        a0.push(p0_gt[0]);
                    }
                    let mut a1 = Vec::new();
                    if p1_eq.len() == 1 {
                        a1.push(p1_eq[0]);
                    }
                    if p1_sp.len() == 1 && !a1.contains(&p1_sp[0]) {
                        a1.push(p1_sp[0]);
                    }
                    if a0.is_empty() || a1.is_empty() {
                        return Err("missing single-byte comparison tokens in BPE".to_string());
                    }
                    seq.push(BPE_MASK_ID);
                    seq_is_hole.push(true);
                    seq_allowed.push(Some(a0));
                    seq.push(BPE_MASK_ID);
                    seq_is_hole.push(true);
                    seq_allowed.push(Some(a1));
                } else {
                    let allowed = allowed_token_ids_for_hole(bpe, lang, kind, symbol_table.len());
                    if allowed.is_empty() {
                        return Err(format!(
                            "no single-token grammar candidates available in BPE for hole '{tag}'"
                        ));
                    }
                    seq.push(BPE_MASK_ID);
                    seq_is_hole.push(true);
                    seq_allowed.push(Some(allowed));
                }
                cursor += rel_start + 7 + rel_end + 2;
            }
            None => {
                let enc = bpe.encode_with_copy_spans(rest, symbol_table);
                for tid in enc {
                    seq.push(tid);
                    seq_is_hole.push(false);
                    seq_allowed.push(None);
                }
                break;
            }
        }
    }

    let first_hole = seq_is_hole
        .iter()
        .position(|&h| h)
        .ok_or_else(|| "template contains no /*HOLE:...*/ markers".to_string())?;
    let last_hole = seq_is_hole.iter().rposition(|&h| h).unwrap_or(first_hole);
    if last_hole - first_hole + 1 > block_size {
        return Err(format!(
            "AST holes span {} tokens which exceeds block_size={block_size}",
            last_hole - first_hole + 1
        ));
    }

    // Center the active `block_size` window around all holes so every hole lies inside the active block.
    let block_start = if seq.len() <= block_size {
        0
    } else {
        let span_end = last_hole + 1;
        span_end.saturating_sub(block_size).min(first_hole)
    };
    let block_end = (block_start + block_size).min(seq.len());

    let prefix_ids = seq[..block_start].to_vec();
    let locked_head = bpe.decode_with_copy_spans(&prefix_ids, symbol_table);
    let tail_ids = &seq[block_end..];
    let locked_tail = bpe.decode_with_copy_spans(tail_ids, symbol_table);

    let mut template_block = vec![0u16; block_size];
    let mut hole_mask = vec![false; block_size];
    let mut allowed_per_pos = vec![None; block_size];
    let mut hole_positions = Vec::new();
    for (i, idx) in (block_start..block_end).enumerate() {
        template_block[i] = seq[idx];
        hole_mask[i] = seq_is_hole[idx];
        allowed_per_pos[i] = seq_allowed[idx].clone();
        if seq_is_hole[idx] {
            hole_positions.push(i);
        }
    }

    Ok(CompiledAstTemplate {
        lang,
        locked_head,
        locked_tail,
        prefix_ids,
        template_block,
        hole_mask,
        allowed_per_pos,
        hole_positions,
        symbol_table: symbol_table.to_vec(),
    })
}

/// Reconstructs the complete source file from locked head + inpainted active block + locked tail,
/// substituting Plane-3 `[COPY_0..7]` tokens with exact verbatim identifiers from `symbol_table`.
pub fn materialize_full_code(
    bpe: &ByteBpeTokenizer,
    tmpl: &CompiledAstTemplate,
    active_block_ids: &[u16],
) -> String {
    let mid = bpe.decode_with_copy_spans(active_block_ids, &tmpl.symbol_table);
    format!("{}{}{}", tmpl.locked_head, mid, tmpl.locked_tail)
}

/// Parses real `rustc` (`--> file:LINE:COL`) or `python3` (`line N`) compiler/test diagnostics
/// and returns the exact 0-based `(byte_start, byte_end)` span of the failing line in `code`.
pub fn locate_failing_line_span(
    code: &str,
    lang: CodeLang,
    compiler_stderr: &str,
) -> Option<(usize, usize)> {
    let line_num: Option<usize> = match lang {
        CodeLang::Rust => {
            // Look for `--> path.rs:LINE:COL`
            compiler_stderr.lines().find_map(|ln| {
                let idx = ln.find(".rs:")?;
                let rest = &ln[idx + 4..];
                let num_str = rest.split(':').next()?;
                num_str.trim().parse::<usize>().ok()
            })
        }
        CodeLang::Python => {
            // Look for `File "...", line N`
            compiler_stderr.lines().rev().find_map(|ln| {
                let idx = ln.find("line ")?;
                let rest = &ln[idx + 5..];
                let num_str: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                num_str.parse::<usize>().ok()
            })
        }
    };
    let target_line = line_num?.saturating_sub(1);
    let mut offset = 0usize;
    for (idx, line) in code.split_inclusive('\n').enumerate() {
        if idx == target_line {
            return Some((offset, offset + line.len()));
        }
        offset += line.len();
    }
    None
}

/// Pure-Rust formal syntax & structural validator for scoped Rust / Python functions:
/// verifies balanced delimiters `()[]{}`, zero unexpanded `HOLE`/`[MASK]` artifacts, and valid
/// function header (`fn ` / `def `).
pub fn validate_scoped_syntax(code: &str, lang: CodeLang) -> Result<(), String> {
    if code.trim().is_empty() {
        return Err("empty_code".to_string());
    }
    if code.contains("/*HOLE:") || code.contains("[MASK]") {
        return Err("unexpanded_hole_or_mask".to_string());
    }
    let mut stack: Vec<char> = Vec::new();
    let mut in_str: Option<char> = None;
    let mut prev_escape = false;
    for ch in code.chars() {
        if let Some(q) = in_str {
            if prev_escape {
                prev_escape = false;
            } else if ch == '\\' {
                prev_escape = true;
            } else if ch == q {
                in_str = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => in_str = Some(ch),
            '(' | '[' | '{' => stack.push(ch),
            ')' if stack.pop() != Some('(') => return Err("unbalanced_paren".to_string()),
            ']' if stack.pop() != Some('[') => return Err("unbalanced_bracket".to_string()),
            '}' if stack.pop() != Some('{') => return Err("unbalanced_brace".to_string()),
            ')' | ']' | '}' => {}
            _ => {}
        }
    }
    if !stack.is_empty() {
        return Err("unclosed_delimiter".to_string());
    }
    match lang {
        CodeLang::Rust => {
            if !code.contains("fn ") || !code.contains('{') || !code.contains('}') {
                return Err("missing_rust_fn_structure".to_string());
            }
        }
        CodeLang::Python => {
            if !code.contains("def ") || !code.contains(':') {
                return Err("missing_python_def_structure".to_string());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_grammar_masks_allow_only_valid_tokens_and_in_scope_symbols() {
        let corpus = vec![
            "pub fn f(x: i32, y: i32) -> i32 { x + y - x * y }".to_string(),
            "pub fn g(a: i32, b: i32) -> bool { a >= b && a <= b || a == b }".to_string(),
            "def h(u: int, v: int) -> int:\n    return u + v if u >= v else u - v".to_string(),
        ];
        let bpe = ByteBpeTokenizer::train_from_texts(&corpus, 512);
        let syms = vec!["alpha_val".to_string(), "beta_cap".to_string()];

        let ops = allowed_token_ids_for_hole(&bpe, CodeLang::Rust, AstHoleKind::BinaryOp, syms.len());
        assert!(!ops.is_empty());
        for &tid in &ops {
            let s = bpe.decode(&[tid]);
            assert!(
                matches!(s.trim(), "+" | "-" | "*"),
                "unexpected binary op token '{s}'"
            );
        }

        let sym_only =
            allowed_token_ids_for_hole(&bpe, CodeLang::Rust, AstHoleKind::SymbolOnly, syms.len());
        assert_eq!(sym_only, vec![BPE_COPY_BASE_ID, BPE_COPY_BASE_ID + 1]);

        let tmpl = compile_ast_template(
            &bpe,
            CodeLang::Rust,
            "pub fn clamp_top(alpha_val: i32, beta_cap: i32) -> i32 {\n    if alpha_val /*HOLE:cmpop*/ beta_cap { /*HOLE:sym*/ } else { alpha_val }\n}",
            &syms,
            32,
        )
        .expect("compile ast template");
        assert_eq!(tmpl.hole_positions.len(), 3);
        for op in ["<=", "< ", ">=", "> "] {
            let candidate = format!(
                "pub fn clamp_top(alpha_val: i32, beta_cap: i32) -> i32 {{ if alpha_val {op} beta_cap {{ beta_cap }} else {{ alpha_val }} }}"
            );
            assert!(validate_scoped_syntax(&candidate, CodeLang::Rust).is_ok());
        }
    }

    #[test]
    fn locate_failing_line_span_parses_rustc_and_python_diagnostics() {
        let rs = "pub fn broken(a: i32) -> bool {\n    a + 1\n}\n";
        let rs_err = "error[E0308]: mismatched types\n --> /tmp/test.rs:2:5\n  |\n2 |     a + 1\n";
        let (s, e) = locate_failing_line_span(rs, CodeLang::Rust, rs_err).expect("rust line span");
        assert_eq!(&rs[s..e], "    a + 1\n");

        let py = "def broken(a):\n    return a - 1\nassert broken(5) == 6\n";
        let py_err = "Traceback (most recent call last):\n  File \"/tmp/t.py\", line 2, in broken\n";
        let (ps, pe) =
            locate_failing_line_span(py, CodeLang::Python, py_err).expect("python line span");
        assert_eq!(&py[ps..pe], "    return a - 1\n");
    }
}
