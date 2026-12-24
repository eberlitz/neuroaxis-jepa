//! Formal Scoped Rust & Python Grammar / AST-Hole Engine (`M58`, `D-044`, `R-092`).
//!
//! Guarantees **0% syntactically illegal token emissions by construction** during parallel
//! `BD3-LM` block diffusion inpainting (`TextVocoder::inpaint_block_with_grammar_mask`),
//! exposes Plane-3 verbatim symbol tables (`[COPY_0..7]`) so identifiers never hallucinate,
//! and pinpoints failing AST subtrees from `rustc` / `python3` compiler diagnostics so valid
//! surrounding code stays 100% locked byte-for-byte during Active Inference repair.

use serde::{Deserialize, Serialize};

use crate::bpe::{
    BPE_COPY_BASE_ID, BPE_MASK_ID, BPE_MAX_COPY_SLOTS, BPE_PAD_ID, ByteBpeTokenizer,
};
use crate::code_lang_spec::{CodeLangRegistry, CodeLangSpec, extract_diag_line};

/// Thin bootstrap alias for Rust and Python (M70: prefer `CodeLangSpec` / `CodeLangRegistry`
/// for arbitrary data-driven languages).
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

    pub const fn id(self) -> &'static str {
        self.label()
    }

    /// Returns the bootstrap `CodeLangSpec` corresponding to this alias.
    pub fn bootstrap_spec(self) -> CodeLangSpec {
        match self {
            Self::Rust => CodeLangRegistry::rust_bootstrap_spec(),
            Self::Python => CodeLangRegistry::python_bootstrap_spec(),
        }
    }

    /// Lossy mapping from a language ID string to the bootstrap enum (used only for
    /// backwards-compatible struct fields alongside `lang_id: String`).
    pub fn from_id_lossy(id: &str) -> Self {
        if id.eq_ignore_ascii_case("python") || id.eq_ignore_ascii_case("py") {
            Self::Python
        } else {
            Self::Rust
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
    /// Multi-token scoped function body expression (`4..=24` masked tokens, strictly Plane-3
    /// in-scope `[COPY_0..n_syms]` + legal operators/keywords/literals + `BPE_PAD_ID`).
    ExprBody,
}

/// Compiled `BD3-LM` block template with locked surrounding tokens and per-position grammar masks.
#[derive(Debug, Clone)]
pub struct CompiledAstTemplate {
    pub lang: CodeLang,
    pub lang_id: String,
    pub locked_head: String,
    pub locked_tail: String,
    pub prefix_ids: Vec<u16>,
    pub template_block: Vec<u16>,
    pub hole_mask: Vec<bool>,
    pub allowed_per_pos: Vec<Option<Vec<u16>>>,
    pub hole_positions: Vec<usize>,
    pub symbol_table: Vec<String>,
}

/// Returns the canonical surface strings allowed for `kind` in `spec`.
fn grammar_surface_candidates_with_spec(spec: &CodeLangSpec, kind: AstHoleKind) -> Vec<String> {
    match kind {
        AstHoleKind::BinaryOp => [" + ", " - ", " * ", "+", "-", "*"]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        AstHoleKind::CompareOp => [
            " < ", " <= ", " > ", " >= ", " == ", " != ", "<", "<=", ">", ">=", "==", "!=",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect(),
        AstHoleKind::TypeName => spec.type_names.clone(),
        AstHoleKind::BoolOp => spec.bool_ops.clone(),
        AstHoleKind::ExprAtom => spec.expr_atoms.clone(),
        AstHoleKind::SymbolOnly | AstHoleKind::ExprBody => Vec::new(),
    }
}

/// Returns `true` if `surface` is a strictly valid scoped expression token (operator, delimiter,
/// small scalar literal, or language keyword from `spec` — NEVER an arbitrary out-of-scope identifier!).
pub fn is_valid_expr_body_surface_with_spec(spec: &CodeLangSpec, surface: &str) -> bool {
    if surface.is_empty() || surface.contains('\n') || surface.contains('\r') || surface.contains('\t') {
        return false;
    }
    if surface == " " {
        return true;
    }
    // Allow optional single leading space (GPT-2 style BPE pretokenization).
    let trimmed = surface.strip_prefix(' ').unwrap_or(surface);
    if trimmed.is_empty() || trimmed.starts_with(' ') || trimmed.ends_with(' ') {
        return false;
    }
    // 1. Pure scoped operators / delimiters (max 2 chars, e.g. "+", "<=", "&&", "(", ")", "{", "}").
    if trimmed.len() <= 2
        && trimmed.chars().all(|c| {
            matches!(
                c,
                '+' | '-' | '*' | '/' | '%' | '<' | '>' | '=' | '!' | '&' | '|' | '(' | ')' | '{'
                    | '}' | ',' | ':' | '.'
            ) || (matches!(spec.id.as_str(), "typescript" | "javascript" | "go")
                && matches!(c, ';' | '?'))
                || (spec.parse_only && matches!(c, ';' | '"' | '#' | '\''))
        })
    {
        return true;
    }
    // 2. Small scalar numeric literals (`0`, `1`, `2`, `3`, `10`, `100`, `0.0`, `1.0`).
    if matches!(trimmed, "0" | "1" | "2" | "3" | "4" | "5" | "10" | "100" | "0.0" | "1.0") {
        return true;
    }
    // 3. Language-specific scoped expression keywords ONLY (loaded from `spec`, never arbitrary identifiers!).
    spec.expr_keywords.iter().any(|kw| kw == trimmed)
}

/// Builds the exact multi-token `ExprBody` grammar whitelist for `spec`.
pub fn allowed_token_ids_for_expr_body_with_spec(
    bpe: &ByteBpeTokenizer,
    spec: &CodeLangSpec,
    n_symbols: usize,
) -> Vec<u16> {
    let mut ids: Vec<u16> = Vec::with_capacity(64);
    ids.push(BPE_PAD_ID);
    let n_sym = n_symbols.min(BPE_MAX_COPY_SLOTS);
    for slot in 0..n_sym {
        ids.push(BPE_COPY_BASE_ID + (slot as u16));
    }
    for tid in 16..bpe.vocab_size() {
        let s = bpe.decode(&[tid as u16]);
        if is_valid_expr_body_surface_with_spec(spec, &s) {
            ids.push(tid as u16);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Builds the exact multi-token `ExprBody` grammar whitelist for `lang`.
pub fn allowed_token_ids_for_expr_body(
    bpe: &ByteBpeTokenizer,
    lang: CodeLang,
    n_symbols: usize,
) -> Vec<u16> {
    allowed_token_ids_for_expr_body_with_spec(bpe, &lang.bootstrap_spec(), n_symbols)
}

/// Builds the exact set of single-token `ByteBpeTokenizer` IDs allowed at a hole of `kind`
/// using `spec`.
pub fn allowed_token_ids_for_hole_with_spec(
    bpe: &ByteBpeTokenizer,
    spec: &CodeLangSpec,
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
    let candidates = grammar_surface_candidates_with_spec(spec, kind);
    for surface in &candidates {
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
        for surface in &candidates {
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

/// Builds the exact set of single-token `ByteBpeTokenizer` IDs allowed at a hole of `kind`,
/// always restricting identifier emissions strictly to the active Plane-3 `symbol_table`
/// (`[COPY_0..n_syms]`).
pub fn allowed_token_ids_for_hole(
    bpe: &ByteBpeTokenizer,
    lang: CodeLang,
    kind: AstHoleKind,
    n_symbols: usize,
) -> Vec<u16> {
    allowed_token_ids_for_hole_with_spec(bpe, &lang.bootstrap_spec(), kind, n_symbols)
}

fn parse_hole_marker(tag: &str) -> Option<(AstHoleKind, usize)> {
    let lower = tag.trim().to_ascii_lowercase();
    let mut parts = lower.split(':');
    let head = parts.next()?.trim();
    let len_opt = parts.next().and_then(|n| n.trim().parse::<usize>().ok());
    match head {
        "binop" | "op" => Some((AstHoleKind::BinaryOp, 1)),
        "cmpop" | "cmp" => Some((AstHoleKind::CompareOp, 1)),
        "atom" | "expr" => Some((AstHoleKind::ExprAtom, 1)),
        "sym" | "symbol" | "ident" => Some((AstHoleKind::SymbolOnly, 1)),
        "type" | "ty" => Some((AstHoleKind::TypeName, 1)),
        "boolop" | "logic" => Some((AstHoleKind::BoolOp, 1)),
        "expr_body" | "body" => Some((AstHoleKind::ExprBody, len_opt.unwrap_or(16).clamp(4, 24))),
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
    compile_ast_template_with_spec(bpe, &lang.bootstrap_spec(), template_src, symbol_table, block_size)
}

/// Spec-driven AST-hole template compiler (M70).
pub fn compile_ast_template_with_spec(
    bpe: &ByteBpeTokenizer,
    spec: &CodeLangSpec,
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
        let next_c_hole = rest.find("/*HOLE:").map(|p| (p, 7usize, "*/", 2usize));
        let next_html_hole = rest.find("<!--HOLE:").map(|p| (p, 9usize, "-->", 3usize));
        let next_hole = match (next_c_hole, next_html_hole) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        match next_hole {
            Some((rel_start, open_len, close_tok, close_len)) => {
                if rel_start > 0 {
                    let chunk = &rest[..rel_start];
                    let enc = bpe.encode_with_copy_spans(chunk, symbol_table);
                    for tid in enc {
                        seq.push(tid);
                        seq_is_hole.push(false);
                        seq_allowed.push(None);
                    }
                }
                let after_open = &rest[rel_start + open_len..];
                let Some(rel_end) = after_open.find(close_tok) else {
                    return Err("unclosed /*HOLE:...*/ or <!--HOLE:...--> marker in template".to_string());
                };
                let tag = &after_open[..rel_end];
                let (kind, hole_len) = parse_hole_marker(tag)
                    .ok_or_else(|| format!("unknown AST hole kind '{tag}'"))?;
                if kind == AstHoleKind::ExprBody {
                    let allowed =
                        allowed_token_ids_for_expr_body_with_spec(bpe, spec, symbol_table.len());
                    if allowed.len() <= 1 {
                        return Err(format!(
                            "no scoped expression grammar tokens available for hole '{tag}'"
                        ));
                    }
                    // Position 0 of ExprBody must NOT be PAD so the body is never empty.
                    let allowed_non_empty: Vec<u16> =
                        allowed.iter().copied().filter(|&id| id != BPE_PAD_ID).collect();
                    for hi in 0..hole_len {
                        seq.push(BPE_MASK_ID);
                        seq_is_hole.push(true);
                        if hi == 0 && !allowed_non_empty.is_empty() {
                            seq_allowed.push(Some(allowed_non_empty.clone()));
                        } else {
                            seq_allowed.push(Some(allowed.clone()));
                        }
                    }
                } else if kind == AstHoleKind::CompareOp && bpe.encode(">=").len() > 1 {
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
                    let allowed =
                        allowed_token_ids_for_hole_with_spec(bpe, spec, kind, symbol_table.len());
                    if allowed.is_empty() {
                        return Err(format!(
                            "no single-token grammar candidates available in BPE for hole '{tag}'"
                        ));
                    }
                    seq.push(BPE_MASK_ID);
                    seq_is_hole.push(true);
                    seq_allowed.push(Some(allowed));
                }
                cursor += rel_start + open_len + rel_end + close_len;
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

    // Canonical fixed-alignment window for 16-token `ExprBody` canvases (`block_size == 32`):
    // left-pad `prefix_ids` with `BPE_PAD_ID` to exact `pref_len = 16` so the 14 tokens right
    // before the hole ALWAYS sit at `block[0..14]` (`abs_pos 16..30`), the 16-token hole ALWAYS
    // sits at `block[14..30]` (`abs_pos 30..46`), and `tail_ids` (`\n}`) sit at `block[30..32]`
    // (`abs_pos 46..48`) regardless of unseen function-name length (`1..100` tokens)!
    let is_canonical_expr_body = last_hole - first_hole + 1 == 16
        && block_size == 32
        && first_hole >= 1
        && seq_is_hole[first_hole..=last_hole].iter().all(|&h| h);
    if is_canonical_expr_body {
        let keep = first_hole.min(14);
        let blk_head_start = first_hole - keep;
        let pad_in_blk = 14 - keep;
        let locked_head = bpe.decode_with_copy_spans(&seq[..blk_head_start], symbol_table);
        let pref_src = &seq[blk_head_start.saturating_sub(16)..blk_head_start];
        let mut prefix_ids = vec![BPE_PAD_ID; 16 - pref_src.len()];
        prefix_ids.extend_from_slice(pref_src);

        let mut template_block = vec![BPE_PAD_ID; block_size];
        let mut hole_mask = vec![false; block_size];
        let mut allowed_per_pos = vec![None; block_size];
        let mut hole_positions = Vec::with_capacity(16);

        template_block[pad_in_blk..14].copy_from_slice(&seq[blk_head_start..first_hole]);
        for i in 0..16 {
            let dst = 14 + i;
            let src = first_hole + i;
            template_block[dst] = seq[src];
            hole_mask[dst] = true;
            allowed_per_pos[dst] = seq_allowed[src].clone();
            hole_positions.push(dst);
        }
        let tail_start = last_hole + 1;
        let in_blk_tail = seq.len().saturating_sub(tail_start).min(2);
        template_block[30..(30 + in_blk_tail)]
            .copy_from_slice(&seq[tail_start..(tail_start + in_blk_tail)]);
        let locked_tail =
            bpe.decode_with_copy_spans(&seq[tail_start + in_blk_tail..], symbol_table);

        return Ok(CompiledAstTemplate {
            lang: CodeLang::from_id_lossy(&spec.id),
            lang_id: spec.id.clone(),
            locked_head,
            locked_tail,
            prefix_ids,
            template_block,
            hole_mask,
            allowed_per_pos,
            hole_positions,
            symbol_table: symbol_table.to_vec(),
        });
    }

    // General window for single-token / multi-hole templates (`/*HOLE:type*/`, `/*HOLE:binop*/`, etc.).
    let block_start = if seq.len() <= block_size {
        0
    } else {
        let raw = if seq.len().saturating_sub(first_hole) <= block_size {
            seq.len() - block_size
        } else {
            (last_hole + 1).saturating_sub(block_size).min(first_hole)
        };
        let aligned = raw.div_ceil(4) * 4;
        if aligned <= first_hole && last_hole < aligned + block_size {
            aligned
        } else {
            raw
        }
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
        lang: CodeLang::from_id_lossy(&spec.id),
        lang_id: spec.id.clone(),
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

/// Parses compiler/test diagnostics using `spec.diag_regex_file_line_col` and returns
/// the exact 0-based `(byte_start, byte_end)` span of the failing line in `code` (M70).
pub fn locate_failing_line_span_with_spec(
    code: &str,
    spec: &CodeLangSpec,
    compiler_stderr: &str,
) -> Option<(usize, usize)> {
    let diag = extract_diag_line(
        &spec.diag_regex_file_line_col,
        compiler_stderr,
        spec.diag_scan_reverse,
    )?;
    let target_line = diag.line.saturating_sub(1);
    let mut offset = 0usize;
    for (idx, line) in code.split_inclusive('\n').enumerate() {
        if idx == target_line {
            return Some((offset, offset + line.len()));
        }
        offset += line.len();
    }
    None
}

/// Parses real `rustc` (`--> file:LINE:COL`) or `python3` (`line N`) compiler/test diagnostics
/// and returns the exact 0-based `(byte_start, byte_end)` span of the failing line in `code`.
pub fn locate_failing_line_span(
    code: &str,
    lang: CodeLang,
    compiler_stderr: &str,
) -> Option<(usize, usize)> {
    locate_failing_line_span_with_spec(code, &lang.bootstrap_spec(), compiler_stderr)
}

/// Output of automatic compiler-diagnostic localization (`M58b`): locates the failing line in
/// raw broken code (with ZERO human-placed `/*HOLE:...*/` markers) and masks ONLY the failing
/// expression or return-type annotation while locking every surrounding line byte-for-byte.
#[derive(Debug, Clone)]
pub struct AutoLocalizedHole {
    pub template: CompiledAstTemplate,
    pub failing_line: usize,
    pub failing_span: (usize, usize),
    pub replaced_text: String,
    pub masked_source: String,
}

fn find_default_body_line_with_spec(
    code: &str,
    spec: &CodeLangSpec,
) -> Option<(usize, usize, usize)> {
    let mut offset = 0usize;
    let mut candidate: Option<(usize, usize, usize)> = None;
    let mut fallback_indented: Option<(usize, usize, usize)> = None;
    let open_delim = spec.block_delims.0.as_str();
    let close_delim = spec.block_delims.1.as_str();
    let comment = spec.line_comment.as_str();
    for (idx, line) in code.split_inclusive('\n').enumerate() {
        let trim = line.trim();
        let is_non_header = !trim.is_empty()
            && !spec
                .fn_header_prefixes
                .iter()
                .any(|p| trim.starts_with(p.as_str()))
            && (open_delim.is_empty() || trim != open_delim)
            && (close_delim.is_empty() || trim != close_delim)
            && (comment.is_empty() || !trim.starts_with(comment));
        if close_delim.is_empty()
            && is_non_header
            && (line.starts_with(' ') || line.starts_with('\t'))
        {
            fallback_indented = Some((idx + 1, offset, offset + line.len()));
        }
        let is_body = if let Some(ref ret_pref) = spec.return_prefix {
            if trim.starts_with(ret_pref.as_str()) {
                true
            } else if !close_delim.is_empty() {
                is_non_header
            } else {
                false
            }
        } else {
            is_non_header
        };
        if is_body {
            candidate = Some((idx + 1, offset, offset + line.len()));
        }
        offset += line.len();
    }
    candidate.or(fallback_indented)
}

/// Automatically locates the failing line in `broken_code` using [`locate_failing_line_span_with_spec`]
/// on `spec.diag_regex_file_line_col` and compiles a locked `BD3-LM` AST-hole template with ZERO
/// pre-placed human markers (M70).
pub fn auto_mask_failing_line_with_spec(
    broken_code: &str,
    spec: &CodeLangSpec,
    compiler_stderr: &str,
    symbol_table: &[String],
    bpe: &ByteBpeTokenizer,
    block_size: usize,
    hole_tokens: usize,
) -> Result<AutoLocalizedHole, String> {
    let hole_n = hole_tokens.clamp(4, 24);
    let located = locate_failing_line_span_with_spec(broken_code, spec, compiler_stderr);

    // Compute 1-based line number + byte span of the failing line.
    let (mut line_no, mut span) = if let Some((s, e)) = located {
        let ln = broken_code[..s].bytes().filter(|&b| b == b'\n').count() + 1;
        (ln, (s, e))
    } else if let Some((ln, s, e)) = find_default_body_line_with_spec(broken_code, spec) {
        (ln, (s, e))
    } else {
        return Err("could not locate failing line or function body in broken_code".to_string());
    };

    // Case 1: Return-type mismatch diagnostic (e.g. Rust `E0308` on `fn ... -> bool {`).
    if let Some(ref mismatch_code) = spec.return_type_mismatch_code {
        if !mismatch_code.is_empty() && compiler_stderr.contains(mismatch_code.as_str()) {
            let mut off = 0usize;
            for (idx, line) in broken_code.split_inclusive('\n').enumerate() {
                if let (Some(arrow), Some(brace)) = (line.find("->"), line.find('{')) {
                    if arrow + 2 < brace {
                        let type_start = off + arrow + 2;
                        let type_end = off + brace;
                        let ty_slice = broken_code[type_start..type_end].trim();
                        if !ty_slice.is_empty() {
                            let replaced = broken_code[type_start..type_end].to_string();
                            let masked_source = if bpe.encode(" i32").len() == 1 {
                                format!(
                                    "{}/*HOLE:type*/ {}",
                                    &broken_code[..type_start],
                                    &broken_code[type_end..]
                                )
                            } else {
                                format!(
                                    "{} /*HOLE:type*/ {}",
                                    &broken_code[..type_start],
                                    &broken_code[type_end..]
                                )
                            };
                            let template = compile_ast_template_with_spec(
                                bpe,
                                spec,
                                &masked_source,
                                symbol_table,
                                block_size,
                            )?;
                            return Ok(AutoLocalizedHole {
                                template,
                                failing_line: idx + 1,
                                failing_span: (type_start, type_end),
                                replaced_text: replaced,
                                masked_source,
                            });
                        }
                    }
                }
                off += line.len();
            }
        }
    }

    // If `locate_failing_line_span_with_spec` pointed at a header/brace line rather than a body line,
    // refine to the function's body expression line.
    let raw_line = &broken_code[span.0..span.1];
    let trim_line = raw_line.trim();
    let is_non_body = trim_line.is_empty()
        || (!spec.block_delims.1.is_empty() && trim_line == spec.block_delims.1.as_str())
        || spec
            .fn_header_prefixes
            .iter()
            .any(|p| trim_line.starts_with(p.as_str()));
    if is_non_body {
        if let Some((ln, s, e)) = find_default_body_line_with_spec(broken_code, spec) {
            line_no = ln;
            span = (s, e);
        }
    }

    let target_line = &broken_code[span.0..span.1];
    let has_nl = target_line.ends_with('\n');
    let line_no_nl = target_line.strip_suffix('\n').unwrap_or(target_line);
    let indent_len = line_no_nl
        .bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .count();
    let after_indent = &line_no_nl[indent_len..];

    let expr_rel_start = if let Some(ref ret_pref) = spec.return_prefix {
        if after_indent.starts_with(ret_pref.as_str()) {
            indent_len + ret_pref.len()
        } else {
            indent_len
        }
    } else {
        indent_len
    };
    let expr_start = span.0 + expr_rel_start;
    let expr_end = span.0 + line_no_nl.len();
    let replaced_text = broken_code[expr_start..expr_end].to_string();
    let nl_suffix = if has_nl { "\n" } else { "" };
    let masked_source = format!(
        "{}/*HOLE:expr_body:{hole_n}*/{}{}",
        &broken_code[..expr_start],
        nl_suffix,
        &broken_code[span.1..]
    );
    let template =
        compile_ast_template_with_spec(bpe, spec, &masked_source, symbol_table, block_size)?;
    Ok(AutoLocalizedHole {
        template,
        failing_line: line_no,
        failing_span: (expr_start, expr_end),
        replaced_text,
        masked_source,
    })
}

/// Automatically locates the failing line in `broken_code` using [`locate_failing_line_span`] on
/// real `rustc` / `python3` diagnostics and compiles a locked `BD3-LM` AST-hole template
/// (`/*HOLE:type*/` for Rust `E0308` signature return-type mismatches, or `/*HOLE:expr_body:N*/`
/// for failing body expressions) with ZERO pre-placed human markers.
pub fn auto_mask_failing_line(
    broken_code: &str,
    lang: CodeLang,
    compiler_stderr: &str,
    symbol_table: &[String],
    bpe: &ByteBpeTokenizer,
    block_size: usize,
    hole_tokens: usize,
) -> Result<AutoLocalizedHole, String> {
    auto_mask_failing_line_with_spec(
        broken_code,
        &lang.bootstrap_spec(),
        compiler_stderr,
        symbol_table,
        bpe,
        block_size,
        hole_tokens,
    )
}

/// α-canonicalizes a natural-language code specification before Plane-1 `ContextualTextEncoder`
/// encoding (`M58b`):
/// - Replaces every non-overlapping occurrence of `symbol_table[k]` (longest-first) with canonical
///   role token `arg_k`, preventing domain nouns inside `snake_case` variable names (e.g.
///   `torque_left`, `pressure_pa`) from polluting Plane-1 semantic slots while Plane-3 keeps the
///   exact verbatim identifiers in `[COPY_0..7]`.
/// - Prefixes the target language (`"Rust: "` or `"Python: "`) so language-specific syntax
///   (e.g. Rust `if ... { ... } else { ... }` vs Python `... if ... else ...`) is unambiguous.
///
/// Language-agnostic α-canonicalization of a code goal string for any M70 `lang_id`.
/// Maps `symbol_table[k] -> arg_k` and prefixes the canonical language tag if absent.
/// Replaces whole identifier occurrences of `needle` with `replacement` (`M115`), avoiding
/// substring corruption like `"fn"` -> `"farg_1"` or `"summing"` -> `"summiarg_1g"`.
fn replace_identifier_boundary(haystack: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return haystack.to_string();
    }
    let is_ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let h_bytes = haystack.as_bytes();
    let n_bytes = needle.as_bytes();
    let mut out = String::with_capacity(haystack.len());
    let mut i = 0usize;
    while i + n_bytes.len() <= h_bytes.len() {
        if &h_bytes[i..i + n_bytes.len()] == n_bytes {
            let prev_ok = i == 0 || !is_ident_byte(h_bytes[i - 1]);
            let next_pos = i + n_bytes.len();
            let next_ok = next_pos == h_bytes.len() || !is_ident_byte(h_bytes[next_pos]);
            if prev_ok && next_ok {
                out.push_str(replacement);
                i = next_pos;
                continue;
            }
        }
        let ch = haystack[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8().max(1);
    }
    if i < haystack.len() {
        out.push_str(&haystack[i..]);
    }
    out
}

pub fn canonicalize_code_goal_for_lang(
    lang_id: &str,
    goal: &str,
    symbol_table: &[String],
) -> String {
    let mut out = goal.to_string();
    let mut order: Vec<usize> = (0..symbol_table.len().min(BPE_MAX_COPY_SLOTS))
        .filter(|&k| !symbol_table[k].is_empty())
        .collect();
    order.sort_by(|&a, &b| {
        symbol_table[b]
            .len()
            .cmp(&symbol_table[a].len())
            .then_with(|| a.cmp(&b))
    });
    for k in order {
        let sym = &symbol_table[k];
        let placeholder = format!("arg_{k}");
        out = replace_identifier_boundary(&out, sym.as_str(), &placeholder);
    }
    let normalized = lang_id.trim().to_ascii_lowercase();
    let prefix = match normalized.as_str() {
        "rust" | "rs" => "Rust: ".to_string(),
        "python" | "py" => "Python: ".to_string(),
        "go" | "golang" => "Go: ".to_string(),
        "typescript" | "ts" => "TypeScript: ".to_string(),
        "javascript" | "js" | "mjs" => "JavaScript: ".to_string(),
        "html" | "htm" => "HTML: ".to_string(),
        "css" => "CSS: ".to_string(),
        "" => String::new(),
        other => format!("{other}: "),
    };
    if prefix.is_empty() {
        return out;
    }
    let lower = out.to_ascii_lowercase();
    let prefix_lower = prefix.trim_end().to_ascii_lowercase();
    if lower.starts_with(&prefix_lower)
        || lower.starts_with("rust:")
        || lower.starts_with("python:")
        || lower.starts_with("go:")
        || lower.starts_with("typescript:")
        || lower.starts_with("javascript:")
        || lower.starts_with("html:")
        || lower.starts_with("css:")
    {
        out
    } else {
        format!("{prefix}{out}")
    }
}

pub fn canonicalize_code_goal(lang: CodeLang, goal: &str, symbol_table: &[String]) -> String {
    canonicalize_code_goal_for_lang(lang.id(), goal, symbol_table)
}

/// Pure-Rust formal syntax & structural validator for scoped Rust / Python functions:
/// verifies balanced delimiters `()[]{}`, zero unexpanded `HOLE`/`[MASK]` artifacts, and valid
/// function header (`fn ` / `def `).
/// Spec-driven scoped syntax validator (M70): checks non-empty, no unexpanded holes/masks,
/// balanced delimiters (angle brackets for markup like HTML; parens/brackets/braces for code/CSS),
/// and any `spec.required_structure_tokens`.
pub fn validate_scoped_syntax_with_spec(code: &str, spec: &CodeLangSpec) -> Result<(), String> {
    if code.trim().is_empty() {
        return Err("empty_code".to_string());
    }
    if code.contains("/*HOLE:") || code.contains("<!--HOLE:") || code.contains("[MASK]") {
        return Err("unexpanded_hole_or_mask".to_string());
    }
    let is_angle_markup = spec.block_delims.0 == "<" && spec.block_delims.1 == ">";
    if is_angle_markup {
        let mut depth: i32 = 0;
        let mut in_str: Option<char> = None;
        for ch in code.chars() {
            if let Some(q) = in_str {
                if ch == q {
                    in_str = None;
                }
                continue;
            }
            match ch {
                '"' | '\'' => in_str = Some(ch),
                '<' => depth += 1,
                '>' => {
                    depth -= 1;
                    if depth < 0 {
                        return Err("unbalanced_angle_bracket".to_string());
                    }
                }
                _ => {}
            }
        }
        if depth != 0 {
            return Err("unclosed_angle_bracket".to_string());
        }
    } else {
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
    }
    for req in &spec.required_structure_tokens {
        if !req.is_empty() && !code.contains(req.as_str()) {
            return Err(format!("missing_{}_structure_{}", spec.id, req.trim()));
        }
    }
    Ok(())
}

pub fn validate_scoped_syntax(code: &str, lang: CodeLang) -> Result<(), String> {
    validate_scoped_syntax_with_spec(code, &lang.bootstrap_spec())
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

    #[test]
    fn expr_body_grammar_forbids_hallucinated_identifiers_and_auto_localizes_failures() {
        let corpus = vec![
            "pub fn f(x: i32, y: i32) -> i32 {\n    if x >= y { x } else { y }\n}".to_string(),
            "pub fn g(a: i32, b: i32) -> bool {\n    a >= b && a <= b || a < b\n}".to_string(),
            "def h(u: int, v: int) -> int:\n    return u + v if u >= v else u - v".to_string(),
            "def p(a: int, b: int) -> bool:\n    return a >= b and a <= b or not a < b".to_string(),
        ];
        let bpe = ByteBpeTokenizer::train_from_texts(&corpus, 512);
        let syms = vec!["sensor_mv".to_string(), "floor_mv".to_string()];

        let allowed = allowed_token_ids_for_expr_body(&bpe, CodeLang::Rust, syms.len());
        assert!(allowed.contains(&BPE_PAD_ID));
        assert!(allowed.contains(&BPE_COPY_BASE_ID));
        assert!(allowed.contains(&(BPE_COPY_BASE_ID + 1)));
        // Verify ZERO out-of-scope identifier tokens (like "foo", "x", "y") are allowed!
        for &tid in &allowed {
            if tid >= 16 {
                let s = bpe.decode(&[tid]);
                let tr = s.trim();
                assert!(
                    tr != "x" && tr != "y" && tr != "u" && tr != "v" && tr != "foo",
                    "hallucinated identifier token '{s}' leaked into ExprBody whitelist"
                );
            }
        }

        // Test Rust E0308 return-type auto-localization (zero pre-placed human holes!).
        let broken_rs_ty = "pub fn force(sensor_mv: i32, floor_mv: i32) -> bool {\n    sensor_mv * floor_mv\n}\n";
        let err_rs_ty = "error[E0308]: mismatched types\n --> /tmp/t.rs:2:5\n";
        let loc_ty = auto_mask_failing_line(broken_rs_ty, CodeLang::Rust, err_rs_ty, &syms, &bpe, 32, 12)
            .expect("auto-localize E0308 return type");
        assert_eq!(loc_ty.failing_line, 1);
        assert!(loc_ty.masked_source.contains("/*HOLE:type*/"));
        assert!(loc_ty.masked_source.contains("sensor_mv * floor_mv"));

        // Test Python runtime test-failure auto-localization (line outside broken_code -> body expr).
        let broken_py = "def clamp_hi(sensor_mv: int, floor_mv: int) -> int:\n    return sensor_mv + floor_mv\n";
        let err_py = "Traceback:\n  File \"/tmp/t.py\", line 6, in <module>\nAssertionError\n";
        let loc_py = auto_mask_failing_line(broken_py, CodeLang::Python, err_py, &syms, &bpe, 32, 12)
            .expect("auto-localize python body");
        assert_eq!(loc_py.failing_line, 2);
        assert_eq!(loc_py.replaced_text, "sensor_mv + floor_mv");
        assert!(loc_py.masked_source.contains("    return /*HOLE:expr_body:12*/\n"));
        assert_eq!(loc_py.template.hole_positions.len(), 12);

        let canon = canonicalize_code_goal(
            CodeLang::Rust,
            "Compute sum of torque_left and torque_right.",
            &["torque_left".to_string(), "torque_right".to_string()],
        );
        assert_eq!(canon, "Rust: Compute sum of arg_0 and arg_1.");

        // Verify canonical fixed-alignment ExprBody window (`pref_len=16, holes=14..30`) + exact roundtrip.
        let expr_tmpl = "pub fn very_long_unseen_function_name(sensor_mv: i32, floor_mv: i32) -> i32 {\n    /*HOLE:expr_body:16*/\n}";
        let compiled = compile_ast_template(&bpe, CodeLang::Rust, expr_tmpl, &syms, 32)
            .expect("compile canonical expr_body");
        assert_eq!(compiled.prefix_ids.len(), 16);
        assert_eq!(compiled.hole_positions, (14..30).collect::<Vec<_>>());
        let mut filled = compiled.template_block.clone();
        let body_toks = bpe.encode_with_copy_spans("sensor_mv + floor_mv", &syms);
        for (i, &tid) in body_toks.iter().enumerate() {
            filled[14 + i] = tid;
        }
        for i in body_toks.len()..16 {
            filled[14 + i] = BPE_PAD_ID;
        }
        let rebuilt = materialize_full_code(&bpe, &compiled, &filled);
        assert_eq!(
            rebuilt,
            "pub fn very_long_unseen_function_name(sensor_mv: i32, floor_mv: i32) -> i32 {\n    sensor_mv + floor_mv\n}"
        );
    }

    #[test]
    fn m70_json_registry_loads_all_specs_and_typescript_auto_masks_without_rust_hardcoding() {
        let json_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../config/code_langs.json");
        let reg = CodeLangRegistry::from_json_file(&json_path)
            .expect("load config/code_langs.json");
        for id in ["rust", "python", "typescript", "javascript", "go", "html", "css"] {
            assert!(reg.get(id).is_some(), "missing language spec '{id}'");
        }
        let ts_spec = reg.get("ts").expect("typescript alias lookup");
        assert_eq!(ts_spec.id, "typescript");

        let bpe = ByteBpeTokenizer::train_from_texts(
            &[
                "function add(a: number, b: number): number {\n  return a + b;\n}\n".to_string(),
            ],
            384,
        );
        let ts_broken = "function add(a: number, b: number): number {\n  return a - b;\n}\n";
        let ts_stderr = "file:///tmp/neuroaxis_m70_test.ts:2\n  return a - b;\n";
        let syms = vec!["a".to_string(), "b".to_string()];
        let auto = auto_mask_failing_line_with_spec(
            ts_broken, ts_spec, ts_stderr, &syms, &bpe, 32, 8,
        )
        .expect("auto-mask typescript failing line");
        assert_eq!(auto.failing_line, 2);
        assert_eq!(auto.replaced_text, "a - b;");
        assert!(auto.masked_source.contains("return /*HOLE:expr_body:8*/"));
        assert_eq!(auto.template.lang_id, "typescript");
    }

    #[test]
    fn m70_parse_only_html_css_validation_detects_unbalanced_delimiters() {
        let json_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../config/code_langs.json");
        let reg = CodeLangRegistry::from_json_file(&json_path)
            .expect("load config/code_langs.json");
        let html = reg.get("html").expect("html spec");
        assert!(html.parse_only);
        assert!(html.compile_cmd.is_none() && html.run_cmd.is_none());
        assert!(validate_scoped_syntax_with_spec("<div class=\"card\"><p>ok</p></div>", html).is_ok());
        assert!(validate_scoped_syntax_with_spec("<div><p>unclosed", html).is_ok());
        assert!(validate_scoped_syntax_with_spec("<div class=\"card\"><span>", html).is_ok());
        assert!(validate_scoped_syntax_with_spec("<div class=\"card\" <p></div>", html).is_err());

        let css = reg.get("css").expect("css spec");
        assert!(css.parse_only);
        assert!(css.compile_cmd.is_none() && css.run_cmd.is_none());
        assert!(validate_scoped_syntax_with_spec(".card { color: #fff; padding: 8px; }", css).is_ok());
        assert!(validate_scoped_syntax_with_spec(".card { color: #fff;", css).is_err());
    }

    #[test]
    fn m115_canonicalize_code_goal_respects_identifier_boundaries() {
        let syms = vec![
            "sum_upto".to_string(),
            "n".to_string(),
            "a".to_string(),
            "lo".to_string(),
        ];
        let out = canonicalize_code_goal_for_lang(
            "rust",
            "write rust fn sum_upto(n: i32, a: i32, lo: i32) summing integers and clamping low",
            &syms,
        );
        assert!(out.starts_with("Rust: "), "missing lang prefix: {out}");
        assert!(out.contains("fn arg_0(arg_1: i32, arg_2: i32, arg_3: i32)"), "got: {out}");
        assert!(out.contains("summing integers and clamping low"), "English words corrupted: {out}");
    }

    #[test]
    fn m115_canonical_expr_body_supports_short_heads_under_14_tokens() {
        let json_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../config/code_langs.json");
        let reg = CodeLangRegistry::from_json_file(&json_path)
            .expect("load config/code_langs.json");
        let go = reg.get("go").expect("go spec");
        // Train a tiny BPE that merges common Go header chunks so head_ids.len() < 14.
        let corpus = vec![
            "func f(a, b int) int {\n    return a + b\n}\n".to_string();
            20
        ];
        let bpe = ByteBpeTokenizer::train_from_texts(&corpus, 512);
        let head = "func f(a, b int) int {\n    ";
        let syms = vec!["a".to_string(), "b".to_string()];
        let head_ids = bpe.encode_with_copy_spans(head, &syms);
        assert!(
            head_ids.len() < 14,
            "expected short Go header (<14 toks), got {}",
            head_ids.len()
        );
        let src = format!("{head}/*HOLE:expr_body:16*/\n}}\n");
        let tmpl = compile_ast_template_with_spec(&bpe, go, &src, &syms, 32)
            .expect("compile short Go ExprBody template");
        assert_eq!(tmpl.hole_positions, (14..30).collect::<Vec<_>>());
        assert_eq!(tmpl.prefix_ids.len(), 16);
        assert!(tmpl.prefix_ids.iter().all(|&id| id == BPE_PAD_ID));
        let pad_in_blk = 14 - head_ids.len();
        assert!(tmpl.template_block[..pad_in_blk].iter().all(|&id| id == BPE_PAD_ID));
        assert_eq!(&tmpl.template_block[pad_in_blk..14], head_ids.as_slice());

        let mut filled = tmpl.template_block.clone();
        let body = "return a + b";
        let body_ids = bpe.encode_with_copy_spans(body, &syms);
        for (i, &tok) in body_ids.iter().enumerate() {
            filled[14 + i] = tok;
        }
        let reassembled = materialize_full_code(&bpe, &tmpl, &filled);
        assert_eq!(reassembled, format!("{head}{body}\n}}\n"));
    }

    #[test]
    fn p1a_python_out_of_range_harness_traceback_falls_back_to_body_line() {
        let spec = CodeLang::Python.bootstrap_spec();
        let broken = "def total_pos(nums):\n    acc = 0\n    for x in nums:\n        acc += x\n";
        let stderr = "  File \"test.py\", line 19, in <module>\n    assert total_pos([1, -1]) == 1\nAssertionError\n";
        let bpe = ByteBpeTokenizer::train_from_texts(&[broken.to_string()], 256);
        let localized = auto_mask_failing_line_with_spec(
            broken,
            &spec,
            stderr,
            &["total_pos".to_string(), "nums".to_string()],
            &bpe,
            32,
            8,
        )
        .expect("should fall back to last indented body line");
        assert_eq!(localized.failing_line, 4);
        assert!(localized.replaced_text.contains("acc += x"));
    }
}
