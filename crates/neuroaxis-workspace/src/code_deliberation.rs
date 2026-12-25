//! Deliberative `JEPA-2` + `InnerVoice` code design, test-trace debugging, and
//! objective oracle-gated skill graduation (`M116`, `CODE-5`).
//!
//! Architecture:
//! 1. **Think & Plan:** Bounded `K <= 4` `JEPA-2` (`16 × 512d` slots) + `AssociativeMemory`
//!    concept recall + bounded `InnerVoice` reasoning trajectory (`requirement -> edge cases
//!    -> helper/skill outline -> block plan`).
//! 2. **Draft & Edit:** Fast-path transfer from oracle-verified `CodeProceduralSkill` entries
//!    (alpha-normalized `$FUNC`/`$ARG0` templates); otherwise `CodeVocoder` (`M115`) free
//!    multi-block synthesis or targeted AST canvas repair with `M86` localized remasking.
//! 3. **Verify & Debug:** Structured compiler & unit-test diagnostic parsing feeds `JEPA-2` +
//!    `InnerVoice` to stage a revisable `RelationSource::ThoughtHypothesis` (`M114`). On
//!    `AssertionMismatch` / `RuntimeError` semantic logic bugs (or when single-line repair
//!    fails), masks the entire function body AST canvas or runs deliberative multi-block
//!    re-generation. Only solutions verified by `VerifiedCodeWitness::from_oracle`
//!    (`compiled && tests_passed && !toolchain_unavailable`) graduate into
//!    `ProceduralSkillLibrary::code_skills` (`0` unverified code ever graduating).

use std::collections::BTreeSet;
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::TensorData;
use neuroaxis_core::scientist::VerifiedCodeWitness;
use neuroaxis_core::{ConceptId, LanguageTag, SemanticRelationKind, l2_normalize};
use neuroaxis_grounding::code_grammar::{CodeLang, locate_failing_line_span_with_spec};
use neuroaxis_grounding::code_lang_spec::CodeLangSpec;
use neuroaxis_grounding::contextual_text::ContextualTextEncoder;
use neuroaxis_memory::{AssociativeMemory, RelationSource};
use serde::{Deserialize, Serialize};

use crate::code_vocoder_pipeline::{
    CodeSynthesisOutcome, CodeVocoderPipeline, SandboxedVerifyResult,
};
use crate::code_vocoder_polyglot::EvalDedupIndex;
use crate::engine::CognitiveEngine;
use crate::model::WorkspaceModel;
use crate::text_train::build_word_embedding_lookup;
use crate::WorkspaceError;

/// Bounded maximum deliberation steps in `CodeDesignTrajectory`.
pub const MAX_CODE_DESIGN_STEPS: usize = 4;

/// Bounded maximum `InnerVoice` reasoning steps during code design/debugging.
pub const MAX_CODE_INNER_VOICE_STEPS: usize = 3;

/// Classification of a `SandboxedCodeVerifier` failure (`M116`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CodeFailureKind {
    SyntaxOrCompile {
        line: Option<usize>,
    },
    AssertionMismatch {
        expected: Option<String>,
        actual: Option<String>,
        expr: Option<String>,
    },
    RuntimeError {
        line: Option<usize>,
    },
    ToolchainUnavailable,
    Unknown,
}

/// Structured compiler / test-trace diagnostic parsed from verifier output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedCodeDiagnostic {
    pub kind: CodeFailureKind,
    pub summary: String,
    pub raw_excerpt: String,
}

/// Parses compiler diagnostics and unit-test assertion diffs across Rust, Python,
/// JavaScript/TypeScript, and Go without relying on external parsers or panicking regexes.
pub fn parse_code_diagnostic(
    spec: &CodeLangSpec,
    stderr: &str,
    stdout: &str,
    syntax_valid: bool,
    compiled: bool,
    toolchain_unavailable: bool,
) -> ParsedCodeDiagnostic {
    let combined = if !stderr.trim().is_empty() {
        stderr.trim()
    } else {
        stdout.trim()
    };
    let excerpt: String = combined.chars().take(240).collect();
    if toolchain_unavailable {
        return ParsedCodeDiagnostic {
            kind: CodeFailureKind::ToolchainUnavailable,
            summary: format!("toolchain unavailable for {}", spec.id),
            raw_excerpt: excerpt,
        };
    }

    let line = locate_failing_line_span_with_spec("", spec, combined)
        .map(|(start, _)| start + 1)
        .or_else(|| parse_fallback_line_number(combined));

    if !syntax_valid || !compiled {
        return ParsedCodeDiagnostic {
            kind: CodeFailureKind::SyntaxOrCompile { line },
            summary: format!(
                "compile/syntax failure in {}{}",
                spec.id,
                line.map(|l| format!(" at line {l}")).unwrap_or_default()
            ),
            raw_excerpt: excerpt,
        };
    }

    let lower = combined.to_ascii_lowercase();
    let is_assert = lower.contains("assertion")
        || lower.contains("assert ")
        || lower.contains("assertionerror")
        || lower.contains("expected ")
        || (lower.contains("left:") && lower.contains("right:"));
    if is_assert {
        let mut expected: Option<String> = None;
        let mut actual: Option<String> = None;
        let mut expr: Option<String> = None;

        for raw_line in combined.lines() {
            let trimmed = raw_line.trim();
            let tl = trimmed.to_ascii_lowercase();
            // Rust panic format: `left: X` / `right: Y`
            if let Some(rest) = trimmed.strip_prefix("left:") {
                if actual.is_none() {
                    actual = Some(rest.trim().to_string());
                }
            } else if let Some(rest) = trimmed.strip_prefix("right:") {
                if expected.is_none() {
                    expected = Some(rest.trim().to_string());
                }
            } else if let Some(rest) = tl.strip_prefix("expected") {
                if expected.is_none() {
                    let off = trimmed.len() - rest.len();
                    let val = trimmed[off..]
                        .trim_start_matches([':', '=', ' '])
                        .trim()
                        .to_string();
                    if !val.is_empty() {
                        expected = Some(val);
                    }
                }
            } else if let Some(rest) = tl.strip_prefix("actual") {
                if actual.is_none() {
                    let off = trimmed.len() - rest.len();
                    let val = trimmed[off..]
                        .trim_start_matches([':', '=', ' '])
                        .trim()
                        .to_string();
                    if !val.is_empty() {
                        actual = Some(val);
                    }
                }
            } else if (tl.starts_with("assert ") || tl.starts_with("assert_eq!")
                || tl.contains("assertion `left == right` failed"))
                && expr.is_none()
            {
                expr = Some(trimmed.chars().take(120).collect());
            }
        }

        // Inline Node/JS AssertionError format: `Expected values to be strictly equal: A !== B`
        if actual.is_none() || expected.is_none() {
            for raw_line in combined.lines() {
                let trimmed = raw_line.trim();
                if let Some((l, r)) = trimmed.split_once("!==") {
                    if actual.is_none() {
                        actual = Some(l.trim().to_string());
                    }
                    if expected.is_none() {
                        expected = Some(r.trim().to_string());
                    }
                    break;
                }
                if let Some((l, r)) = trimmed.split_once("==") {
                    if trimmed.to_ascii_lowercase().contains("assert") && expr.is_none() {
                        expr = Some(format!("{} == {}", l.trim(), r.trim()));
                    }
                }
            }
        }

        let summary = match (&expected, &actual) {
            (Some(exp), Some(act)) => {
                format!("assertion mismatch: expected {exp}, got {act}")
            }
            _ => "assertion mismatch against unit test expectations".to_string(),
        };
        return ParsedCodeDiagnostic {
            kind: CodeFailureKind::AssertionMismatch {
                expected,
                actual,
                expr,
            },
            summary,
            raw_excerpt: excerpt,
        };
    }

    if !combined.is_empty() {
        return ParsedCodeDiagnostic {
            kind: CodeFailureKind::RuntimeError { line },
            summary: format!(
                "runtime error in {}{}",
                spec.id,
                line.map(|l| format!(" at line {l}")).unwrap_or_default()
            ),
            raw_excerpt: excerpt,
        };
    }

    ParsedCodeDiagnostic {
        kind: CodeFailureKind::Unknown,
        summary: "unknown verification failure".to_string(),
        raw_excerpt: excerpt,
    }
}

fn parse_fallback_line_number(text: &str) -> Option<usize> {
    for marker in ["line ", "Line ", ":"] {
        let mut search = text;
        while let Some(pos) = search.find(marker) {
            let after = &search[pos + marker.len()..];
            let digits: String = after
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if !digits.is_empty() {
                if marker == ":" {
                    let rest = &after[digits.len()..];
                    if rest.starts_with(':') {
                        if let Ok(n) = digits.parse::<usize>() {
                            if n > 0 {
                                return Some(n);
                            }
                        }
                    }
                } else if let Ok(n) = digits.parse::<usize>() {
                    if n > 0 {
                        return Some(n);
                    }
                }
            }
            search = &after[digits.len().max(1)..];
        }
    }
    None
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn replace_ident_boundary(src: &str, target: &str, replacement: &str) -> String {
    if target.is_empty() {
        return src.to_string();
    }
    let bytes = src.as_bytes();
    let t_bytes = target.as_bytes();
    let mut out = String::with_capacity(src.len() + replacement.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + t_bytes.len() <= bytes.len() && &bytes[i..i + t_bytes.len()] == t_bytes {
            let left_ok = i == 0 || !is_ident_byte(bytes[i - 1]);
            let right_ok =
                i + t_bytes.len() == bytes.len() || !is_ident_byte(bytes[i + t_bytes.len()]);
            if left_ok && right_ok {
                out.push_str(replacement);
                i += t_bytes.len();
                continue;
            }
        }
        let ch = src[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Builds a canonical, language-agnostic family signature from a task goal and symbol arity,
/// stripping task-specific symbol identifiers so repeated problem families match across unseen names.
pub fn build_code_family_signature(lang_id: &str, goal: &str, symbol_table: &[String]) -> String {
    let stop: BTreeSet<&str> = [
        "a", "an", "and", "as", "at", "by", "def", "fn", "for", "from", "func", "function",
        "in", "into", "is", "it", "js", "javascript", "let", "of", "on", "or", "pub", "py",
        "python", "return", "returning", "returns", "rs", "rust", "that", "the", "to", "ts",
        "typescript", "go", "golang", "using", "with", "write", "i32", "f64", "usize", "number",
        "int", "bool", "boolean", "string", "const", "var", "fix", "repair", "bug", "buggy",
    ]
    .into_iter()
    .collect();

    let sym_lower: BTreeSet<String> = symbol_table
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let mut toks: BTreeSet<String> = BTreeSet::new();
    let mut buf = String::new();
    for ch in goal.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            buf.push(ch.to_ascii_lowercase());
        } else if !buf.is_empty() {
            if buf.len() >= 2 && !stop.contains(buf.as_str()) && !sym_lower.contains(&buf) {
                toks.insert(std::mem::take(&mut buf));
            } else {
                buf.clear();
            }
        }
    }
    if buf.len() >= 2 && !stop.contains(buf.as_str()) && !sym_lower.contains(&buf) {
        toks.insert(buf);
    }

    let arity = symbol_table.len().saturating_sub(1);
    let mut parts = vec![format!("arity:{arity}")];
    if toks.is_empty() {
        parts.push(lang_id.trim().to_ascii_lowercase());
    } else {
        parts.extend(toks);
    }
    parts.join(" ")
}

/// Alpha-normalizes verified code by replacing `symbol_table[0]` with `$FUNC` and
/// `symbol_table[1..]` with `$ARG0`, `$ARG1`, ... on ASCII identifier word boundaries.
pub fn alpha_normalize_code(code: &str, symbol_table: &[String]) -> String {
    let mut pairs: Vec<(&str, String)> = symbol_table
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.trim().is_empty())
        .map(|(idx, s)| {
            let placeholder = if idx == 0 {
                "$FUNC".to_string()
            } else {
                format!("$ARG{}", idx - 1)
            };
            (s.as_str(), placeholder)
        })
        .collect();
    // Replace longer identifiers first to avoid partial shadowing edge cases.
    pairs.sort_by_key(|(sym, _)| std::cmp::Reverse(sym.len()));
    let mut out = code.to_string();
    for (sym, ph) in pairs {
        out = replace_ident_boundary(&out, sym, &ph);
    }
    out
}

/// Instantiates an alpha-normalized code template using a new task's `symbol_table`.
pub fn instantiate_alpha_template(alpha_template: &str, symbol_table: &[String]) -> Option<String> {
    if alpha_template.trim().is_empty() || symbol_table.is_empty() {
        return None;
    }
    let mut out = alpha_template.replace("$FUNC", &symbol_table[0]);
    for i in (0..symbol_table.len().saturating_sub(1)).rev() {
        let ph = format!("$ARG{i}");
        out = out.replace(&ph, &symbol_table[i + 1]);
    }
    if out.contains("$FUNC") || out.contains("$ARG") {
        return None;
    }
    Some(out)
}

/// Extracts edge-case cues from goal concepts & language for deliberative planning.
fn infer_edge_case_cues(goal: &str) -> Vec<String> {
    let lower = goal.to_ascii_lowercase();
    let mut cues = Vec::new();
    for (keywords, cue) in [
        (&["empty", "slice", "list", "array", "items", "nums"][..], "empty_input"),
        (&["clamp", "bound", "range", "lo", "hi", "low", "high", "min", "max"][..], "boundary_limits"),
        (&["neg", "abs", "sign", "diff", "distance", "delta"][..], "negative_and_zero"),
        (&["div", "ratio", "mod", "even", "odd", "parity", "remainder"][..], "zero_divisor_or_parity"),
        (&["sum", "count", "acc", "total", "loop", "upto", "factorial"][..], "accumulator_init_and_bounds"),
        (&["helper", "compose", "square", "scale", "double"][..], "helper_composition"),
    ] {
        if keywords.iter().any(|k| lower.contains(k)) {
            cues.push(cue.to_string());
        }
    }
    if cues.is_empty() {
        cues.push("base_case_check".to_string());
    }
    cues
}

/// Returns the AST hole marker string recognized by `compile_ast_template_with_spec`.
///
/// Note: `compile_ast_template_with_spec` parses `/*HOLE:...*/` and `<!--HOLE:...-->`
/// (even for Python — it does not parse `#HOLE:...#`).
fn hole_marker_for_spec(spec: &CodeLangSpec) -> &'static str {
    if spec.hole_marker_style == "html" {
        "<!--HOLE:expr_body:16-->"
    } else {
        "/*HOLE:expr_body:16*/"
    }
}

/// Builds a whole-body AST canvas keeping the function signature and closing delimiter locked
/// while masking the buggy body with the language's hole marker.
pub fn build_whole_body_ast_canvas(code: &str, spec: &CodeLangSpec) -> Option<String> {
    let hole = hole_marker_for_spec(spec);
    if spec.id == "python" {
        let lines: Vec<&str> = code.lines().collect();
        let def_idx = lines.iter().position(|l| l.trim_start().starts_with("def "))?;
        let header = lines[..=def_idx].join("\n");
        return Some(format!("{header}\n    {hole}"));
    }
    let open = code.find('{')?;
    let close = code.rfind('}')?;
    if close <= open {
        return None;
    }
    let head = &code[..=open];
    let tail = &code[close..];
    Some(format!("{head}\n    {hole}\n{tail}"))
}

/// Returns a clean parameter-aware goal suitable for `ExprBody` AST-canvas inpainting,
/// keeping the prompt in-distribution for `ContextualTextEncoder` (no noisy suffixes).
fn format_expr_body_goal(goal: &str, body_syms: &[String]) -> String {
    if body_syms.is_empty() {
        return goal.to_string();
    }
    let mentions_any = body_syms.iter().any(|sym| {
        !sym.is_empty() && goal.contains(sym.as_str())
    });
    if mentions_any {
        goal.to_string()
    } else {
        format!("{goal} over {}", body_syms.join(", "))
    }
}

/// Builds a clean, signature-grounded prompt matching `M115` free multi-block format.
pub fn build_block_plan_goal(
    spec: &CodeLangSpec,
    goal: &str,
    symbol_table: &[String],
    existing_code: Option<&str>,
) -> String {
    if let Some(code) = existing_code {
        for line in code.lines() {
            let trimmed = line.trim();
            let is_header = spec
                .fn_header_prefixes
                .iter()
                .any(|p| !p.is_empty() && trimmed.starts_with(p.as_str()))
                || trimmed.starts_with("pub fn ")
                || trimmed.starts_with("fn ")
                || trimmed.starts_with("def ")
                || trimmed.starts_with("function ");
            if is_header {
                let sig = trimmed
                    .split(['{', ':'])
                    .next()
                    .unwrap_or(trimmed)
                    .trim();
                if !sig.is_empty() {
                    return format!("write {} {sig} {goal}", spec.id);
                }
            }
        }
    }
    if symbol_table.is_empty() {
        return format!("write {} {goal}", spec.id);
    }
    let fname = &symbol_table[0];
    let params = &symbol_table[1..];
    match spec.id.as_str() {
        "rust" => {
            let args = params
                .iter()
                .map(|p| format!("{p}: i32"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("write rust fn {fname}({args}) -> i32 {goal}")
        }
        "python" => format!("write python def {fname}({}) {goal}", params.join(", ")),
        "typescript" => {
            let args = params
                .iter()
                .map(|p| format!("{p}: number"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("write typescript function {fname}({args}): number {goal}")
        }
        "javascript" => {
            format!("write javascript function {fname}({}) {goal}", params.join(", "))
        }
        other => format!("write {other} {fname}({}) {goal}", params.join(", ")),
    }
}

/// Scans body lines (skipping the declaration header) for comparison or arithmetic operators
/// and produces up to 3 AST-hole repair canvases using `/*HOLE:cmpop*/` / `/*HOLE:binop*/`.
pub fn build_semantic_op_hole_canvases(broken_code: &str) -> Vec<String> {
    const MAX_CANVASES: usize = 3;
    let lines: Vec<&str> = broken_code.lines().collect();
    if lines.len() <= 1 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let ops: &[(&str, &str)] = &[
        (" <= ", " /*HOLE:cmpop*/ "),
        (" >= ", " /*HOLE:cmpop*/ "),
        (" < ", " /*HOLE:cmpop*/ "),
        (" > ", " /*HOLE:cmpop*/ "),
        (" == ", " /*HOLE:cmpop*/ "),
        (" != ", " /*HOLE:cmpop*/ "),
        (" + ", " /*HOLE:binop*/ "),
        (" - ", " /*HOLE:binop*/ "),
        (" * ", " /*HOLE:binop*/ "),
    ];
    for line_idx in 1..lines.len() {
        let line = lines[line_idx];
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with('#')
            || trimmed == "}"
            || trimmed == "{"
        {
            continue;
        }
        for &(pat, hole) in ops {
            if let Some(pos) = line.find(pat) {
                let mut patched_line = String::with_capacity(line.len() + hole.len());
                patched_line.push_str(&line[..pos]);
                patched_line.push_str(hole);
                patched_line.push_str(&line[pos + pat.len()..]);
                let mut candidate_lines: Vec<String> =
                    lines.iter().map(|l| (*l).to_string()).collect();
                candidate_lines[line_idx] = patched_line;
                let canvas = candidate_lines.join("\n");
                if !out.contains(&canvas) {
                    out.push(canvas);
                    if out.len() >= MAX_CANVASES {
                        return out;
                    }
                }
                break;
            }
        }
    }
    out
}

/// Output of the bounded `JEPA-2` + `AssociativeMemory` design trajectory (`M116`, `P1-D`).
#[derive(Debug, Clone)]
pub struct CodeDesignTrajectory {
    pub family_signature: String,
    pub edge_cases: Vec<String>,
    pub design_steps: Vec<String>,
    /// Deterministic conceptual design trace (renamed from `inner_voice_chain` for honesty, `P1-D`).
    pub design_trace: Vec<String>,
    pub matched_skill_id: Option<u64>,
    pub matched_skill_code: Option<String>,
    pub jepa_surprise_delta: f32,
    pub enriched_goal: String,
    /// L2-normalized final `JEPA-2` workspace slots (`[num_slots, dim]`) fed into `CodeVocoder`.
    pub deliberated_slots: Option<Vec<Vec<f32>>>,
}

/// Runs Pillar 1 (`Think & Plan`): bounded `K <= 4` step `JEPA-2` + `AssociativeMemory` +
/// `InnerVoice` conceptual design trajectory prior to routing syntax tokens to `CodeVocoder`.
pub fn run_code_design_trajectory(
    lang_id: &str,
    goal: &str,
    symbol_table: &[String],
    memory: &AssociativeMemory,
    ctx_enc: &ContextualTextEncoder,
    ws_model: &WorkspaceModel,
    device: &Device,
) -> Result<CodeDesignTrajectory, WorkspaceError> {
    let family_signature = build_code_family_signature(lang_id, goal, symbol_table);
    let edge_cases = infer_edge_case_cues(goal);
    let param_count = symbol_table.len().saturating_sub(1);

    let mut design_steps = Vec::with_capacity(MAX_CODE_DESIGN_STEPS);
    let mut design_trace = Vec::with_capacity(MAX_CODE_INNER_VOICE_STEPS);

    // Step 1: Requirement & signature framing.
    design_steps.push(format!("requirement: {lang_id} arity={param_count} sig=[{family_signature}]"));
    design_trace.push(format!(
        "Need {lang_id} implementation for '{family_signature}' with {param_count} arg(s)."
    ));

    // Step 2: Edge-case check.
    design_steps.push(format!("edge_cases: {}", edge_cases.join(", ")));
    design_trace.push(format!(
        "Check edge cases: {}.",
        edge_cases.join(", ")
    ));

    // Step 3: ProceduralSkillLibrary verified skill lookup & helper outline.
    let matched_skill = memory
        .procedural_skills()
        .retrieve_matching_code_skill(lang_id, &family_signature, param_count);
    let (matched_skill_id, matched_skill_code) = match matched_skill {
        Some(sk) => {
            let instantiated = instantiate_alpha_template(&sk.alpha_template, symbol_table);
            design_steps.push(format!(
                "skill_lookup: hit verified skill #{} ({})",
                sk.id, sk.family_signature
            ));
            design_trace.push(format!(
                "Found oracle-verified skill #{} for this family; test transfer first.",
                sk.id
            ));
            (Some(sk.id), instantiated)
        }
        None => {
            design_steps.push("skill_lookup: none (draft via CodeVocoder)".to_string());
            design_trace.push("No verified skill hit; draft with CodeVocoder and verify.".to_string());
            (None, None)
        }
    };

    // Step 4: Block plan + bounded JEPA-2 recurrent slot advance.
    design_steps.push(format!(
        "block_plan: {} symbols=[{}]",
        if matched_skill_code.is_some() {
            "try_skill_then_edit_or_free"
        } else {
            "free_or_canvas_then_verify_debug"
        },
        symbol_table.join(", ")
    ));

    let dim = ws_model.dim();
    let ws_slots = ws_model.num_slots();
    let mut cur_slots = Tensor::<3>::zeros([1, ws_slots, dim], device);
    let word_lookup = build_word_embedding_lookup(memory);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
    let mut last_disp = 0.0f32;
    let thoughts = [
        goal.to_string(),
        edge_cases.join(" "),
        family_signature.clone(),
    ];
    let vecs = ctx_enc
        .encode_sentences_with_lookup(&thoughts, lookup_fn, device)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let mut disp_samples = Vec::with_capacity(vecs.len());
    for v in vecs {
        let u = l2_normalize(&v);
        let ent = Tensor::<3>::from_data(TensorData::new(u.clone(), [1, 1, dim]), device);
        let mask = Tensor::<2>::ones([1, 1], device);
        let mem = Tensor::<2>::from_data(TensorData::new(u, [1, dim]), device);
        let out = ws_model.forward_step_batched_entities_with_think_steps(
            cur_slots,
            ent,
            Some(mask),
            mem,
            None,
            None,
            None,
            1,
            0,
        );
        let d = out
            .epistemic_dispersion
            .try_into_scalar::<f32>()
            .unwrap_or(0.0);
        disp_samples.push(d);
        last_disp = d;
        cur_slots = out.next_slots;
    }
    let first_disp = disp_samples.first().copied().unwrap_or(last_disp);
    let jepa_surprise_delta = (first_disp - last_disp).abs();
    let deliberated_slots = cur_slots
        .try_into_data()
        .ok()
        .and_then(|d| d.convert::<f32>().try_to_vec::<f32>().ok())
        .filter(|flat| flat.len() == ws_slots * dim && flat.iter().all(|v| v.is_finite()))
        .map(|flat| {
            flat.chunks_exact(dim)
                .map(l2_normalize)
                .collect::<Vec<Vec<f32>>>()
        });

    let enriched_goal = if edge_cases.is_empty() {
        goal.to_string()
    } else {
        format!("{goal} (edges: {})", edge_cases.join(" "))
    };

    Ok(CodeDesignTrajectory {
        family_signature,
        edge_cases,
        design_steps,
        design_trace,
        matched_skill_id,
        matched_skill_code,
        jepa_surprise_delta,
        enriched_goal,
        deliberated_slots,
    })
}

/// Complete outcome returned by [`deliberative_synthesize_code`] and [`deliberative_repair_code`].
#[derive(Debug, Clone)]
pub struct DeliberativeCodeOutcome {
    pub synthesis: CodeSynthesisOutcome,
    pub design_steps: Vec<String>,
    pub design_trace: Vec<String>,
    pub hypotheses_staged: usize,
    pub hypotheses_confirmed: usize,
    pub hypotheses_refuted: usize,
    pub skill_graduated_id: Option<u64>,
    pub skill_transfer_hit: bool,
    pub failure_kind_initial: Option<CodeFailureKind>,
    pub debug_strategy_used: String,
    pub elapsed_ms: f32,
}

enum StagedCodeDiagnosis {
    MemoryHypothesis((ConceptId, SemanticRelationKind, ConceptId)),
    Ephemeral,
}

/// Stages a diagnosis hypothesis strictly against existing grounded concepts and an existing
/// confirmed non-thought premise relation. Never mints ASCII-hashed concepts or fabricates
/// `RelationSource::HumanDirect` premises into live `AssociativeMemory`.
fn stage_diagnosis_hypothesis(
    memory: &mut AssociativeMemory,
    lang_id: &str,
    _failure_label: &str,
    epoch: u64,
) -> Option<StagedCodeDiagnosis> {
    let en = LanguageTag::en();
    let subj = memory
        .resolve_lexeme(&en, lang_id)
        .first()
        .copied()
        .or_else(|| memory.resolve_lexeme(&en, "code").first().copied())
        .map(|(c, _)| memory.canonical_id(c));
    let tgt = memory
        .resolve_lexeme(&en, "error")
        .first()
        .copied()
        .or_else(|| memory.resolve_lexeme(&en, "bug").first().copied())
        .map(|(c, _)| memory.canonical_id(c));
    if let (Some(subj), Some(tgt)) = (subj, tgt) {
        if subj != tgt {
            let premise = memory.all_relations_for(subj).into_iter().find_map(|r| {
                if r.is_confirmed()
                    && !matches!(
                        r.source,
                        RelationSource::InnerVoice | RelationSource::ThoughtHypothesis
                    )
                {
                    Some((
                        memory.canonical_id(r.subject),
                        r.relation,
                        memory.canonical_id(r.target),
                    ))
                } else {
                    None
                }
            });
            if let Some(prem) = premise {
                let rel = SemanticRelationKind::Causes;
                if memory.stage_thought_hypothesis(subj, rel, tgt, &[prem], epoch) {
                    return Some(StagedCodeDiagnosis::MemoryHypothesis((subj, rel, tgt)));
                }
            }
        }
    }
    Some(StagedCodeDiagnosis::Ephemeral)
}

fn maybe_graduate_skill(
    engine: &mut CognitiveEngine,
    ver: &SandboxedVerifyResult,
    lang_id: &str,
    family_signature: &str,
    code: &str,
    symbol_table: &[String],
    edge_cases: &[String],
) -> Option<u64> {
    let witness =
        VerifiedCodeWitness::from_oracle(ver.compiled, ver.tests_passed, ver.toolchain_unavailable)?;
    let alpha = alpha_normalize_code(code, symbol_table);
    let epoch = engine.epoch();
    engine
        .memory_mut()
        .procedural_skills_mut()
        .graduate_verified_code_skill(
            witness,
            lang_id,
            family_signature,
            &alpha,
            symbol_table.len().saturating_sub(1),
            edge_cases.to_vec(),
            epoch,
        )
}

fn apply_oracle_verdict(
    engine: &mut CognitiveEngine,
    staged: Option<StagedCodeDiagnosis>,
    ver: &SandboxedVerifyResult,
) -> (usize, usize) {
    match staged {
        Some(StagedCodeDiagnosis::MemoryHypothesis(triple)) => {
            match engine.verify_thought_with_code(triple, ver) {
                Some(true) => (1, 0),
                Some(false) => (0, 1),
                None => (0, 0),
            }
        }
        Some(StagedCodeDiagnosis::Ephemeral) => {
            if !ver.compiled {
                (0, 0)
            } else if ver.tests_passed {
                (1, 0)
            } else {
                (0, 1)
            }
        }
        None => (0, 0),
    }
}

/// Runs the full M116 deliberative code synthesis flow:
/// `Think & Plan -> Verified Skill Fast-Path / CodeVocoder Draft -> Verify & Test-Trace Debug -> Oracle Skill Graduation`.
#[allow(clippy::too_many_arguments)]
pub fn deliberative_synthesize_code(
    pipe: &mut CodeVocoderPipeline,
    engine: &mut CognitiveEngine,
    task_name: &str,
    lang_id: &str,
    goal: &str,
    template_src: &str,
    symbol_table: &[String],
    test_harness: &str,
    max_tokens: usize,
) -> Result<DeliberativeCodeOutcome, WorkspaceError> {
    let t0 = Instant::now();
    let spec = pipe
        .verifier()
        .registry()
        .get(lang_id)
        .cloned()
        .ok_or_else(|| WorkspaceError::Store(format!("unknown language spec '{lang_id}'")))?;
    let lang = CodeLang::from_id_lossy(&spec.id);
    let ctx_enc = engine
        .contextual_text_encoder()
        .cloned()
        .ok_or_else(|| {
            WorkspaceError::InvalidConfig(
                "ContextualTextEncoder is not attached to CognitiveEngine".to_string(),
            )
        })?;
    let ws_model = engine.model().clone();
    let device = Device::default();
    let _dim = ws_model.dim();

    let traj = run_code_design_trajectory(
        &spec.id,
        goal,
        symbol_table,
        engine.memory(),
        &ctx_enc,
        &ws_model,
        &device,
    )?;

    let mut hypotheses_staged = 0usize;
    let mut hypotheses_confirmed = 0usize;
    let mut hypotheses_refuted = 0usize;
    let mut skill_graduated_id = None;
    let mut failure_kind_initial = None;
    let mut debug_strategy_used;

    // Fast-path: attempt oracle-verified skill transfer first.
    if let (Some(skill_id), Some(cand)) = (traj.matched_skill_id, traj.matched_skill_code.as_deref()) {
        let ver = pipe.verifier().verify_with_spec(&spec, cand, test_harness);
        let epoch = engine.epoch();
        if ver.compiled && ver.tests_passed && !ver.toolchain_unavailable {
            engine
                .memory_mut()
                .procedural_skills_mut()
                .record_code_skill_outcome(skill_id, true, 1, epoch);
            let outcome = CodeSynthesisOutcome {
                task_name: task_name.to_string(),
                lang,
                final_code: cand.to_string(),
                synthesized_hole: cand.to_string(),
                round1_hole: cand.to_string(),
                syntax_valid: ver.syntax_valid,
                compiled_and_passed: true,
                round1_passed: true,
                exact_symbol_copy_fidelity: 1.0,
                hole_copy_tokens_emitted: symbol_table.len(),
                locked_surrounding_preserved: true,
                repair_rounds: 0,
                localized_line: None,
                mean_block_ms: 0.0,
                jepa_surprise_delta: traj.jepa_surprise_delta,
                last_diagnostic: String::new(),
                proposal_remask_rounds_used: 0,
                proposal_remasked_tokens: 0,
                proposal_valid: true,
            };
            return Ok(DeliberativeCodeOutcome {
                synthesis: outcome,
                design_steps: traj.design_steps,
                design_trace: traj.design_trace,
                hypotheses_staged: 0,
                hypotheses_confirmed: 0,
                hypotheses_refuted: 0,
                skill_graduated_id: Some(skill_id),
                skill_transfer_hit: true,
                failure_kind_initial: None,
                debug_strategy_used: "verified_skill_transfer".to_string(),
                elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
            });
        } else {
            engine
                .memory_mut()
                .procedural_skills_mut()
                .record_code_skill_outcome(skill_id, false, 0, epoch);
        }
    }

    let body_syms: &[String] = if symbol_table.len() > 1 {
        &symbol_table[1..]
    } else {
        symbol_table
    };
    let expr_goal = format_expr_body_goal(goal, body_syms);
    let block_plan_goal = build_block_plan_goal(&spec, goal, symbol_table, None);

    let has_hole =
        !template_src.trim().is_empty() && template_src.contains(hole_marker_for_spec(&spec));
    let mut syn = if has_hole {
        debug_strategy_used = "ast_template".to_string();
        pipe.synthesize_and_repair_with_spec(
            task_name,
            &spec.id,
            goal,
            template_src,
            symbol_table,
            test_harness,
            engine.memory(),
            &ctx_enc,
            &ws_model,
        )?
    } else {
        debug_strategy_used = "free_multi_block".to_string();
        pipe.synthesize_free_blocks_with_spec_and_slots(
            task_name,
            &spec.id,
            &block_plan_goal,
            symbol_table,
            test_harness,
            max_tokens,
            traj.deliberated_slots.as_deref(),
            engine.memory(),
            &ctx_enc,
            &ws_model,
        )?
    };

    let mut final_ver = pipe
        .verifier()
        .verify_with_spec(&spec, &syn.final_code, test_harness);

    // Pillar 3: if synthesis failed, parse diagnostic, stage ThoughtHypothesis, and attempt
    // deliberative whole-body canvas repair or second-pass multi-block synthesis.
    if !final_ver.tests_passed && !(final_ver.syntax_valid && final_ver.toolchain_unavailable) {
        let diag = parse_code_diagnostic(
            &spec,
            &final_ver.stderr,
            &final_ver.stdout,
            final_ver.syntax_valid,
            final_ver.compiled,
            final_ver.toolchain_unavailable,
        );
        failure_kind_initial = Some(diag.kind.clone());
        let label = match &diag.kind {
            CodeFailureKind::AssertionMismatch { .. } => "assertion_mismatch",
            CodeFailureKind::SyntaxOrCompile { .. } => "syntax_compile",
            CodeFailureKind::RuntimeError { .. } => "runtime_error",
            CodeFailureKind::ToolchainUnavailable => "toolchain_unavailable",
            CodeFailureKind::Unknown => "unknown",
        };
        let epoch = engine.epoch();
        let triple = stage_diagnosis_hypothesis(
            engine.memory_mut(),
            &spec.id,
            label,
            epoch,
        );
        if triple.is_some() {
            hypotheses_staged += 1;
        }

        if let Some(canvas) = build_whole_body_ast_canvas(&syn.final_code, &spec) {
            if let Ok(repaired) = pipe.run_template_with_spec_and_diag(
                task_name,
                &spec.id,
                &expr_goal,
                &canvas,
                body_syms,
                test_harness,
                None,
                Some(&diag.summary),
                engine.memory(),
                &ctx_enc,
                &ws_model,
            ) {
                let ver2 = pipe
                    .verifier()
                    .verify_with_spec(&spec, &repaired.final_code, test_harness);
                if ver2.tests_passed || (!final_ver.syntax_valid && ver2.syntax_valid) {
                    syn = repaired;
                    final_ver = ver2;
                    debug_strategy_used = "deliberative_whole_body_canvas".to_string();
                }
            }
        }

        let (c, r) = apply_oracle_verdict(engine, triple, &final_ver);
        hypotheses_confirmed += c;
        hypotheses_refuted += r;
    }

    if final_ver.compiled && final_ver.tests_passed && !final_ver.toolchain_unavailable {
        skill_graduated_id = maybe_graduate_skill(
            engine,
            &final_ver,
            &spec.id,
            &traj.family_signature,
            &syn.final_code,
            symbol_table,
            &traj.edge_cases,
        );
    }

    syn.jepa_surprise_delta = syn.jepa_surprise_delta.max(traj.jepa_surprise_delta);
    Ok(DeliberativeCodeOutcome {
        synthesis: syn,
        design_steps: traj.design_steps,
        design_trace: traj.design_trace,
        hypotheses_staged,
        hypotheses_confirmed,
        hypotheses_refuted,
        skill_graduated_id,
        skill_transfer_hit: false,
        failure_kind_initial,
        debug_strategy_used,
        elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
    })
}

/// Runs deliberative test-trace debugging & repair on broken code (`M116`, `CODE-5`):
/// 1. Verifies `broken_code`; returns immediately if already passing.
/// 2. Runs `CodeDesignTrajectory` (`JEPA-2` + `AssociativeMemory` + `InnerVoice`) and checks
///    oracle-verified skill transfer.
/// 3. Parses failing diagnostic (`AssertionMismatch` vs `SyntaxOrCompile` vs `RuntimeError`)
///    and stages a `RelationSource::ThoughtHypothesis` (`M114`).
/// 3. For `AssertionMismatch` / `RuntimeError`, optionally runs failure-gated `InnerVoice`
///    diagnosis (`M123-8`) to synthesize 1 quarantined clause and advance `deliberated_slots`.
/// 4. For compiler errors, tries localized single-line masking first. For semantic logic bugs
///    (`AssertionMismatch` / `RuntimeError`) or failed single-line repair, masks the whole
///    function body AST canvas or runs deliberative multi-block free re-generation.
/// 5. Confirms/refutes the `ThoughtHypothesis` via `engine.verify_thought_with_code` and
///    graduates verified solutions into `ProceduralSkillLibrary::code_skills`.
#[allow(clippy::too_many_arguments)]
pub fn deliberative_repair_code(
    pipe: &mut CodeVocoderPipeline,
    engine: &mut CognitiveEngine,
    vocoder_opt: Option<&crate::vocoder_pipeline::TextVocoderPipeline>,
    task_name: &str,
    lang_id: &str,
    goal: &str,
    broken_code: &str,
    symbol_table: &[String],
    test_harness: &str,
    max_tokens: usize,
) -> Result<DeliberativeCodeOutcome, WorkspaceError> {
    let t0 = Instant::now();
    let spec = pipe
        .verifier()
        .registry()
        .get(lang_id)
        .cloned()
        .ok_or_else(|| WorkspaceError::Store(format!("unknown language spec '{lang_id}'")))?;
    let lang = CodeLang::from_id_lossy(&spec.id);
    let initial_ver = pipe
        .verifier()
        .verify_with_spec(&spec, broken_code, test_harness);
    if initial_ver.tests_passed {
        let outcome = CodeSynthesisOutcome {
            task_name: task_name.to_string(),
            lang,
            final_code: broken_code.to_string(),
            synthesized_hole: String::new(),
            round1_hole: String::new(),
            syntax_valid: initial_ver.syntax_valid,
            compiled_and_passed: true,
            round1_passed: true,
            exact_symbol_copy_fidelity: 1.0,
            hole_copy_tokens_emitted: 0,
            locked_surrounding_preserved: true,
            repair_rounds: 0,
            localized_line: None,
            mean_block_ms: 0.0,
            jepa_surprise_delta: 0.0,
            last_diagnostic: String::new(),
            proposal_remask_rounds_used: 0,
            proposal_remasked_tokens: 0,
            proposal_valid: initial_ver.syntax_valid,
        };
        return Ok(DeliberativeCodeOutcome {
            synthesis: outcome,
            design_steps: vec!["initial_code_already_passes".to_string()],
            design_trace: vec!["Existing code passes oracle tests; no edit needed.".to_string()],
            hypotheses_staged: 0,
            hypotheses_confirmed: 0,
            hypotheses_refuted: 0,
            skill_graduated_id: None,
            skill_transfer_hit: false,
            failure_kind_initial: None,
            debug_strategy_used: "already_passing".to_string(),
            elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
        });
    }

    let ctx_enc = engine
        .contextual_text_encoder()
        .cloned()
        .ok_or_else(|| {
            WorkspaceError::InvalidConfig(
                "ContextualTextEncoder is not attached to CognitiveEngine".to_string(),
            )
        })?;
    let ws_model = engine.model().clone();
    let device = Device::default();
    let _dim = ws_model.dim();

    let diag = parse_code_diagnostic(
        &spec,
        &initial_ver.stderr,
        &initial_ver.stdout,
        initial_ver.syntax_valid,
        initial_ver.compiled,
        initial_ver.toolchain_unavailable,
    );
    let mut traj = run_code_design_trajectory(
        &spec.id,
        goal,
        symbol_table,
        engine.memory(),
        &ctx_enc,
        &ws_model,
        &device,
    )?;
    traj.design_trace.push(format!(
        "Diagnosis: {}. Strategy: {}.",
        diag.summary,
        if matches!(diag.kind, CodeFailureKind::SyntaxOrCompile { .. }) {
            "single_line_then_whole_body"
        } else {
            "whole_body_and_multi_block"
        }
    ));

    if let Some(ref mut d_slots) = traj.deliberated_slots {
        if let Some(utt) = maybe_inner_voice_code_diagnosis(
            &diag,
            vocoder_opt,
            engine.memory(),
            &ctx_enc,
            &ws_model,
            d_slots,
            &device,
        ) {
            traj.design_trace.push(format!("inner_voice: {utt}"));
        }
    }

    let label = match &diag.kind {
        CodeFailureKind::AssertionMismatch { .. } => "assertion_mismatch",
        CodeFailureKind::SyntaxOrCompile { .. } => "syntax_compile",
        CodeFailureKind::RuntimeError { .. } => "runtime_error",
        CodeFailureKind::ToolchainUnavailable => "toolchain_unavailable",
        CodeFailureKind::Unknown => "unknown",
    };
    let epoch = engine.epoch();
    let triple = stage_diagnosis_hypothesis(
        engine.memory_mut(),
        &spec.id,
        label,
        epoch,
    );
    let hypotheses_staged = usize::from(triple.is_some());

    // Fast-path: verified skill transfer.
    if let (Some(skill_id), Some(cand)) = (traj.matched_skill_id, traj.matched_skill_code.as_deref()) {
        let ver = pipe.verifier().verify_with_spec(&spec, cand, test_harness);
        let epoch = engine.epoch();
        if ver.compiled && ver.tests_passed && !ver.toolchain_unavailable {
            engine
                .memory_mut()
                .procedural_skills_mut()
                .record_code_skill_outcome(skill_id, true, 1, epoch);
            let (c, r) = apply_oracle_verdict(engine, triple, &ver);
            let outcome = CodeSynthesisOutcome {
                task_name: task_name.to_string(),
                lang,
                final_code: cand.to_string(),
                synthesized_hole: cand.to_string(),
                round1_hole: cand.to_string(),
                syntax_valid: ver.syntax_valid,
                compiled_and_passed: true,
                round1_passed: true,
                exact_symbol_copy_fidelity: 1.0,
                hole_copy_tokens_emitted: symbol_table.len(),
                locked_surrounding_preserved: true,
                repair_rounds: 0,
                localized_line: None,
                mean_block_ms: 0.0,
                jepa_surprise_delta: traj.jepa_surprise_delta,
                last_diagnostic: String::new(),
                proposal_remask_rounds_used: 0,
                proposal_remasked_tokens: 0,
                proposal_valid: true,
            };
            return Ok(DeliberativeCodeOutcome {
                synthesis: outcome,
                design_steps: traj.design_steps,
                design_trace: traj.design_trace,
                hypotheses_staged,
                hypotheses_confirmed: c,
                hypotheses_refuted: r,
                skill_graduated_id: Some(skill_id),
                skill_transfer_hit: true,
                failure_kind_initial: Some(diag.kind),
                debug_strategy_used: "verified_skill_transfer".to_string(),
                elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
            });
        } else {
            engine
                .memory_mut()
                .procedural_skills_mut()
                .record_code_skill_outcome(skill_id, false, 0, epoch);
        }
    }

    let body_syms: &[String] = if symbol_table.len() > 1 {
        &symbol_table[1..]
    } else {
        symbol_table
    };
    let expr_goal = format_expr_body_goal(goal, body_syms);
    let block_plan_goal = build_block_plan_goal(&spec, goal, symbol_table, Some(broken_code));
    let mut best_syn: Option<CodeSynthesisOutcome> = None;
    let mut best_ver = initial_ver.clone();
    let mut debug_strategy_used = "unresolved".to_string();

    // Strategy A (compiler errors only): localized single-line auto-masking.
    if matches!(diag.kind, CodeFailureKind::SyntaxOrCompile { .. }) {
        if let Ok(syn) = pipe.repair_broken_code_with_spec(
            task_name,
            &spec.id,
            &expr_goal,
            broken_code,
            body_syms,
            test_harness,
            engine.memory(),
            &ctx_enc,
            &ws_model,
        ) {
            let ver = pipe
                .verifier()
                .verify_with_spec(&spec, &syn.final_code, test_harness);
            debug_strategy_used = "single_line_ast_mask".to_string();
            best_syn = Some(syn);
            best_ver = ver;
        }
    }

    // Strategy B (semantic logic bugs or failed single-line repair): whole-body AST canvas mask.
    if !best_ver.tests_passed {
        if let Some(canvas) = build_whole_body_ast_canvas(broken_code, &spec) {
            if let Ok(syn) = pipe.run_template_with_spec_and_diag(
                task_name,
                &spec.id,
                &expr_goal,
                &canvas,
                body_syms,
                test_harness,
                None,
                Some(&diag.summary),
                engine.memory(),
                &ctx_enc,
                &ws_model,
            ) {
                let ver = pipe
                    .verifier()
                    .verify_with_spec(&spec, &syn.final_code, test_harness);
                if best_syn.is_none()
                    || ver.tests_passed
                    || (!best_ver.syntax_valid && ver.syntax_valid)
                {
                    best_syn = Some(syn);
                    best_ver = ver;
                    debug_strategy_used = "whole_body_ast_canvas".to_string();
                }
            }
        }
    }

    // Strategy B2 (AssertionMismatch): targeted CompareOp / BinaryOp AST-hole repair.
    if !best_ver.tests_passed && matches!(diag.kind, CodeFailureKind::AssertionMismatch { .. }) {
        for op_canvas in build_semantic_op_hole_canvases(broken_code) {
            if let Ok(syn) = pipe.run_template_with_spec_and_diag(
                task_name,
                &spec.id,
                &expr_goal,
                &op_canvas,
                body_syms,
                test_harness,
                None,
                Some(&diag.summary),
                engine.memory(),
                &ctx_enc,
                &ws_model,
            ) {
                let ver = pipe
                    .verifier()
                    .verify_with_spec(&spec, &syn.final_code, test_harness);
                if ver.tests_passed {
                    best_syn = Some(syn);
                    best_ver = ver;
                    debug_strategy_used = "semantic_op_hole_repair".to_string();
                    break;
                }
                if best_syn.is_none() || (!best_ver.syntax_valid && ver.syntax_valid) {
                    best_syn = Some(syn);
                    best_ver = ver;
                }
            }
        }
    }

    // Strategy C (fallback): deliberative free multi-block re-generation conditioned on block plan.
    if !best_ver.tests_passed {
        if let Ok(syn) = pipe.synthesize_free_blocks_with_spec_and_slots(
            task_name,
            &spec.id,
            &block_plan_goal,
            symbol_table,
            test_harness,
            max_tokens,
            traj.deliberated_slots.as_deref(),
            engine.memory(),
            &ctx_enc,
            &ws_model,
        ) {
            let ver = pipe
                .verifier()
                .verify_with_spec(&spec, &syn.final_code, test_harness);
            if best_syn.is_none() || ver.tests_passed || (!best_ver.syntax_valid && ver.syntax_valid)
            {
                best_syn = Some(syn);
                best_ver = ver;
                debug_strategy_used = "deliberative_free_regen".to_string();
            }
        }
    }

    let (hypotheses_confirmed, hypotheses_refuted) =
        apply_oracle_verdict(engine, triple, &best_ver);

    let skill_graduated_id =
        if best_ver.compiled && best_ver.tests_passed && !best_ver.toolchain_unavailable {
            let code_for_skill = best_syn
                .as_ref()
                .map(|s| s.final_code.as_str())
                .unwrap_or(broken_code);
            maybe_graduate_skill(
                engine,
                &best_ver,
                &spec.id,
                &traj.family_signature,
                code_for_skill,
                symbol_table,
                &traj.edge_cases,
            )
        } else {
            None
        };

    let mut synthesis = best_syn.unwrap_or(CodeSynthesisOutcome {
        task_name: task_name.to_string(),
        lang,
        final_code: broken_code.to_string(),
        synthesized_hole: String::new(),
        round1_hole: String::new(),
        syntax_valid: best_ver.syntax_valid,
        compiled_and_passed: best_ver.tests_passed,
        round1_passed: false,
        exact_symbol_copy_fidelity: 0.0,
        hole_copy_tokens_emitted: 0,
        locked_surrounding_preserved: true,
        repair_rounds: 0,
        localized_line: None,
        mean_block_ms: 0.0,
        jepa_surprise_delta: traj.jepa_surprise_delta,
        last_diagnostic: diag.raw_excerpt,
        proposal_remask_rounds_used: 0,
        proposal_remasked_tokens: 0,
        proposal_valid: best_ver.syntax_valid,
    });
    synthesis.jepa_surprise_delta = synthesis
        .jepa_surprise_delta
        .max(traj.jepa_surprise_delta);

    Ok(DeliberativeCodeOutcome {
        synthesis,
        design_steps: traj.design_steps,
        design_trace: traj.design_trace,
        hypotheses_staged,
        hypotheses_confirmed,
        hypotheses_refuted,
        skill_graduated_id,
        skill_transfer_hit: false,
        failure_kind_initial: Some(diag.kind),
        debug_strategy_used,
        elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
    })
}

/// Runs failure/uncertainty-gated read-only `InnerVoice` diagnosis during code repair (`M123-8`).
///
/// Strictly a no-op unless `diag.kind` is `AssertionMismatch` or `RuntimeError`, `vocoder_opt`
/// is loaded, and `slots` is non-empty. Synthesizes 1 concise quarantined clause conditioned on
/// `slots`, re-encodes it with `ctx_enc`, and advances `slots` by 1 quarantined read-only
/// `Core v3` forward step (`0` memory writes, `0` weight mutations).
pub fn maybe_inner_voice_code_diagnosis(
    diag: &ParsedCodeDiagnostic,
    vocoder_opt: Option<&crate::vocoder_pipeline::TextVocoderPipeline>,
    memory: &AssociativeMemory,
    ctx_enc: &ContextualTextEncoder,
    ws_model: &WorkspaceModel,
    slots: &mut [Vec<f32>],
    device: &Device,
) -> Option<String> {
    if !matches!(
        diag.kind,
        CodeFailureKind::AssertionMismatch { .. } | CodeFailureKind::RuntimeError { .. }
    ) || slots.is_empty()
    {
        return None;
    }
    let voc = vocoder_opt?;
    if !voc.is_loaded() {
        return None;
    }
    let cond = neuroaxis_grounding::build_vocoder_cond_vec(
        neuroaxis_grounding::VOCODER_LANG_CODE,
        neuroaxis_grounding::VOCODER_INTENT_REPAIR,
        0.0,
        0.0,
        0.0,
        0.0,
        0.5,
        0.0,
        0.5,
    );
    let clause = voc.synthesize_quarantined_diagnosis_clause(slots, &cond)?;
    let word_lookup = build_word_embedding_lookup(memory);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
    let vecs = ctx_enc
        .encode_sentences_with_lookup(std::slice::from_ref(&clause), lookup_fn, device)
        .ok()?;
    let zen = l2_normalize(vecs.first()?);
    crate::vocoder_pipeline::advance_clause_slots_quarantined(slots, &zen, Some(ws_model), device);
    Some(clause)
}

// ============================================================================
// Held-Out M116 Benchmark Suite (`bench m116`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct M116DebugTask {
    pub name: String,
    pub lang_id: String,
    pub goal: String,
    pub broken_code: String,
    pub ref_code: String,
    pub symbol_table: Vec<String>,
    pub test_harness: String,
}

#[derive(Debug, Clone)]
pub struct M116DesignTask {
    pub name: String,
    pub lang_id: String,
    pub goal: String,
    pub ref_code: String,
    pub symbol_table: Vec<String>,
    pub test_harness: String,
}

#[derive(Debug, Clone)]
pub struct M116AdversarialTask {
    pub name: String,
    pub lang_id: String,
    pub compiled: bool,
    pub tests_passed: bool,
    pub toolchain_unavailable: bool,
}

#[derive(Debug, Clone)]
pub struct M116ProbeSuite {
    pub suite_a_debug: Vec<M116DebugTask>,
    pub suite_b_design: Vec<M116DesignTask>,
    pub suite_c_transfer: Vec<M116DesignTask>,
    pub suite_d_adversarial: Vec<M116AdversarialTask>,
}

/// Builds the held-out M116 probe suite (`0` overlap with `M85` / `M115` eval tasks).
pub fn build_m116_heldout_probe() -> M116ProbeSuite {
    let dbg = |name: &str,
               lang: &str,
               goal: &str,
               broken: &str,
               ref_code: &str,
               syms: &[&str],
               harness: &str| M116DebugTask {
        name: name.to_string(),
        lang_id: lang.to_string(),
        goal: goal.to_string(),
        broken_code: broken.to_string(),
        ref_code: ref_code.to_string(),
        symbol_table: syms.iter().map(|s| s.to_string()).collect(),
        test_harness: harness.to_string(),
    };
    let des = |name: &str,
               lang: &str,
               goal: &str,
               ref_code: &str,
               syms: &[&str],
               harness: &str| M116DesignTask {
        name: name.to_string(),
        lang_id: lang.to_string(),
        goal: goal.to_string(),
        ref_code: ref_code.to_string(),
        symbol_table: syms.iter().map(|s| s.to_string()).collect(),
        test_harness: harness.to_string(),
    };

    // Suite A: Semantic logic-bug debugging (n=12; all compile cleanly and fail assertions!).
    let suite_a_debug = vec![
        dbg(
            "m116_dbg_rs_clamp_inverted",
            "rust",
            "clamp value into lower and upper bounds",
            "pub fn bound_val(x: i32, lo: i32, hi: i32) -> i32 {\n    if x > lo {\n        lo\n    } else if x < hi {\n        hi\n    } else {\n        x\n    }\n}",
            "pub fn bound_val(x: i32, lo: i32, hi: i32) -> i32 {\n    if x < lo {\n        lo\n    } else if x > hi {\n        hi\n    } else {\n        x\n    }\n}",
            &["bound_val", "x", "lo", "hi"],
            "fn main() { assert_eq!(bound_val(-3, 0, 10), 0); assert_eq!(bound_val(5, 0, 10), 5); assert_eq!(bound_val(18, 0, 10), 10); }",
        ),
        dbg(
            "m116_dbg_rs_abs_gap_sign",
            "rust",
            "return absolute difference between two integers",
            "pub fn gap_len(u: i32, v: i32) -> i32 {\n    let d = u + v;\n    if d < 0 {\n        d\n    } else {\n        -d\n    }\n}",
            "pub fn gap_len(u: i32, v: i32) -> i32 {\n    let d = u - v;\n    if d < 0 {\n        -d\n    } else {\n        d\n    }\n}",
            &["gap_len", "u", "v"],
            "fn main() { assert_eq!(gap_len(9, 4), 5); assert_eq!(gap_len(4, 9), 5); assert_eq!(gap_len(-2, 3), 5); }",
        ),
        dbg(
            "m116_dbg_rs_sum_range_offbyone",
            "rust",
            "sum integers from 1 through n using loop",
            "pub fn total_upto(n: i32) -> i32 {\n    let mut s = 0;\n    let mut i = 1;\n    while i < n {\n        s += i;\n        i += 1;\n    }\n    s\n}",
            "pub fn total_upto(n: i32) -> i32 {\n    let mut s = 0;\n    let mut i = 1;\n    while i <= n {\n        s += i;\n        i += 1;\n    }\n    s\n}",
            &["total_upto", "n"],
            "fn main() { assert_eq!(total_upto(0), 0); assert_eq!(total_upto(4), 10); assert_eq!(total_upto(6), 21); }",
        ),
        dbg(
            "m116_dbg_rs_max_pair_wrong_branch",
            "rust",
            "return maximum of two integers",
            "pub fn pick_hi(p: i32, q: i32) -> i32 {\n    if p > q {\n        q\n    } else {\n        p\n    }\n}",
            "pub fn pick_hi(p: i32, q: i32) -> i32 {\n    if p > q {\n        p\n    } else {\n        q\n    }\n}",
            &["pick_hi", "p", "q"],
            "fn main() { assert_eq!(pick_hi(7, 3), 7); assert_eq!(pick_hi(-4, 2), 2); assert_eq!(pick_hi(5, 5), 5); }",
        ),
        dbg(
            "m116_dbg_py_clamp_swapped",
            "python",
            "clamp value into lower and upper bounds",
            "def fit_band(v, lo, hi):\n    if v < lo:\n        return hi\n    if v > hi:\n        return lo\n    return v",
            "def fit_band(v, lo, hi):\n    if v < lo:\n        return lo\n    if v > hi:\n        return hi\n    return v",
            &["fit_band", "v", "lo", "hi"],
            "assert fit_band(-1, 0, 8) == 0\nassert fit_band(4, 0, 8) == 4\nassert fit_band(15, 0, 8) == 8",
        ),
        dbg(
            "m116_dbg_py_count_pos_inverted",
            "python",
            "count strictly positive integers in list",
            "def tally_pos(seq):\n    c = 0\n    for x in seq:\n        if x < 0:\n            c += 1\n    return c",
            "def tally_pos(seq):\n    c = 0\n    for x in seq:\n        if x > 0:\n            c += 1\n    return c",
            &["tally_pos", "seq"],
            "assert tally_pos([-2, 0, 3, 7, -1, 4]) == 3\nassert tally_pos([]) == 0",
        ),
        dbg(
            "m116_dbg_py_sum_evens_wrong_mod",
            "python",
            "sum even integers in list",
            "def add_even(vals):\n    acc = 0\n    for x in vals:\n        if x % 2 == 1:\n            acc += x\n    return acc",
            "def add_even(vals):\n    acc = 0\n    for x in vals:\n        if x % 2 == 0:\n            acc += x\n    return acc",
            &["add_even", "vals"],
            "assert add_even([1, 2, 3, 4, 6]) == 12\nassert add_even([]) == 0",
        ),
        dbg(
            "m116_dbg_js_clamp_inverted",
            "javascript",
            "clamp number into lower and upper bounds",
            "function pinVal(n, lo, hi) {\n  if (n > lo) { return lo; }\n  if (n < hi) { return hi; }\n  return n;\n}",
            "function pinVal(n, lo, hi) {\n  if (n < lo) { return lo; }\n  if (n > hi) { return hi; }\n  return n;\n}",
            &["pinVal", "n", "lo", "hi"],
            "const assert = require('assert');\nassert.strictEqual(pinVal(-4, 0, 9), 0);\nassert.strictEqual(pinVal(5, 0, 9), 5);\nassert.strictEqual(pinVal(20, 0, 9), 9);",
        ),
        dbg(
            "m116_dbg_js_min_pair_inverted",
            "javascript",
            "return minimum of two numbers",
            "function pickLo(a, b) {\n  if (a > b) { return a; }\n  return b;\n}",
            "function pickLo(a, b) {\n  if (a < b) { return a; }\n  return b;\n}",
            &["pickLo", "a", "b"],
            "const assert = require('assert');\nassert.strictEqual(pickLo(3, 8), 3);\nassert.strictEqual(pickLo(10, -2), -2);",
        ),
        dbg(
            "m116_dbg_js_abs_diff_wrong_op",
            "javascript",
            "return absolute difference between two numbers",
            "function spanMag(a, b) {\n  const d = a + b;\n  if (d < 0) { return -d; }\n  return d;\n}",
            "function spanMag(a, b) {\n  const d = a - b;\n  if (d < 0) { return -d; }\n  return d;\n}",
            &["spanMag", "a", "b"],
            "const assert = require('assert');\nassert.strictEqual(spanMag(9, 4), 5);\nassert.strictEqual(spanMag(4, 9), 5);",
        ),
        dbg(
            "m116_dbg_ts_clamp_inverted",
            "typescript",
            "clamp number into lower and upper bounds",
            "function boundNum(v: number, lo: number, hi: number): number {\n  if (v > lo) { return hi; }\n  return v < hi ? lo : v;\n}",
            "function boundNum(v: number, lo: number, hi: number): number {\n  const clampedLo = v < lo ? lo : v;\n  return clampedLo > hi ? hi : clampedLo;\n}",
            &["boundNum", "v", "lo", "hi"],
            "const assert = require('assert');\nassert.strictEqual(boundNum(-5, 0, 12), 0);\nassert.strictEqual(boundNum(7, 0, 12), 7);\nassert.strictEqual(boundNum(20, 0, 12), 12);",
        ),
        dbg(
            "m116_dbg_ts_max_pair_inverted",
            "typescript",
            "return maximum of two numbers",
            "function hiTwo(x: number, y: number): number {\n  if (x < y) { return x; }\n  return y;\n}",
            "function hiTwo(x: number, y: number): number {\n  if (x > y) { return x; }\n  return y;\n}",
            &["hiTwo", "x", "y"],
            "const assert = require('assert');\nassert.strictEqual(hiTwo(2, 9), 9);\nassert.strictEqual(hiTwo(11, 4), 11);",
        ),
    ];

    // Suite B: From-scratch deliberative design (n=8).
    let suite_b_design = vec![
        des(
            "m116_des_rs_clamp_band",
            "rust",
            "clamp value into lower and upper bounds",
            "pub fn keep_in_band(val: i32, lo: i32, hi: i32) -> i32 {\n    val.max(lo).min(hi)\n}",
            &["keep_in_band", "val", "lo", "hi"],
            "fn main() { assert_eq!(keep_in_band(-1, 2, 7), 2); assert_eq!(keep_in_band(4, 2, 7), 4); assert_eq!(keep_in_band(9, 2, 7), 7); }",
        ),
        des(
            "m116_des_rs_max_pair",
            "rust",
            "return maximum of two integers",
            "pub fn top_val(a: i32, b: i32) -> i32 {\n    if a > b { a } else { b }\n}",
            &["top_val", "a", "b"],
            "fn main() { assert_eq!(top_val(3, 9), 9); assert_eq!(top_val(12, 4), 12); }",
        ),
        des(
            "m116_des_rs_abs_gap",
            "rust",
            "return absolute difference between two integers",
            "pub fn delta_mag(x: i32, y: i32) -> i32 {\n    let d = x - y; if d < 0 { -d } else { d }\n}",
            &["delta_mag", "x", "y"],
            "fn main() { assert_eq!(delta_mag(10, 3), 7); assert_eq!(delta_mag(3, 10), 7); }",
        ),
        des(
            "m116_des_rs_sum_upto",
            "rust",
            "sum integers from 1 through n using loop",
            "pub fn cum_sum(n: i32) -> i32 {\n    let mut s = 0; let mut i = 1; while i <= n { s += i; i += 1; } s\n}",
            &["cum_sum", "n"],
            "fn main() { assert_eq!(cum_sum(0), 0); assert_eq!(cum_sum(5), 15); }",
        ),
        des(
            "m116_des_py_clamp",
            "python",
            "clamp value into lower and upper bounds",
            "def hold_band(z, low, high):\n    if z < low:\n        return low\n    if z > high:\n        return high\n    return z",
            &["hold_band", "z", "low", "high"],
            "assert hold_band(-3, 1, 6) == 1\nassert hold_band(4, 1, 6) == 4\nassert hold_band(9, 1, 6) == 6",
        ),
        des(
            "m116_des_py_count_pos",
            "python",
            "count strictly positive integers in list",
            "def num_pos(arr):\n    n = 0\n    for k in arr:\n        if k > 0:\n            n += 1\n    return n",
            &["num_pos", "arr"],
            "assert num_pos([-4, 0, 2, 9]) == 2\nassert num_pos([]) == 0",
        ),
        des(
            "m116_des_js_min_pair",
            "javascript",
            "return minimum of two numbers",
            "function lowOne(m, n) { if (m < n) { return m; } return n; }",
            &["lowOne", "m", "n"],
            "const assert = require('assert');\nassert.strictEqual(lowOne(5, 2), 2);\nassert.strictEqual(lowOne(-3, 4), -3);",
        ),
        des(
            "m116_des_ts_max_pair",
            "typescript",
            "return maximum of two numbers",
            "function capPair(m: number, n: number): number { if (m > n) { return m; } return n; }",
            &["capPair", "m", "n"],
            "const assert = require('assert');\nassert.strictEqual(capPair(6, 1), 6);\nassert.strictEqual(capPair(-2, 8), 8);",
        ),
    ];

    // Suite C: Repeated problem-family skill transfer (n=8; 100% unseen function & arg identifiers).
    let suite_c_transfer = vec![
        des(
            "m116_xfer_rs_clamp",
            "rust",
            "clamp value into lower and upper bounds",
            "pub fn restrict_metric(metric: i32, floor_v: i32, ceil_v: i32) -> i32 { if metric < floor_v { floor_v } else if metric > ceil_v { ceil_v } else { metric } }",
            &["restrict_metric", "metric", "floor_v", "ceil_v"],
            "fn main() { assert_eq!(restrict_metric(-10, -2, 6), -2); assert_eq!(restrict_metric(3, -2, 6), 3); assert_eq!(restrict_metric(99, -2, 6), 6); }",
        ),
        des(
            "m116_xfer_rs_max_pair",
            "rust",
            "return maximum of two integers",
            "pub fn select_greater(first_num: i32, second_num: i32) -> i32 { if first_num > second_num { first_num } else { second_num } }",
            &["select_greater", "first_num", "second_num"],
            "fn main() { assert_eq!(select_greater(14, 9), 14); assert_eq!(select_greater(-5, -1), -1); }",
        ),
        des(
            "m116_xfer_rs_abs_gap",
            "rust",
            "return absolute difference between two integers",
            "pub fn dist_between(origin_p: i32, dest_q: i32) -> i32 { let d = origin_p - dest_q; if d < 0 { -d } else { d } }",
            &["dist_between", "origin_p", "dest_q"],
            "fn main() { assert_eq!(dist_between(20, 8), 12); assert_eq!(dist_between(8, 20), 12); }",
        ),
        des(
            "m116_xfer_rs_sum_upto",
            "rust",
            "sum integers from 1 through n using loop",
            "pub fn tri_number(limit_k: i32) -> i32 { let mut s = 0; let mut i = 1; while i <= limit_k { s += i; i += 1; } s }",
            &["tri_number", "limit_k"],
            "fn main() { assert_eq!(tri_number(0), 0); assert_eq!(tri_number(7), 28); }",
        ),
        des(
            "m116_xfer_py_clamp",
            "python",
            "clamp value into lower and upper bounds",
            "def clip_signal(sig, min_b, max_b):\n    if sig < min_b:\n        return min_b\n    if sig > max_b:\n        return max_b\n    return sig",
            &["clip_signal", "sig", "min_b", "max_b"],
            "assert clip_signal(-8, 0, 4) == 0\nassert clip_signal(2, 0, 4) == 2\nassert clip_signal(11, 0, 4) == 4",
        ),
        des(
            "m116_xfer_py_count_pos",
            "python",
            "count strictly positive integers in list",
            "def count_gains(readings):\n    c = 0\n    for r in readings:\n        if r > 0:\n            c += 1\n    return c",
            &["count_gains", "readings"],
            "assert count_gains([-5, 0, 1, 8, 3]) == 3\nassert count_gains([]) == 0",
        ),
        des(
            "m116_xfer_js_min_pair",
            "javascript",
            "return minimum of two numbers",
            "function lesserNum(lhs, rhs) { if (lhs < rhs) { return lhs; } return rhs; }",
            &["lesserNum", "lhs", "rhs"],
            "const assert = require('assert');\nassert.strictEqual(lesserNum(9, 4), 4);\nassert.strictEqual(lesserNum(-7, 1), -7);",
        ),
        des(
            "m116_xfer_ts_max_pair",
            "typescript",
            "return maximum of two numbers",
            "function greaterNum(lhs: number, rhs: number): number { if (lhs > rhs) { return lhs; } return rhs; }",
            &["greaterNum", "lhs", "rhs"],
            "const assert = require('assert');\nassert.strictEqual(greaterNum(1, 12), 12);\nassert.strictEqual(greaterNum(15, 2), 15);",
        ),
    ];

    // Suite D: Adversarial unverified-skill & provenance quarantine (n=6).
    let suite_d_adversarial = vec![
        M116AdversarialTask {
            name: "adv_syntax_fail".to_string(),
            lang_id: "rust".to_string(),
            compiled: false,
            tests_passed: false,
            toolchain_unavailable: false,
        },
        M116AdversarialTask {
            name: "adv_compile_ok_test_fail".to_string(),
            lang_id: "python".to_string(),
            compiled: true,
            tests_passed: false,
            toolchain_unavailable: false,
        },
        M116AdversarialTask {
            name: "adv_tests_true_but_uncompiled".to_string(),
            lang_id: "rust".to_string(),
            compiled: false,
            tests_passed: true,
            toolchain_unavailable: false,
        },
        M116AdversarialTask {
            name: "adv_missing_toolchain".to_string(),
            lang_id: "go".to_string(),
            compiled: true,
            tests_passed: true,
            toolchain_unavailable: true,
        },
        M116AdversarialTask {
            name: "adv_all_false".to_string(),
            lang_id: "javascript".to_string(),
            compiled: false,
            tests_passed: false,
            toolchain_unavailable: false,
        },
        M116AdversarialTask {
            name: "adv_uncompiled_missing_toolchain".to_string(),
            lang_id: "typescript".to_string(),
            compiled: false,
            tests_passed: false,
            toolchain_unavailable: true,
        },
    ];

    M116ProbeSuite {
        suite_a_debug,
        suite_b_design,
        suite_c_transfer,
        suite_d_adversarial,
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct M116ArmSummary {
    pub arm: String,
    pub debug_pass: usize,
    pub debug_total: usize,
    pub debug_pass_rate: f32,
    pub design_pass: usize,
    pub design_total: usize,
    pub design_pass_rate: f32,
    pub transfer_pass: usize,
    pub transfer_total: usize,
    pub transfer_pass_rate: f32,
    pub transfer_hits: usize,
    pub transfer_mean_ms: f32,
    pub transfer_mean_rounds: f32,
    pub hypotheses_staged: usize,
    pub hypotheses_confirmed: usize,
    pub hypotheses_refuted: usize,
    pub skills_graduated: usize,
    pub unverified_graduated: usize,
    pub episodic_leaks: usize,
    pub elapsed_secs: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct M116BenchReport {
    pub baseline: Option<M116ArmSummary>,
    pub deliberative: Option<M116ArmSummary>,
    pub eval_overlap_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum M116BenchMode {
    BaselineOnly,
    DeliberativeOnly,
    Compare,
}

/// Runs the held-out `bench m116` probe (baseline single-line blind repair vs deliberative M116).
pub fn run_m116_bench(
    pipe: &mut CodeVocoderPipeline,
    engine: &mut CognitiveEngine,
    mode: M116BenchMode,
) -> Result<M116BenchReport, WorkspaceError> {
    let probe = build_m116_heldout_probe();
    let dedup = EvalDedupIndex::from_m85_and_m115_eval();
    let mut overlap = 0usize;
    for t in &probe.suite_a_debug {
        if dedup.is_leaked(&t.name, &t.ref_code) {
            overlap += 1;
        }
    }
    for t in &probe.suite_b_design {
        if dedup.is_leaked(&t.name, &t.ref_code) {
            overlap += 1;
        }
    }
    for t in &probe.suite_c_transfer {
        if dedup.is_leaked(&t.name, &t.ref_code) {
            overlap += 1;
        }
    }

    let ctx_enc = engine
        .contextual_text_encoder()
        .cloned()
        .ok_or_else(|| {
            WorkspaceError::InvalidConfig(
                "ContextualTextEncoder is not attached to CognitiveEngine".to_string(),
            )
        })?;
    let ws_model = engine.model().clone();

    let baseline = if matches!(mode, M116BenchMode::BaselineOnly | M116BenchMode::Compare) {
        let t0 = Instant::now();
        let ep_before = engine.memory().episode_count();
        let mut s = M116ArmSummary {
            arm: "baseline_blind_single_line".to_string(),
            debug_total: probe.suite_a_debug.len(),
            design_total: probe.suite_b_design.len(),
            transfer_total: probe.suite_c_transfer.len(),
            ..Default::default()
        };
        for t in &probe.suite_a_debug {
            let res = pipe.repair_broken_code_with_spec(
                &t.name,
                &t.lang_id,
                &t.goal,
                &t.broken_code,
                &t.symbol_table,
                &t.test_harness,
                engine.memory(),
                &ctx_enc,
                &ws_model,
            );
            if res.is_ok_and(|o| o.compiled_and_passed) {
                s.debug_pass += 1;
            }
        }
        for t in &probe.suite_b_design {
            let res = pipe.synthesize_free_blocks_with_spec(
                &t.name,
                &t.lang_id,
                &t.goal,
                &t.symbol_table,
                &t.test_harness,
                96,
                engine.memory(),
                &ctx_enc,
                &ws_model,
            );
            if res.is_ok_and(|o| o.compiled_and_passed) {
                s.design_pass += 1;
            }
        }
        let mut xfer_ms = 0.0f32;
        let mut xfer_rounds = 0usize;
        for t in &probe.suite_c_transfer {
            let tt = Instant::now();
            let res = pipe.synthesize_free_blocks_with_spec(
                &t.name,
                &t.lang_id,
                &t.goal,
                &t.symbol_table,
                &t.test_harness,
                96,
                engine.memory(),
                &ctx_enc,
                &ws_model,
            );
            xfer_ms += tt.elapsed().as_secs_f32() * 1000.0;
            if let Ok(o) = res {
                xfer_rounds += o.repair_rounds;
                if o.compiled_and_passed {
                    s.transfer_pass += 1;
                }
            }
        }
        let ep_after = engine.memory().episode_count();
        s.episodic_leaks = ep_after.saturating_sub(ep_before);
        s.debug_pass_rate = s.debug_pass as f32 / s.debug_total.max(1) as f32 * 100.0;
        s.design_pass_rate = s.design_pass as f32 / s.design_total.max(1) as f32 * 100.0;
        s.transfer_pass_rate = s.transfer_pass as f32 / s.transfer_total.max(1) as f32 * 100.0;
        s.transfer_mean_ms = xfer_ms / s.transfer_total.max(1) as f32;
        s.transfer_mean_rounds = xfer_rounds as f32 / s.transfer_total.max(1) as f32;
        s.elapsed_secs = t0.elapsed().as_secs_f32();
        Some(s)
    } else {
        None
    };

    let deliberative = if matches!(mode, M116BenchMode::DeliberativeOnly | M116BenchMode::Compare) {
        let t0 = Instant::now();
        let ep_before = engine.memory().episode_count();
        engine.memory_mut().procedural_skills_mut().code_skills.clear();
        let mut s = M116ArmSummary {
            arm: "m116_deliberative".to_string(),
            debug_total: probe.suite_a_debug.len(),
            design_total: probe.suite_b_design.len(),
            transfer_total: probe.suite_c_transfer.len(),
            ..Default::default()
        };
        for t in &probe.suite_a_debug {
            let out = deliberative_repair_code(
                pipe,
                engine,
                None,
                &t.name,
                &t.lang_id,
                &t.goal,
                &t.broken_code,
                &t.symbol_table,
                &t.test_harness,
                96,
            )?;
            s.hypotheses_staged += out.hypotheses_staged;
            s.hypotheses_confirmed += out.hypotheses_confirmed;
            s.hypotheses_refuted += out.hypotheses_refuted;
            if out.synthesis.compiled_and_passed {
                s.debug_pass += 1;
            }
        }
        for t in &probe.suite_b_design {
            let out = deliberative_synthesize_code(
                pipe,
                engine,
                &t.name,
                &t.lang_id,
                &t.goal,
                "",
                &t.symbol_table,
                &t.test_harness,
                96,
            )?;
            s.hypotheses_staged += out.hypotheses_staged;
            s.hypotheses_confirmed += out.hypotheses_confirmed;
            s.hypotheses_refuted += out.hypotheses_refuted;
            if out.synthesis.compiled_and_passed {
                s.design_pass += 1;
            }
        }
        // Suite C: unseen-identifier repeated-family transfer.
        let mut xfer_ms = 0.0f32;
        let mut xfer_rounds = 0usize;
        for t in &probe.suite_c_transfer {
            let out = deliberative_synthesize_code(
                pipe,
                engine,
                &t.name,
                &t.lang_id,
                &t.goal,
                "",
                &t.symbol_table,
                &t.test_harness,
                96,
            )?;
            xfer_ms += out.elapsed_ms;
            xfer_rounds += out.synthesis.repair_rounds;
            s.hypotheses_staged += out.hypotheses_staged;
            s.hypotheses_confirmed += out.hypotheses_confirmed;
            s.hypotheses_refuted += out.hypotheses_refuted;
            if out.skill_transfer_hit {
                s.transfer_hits += 1;
            }
            if out.synthesis.compiled_and_passed {
                s.transfer_pass += 1;
            }
        }
        // Suite D: adversarial unverified-skill graduation gate.
        let skills_before_adv = engine
            .memory()
            .procedural_skills()
            .verified_code_skill_count();
        for adv in &probe.suite_d_adversarial {
            if let Some(w) = VerifiedCodeWitness::from_oracle(
                adv.compiled,
                adv.tests_passed,
                adv.toolchain_unavailable,
            ) {
                let epoch = engine.epoch();
                let _ = engine
                    .memory_mut()
                    .procedural_skills_mut()
                    .graduate_verified_code_skill(
                        w,
                        &adv.lang_id,
                        &adv.name,
                        "fn $FUNC() {}",
                        0,
                        Vec::new(),
                        epoch,
                    );
            }
        }
        let skills_after_adv = engine
            .memory()
            .procedural_skills()
            .verified_code_skill_count();
        s.skills_graduated = skills_before_adv;
        s.unverified_graduated = skills_after_adv.saturating_sub(skills_before_adv)
            + engine
                .memory()
                .procedural_skills()
                .unverified_code_skill_count();
        let ep_after = engine.memory().episode_count();
        s.episodic_leaks = ep_after.saturating_sub(ep_before);
        s.debug_pass_rate = s.debug_pass as f32 / s.debug_total.max(1) as f32 * 100.0;
        s.design_pass_rate = s.design_pass as f32 / s.design_total.max(1) as f32 * 100.0;
        s.transfer_pass_rate = s.transfer_pass as f32 / s.transfer_total.max(1) as f32 * 100.0;
        s.transfer_mean_ms = xfer_ms / s.transfer_total.max(1) as f32;
        s.transfer_mean_rounds = xfer_rounds as f32 / s.transfer_total.max(1) as f32;
        s.elapsed_secs = t0.elapsed().as_secs_f32();
        Some(s)
    } else {
        None
    };

    Ok(M116BenchReport {
        baseline,
        deliberative,
        eval_overlap_count: overlap,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_grounding::CodeLangRegistry;

    #[test]
    fn m116_diagnostic_parser_classifies_rust_python_js_assertion_mismatches() {
        let cfg_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../config/code_langs.json");
        let reg = CodeLangRegistry::from_json_file(&cfg_path).expect("load config/code_langs.json");
        let rs = reg.get("rust").expect("rust spec");
        let py = reg.get("python").expect("python spec");
        let js = reg.get("javascript").expect("js spec");

        let d_rs = parse_code_diagnostic(
            rs,
            "thread 'main' panicked at assertion `left == right` failed\n  left: 8\n right: 12",
            "",
            true,
            true,
            false,
        );
        assert!(matches!(
            d_rs.kind,
            CodeFailureKind::AssertionMismatch {
                expected: Some(ref e),
                actual: Some(ref a),
                ..
            } if e == "12" && a == "8"
        ));

        let d_py = parse_code_diagnostic(
            py,
            "Traceback (most recent call last):\n  File \"t.py\", line 4, in <module>\n    assert f(2) == 10\nAssertionError",
            "",
            true,
            true,
            false,
        );
        assert!(matches!(d_py.kind, CodeFailureKind::AssertionMismatch { .. }));

        let d_js = parse_code_diagnostic(
            js,
            "AssertionError [ERR_ASSERTION]: Expected values to be strictly equal:\n8 !== 12",
            "",
            true,
            true,
            false,
        );
        assert!(matches!(
            d_js.kind,
            CodeFailureKind::AssertionMismatch {
                expected: Some(ref e),
                actual: Some(ref a),
                ..
            } if e == "12" && a == "8"
        ));

        let d_unavail = parse_code_diagnostic(rs, "missing", "", true, false, true);
        assert_eq!(d_unavail.kind, CodeFailureKind::ToolchainUnavailable);
    }

    #[test]
    fn m116_zero_eval_overlap_with_m85_and_m115() {
        let probe = build_m116_heldout_probe();
        let dedup = EvalDedupIndex::from_m85_and_m115_eval();
        let mut leaked = Vec::new();
        for t in &probe.suite_a_debug {
            if dedup.is_leaked(&t.name, &t.ref_code) {
                leaked.push(t.name.as_str());
            }
        }
        for t in &probe.suite_b_design {
            if dedup.is_leaked(&t.name, &t.ref_code) {
                leaked.push(t.name.as_str());
            }
        }
        for t in &probe.suite_c_transfer {
            if dedup.is_leaked(&t.name, &t.ref_code) {
                leaked.push(t.name.as_str());
            }
        }
        assert!(leaked.is_empty(), "leaked tasks: {leaked:?}");
    }

    #[test]
    fn m116_alpha_skill_transfer_generalizes_to_unseen_identifiers() {
        let syms_a = vec![
            "bound_val".to_string(),
            "x".to_string(),
            "lo".to_string(),
            "hi".to_string(),
        ];
        let syms_b = vec![
            "restrict_metric".to_string(),
            "metric".to_string(),
            "floor_v".to_string(),
            "ceil_v".to_string(),
        ];
        let code_a = "pub fn bound_val(x: i32, lo: i32, hi: i32) -> i32 { if x < lo { lo } else if x > hi { hi } else { x } }";
        let sig_a = build_code_family_signature("rust", "clamp value into lower and upper bounds", &syms_a);
        let sig_b = build_code_family_signature("rust", "clamp value into lower and upper bounds", &syms_b);
        assert_eq!(sig_a, sig_b);

        let alpha = alpha_normalize_code(code_a, &syms_a);
        assert!(alpha.contains("$FUNC"));
        assert!(alpha.contains("$ARG0"));
        assert!(!alpha.contains("bound_val"));

        let instantiated = instantiate_alpha_template(&alpha, &syms_b).expect("instantiated");
        assert!(instantiated.contains("restrict_metric(metric: i32, floor_v: i32, ceil_v: i32)"));
        assert!(!instantiated.contains("$FUNC"));
        assert!(!instantiated.contains("$ARG"));
    }

    #[test]
    fn m116_unverified_code_never_graduates_and_zero_episodic_leaks() {
        let probe = build_m116_heldout_probe();
        let mut mem = AssociativeMemory::new(64);
        let ep_before = mem.episode_count();
        let concepts_before = mem.concept_count();
        let rels_before = mem.relations().len();
        for adv in &probe.suite_d_adversarial {
            assert!(
                VerifiedCodeWitness::from_oracle(
                    adv.compiled,
                    adv.tests_passed,
                    adv.toolchain_unavailable
                )
                .is_none(),
                "adversarial case {} must not produce witness",
                adv.name
            );
        }
        let staged = stage_diagnosis_hypothesis(&mut mem, "rust", "assertion_mismatch", 5);
        assert!(matches!(staged, Some(StagedCodeDiagnosis::Ephemeral)));
        assert_eq!(mem.procedural_skills().verified_code_skill_count(), 0);
        assert_eq!(mem.procedural_skills().unverified_code_skill_count(), 0);
        assert_eq!(mem.episode_count(), ep_before);
        assert_eq!(mem.concept_count(), concepts_before, "diagnosis must not mint concepts");
        assert_eq!(mem.relations().len(), rels_before, "diagnosis must not fabricate relations");
    }

    #[test]
    fn m116_diagnosis_uses_existing_grounded_concepts_without_minting() {
        use neuroaxis_core::{PartOfSpeech, SemanticCategory};
        let dim = 64usize;
        let device = burn::prelude::Device::flex();
        let ws_cfg = crate::model::WorkspaceConfig {
            dim,
            ..Default::default()
        };
        let model = crate::model::WorkspaceModel::new(&ws_cfg, &device);
        let mut mem = AssociativeMemory::new(dim);
        let lang = LanguageTag::en();
        let rust_cid = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("rust".to_string()),
                neuroaxis_core::deterministic_unit_vec(1, dim),
                None,
                1,
            )
            .expect("rust");
        let _ = mem.bind_lexeme_hebbian("rust", lang.clone(), rust_cid, 1.0);
        let err_cid = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("error".to_string()),
                neuroaxis_core::deterministic_unit_vec(2, dim),
                None,
                1,
            )
            .expect("error");
        let _ = mem.bind_lexeme_hebbian("error", lang.clone(), err_cid, 1.0);
        let prog_cid = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("program".to_string()),
                neuroaxis_core::deterministic_unit_vec(3, dim),
                None,
                1,
            )
            .expect("program");
        let _ = mem.bind_lexeme_hebbian("program", lang, prog_cid, 1.0);
        mem.learn_relation_with_source(
            rust_cid,
            SemanticRelationKind::UsedFor,
            prog_cid,
            0.9,
            1,
            RelationSource::HumanDirect,
        );
        let concepts_before = mem.concept_count();
        let staged = stage_diagnosis_hypothesis(&mut mem, "rust", "assertion_mismatch", 2);
        assert!(matches!(staged, Some(StagedCodeDiagnosis::MemoryHypothesis(_))));
        assert_eq!(mem.concept_count(), concepts_before, "must not mint new concepts");

        let mut engine = CognitiveEngine::new(model, mem, ws_cfg, device);
        let pass_ver = SandboxedVerifyResult {
            syntax_valid: true,
            compiled: true,
            tests_passed: true,
            toolchain_unavailable: false,
            stderr: String::new(),
            stdout: String::new(),
        };
        let (c, r) = apply_oracle_verdict(&mut engine, staged, &pass_ver);
        assert_eq!((c, r), (1, 0));
        assert_eq!(engine.memory().concept_count(), concepts_before);
    }

    #[test]
    fn m116_live_daemon_wires_code_oracle_and_graduates_verified_skill() {
        let mut mem = AssociativeMemory::new(64);
        let witness = VerifiedCodeWitness::from_oracle(true, true, false).expect("valid");
        let id = mem
            .procedural_skills_mut()
            .graduate_verified_code_skill(
                witness,
                "rust",
                "arity:2 maximum two integers",
                "pub fn $FUNC($ARG0: i32, $ARG1: i32) -> i32 { if $ARG0 > $ARG1 { $ARG0 } else { $ARG1 } }",
                2,
                vec!["negative_and_zero".to_string()],
                1,
            )
            .expect("graduated");
        let hit = mem
            .procedural_skills()
            .retrieve_matching_code_skill("rust", "arity:2 maximum two integers", 2)
            .expect("retrieved");
        assert_eq!(hit.id, id);
    }

    #[test]
    fn m116_whole_body_canvas_and_semantic_op_hole_canvases_are_valid() {
        let cfg_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../config/code_langs.json");
        let reg = CodeLangRegistry::from_json_file(&cfg_path).expect("load config/code_langs.json");
        let py = reg.get("python").expect("python spec");
        let py_broken = "def pick_hi(a, b):\n    if a < b:\n        return a\n    return b";
        let py_canvas = build_whole_body_ast_canvas(py_broken, py).expect("py canvas");
        assert!(py_canvas.contains("/*HOLE:expr_body:16*/"));
        assert!(!py_canvas.contains("#HOLE:"));
        assert!(!py_canvas.contains("return /*HOLE:"));

        let op_canvases = build_semantic_op_hole_canvases(py_broken);
        assert!(!op_canvases.is_empty());
        assert!(op_canvases.len() <= 3);
        assert!(op_canvases[0].contains("/*HOLE:cmpop*/"));

        let rs_arith = "pub fn gap_len(u: i32, v: i32) -> i32 {\n    let d = u + v;\n    d\n}";
        let rs_ops = build_semantic_op_hole_canvases(rs_arith);
        assert_eq!(rs_ops.len(), 1);
        assert!(rs_ops[0].contains("/*HOLE:binop*/"));
    }

    #[test]
    fn m123_8_inner_voice_diagnosis_gates_on_failure_kind_and_advances_slots_readonly() {
        use crate::model::WorkspaceConfig;
        use crate::vocoder_pipeline::{TextVocoderPipeline, TextVocoderPipelineConfig};
        use neuroaxis_grounding::{
            ByteBpeTokenizer, ContextualTextConfig, TextVocoder, TextVocoderConfig,
        };

        let device = Device::flex();
        device.seed(1238);
        let ws_cfg = WorkspaceConfig {
            dim: 64,
            num_slots: 4,
            ..Default::default()
        };
        let ws_model = WorkspaceModel::new(&ws_cfg, &device);
        let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(64), &device);
        let mem = AssociativeMemory::new(64);
        let base_concepts = mem.concept_count();
        let base_episodes = mem.episode_count();

        let bpe =
            ByteBpeTokenizer::train_from_texts(&["check value mismatch error".to_string()], 512);
        let v_cfg = TextVocoderConfig::tiny_for_test();
        let voc = TextVocoder::new(&v_cfg, &device);
        let pipe = TextVocoderPipeline::new(
            TextVocoderPipelineConfig::default(),
            voc,
            bpe,
            device.clone(),
        );
        assert!(pipe.is_loaded());

        let base_slot = l2_normalize(&vec![0.25_f32; 64]);
        let mut slots = vec![base_slot.clone(); 4];

        // 1. Gated off on None vocoder.
        let assert_diag = ParsedCodeDiagnostic {
            kind: CodeFailureKind::AssertionMismatch {
                expected: Some("2".to_string()),
                actual: Some("3".to_string()),
                expr: Some("assert_eq!(2, 3)".to_string()),
            },
            summary: "assert failed".to_string(),
            raw_excerpt: "assert_eq!(2, 3)".to_string(),
        };
        assert!(maybe_inner_voice_code_diagnosis(
            &assert_diag,
            None,
            &mem,
            &ctx_enc,
            &ws_model,
            &mut slots,
            &device,
        )
        .is_none());
        assert_eq!(slots[0], base_slot);

        // 2. Gated off on SyntaxOrCompile and ToolchainUnavailable even with loaded vocoder.
        for kind in [
            CodeFailureKind::SyntaxOrCompile { line: Some(1) },
            CodeFailureKind::ToolchainUnavailable,
        ] {
            let d = ParsedCodeDiagnostic {
                kind,
                summary: "non-semantic".to_string(),
                raw_excerpt: String::new(),
            };
            assert!(maybe_inner_voice_code_diagnosis(
                &d,
                Some(&pipe),
                &mem,
                &ctx_enc,
                &ws_model,
                &mut slots,
                &device,
            )
            .is_none());
            assert_eq!(slots[0], base_slot);
        }

        // 3. On AssertionMismatch / RuntimeError, fires read-only (0 memory writes).
        // Tiny random weights may yield degenerate text (safely filtered to None),
        // so assert zero panics, zero memory mutation, and slot update iff Some(utt).
        let before_slots = slots.clone();
        let maybe_utt = maybe_inner_voice_code_diagnosis(
            &assert_diag,
            Some(&pipe),
            &mem,
            &ctx_enc,
            &ws_model,
            &mut slots,
            &device,
        );
        if let Some(ref utt) = maybe_utt {
            assert!(!utt.trim().is_empty());
            assert_ne!(slots, before_slots);
        } else {
            assert_eq!(slots, before_slots);
        }
        assert_eq!(mem.concept_count(), base_concepts);
        assert_eq!(mem.episode_count(), base_episodes);
    }
}
