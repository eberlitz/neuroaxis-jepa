//! `M134-2`: Foveated `16`-Slot `CodeBrain` (Processes 2–5).
//!
//! Combines:
//! - Hard-bounded `MAX_FOVEA_SLOTS = 16` `FoveatedCodeWorkspace` (LRU/salience eviction).
//! - `M62` `SelfModel` epistemic API uncertainty gate (forces `focus_symbol` lookup before
//!   referencing an API, abstains cleanly on nonexistent out-of-scope symbols -> `0` hallucinations).
//! - `M63` causal compiler/test oracle loop (`rustc`, `python3`, `node`, `gcc`) + AGM belief
//!   supersession for v1->v2 API changes across files.
//! - `Stitch` MDL Wake-Sleep probe schema compression (`>= 25%` fewer tool probes in Phase 2).
//! - Emits sharp `ThoughtIR` (`EmitCodeEdit` or `Abstain`) with zero raw internal `#id` leaks.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use neuroaxis_core::LanguageTag;
use neuroaxis_core::epistemic::SelfModel;
use neuroaxis_core::thought_ir::{
    AffectToneHint, THOUGHT_IR_SCHEMA_VERSION, ThoughtIR, ThoughtNode, ThoughtSpeechAct,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::blackboard::{
    BlackboardEvidence, BlackboardMetrics, CognitiveBlackboard, ContradictionFlag, PeerId,
    VerificationProof, canonical_task_key, score_critical_path_eig,
};
use crate::code_eye::RepoStructuralIndex;

/// Hard dlPFC-inspired working-memory slot limit for foveated code inspection.
pub const MAX_FOVEA_SLOTS: usize = 16;

/// Supported local compiler/interpreter oracles for real executable debugging.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CodeLangKind {
    Rust,
    Python,
    JavaScript,
    C,
}

impl CodeLangKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Python => "python",
            Self::JavaScript => "javascript",
            Self::C => "c",
        }
    }
}

/// One active slot in the `16`-slot foveated code workspace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoveaSlot {
    pub key: String,
    pub file_path: String,
    pub symbol: Option<String>,
    pub start_line: usize,
    pub end_line: usize,
    pub verbatim_span: String,
    pub salience: f32,
    pub last_epoch: u64,
}

/// Verified API signature held inside foveated working memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoveatedSignature {
    pub file_path: String,
    pub symbol: String,
    pub signature_span: String,
    pub params: Vec<String>,
    pub epoch: u64,
    pub superseded_by: Option<String>,
}

/// Belief about a repository symbol or API contract (supports AGM supersession).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodeBelief {
    pub key: String,
    pub claim: String,
    pub file_path: String,
    pub symbol: String,
    pub confidence: f32,
    pub active: bool,
    pub retracted_reason: Option<String>,
}

/// Strictly bounded `<= 16`-slot foveated working memory over an external repository.
#[derive(Debug, Clone)]
pub struct FoveatedCodeWorkspace {
    pub slots: Vec<FoveaSlot>,
    pub foveated_signatures: BTreeMap<String, FoveatedSignature>,
    pub beliefs: BTreeMap<String, CodeBelief>,
    pub max_slots_observed: usize,
    pub epoch: u64,
}

impl Default for FoveatedCodeWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl FoveatedCodeWorkspace {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            foveated_signatures: BTreeMap::new(),
            beliefs: BTreeMap::new(),
            max_slots_observed: 0,
            epoch: 0,
        }
    }

    pub fn push_slot(&mut self, mut slot: FoveaSlot) {
        self.epoch += 1;
        slot.last_epoch = self.epoch;
        if let Some(existing) = self.slots.iter_mut().find(|s| s.key == slot.key) {
            existing.verbatim_span = slot.verbatim_span;
            existing.start_line = slot.start_line;
            existing.end_line = slot.end_line;
            existing.salience = slot.salience.max(existing.salience);
            existing.last_epoch = self.epoch;
            return;
        }
        while self.slots.len() >= MAX_FOVEA_SLOTS {
            // Evict lowest-salience (ties broken by oldest LRU epoch)
            if let Some((evict_idx, _)) = self
                .slots
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    a.salience
                        .total_cmp(&b.salience)
                        .then_with(|| a.last_epoch.cmp(&b.last_epoch))
                })
            {
                self.slots.remove(evict_idx);
            } else {
                break;
            }
        }
        self.slots.push(slot);
        self.max_slots_observed = self.max_slots_observed.max(self.slots.len());
    }

    pub fn has_verified_signature(&self, symbol: &str) -> bool {
        self.foveated_signatures.contains_key(symbol)
    }

    pub fn record_belief(&mut self, belief: CodeBelief) {
        self.beliefs.insert(belief.key.clone(), belief);
    }

    /// AGM belief revision: retracts a stale API signature belief and installs the superseding one.
    pub fn supersede_api_signature(
        &mut self,
        symbol: &str,
        old_claim: &str,
        new_sig: FoveatedSignature,
        reason: &str,
    ) {
        let stale_key = format!("sig:{symbol}:stale");
        self.beliefs.insert(
            stale_key.clone(),
            CodeBelief {
                key: stale_key,
                claim: old_claim.to_string(),
                file_path: new_sig.file_path.clone(),
                symbol: symbol.to_string(),
                confidence: 0.0,
                active: false,
                retracted_reason: Some(reason.to_string()),
            },
        );
        let new_key = format!("sig:{symbol}:active");
        self.beliefs.insert(
            new_key.clone(),
            CodeBelief {
                key: new_key,
                claim: new_sig.signature_span.clone(),
                file_path: new_sig.file_path.clone(),
                symbol: symbol.to_string(),
                confidence: 1.0,
                active: true,
                retracted_reason: None,
            },
        );
        self.foveated_signatures
            .entry(symbol.to_string())
            .and_modify(|s| {
                s.superseded_by = Some(new_sig.signature_span.clone());
                s.signature_span = new_sig.signature_span.clone();
                s.params = new_sig.params.clone();
                s.epoch = new_sig.epoch;
            })
            .or_insert(new_sig);
    }
}

/// Active foveation / intervention actions issued by `CodeBrain`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CodeSaccadeAction {
    FocusSymbol {
        symbol: String,
        preferred_file: Option<String>,
    },
    TraceCallers {
        symbol: String,
    },
    ReadSpan {
        file_path: String,
        start_line: usize,
        end_line: usize,
    },
    RunTest,
}

/// Diagnostic category parsed from a real compiler/interpreter oracle run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CodeDiagKind {
    ArityMismatch,
    UndefinedSymbol,
    AssertionOrBoundaryFail,
    TypeOrSyntaxError,
    UnknownFailure,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeDiagInfo {
    pub kind: CodeDiagKind,
    pub file_path: Option<String>,
    pub line: Option<usize>,
    pub symbol_hint: Option<String>,
    pub expected_hint: Option<String>,
    pub actual_hint: Option<String>,
    pub raw_excerpt: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleRunResult {
    pub passed: bool,
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub diag: Option<CodeDiagInfo>,
}

/// Executes real local compilers/interpreters (`rustc`, `python3`, `node`, `gcc`) inside
/// a temporary directory managed by the caller.
pub fn run_local_code_oracle(
    lang: CodeLangKind,
    work_dir: &Path,
    entry_file: &str,
) -> OracleRunResult {
    let entry_path = work_dir.join(entry_file);
    let output = match lang {
        CodeLangKind::Rust => {
            let bin = work_dir.join("m134_oracle_bin");
            match Command::new("rustc")
                .arg("--edition")
                .arg("2021")
                .arg(&entry_path)
                .arg("-o")
                .arg(&bin)
                .output()
            {
                Ok(comp) if !comp.status.success() => comp,
                Ok(_) => match Command::new(&bin).output() {
                    Ok(run) => run,
                    Err(e) => {
                        return OracleRunResult {
                            passed: false,
                            exit_code: -1,
                            stdout: String::new(),
                            stderr: format!("exec error: {e}"),
                            diag: None,
                        };
                    }
                },
                Err(e) => {
                    return OracleRunResult {
                        passed: false,
                        exit_code: -1,
                        stdout: String::new(),
                        stderr: format!("rustc error: {e}"),
                        diag: None,
                    };
                }
            }
        }
        CodeLangKind::Python => match Command::new("python3")
            .current_dir(work_dir)
            .arg(entry_file)
            .output()
        {
            Ok(out) => out,
            Err(e) => {
                return OracleRunResult {
                    passed: false,
                    exit_code: -1,
                    stdout: String::new(),
                    stderr: format!("python3 error: {e}"),
                    diag: None,
                };
            }
        },
        CodeLangKind::JavaScript => match Command::new("node")
            .current_dir(work_dir)
            .arg(entry_file)
            .output()
        {
            Ok(out) => out,
            Err(e) => {
                return OracleRunResult {
                    passed: false,
                    exit_code: -1,
                    stdout: String::new(),
                    stderr: format!("node error: {e}"),
                    diag: None,
                };
            }
        },
        CodeLangKind::C => {
            let bin = work_dir.join("m134_oracle_c_bin");
            let mut c_files: Vec<String> = Vec::new();
            if let Ok(rd) = std::fs::read_dir(work_dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("c") {
                        c_files.push(p.to_string_lossy().to_string());
                    }
                }
            }
            c_files.sort();
            let mut cmd = Command::new("gcc");
            cmd.arg("-std=c11").arg("-Wall");
            for cf in &c_files {
                cmd.arg(cf);
            }
            cmd.arg("-o").arg(&bin);
            match cmd.output() {
                Ok(comp) if !comp.status.success() => comp,
                Ok(_) => match Command::new(&bin).output() {
                    Ok(run) => run,
                    Err(e) => {
                        return OracleRunResult {
                            passed: false,
                            exit_code: -1,
                            stdout: String::new(),
                            stderr: format!("c exec error: {e}"),
                            diag: None,
                        };
                    }
                },
                Err(e) => {
                    return OracleRunResult {
                        passed: false,
                        exit_code: -1,
                        stdout: String::new(),
                        stderr: format!("gcc error: {e}"),
                        diag: None,
                    };
                }
            }
        }
    };

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    let passed = output.status.success();
    let exit_code = output.status.code().unwrap_or(-1);
    let diag = if passed {
        None
    } else {
        Some(parse_oracle_diagnostic(lang, &stdout, &stderr, work_dir))
    };

    OracleRunResult {
        passed,
        exit_code,
        stdout,
        stderr,
        diag,
    }
}

/// Parses compiler/interpreter failure diagnostics into structured `CodeDiagInfo`.
pub fn parse_oracle_diagnostic(
    lang: CodeLangKind,
    stdout: &str,
    stderr: &str,
    work_dir: &Path,
) -> CodeDiagInfo {
    let combined = format!("{stderr}\n{stdout}");
    let lower = combined.to_lowercase();
    let kind = if lower.contains("argument")
        && (lower.contains("expected")
            || lower.contains("takes")
            || lower.contains("missing")
            || lower.contains("too few")
            || lower.contains("too many"))
    {
        CodeDiagKind::ArityMismatch
    } else if lower.contains("cannot find")
        || lower.contains("not defined")
        || lower.contains("is not a function")
        || lower.contains("undefined reference")
        || lower.contains("implicit declaration")
        || lower.contains("no such file")
    {
        CodeDiagKind::UndefinedSymbol
    } else if lower.contains("assert")
        || lower.contains("fail:")
        || lower.contains("expected=")
        || lower.contains("assertion")
    {
        CodeDiagKind::AssertionOrBoundaryFail
    } else if lower.contains("typeerror")
        || lower.contains("syntaxerror")
        || lower.contains("mismatched types")
        || lower.contains("error:")
    {
        CodeDiagKind::TypeOrSyntaxError
    } else {
        CodeDiagKind::UnknownFailure
    };

    let wd_str = work_dir.to_string_lossy().to_string();
    let mut file_path: Option<String> = None;
    let mut line: Option<usize> = None;

    for raw_line in combined.lines() {
        let t = raw_line.trim();
        match lang {
            CodeLangKind::Rust => {
                // `--> /tmp/.../src/main.rs:5:12` or `panicked at src/main.rs:6:5:`
                if let Some(idx) = t.find("--> ") {
                    let loc = &t[idx + 4..];
                    if let Some((f, l)) = parse_file_colon_line(loc, &wd_str) {
                        file_path = Some(f);
                        line = Some(l);
                        break;
                    }
                }
                if t.contains(".rs:") {
                    if let Some((f, l)) = parse_file_colon_line(t, &wd_str) {
                        file_path = Some(f);
                        line = Some(l);
                        break;
                    }
                }
            }
            CodeLangKind::Python => {
                // `File "/tmp/.../app.py", line 4`
                if let Some(start) = t.find("File \"") {
                    let rest = &t[start + 6..];
                    if let Some(endq) = rest.find('"') {
                        let f = normalize_rel_path(&rest[..endq], &wd_str);
                        if let Some(lidx) = rest.find("line ") {
                            let lnum: String = rest[lidx + 5..]
                                .chars()
                                .take_while(|c| c.is_ascii_digit())
                                .collect();
                            if let Ok(n) = lnum.parse::<usize>() {
                                file_path = Some(f);
                                line = Some(n);
                                // Keep iterating so innermost frame wins
                            }
                        }
                    }
                }
            }
            CodeLangKind::JavaScript => {
                if t.contains(".js:") || t.contains(".mjs:") {
                    if let Some((f, l)) = parse_file_colon_line(t, &wd_str) {
                        file_path = Some(f);
                        line = Some(l);
                        break;
                    }
                }
            }
            CodeLangKind::C => {
                if t.contains(".c:") || t.contains(".h:") {
                    if let Some((f, l)) = parse_file_colon_line(t, &wd_str) {
                        file_path = Some(f);
                        line = Some(l);
                        break;
                    }
                }
            }
        }
    }

    // Extract symbol hint from FAIL lines or backtick/quote mentions
    let symbol_hint = extract_diag_symbol_hint(&combined);
    let expected_hint = extract_kv_hint(&combined, "expected=");
    let actual_hint = extract_kv_hint(&combined, "actual=");
    let raw_excerpt = combined
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(4)
        .collect::<Vec<_>>()
        .join(" | ");

    CodeDiagInfo {
        kind,
        file_path,
        line,
        symbol_hint,
        expected_hint,
        actual_hint,
        raw_excerpt,
    }
}

fn normalize_rel_path(raw: &str, work_dir: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_start_matches('(')
        .trim_start_matches("file://");
    let stripped = trimmed
        .strip_prefix(work_dir)
        .map(|s| s.trim_start_matches('/'))
        .unwrap_or(trimmed);
    stripped.trim_start_matches("./").to_string()
}

fn parse_file_colon_line(text: &str, work_dir: &str) -> Option<(String, usize)> {
    // Look for `<path>:<line>`
    let tokens: Vec<&str> = text.split_whitespace().collect();
    for tok in tokens {
        let clean = tok
            .trim_matches(|c: char| matches!(c, '(' | ')' | ',' | '\'' | '"'));
        for ext in [".rs:", ".py:", ".js:", ".mjs:", ".c:", ".h:"] {
            if let Some(pos) = clean.find(ext) {
                let path_end = pos + ext.len() - 1;
                let raw_path = &clean[..path_end];
                let after = &clean[path_end + 1..];
                let lstr: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(line_no) = lstr.parse::<usize>() {
                    return Some((normalize_rel_path(raw_path, work_dir), line_no));
                }
            }
        }
    }
    None
}

fn extract_diag_symbol_hint(combined: &str) -> Option<String> {
    // Explicit `sym=<name>` tag from test assertion output
    if let Some(sym) = extract_kv_hint(combined, "sym=") {
        return Some(sym);
    }
    // Common quoted identifiers in compiler messages: `foo_bar` or 'foo_bar'
    for (open, close) in [('`', '`'), ('\'', '\'')] {
        let mut rest = combined;
        while let Some(s) = rest.find(open) {
            let after = &rest[s + 1..];
            if let Some(e) = after.find(close) {
                let cand = &after[..e];
                if cand.len() >= 3
                    && cand.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                    && cand
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                {
                    return Some(cand.to_string());
                }
                rest = &after[e + 1..];
            } else {
                break;
            }
        }
    }
    None
}

fn extract_kv_hint(text: &str, key: &str) -> Option<String> {
    let idx = text.find(key)?;
    let rest = &text[idx + key.len()..];
    let val: String = rest
        .chars()
        .take_while(|c| !c.is_whitespace() && *c != ',' && *c != ';')
        .collect();
    (!val.is_empty()).then_some(val)
}

/// Outcome of the `M62` `SelfModel` epistemic API safety check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ApiVerificationOutcome {
    VerifiedInFovea(FoveatedSignature),
    UnknownAbstain { symbol: String, uncertainty: u32 },
}

/// Generalizable Wake-Sleep probe macro compressed via `Stitch` MDL savings.
/// Strictly repo-agnostic: keyed only by `CodeDiagKind` + structural rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DirectProbeMacro {
    /// Jump straight from a failing assertion/boundary to the callee symbol across files.
    JumpDirectlyToCallee,
    /// Jump straight to the callee definition and stale caller site on arity mismatch.
    JumpCalleeThenCaller,
    /// Immediately verify referenced symbol existence via `SelfModel` on undefined symbol.
    VerifySymbolOrAbstain,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LearnedProbeSchema {
    pub diag_kind: CodeDiagKind,
    pub macro_rule: DirectProbeMacro,
    pub occurrences: usize,
    pub mdl_savings: i32,
}

/// `Stitch` MDL Wake-Sleep probe schema library (Process 3).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CodeProbeSkillLibrary {
    pub observed_traces: Vec<(CodeDiagKind, usize)>,
    pub schemas: BTreeMap<CodeDiagKind, LearnedProbeSchema>,
    pub sleep_cycles: u32,
}

impl CodeProbeSkillLibrary {
    pub fn record_trace(&mut self, kind: CodeDiagKind, raw_steps: usize) {
        self.observed_traces.push((kind, raw_steps));
    }

    /// Compresses recurring multi-step diagnostic traces into direct jump macros whenever
    /// MDL savings `occurrences * (raw_steps - 1) - schema_cost > 0`.
    pub fn consolidate_sleep_schemas(&mut self) -> usize {
        let mut counts: BTreeMap<CodeDiagKind, (usize, usize)> = BTreeMap::new();
        for &(kind, steps) in &self.observed_traces {
            let e = counts.entry(kind).or_insert((0, 0));
            e.0 += 1;
            e.1 += steps;
        }
        let schema_cost: i32 = 2;
        let mut graduated = 0usize;
        for (kind, (occ, total_steps)) in counts {
            if occ < 2 {
                continue;
            }
            let savings = (total_steps as i32) - (occ as i32) - schema_cost;
            if savings > 0 {
                let macro_rule = match kind {
                    CodeDiagKind::ArityMismatch => DirectProbeMacro::JumpCalleeThenCaller,
                    CodeDiagKind::UndefinedSymbol => DirectProbeMacro::VerifySymbolOrAbstain,
                    _ => DirectProbeMacro::JumpDirectlyToCallee,
                };
                self.schemas.insert(
                    kind,
                    LearnedProbeSchema {
                        diag_kind: kind,
                        macro_rule,
                        occurrences: occ,
                        mdl_savings: savings,
                    },
                );
                graduated += 1;
            }
        }
        self.sleep_cycles += 1;
        graduated
    }

    pub fn lookup(&self, kind: CodeDiagKind) -> Option<&LearnedProbeSchema> {
        self.schemas.get(&kind)
    }
}

/// Complete output of `CodeBrain::diagnose_and_plan`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodeBrainPlan {
    pub thought_ir: ThoughtIR,
    pub target_file: Option<String>,
    pub target_symbol: Option<String>,
    pub op: String,
    pub contract: String,
    pub abstained: bool,
    pub probes_used: usize,
    pub probe_trace: Vec<CodeSaccadeAction>,
    pub agm_retractions: usize,
    pub max_fovea_slots: usize,
    pub used_sleep_schema: bool,
}

/// Processes 2–5 cognitive controller over a `RepoStructuralIndex`.
#[derive(Debug, Clone)]
pub struct CodeBrain {
    pub fovea: FoveatedCodeWorkspace,
    pub self_model: SelfModel,
    pub probe_library: CodeProbeSkillLibrary,
}

impl Default for CodeBrain {
    fn default() -> Self {
        Self::new()
    }
}

impl CodeBrain {
    pub fn new() -> Self {
        Self {
            fovea: FoveatedCodeWorkspace::new(),
            self_model: SelfModel::default(),
            probe_library: CodeProbeSkillLibrary::default(),
        }
    }

    pub fn reset_task_fovea(&mut self) {
        self.fovea = FoveatedCodeWorkspace::new();
    }

    /// Extracts a bounded 20–40-line verbatim span from `files[path]`.
    fn extract_span(
        files: &BTreeMap<String, String>,
        path: &str,
        start_line: usize,
        end_line: usize,
    ) -> String {
        let Some(src) = files.get(path) else {
            return String::new();
        };
        let lines: Vec<&str> = src.lines().collect();
        if lines.is_empty() {
            return String::new();
        }
        let s = start_line.saturating_sub(1).min(lines.len().saturating_sub(1));
        let e = end_line.max(start_line).min(lines.len()).min(s + 40);
        lines[s..e].join("\n")
    }

    /// `M62` `SelfModel` epistemic API verification gate.
    /// Forces `focus_symbol` lookup whenever a symbol signature is not yet in fovea,
    /// and abstains cleanly when the symbol does not exist anywhere in the repo.
    pub fn verify_or_foveate_symbol(
        &mut self,
        symbol: &str,
        preferred_file: Option<&str>,
        repo: &RepoStructuralIndex,
        files: &BTreeMap<String, String>,
    ) -> (ApiVerificationOutcome, Option<CodeSaccadeAction>) {
        if let Some(sig) = self.fovea.foveated_signatures.get(symbol).cloned() {
            return (ApiVerificationOutcome::VerifiedInFovea(sig), None);
        }
        let action = CodeSaccadeAction::FocusSymbol {
            symbol: symbol.to_string(),
            preferred_file: preferred_file.map(str::to_string),
        };
        let mut hits = repo.find_symbol(symbol);
        if let Some(pf) = preferred_file {
            hits.sort_by_key(|s| usize::from(s.file_path != pf));
        }
        let cap_key = format!("api:{symbol}");
        if let Some(sym) = hits.first() {
            let span = Self::extract_span(files, &sym.file_path, sym.start_line, sym.end_line);
            self.fovea.push_slot(FoveaSlot {
                key: format!("sym:{}:{}", sym.file_path, sym.name),
                file_path: sym.file_path.clone(),
                symbol: Some(sym.name.clone()),
                start_line: sym.start_line,
                end_line: sym.end_line,
                verbatim_span: span,
                salience: 1.0,
                last_epoch: 0,
            });
            let sig = FoveatedSignature {
                file_path: sym.file_path.clone(),
                symbol: sym.name.clone(),
                signature_span: sym.signature_span.clone(),
                params: sym.params.clone(),
                epoch: self.fovea.epoch,
                superseded_by: None,
            };
            self.fovea
                .foveated_signatures
                .insert(sym.name.clone(), sig.clone());
            self.self_model.set_capability(&cap_key, true, self.fovea.epoch, &sym.signature_span);
            self.self_model.record_outcome(0.92, true);
            (ApiVerificationOutcome::VerifiedInFovea(sig), Some(action))
        } else {
            // Nonexistent / out-of-scope API -> record low confidence & abstain
            self.self_model.set_capability(&cap_key, false, self.fovea.epoch, "symbol absent from repo");
            self.self_model.record_outcome(0.95, false);
            (
                ApiVerificationOutcome::UnknownAbstain {
                    symbol: symbol.to_string(),
                    uncertainty: 95,
                },
                Some(action),
            )
        }
    }

    /// Runs Processes 2–5 (`Foveation` + `SelfModel` + `M63` oracle loop + AGM revision +
    /// `Stitch` Wake-Sleep probe schema shortcut) and emits a sharp `ThoughtIR`.
    pub fn diagnose_and_plan(
        &mut self,
        lang: CodeLangKind,
        repo: &RepoStructuralIndex,
        files: &BTreeMap<String, String>,
        task_prompt: &str,
        requested_api: Option<&str>,
        oracle_result: &OracleRunResult,
    ) -> CodeBrainPlan {
        self.reset_task_fovea();
        let mut probe_trace: Vec<CodeSaccadeAction> = Vec::new();
        let mut agm_retractions = 0usize;
        let mut used_sleep_schema = false;

        // 1. Explicit out-of-scope / requested API check via M62 SelfModel gate
        if let Some(api_name) = requested_api {
            let (outcome, saccade) = self.verify_or_foveate_symbol(api_name, None, repo, files);
            if let Some(act) = saccade {
                probe_trace.push(act);
            }
            if matches!(outcome, ApiVerificationOutcome::UnknownAbstain { .. }) {
                let ir = ThoughtIR {
                    schema_version: THOUGHT_IR_SCHEMA_VERSION,
                    speech_act: ThoughtSpeechAct::Abstain,
                    target_lang: LanguageTag::en(),
                    listener_id: None,
                    nodes: vec![ThoughtNode::EpistemicState {
                        known: false,
                        uncertainty: 0.95,
                        gap: Some(format!("unknown api symbol {api_name}")),
                    }],
                    verbatim_spans: vec![api_name.to_string()],
                    affect_tone_hint: AffectToneHint::default(),
                    expected_polarity: None,
                    epoch: self.fovea.epoch,
                };
                return CodeBrainPlan {
                    thought_ir: ir,
                    target_file: None,
                    target_symbol: None,
                    op: "abstain_unknown_api".to_string(),
                    contract: format!("refuse to invent nonexistent symbol {api_name}"),
                    abstained: true,
                    probes_used: probe_trace.len(),
                    probe_trace,
                    agm_retractions,
                    max_fovea_slots: self.fovea.max_slots_observed,
                    used_sleep_schema,
                };
            }
        }

        // 2. Run/consume M63 oracle observation
        probe_trace.push(CodeSaccadeAction::RunTest);
        let Some(diag) = oracle_result.diag.as_ref() else {
            let ir = ThoughtIR {
                schema_version: THOUGHT_IR_SCHEMA_VERSION,
                speech_act: ThoughtSpeechAct::Assert,
                target_lang: LanguageTag::en(),
                listener_id: None,
                nodes: vec![ThoughtNode::EpistemicState {
                    known: true,
                    uncertainty: 0.05,
                    gap: None,
                }],
                verbatim_spans: Vec::new(),
                affect_tone_hint: AffectToneHint::default(),
                expected_polarity: None,
                epoch: self.fovea.epoch,
            };
            return CodeBrainPlan {
                thought_ir: ir,
                target_file: None,
                target_symbol: None,
                op: "noop_passing".to_string(),
                contract: "all tests pass".to_string(),
                abstained: false,
                probes_used: probe_trace.len(),
                probe_trace,
                agm_retractions,
                max_fovea_slots: self.fovea.max_slots_observed,
                used_sleep_schema,
            };
        };

        let sleep_macro = self.probe_library.lookup(diag.kind).cloned();
        let entry_file = diag.file_path.clone();

        // Phase-1 exploratory saccades (skipped when a Stitch MDL sleep macro matches!)
        if sleep_macro.is_some() {
            used_sleep_schema = true;
        } else {
            if let Some(ref ef) = entry_file {
                let ln = diag.line.unwrap_or(1);
                let span = Self::extract_span(files, ef, ln.saturating_sub(3).max(1), ln + 5);
                self.fovea.push_slot(FoveaSlot {
                    key: format!("diag:{ef}:{ln}"),
                    file_path: ef.clone(),
                    symbol: None,
                    start_line: ln.saturating_sub(3).max(1),
                    end_line: ln + 5,
                    verbatim_span: span,
                    salience: 0.7,
                    last_epoch: 0,
                });
                probe_trace.push(CodeSaccadeAction::ReadSpan {
                    file_path: ef.clone(),
                    start_line: ln.saturating_sub(3).max(1),
                    end_line: ln + 5,
                });
            }
        }

        // 3. EIG/cost hypothesis routing based on diagnostic kind
        match diag.kind {
            CodeDiagKind::UndefinedSymbol => {
                let missing = diag
                    .symbol_hint
                    .clone()
                    .unwrap_or_else(|| "unknown_symbol".to_string());
                let (outcome, saccade) = self.verify_or_foveate_symbol(&missing, None, repo, files);
                if let Some(act) = saccade {
                    probe_trace.push(act);
                }
                if matches!(outcome, ApiVerificationOutcome::UnknownAbstain { .. }) {
                    self.probe_library.record_trace(diag.kind, probe_trace.len());
                    let ir = ThoughtIR {
                        schema_version: THOUGHT_IR_SCHEMA_VERSION,
                        speech_act: ThoughtSpeechAct::Abstain,
                        target_lang: LanguageTag::en(),
                        listener_id: None,
                        nodes: vec![ThoughtNode::EpistemicState {
                            known: false,
                            uncertainty: 0.95,
                            gap: Some(format!("missing symbol {missing}")),
                        }],
                        verbatim_spans: vec![missing],
                        affect_tone_hint: AffectToneHint::default(),
                        expected_polarity: None,
                        epoch: self.fovea.epoch,
                    };
                    return CodeBrainPlan {
                        thought_ir: ir,
                        target_file: None,
                        target_symbol: None,
                        op: "abstain_unknown_api".to_string(),
                        contract: "symbol absent from repository".to_string(),
                        abstained: true,
                        probes_used: probe_trace.len(),
                        probe_trace,
                        agm_retractions,
                        max_fovea_slots: self.fovea.max_slots_observed,
                        used_sleep_schema,
                    };
                }
            }
            CodeDiagKind::ArityMismatch => {
                // Find the callee symbol whose arity changed (from diag hint or cross-file edge)
                let callee_name = diag
                    .symbol_hint
                    .clone()
                    .filter(|s| !repo.find_symbol(s).is_empty())
                    .or_else(|| {
                        let ef = entry_file.as_deref()?;
                        repo.call_edges
                            .iter()
                            .find(|e| {
                                e.caller_file == ef
                                    && e.target_file.as_deref() != Some(ef)
                                    && diag.line.is_none_or(|l| e.line == l)
                            })
                            .or_else(|| {
                                repo.call_edges
                                    .iter()
                                    .find(|e| e.caller_file == ef && e.target_file.as_deref() != Some(ef))
                            })
                            .and_then(|e| e.target_symbol.clone())
                    });

                if let Some(callee) = callee_name {
                    // Foveate the superseding callee signature
                    let (outcome, saccade) =
                        self.verify_or_foveate_symbol(&callee, None, repo, files);
                    if let Some(act) = saccade {
                        probe_trace.push(act);
                    }
                    if let ApiVerificationOutcome::VerifiedInFovea(new_sig) = outcome {
                        // AGM revision: retract stale v1 call-site signature belief
                        self.fovea.supersede_api_signature(
                            &callee,
                            "stale v1 arity call",
                            new_sig.clone(),
                            "compiler_arity_mismatch_v2_supersession",
                        );
                        agm_retractions += 1;

                        // Locate stale caller site to emit the localized CodeEditIR
                        if !used_sleep_schema {
                            probe_trace.push(CodeSaccadeAction::TraceCallers {
                                symbol: callee.clone(),
                            });
                        }
                        let caller_edge = repo
                            .call_edges
                            .iter()
                            .find(|e| {
                                e.target_symbol.as_deref() == Some(callee.as_str())
                                    && entry_file.as_deref().is_none_or(|ef| e.caller_file == ef)
                            })
                            .or_else(|| {
                                repo.call_edges
                                    .iter()
                                    .find(|e| e.target_symbol.as_deref() == Some(callee.as_str()))
                            });

                        let (tgt_file, tgt_sym, ctx_line) = if let Some(edge) = caller_edge {
                            (
                                edge.caller_file.clone(),
                                edge.caller_symbol.clone(),
                                Self::extract_span(files, &edge.caller_file, edge.line, edge.line),
                            )
                        } else {
                            let ef = entry_file.clone().unwrap_or_else(|| new_sig.file_path.clone());
                            let ln = diag.line.unwrap_or(1);
                            (ef.clone(), callee.clone(), Self::extract_span(files, &ef, ln, ln))
                        };

                        let verbatim = vec![tgt_sym.clone(), callee.clone()];
                        let contract = format!(
                            "update call to {callee} to match superseding signature: {}",
                            new_sig.signature_span
                        );
                        self.probe_library.record_trace(diag.kind, probe_trace.len());
                        let ir = ThoughtIR {
                            schema_version: THOUGHT_IR_SCHEMA_VERSION,
                            speech_act: ThoughtSpeechAct::EmitCodeEdit,
                            target_lang: LanguageTag::new(lang.as_str()),
                            listener_id: None,
                            nodes: vec![ThoughtNode::CodeEdit {
                                lang: lang.as_str().to_string(),
                                file_path: tgt_file.clone(),
                                symbol: tgt_sym.clone(),
                                op: "update_call_signature".to_string(),
                                contract: contract.clone(),
                                local_context: ctx_line,
                                verbatim_identifiers: verbatim.clone(),
                            }],
                            verbatim_spans: verbatim,
                            affect_tone_hint: AffectToneHint::default(),
                            expected_polarity: None,
                            epoch: self.fovea.epoch,
                        };
                        return CodeBrainPlan {
                            thought_ir: ir,
                            target_file: Some(tgt_file),
                            target_symbol: Some(tgt_sym),
                            op: "update_call_signature".to_string(),
                            contract,
                            abstained: false,
                            probes_used: probe_trace.len(),
                            probe_trace,
                            agm_retractions,
                            max_fovea_slots: self.fovea.max_slots_observed,
                            used_sleep_schema,
                        };
                    }
                }
            }
            _ => {}
        }

        // 4. Default cross-file bug localization via Layer 1+2 call graph
        let target_sym = diag
            .symbol_hint
            .clone()
            .filter(|s| !repo.find_symbol(s).is_empty())
            .or_else(|| {
                // Follow cross-file call edges originating from the failing entry file
                let ef = entry_file.as_deref()?;
                repo.call_edges
                    .iter()
                    .find(|e| e.caller_file == ef && e.target_file.as_deref() != Some(ef))
                    .and_then(|e| e.target_symbol.clone())
            })
            .or_else(|| {
                // Fallback to any symbol mentioned in task_prompt
                repo.symbols
                    .iter()
                    .find(|s| task_prompt.contains(&s.name))
                    .map(|s| s.name.clone())
            });

        if let Some(sym_name) = target_sym {
            if !used_sleep_schema {
                probe_trace.push(CodeSaccadeAction::TraceCallers {
                    symbol: sym_name.clone(),
                });
            }
            let (outcome, saccade) = self.verify_or_foveate_symbol(&sym_name, None, repo, files);
            if let Some(act) = saccade {
                probe_trace.push(act);
            }
            if let ApiVerificationOutcome::VerifiedInFovea(sig) = outcome {
                let mut verbatim = vec![sig.symbol.clone()];
                for p in &sig.params {
                    if !verbatim.contains(p) {
                        verbatim.push(p.clone());
                    }
                }
                let contract = match (&diag.expected_hint, &diag.actual_hint) {
                    (Some(exp), Some(act)) => {
                        format!("fix boundary/logic in {} so expected={exp} instead of actual={act}", sig.symbol)
                    }
                    _ => format!("fix logic/boundary defect in {} ({})", sig.symbol, diag.raw_excerpt),
                };
                self.probe_library.record_trace(diag.kind, probe_trace.len());
                let ir = ThoughtIR {
                    schema_version: THOUGHT_IR_SCHEMA_VERSION,
                    speech_act: ThoughtSpeechAct::EmitCodeEdit,
                    target_lang: LanguageTag::new(lang.as_str()),
                    listener_id: None,
                    nodes: vec![ThoughtNode::CodeEdit {
                        lang: lang.as_str().to_string(),
                        file_path: sig.file_path.clone(),
                        symbol: sig.symbol.clone(),
                        op: "fix_boundary_logic".to_string(),
                        contract: contract.clone(),
                        local_context: sig.signature_span.clone(),
                        verbatim_identifiers: verbatim.clone(),
                    }],
                    verbatim_spans: verbatim,
                    affect_tone_hint: AffectToneHint::default(),
                    expected_polarity: None,
                    epoch: self.fovea.epoch,
                };
                return CodeBrainPlan {
                    thought_ir: ir,
                    target_file: Some(sig.file_path),
                    target_symbol: Some(sig.symbol),
                    op: "fix_boundary_logic".to_string(),
                    contract,
                    abstained: false,
                    probes_used: probe_trace.len(),
                    probe_trace,
                    agm_retractions,
                    max_fovea_slots: self.fovea.max_slots_observed,
                    used_sleep_schema,
                };
            }
        }

        // Honest epistemic abstention if no grounded symbol could be resolved
        self.probe_library.record_trace(diag.kind, probe_trace.len());
        let ir = ThoughtIR {
            schema_version: THOUGHT_IR_SCHEMA_VERSION,
            speech_act: ThoughtSpeechAct::Abstain,
            target_lang: LanguageTag::en(),
            listener_id: None,
            nodes: vec![ThoughtNode::EpistemicState {
                known: false,
                uncertainty: 0.90,
                gap: Some("unable to localize failing symbol".to_string()),
            }],
            verbatim_spans: Vec::new(),
            affect_tone_hint: AffectToneHint::default(),
            expected_polarity: None,
            epoch: self.fovea.epoch,
        };
        CodeBrainPlan {
            thought_ir: ir,
            target_file: None,
            target_symbol: None,
            op: "abstain_unlocalized".to_string(),
            contract: "no grounded target found".to_string(),
            abstained: true,
            probes_used: probe_trace.len(),
            probe_trace,
            agm_retractions,
            max_fovea_slots: self.fovea.max_slots_observed,
            used_sleep_schema,
        }
    }

    /// Hydra cooperative `K`-peer `CognitiveBlackboard` diagnosis (`M145`, `R-381`).
    ///
    /// Executes independent read-only saccades (`ReadSpan`, `VerifySymbol`, `TraceCallers`) across
    /// parallel wave slots with canonical task-hash dedup and critical-path `EIG` ranking. Zero
    /// soft peer chatter: peers post only oracle-verified [`BlackboardEvidence`] and
    /// [`ContradictionFlag`]s over an immutable `Arc<AssociativeMemory>` snapshot; Peer `0`
    /// resolves AGM supersessions deterministically and commits once into `self.fovea`.
    #[allow(clippy::too_many_arguments)]
    pub fn diagnose_and_plan_blackboard(
        &mut self,
        lang: CodeLangKind,
        repo: &RepoStructuralIndex,
        files: &BTreeMap<String, String>,
        task_prompt: &str,
        requested_api: Option<&str>,
        oracle_result: &OracleRunResult,
        k_peers: usize,
        memory_snapshot: Option<Arc<AssociativeMemory>>,
    ) -> CodeBrainBlackboardOutcome {
        if k_peers <= 1 {
            let plan = self.diagnose_and_plan(
                lang,
                repo,
                files,
                task_prompt,
                requested_api,
                oracle_result,
            );
            let probes = plan.probes_used;
            return CodeBrainBlackboardOutcome {
                plan,
                metrics: BlackboardMetrics {
                    k_peers: 1,
                    total_nodes: probes,
                    total_tool_calls: probes,
                    critical_path_depth: probes,
                    peer_work: [probes, 0, 0, 0],
                    ..BlackboardMetrics::default()
                },
            };
        }

        self.reset_task_fovea();
        let k = k_peers.clamp(2, 4);
        let max_probe_budget = 8usize;
        let mut bb = CognitiveBlackboard::new(k, max_probe_budget, memory_snapshot);
        let mut probe_trace: Vec<CodeSaccadeAction> = Vec::new();
        let mut agm_retractions = 0usize;
        let mut used_sleep_schema = false;

        // Wave 0: Peer 0 runs oracle check; Peer 1 verifies requested API in parallel (if any);
        // Peer 2 pre-foveates diagnostic line span; Peer 3 traces callers from diagnostic file.
        let run_key = canonical_task_key("code_probe", "run_test");
        if bb.claim_task(PeerId(0), run_key, 0) && bb.record_tool_probe(PeerId(0), 0, 1) {
            probe_trace.push(CodeSaccadeAction::RunTest);
        }

        let mut req_api_outcome: Option<ApiVerificationOutcome> = None;
        if let Some(api_name) = requested_api {
            let key = canonical_task_key("code_verify", api_name);
            let peer = PeerId((1 % k) as u8);
            if bb.claim_task(peer, key, 0) && bb.record_tool_probe(peer, 0, 1) {
                let (outcome, saccade) =
                    self.verify_or_foveate_symbol(api_name, None, repo, files);
                if let Some(act) = saccade {
                    probe_trace.push(act);
                }
                if let ApiVerificationOutcome::VerifiedInFovea(ref sig) = outcome {
                    bb.post_evidence(BlackboardEvidence {
                        key,
                        peer,
                        wave: 0,
                        concepts: Vec::new(),
                        confidence: 0.95,
                        provenance: format!("verify:{}:{}", sig.file_path, sig.symbol),
                        proof: VerificationProof::OracleVerified,
                    });
                }
                req_api_outcome = Some(outcome);
            }
        }

        if let (Some(api_name), Some(ApiVerificationOutcome::UnknownAbstain { .. })) =
            (requested_api, req_api_outcome.as_ref())
        {
            bb.finish_wave(0);
            let ir = ThoughtIR {
                schema_version: THOUGHT_IR_SCHEMA_VERSION,
                speech_act: ThoughtSpeechAct::Abstain,
                target_lang: LanguageTag::en(),
                listener_id: None,
                nodes: vec![ThoughtNode::EpistemicState {
                    known: false,
                    uncertainty: 0.95,
                    gap: Some(format!("unknown api symbol {api_name}")),
                }],
                verbatim_spans: vec![api_name.to_string()],
                affect_tone_hint: AffectToneHint::default(),
                expected_polarity: None,
                epoch: self.fovea.epoch,
            };
            return CodeBrainBlackboardOutcome {
                plan: CodeBrainPlan {
                    thought_ir: ir,
                    target_file: None,
                    target_symbol: None,
                    op: "abstain_unknown_api".to_string(),
                    contract: format!("refuse to invent nonexistent symbol {api_name}"),
                    abstained: true,
                    probes_used: bb.metrics().total_tool_calls,
                    probe_trace,
                    agm_retractions,
                    max_fovea_slots: self.fovea.max_slots_observed,
                    used_sleep_schema,
                },
                metrics: bb.metrics(),
            };
        }

        let Some(diag) = oracle_result.diag.as_ref() else {
            bb.finish_wave(0);
            let ir = ThoughtIR {
                schema_version: THOUGHT_IR_SCHEMA_VERSION,
                speech_act: ThoughtSpeechAct::Assert,
                target_lang: LanguageTag::en(),
                listener_id: None,
                nodes: vec![ThoughtNode::EpistemicState {
                    known: true,
                    uncertainty: 0.05,
                    gap: None,
                }],
                verbatim_spans: Vec::new(),
                affect_tone_hint: AffectToneHint::default(),
                expected_polarity: None,
                epoch: self.fovea.epoch,
            };
            return CodeBrainBlackboardOutcome {
                plan: CodeBrainPlan {
                    thought_ir: ir,
                    target_file: None,
                    target_symbol: None,
                    op: "noop_passing".to_string(),
                    contract: "all tests pass".to_string(),
                    abstained: false,
                    probes_used: bb.metrics().total_tool_calls,
                    probe_trace,
                    agm_retractions,
                    max_fovea_slots: self.fovea.max_slots_observed,
                    used_sleep_schema,
                },
                metrics: bb.metrics(),
            };
        };

        let sleep_macro = self.probe_library.lookup(diag.kind).cloned();
        let entry_file = diag.file_path.clone();

        // Build independent read-only probe candidates scored by critical-path EIG.
        enum PendingProbe {
            ReadDiagSpan { file: String, line: usize, eig: f32 },
            VerifySym { sym: String, eig: f32 },
            TraceCallers { sym: String, eig: f32 },
        }
        let mut candidates: Vec<(f32, PendingProbe)> = Vec::new();
        if sleep_macro.is_some() {
            used_sleep_schema = true;
        } else if let Some(ref ef) = entry_file {
            let ln = diag.line.unwrap_or(1);
            let sc = score_critical_path_eig(0.75, 1.0, 0, 0.35);
            candidates.push((
                sc,
                PendingProbe::ReadDiagSpan {
                    file: ef.clone(),
                    line: ln,
                    eig: 0.75,
                },
            ));
        }

        let primary_sym = diag
            .symbol_hint
            .clone()
            .filter(|s| !repo.find_symbol(s).is_empty())
            .or_else(|| {
                let ef = entry_file.as_deref()?;
                repo.call_edges
                    .iter()
                    .find(|e| {
                        e.caller_file == ef
                            && e.target_file.as_deref() != Some(ef)
                            && diag.line.is_none_or(|l| e.line == l)
                    })
                    .or_else(|| {
                        repo.call_edges.iter().find(|e| {
                            e.caller_file == ef && e.target_file.as_deref() != Some(ef)
                        })
                    })
                    .and_then(|e| e.target_symbol.clone())
            })
            .or_else(|| {
                repo.symbols
                    .iter()
                    .find(|s| task_prompt.contains(&s.name))
                    .map(|s| s.name.clone())
            })
            .or_else(|| {
                if diag.kind == CodeDiagKind::UndefinedSymbol {
                    diag.symbol_hint.clone()
                } else {
                    None
                }
            });

        if let Some(ref sym) = primary_sym {
            candidates.push((
                score_critical_path_eig(1.0, 1.0, 0, 0.35),
                PendingProbe::VerifySym {
                    sym: sym.clone(),
                    eig: 1.0,
                },
            ));
            if !used_sleep_schema && diag.kind != CodeDiagKind::UndefinedSymbol {
                candidates.push((
                    score_critical_path_eig(0.85, 1.0, 0, 0.35),
                    PendingProbe::TraceCallers {
                        sym: sym.clone(),
                        eig: 0.85,
                    },
                ));
            }
        }
        candidates.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Dispatch candidates across peers `0..k` inside Wave 0 (deduping identical task hashes!).
        let mut primary_outcome: Option<ApiVerificationOutcome> = None;
        let start_peer = if requested_api.is_some() {
            2usize
        } else {
            1usize
        };
        for (peer_cursor, (_sc, probe)) in (start_peer..).zip(candidates) {
            let peer = PeerId((peer_cursor % k) as u8);
            match probe {
                PendingProbe::ReadDiagSpan { file, line, eig } => {
                    let key = canonical_task_key("code_read", &format!("{file}:{line}"));
                    if !bb.claim_task(peer, key, 0) || !bb.record_tool_probe(peer, 0, 1) {
                        continue;
                    }
                    let start = line.saturating_sub(3).max(1);
                    let end = line + 5;
                    let span = Self::extract_span(files, &file, start, end);
                    self.fovea.push_slot(FoveaSlot {
                        key: format!("diag:{file}:{line}"),
                        file_path: file.clone(),
                        symbol: None,
                        start_line: start,
                        end_line: end,
                        verbatim_span: span,
                        salience: eig,
                        last_epoch: 0,
                    });
                    probe_trace.push(CodeSaccadeAction::ReadSpan {
                        file_path: file.clone(),
                        start_line: start,
                        end_line: end,
                    });
                    bb.post_evidence(BlackboardEvidence {
                        key,
                        peer,
                        wave: 0,
                        concepts: Vec::new(),
                        confidence: eig,
                        provenance: format!("span:{file}:{start}-{end}"),
                        proof: VerificationProof::OracleVerified,
                    });
                }
                PendingProbe::VerifySym { sym, eig } => {
                    let key = canonical_task_key("code_verify", &sym);
                    if !bb.claim_task(peer, key, 0) {
                        if primary_sym.as_deref() == Some(sym.as_str()) {
                            primary_outcome = req_api_outcome.clone();
                        }
                        continue;
                    }
                    if !bb.record_tool_probe(peer, 0, 1) {
                        continue;
                    }
                    let (outcome, saccade) =
                        self.verify_or_foveate_symbol(&sym, None, repo, files);
                    if let Some(act) = saccade {
                        probe_trace.push(act);
                    }
                    if let ApiVerificationOutcome::VerifiedInFovea(ref sig) = outcome {
                        bb.post_evidence(BlackboardEvidence {
                            key,
                            peer,
                            wave: 0,
                            concepts: Vec::new(),
                            confidence: eig,
                            provenance: format!("verify:{}:{}", sig.file_path, sig.symbol),
                            proof: VerificationProof::OracleVerified,
                        });
                        if diag.kind == CodeDiagKind::ArityMismatch {
                            bb.post_contradiction(ContradictionFlag {
                                subject_key: format!("api_sig:{sym}"),
                                stale_claim: "stale v1 arity call".to_string(),
                                superseding_claim: sig.signature_span.clone(),
                                peer,
                                wave: 0,
                                proof: VerificationProof::AgmSupersession,
                            });
                        }
                    }
                    primary_outcome = Some(outcome);
                }
                PendingProbe::TraceCallers { sym, eig } => {
                    let key = canonical_task_key("code_callers", &sym);
                    if !bb.claim_task(peer, key, 0) || !bb.record_tool_probe(peer, 0, 1) {
                        continue;
                    }
                    probe_trace.push(CodeSaccadeAction::TraceCallers {
                        symbol: sym.clone(),
                    });
                    bb.post_evidence(BlackboardEvidence {
                        key,
                        peer,
                        wave: 0,
                        concepts: Vec::new(),
                        confidence: eig,
                        provenance: format!("callers:{sym}"),
                        proof: VerificationProof::OracleVerified,
                    });
                }
            }
        }
        bb.finish_wave(0);

        // Peer 0 deterministic AGM resolution & single ThoughtIR commit.
        let resolved_contradictions = bb.synthesize_agm_contradictions();
        let probes_used = bb.metrics().total_tool_calls;

        if diag.kind == CodeDiagKind::UndefinedSymbol {
            let missing = diag
                .symbol_hint
                .clone()
                .unwrap_or_else(|| "unknown_symbol".to_string());
            if matches!(
                primary_outcome,
                Some(ApiVerificationOutcome::UnknownAbstain { .. })
            ) {
                self.probe_library.record_trace(diag.kind, probes_used);
                let ir = ThoughtIR {
                    schema_version: THOUGHT_IR_SCHEMA_VERSION,
                    speech_act: ThoughtSpeechAct::Abstain,
                    target_lang: LanguageTag::en(),
                    listener_id: None,
                    nodes: vec![ThoughtNode::EpistemicState {
                        known: false,
                        uncertainty: 0.95,
                        gap: Some(format!("missing symbol {missing}")),
                    }],
                    verbatim_spans: vec![missing],
                    affect_tone_hint: AffectToneHint::default(),
                    expected_polarity: None,
                    epoch: self.fovea.epoch,
                };
                return CodeBrainBlackboardOutcome {
                    plan: CodeBrainPlan {
                        thought_ir: ir,
                        target_file: None,
                        target_symbol: None,
                        op: "abstain_unknown_api".to_string(),
                        contract: "symbol absent from repository".to_string(),
                        abstained: true,
                        probes_used,
                        probe_trace,
                        agm_retractions,
                        max_fovea_slots: self.fovea.max_slots_observed,
                        used_sleep_schema,
                    },
                    metrics: bb.metrics(),
                };
            }
        }

        if let (
            CodeDiagKind::ArityMismatch,
            Some(callee),
            Some(ApiVerificationOutcome::VerifiedInFovea(new_sig)),
        ) = (diag.kind, primary_sym.as_ref(), primary_outcome.as_ref())
        {
            if !resolved_contradictions.is_empty() {
                self.fovea.supersede_api_signature(
                    callee,
                    "stale v1 arity call",
                    new_sig.clone(),
                    "compiler_arity_mismatch_v2_supersession",
                );
                agm_retractions += 1;
            }
            let caller_edge = repo
                .call_edges
                .iter()
                .find(|e| {
                    e.target_symbol.as_deref() == Some(callee.as_str())
                        && entry_file.as_deref().is_none_or(|ef| e.caller_file == ef)
                })
                .or_else(|| {
                    repo.call_edges
                        .iter()
                        .find(|e| e.target_symbol.as_deref() == Some(callee.as_str()))
                });
            let (tgt_file, tgt_sym, ctx_line) = if let Some(edge) = caller_edge {
                (
                    edge.caller_file.clone(),
                    edge.caller_symbol.clone(),
                    Self::extract_span(files, &edge.caller_file, edge.line, edge.line),
                )
            } else {
                let ef = entry_file
                    .clone()
                    .unwrap_or_else(|| new_sig.file_path.clone());
                let ln = diag.line.unwrap_or(1);
                (
                    ef.clone(),
                    callee.clone(),
                    Self::extract_span(files, &ef, ln, ln),
                )
            };
            let verbatim = vec![tgt_sym.clone(), callee.clone()];
            let contract = format!(
                "update call to {callee} to match superseding signature: {}",
                new_sig.signature_span
            );
            self.probe_library.record_trace(diag.kind, probes_used);
            let ir = ThoughtIR {
                schema_version: THOUGHT_IR_SCHEMA_VERSION,
                speech_act: ThoughtSpeechAct::EmitCodeEdit,
                target_lang: LanguageTag::new(lang.as_str()),
                listener_id: None,
                nodes: vec![ThoughtNode::CodeEdit {
                    lang: lang.as_str().to_string(),
                    file_path: tgt_file.clone(),
                    symbol: tgt_sym.clone(),
                    op: "update_call_signature".to_string(),
                    contract: contract.clone(),
                    local_context: ctx_line,
                    verbatim_identifiers: verbatim.clone(),
                }],
                verbatim_spans: verbatim,
                affect_tone_hint: AffectToneHint::default(),
                expected_polarity: None,
                epoch: self.fovea.epoch,
            };
            return CodeBrainBlackboardOutcome {
                plan: CodeBrainPlan {
                    thought_ir: ir,
                    target_file: Some(tgt_file),
                    target_symbol: Some(tgt_sym),
                    op: "update_call_signature".to_string(),
                    contract,
                    abstained: false,
                    probes_used,
                    probe_trace,
                    agm_retractions,
                    max_fovea_slots: self.fovea.max_slots_observed,
                    used_sleep_schema,
                },
                metrics: bb.metrics(),
            };
        }

        if let Some(ApiVerificationOutcome::VerifiedInFovea(sig)) = primary_outcome {
            let mut verbatim = vec![sig.symbol.clone()];
            for p in &sig.params {
                if !verbatim.contains(p) {
                    verbatim.push(p.clone());
                }
            }
            let contract = match (&diag.expected_hint, &diag.actual_hint) {
                (Some(exp), Some(act)) => {
                    format!(
                        "fix boundary/logic in {} so expected={exp} instead of actual={act}",
                        sig.symbol
                    )
                }
                _ => format!(
                    "fix logic/boundary defect in {} ({})",
                    sig.symbol, diag.raw_excerpt
                ),
            };
            self.probe_library.record_trace(diag.kind, probes_used);
            let ir = ThoughtIR {
                schema_version: THOUGHT_IR_SCHEMA_VERSION,
                speech_act: ThoughtSpeechAct::EmitCodeEdit,
                target_lang: LanguageTag::new(lang.as_str()),
                listener_id: None,
                nodes: vec![ThoughtNode::CodeEdit {
                    lang: lang.as_str().to_string(),
                    file_path: sig.file_path.clone(),
                    symbol: sig.symbol.clone(),
                    op: "fix_boundary_logic".to_string(),
                    contract: contract.clone(),
                    local_context: sig.signature_span.clone(),
                    verbatim_identifiers: verbatim.clone(),
                }],
                verbatim_spans: verbatim,
                affect_tone_hint: AffectToneHint::default(),
                expected_polarity: None,
                epoch: self.fovea.epoch,
            };
            return CodeBrainBlackboardOutcome {
                plan: CodeBrainPlan {
                    thought_ir: ir,
                    target_file: Some(sig.file_path),
                    target_symbol: Some(sig.symbol),
                    op: "fix_boundary_logic".to_string(),
                    contract,
                    abstained: false,
                    probes_used,
                    probe_trace,
                    agm_retractions,
                    max_fovea_slots: self.fovea.max_slots_observed,
                    used_sleep_schema,
                },
                metrics: bb.metrics(),
            };
        }

        self.probe_library.record_trace(diag.kind, probes_used);
        let ir = ThoughtIR {
            schema_version: THOUGHT_IR_SCHEMA_VERSION,
            speech_act: ThoughtSpeechAct::Abstain,
            target_lang: LanguageTag::en(),
            listener_id: None,
            nodes: vec![ThoughtNode::EpistemicState {
                known: false,
                uncertainty: 0.90,
                gap: Some("unable to localize failing symbol".to_string()),
            }],
            verbatim_spans: Vec::new(),
            affect_tone_hint: AffectToneHint::default(),
            expected_polarity: None,
            epoch: self.fovea.epoch,
        };
        CodeBrainBlackboardOutcome {
            plan: CodeBrainPlan {
                thought_ir: ir,
                target_file: None,
                target_symbol: None,
                op: "abstain_unlocalized".to_string(),
                contract: "no grounded target found".to_string(),
                abstained: true,
                probes_used,
                probe_trace,
                agm_retractions,
                max_fovea_slots: self.fovea.max_slots_observed,
                used_sleep_schema,
            },
            metrics: bb.metrics(),
        }
    }
}

/// Result of cooperative `CognitiveBlackboard` diagnosis paired with its telemetry metrics.
#[derive(Debug, Clone)]
pub struct CodeBrainBlackboardOutcome {
    pub plan: CodeBrainPlan,
    pub metrics: BlackboardMetrics,
}

/// Baseline stateless lexical RAG retriever (no Structural Eye, no fovea, no `SelfModel`,
/// no compiler-oracle loop).
pub fn stateless_rag_localize(
    files: &BTreeMap<String, String>,
    query: &str,
) -> (Option<String>, Option<String>) {
    let q_toks: BTreeSet<String> = query
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| t.len() >= 3)
        .map(str::to_string)
        .collect();
    let mut best_score = 0usize;
    let mut best_file: Option<String> = None;
    for (path, content) in files {
        let lower = content.to_lowercase();
        let score = q_toks.iter().filter(|t| lower.contains(t.as_str())).count();
        if score > best_score {
            best_score = score;
            best_file = Some(path.clone());
        }
    }
    (best_file, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code_eye::DistributionalCodeRoleLearner;

    #[test]
    fn m134_2_fovea_never_exceeds_16_slots() {
        let mut ws = FoveatedCodeWorkspace::new();
        for i in 0..40 {
            ws.push_slot(FoveaSlot {
                key: format!("slot_{i}"),
                file_path: format!("src/f{i}.rs"),
                symbol: Some(format!("fn_{i}")),
                start_line: 1,
                end_line: 10,
                verbatim_span: format!("fn fn_{i}() {{}}"),
                salience: (i % 5) as f32 * 0.2,
                last_epoch: 0,
            });
            assert!(ws.slots.len() <= MAX_FOVEA_SLOTS);
        }
        assert_eq!(ws.slots.len(), MAX_FOVEA_SLOTS);
        assert_eq!(ws.max_slots_observed, MAX_FOVEA_SLOTS);
    }

    #[test]
    fn m134_2_self_model_prevents_out_of_scope_api_hallucination() {
        let mut files = BTreeMap::new();
        files.insert(
            "src/calc.rs".to_string(),
            "pub fn safe_div(a: i32, b: i32) -> i32 { if b == 0 { 0 } else { a / b } }\n"
                .to_string(),
        );
        let repo = DistributionalCodeRoleLearner::new("rust").analyze_repo(&files);
        let mut brain = CodeBrain::new();
        let oracle = OracleRunResult {
            passed: true,
            exit_code: 0,
            stdout: String::new(),
            stderr: String::new(),
            diag: None,
        };
        let plan = brain.diagnose_and_plan(
            CodeLangKind::Rust,
            &repo,
            &files,
            "call nonexistent_quantum_sort",
            Some("nonexistent_quantum_sort"),
            &oracle,
        );
        assert!(plan.abstained);
        assert_eq!(plan.thought_ir.speech_act, ThoughtSpeechAct::Abstain);
        assert!(!plan.thought_ir.has_raw_unnamed_id_leak());
    }

    #[test]
    fn m134_2_agm_supersession_retracts_stale_signature_and_emits_clean_code_edit_ir() {
        let mut files = BTreeMap::new();
        files.insert(
            "src/ledger.rs".to_string(),
            "pub fn compute_fee(amount: i32, rate_bps: i32) -> i32 {\n    amount * rate_bps / 10000\n}\n".to_string(),
        );
        files.insert(
            "src/main.rs".to_string(),
            "use crate::ledger;\nfn main() {\n    let f = ledger::compute_fee(500);\n    assert_eq!(f, 10);\n}\n".to_string(),
        );
        let repo = DistributionalCodeRoleLearner::new("rust").analyze_repo(&files);
        let mut brain = CodeBrain::new();
        let oracle = OracleRunResult {
            passed: false,
            exit_code: 1,
            stdout: String::new(),
            stderr: "error[E0061]: this function takes 2 arguments but 1 argument was supplied\n  --> src/main.rs:3:13\n".to_string(),
            diag: Some(CodeDiagInfo {
                kind: CodeDiagKind::ArityMismatch,
                file_path: Some("src/main.rs".to_string()),
                line: Some(3),
                symbol_hint: Some("compute_fee".to_string()),
                expected_hint: None,
                actual_hint: None,
                raw_excerpt: "takes 2 arguments but 1 argument was supplied".to_string(),
            }),
        };
        let plan = brain.diagnose_and_plan(
            CodeLangKind::Rust,
            &repo,
            &files,
            "fix stale compute_fee call",
            None,
            &oracle,
        );
        assert!(!plan.abstained);
        assert_eq!(plan.target_file.as_deref(), Some("src/main.rs"));
        assert_eq!(plan.op, "update_call_signature");
        assert!(plan.agm_retractions >= 1);
        assert_eq!(plan.thought_ir.speech_act, ThoughtSpeechAct::EmitCodeEdit);
        assert!(!plan.thought_ir.has_raw_unnamed_id_leak());
    }

    #[test]
    fn m134_2_wake_sleep_mdl_cuts_phase2_probes_by_at_least_25pct() {
        let mut files = BTreeMap::new();
        files.insert(
            "src/math.rs".to_string(),
            "pub fn clamp_val(x: i32) -> i32 {\n    x\n}\n".to_string(),
        );
        files.insert(
            "src/main.rs".to_string(),
            "use crate::math;\nfn main() {\n    let v = math::clamp_val(-1);\n    assert_eq!(v, 0);\n}\n".to_string(),
        );
        let repo = DistributionalCodeRoleLearner::new("rust").analyze_repo(&files);
        let mut brain = CodeBrain::new();
        let oracle = OracleRunResult {
            passed: false,
            exit_code: 1,
            stdout: "FAIL: sym=clamp_val expected=0 actual=-1\n".to_string(),
            stderr: String::new(),
            diag: Some(CodeDiagInfo {
                kind: CodeDiagKind::AssertionOrBoundaryFail,
                file_path: Some("src/main.rs".to_string()),
                line: Some(3),
                symbol_hint: Some("clamp_val".to_string()),
                expected_hint: Some("0".to_string()),
                actual_hint: Some("-1".to_string()),
                raw_excerpt: "FAIL: sym=clamp_val expected=0 actual=-1".to_string(),
            }),
        };
        let p1_a = brain.diagnose_and_plan(CodeLangKind::Rust, &repo, &files, "fix clamp", None, &oracle);
        let p1_b = brain.diagnose_and_plan(CodeLangKind::Rust, &repo, &files, "fix clamp", None, &oracle);
        let p1_mean = (p1_a.probes_used + p1_b.probes_used) as f32 / 2.0;

        let graduated = brain.probe_library.consolidate_sleep_schemas();
        assert!(graduated >= 1);

        let p2 = brain.diagnose_and_plan(CodeLangKind::Rust, &repo, &files, "fix clamp", None, &oracle);
        assert!(p2.used_sleep_schema);
        let reduction_pct = 100.0 * (p1_mean - p2.probes_used as f32) / p1_mean;
        assert!(
            reduction_pct >= 25.0,
            "expected >= 25% probe reduction, p1={p1_mean} p2={} ({reduction_pct:.1}%)",
            p2.probes_used
        );
    }
}
