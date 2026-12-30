//! Sandboxed compiler/interpreter verification & unified `136.5M` `CodeEditIR` realizer pipeline
//! (`M134-4`, `D-160`).
//!
//! Replaces the legacy `BD3-LM` `code_grammar` / `code_vocoder_pipeline` stack with:
//! - [`CodeLang`]: thin bootstrap alias for Rust and Python (prefer `CodeLangSpec` /
//!   `CodeLangRegistry` for arbitrary data-driven languages).
//! - [`SandboxedCodeVerifier`]: shell-free allowlist-gated verifier driven by `CodeLangSpec`.
//! - [`CodeRealizerPipeline`]: executes `ThoughtSpeechAct::EmitCodeEdit` through the shared
//!   `DedicatedNeuralRealizer` (`CpuQ8`, `0.0 MiB` VRAM) with up to `2` diagnostic retry rounds.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use neuroaxis_core::scientist::VerifiedCodeWitness;
use neuroaxis_core::{
    cosine_similarity, l2_norm, LanguageTag, ThoughtIR, ThoughtNode, ThoughtSpeechAct,
};
use neuroaxis_grounding::{CodeLangRegistry, CodeLangSpec};
use serde::{Deserialize, Serialize};

use crate::code_brain::{
    parse_oracle_diagnostic, CodeBrain, CodeLangKind, FoveaSlot, OracleRunResult,
};
use crate::code_eye::{DistributionalCodeRoleLearner, InducedSymbol, RepoStructuralIndex};
use crate::dedicated_realizer::DedicatedNeuralRealizer;
use crate::engine::CognitiveEngine;
use crate::model::WorkspaceError;
use crate::reasoning::{AgentCommandRequest, CommandPolicy, SandboxedCommandExecutor};
use crate::thought_realizer::ThoughtIrRealizer;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Bootstrap alias for `rust` / `python` (M70 / M140: prefer open language IDs resolved
/// through [`CodeLangRegistry`] loaded from `config/code_langs.json`).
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

    /// Lossy mapping from a language ID string to the bootstrap enum.
    pub fn from_id_lossy(id: &str) -> Self {
        if id.eq_ignore_ascii_case("python") || id.eq_ignore_ascii_case("py") {
            Self::Python
        } else {
            Self::Rust
        }
    }
}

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

/// Result of sandboxed compilation and unit-test verification (`rustc --test` or `python3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxedVerifyResult {
    pub syntax_valid: bool,
    pub compiled: bool,
    pub tests_passed: bool,
    #[serde(default)]
    pub toolchain_unavailable: bool,
    pub stderr: String,
    pub stdout: String,
}

/// Shell-free allowlist-gated verifier driven by `CodeLangSpec` / `ToolchainSpec` (M70).
#[derive(Debug, Clone)]
pub struct SandboxedCodeVerifier {
    executor: SandboxedCommandExecutor,
    registry: CodeLangRegistry,
    allowlist: Vec<String>,
}

impl Default for SandboxedCodeVerifier {
    fn default() -> Self {
        Self::new()
    }
}

impl SandboxedCodeVerifier {
    /// Data-driven verifier loading `config/code_langs.json` when discoverable, falling back
    /// to bootstrap Rust/Python specs otherwise.
    pub fn new() -> Self {
        for candidate in ["config/code_langs.json", "../../config/code_langs.json"] {
            let p = Path::new(candidate);
            if p.is_file() {
                if let Ok(v) = Self::new_from_json_file(p) {
                    return v;
                }
            }
        }
        let reg = CodeLangRegistry::bootstrap();
        Self::new_from_specs(reg.specs())
    }

    /// Build a verifier whose `CommandPolicy` allowlist is derived strictly from the
    /// loaded `CodeLangSpec` entries (explicit per-toolchain opt-in, zero shell binaries).
    pub fn new_from_specs(specs: &[CodeLangSpec]) -> Self {
        let mut allowlist: Vec<String> = Vec::new();
        for spec in specs {
            if spec.parse_only {
                continue;
            }
            for cmd in [&spec.compile_cmd, &spec.run_cmd].into_iter().flatten() {
                let prog = cmd.program.trim();
                if prog == "{bin}" || CodeLangRegistry::is_forbidden_shell_program(prog) {
                    continue;
                }
                if !allowlist.iter().any(|p| p == prog) {
                    allowlist.push(prog.to_string());
                }
            }
        }
        Self {
            executor: SandboxedCommandExecutor::new(CommandPolicy {
                allowlist: allowlist.clone(),
                max_output_bytes: 8_192,
            }),
            registry: CodeLangRegistry::from_specs(specs.to_vec()),
            allowlist,
        }
    }

    /// Load a `CodeLangRegistry` from a JSON string and build a sandboxed verifier from it.
    pub fn new_from_json_str(json: &str) -> Result<Self, String> {
        let reg = CodeLangRegistry::from_json_str(json)?;
        Ok(Self::new_from_specs(reg.specs()))
    }

    /// Load a `CodeLangRegistry` from a JSON file and build a sandboxed verifier from it.
    pub fn new_from_json_file(path: &Path) -> Result<Self, String> {
        let reg = CodeLangRegistry::from_json_file(path)?;
        Ok(Self::new_from_specs(reg.specs()))
    }

    pub fn allowlist(&self) -> &[String] {
        &self.allowlist
    }

    pub fn registry(&self) -> &CodeLangRegistry {
        &self.registry
    }

    /// Compiles and runs `code` together with `test_harness` for a bootstrap `CodeLang`.
    pub fn verify(&self, lang: CodeLang, code: &str, test_harness: &str) -> SandboxedVerifyResult {
        let spec = self
            .registry
            .get(lang.id())
            .cloned()
            .unwrap_or_else(|| lang.bootstrap_spec());
        self.verify_with_spec(&spec, code, test_harness)
    }

    /// Look up `lang_id` (or alias) in the loaded registry and verify `code`.
    pub fn verify_lang_id(
        &self,
        lang_id: &str,
        code: &str,
        test_harness: &str,
    ) -> SandboxedVerifyResult {
        let Some(spec) = self.registry.get(lang_id).cloned() else {
            return SandboxedVerifyResult {
                syntax_valid: false,
                compiled: false,
                tests_passed: false,
                toolchain_unavailable: false,
                stderr: format!("unknown language spec '{lang_id}'"),
                stdout: String::new(),
            };
        };
        self.verify_with_spec(&spec, code, test_harness)
    }

    /// Spec-driven verification: parse-only languages validate syntax without spawning any
    /// subprocess; executable languages run only allowlisted `compile_cmd` / `run_cmd`
    /// toolchains via `SandboxedCommandExecutor` (zero shell invocation).
    pub fn verify_with_spec(
        &self,
        spec: &CodeLangSpec,
        code: &str,
        test_harness: &str,
    ) -> SandboxedVerifyResult {
        let syntax_res = validate_scoped_syntax_with_spec(code, spec);
        let syntax_valid = syntax_res.is_ok();

        if spec.parse_only || (spec.compile_cmd.is_none() && spec.run_cmd.is_none()) {
            return SandboxedVerifyResult {
                syntax_valid,
                compiled: syntax_valid,
                tests_passed: syntax_valid,
                toolchain_unavailable: false,
                stderr: syntax_res.err().unwrap_or_default(),
                stdout: String::new(),
            };
        }

        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let full_src = if !spec.test_harness_template.is_empty() && !test_harness.trim().is_empty()
        {
            spec.test_harness_template
                .replace("{code}", code)
                .replace("{test_harness}", test_harness)
        } else if test_harness.trim().is_empty() {
            format!("{code}\n")
        } else {
            format!("{code}\n\n{test_harness}\n")
        };

        let ext = if spec.file_ext.starts_with('.') {
            spec.file_ext.as_str()
        } else {
            ".txt"
        };
        let src_path = std::env::temp_dir().join(format!("neuroaxis_m70_{pid}_{id}{ext}"));
        let bin_path = std::env::temp_dir().join(format!("neuroaxis_m70_{pid}_{id}_bin"));
        if let Err(e) = fs::write(&src_path, &full_src) {
            return SandboxedVerifyResult {
                syntax_valid,
                compiled: false,
                tests_passed: false,
                toolchain_unavailable: false,
                stderr: format!("write temp {ext} failed: {e}"),
                stdout: String::new(),
            };
        }

        let src_str = src_path.to_string_lossy().into_owned();
        let bin_str = bin_path.to_string_lossy().into_owned();
        let subst = |args: &[String]| -> Vec<String> {
            args.iter()
                .map(|a| a.replace("{src}", &src_str).replace("{bin}", &bin_str))
                .collect()
        };

        if let Some(ref comp_spec) = spec.compile_cmd {
            let req = AgentCommandRequest {
                program: comp_spec.program.clone(),
                args: subst(&comp_spec.args),
            };
            let comp = self.executor.execute(&req);
            let _ = fs::remove_file(&src_path);
            if !comp.allowed {
                let _ = fs::remove_file(&bin_path);
                return SandboxedVerifyResult {
                    syntax_valid,
                    compiled: false,
                    tests_passed: false,
                    toolchain_unavailable: false,
                    stderr: comp.rejection_reason.unwrap_or(comp.stderr),
                    stdout: comp.stdout,
                };
            }
            if comp.exit_code != Some(0) {
                let _ = fs::remove_file(&bin_path);
                return SandboxedVerifyResult {
                    syntax_valid,
                    compiled: false,
                    tests_passed: false,
                    toolchain_unavailable: comp.exit_code.is_none(),
                    stderr: comp.stderr,
                    stdout: comp.stdout,
                };
            }

            if let Some(ref run_spec) = spec.run_cmd {
                if run_spec.program.trim() == "{bin}" {
                    let run_res = Command::new(&bin_path).args(subst(&run_spec.args)).output();
                    let _ = fs::remove_file(&bin_path);
                    return match run_res {
                        Ok(out) => SandboxedVerifyResult {
                            syntax_valid,
                            compiled: true,
                            tests_passed: out.status.code() == Some(0),
                            toolchain_unavailable: false,
                            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
                            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
                        },
                        Err(e) => SandboxedVerifyResult {
                            syntax_valid,
                            compiled: true,
                            tests_passed: false,
                            toolchain_unavailable: true,
                            stderr: e.to_string(),
                            stdout: String::new(),
                        },
                    };
                }
                let run_req = AgentCommandRequest {
                    program: run_spec.program.clone(),
                    args: subst(&run_spec.args),
                };
                let res = self.executor.execute(&run_req);
                let _ = fs::remove_file(&bin_path);
                return SandboxedVerifyResult {
                    syntax_valid,
                    compiled: true,
                    tests_passed: res.allowed && res.exit_code == Some(0),
                    toolchain_unavailable: res.allowed && res.exit_code.is_none(),
                    stderr: res.rejection_reason.unwrap_or(res.stderr),
                    stdout: res.stdout,
                };
            }

            let _ = fs::remove_file(&bin_path);
            return SandboxedVerifyResult {
                syntax_valid,
                compiled: true,
                tests_passed: true,
                toolchain_unavailable: false,
                stderr: comp.stderr,
                stdout: comp.stdout,
            };
        }

        if let Some(ref run_spec) = spec.run_cmd {
            let req = AgentCommandRequest {
                program: run_spec.program.clone(),
                args: subst(&run_spec.args),
            };
            let res = self.executor.execute(&req);
            let _ = fs::remove_file(&src_path);
            if !res.allowed {
                return SandboxedVerifyResult {
                    syntax_valid,
                    compiled: false,
                    tests_passed: false,
                    toolchain_unavailable: false,
                    stderr: res.rejection_reason.unwrap_or(res.stderr),
                    stdout: res.stdout,
                };
            }
            let has_syntax_err = spec
                .syntax_error_markers
                .iter()
                .any(|m| !m.is_empty() && res.stderr.contains(m.as_str()));
            let compiled = !has_syntax_err;
            let ok = res.exit_code == Some(0);
            return SandboxedVerifyResult {
                syntax_valid: syntax_valid && compiled,
                compiled,
                tests_passed: ok,
                toolchain_unavailable: res.exit_code.is_none(),
                stderr: res.stderr,
                stdout: res.stdout,
            };
        }

        let _ = fs::remove_file(&src_path);
        SandboxedCodeVerifier::missing_cmd_result(syntax_valid)
    }

    fn missing_cmd_result(syntax_valid: bool) -> SandboxedVerifyResult {
        SandboxedVerifyResult {
            syntax_valid,
            compiled: false,
            tests_passed: false,
            toolchain_unavailable: false,
            stderr: "no compile_cmd or run_cmd configured".to_string(),
            stdout: String::new(),
        }
    }
}

/// Structured outcome of a code synthesis or compiler-guided repair task.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeSynthesisOutcome {
    pub task_name: String,
    pub lang: String,
    pub final_code: String,
    pub synthesized_hole: String,
    pub round1_hole: String,
    pub syntax_valid: bool,
    pub compiled_and_passed: bool,
    pub round1_passed: bool,
    pub exact_symbol_copy_fidelity: f32,
    pub hole_copy_tokens_emitted: usize,
    pub locked_surrounding_preserved: bool,
    pub repair_rounds: usize,
    pub localized_line: Option<usize>,
    pub mean_block_ms: f32,
    pub jepa_surprise_delta: f32,
    pub last_diagnostic: String,
    #[serde(default)]
    pub proposal_remask_rounds_used: usize,
    #[serde(default)]
    pub proposal_remasked_tokens: usize,
    #[serde(default)]
    pub proposal_valid: bool,
}

/// Telemetry counters for [`CodeRealizerPipeline`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CodeRealizerStats {
    pub syntheses_run: u64,
    pub repairs_run: u64,
    pub passed_count: u64,
    pub mean_ms: f32,
    #[serde(default)]
    pub brain_plans_run: u64,
    #[serde(default)]
    pub brain_abstentions: u64,
    #[serde(default)]
    pub sleep_schemas_consolidated: u64,
    #[serde(default)]
    pub skills_graduated: u64,
    #[serde(default)]
    pub skills_reused: u64,
}

fn code_lang_kind_for_id(lang_id: &str) -> CodeLangKind {
    match lang_id.trim().to_ascii_lowercase().as_str() {
        "rust" | "rs" => CodeLangKind::Rust,
        "python" | "py" => CodeLangKind::Python,
        "typescript" | "ts" | "javascript" | "js" | "mjs" => CodeLangKind::JavaScript,
        _ => CodeLangKind::C,
    }
}

fn virtual_entry_filename_for_spec(task_name: &str, spec: &CodeLangSpec) -> String {
    let ext = spec.file_ext.trim().trim_start_matches('.');
    let clean: String = task_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let stem = if clean.trim_matches('_').is_empty() {
        "snippet"
    } else {
        clean.trim_matches('_')
    };
    if ext.is_empty() || stem.ends_with(&format!(".{ext}")) {
        stem.to_string()
    } else {
        format!("{stem}.{ext}")
    }
}

fn normalize_code_family_signature(goal: &str) -> String {
    goal.split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(|w| w.trim().to_ascii_lowercase())
        .filter(|w| {
            w.len() >= 2
                && !matches!(
                    w.as_str(),
                    "fn" | "def"
                        | "pub"
                        | "the"
                        | "and"
                        | "for"
                        | "with"
                        | "that"
                        | "this"
                        | "from"
                        | "into"
                        | "write"
                        | "implement"
                        | "function"
                )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn replace_ident_boundary(src: &str, target: &str, replacement: &str) -> String {
    if target.is_empty() || target == replacement {
        return src.to_string();
    }
    let bytes = src.as_bytes();
    let t_bytes = target.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + t_bytes.len() <= bytes.len() && &bytes[i..i + t_bytes.len()] == t_bytes {
            let prev_ok = i == 0 || {
                let c = src[..i].chars().next_back().unwrap_or(' ');
                !c.is_alphanumeric() && c != '_'
            };
            let next_ok = i + t_bytes.len() == bytes.len() || {
                let c = src[i + t_bytes.len()..].chars().next().unwrap_or(' ');
                !c.is_alphanumeric() && c != '_'
            };
            if prev_ok && next_ok {
                out.push_str(replacement);
                i += t_bytes.len();
                continue;
            }
        }
        let ch = src[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn primary_callable<'a>(
    repo: &'a RepoStructuralIndex,
    entry_file: &str,
    task_name: &str,
    symbol_table: &[String],
) -> Option<&'a InducedSymbol> {
    let file_syms = repo.outline_for_file(entry_file);
    file_syms
        .iter()
        .copied()
        .find(|s| s.name == task_name || symbol_table.iter().any(|sym| sym == &s.name))
        .or_else(|| file_syms.into_iter().next())
}

fn alpha_normalize_code(src: &str, fn_name: &str, params: &[String]) -> String {
    let mut out = replace_ident_boundary(src, fn_name, "$FUNC");
    for (idx, p) in params.iter().enumerate() {
        if !p.is_empty() && p != fn_name {
            out = replace_ident_boundary(&out, p, &format!("$ARG{idx}"));
        }
    }
    out
}

fn instantiate_alpha_code_skill(
    alpha_template: &str,
    fn_name: &str,
    params: &[String],
) -> String {
    let mut out = alpha_template.replace("$FUNC", fn_name);
    for (idx, p) in params.iter().enumerate() {
        out = out.replace(&format!("$ARG{idx}"), p);
    }
    out
}

fn compute_readonly_code_jepa_delta(engine: &CognitiveEngine, goal: &str, code: &str) -> f32 {
    let summary = engine.workspace_summary();
    if summary.is_empty() || l2_norm(summary) <= 1e-6 {
        return 0.0;
    }
    let mem = engine.memory();
    let lang = engine.preferred_lang();
    let dim = summary.len();
    let mut acc = vec![0.0f32; dim];
    let mut hits = 0usize;
    let mut seen = BTreeSet::new();
    for tok in goal
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .chain(code.split(|c: char| !c.is_alphanumeric() && c != '_'))
    {
        let clean = tok.trim().to_ascii_lowercase();
        if clean.len() < 3 || !seen.insert(clean.clone()) {
            continue;
        }
        if let Some(&(cid, _)) = mem.resolve_lexeme(lang, &clean).first() {
            if let Some(emb) = mem.concept_embedding(mem.canonical_id(cid)) {
                if emb.len() == dim {
                    for (a, &e) in acc.iter_mut().zip(emb.iter()) {
                        *a += e;
                    }
                    hits += 1;
                    if hits >= 8 {
                        break;
                    }
                }
            }
        }
    }
    if hits == 0 || l2_norm(&acc) <= 1e-6 {
        return 0.0;
    }
    (1.0 - cosine_similarity(summary, &acc)).clamp(0.0, 2.0)
}

/// Unified `M134-4` + `M116` + `M140-1` deliberative polyglot code synthesis/repair pipeline
/// backed by [`CodeLangRegistry`] (`config/code_langs.json`), lazy per-language
/// [`DistributionalCodeRoleLearner`] (3-layer Language-Zero Structural Eye), [`CodeBrain`]
/// (`16`-slot fovea, `M62` `SelfModel` API guard, `M63` diagnostic localization, AGM signature
/// supersession & `Stitch` MDL schemas), [`DedicatedNeuralRealizer`] (`EmitCodeEdit` + automatic
/// `realizer_lora_<lang>.bpk` hot-attachment), and [`SandboxedCodeVerifier`] with oracle-verified
/// [`CodeProceduralSkill`] graduation.
pub struct CodeRealizerPipeline {
    realizer: Arc<Mutex<DedicatedNeuralRealizer>>,
    verifier: SandboxedCodeVerifier,
    brain: CodeBrain,
    eyes: HashMap<String, DistributionalCodeRoleLearner>,
    lora_dir: Option<PathBuf>,
    max_retries: usize,
    stats: CodeRealizerStats,
    total_ms: f64,
}

impl CodeRealizerPipeline {
    pub fn new(realizer: Arc<Mutex<DedicatedNeuralRealizer>>) -> Self {
        let lora_dir = realizer
            .lock()
            .ok()
            .and_then(|r| r.lora_dir().map(Path::to_path_buf))
            .or_else(|| {
                crate::dedicated_realizer::default_realizer_paths(Path::new("data"))
                    .and_then(|(_, _, d)| d)
            });
        Self {
            realizer,
            verifier: SandboxedCodeVerifier::new(),
            brain: CodeBrain::new(),
            eyes: HashMap::new(),
            lora_dir,
            max_retries: 2,
            stats: CodeRealizerStats::default(),
            total_ms: 0.0,
        }
    }

    pub fn with_verifier(mut self, verifier: SandboxedCodeVerifier) -> Self {
        self.verifier = verifier;
        self
    }

    pub fn with_lora_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.lora_dir = Some(dir.into());
        self
    }

    pub fn stats(&self) -> CodeRealizerStats {
        self.stats
    }

    pub fn verifier(&self) -> &SandboxedCodeVerifier {
        &self.verifier
    }

    pub fn shared_realizer(&self) -> &Arc<Mutex<DedicatedNeuralRealizer>> {
        &self.realizer
    }

    pub fn brain(&self) -> &CodeBrain {
        &self.brain
    }

    pub fn brain_mut(&mut self) -> &mut CodeBrain {
        &mut self.brain
    }

    pub fn eye_count(&self) -> usize {
        self.eyes.len()
    }

    pub fn has_eye(&self, lang_id: &str) -> bool {
        let key = self
            .verifier
            .registry()
            .get(lang_id)
            .map(|s| s.id.to_ascii_lowercase())
            .unwrap_or_else(|| lang_id.trim().to_ascii_lowercase());
        self.eyes.contains_key(&key)
    }

    pub fn resolve_lang_spec(&self, lang: &str) -> Result<CodeLangSpec, WorkspaceError> {
        self.verifier
            .registry()
            .get(lang)
            .cloned()
            .ok_or_else(|| {
                let supported: Vec<&str> = self
                    .verifier
                    .registry()
                    .specs()
                    .iter()
                    .map(|s| s.id.as_str())
                    .collect();
                WorkspaceError::InvalidConfig(format!(
                    "unsupported code language '{}' (registered: {})",
                    lang.trim(),
                    supported.join(", ")
                ))
            })
    }

    /// Runs `SandboxedCodeVerifier` on a hypothesis program and forwards the verdict into
    /// [`CognitiveEngine::verify_thought_with_code`] (`M140-1`).
    pub fn verify_thought_hypothesis(
        &self,
        engine: &mut CognitiveEngine,
        triple: neuroaxis_memory::RelationTriple,
        lang_id: &str,
        code: &str,
        test_harness: &str,
    ) -> (SandboxedVerifyResult, Option<bool>) {
        let check = self.verifier.verify_lang_id(lang_id, code, test_harness);
        let verdict = engine.verify_thought_with_code(triple, &check);
        (check, verdict)
    }

    fn try_auto_attach_lora(
        &self,
        guard: &mut DedicatedNeuralRealizer,
        lang_id: &str,
    ) {
        if guard.has_lora(lang_id) {
            return;
        }
        let dir_candidates: Vec<std::path::PathBuf> = [
            self.lora_dir.as_deref(),
            guard.lora_dir(),
        ]
        .into_iter()
        .flatten()
        .map(std::path::Path::to_path_buf)
        .collect();
        for dir in dir_candidates {
            let path = dir.join(format!("realizer_lora_{lang_id}.bpk"));
            if !path.is_file() {
                continue;
            }
            let Ok(lmeta) = neuroaxis_grounding::RealizerLoraMeta::load_for_ckpt(&path) else {
                continue;
            };
            let dev = burn::tensor::Device::flex();
            let Ok(pack) = neuroaxis_grounding::RealizerLoraPack::new(&lmeta.config, &dev)
                .load_checkpoint(&path)
            else {
                continue;
            };
            let _ = guard.attach_lora(lang_id, pack);
            break;
        }
    }

    /// Consolidates recurring `CodeBrain` diagnostic probe traces into `Stitch`-style MDL
    /// sleep schemas (`M134-2`) during sleep cycles.
    pub fn consolidate_sleep_schemas(&mut self) -> usize {
        let before = self.brain.probe_library.schemas.len();
        self.brain.probe_library.consolidate_sleep_schemas();
        let after = self.brain.probe_library.schemas.len();
        let added = after.saturating_sub(before);
        self.stats.sleep_schemas_consolidated = self
            .stats
            .sleep_schemas_consolidated
            .saturating_add(added as u64);
        added
    }

    pub fn synthesize_code(
        &mut self,
        task_name: &str,
        lang: &str,
        goal: &str,
        template_src: &str,
        symbol_table: &[String],
        test_harness: &str,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        self.synthesize_code_with_engine(
            None,
            task_name,
            lang,
            goal,
            template_src,
            symbol_table,
            test_harness,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_code_with_engine(
        &mut self,
        engine: Option<&mut CognitiveEngine>,
        task_name: &str,
        lang: &str,
        goal: &str,
        template_src: &str,
        symbol_table: &[String],
        test_harness: &str,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        let t0 = Instant::now();
        let outcome = self.run_edit_loop(
            engine,
            task_name,
            lang,
            goal,
            template_src,
            symbol_table,
            test_harness,
            None,
            None,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.stats.syntheses_run = self.stats.syntheses_run.saturating_add(1);
        if outcome.compiled_and_passed {
            self.stats.passed_count = self.stats.passed_count.saturating_add(1);
        }
        self.total_ms += elapsed_ms;
        let total_runs = (self.stats.syntheses_run + self.stats.repairs_run).max(1) as f64;
        self.stats.mean_ms = (self.total_ms / total_runs) as f32;
        Ok(outcome)
    }

    pub fn repair_code(
        &mut self,
        task_name: &str,
        lang: &str,
        goal: &str,
        broken_code: &str,
        symbol_table: &[String],
        test_harness: &str,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        self.repair_code_with_engine(
            None,
            task_name,
            lang,
            goal,
            broken_code,
            symbol_table,
            test_harness,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repair_code_with_engine(
        &mut self,
        engine: Option<&mut CognitiveEngine>,
        task_name: &str,
        lang: &str,
        goal: &str,
        broken_code: &str,
        symbol_table: &[String],
        test_harness: &str,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        let t0 = Instant::now();
        let spec = self.resolve_lang_spec(lang)?;
        let init_check = self.verifier.verify_with_spec(&spec, broken_code, test_harness);
        let (init_diag, init_out) = if init_check.tests_passed {
            (None, None)
        } else {
            (
                Some(init_check.stderr.trim().to_string()),
                Some(init_check.stdout.trim().to_string()),
            )
        };
        let outcome = self.run_edit_loop(
            engine,
            task_name,
            lang,
            goal,
            broken_code,
            symbol_table,
            test_harness,
            init_diag.as_deref(),
            init_out.as_deref(),
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.stats.repairs_run = self.stats.repairs_run.saturating_add(1);
        if outcome.compiled_and_passed {
            self.stats.passed_count = self.stats.passed_count.saturating_add(1);
        }
        self.total_ms += elapsed_ms;
        let total_runs = (self.stats.syntheses_run + self.stats.repairs_run).max(1) as f64;
        self.stats.mean_ms = (self.total_ms / total_runs) as f32;
        Ok(outcome)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_edit_loop(
        &mut self,
        mut engine: Option<&mut CognitiveEngine>,
        task_name: &str,
        lang: &str,
        goal: &str,
        target_span: &str,
        symbol_table: &[String],
        test_harness: &str,
        initial_diag: Option<&str>,
        initial_stdout: Option<&str>,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        let spec = self.resolve_lang_spec(lang)?;
        let lang_id = spec.id.to_ascii_lowercase();
        let entry_file = virtual_entry_filename_for_spec(task_name, &spec);
        let test_file = virtual_entry_filename_for_spec("test_harness", &spec);
        let lang_kind = code_lang_kind_for_id(&lang_id);

        let mut init_files = BTreeMap::new();
        init_files.insert(entry_file.clone(), target_span.to_string());
        if !test_harness.trim().is_empty() {
            init_files.insert(test_file.clone(), test_harness.to_string());
        }
        let init_repo = {
            let eye = self
                .eyes
                .entry(lang_id.clone())
                .or_insert_with(|| DistributionalCodeRoleLearner::new(&lang_id));
            eye.analyze_repo(&init_files)
        };
        let (init_fn_name, init_params) =
            if let Some(sym) = primary_callable(&init_repo, &entry_file, task_name, symbol_table) {
                (sym.name.clone(), sym.params.clone())
            } else {
                let fallback_fn = symbol_table
                    .first()
                    .cloned()
                    .unwrap_or_else(|| task_name.to_string());
                (fallback_fn, Vec::new())
            };
        let family_sig = normalize_code_family_signature(goal);

        // 1. Check oracle-verified ConceptProgramLibrary code_skills transfer (`M116`, `M148-2`).
        if initial_diag.is_none() && !family_sig.is_empty() {
            let matched_skill = engine.as_deref().and_then(|eng| {
                eng.memory()
                    .concept_programs()
                    .retrieve_matching_code_skill(&lang_id, &family_sig, init_params.len())
                    .map(|sk| (sk.id, sk.alpha_template.clone()))
            });
            if let Some((skill_id, alpha_tmpl)) = matched_skill {
                let candidate =
                    instantiate_alpha_code_skill(&alpha_tmpl, &init_fn_name, &init_params);
                let check = self.verifier.verify_with_spec(&spec, &candidate, test_harness);
                let epoch = engine.as_deref().map_or(0, CognitiveEngine::epoch);
                if check.compiled && check.tests_passed && !check.toolchain_unavailable {
                    if let Some(eng) = engine.as_deref_mut() {
                        eng.memory_mut()
                            .concept_programs_mut()
                            .record_code_skill_outcome(skill_id, true, 1, epoch);
                    }
                    self.stats.skills_reused = self.stats.skills_reused.saturating_add(1);
                    let jepa_delta = engine
                        .as_deref()
                        .map_or(0.0, |eng| compute_readonly_code_jepa_delta(eng, goal, &candidate));
                    let verbatim_hits = if symbol_table.is_empty() {
                        1.0
                    } else {
                        let hits = symbol_table
                            .iter()
                            .filter(|s| s.is_empty() || candidate.contains(s.as_str()))
                            .count();
                        hits as f32 / symbol_table.len() as f32
                    };
                    return Ok(CodeSynthesisOutcome {
                        task_name: task_name.to_string(),
                        lang: lang_id,
                        synthesized_hole: candidate.clone(),
                        round1_hole: candidate.clone(),
                        final_code: candidate,
                        syntax_valid: check.syntax_valid,
                        compiled_and_passed: true,
                        round1_passed: true,
                        exact_symbol_copy_fidelity: verbatim_hits,
                        hole_copy_tokens_emitted: symbol_table.len(),
                        locked_surrounding_preserved: true,
                        repair_rounds: 0,
                        localized_line: None,
                        mean_block_ms: 0.0,
                        jepa_surprise_delta: jepa_delta,
                        last_diagnostic: String::new(),
                        proposal_remask_rounds_used: 0,
                        proposal_remasked_tokens: 0,
                        proposal_valid: true,
                    });
                } else if let Some(eng) = engine.as_deref_mut() {
                    eng.memory_mut()
                        .concept_programs_mut()
                        .record_code_skill_outcome(skill_id, false, 0, epoch);
                }
            }
        }

        // 2. Seed `CodeBrain` 16-slot fovea on the initial snippet.
        self.brain.reset_task_fovea();
        let total_lines = target_span.lines().count().max(1);
        self.brain.fovea.push_slot(FoveaSlot {
            key: format!("entry:{entry_file}:1"),
            file_path: entry_file.clone(),
            symbol: Some(init_fn_name.clone()),
            start_line: 1,
            end_line: total_lines.min(32),
            verbatim_span: target_span.lines().take(32).collect::<Vec<_>>().join("\n"),
            salience: 0.85,
            last_epoch: engine.as_deref().map_or(0, CognitiveEngine::epoch),
        });

        let mut last_diag = initial_diag.unwrap_or_default().to_string();
        let mut last_stdout = initial_stdout.unwrap_or_default().to_string();
        let mut localized_line: Option<usize> = None;
        let mut round1_code = String::new();
        let mut round1_passed = false;
        let mut final_code = target_span.to_string();
        let mut final_check = SandboxedVerifyResult {
            syntax_valid: false,
            compiled: false,
            tests_passed: false,
            toolchain_unavailable: false,
            stderr: last_diag.clone(),
            stdout: last_stdout.clone(),
        };
        let mut rounds_used = 0usize;
        let mut total_round_ms = 0.0f32;
        let total_attempts = 1 + self.max_retries;

        for round in 0..total_attempts {
            rounds_used = round + 1;
            let mut cur_files = BTreeMap::new();
            cur_files.insert(entry_file.clone(), final_code.clone());
            if !test_harness.trim().is_empty() {
                cur_files.insert(test_file.clone(), test_harness.to_string());
            }
            let cur_repo = {
                let eye = self
                    .eyes
                    .entry(lang_id.clone())
                    .or_insert_with(|| DistributionalCodeRoleLearner::new(&lang_id));
                eye.analyze_repo(&cur_files)
            };

            // Run deliberative `CodeBrain::diagnose_and_plan` whenever an oracle failure is active.
            let mut brain_contract_opt: Option<String> = None;
            let mut brain_context_opt: Option<String> = None;
            let mut merged_verbatim: Vec<String> = symbol_table.to_vec();
            if !last_diag.is_empty() || !last_stdout.is_empty() {
                let mut parsed_diag =
                    parse_oracle_diagnostic(lang_kind, &last_stdout, &last_diag, Path::new("."));
                if parsed_diag.line.is_none() {
                    parsed_diag.line = neuroaxis_grounding::extract_diag_line(
                        &spec.diag_regex_file_line_col,
                        &last_diag,
                        spec.diag_scan_reverse,
                    )
                    .or_else(|| {
                        neuroaxis_grounding::extract_diag_line(
                            &spec.diag_regex_file_line_col,
                            &last_stdout,
                            spec.diag_scan_reverse,
                        )
                    })
                    .map(|m| m.line);
                }
                if parsed_diag.file_path.is_none() {
                    parsed_diag.file_path = Some(entry_file.clone());
                }
                if parsed_diag.line.is_some() {
                    localized_line = parsed_diag.line;
                }
                let oracle_res = OracleRunResult {
                    passed: false,
                    exit_code: 1,
                    stdout: last_stdout.clone(),
                    stderr: last_diag.clone(),
                    diag: Some(parsed_diag),
                };
                let plan = self.brain.diagnose_and_plan(
                    lang_kind,
                    &cur_repo,
                    &cur_files,
                    goal,
                    None,
                    &oracle_res,
                );
                self.stats.brain_plans_run = self.stats.brain_plans_run.saturating_add(1);
                if plan.abstained {
                    self.stats.brain_abstentions = self.stats.brain_abstentions.saturating_add(1);
                } else {
                    brain_contract_opt = Some(plan.contract.clone());
                    for node in &plan.thought_ir.nodes {
                        if let ThoughtNode::CodeEdit {
                            local_context,
                            verbatim_identifiers,
                            ..
                        } = node
                        {
                            if !local_context.trim().is_empty() && final_code.lines().count() > 40 {
                                brain_context_opt = Some(local_context.clone());
                            }
                            for v in verbatim_identifiers {
                                if !v.is_empty() && !merged_verbatim.contains(v) {
                                    merged_verbatim.push(v.clone());
                                }
                            }
                        }
                    }
                }
            }

            let contract = if last_diag.is_empty() && last_stdout.is_empty() {
                goal.to_string()
            } else {
                match brain_contract_opt {
                    Some(bc) if !bc.is_empty() => {
                        let short_bc: String = bc.chars().take(240).collect();
                        format!("{goal}\nDiagnosis: {short_bc}")
                    }
                    _ => {
                        let short_diag: String = last_diag.chars().take(240).collect();
                        format!("{goal}\nFix error: {short_diag}")
                    }
                }
            };
            let local_ctx = brain_context_opt.unwrap_or_else(|| final_code.clone());
            let ir = ThoughtIR {
                schema_version: neuroaxis_core::THOUGHT_IR_SCHEMA_VERSION,
                speech_act: ThoughtSpeechAct::EmitCodeEdit,
                target_lang: LanguageTag::new(&lang_id),
                listener_id: None,
                nodes: vec![ThoughtNode::CodeEdit {
                    lang: lang_id.clone(),
                    file_path: entry_file.clone(),
                    symbol: init_fn_name.clone(),
                    op: if initial_diag.is_some() || round > 0 {
                        "repair".to_string()
                    } else {
                        "implement".to_string()
                    },
                    contract,
                    local_context: local_ctx,
                    verbatim_identifiers: merged_verbatim.clone(),
                }],
                verbatim_spans: merged_verbatim,
                affect_tone_hint: neuroaxis_core::AffectToneHint::default(),
                expected_polarity: None,
                epoch: engine.as_deref().map_or(0, CognitiveEngine::epoch),
            };

            let realized = {
                let mut guard = self
                    .realizer
                    .lock()
                    .map_err(|_| WorkspaceError::Store("realizer mutex poisoned".to_string()))?;
                self.try_auto_attach_lora(&mut guard, &lang_id);
                guard.realize(&ir)?
            };
            total_round_ms += realized.latency_ms;
            let candidate = realized.text.trim().to_string();
            let check = self.verifier.verify_with_spec(&spec, &candidate, test_harness);
            if round == 0 {
                round1_code = candidate.clone();
                round1_passed = check.tests_passed;
            }
            final_code = candidate;
            last_diag = check.stderr.clone();
            last_stdout = check.stdout.clone();
            final_check = check;
            if final_check.tests_passed {
                break;
            }
        }

        // 3. Objective Oracle Graduation (`VerifiedCodeWitness::from_oracle` -> `ConceptProgramLibrary`).
        // Unverified or failing candidates NEVER graduate (`unverified_code_skill_count == 0`).
        let jepa_delta = engine
            .as_deref()
            .map_or(0.0, |eng| compute_readonly_code_jepa_delta(eng, goal, &final_code));
        if let Some(witness) = VerifiedCodeWitness::from_oracle(
            final_check.compiled,
            final_check.tests_passed,
            final_check.toolchain_unavailable,
        ) {
            if let Some(eng) = engine {
                if !family_sig.is_empty() && !test_harness.trim().is_empty() {
                    let mut pass_files = BTreeMap::new();
                    pass_files.insert(entry_file.clone(), final_code.clone());
                    let pass_repo = {
                        let eye = self
                            .eyes
                            .entry(lang_id.clone())
                            .or_insert_with(|| DistributionalCodeRoleLearner::new(&lang_id));
                        eye.analyze_repo(&pass_files)
                    };
                    let (fn_name, params) = if let Some(sym) =
                        primary_callable(&pass_repo, &entry_file, task_name, symbol_table)
                    {
                        (sym.name.clone(), sym.params.clone())
                    } else {
                        (init_fn_name.clone(), init_params.clone())
                    };
                    let alpha_tmpl = alpha_normalize_code(&final_code, &fn_name, &params);
                    let mut edge_cases = Vec::new();
                    if initial_diag.is_some() || !round1_passed {
                        edge_cases.push("oracle_repaired_defect".to_string());
                    }
                    let epoch = eng.epoch();
                    if eng
                        .memory_mut()
                        .concept_programs_mut()
                        .graduate_verified_code_skill(
                            witness,
                            &lang_id,
                            &family_sig,
                            &alpha_tmpl,
                            params.len(),
                            edge_cases,
                            epoch,
                        )
                        .is_some()
                    {
                        self.stats.skills_graduated =
                            self.stats.skills_graduated.saturating_add(1);
                    }
                }
            }
        }

        let verbatim_hits = if symbol_table.is_empty() {
            1.0
        } else {
            let hits = symbol_table
                .iter()
                .filter(|s| s.is_empty() || final_code.contains(s.as_str()))
                .count();
            hits as f32 / symbol_table.len() as f32
        };

        Ok(CodeSynthesisOutcome {
            task_name: task_name.to_string(),
            lang: lang_id,
            synthesized_hole: final_code.clone(),
            round1_hole: round1_code,
            final_code,
            syntax_valid: final_check.syntax_valid,
            compiled_and_passed: final_check.tests_passed,
            round1_passed,
            exact_symbol_copy_fidelity: verbatim_hits,
            hole_copy_tokens_emitted: symbol_table.len(),
            locked_surrounding_preserved: true,
            repair_rounds: rounds_used,
            localized_line,
            mean_block_ms: if rounds_used > 0 {
                total_round_ms / rounds_used as f32
            } else {
                0.0
            },
            jepa_surprise_delta: jepa_delta,
            last_diagnostic: last_diag,
            proposal_remask_rounds_used: 0,
            proposal_remasked_tokens: 0,
            proposal_valid: final_check.syntax_valid,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_lang_roundtrip_and_lossy_mapping() {
        assert_eq!(CodeLang::Rust.id(), "rust");
        assert_eq!(CodeLang::Python.id(), "python");
        assert_eq!(CodeLang::from_id_lossy("py"), CodeLang::Python);
        assert_eq!(CodeLang::from_id_lossy("Python"), CodeLang::Python);
        assert_eq!(CodeLang::from_id_lossy("rust"), CodeLang::Rust);
        assert_eq!(CodeLang::from_id_lossy("unknown"), CodeLang::Rust);
    }

    #[test]
    fn sandboxed_verifier_validates_python_and_syntax() {
        let v = SandboxedCodeVerifier::new();
        let ok = v.verify(
            CodeLang::Python,
            "def add_pair(a, b):\n    return a + b\n",
            "assert add_pair(2, 3) == 5",
        );
        assert!(ok.syntax_valid);
        assert!(ok.compiled);
        assert!(ok.tests_passed, "stderr: {}", ok.stderr);

        let bad = v.verify(
            CodeLang::Python,
            "def broken(a:\n    return a",
            "assert True",
        );
        assert!(!bad.syntax_valid || !bad.compiled || !bad.tests_passed);
    }

    #[test]
    fn code_pipeline_alpha_normalizes_and_instantiates_unseen_identifiers() {
        let src = "def add_pair(left, right):\n    return left + right\n";
        let alpha = alpha_normalize_code(src, "add_pair", &["left".to_string(), "right".to_string()]);
        assert_eq!(alpha, "def $FUNC($ARG0, $ARG1):\n    return $ARG0 + $ARG1\n");
        let reused = instantiate_alpha_code_skill(
            &alpha,
            "sum_items",
            &["first".to_string(), "second".to_string()],
        );
        assert_eq!(
            reused,
            "def sum_items(first, second):\n    return first + second\n"
        );
        let v = SandboxedCodeVerifier::new();
        let ok = v.verify(CodeLang::Python, &reused, "assert sum_items(7, 8) == 15");
        assert!(ok.compiled && ok.tests_passed);
    }

    #[test]
    fn code_pipeline_brain_diagnoses_rejects_unverified_and_transfers_graduated_skill() {
        use crate::model::{WorkspaceConfig, WorkspaceModel};
        use neuroaxis_grounding::{
            RealizerBpeTokenizer, ThoughtRealizerConfig, ThoughtRealizerPrefixLM,
        };
        use neuroaxis_memory::AssociativeMemory;

        let dev = burn::tensor::Device::flex();
        dev.seed(11);
        let rcfg = ThoughtRealizerConfig {
            vocab_size: 384,
            d_model: 32,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 16,
            d_ff: 64,
            max_seq_len: 1024,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
        };
        let bpe = RealizerBpeTokenizer::byte_only(rcfg.vocab_size);
        let model = ThoughtRealizerPrefixLM::new(&rcfg, &dev);
        let realizer =
            DedicatedNeuralRealizer::from_burn_model(model, bpe, true, None).expect("realizer");
        let mut pipe = CodeRealizerPipeline::new(Arc::new(Mutex::new(realizer)));
        pipe.max_retries = 0;

        let wcfg = WorkspaceConfig {
            dim: 32,
            ..WorkspaceConfig::default()
        };
        let mut engine = CognitiveEngine::new(
            WorkspaceModel::new(&wcfg, &dev),
            AssociativeMemory::new(32),
            wcfg,
            dev,
        );

        // 1. Failing repair triggers `CodeBrain::diagnose_and_plan`, localizes the failing line,
        // and strictly refuses to graduate an unverified skill.
        let fail_out = pipe
            .repair_code_with_engine(
                Some(&mut engine),
                "broken_div",
                "python",
                "divide left by right",
                "def broken_div(left, right):\n    return left / 0\n",
                &[
                    "broken_div".to_string(),
                    "left".to_string(),
                    "right".to_string(),
                ],
                "assert broken_div(4, 2) == 2",
            )
            .expect("repair run");
        assert!(!fail_out.compiled_and_passed);
        assert!(fail_out.localized_line.is_some());
        assert!(pipe.stats().brain_plans_run >= 1);
        assert_eq!(pipe.stats().skills_graduated, 0);
        assert_eq!(engine.memory().concept_programs().unverified_code_skill_count(), 0);

        // 2. Graduate a verified witness into `engine.procedural_skills_mut()` and confirm
        // Round-0 alpha-renamed transfer on unseen identifiers without calling the realizer.
        let verified_src = "def add_pair(left, right):\n    return left + right\n";
        let check = pipe
            .verifier()
            .verify(CodeLang::Python, verified_src, "assert add_pair(2, 3) == 5");
        let witness = VerifiedCodeWitness::from_oracle(
            check.compiled,
            check.tests_passed,
            check.toolchain_unavailable,
        )
        .expect("verified witness");
        let fam = normalize_code_family_signature("add two numbers");
        let alpha = alpha_normalize_code(
            verified_src,
            "add_pair",
            &["left".to_string(), "right".to_string()],
        );
        assert!(engine
            .memory_mut()
            .concept_programs_mut()
            .graduate_verified_code_skill(witness, "python", &fam, &alpha, 2, Vec::new(), 1)
            .is_some());

        let transferred = pipe
            .synthesize_code_with_engine(
                Some(&mut engine),
                "sum_values",
                "python",
                "add two numbers",
                "def sum_values(first, second):\n    pass\n",
                &[
                    "sum_values".to_string(),
                    "first".to_string(),
                    "second".to_string(),
                ],
                "assert sum_values(10, 5) == 15",
            )
            .expect("skill transfer synthesis");
        assert!(transferred.compiled_and_passed);
        assert_eq!(transferred.repair_rounds, 0);
        assert!(transferred.final_code.contains("def sum_values(first, second):"));
        assert_eq!(pipe.stats().skills_reused, 1);
        assert_eq!(engine.memory().concept_programs().unverified_code_skill_count(), 0);
        let _ = pipe.consolidate_sleep_schemas();
    }

    #[test]
    fn m140_1_polyglot_code_realizer_pipeline_dispatches_typescript_and_zig_from_registry() {
        use crate::model::{WorkspaceConfig, WorkspaceModel};
        use neuroaxis_grounding::{
            RealizerBpeTokenizer, RealizerLoraConfig, RealizerLoraPack, ThoughtRealizerConfig,
            ThoughtRealizerPrefixLM,
        };
        use neuroaxis_memory::AssociativeMemory;

        let dev = burn::tensor::Device::flex();
        dev.seed(1401);
        let rcfg = ThoughtRealizerConfig {
            vocab_size: 384,
            d_model: 32,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 16,
            d_ff: 64,
            max_seq_len: 1024,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
        };
        let bpe = RealizerBpeTokenizer::byte_only(rcfg.vocab_size);
        let model = ThoughtRealizerPrefixLM::new(&rcfg, &dev);
        let realizer =
            DedicatedNeuralRealizer::from_burn_model(model, bpe, true, None).expect("realizer");

        // Write a compact realizer_lora_zig.bpk into a temp lora dir to verify auto-attachment.
        let tmp_dir = std::env::temp_dir().join(format!("neuroaxis_m140_1_lora_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("create temp lora dir");
        let lcfg = RealizerLoraConfig {
            rank: 2,
            alpha: 4.0,
            d_model: rcfg.d_model,
            q_dim: rcfg.n_heads * rcfg.head_dim,
            kv_dim: rcfg.n_kv_heads * rcfg.head_dim,
            d_ff: rcfg.d_ff,
            n_layers: rcfg.n_layers,
        };
        let lpack = RealizerLoraPack::new(&lcfg, &dev);
        let zig_lora_path = tmp_dir.join("realizer_lora_zig.bpk");
        lpack
            .save_checkpoint(&zig_lora_path)
            .expect("save temp zig lora");
        neuroaxis_grounding::RealizerLoraMeta {
            version: 1,
            lang_tag: "zig".to_string(),
            config: lcfg,
            param_count: 0,
            source_note: "m140_1_test".to_string(),
        }
        .save_for_ckpt(&zig_lora_path)
        .expect("save temp zig lora meta");

        let mut pipe = CodeRealizerPipeline::new(Arc::new(Mutex::new(realizer)))
            .with_lora_dir(&tmp_dir);
        pipe.max_retries = 0;

        assert!(pipe.resolve_lang_spec("ts").is_ok());
        assert!(pipe.resolve_lang_spec("typescript").is_ok());
        assert!(pipe.resolve_lang_spec("zig").is_ok());
        assert!(pipe.resolve_lang_spec("nonexistent_lang").is_err());

        let wcfg = WorkspaceConfig {
            dim: 32,
            ..WorkspaceConfig::default()
        };
        let mut engine = CognitiveEngine::new(
            WorkspaceModel::new(&wcfg, &dev),
            AssociativeMemory::new(32),
            wcfg,
            dev,
        );

        let ts_out = pipe
            .synthesize_code_with_engine(
                Some(&mut engine),
                "ts_add",
                "ts",
                "add left and right",
                "function tsAdd(left: number, right: number): number { return left + right; }",
                &["tsAdd".to_string(), "left".to_string(), "right".to_string()],
                "if (tsAdd(2, 3) !== 5) process.exit(1);",
            )
            .expect("ts synthesis");
        assert_eq!(ts_out.lang, "typescript");
        assert!(pipe.has_eye("typescript"));

        // Verify real TypeScript execution through SandboxedCodeVerifier (node strips TS types).
        let ts_check = pipe.verifier().verify_lang_id(
            "typescript",
            "function tsAdd(left: number, right: number): number { return left + right; }",
            "if (tsAdd(2, 3) !== 5) process.exit(1);",
        );
        assert!(ts_check.syntax_valid, "ts syntax stderr: {}", ts_check.stderr);
        if !ts_check.toolchain_unavailable {
            assert!(ts_check.tests_passed, "ts test stderr: {}", ts_check.stderr);
        }

        let zig_out = pipe
            .synthesize_code_with_engine(
                Some(&mut engine),
                "zig_add",
                "zig",
                "add left and right",
                "pub fn zigAdd(a: i32, b: i32) i32 { return a + b; }",
                &["zigAdd".to_string(), "a".to_string(), "b".to_string()],
                "test \"add\" { try @import(\"std\").testing.expectEqual(@as(i32, 5), zigAdd(2, 3)); }",
            )
            .expect("zig synthesis");
        assert_eq!(zig_out.lang, "zig");
        assert!(pipe.has_eye("zig"));
        assert_eq!(pipe.eye_count(), 2);
        assert!(
            pipe.shared_realizer()
                .lock()
                .expect("lock")
                .has_lora("zig"),
            "expected realizer_lora_zig.bpk auto-attached"
        );
        assert_eq!(engine.memory().concept_programs().unverified_code_skill_count(), 0);
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn m140_1_verify_thought_with_code_graduates_hypothesis_via_sandbox_verifier() {
        use crate::model::{WorkspaceConfig, WorkspaceModel};
        use crate::runtime::{CognitiveRuntime, RuntimeConfig};
        use neuroaxis_core::{PartOfSpeech, SemanticCategory, SemanticRelationKind};
        use neuroaxis_memory::{AssociativeMemory, RelationSource};

        let dev = burn::tensor::Device::flex();
        let wcfg = WorkspaceConfig {
            dim: 32,
            ..WorkspaceConfig::default()
        };
        let mut mem = AssociativeMemory::new(32);
        let subj = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("py_double".to_string()),
                neuroaxis_core::deterministic_unit_vec(1, 32),
                None,
                1,
            )
            .expect("subj");
        let prop = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("doubles_int".to_string()),
                neuroaxis_core::deterministic_unit_vec(2, 32),
                None,
                1,
            )
            .expect("prop");
        let premise_node = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("int_fn".to_string()),
                neuroaxis_core::deterministic_unit_vec(3, 32),
                None,
                1,
            )
            .expect("premise");
        let _ = mem.learn_relation_with_source(
            subj,
            SemanticRelationKind::Hypernym,
            premise_node,
            0.0,
            1,
            RelationSource::HumanDirect,
        );
        assert!(mem.stage_thought_hypothesis(
            subj,
            SemanticRelationKind::HasProperty,
            prop,
            &[(subj, SemanticRelationKind::Hypernym, premise_node)],
            1,
        ));
        let engine = CognitiveEngine::new(WorkspaceModel::new(&wcfg, &dev), mem, wcfg, dev);
        let rt = CognitiveRuntime::spawn(
            engine,
            RuntimeConfig {
                tick_hz: 20.0,
                start_paused: true,
                max_batch_frames: 4,
            },
            Vec::new(),
        )
        .expect("spawn runtime");
        let handle = rt.handle();
        let triple = (subj, SemanticRelationKind::HasProperty, prop);

        // Default gate MUST block execution when enable_agent_commands == false.
        let blocked = handle.verify_thought_with_code(
            triple,
            "python".to_string(),
            "def f(x):\n    return x * 2\n".to_string(),
            "assert f(3) == 6\n".to_string(),
        );
        assert!(blocked.is_err(), "default agent-command gate must refuse execution");

        // Opt-in confirms passing hypothesis and contradicts failing hypothesis.
        handle.set_agent_commands_enabled(true).expect("enable");
        let (ok_res, ok_verdict) = handle
            .verify_thought_with_code(
                triple,
                "python".to_string(),
                "def f(x):\n    return x * 2\n".to_string(),
                "assert f(3) == 6\n".to_string(),
            )
            .expect("verify pass");
        assert!(ok_res.compiled && ok_res.tests_passed);
        assert_eq!(ok_verdict, Some(true));

        let (bad_res, bad_verdict) = handle
            .verify_thought_with_code(
                triple,
                "python".to_string(),
                "def f(x):\n    return x + 1\n".to_string(),
                "assert f(3) == 6\n".to_string(),
            )
            .expect("verify fail");
        assert!(bad_res.compiled && !bad_res.tests_passed);
        assert_eq!(bad_verdict, Some(false));

        let engine = rt.shutdown().expect("engine returned on shutdown");
        assert_eq!(engine.memory().concept_programs().unverified_code_skill_count(), 0);
    }
}
