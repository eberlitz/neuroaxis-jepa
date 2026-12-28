//! Sandboxed compiler/interpreter verification & unified `136.5M` `CodeEditIR` realizer pipeline
//! (`M134-4`, `D-160`).
//!
//! Replaces the legacy `BD3-LM` `code_grammar` / `code_vocoder_pipeline` stack with:
//! - [`CodeLang`]: thin bootstrap alias for Rust and Python (prefer `CodeLangSpec` /
//!   `CodeLangRegistry` for arbitrary data-driven languages).
//! - [`SandboxedCodeVerifier`]: shell-free allowlist-gated verifier driven by `CodeLangSpec`.
//! - [`CodeRealizerPipeline`]: executes `ThoughtSpeechAct::EmitCodeEdit` through the shared
//!   `DedicatedNeuralRealizer` (`CpuQ8`, `0.0 MiB` VRAM) with up to `2` diagnostic retry rounds.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use neuroaxis_core::{LanguageTag, ThoughtIR, ThoughtNode, ThoughtSpeechAct};
use neuroaxis_grounding::{CodeLangRegistry, CodeLangSpec};
use serde::{Deserialize, Serialize};

use crate::dedicated_realizer::DedicatedNeuralRealizer;
use crate::model::WorkspaceError;
use crate::reasoning::{AgentCommandRequest, CommandPolicy, SandboxedCommandExecutor};
use crate::thought_realizer::ThoughtIrRealizer;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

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
    /// Bootstrap verifier with Rust (`rustc`) and Python (`python3`) specs.
    pub fn new() -> Self {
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
    pub lang: CodeLang,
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
}

/// Unified `M134-4` code synthesis/repair pipeline backed by the shared
/// `136.5M` [`DedicatedNeuralRealizer`] (`EmitCodeEdit`) + [`SandboxedCodeVerifier`].
pub struct CodeRealizerPipeline {
    realizer: Arc<Mutex<DedicatedNeuralRealizer>>,
    verifier: SandboxedCodeVerifier,
    max_retries: usize,
    stats: CodeRealizerStats,
    total_ms: f64,
}

impl CodeRealizerPipeline {
    pub fn new(realizer: Arc<Mutex<DedicatedNeuralRealizer>>) -> Self {
        Self {
            realizer,
            verifier: SandboxedCodeVerifier::new(),
            max_retries: 2,
            stats: CodeRealizerStats::default(),
            total_ms: 0.0,
        }
    }

    pub fn with_verifier(mut self, verifier: SandboxedCodeVerifier) -> Self {
        self.verifier = verifier;
        self
    }

    pub fn stats(&self) -> CodeRealizerStats {
        self.stats
    }

    pub fn verifier(&self) -> &SandboxedCodeVerifier {
        &self.verifier
    }

    pub fn synthesize_code(
        &mut self,
        task_name: &str,
        lang: CodeLang,
        goal: &str,
        template_src: &str,
        symbol_table: &[String],
        test_harness: &str,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        let t0 = Instant::now();
        let outcome = self.run_edit_loop(
            task_name,
            lang,
            goal,
            template_src,
            symbol_table,
            test_harness,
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
        lang: CodeLang,
        goal: &str,
        broken_code: &str,
        symbol_table: &[String],
        test_harness: &str,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        let t0 = Instant::now();
        let init_check = self.verifier.verify(lang, broken_code, test_harness);
        let init_diag = if init_check.tests_passed {
            None
        } else {
            Some(init_check.stderr.trim().to_string())
        };
        let outcome = self.run_edit_loop(
            task_name,
            lang,
            goal,
            broken_code,
            symbol_table,
            test_harness,
            init_diag.as_deref(),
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
        &self,
        task_name: &str,
        lang: CodeLang,
        goal: &str,
        target_span: &str,
        symbol_table: &[String],
        test_harness: &str,
        initial_diag: Option<&str>,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        let mut last_diag = initial_diag.unwrap_or_default().to_string();
        let mut round1_code = String::new();
        let mut round1_passed = false;
        let mut final_code = target_span.to_string();
        let mut final_check = SandboxedVerifyResult {
            syntax_valid: false,
            compiled: false,
            tests_passed: false,
            toolchain_unavailable: false,
            stderr: last_diag.clone(),
            stdout: String::new(),
        };
        let mut rounds_used = 0usize;
        let mut total_round_ms = 0.0f32;
        let total_attempts = 1 + self.max_retries;

        for round in 0..total_attempts {
            rounds_used = round + 1;
            let contract = if last_diag.is_empty() {
                goal.to_string()
            } else {
                let short_diag: String = last_diag.chars().take(400).collect();
                format!("{goal}\nFix error: {short_diag}")
            };
            let ir = ThoughtIR {
                schema_version: neuroaxis_core::THOUGHT_IR_SCHEMA_VERSION,
                speech_act: ThoughtSpeechAct::EmitCodeEdit,
                target_lang: LanguageTag::new(lang.id()),
                listener_id: None,
                nodes: vec![ThoughtNode::CodeEdit {
                    lang: lang.id().to_string(),
                    file_path: task_name.to_string(),
                    symbol: task_name.to_string(),
                    op: if initial_diag.is_some() {
                        "repair".to_string()
                    } else {
                        "implement".to_string()
                    },
                    contract,
                    local_context: target_span.to_string(),
                    verbatim_identifiers: symbol_table.to_vec(),
                }],
                verbatim_spans: symbol_table.to_vec(),
                affect_tone_hint: neuroaxis_core::AffectToneHint::default(),
                expected_polarity: None,
                epoch: 0,
            };

            let realized = {
                let guard = self
                    .realizer
                    .lock()
                    .map_err(|_| WorkspaceError::Store("realizer mutex poisoned".to_string()))?;
                guard.realize(&ir)?
            };
            total_round_ms += realized.latency_ms;
            let candidate = realized.text.trim().to_string();
            let check = self.verifier.verify(lang, &candidate, test_harness);
            if round == 0 {
                round1_code = candidate.clone();
                round1_passed = check.tests_passed;
            }
            final_code = candidate;
            last_diag = check.stderr.clone();
            final_check = check;
            if final_check.tests_passed {
                break;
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
            lang,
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
            localized_line: None,
            mean_block_ms: if rounds_used > 0 {
                total_round_ms / rounds_used as f32
            } else {
                0.0
            },
            jepa_surprise_delta: 0.0,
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
}
