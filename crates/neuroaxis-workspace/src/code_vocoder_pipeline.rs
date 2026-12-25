//! Downstream `OutputRouter` pipeline & Active Inference compiler-guided AST-hole repair loop
//! for native `BD3-LM` `CodeVocoder` (`M58b`, `D-044`, `D-049`, `R-092`).
//!
//! - Implements `RoutedDecoder` on `DecoderChannelKind::CodeSynth` (slot 6) with strict
//!   `Idle` / `ConsolidateSleep` silence (`0` emissions) and live `PendingCodeTask` execution.
//! - Uses unified lossless `16 × 512d` [`build_vocoder_slots_for_text`] (exact train/inference
//!   parity with [`crate::code_vocoder_train`]).
//! - Supports BOTH whole-body `/*HOLE:expr_body:16*/` synthesis AND zero-hint raw
//!   [`CodeVocoderPipeline::repair_broken_code`] via automatic `rustc` / `python3` diagnostic
//!   localization (`auto_mask_failing_line`).
//! - Caps repair rounds strictly at `default = 3` (`pass@1` & `pass@3`, zero exhaustive search)
//!   and measures symbol copy fidelity strictly over synthesized hole tokens.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use burn::prelude::*;
use burn::tensor::TensorData;
use neuroaxis_core::{
    CognitiveAction, DecoderChannelKind, DecoderId, RoutedOutputPacket, ThoughtState, l2_norm,
    l2_normalize,
};
use neuroaxis_grounding::{
    BPE_COPY_BASE_ID, BPE_MAX_COPY_SLOTS, ByteBpeTokenizer, CodeLang,
    CodeLangRegistry, CodeLangSpec, CompiledAstTemplate, ContextualTextEncoder, ProposalValidator,
    TextVocoder, TextVocoderConfig, VOCODER_BLOCK_SIZE, VOCODER_INTENT_CODE, VOCODER_LANG_CODE,
    VOCODER_MAX_SLOTS, VocoderDecodeConfig, auto_mask_failing_line, auto_mask_failing_line_with_spec,
    build_vocoder_cond_vec, canonicalize_code_goal_for_lang, compile_ast_template,
    compile_ast_template_with_spec, default_proposal_validator, materialize_full_code,
    validate_scoped_syntax_with_spec,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::engine::CognitiveEngine;
use crate::model::{WorkspaceError, WorkspaceModel};
use crate::output_pipeline::RoutedDecoder;
use crate::reasoning::{AgentCommandRequest, CommandPolicy, SandboxedCommandExecutor};
use crate::text_train::build_word_embedding_lookup;
use crate::vocoder_pipeline::build_vocoder_slots_for_text;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Queued code synthesis task executed when `OutputRouterModule` routes a non-idle thought
/// packet to [`DecoderChannelKind::CodeSynth`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingCodeTask {
    pub task_name: String,
    pub lang: CodeLang,
    pub goal: String,
    pub template_src: String,
    pub symbol_table: Vec<String>,
    pub test_harness: String,
}

/// Configuration for [`CodeVocoderPipeline`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodeVocoderPipelineConfig {
    pub decoder_id: DecoderId,
    pub max_repair_rounds: usize,
    pub decode: VocoderDecodeConfig,
    /// M86 ablation flag: when `true`, disables per-position vocabulary masks (`allowed_per_pos`)
    /// so BD3 decoding relies on unconstrained logits + optional `ProposalValidator` remasking.
    #[serde(default)]
    pub disable_position_masks: bool,
}

impl Default for CodeVocoderPipelineConfig {
    fn default() -> Self {
        Self {
            decoder_id: DecoderChannelKind::CodeSynth.default_decoder_id(),
            max_repair_rounds: 3,
            decode: VocoderDecodeConfig {
                max_blocks: 1,
                min_blocks: 1,
                denoise_steps: 16,
                early_exit_conf: 0.92,
                copy_gate_boost: 0.25,
                remask_passes: 0,
                proposal_remask_rounds: 2,
                ..Default::default()
            },
            disable_position_masks: false,
        }
    }
}

/// Telemetry counters for [`CodeVocoderPipeline`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeVocoderPipelineStats {
    pub syntheses_attempted: u64,
    pub syntheses_passed: u64,
    pub silent_skips: u64,
    pub total_repair_rounds: u64,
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

/// Structured outcome of a scoped synthesis or Active Inference compiler-guided repair task.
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

fn is_idle_or_sleep(thought: &ThoughtState) -> bool {
    thought.is_idle
        || thought
            .telemetry
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { .. }))
}

fn is_scoped_keyword_or_type(word: &str) -> bool {
    matches!(
        word,
        "if" | "else"
            | "return"
            | "true"
            | "false"
            | "True"
            | "False"
            | "and"
            | "or"
            | "not"
            | "abs"
            | "min"
            | "max"
            | "i32"
            | "i64"
            | "usize"
            | "f32"
            | "f64"
            | "bool"
            | "int"
            | "float"
            | "str"
    )
}

/// Computes strict hole-only Plane-3 symbol copy fidelity:
/// - Counts `[COPY_0..n_syms]` tokens emitted inside `tmpl.hole_positions`.
/// - Extracts all identifier words in the synthesized hole text and checks that ZERO out-of-scope
///   identifiers were hallucinated (never credits locked function signatures!).
fn compute_hole_symbol_fidelity(
    bpe: &ByteBpeTokenizer,
    tmpl: &CompiledAstTemplate,
    block_ids: &[u16],
    symbol_table: &[String],
) -> (f32, usize, String) {
    let n_syms = symbol_table.len().min(BPE_MAX_COPY_SLOTS) as u16;
    let mut hole_ids = Vec::with_capacity(tmpl.hole_positions.len());
    let mut copy_emitted = 0usize;
    let mut any_hole_allows_copy = false;

    for &pos in &tmpl.hole_positions {
        if let Some(Some(allowed)) = tmpl.allowed_per_pos.get(pos) {
            if allowed
                .iter()
                .any(|&id| id >= BPE_COPY_BASE_ID && id < BPE_COPY_BASE_ID + n_syms)
            {
                any_hole_allows_copy = true;
            }
        }
        if let Some(&tid) = block_ids.get(pos) {
            hole_ids.push(tid);
            if tid >= BPE_COPY_BASE_ID && tid < BPE_COPY_BASE_ID + n_syms {
                copy_emitted += 1;
            }
        }
    }

    let hole_text = bpe.decode_with_copy_spans(&hole_ids, symbol_table);

    // Extract identifier runs from `hole_text` to verify 0 hallucinated out-of-scope identifiers.
    let mut idents = Vec::new();
    let mut cur = String::new();
    for ch in hole_text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else {
            if !cur.is_empty() {
                if cur.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                    && !is_scoped_keyword_or_type(&cur)
                {
                    idents.push(cur.clone());
                }
                cur.clear();
            }
        }
    }
    if !cur.is_empty()
        && cur.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && !is_scoped_keyword_or_type(&cur)
    {
        idents.push(cur);
    }

    if !any_hole_allows_copy {
        // Pure type-only or operator-only hole (e.g. `E0308` return type): 1.0 iff zero hallucinated idents.
        let fidelity = if idents.is_empty() { 1.0 } else { 0.0 };
        return (fidelity, copy_emitted, hole_text.trim().to_string());
    }

    if copy_emitted == 0 || idents.is_empty() {
        return (0.0, copy_emitted, hole_text.trim().to_string());
    }
    let valid_idents = idents
        .iter()
        .filter(|w| symbol_table.iter().any(|s| s == *w))
        .count();
    let fidelity = valid_idents as f32 / idents.len() as f32;
    (fidelity, copy_emitted, hole_text.trim().to_string())
}

/// Native grammar-masked AST-hole `CodeVocoder` pipeline (`DecoderChannelKind::CodeSynth`).
pub struct CodeVocoderPipeline {
    config: CodeVocoderPipelineConfig,
    vocoder: TextVocoder,
    bpe: ByteBpeTokenizer,
    verifier: SandboxedCodeVerifier,
    proposal_validator: Option<Arc<dyn ProposalValidator>>,
    device: Device,
    stats: CodeVocoderPipelineStats,
    pending_task: Option<PendingCodeTask>,
    last_outcome: Option<CodeSynthesisOutcome>,
}

impl CodeVocoderPipeline {
    pub fn new(
        config: CodeVocoderPipelineConfig,
        vocoder: TextVocoder,
        bpe: ByteBpeTokenizer,
        device: Device,
    ) -> Self {
        let verifier = SandboxedCodeVerifier::new();
        let proposal_validator: Option<Arc<dyn ProposalValidator>> =
            Some(default_proposal_validator(verifier.registry().clone()));
        Self {
            config,
            vocoder,
            bpe,
            verifier,
            proposal_validator,
            device: device.without_autodiff(),
            stats: CodeVocoderPipelineStats::default(),
            pending_task: None,
            last_outcome: None,
        }
    }

    pub fn with_verifier(mut self, verifier: SandboxedCodeVerifier) -> Self {
        self.proposal_validator = Some(default_proposal_validator(verifier.registry().clone()));
        self.verifier = verifier;
        self
    }

    pub fn with_proposal_validator(
        mut self,
        validator: Option<Arc<dyn ProposalValidator>>,
    ) -> Self {
        self.proposal_validator = validator;
        self
    }

    pub fn set_proposal_validator(&mut self, validator: Option<Arc<dyn ProposalValidator>>) {
        self.proposal_validator = validator;
    }

    pub fn config_mut(&mut self) -> &mut CodeVocoderPipelineConfig {
        &mut self.config
    }

    pub fn load_from_dir(
        config: CodeVocoderPipelineConfig,
        ckpt_dir: &Path,
        dim: usize,
        device: Device,
    ) -> Result<Self, WorkspaceError> {
        let infer_dev = device.without_autodiff();
        let bpe_path = ckpt_dir.join("code_vocoder_bpe.json");
        let ckpt_path = ckpt_dir.join(format!("code_vocoder_{dim}d.bpk"));
        let bpe = ByteBpeTokenizer::load_json(&bpe_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let voc_cfg = TextVocoderConfig::load_or_default_for_ckpt(&ckpt_path, dim, bpe.vocab_size());
        let vocoder = TextVocoder::new(&voc_cfg, &infer_dev)
            .load_checkpoint(&ckpt_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        Ok(Self::new(config, vocoder, bpe, infer_dev))
    }

    pub fn stats(&self) -> CodeVocoderPipelineStats {
        self.stats
    }

    pub fn bpe(&self) -> &ByteBpeTokenizer {
        &self.bpe
    }

    pub fn verifier(&self) -> &SandboxedCodeVerifier {
        &self.verifier
    }

    pub fn vocoder_param_count(&self) -> usize {
        self.vocoder.param_count()
    }

    /// Queues a code synthesis task to be executed when `OutputRouterModule` routes a non-idle
    /// thought packet to [`DecoderChannelKind::CodeSynth`].
    pub fn queue_routed_task(&mut self, task: PendingCodeTask) {
        self.pending_task = Some(task);
    }

    /// Returns the most recent outcome produced by routed or direct synthesis.
    pub fn last_outcome(&self) -> Option<&CodeSynthesisOutcome> {
        self.last_outcome.as_ref()
    }

    /// Synthesizes or repairs a scoped Rust/Python AST-hole template using grammar-masked parallel
    /// `BD3-LM` diffusion + Plane-3 verbatim symbol copy + Active Inference compiler-guided
    /// inpainting (`<= max_repair_rounds`, default `3`).
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_and_repair(
        &mut self,
        task_name: &str,
        lang: CodeLang,
        goal: &str,
        template_src: &str,
        symbol_table: &[String],
        test_harness: &str,
        memory: &AssociativeMemory,
        ctx_enc: &ContextualTextEncoder,
        ws_model: &WorkspaceModel,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        let tmpl = compile_ast_template(
            &self.bpe,
            lang,
            template_src,
            symbol_table,
            self.vocoder.block_size().max(VOCODER_BLOCK_SIZE),
        )
        .map_err(WorkspaceError::Store)?;
        self.run_compiled_template(
            task_name,
            lang,
            goal,
            &tmpl,
            symbol_table,
            test_harness,
            None,
            None,
            memory,
            ctx_enc,
            ws_model,
        )
    }

    /// Data-driven multilingual synthesis & repair (`M70` + `M86`) for any language registered in
    /// `self.verifier.registry()` (e.g. `rust`, `python`, `typescript`, `javascript`, `go`, `html`, `css`).
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_and_repair_with_spec(
        &mut self,
        task_name: &str,
        lang_id: &str,
        goal: &str,
        template_src: &str,
        symbol_table: &[String],
        test_harness: &str,
        memory: &AssociativeMemory,
        ctx_enc: &ContextualTextEncoder,
        ws_model: &WorkspaceModel,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        let spec = self
            .verifier
            .registry()
            .get(lang_id)
            .cloned()
            .ok_or_else(|| WorkspaceError::Store(format!("unknown language spec '{lang_id}'")))?;
        let tmpl = compile_ast_template_with_spec(
            &self.bpe,
            &spec,
            template_src,
            symbol_table,
            self.vocoder.block_size().max(VOCODER_BLOCK_SIZE),
        )
        .map_err(WorkspaceError::Store)?;
        let lang_alias = CodeLang::from_id_lossy(&spec.id);
        self.run_compiled_template(
            task_name,
            lang_alias,
            goal,
            &tmpl,
            symbol_table,
            test_harness,
            None,
            None,
            memory,
            ctx_enc,
            ws_model,
        )
    }

    /// Zero-hint raw broken-code repair (`M58b`):
    /// 1. Runs `SandboxedCodeVerifier` on `broken_code` (with ZERO human-placed holes) to capture
    ///    the real `rustc` / `python3` diagnostic.
    /// 2. Automatically localizes and masks ONLY the failing line via [`auto_mask_failing_line`],
    ///    locking every surrounding line byte-for-byte.
    /// 3. Feeds the real diagnostic + goal into `JEPA-2 Core v3` and repairs in `<= max_repair_rounds`.
    #[allow(clippy::too_many_arguments)]
    pub fn repair_broken_code(
        &mut self,
        task_name: &str,
        lang: CodeLang,
        goal: &str,
        broken_code: &str,
        symbol_table: &[String],
        test_harness: &str,
        memory: &AssociativeMemory,
        ctx_enc: &ContextualTextEncoder,
        ws_model: &WorkspaceModel,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        let initial_ver = self.verifier.verify(lang, broken_code, test_harness);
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
            self.last_outcome = Some(outcome.clone());
            return Ok(outcome);
        }

        let initial_diag = if !initial_ver.stderr.trim().is_empty() {
            initial_ver.stderr.trim().to_string()
        } else {
            initial_ver.stdout.trim().to_string()
        };
        let auto = auto_mask_failing_line(
            broken_code,
            lang,
            &initial_diag,
            symbol_table,
            &self.bpe,
            self.vocoder.block_size().max(VOCODER_BLOCK_SIZE),
            16,
        )
        .map_err(WorkspaceError::Store)?;

        self.run_compiled_template(
            task_name,
            lang,
            goal,
            &auto.template,
            symbol_table,
            test_harness,
            Some(auto.failing_line),
            Some(&initial_diag),
            memory,
            ctx_enc,
            ws_model,
        )
    }

    /// Spec-driven AST-template synthesis/repair accepting an optional localized line and
    /// compiler/test diagnostic (`M116`, `CODE-5`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_template_with_spec_and_diag(
        &mut self,
        task_name: &str,
        lang_id: &str,
        goal: &str,
        template_src: &str,
        symbol_table: &[String],
        test_harness: &str,
        localized_line: Option<usize>,
        initial_diag: Option<&str>,
        memory: &AssociativeMemory,
        ctx_enc: &ContextualTextEncoder,
        ws_model: &WorkspaceModel,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        let spec = self
            .verifier
            .registry()
            .get(lang_id)
            .cloned()
            .ok_or_else(|| WorkspaceError::Store(format!("unknown language spec '{lang_id}'")))?;
        let tmpl = compile_ast_template_with_spec(
            &self.bpe,
            &spec,
            template_src,
            symbol_table,
            self.vocoder.block_size().max(VOCODER_BLOCK_SIZE),
        )
        .map_err(WorkspaceError::Store)?;
        let lang_alias = CodeLang::from_id_lossy(&spec.id);
        self.run_compiled_template(
            task_name,
            lang_alias,
            goal,
            &tmpl,
            symbol_table,
            test_harness,
            localized_line,
            initial_diag,
            memory,
            ctx_enc,
            ws_model,
        )
    }

    /// Spec-driven single-line auto-masking repair (`M116` baseline / compiler-error path).
    #[allow(clippy::too_many_arguments)]
    pub fn repair_broken_code_with_spec(
        &mut self,
        task_name: &str,
        lang_id: &str,
        goal: &str,
        broken_code: &str,
        symbol_table: &[String],
        test_harness: &str,
        memory: &AssociativeMemory,
        ctx_enc: &ContextualTextEncoder,
        ws_model: &WorkspaceModel,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        let spec = self
            .verifier
            .registry()
            .get(lang_id)
            .cloned()
            .ok_or_else(|| WorkspaceError::Store(format!("unknown language spec '{lang_id}'")))?;
        let lang = CodeLang::from_id_lossy(&spec.id);
        let initial_ver = self.verifier.verify_with_spec(&spec, broken_code, test_harness);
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
            self.last_outcome = Some(outcome.clone());
            return Ok(outcome);
        }

        let initial_diag = if !initial_ver.stderr.trim().is_empty() {
            initial_ver.stderr.trim().to_string()
        } else {
            initial_ver.stdout.trim().to_string()
        };
        let auto = auto_mask_failing_line_with_spec(
            broken_code,
            &spec,
            &initial_diag,
            symbol_table,
            &self.bpe,
            self.vocoder.block_size().max(VOCODER_BLOCK_SIZE),
            16,
        )
        .map_err(WorkspaceError::Store)?;

        self.run_compiled_template(
            task_name,
            lang,
            goal,
            &auto.template,
            symbol_table,
            test_harness,
            Some(auto.failing_line),
            Some(&initial_diag),
            memory,
            ctx_enc,
            ws_model,
        )
    }

    /// Free multi-block `BD3-LM` code synthesis from scratch (`M115`, `CODE-4`):
    /// generates complete code directly from `(goal, symbol_table)` without any pre-written
    /// AST-hole template using `B=8` blocks + `ReMDM` + adaptive CFG + `M86` localized proposal
    /// remasking + `SandboxedCodeVerifier` repair/resample loop (`<= max_repair_rounds`).
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_free_blocks(
        &mut self,
        task_name: &str,
        lang: CodeLang,
        goal: &str,
        symbol_table: &[String],
        test_harness: &str,
        max_tokens: usize,
        memory: &AssociativeMemory,
        ctx_enc: &ContextualTextEncoder,
        ws_model: &WorkspaceModel,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        self.synthesize_free_blocks_with_spec(
            task_name,
            lang.id(),
            goal,
            symbol_table,
            test_harness,
            max_tokens,
            memory,
            ctx_enc,
            ws_model,
        )
    }

    /// Data-driven multilingual free multi-block synthesis (`M115`, `CODE-4`) for any language
    /// registered in `self.verifier.registry()`.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_free_blocks_with_spec(
        &mut self,
        task_name: &str,
        lang_id: &str,
        goal: &str,
        symbol_table: &[String],
        test_harness: &str,
        max_tokens: usize,
        memory: &AssociativeMemory,
        ctx_enc: &ContextualTextEncoder,
        ws_model: &WorkspaceModel,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        self.synthesize_free_blocks_with_spec_and_slots(
            task_name,
            lang_id,
            goal,
            symbol_table,
            test_harness,
            max_tokens,
            None,
            memory,
            ctx_enc,
            ws_model,
        )
    }

    /// Variant of [`Self::synthesize_free_blocks_with_spec`] that residual-blends deliberated
    /// `JEPA-2` workspace slots (`P1-D` / `M116`) into `CodeVocoder` conditioning.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_free_blocks_with_spec_and_slots(
        &mut self,
        task_name: &str,
        lang_id: &str,
        goal: &str,
        symbol_table: &[String],
        test_harness: &str,
        max_tokens: usize,
        deliberated_slots: Option<&[Vec<f32>]>,
        memory: &AssociativeMemory,
        ctx_enc: &ContextualTextEncoder,
        ws_model: &WorkspaceModel,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        let spec = self
            .verifier
            .registry()
            .get(lang_id)
            .cloned()
            .ok_or_else(|| WorkspaceError::Store(format!("unknown language spec '{lang_id}'")))?;
        let lang = CodeLang::from_id_lossy(&spec.id);
        self.stats.syntheses_attempted = self.stats.syntheses_attempted.saturating_add(1);

        let dim = self.vocoder.slot_dim();
        let word_lookup = build_word_embedding_lookup(memory);
        let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
        let canon_goal = canonicalize_code_goal_for_lang(&spec.id, goal, symbol_table);
        let mut cur_slots = build_vocoder_slots_for_text(
            &canon_goal,
            None,
            ctx_enc,
            lookup_fn,
            ws_model,
            dim,
            &self.device,
        )?;
        if let Some(d_slots) = deliberated_slots {
            const DELIB_ALPHA: f32 = 0.15;
            for (dst, d_vec) in cur_slots.iter_mut().zip(d_slots.iter()) {
                if dst.len() == d_vec.len() && d_vec.iter().all(|v| v.is_finite()) {
                    for (a, &b) in dst.iter_mut().zip(d_vec.iter()) {
                        *a = (1.0 - DELIB_ALPHA) * *a + DELIB_ALPHA * b;
                    }
                    *dst = l2_normalize(dst);
                }
            }
        }
        let copy_keys = if symbol_table.is_empty() {
            Vec::new()
        } else {
            ctx_enc
                .encode_sentences_with_lookup(symbol_table, lookup_fn, &self.device)
                .map_err(|e| WorkspaceError::Store(e.to_string()))?
                .into_iter()
                .map(|v| l2_normalize(&v))
                .collect()
        };
        let cond = build_vocoder_cond_vec(
            VOCODER_LANG_CODE,
            VOCODER_INTENT_CODE,
            0.05,
            0.20,
            0.0,
            0.15,
            0.30,
            0.0,
            0.05,
        );

        let blk_sz = self.vocoder.block_size().max(1);
        let max_allowed_blocks = (self.vocoder.max_seq_len() / blk_sz).max(1);
        let target_blocks = max_tokens.div_ceil(blk_sz).clamp(1, max_allowed_blocks);
        let use_cfg = self.vocoder.block_size() < VOCODER_BLOCK_SIZE;
        let max_rounds = self.config.max_repair_rounds.max(1);
        let ast_blk = self.vocoder.block_size().max(VOCODER_BLOCK_SIZE);

        let mut total_ms = 0.0f32;
        let mut total_blocks = 0usize;
        let mut rounds_used = 0usize;
        let mut round1_passed = false;
        let mut final_code = String::new();
        let mut round1_code = String::new();
        let mut final_syntax = false;
        let mut final_passed = false;
        let mut final_copy_fidelity = 0.0f32;
        let mut final_copy_emitted = 0usize;
        let mut last_diag = String::new();
        let mut total_proposal_remask_rounds = 0usize;
        let mut total_proposal_remasked_tokens = 0usize;
        let mut final_proposal_valid = true;

        for round in 0..max_rounds {
            rounds_used = round + 1;
            let mut free_cfg = self.config.decode.clone();
            free_cfg.max_blocks = target_blocks;
            free_cfg.min_blocks = 1.min(target_blocks);
            free_cfg.denoise_steps = free_cfg.denoise_steps.max(8);
            free_cfg.remask_passes = free_cfg.remask_passes.max(2);
            free_cfg.remask_conf_threshold = 0.45;
            free_cfg.remask_allow_unemitted_copy = true;
            free_cfg.allow_copy_reuse = true;
            free_cfg.repetition_penalty = 1.0;
            free_cfg.cfg_scale = if use_cfg {
                if round == 0 { 0.75 } else { 0.50 }
            } else {
                0.0
            };
            free_cfg.temperature = if round == 0 {
                0.0
            } else {
                0.35 + 0.15 * ((round - 1) as f32)
            };
            free_cfg.sample_seed = 0x1150_0000_u64.wrapping_add((round as u64) * 997);

            let res = self
                .vocoder
                .generate_blocks(
                    &self.bpe,
                    &cur_slots,
                    &cond,
                    &copy_keys,
                    symbol_table,
                    &free_cfg,
                    &self.device,
                )
                .map_err(|e| WorkspaceError::Store(e.to_string()))?;
            total_ms += res.total_ms;
            total_blocks += res.blocks_generated.max(1);
            let mut candidate = trim_trailing_after_balanced_close(&spec.id, res.text.trim());
            let mut copy_cnt = res.copy_hits;

            // M86 localized proposal remasking pass on tree-sitter invalid spans.
            // Uses unconstrained vocab (`None`) + `ProposalValidator` (NEVER arithmetic-only
            // `ExprBody` masks) and accepts a repair ONLY if it is valid or strictly reduces
            // the number of `tree-sitter` error spans.
            let mut proposal_ok = true;
            if let Some(val) = self.proposal_validator.as_deref() {
                if let Ok(spans) = val.validate_proposal(&spec.id, &candidate) {
                    if !spans.is_empty() {
                        proposal_ok = false;
                        let orig_err_cnt = spans.len();
                        let byte_pos = spans[0].start_byte.min(candidate.len());
                        let span_line = candidate.as_bytes()[..byte_pos]
                            .iter()
                            .filter(|&&b| b == b'\n')
                            .count()
                            + 1;
                        let diag_hint = format!("line {span_line}: {}", spans[0].reason);
                        if let Ok(auto) = auto_mask_failing_line_with_spec(
                            &candidate,
                            &spec,
                            &diag_hint,
                            symbol_table,
                            &self.bpe,
                            ast_blk,
                            16,
                        ) {
                            let empty_allowed = vec![None; auto.template.allowed_per_pos.len()];
                            let mut repair_cfg = free_cfg.clone();
                            repair_cfg.cfg_scale = 0.0;
                            repair_cfg.temperature = 0.0;
                            repair_cfg.proposal_remask_rounds = 2;
                            if let Ok(rep) = self.vocoder.inpaint_block_with_proposal_remask(
                                &self.bpe,
                                &auto.template.prefix_ids,
                                &auto.template.template_block,
                                &auto.template.hole_mask,
                                &empty_allowed,
                                &[],
                                &[],
                                &cur_slots,
                                &cond,
                                &copy_keys,
                                symbol_table,
                                &repair_cfg,
                                &spec.id,
                                &auto.template.locked_head,
                                &auto.template.locked_tail,
                                Some(val),
                                &self.device,
                            ) {
                                total_ms += rep.total_ms;
                                total_proposal_remask_rounds += rep.proposal_remask_rounds_used;
                                total_proposal_remasked_tokens += rep.proposal_remasked_tokens;
                                let repaired = trim_trailing_after_balanced_close(
                                    &spec.id,
                                    materialize_full_code(&self.bpe, &auto.template, &rep.token_ids).trim(),
                                );
                                if !repaired.is_empty() {
                                    let new_err_cnt = val
                                        .validate_proposal(&spec.id, &repaired)
                                        .map(|s| s.len())
                                        .unwrap_or(usize::MAX);
                                    if rep.proposal_valid || new_err_cnt < orig_err_cnt {
                                        candidate = repaired;
                                        copy_cnt = copy_cnt.max(rep.copy_hits);
                                        proposal_ok = rep.proposal_valid || new_err_cnt == 0;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let mut ver = self.verifier.verify_with_spec(&spec, &candidate, test_harness);

            // If execution/compiler fails with a localized diagnostic, run one targeted line repair.
            if !ver.tests_passed && round + 1 < max_rounds {
                let diag = if !ver.stderr.trim().is_empty() {
                    ver.stderr.trim().to_string()
                } else {
                    ver.stdout.trim().to_string()
                };
                if !diag.is_empty() {
                    if let Ok(auto) = auto_mask_failing_line_with_spec(
                        &candidate,
                        &spec,
                        &diag,
                        symbol_table,
                        &self.bpe,
                        ast_blk,
                        16,
                    ) {
                        let empty_allowed = vec![None; auto.template.allowed_per_pos.len()];
                        let mut repair_cfg = free_cfg.clone();
                        repair_cfg.cfg_scale = 0.0;
                        repair_cfg.temperature = 0.0;
                        if let Ok(rep) = self.vocoder.inpaint_block_with_proposal_remask(
                            &self.bpe,
                            &auto.template.prefix_ids,
                            &auto.template.template_block,
                            &auto.template.hole_mask,
                            &empty_allowed,
                            &[],
                            &[],
                            &cur_slots,
                            &cond,
                            &copy_keys,
                            symbol_table,
                            &repair_cfg,
                            &spec.id,
                            &auto.template.locked_head,
                            &auto.template.locked_tail,
                            self.proposal_validator.as_deref(),
                            &self.device,
                        ) {
                            let repaired = trim_trailing_after_balanced_close(
                                &spec.id,
                                materialize_full_code(&self.bpe, &auto.template, &rep.token_ids).trim(),
                            );
                            let ver2 =
                                self.verifier.verify_with_spec(&spec, &repaired, test_harness);
                            total_ms += rep.total_ms;
                            total_proposal_remask_rounds += rep.proposal_remask_rounds_used;
                            total_proposal_remasked_tokens += rep.proposal_remasked_tokens;
                            if ver2.tests_passed || (!ver.syntax_valid && ver2.syntax_valid) {
                                candidate = repaired;
                                ver = ver2;
                                copy_cnt = copy_cnt.max(rep.copy_hits);
                                proposal_ok = ver.syntax_valid;
                            }
                        }
                    }
                }
            }

            let copy_fid = if symbol_table.is_empty() {
                1.0
            } else {
                let hits = symbol_table
                    .iter()
                    .filter(|sym| candidate.contains(sym.as_str()))
                    .count();
                hits as f32 / symbol_table.len() as f32
            };
            if round == 0 {
                round1_code = candidate.clone();
            }
            final_code = candidate;
            final_syntax = ver.syntax_valid;
            final_passed = ver.tests_passed;
            final_copy_fidelity = copy_fid;
            final_copy_emitted = copy_cnt;
            final_proposal_valid = proposal_ok && ver.syntax_valid;
            last_diag = if ver.stderr.trim().is_empty() {
                ver.stdout.trim().to_string()
            } else {
                ver.stderr.trim().to_string()
            };
            if ver.tests_passed {
                if round == 0 {
                    round1_passed = true;
                }
                self.stats.syntheses_passed = self.stats.syntheses_passed.saturating_add(1);
                break;
            }

            if ver.syntax_valid && ver.toolchain_unavailable {
                // Host lacks this language's toolchain binary (parse/oracle fallback):
                // keep the syntax-valid Round-1 proposal instead of banning it and forcing garbage retries.
                break;
            }
            self.stats.total_repair_rounds = self.stats.total_repair_rounds.saturating_add(1);
        }

        let outcome = CodeSynthesisOutcome {
            task_name: task_name.to_string(),
            lang,
            synthesized_hole: final_code.clone(),
            round1_hole: round1_code,
            final_code,
            syntax_valid: final_syntax,
            compiled_and_passed: final_passed,
            round1_passed,
            exact_symbol_copy_fidelity: final_copy_fidelity,
            hole_copy_tokens_emitted: final_copy_emitted,
            locked_surrounding_preserved: true,
            repair_rounds: rounds_used,
            localized_line: None,
            mean_block_ms: total_ms / (total_blocks.max(1) as f32),
            jepa_surprise_delta: 0.0,
            last_diagnostic: last_diag,
            proposal_remask_rounds_used: total_proposal_remask_rounds,
            proposal_remasked_tokens: total_proposal_remasked_tokens,
            proposal_valid: final_proposal_valid,
        };
        self.last_outcome = Some(outcome.clone());
        Ok(outcome)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_compiled_template(
        &mut self,
        task_name: &str,
        lang: CodeLang,
        goal: &str,
        tmpl: &CompiledAstTemplate,
        symbol_table: &[String],
        test_harness: &str,
        localized_line: Option<usize>,
        initial_diag: Option<&str>,
        memory: &AssociativeMemory,
        ctx_enc: &ContextualTextEncoder,
        ws_model: &WorkspaceModel,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        self.stats.syntheses_attempted = self.stats.syntheses_attempted.saturating_add(1);
        let dim = self.vocoder.slot_dim();
        let word_lookup = build_word_embedding_lookup(memory);
        let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);

        // Unified lossless `16 × 512d` conditioning slots over α-canonicalized goal
        // (100% parity with `code_vocoder_train.rs`; Plane-3 owns exact symbol bindings!).
        let canon_goal = canonicalize_code_goal_for_lang(&tmpl.lang_id, goal, symbol_table);
        let cur_slots = build_vocoder_slots_for_text(
            &canon_goal,
            None,
            ctx_enc,
            lookup_fn,
            ws_model,
            dim,
            &self.device,
        )?;
        let copy_keys = if symbol_table.is_empty() {
            Vec::new()
        } else {
            ctx_enc
                .encode_sentences_with_lookup(symbol_table, lookup_fn, &self.device)
                .map_err(|e| WorkspaceError::Store(e.to_string()))?
                .into_iter()
                .map(|v| l2_normalize(&v))
                .collect()
        };

        let ws_slots = ws_model.num_slots();
        let mut cur_slots_t = Tensor::<3>::zeros([1, ws_slots, dim], &self.device);
        let mut surprise_delta = 0.0f32;
        let cond = build_vocoder_cond_vec(
            VOCODER_LANG_CODE,
            VOCODER_INTENT_CODE,
            0.05,
            0.20,
            0.0,
            0.15,
            0.30,
            0.0,
            0.05,
        );

        // If repairing raw broken code, record initial real compiler diagnostic surprise in Core v3.
        if let Some(diag) = initial_diag {
            let diag_brief: String = diag.chars().take(180).collect();
            if let Ok(diag_vecs) =
                ctx_enc.encode_sentences_with_lookup(&[diag_brief], lookup_fn, &self.device)
            {
                let d_unit = l2_normalize(&diag_vecs[0]);
                let d_ent = Tensor::<3>::from_data(
                    TensorData::new(d_unit.clone(), [1, 1, dim]),
                    &self.device,
                );
                let d_mask = Tensor::<2>::ones([1, 1], &self.device);
                let d_mem = Tensor::<2>::from_data(TensorData::new(d_unit, [1, dim]), &self.device);
                let err_out = ws_model.forward_step_batched_entities_with_think_steps(
                    cur_slots_t,
                    d_ent,
                    Some(d_mask),
                    d_mem,
                    None,
                    None,
                    None,
                    1,
                    0,
                );
                surprise_delta = err_out
                    .epistemic_dispersion
                    .try_into_scalar::<f32>()
                    .unwrap_or(0.20);
                cur_slots_t = err_out.next_slots;
            }
        }

        let max_rounds = self.config.max_repair_rounds.max(1);
        let mut banned_tuples: Vec<Vec<u16>> = Vec::new();
        let mut banned_focus: Vec<Option<usize>> = Vec::new();
        let mut total_ms = 0.0f32;
        let mut rounds_used = 0usize;
        let mut round1_passed = false;
        let mut final_code = String::new();
        let mut final_hole_text = String::new();
        let mut round1_hole_text = String::new();
        let mut final_syntax = false;
        let mut final_passed = false;
        let mut final_locked_ok = true;
        let mut final_copy_fidelity = 0.0f32;
        let mut final_copy_emitted = 0usize;
        let mut last_diag = String::new();
        let mut total_proposal_remask_rounds = 0usize;
        let mut total_proposal_remasked_tokens = 0usize;
        let mut final_proposal_valid = true;
        let empty_allowed: Vec<Option<Vec<u16>>> = if self.config.disable_position_masks {
            vec![None; tmpl.allowed_per_pos.len()]
        } else {
            Vec::new()
        };
        let allowed_slice: &[Option<Vec<u16>>] = if self.config.disable_position_masks {
            &empty_allowed
        } else {
            &tmpl.allowed_per_pos
        };

        for round in 0..max_rounds {
            rounds_used = round + 1;
            let res = self
                .vocoder
                .inpaint_block_with_proposal_remask(
                    &self.bpe,
                    &tmpl.prefix_ids,
                    &tmpl.template_block,
                    &tmpl.hole_mask,
                    allowed_slice,
                    &banned_tuples,
                    &banned_focus,
                    &cur_slots,
                    &cond,
                    &copy_keys,
                    symbol_table,
                    &self.config.decode,
                    &tmpl.lang_id,
                    &tmpl.locked_head,
                    &tmpl.locked_tail,
                    self.proposal_validator.as_deref(),
                    &self.device,
                )
                .map_err(|e| WorkspaceError::Store(e.to_string()))?;
            total_ms += res.mean_block_ms;
            total_proposal_remask_rounds += res.proposal_remask_rounds_used;
            total_proposal_remasked_tokens += res.proposal_remasked_tokens;
            final_proposal_valid = res.proposal_valid;

            // Verify 100% byte-for-byte preservation of locked surrounding template tokens.
            let mut locked_ok = true;
            for (pos, &is_h) in tmpl.hole_mask.iter().enumerate() {
                if !is_h && pos < res.token_ids.len() && res.token_ids[pos] != tmpl.template_block[pos]
                {
                    locked_ok = false;
                    break;
                }
            }
            final_locked_ok = locked_ok;

            let (copy_fid, copy_cnt, hole_txt) =
                compute_hole_symbol_fidelity(&self.bpe, tmpl, &res.token_ids, symbol_table);
            final_copy_fidelity = copy_fid;
            final_copy_emitted = copy_cnt;
            final_hole_text = hole_txt;
            if round == 0 {
                round1_hole_text = final_hole_text.clone();
            }

            let code = materialize_full_code(&self.bpe, tmpl, &res.token_ids);
            let ver = self.verifier.verify_lang_id(&tmpl.lang_id, &code, test_harness);
            final_code = code;
            final_syntax = ver.syntax_valid;
            final_passed = ver.tests_passed;
            last_diag = if ver.stderr.trim().is_empty() {
                ver.stdout.trim().to_string()
            } else {
                ver.stderr.trim().to_string()
            };

            if ver.tests_passed {
                if round == 0 {
                    round1_passed = true;
                }
                self.stats.syntheses_passed = self.stats.syntheses_passed.saturating_add(1);
                break;
            }

            if ver.syntax_valid && ver.toolchain_unavailable {
                // Host lacks this language's toolchain binary (parse/oracle fallback):
                // keep the syntax-valid Round-1 proposal instead of banning it and forcing garbage retries.
                break;
            }

            // Record failed hole assignment & route compiler diagnostic surprise back into JEPA-2.
            let failed_tuple: Vec<u16> = tmpl
                .hole_positions
                .iter()
                .map(|&p| res.token_ids.get(p).copied().unwrap_or(0))
                .collect();
            if !banned_tuples.contains(&failed_tuple) {
                banned_tuples.push(failed_tuple);
                banned_focus.push(res.weakest_hole_idx);
            }
            self.stats.total_repair_rounds = self.stats.total_repair_rounds.saturating_add(1);

            let diag_brief = if last_diag.is_empty() {
                format!("Test assertion failed for {goal}")
            } else {
                last_diag.chars().take(180).collect()
            };
            if let Ok(diag_vecs) =
                ctx_enc.encode_sentences_with_lookup(&[diag_brief], lookup_fn, &self.device)
            {
                let d_unit = l2_normalize(&diag_vecs[0]);
                let d_ent = Tensor::<3>::from_data(
                    TensorData::new(d_unit.clone(), [1, 1, dim]),
                    &self.device,
                );
                let d_mask = Tensor::<2>::ones([1, 1], &self.device);
                let d_mem = Tensor::<2>::from_data(TensorData::new(d_unit, [1, dim]), &self.device);
                let err_out = ws_model.forward_step_batched_entities_with_think_steps(
                    cur_slots_t.clone(),
                    d_ent,
                    Some(d_mask),
                    d_mem,
                    None,
                    None,
                    None,
                    2,
                    0,
                );
                let disp = err_out
                    .epistemic_dispersion
                    .try_into_scalar::<f32>()
                    .unwrap_or(0.25);
                surprise_delta = disp;
                cur_slots_t = err_out.next_slots;
            }
        }

        let outcome = CodeSynthesisOutcome {
            task_name: task_name.to_string(),
            lang,
            final_code,
            synthesized_hole: final_hole_text,
            round1_hole: round1_hole_text,
            syntax_valid: final_syntax,
            compiled_and_passed: final_passed,
            round1_passed,
            exact_symbol_copy_fidelity: final_copy_fidelity,
            hole_copy_tokens_emitted: final_copy_emitted,
            locked_surrounding_preserved: final_locked_ok,
            repair_rounds: rounds_used,
            localized_line,
            mean_block_ms: total_ms / (rounds_used.max(1) as f32),
            jepa_surprise_delta: surprise_delta,
            last_diagnostic: last_diag,
            proposal_remask_rounds_used: total_proposal_remask_rounds,
            proposal_remasked_tokens: total_proposal_remasked_tokens,
            proposal_valid: final_proposal_valid,
        };
        self.last_outcome = Some(outcome.clone());
        Ok(outcome)
    }
}

/// Conservatively trims trailing unbalanced garbage appended after the last balanced top-level
/// closing `}` on brace languages (`M115`). Never truncates valid multi-function helper+caller code.
fn trim_trailing_after_balanced_close(lang_id: &str, code: &str) -> String {
    if lang_id == "python" {
        let mut kept: Vec<&str> = Vec::new();
        let mut saw_def = false;
        let mut saw_body = false;
        for line in code.lines() {
            let trimmed = line.trim();
            let is_indented = line.starts_with(' ') || line.starts_with('\t');
            if trimmed.starts_with("def ") && !is_indented {
                saw_def = true;
                saw_body = false;
                kept.push(line);
            } else if saw_def && (is_indented || trimmed.is_empty()) {
                if !trimmed.is_empty() {
                    saw_body = true;
                }
                kept.push(line);
            } else if saw_def && saw_body && !is_indented {
                // Drop unindented trailing junk emitted after a completed Python function body.
                break;
            } else {
                kept.push(line);
            }
        }
        return kept.join("\n").trim_end().to_string();
    }
    if !matches!(lang_id, "rust" | "go" | "typescript" | "javascript" | "css") {
        return code.to_string();
    }
    let bytes = code.as_bytes();
    let mut depth = 0isize;
    let mut started = false;
    let mut in_str: Option<u8> = None;
    let mut last_top_close: Option<usize> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_str {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q {
                in_str = None;
            }
        } else {
            if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            match b {
                b'"' | b'\'' | b'`' => in_str = Some(b),
                b'{' => {
                    depth += 1;
                    started = true;
                }
                b'}' if started && depth > 0 => {
                    depth -= 1;
                    if depth == 0 {
                        last_top_close = Some(i);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    if let Some(end_idx) = last_top_close {
        let tail = code[end_idx + 1..].trim();
        if !tail.is_empty() && depth != 0 {
            return code[..=end_idx].trim_end().to_string();
        }
    }
    code.to_string()
}

impl RoutedDecoder for CodeVocoderPipeline {
    fn decoder_id(&self) -> &DecoderId {
        &self.config.decoder_id
    }

    fn channel_kind(&self) -> DecoderChannelKind {
        DecoderChannelKind::CodeSynth
    }

    fn on_routed(&mut self, packet: &RoutedOutputPacket, engine: &CognitiveEngine) {
        if is_idle_or_sleep(&packet.thought) {
            self.stats.silent_skips = self.stats.silent_skips.saturating_add(1);
            return;
        }
        let Some(task) = self.pending_task.take() else {
            return;
        };

        let dim = self.vocoder.slot_dim();
        let Ok(tmpl) = compile_ast_template(
            &self.bpe,
            task.lang,
            &task.template_src,
            &task.symbol_table,
            self.vocoder.block_size().max(VOCODER_BLOCK_SIZE),
        ) else {
            return;
        };

        self.stats.syntheses_attempted = self.stats.syntheses_attempted.saturating_add(1);

        // Gather live workspace & active concept slots from `RoutedOutputPacket` + `AssociativeMemory`.
        let mut slots: Vec<Vec<f32>> = Vec::with_capacity(VOCODER_MAX_SLOTS);
        if packet.workspace_summary.len() == dim && l2_norm(&packet.workspace_summary) > 1e-6 {
            slots.push(l2_normalize(&packet.workspace_summary));
        }
        if packet.context_state.len() == dim && l2_norm(&packet.context_state) > 1e-6 {
            slots.push(l2_normalize(&packet.context_state));
        }
        for (cid, _, _) in &packet.active_concepts {
            if slots.len() >= VOCODER_MAX_SLOTS {
                break;
            }
            if let Some(emb) = engine.memory().concept_embedding(*cid) {
                if emb.len() == dim && l2_norm(emb) > 1e-6 {
                    slots.push(l2_normalize(emb));
                }
            }
        }
        if slots.is_empty() {
            slots.push(vec![0.0f32; dim]);
        }

        // Plane-3 symbol keys from `AssociativeMemory` lexical bindings (with deterministic unit fallback).
        let mut copy_keys: Vec<Vec<f32>> = Vec::with_capacity(task.symbol_table.len());
        for (idx, sym) in task.symbol_table.iter().enumerate() {
            let mem_vec = engine
                .memory()
                .lookup_lexeme(&packet.thought.preferred_lang, &sym.to_ascii_lowercase())
                .and_then(|hits| hits.first())
                .and_then(|(cid, _)| engine.memory().concept_embedding(*cid))
                .filter(|emb| emb.len() == dim && l2_norm(emb) > 1e-6)
                .map(l2_normalize);
            if let Some(v) = mem_vec {
                copy_keys.push(v);
            } else {
                let mut fb = vec![0.0f32; dim];
                fb[idx % dim] = 1.0;
                copy_keys.push(fb);
            }
        }

        let cond = build_vocoder_cond_vec(
            VOCODER_LANG_CODE,
            VOCODER_INTENT_CODE,
            packet.thought.telemetry.affect.valence,
            0.20,
            packet.thought.telemetry.affect.pain,
            packet.thought.telemetry.affect.joy,
            packet.thought.telemetry.prediction_surprise,
            0.0,
            packet.thought.telemetry.epistemic_dispersion,
        );

        let max_rounds = self.config.max_repair_rounds.max(1);
        let mut banned_tuples: Vec<Vec<u16>> = Vec::new();
        let mut banned_focus: Vec<Option<usize>> = Vec::new();
        let mut total_ms = 0.0f32;
        let mut rounds_used = 0usize;
        let mut round1_passed = false;
        let mut final_code = String::new();
        let mut final_hole_text = String::new();
        let mut round1_hole_text = String::new();
        let mut final_syntax = false;
        let mut final_passed = false;
        let mut final_locked_ok = true;
        let mut final_copy_fid = 0.0f32;
        let mut final_copy_cnt = 0usize;
        let mut last_diag = String::new();

        for round in 0..max_rounds {
            rounds_used = round + 1;
            let Ok(res) = self.vocoder.inpaint_block_with_grammar_mask_guided(
                &self.bpe,
                &tmpl.prefix_ids,
                &tmpl.template_block,
                &tmpl.hole_mask,
                &tmpl.allowed_per_pos,
                &banned_tuples,
                &banned_focus,
                &slots,
                &cond,
                &copy_keys,
                &task.symbol_table,
                &self.config.decode,
                &self.device,
            ) else {
                break;
            };
            total_ms += res.mean_block_ms;
            final_locked_ok = tmpl.hole_mask.iter().enumerate().all(|(pos, &is_h)| {
                is_h
                    || res.token_ids.get(pos).copied().unwrap_or(0) == tmpl.template_block[pos]
            });
            let (fid, cnt, htxt) =
                compute_hole_symbol_fidelity(&self.bpe, &tmpl, &res.token_ids, &task.symbol_table);
            final_copy_fid = fid;
            final_copy_cnt = cnt;
            final_hole_text = htxt;
            if round == 0 {
                round1_hole_text = final_hole_text.clone();
            }
            let code = materialize_full_code(&self.bpe, &tmpl, &res.token_ids);
            let ver = self.verifier.verify(task.lang, &code, &task.test_harness);
            final_code = code;
            final_syntax = ver.syntax_valid;
            final_passed = ver.tests_passed;
            last_diag = if ver.stderr.trim().is_empty() {
                ver.stdout.trim().to_string()
            } else {
                ver.stderr.trim().to_string()
            };
            if ver.tests_passed {
                if round == 0 {
                    round1_passed = true;
                }
                self.stats.syntheses_passed = self.stats.syntheses_passed.saturating_add(1);
                break;
            }

            if ver.syntax_valid && ver.toolchain_unavailable {
                // Host lacks this language's toolchain binary (parse/oracle fallback):
                // keep the syntax-valid Round-1 proposal instead of banning it and forcing garbage retries.
                break;
            }
            let failed_tuple: Vec<u16> = tmpl
                .hole_positions
                .iter()
                .map(|&p| res.token_ids.get(p).copied().unwrap_or(0))
                .collect();
            if !banned_tuples.contains(&failed_tuple) {
                banned_tuples.push(failed_tuple);
                banned_focus.push(res.weakest_hole_idx);
            }
            self.stats.total_repair_rounds = self.stats.total_repair_rounds.saturating_add(1);
        }

        self.last_outcome = Some(CodeSynthesisOutcome {
            task_name: task.task_name,
            lang: task.lang,
            final_code,
            synthesized_hole: final_hole_text,
            round1_hole: round1_hole_text,
            syntax_valid: final_syntax,
            compiled_and_passed: final_passed,
            round1_passed,
            exact_symbol_copy_fidelity: final_copy_fid,
            hole_copy_tokens_emitted: final_copy_cnt,
            locked_surrounding_preserved: final_locked_ok,
            repair_rounds: rounds_used,
            localized_line: None,
            mean_block_ms: total_ms / (rounds_used.max(1) as f32),
            jepa_surprise_delta: packet.thought.telemetry.epistemic_dispersion,
            last_diagnostic: last_diag,
            proposal_remask_rounds_used: 0,
            proposal_remasked_tokens: 0,
            proposal_valid: final_syntax,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{EpochTelemetry, LanguageTag, PolicyActionKind, RuntimeMemoryStats};

    #[test]
    fn sandboxed_code_verifier_executes_real_rustc_and_python3_tests() {
        let ver = SandboxedCodeVerifier::new();

        let ok_rs = ver.verify(
            CodeLang::Rust,
            "pub fn add_two(a: i32, b: i32) -> i32 { a + b }",
            "#[test] fn t() { assert_eq!(add_two(3, 4), 7); }",
        );
        assert!(ok_rs.syntax_valid && ok_rs.compiled && ok_rs.tests_passed);

        let bad_rs = ver.verify(
            CodeLang::Rust,
            "pub fn add_two(a: i32, b: i32) -> bool { a + b }",
            "#[test] fn t() { assert_eq!(add_two(3, 4), 7); }",
        );
        assert!(!bad_rs.compiled && !bad_rs.tests_passed);
        assert!(!bad_rs.stderr.is_empty());

        let ok_py = ver.verify(
            CodeLang::Python,
            "def mul_two(a: int, b: int) -> int:\n    return a * b",
            "assert mul_two(3, 5) == 15",
        );
        assert!(ok_py.syntax_valid && ok_py.compiled && ok_py.tests_passed);

        let bad_py = ver.verify(
            CodeLang::Python,
            "def mul_two(a: int, b: int) -> int:\n    return a - b",
            "assert mul_two(3, 5) == 15",
        );
        assert!(bad_py.compiled && !bad_py.tests_passed);
    }

    #[test]
    fn code_vocoder_pipeline_enforces_idle_silence_and_executes_routed_task() {
        let dev = Device::flex();
        let cfg = TextVocoderConfig::tiny_for_test();
        let voc = TextVocoder::new(&cfg, &dev);
        let bpe = ByteBpeTokenizer::byte_only();
        let mut pipe =
            CodeVocoderPipeline::new(CodeVocoderPipelineConfig::default(), voc, bpe, dev.clone());

        let mem = neuroaxis_memory::AssociativeMemory::new(64);
        let ws_cfg = crate::model::WorkspaceConfig::compact(64);
        let ws = WorkspaceModel::new(&ws_cfg, &dev);
        let engine = CognitiveEngine::new(ws, mem, ws_cfg, dev);

        let mk_pkt = |is_idle: bool, is_sleep: bool| {
            let mut actions = Vec::new();
            if is_sleep {
                actions.push(CognitiveAction::ConsolidateSleep {
                    replayed_episodes: 4,
                    synapses_strengthened: 0,
                    synapses_pruned: 0,
                    mean_degree: 0.0,
                });
            }
            RoutedOutputPacket {
                epoch: 1,
                decoder_id: DecoderChannelKind::CodeSynth.default_decoder_id(),
                channel: DecoderChannelKind::CodeSynth,
                gate_prob: 0.8,
                workspace_summary: vec![0.1; 64],
                context_state: vec![0.1; 64],
                active_concepts: Vec::new(),
                recalled_associations: Vec::new(),
                thought: ThoughtState {
                    epoch: 1,
                    elapsed_ms: 10,
                    step_latency_ms: 1.0,
                    preferred_lang: LanguageTag::en(),
                    is_idle,
                    idle_streak: if is_idle { 3 } else { 0 },
                    sleep_cycles: 0,
                    telemetry: EpochTelemetry {
                        epoch: 1,
                        input_summary: "code".to_string(),
                        active_concepts: Vec::new(),
                        recalled_associations: Vec::new(),
                        workspace_energy: 0.1,
                        slot_energies: Vec::new(),
                        prediction_surprise: 0.0,
                        active_specialists: Vec::new(),
                        active_dynamic_specialists: Vec::new(),
                        policy_probs: [
                            (PolicyActionKind::InternalRuminate, 0.7),
                            (PolicyActionKind::FocusAssociation, 0.1),
                            (PolicyActionKind::StoreEpisode, 0.1),
                            (PolicyActionKind::EmitConceptualResponse, 0.1),
                        ],
                        free_energy: 0.1,
                        epistemic_dispersion: 0.05,
                        elapsed_dt_secs: 0.1,
                        subjective_time_density: 1.0,
                        timestamp_unix_secs: 0,
                        router_gates: Vec::new(),
                        is_inner_voice: false,
                        is_imagination: false,
                        affect: neuroaxis_core::AffectSnapshot::default(),
                        thought_ir: None,
                        actions,
                    },
                    context_state: vec![0.1; 64],
                    memory_stats: RuntimeMemoryStats::default(),
                },
            }
        };

        pipe.queue_routed_task(PendingCodeTask {
            task_name: "routed_add".to_string(),
            lang: CodeLang::Python,
            goal: "Python sum of a and b".to_string(),
            template_src: "def add_r(a: int, b: int) -> int:\n    return a /*HOLE:binop*/ b"
                .to_string(),
            symbol_table: vec!["a".to_string(), "b".to_string()],
            test_harness: "assert add_r(2, 3) == 5".to_string(),
        });

        // Idle & Sleep must stay 100% silent and NOT consume the queued task.
        pipe.on_routed(&mk_pkt(true, false), &engine);
        pipe.on_routed(&mk_pkt(false, true), &engine);
        assert_eq!(pipe.stats().silent_skips, 2);
        assert_eq!(pipe.stats().syntheses_attempted, 0);
        assert!(pipe.last_outcome().is_none());

        // Active routed packet executes the queued task and records an outcome.
        pipe.on_routed(&mk_pkt(false, false), &engine);
        assert_eq!(pipe.stats().syntheses_attempted, 1);
        let out = pipe.last_outcome().expect("routed outcome recorded");
        assert_eq!(out.task_name, "routed_add");
        assert!(out.locked_surrounding_preserved);
    }

    #[test]
    fn m70_typescript_json_spec_roundtrip_verify_and_locate_failing_line_via_node() {
        let json_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../config/code_langs.json");
        let ver = SandboxedCodeVerifier::new_from_json_file(&json_path)
            .expect("load config/code_langs.json");
        let ts_spec = ver
            .registry()
            .get("typescript")
            .expect("typescript spec")
            .clone();

        // 1. Passing TypeScript with native type annotations via Node 26 type-stripping.
        let ok_ts = "function add(a: number, b: number): number {\n  return a + b;\n}";
        let harness = "if (add(2, 3) !== 5) { throw new Error('mismatch'); }";
        let ok_res = ver.verify_lang_id("ts", ok_ts, harness);
        assert!(
            ok_res.syntax_valid && ok_res.compiled && ok_res.tests_passed,
            "expected passing TS verification, got stderr: {}",
            ok_res.stderr
        );

        // 2. Failing TypeScript syntax error -> locate exact failing line & auto-mask via JSON spec.
        let bad_syntax = "function add(a: number, b: number): number {\n  return a + ;\n}\n";
        let syn_res = ver.verify_with_spec(&ts_spec, bad_syntax, "");
        assert!(!syn_res.compiled && !syn_res.tests_passed);
        assert!(!syn_res.stderr.is_empty());

        let (s, e) = neuroaxis_grounding::locate_failing_line_span_with_spec(
            bad_syntax,
            &ts_spec,
            &syn_res.stderr,
        )
        .expect("locate TS syntax failing line");
        assert_eq!(&bad_syntax[s..e], "  return a + ;\n");

        let bpe = ByteBpeTokenizer::train_from_texts(&[ok_ts.to_string()], 384);
        let syms = vec!["a".to_string(), "b".to_string()];
        let auto = neuroaxis_grounding::auto_mask_failing_line_with_spec(
            bad_syntax,
            &ts_spec,
            &syn_res.stderr,
            &syms,
            &bpe,
            32,
            8,
        )
        .expect("auto-mask TS failing line");
        assert_eq!(auto.failing_line, 2);
        assert!(auto.masked_source.contains("return /*HOLE:expr_body:8*/"));

        // 3. Failing TypeScript runtime assertion -> stderr points to failing line.
        let bad_runtime = "function add(a: number, b: number): number {\n  return a - b;\n}\n";
        let rt_res = ver.verify_with_spec(&ts_spec, bad_runtime, harness);
        assert!(rt_res.compiled && !rt_res.tests_passed);
        assert!(
            neuroaxis_grounding::extract_diag_line(
                &ts_spec.diag_regex_file_line_col,
                &rt_res.stderr,
                ts_spec.diag_scan_reverse
            )
            .is_some(),
            "expected TS runtime stderr to match diag_regex_file_line_col: {}",
            rt_res.stderr
        );
    }

    #[test]
    fn m70_unlisted_toolchain_and_shells_rejected_by_allowlist() {
        // Bootstrap verifier only allowlists rustc and python3.
        let bootstrap_ver = SandboxedCodeVerifier::new();
        assert_eq!(bootstrap_ver.allowlist(), &["rustc", "python3"]);

        // An unlisted toolchain (e.g. `node` or `evil_tool`) must be rejected by the allowlist.
        let mut unlisted = CodeLangRegistry::python_bootstrap_spec();
        unlisted.id = "custom_tool".to_string();
        unlisted.file_ext = ".txt".to_string();
        unlisted.required_structure_tokens.clear();
        unlisted.run_cmd = Some(neuroaxis_grounding::ToolchainSpec {
            program: "evil_unlisted_tool".to_string(),
            args: vec!["{src}".to_string()],
        });
        let res = bootstrap_ver.verify_with_spec(&unlisted, "hello", "");
        assert!(!res.compiled && !res.tests_passed);
        assert!(
            res.stderr.contains("not in allowlist"),
            "expected allowlist rejection, got: {}",
            res.stderr
        );

        // Even if a JSON spec attempts to register a shell (`sh` / `bash`), `new_from_specs`
        // refuses to add shells to the allowlist and rejects execution.
        let mut shell_spec = unlisted.clone();
        shell_spec.id = "shell_attempt".to_string();
        shell_spec.run_cmd = Some(neuroaxis_grounding::ToolchainSpec {
            program: "sh".to_string(),
            args: vec!["{src}".to_string()],
        });
        let shell_ver = SandboxedCodeVerifier::new_from_specs(&[shell_spec.clone()]);
        assert!(
            shell_ver.allowlist().is_empty(),
            "shells must never enter allowlist: {:?}",
            shell_ver.allowlist()
        );
        let shell_res = shell_ver.verify_with_spec(&shell_spec, "echo pwned", "");
        assert!(!shell_res.compiled && !shell_res.tests_passed);
        assert!(shell_res.stderr.contains("not in allowlist"));
    }

    #[test]
    fn m70_javascript_and_parse_only_html_css_from_json_registry() {
        let json_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../config/code_langs.json");
        let ver = SandboxedCodeVerifier::new_from_json_file(&json_path)
            .expect("load config/code_langs.json");

        // JavaScript via node.
        let js_ok = ver.verify_lang_id(
            "js",
            "function mul(a, b) {\n  return a * b;\n}",
            "if (mul(4, 5) !== 20) { throw new Error('bad'); }",
        );
        assert!(
            js_ok.syntax_valid && js_ok.compiled && js_ok.tests_passed,
            "JS failed: {}",
            js_ok.stderr
        );

        // HTML & CSS parse/validate-only (no subprocess execution).
        let html_ok = ver.verify_lang_id("html", "<section><h1>Title</h1></section>", "");
        assert!(html_ok.syntax_valid && html_ok.compiled && html_ok.tests_passed);
        let html_bad = ver.verify_lang_id("html", "<section <h1</section>", "");
        assert!(!html_bad.syntax_valid && !html_bad.tests_passed);

        let css_ok = ver.verify_lang_id("css", "body { margin: 0; color: #111; }", "");
        assert!(css_ok.syntax_valid && css_ok.compiled && css_ok.tests_passed);
        let css_bad = ver.verify_lang_id("css", "body { margin: 0;", "");
        assert!(!css_bad.syntax_valid && !css_bad.tests_passed);
    }

    #[test]
    fn m115_b8_model_supports_both_free_multi_block_and_32_tok_ast_canvas_inpaint() {
        let dev = Device::default().without_autodiff();
        let bpe = ByteBpeTokenizer::train_from_texts(
            &["pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n".repeat(40)],
            512,
        );
        let mut cfg = TextVocoderConfig::tiny_for_test();
        cfg.vocab_size = bpe.vocab_size();
        cfg.slot_dim = 16;
        cfg.block_size = 8;
        cfg.max_seq_len = 96;
        let vocoder = TextVocoder::new(&cfg, &dev);

        let slots = vec![vec![0.1f32; 16]; 4];
        let cond = build_vocoder_cond_vec(VOCODER_LANG_CODE, VOCODER_INTENT_CODE, 0.0, 0.2, 0.0, 0.0, 0.1, 0.0, 0.0);

        // 1. Free multi-block B=8 generation.
        let free_cfg = VocoderDecodeConfig {
            max_blocks: 4,
            denoise_steps: 2,
            remask_passes: 1,
            cfg_scale: 1.5,
            ..Default::default()
        };
        let free_res = vocoder
            .generate_blocks(&bpe, &slots, &cond, &[], &[], &free_cfg, &dev)
            .expect("free B=8 generation");
        assert!(free_res.all_finite);
        assert!(free_res.blocks_generated >= 1);

        // 2. 32-token canonical AST canvas inpainting on the SAME B=8 model.
        let template_block = vec![neuroaxis_grounding::BPE_MASK_ID; 32];
        let mut hole_mask = vec![false; 32];
        hole_mask[14..30].fill(true);
        let allowed = vec![None; 32];
        let inp_res = vocoder
            .inpaint_block_with_proposal_remask(
                &bpe,
                &[],
                &template_block,
                &hole_mask,
                &allowed,
                &[],
                &[],
                &slots,
                &cond,
                &[],
                &[],
                &VocoderDecodeConfig {
                    denoise_steps: 2,
                    ..Default::default()
                },
                "rust",
                "",
                "",
                None,
                &dev,
            )
            .expect("32-tok canvas inpaint on B=8 model");
        assert!(inp_res.all_finite);
        assert!(inp_res.token_ids.len() <= 32);
    }

    #[test]
    fn m115_missing_toolchain_sets_unavailable_without_banning() {
        let spec = CodeLangSpec {
            id: "fakego".to_string(),
            aliases: vec![],
            file_ext: ".go".to_string(),
            line_comment: "//".to_string(),
            block_delims: ("{".to_string(), "}".to_string()),
            hole_marker_style: "/*HOLE:{kind}*/".to_string(),
            compile_cmd: None,
            run_cmd: Some(neuroaxis_grounding::ToolchainSpec {
                program: "definitely_nonexistent_neuroaxis_toolchain_bin".to_string(),
                args: vec!["{src}".to_string()],
            }),
            parse_only: false,
            diag_regex_file_line_col: String::new(),
            diag_scan_reverse: false,
            test_harness_template: String::new(),
            syntax_error_markers: vec![],
            expr_keywords: vec![],
            type_names: vec![],
            bool_ops: vec![],
            expr_atoms: vec![],
            fn_header_prefixes: vec![],
            return_prefix: None,
            required_structure_tokens: vec!["func ".to_string(), "{".to_string(), "}".to_string()],
            return_type_mismatch_code: None,
        };
        let verifier = SandboxedCodeVerifier::new_from_specs(&[spec]);
        let res = verifier.verify_lang_id(
            "fakego",
            "package main\nfunc add(a int, b int) int {\n    return a + b\n}\n",
            "",
        );
        assert!(res.syntax_valid);
        assert!(!res.tests_passed);
        assert!(res.toolchain_unavailable);
    }

    #[test]
    fn p1a_python_trim_drops_trailing_top_level_junk_and_keeps_helpers() {
        let dirty = "\
def helper(n):
    return n * 2

def main_fn(x, y):
    return helper(x) + y
print(junk)
more_garbage";
        let trimmed = trim_trailing_after_balanced_close("python", dirty);
        assert!(trimmed.contains("def helper(n):"));
        assert!(trimmed.contains("def main_fn(x, y):"));
        assert!(trimmed.contains("return helper(x) + y"));
        assert!(!trimmed.contains("print(junk)"));
        assert!(!trimmed.contains("more_garbage"));
    }
}
