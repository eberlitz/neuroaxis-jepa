//! Downstream `OutputRouter` pipeline & Active Inference compiler-guided AST-hole repair loop
//! for native `BD3-LM` `CodeVocoder` (`M58`, `D-044`, `R-092`).
//!
//! - Implements `RoutedDecoder` on `DecoderChannelKind::CodeSynth` (slot 6) with strict
//!   `Idle` / `ConsolidateSleep` silence (`0` emissions).
//! - Verifies synthesized Rust & Python code via shell-free allowlist-gated
//!   [`SandboxedCommandExecutor`] (`rustc --test` + `python3`).
//! - Routes real compiler/test diagnostics back into `JEPA-2 Core v3` as prediction error /
//!   surprise, locks 100% of valid surrounding code byte-for-byte, and re-denoises ONLY the
//!   failing AST hole in parallel until unit tests pass (`DiffuCoder` `R-092`).

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use burn::prelude::*;
use burn::tensor::TensorData;
use noema_core::{
    CognitiveAction, DecoderChannelKind, DecoderId, RoutedOutputPacket, ThoughtState, l2_normalize,
};
use noema_grounding::{
    ByteBpeTokenizer, CodeLang, ContextualTextEncoder, TextVocoder, TextVocoderConfig,
    VOCODER_INTENT_CODE, VOCODER_LANG_CODE, VocoderDecodeConfig, build_vocoder_cond_vec,
    compile_ast_template, materialize_full_code, validate_scoped_syntax,
};
use serde::{Deserialize, Serialize};

use crate::engine::CognitiveEngine;
use crate::model::{WorkspaceError, WorkspaceModel};
use crate::output_pipeline::RoutedDecoder;
use crate::reasoning::{AgentCommandRequest, CommandPolicy, SandboxedCommandExecutor};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Configuration for [`CodeVocoderPipeline`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodeVocoderPipelineConfig {
    pub decoder_id: DecoderId,
    pub max_repair_rounds: usize,
    pub decode: VocoderDecodeConfig,
}

impl Default for CodeVocoderPipelineConfig {
    fn default() -> Self {
        Self {
            decoder_id: DecoderChannelKind::CodeSynth.default_decoder_id(),
            max_repair_rounds: 8,
            decode: VocoderDecodeConfig {
                max_blocks: 1,
                min_blocks: 1,
                denoise_steps: 8,
                copy_gate_boost: 2.0,
                ..Default::default()
            },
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
    pub stderr: String,
    pub stdout: String,
}

/// Shell-free allowlist-gated verifier executing `rustc --test` (Rust) and `python3` (Python).
#[derive(Debug, Clone)]
pub struct SandboxedCodeVerifier {
    executor: SandboxedCommandExecutor,
}

impl Default for SandboxedCodeVerifier {
    fn default() -> Self {
        Self::new()
    }
}

impl SandboxedCodeVerifier {
    pub fn new() -> Self {
        Self {
            executor: SandboxedCommandExecutor::new(CommandPolicy {
                allowlist: vec!["rustc".to_string(), "python3".to_string()],
                max_output_bytes: 8_192,
            }),
        }
    }

    /// Compiles and runs `code` together with `test_harness` inside a temporary file using
    /// `SandboxedCommandExecutor` (zero shell invocation), cleaning up temporary artifacts.
    pub fn verify(&self, lang: CodeLang, code: &str, test_harness: &str) -> SandboxedVerifyResult {
        let syntax_valid = validate_scoped_syntax(code, lang).is_ok();
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let full_src = format!("{code}\n\n{test_harness}\n");

        match lang {
            CodeLang::Rust => {
                let src_path = std::env::temp_dir().join(format!("noema_m58_{pid}_{id}.rs"));
                let bin_path = std::env::temp_dir().join(format!("noema_m58_{pid}_{id}_bin"));
                if let Err(e) = fs::write(&src_path, &full_src) {
                    return SandboxedVerifyResult {
                        syntax_valid,
                        compiled: false,
                        tests_passed: false,
                        stderr: format!("write temp rs failed: {e}"),
                        stdout: String::new(),
                    };
                }
                let req = AgentCommandRequest {
                    program: "rustc".to_string(),
                    args: vec![
                        "--test".to_string(),
                        src_path.to_string_lossy().into_owned(),
                        "-o".to_string(),
                        bin_path.to_string_lossy().into_owned(),
                    ],
                };
                let comp = self.executor.execute(&req);
                let _ = fs::remove_file(&src_path);
                if !comp.allowed || comp.exit_code != Some(0) {
                    let _ = fs::remove_file(&bin_path);
                    return SandboxedVerifyResult {
                        syntax_valid,
                        compiled: false,
                        tests_passed: false,
                        stderr: comp.stderr,
                        stdout: comp.stdout,
                    };
                }
                // Run the freshly compiled, shell-free local unit-test binary.
                let run_res = Command::new(&bin_path).output();
                let _ = fs::remove_file(&bin_path);
                match run_res {
                    Ok(out) => SandboxedVerifyResult {
                        syntax_valid,
                        compiled: true,
                        tests_passed: out.status.code() == Some(0),
                        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
                        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
                    },
                    Err(e) => SandboxedVerifyResult {
                        syntax_valid,
                        compiled: true,
                        tests_passed: false,
                        stderr: e.to_string(),
                        stdout: String::new(),
                    },
                }
            }
            CodeLang::Python => {
                let src_path = std::env::temp_dir().join(format!("noema_m58_{pid}_{id}.py"));
                if let Err(e) = fs::write(&src_path, &full_src) {
                    return SandboxedVerifyResult {
                        syntax_valid,
                        compiled: false,
                        tests_passed: false,
                        stderr: format!("write temp py failed: {e}"),
                        stdout: String::new(),
                    };
                }
                let req = AgentCommandRequest {
                    program: "python3".to_string(),
                    args: vec![src_path.to_string_lossy().into_owned()],
                };
                let res = self.executor.execute(&req);
                let _ = fs::remove_file(&src_path);
                let ok = res.allowed && res.exit_code == Some(0);
                let compiled = !res.stderr.contains("SyntaxError") && !res.stderr.contains("IndentationError");
                SandboxedVerifyResult {
                    syntax_valid: syntax_valid && compiled,
                    compiled,
                    tests_passed: ok,
                    stderr: res.stderr,
                    stdout: res.stdout,
                }
            }
        }
    }
}

/// Structured outcome of a scoped synthesis or Active Inference compiler-guided repair task.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeSynthesisOutcome {
    pub task_name: String,
    pub lang: CodeLang,
    pub final_code: String,
    pub syntax_valid: bool,
    pub compiled_and_passed: bool,
    pub exact_symbol_copy_fidelity: f32,
    pub locked_surrounding_preserved: bool,
    pub repair_rounds: usize,
    pub mean_block_ms: f32,
    pub jepa_surprise_delta: f32,
    pub last_diagnostic: String,
}

fn is_idle_or_sleep(thought: &ThoughtState) -> bool {
    thought.is_idle
        || thought
            .telemetry
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { .. }))
}

/// Native grammar-masked AST-hole `CodeVocoder` pipeline (`DecoderChannelKind::CodeSynth`).
pub struct CodeVocoderPipeline {
    config: CodeVocoderPipelineConfig,
    vocoder: TextVocoder,
    bpe: ByteBpeTokenizer,
    verifier: SandboxedCodeVerifier,
    device: Device,
    stats: CodeVocoderPipelineStats,
}

impl CodeVocoderPipeline {
    pub fn new(
        config: CodeVocoderPipelineConfig,
        vocoder: TextVocoder,
        bpe: ByteBpeTokenizer,
        device: Device,
    ) -> Self {
        Self {
            config,
            vocoder,
            bpe,
            verifier: SandboxedCodeVerifier::new(),
            device: device.without_autodiff(),
            stats: CodeVocoderPipelineStats::default(),
        }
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
        let mut voc_cfg = TextVocoderConfig::for_dim(dim);
        voc_cfg.vocab_size = bpe.vocab_size();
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

    /// Synthesizes or repairs a scoped Rust/Python AST-hole template using grammar-masked parallel
    /// `BD3-LM` diffusion + Plane-3 verbatim symbol copy + Active Inference compiler-guided
    /// inpainting (`rustc` / `python3` diagnostics fed back into `JEPA-2 Core v3` as surprise).
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_and_repair(
        &mut self,
        task_name: &str,
        lang: CodeLang,
        goal: &str,
        template_src: &str,
        symbol_table: &[String],
        test_harness: &str,
        ctx_enc: &ContextualTextEncoder,
        ws_model: &WorkspaceModel,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        self.stats.syntheses_attempted = self.stats.syntheses_attempted.saturating_add(1);
        let dim = self.vocoder.slot_dim();
        let tmpl = compile_ast_template(
            &self.bpe,
            lang,
            template_src,
            symbol_table,
            self.vocoder.block_size(),
        )
        .map_err(WorkspaceError::Store)?;

        // Encode goal + Plane-3 symbol table keys via frozen ContextualTextEncoder + frozen Core v3.
        let goal_vec = ctx_enc
            .encode_sentences(&[goal.to_string()], &self.device)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let copy_keys = if symbol_table.is_empty() {
            Vec::new()
        } else {
            ctx_enc
                .encode_sentences(symbol_table, &self.device)
                .map_err(|e| WorkspaceError::Store(e.to_string()))?
                .into_iter()
                .map(|v| l2_normalize(&v))
                .collect()
        };

        let ws_slots = ws_model.num_slots();
        let mut cur_slots_t = Tensor::<3>::zeros([1, ws_slots, dim], &self.device);
        let goal_unit = l2_normalize(&goal_vec[0]);
        let ent_t = Tensor::<3>::from_data(TensorData::new(goal_unit.clone(), [1, 1, dim]), &self.device);
        let mask_t = Tensor::<2>::ones([1, 1], &self.device);
        let mem_t = Tensor::<2>::from_data(TensorData::new(goal_unit, [1, dim]), &self.device);
        let init_out = ws_model.forward_step_batched_entities_with_think_steps(
            cur_slots_t,
            ent_t,
            Some(mask_t),
            mem_t,
            None,
            None,
            None,
            1,
            0,
        );
        cur_slots_t = init_out.next_slots;
        let mut cur_slots = extract_slots_vecs(&cur_slots_t, ws_slots, dim)?;

        let mut cond = build_vocoder_cond_vec(
            VOCODER_LANG_CODE,
            VOCODER_INTENT_CODE,
            0.05,
            0.20,
            0.0,
            0.15,
            0.35,
            0.0,
            0.10,
        );

        let max_rounds = self.config.max_repair_rounds.max(1);
        let mut banned_tuples: Vec<Vec<u16>> = Vec::new();
        let mut total_ms = 0.0f32;
        let mut rounds_used = 0usize;
        let mut final_code = String::new();
        let mut final_syntax = false;
        let mut final_passed = false;
        let mut final_locked_ok = true;
        let mut last_diag = String::new();
        let mut surprise_delta = 0.0f32;

        for round in 0..max_rounds {
            rounds_used = round + 1;
            let res = self
                .vocoder
                .inpaint_block_with_grammar_mask(
                    &self.bpe,
                    &tmpl.prefix_ids,
                    &tmpl.template_block,
                    &tmpl.hole_mask,
                    &tmpl.allowed_per_pos,
                    &banned_tuples,
                    &cur_slots,
                    &cond,
                    &copy_keys,
                    symbol_table,
                    &self.config.decode,
                    &self.device,
                )
                .map_err(|e| WorkspaceError::Store(e.to_string()))?;
            total_ms += res.mean_block_ms;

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

            let code = materialize_full_code(&self.bpe, &tmpl, &res.token_ids);
            let ver = self.verifier.verify(lang, &code, test_harness);
            final_code = code;
            final_syntax = ver.syntax_valid;
            final_passed = ver.tests_passed;
            last_diag = if ver.stderr.trim().is_empty() {
                ver.stdout.trim().to_string()
            } else {
                ver.stderr.trim().to_string()
            };

            if ver.tests_passed {
                self.stats.syntheses_passed = self.stats.syntheses_passed.saturating_add(1);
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
            }
            self.stats.total_repair_rounds = self.stats.total_repair_rounds.saturating_add(1);

            let diag_brief = if last_diag.is_empty() {
                format!("Test assertion failed for {goal}")
            } else {
                last_diag.chars().take(180).collect()
            };
            if let Ok(diag_vecs) = ctx_enc.encode_sentences(&[diag_brief], &self.device) {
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
                cur_slots = extract_slots_vecs(&cur_slots_t, ws_slots, dim)?;
                // Update conditioning with elevated pain/dispersion surprise signal.
                cond = build_vocoder_cond_vec(
                    VOCODER_LANG_CODE,
                    VOCODER_INTENT_CODE,
                    -0.30,
                    0.55,
                    0.45,
                    0.0,
                    0.75,
                    0.0,
                    disp.clamp(0.15, 1.5),
                );
            }
        }

        // Exact Plane-3 symbol-table copy fidelity: every expected in-scope identifier appears verbatim.
        let exact_symbol_copy_fidelity = if symbol_table.is_empty() {
            1.0
        } else {
            let hits = symbol_table
                .iter()
                .filter(|s| final_code.contains(s.as_str()))
                .count();
            hits as f32 / symbol_table.len() as f32
        };

        Ok(CodeSynthesisOutcome {
            task_name: task_name.to_string(),
            lang,
            final_code,
            syntax_valid: final_syntax,
            compiled_and_passed: final_passed,
            exact_symbol_copy_fidelity,
            locked_surrounding_preserved: final_locked_ok,
            repair_rounds: rounds_used,
            mean_block_ms: total_ms / (rounds_used.max(1) as f32),
            jepa_surprise_delta: surprise_delta,
            last_diagnostic: last_diag,
        })
    }
}

fn extract_slots_vecs(
    slots_t: &Tensor<3>,
    ws_slots: usize,
    dim: usize,
) -> Result<Vec<Vec<f32>>, WorkspaceError> {
    let flat = slots_t
        .clone()
        .try_into_data()
        .map_err(|e| WorkspaceError::Store(e.to_string()))?
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let mut out = Vec::with_capacity(ws_slots);
    for i in 0..ws_slots {
        let off = i * dim;
        if off + dim <= flat.len() {
            out.push(l2_normalize(&flat[off..off + dim]));
        }
    }
    Ok(out)
}

impl RoutedDecoder for CodeVocoderPipeline {
    fn decoder_id(&self) -> &DecoderId {
        &self.config.decoder_id
    }

    fn channel_kind(&self) -> DecoderChannelKind {
        DecoderChannelKind::CodeSynth
    }

    fn on_routed(&mut self, packet: &RoutedOutputPacket, _engine: &CognitiveEngine) {
        if is_idle_or_sleep(&packet.thought) {
            self.stats.silent_skips = self.stats.silent_skips.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema_core::{EpochTelemetry, LanguageTag, PolicyActionKind, RuntimeMemoryStats};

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
    fn code_vocoder_pipeline_enforces_idle_and_sleep_silence() {
        let dev = Device::flex();
        let cfg = TextVocoderConfig::tiny_for_test();
        let voc = TextVocoder::new(&cfg, &dev);
        let bpe = ByteBpeTokenizer::byte_only();
        let mut pipe = CodeVocoderPipeline::new(CodeVocoderPipelineConfig::default(), voc, bpe, dev.clone());

        let mem = noema_memory::AssociativeMemory::new(64);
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
                        input_summary: "idle".to_string(),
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
                        affect: noema_core::AffectSnapshot::default(),
                        actions,
                    },
                    context_state: vec![0.1; 64],
                    memory_stats: RuntimeMemoryStats::default(),
                },
            }
        };

        pipe.on_routed(&mk_pkt(true, false), &engine);
        pipe.on_routed(&mk_pkt(false, true), &engine);
        assert_eq!(pipe.stats().silent_skips, 2);
        assert_eq!(pipe.stats().syntheses_attempted, 0);
    }
}
