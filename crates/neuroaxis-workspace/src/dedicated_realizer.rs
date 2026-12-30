//! `M126-4` (`D-155`): Dedicated Serial `ThoughtIR -> Text` Neural Realizer (`DedicatedNeuralRealizer`).
//!
//! Hot-swaps cleanly behind [`ThoughtIrRealizer`] (`ThoughtRealizerBackend::DedicatedNeuralRealizer`,
//! `TalkerSource::NativeVocoder`, Invariant 5) with:
//! - Zero cognitive core changes and zero memory writes (`&ThoughtIR` immutable input only)
//! - **Hybrid deployment:** GPU `Burn` (`F16`/`BF16`, `~290 MiB`) or CPU `Q8_0` (`~160 MiB`, `0` VRAM)
//! - **Deterministic LoRA language-pack hot-binding:** selects `realizer_lora_<lang>.bpk` by
//!   `:lang` / `:code-lang` with zero router uncertainty and zero mutation of Tier-1 trunk weights
//! - **`k = 0 / 1` faithfulness retry:** greedy `temp = 0.0` pass followed by at most one seeded
//!   retry (`temp = 0.35`, mild non-verbatim repetition penalty) if `verify_realization_faithfulness`
//!   or degeneracy/lexicon checks flag the `k = 0` candidate.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::{FloatDType, Int, TensorData};
use neuroaxis_core::{ThoughtIR, stable_hash};
use neuroaxis_grounding::{
    Q8KvCache, Q8LoraPack, REALIZER_EOS_ID, REALIZER_OUT_ID, REALIZER_PAD_ID, RealizerBpeTokenizer,
    RealizerKvCache, RealizerLoraMeta, RealizerLoraPack, RealizerRopeCache, ThoughtRealizerConfig,
    ThoughtRealizerMeta, ThoughtRealizerPrefixLM, ThoughtRealizerQ8Cpu,
};

use crate::inner_voice::{LeveltSelfMonitor, SurfaceLexicon};
use crate::model::WorkspaceError;
use crate::thought_realizer::{
    FaithfulnessReport, RealizedUtterance, ThoughtIrRealizer, ThoughtRealizerBackend,
    verify_realization_faithfulness,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DedicatedRealizerDeviceMode {
    /// Run on Burn `wgpu` / GPU backend (`~260-290 MiB` VRAM).
    BurnGpu,
    /// Run on Burn CPU `flex` backend (`FP32` reference).
    BurnCpuFlex,
    /// Run on pure-Rust block-quantized `Q8_0` CPU fallback (`0` VRAM, `~140-170 MiB` RAM).
    CpuQ8,
}

/// Resolves default `M138` `DedicatedNeuralRealizer` artifact paths under `data_root`.
///
/// Priority order:
/// 1. `<data_root>/checkpoints/thought_realizer_136m_m138.bpk`
/// 2. `<data_root>/checkpoints_m138_realizer/thought_realizer_136m_m138.bpk`
///
/// Returns `(ckpt_path, bpe_path, optional_lora_dir)`.
pub fn default_realizer_paths(data_root: &Path) -> Option<(PathBuf, PathBuf, Option<PathBuf>)> {
    let ckpt_candidates = [
        data_root.join("checkpoints/thought_realizer_136m_m138.bpk"),
        data_root.join("checkpoints_m138_realizer/thought_realizer_136m_m138.bpk"),
    ];
    let ckpt_path = ckpt_candidates.into_iter().find(|p| p.is_file())?;
    let ckpt_dir = ckpt_path.parent().unwrap_or_else(|| Path::new("."));
    let bpe_path = default_realizer_bpe_for_ckpt(data_root, &ckpt_path);
    let lora_candidates = [
        ckpt_dir.join("loras"),
        data_root.join("checkpoints/loras"),
        data_root.join("checkpoints_m138_realizer/loras"),
    ];
    let lora_dir = lora_candidates.into_iter().find(|p| p.is_dir());
    Some((ckpt_path, bpe_path, lora_dir))
}

/// Resolves the `thought_realizer_bpe.json` path matching a given checkpoint path.
pub fn default_realizer_bpe_for_ckpt(data_root: &Path, ckpt_path: &Path) -> PathBuf {
    let side = ckpt_path.with_file_name("thought_realizer_bpe.json");
    if side.is_file() {
        return side;
    }
    let promoted = data_root.join("checkpoints/thought_realizer_bpe.json");
    if promoted.is_file() {
        return promoted;
    }
    let m138 = data_root.join("checkpoints_m138_realizer/thought_realizer_bpe.json");
    if m138.is_file() {
        return m138;
    }
    promoted
}

/// Thread-safe handle allowing one loaded `DedicatedNeuralRealizer` (`CpuQ8`, `0.0 MiB` VRAM)
/// to be shared between `ThoughtIrRoutedDecoder` (prose) and `CodeRealizerPipeline` (code).
#[derive(Clone)]
pub struct SharedDedicatedRealizer(pub Arc<std::sync::Mutex<DedicatedNeuralRealizer>>);

impl ThoughtIrRealizer for SharedDedicatedRealizer {
    fn name(&self) -> &str {
        "dedicated_neural_realizer_m138"
    }

    fn backend_kind(&self) -> ThoughtRealizerBackend {
        ThoughtRealizerBackend::DedicatedNeuralRealizer
    }

    fn realize(&self, ir: &ThoughtIR) -> Result<RealizedUtterance, WorkspaceError> {
        let guard = self
            .0
            .lock()
            .map_err(|_| WorkspaceError::Store("realizer mutex poisoned".to_string()))?;
        guard.realize(ir)
    }

    fn realize_speak_intent(
        &self,
        intent: &neuroaxis_core::SpeakIntent,
    ) -> Result<RealizedUtterance, WorkspaceError> {
        let guard = self
            .0
            .lock()
            .map_err(|_| WorkspaceError::Store("realizer mutex poisoned".to_string()))?;
        guard.realize_speak_intent(intent)
    }
}

impl SharedDedicatedRealizer {
    pub fn drain_ftpo_failures(&self) -> Vec<crate::thought_realizer::FtpoFailureExample> {
        self.0
            .lock()
            .map(|g| g.drain_ftpo_failures())
            .unwrap_or_default()
    }

    pub fn mouth_monitor_stats(&self) -> crate::thought_realizer::MouthMonitorStats {
        self.0
            .lock()
            .map(|g| g.mouth_monitor_stats())
            .unwrap_or_default()
    }

    pub fn reset_mouth_monitor_stats(&self) {
        if let Ok(g) = self.0.lock() {
            g.reset_mouth_monitor_stats();
        }
    }
}

#[derive(Debug, Clone)]
pub struct DedicatedRealizerConfig {
    pub ckpt_path: PathBuf,
    pub bpe_path: PathBuf,
    pub lora_dir: Option<PathBuf>,
    pub surface_lexicon_path: Option<PathBuf>,
    pub device_mode: DedicatedRealizerDeviceMode,
    pub max_new_tokens: usize,
    pub prose_temp: f32,
    pub prose_top_p: f32,
    pub prose_rep_penalty: f32,
    pub deterministic: bool,
    pub retry_temp: f32,
    pub retry_rep_penalty: f32,
}

impl Default for DedicatedRealizerConfig {
    fn default() -> Self {
        let (ckpt_path, bpe_path, lora_dir) =
            default_realizer_paths(Path::new("data")).unwrap_or_else(|| {
                let base = PathBuf::from("data/checkpoints");
                (
                    base.join("thought_realizer_136m_m138.bpk"),
                    base.join("thought_realizer_bpe.json"),
                    None,
                )
            });
        let lex = PathBuf::from("data/checkpoints/surface_lexicon.tsv");
        Self {
            ckpt_path,
            bpe_path,
            lora_dir,
            surface_lexicon_path: lex.is_file().then_some(lex),
            device_mode: DedicatedRealizerDeviceMode::CpuQ8,
            max_new_tokens: 160,
            prose_temp: 0.25,
            prose_top_p: 0.88,
            prose_rep_penalty: 1.06,
            deterministic: false,
            retry_temp: 0.25,
            retry_rep_penalty: 1.08,
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum LoadedRealizerEngine {
    Burn {
        model: ThoughtRealizerPrefixLM,
        device: Device,
        rope_cache: RealizerRopeCache,
        greedy_ctrl_mask: Tensor<3>,
        loras: HashMap<String, Arc<RealizerLoraPack>>,
        model_size_mib: f32,
    },
    Q8 {
        model: ThoughtRealizerQ8Cpu,
        loras: HashMap<String, Arc<Q8LoraPack>>,
        model_size_mib: f32,
    },
}

fn build_greedy_ctrl_mask(vocab_size: usize, device: &Device) -> Tensor<3> {
    let mut mask = vec![0.0f32; vocab_size];
    for (id, v) in mask.iter_mut().enumerate().take(16) {
        if id as u16 != REALIZER_EOS_ID {
            *v = -1.0e4;
        }
    }
    Tensor::<3>::from_data(TensorData::new(mask, [1, 1, vocab_size]), device).cast(FloatDType::F32)
}

/// Pure-Rust `M126` Option 1 serial neural realizer implementing [`ThoughtIrRealizer`].
pub struct DedicatedNeuralRealizer {
    engine: LoadedRealizerEngine,
    bpe: RealizerBpeTokenizer,
    surface_lexicon: Option<SurfaceLexicon>,
    model_config: ThoughtRealizerConfig,
    max_new_tokens: usize,
    prose_temp: f32,
    prose_top_p: f32,
    prose_rep_penalty: f32,
    deterministic: bool,
    retry_temp: f32,
    retry_rep_penalty: f32,
    model_id: String,
    lora_dir: Option<PathBuf>,
    recent_prose_openers: std::sync::Mutex<HashMap<String, std::collections::VecDeque<Vec<u16>>>>,
    ftpo_failures: std::sync::Mutex<std::collections::VecDeque<crate::thought_realizer::FtpoFailureExample>>,
    monitor_stats: std::sync::Mutex<crate::thought_realizer::MouthMonitorStats>,
}

impl DedicatedNeuralRealizer {
    /// Loads a trained `ThoughtRealizerPrefixLM` checkpoint (`.bpk` + `.meta.json`) and its
    /// matching `RealizerBpeTokenizer` JSON, optionally pre-loading deterministic `:lang` LoRA packs.
    pub fn load(cfg: &DedicatedRealizerConfig) -> Result<Self, WorkspaceError> {
        let meta = ThoughtRealizerMeta::load_for_ckpt(&cfg.ckpt_path)
            .map_err(|e| WorkspaceError::Store(format!("load realizer meta: {e}")))?;
        let bpe = RealizerBpeTokenizer::load_json(&cfg.bpe_path)
            .map_err(|e| WorkspaceError::Store(format!("load realizer bpe: {e}")))?;
        let surface_lexicon = cfg
            .surface_lexicon_path
            .as_deref()
            .and_then(|p| SurfaceLexicon::load_tsv(p).ok());

        let (device, bytes_per_param) = match cfg.device_mode {
            DedicatedRealizerDeviceMode::BurnGpu => {
                let mut d = Device::default();
                let bpp = if (d.supports_dtype(FloatDType::BF16) && d.configure(FloatDType::BF16).is_ok())
                    || (d.supports_dtype(FloatDType::F16) && d.configure(FloatDType::F16).is_ok())
                {
                    2.0f32
                } else {
                    4.0f32
                };
                (d, bpp)
            }
            DedicatedRealizerDeviceMode::BurnCpuFlex | DedicatedRealizerDeviceMode::CpuQ8 => {
                (Device::flex(), 4.0f32)
            }
        };

        let model = ThoughtRealizerPrefixLM::new(&meta.config, &device)
            .load_checkpoint(&cfg.ckpt_path)
            .map_err(|e| WorkspaceError::Store(format!("load realizer ckpt: {e}")))?;

        let mut burn_loras: HashMap<String, Arc<RealizerLoraPack>> = HashMap::new();
        if let Some(lora_dir) = &cfg.lora_dir {
            if lora_dir.is_dir() {
                if let Ok(entries) = std::fs::read_dir(lora_dir) {
                    for entry in entries.flatten() {
                        let path = entry.path();
                        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                            continue;
                        };
                        if let Some(tag) = name
                            .strip_prefix("realizer_lora_")
                            .and_then(|s| s.strip_suffix(".bpk"))
                        {
                            let Ok(lmeta) = RealizerLoraMeta::load_for_ckpt(&path) else {
                                continue;
                            };
                            let Ok(pack) = RealizerLoraPack::new(&lmeta.config, &device)
                                .load_checkpoint(&path)
                            else {
                                continue;
                            };
                            burn_loras.insert(tag.to_ascii_lowercase(), Arc::new(pack));
                        }
                    }
                }
            }
        }

        let engine = match cfg.device_mode {
            DedicatedRealizerDeviceMode::BurnGpu | DedicatedRealizerDeviceMode::BurnCpuFlex => {
                let active_dtype: FloatDType = model.token_embed.weight.val().dtype().into();
                let rope_cache = model.build_rope_cache(active_dtype, &device);
                let greedy_ctrl_mask = build_greedy_ctrl_mask(meta.config.vocab_size, &device);
                let size_mib = (meta.param_count as f32 * bytes_per_param) / (1024.0 * 1024.0)
                    + 9.0; // KV cache headroom @ seq=512
                LoadedRealizerEngine::Burn {
                    model,
                    device,
                    rope_cache,
                    greedy_ctrl_mask,
                    loras: burn_loras,
                    model_size_mib: size_mib,
                }
            }
            DedicatedRealizerDeviceMode::CpuQ8 => {
                let q8 = ThoughtRealizerQ8Cpu::from_burn_model(&model)
                    .map_err(|e| WorkspaceError::Store(format!("quantize Q8_0: {e}")))?;
                let mut q8_loras = HashMap::new();
                for (tag, bp) in &burn_loras {
                    if let Ok(qp) = Q8LoraPack::from_burn(bp) {
                        q8_loras.insert(tag.clone(), Arc::new(qp));
                    }
                }
                let size_mib = q8.resident_mib();
                LoadedRealizerEngine::Q8 {
                    model: q8,
                    loras: q8_loras,
                    model_size_mib: size_mib,
                }
            }
        };

        Ok(Self {
            engine,
            bpe,
            surface_lexicon,
            model_config: meta.config,
            max_new_tokens: cfg.max_new_tokens.max(8),
            prose_temp: cfg.prose_temp,
            prose_top_p: cfg.prose_top_p,
            prose_rep_penalty: cfg.prose_rep_penalty,
            deterministic: cfg.deterministic,
            retry_temp: cfg.retry_temp,
            retry_rep_penalty: cfg.retry_rep_penalty,
            model_id: format!("thought_realizer_{}", meta.profile),
            lora_dir: cfg.lora_dir.clone(),
            recent_prose_openers: std::sync::Mutex::new(HashMap::new()),
            ftpo_failures: std::sync::Mutex::new(std::collections::VecDeque::new()),
            monitor_stats: std::sync::Mutex::new(Default::default()),
        })
    }

    /// Constructs directly from an already-loaded `ThoughtRealizerPrefixLM` (useful for unit tests
    /// and in-memory parity checks without disk I/O).
    pub fn from_burn_model(
        model: ThoughtRealizerPrefixLM,
        bpe: RealizerBpeTokenizer,
        cpu_q8: bool,
        surface_lexicon: Option<SurfaceLexicon>,
    ) -> Result<Self, WorkspaceError> {
        let model_config = model.config();
        let param_count = model.num_params();
        let device = model.token_embed.weight.val().device();
        let engine = if cpu_q8 {
            let q8 = ThoughtRealizerQ8Cpu::from_burn_model(&model)
                .map_err(|e| WorkspaceError::Store(format!("quantize Q8_0: {e}")))?;
            let mib = q8.resident_mib();
            LoadedRealizerEngine::Q8 {
                model: q8,
                loras: HashMap::new(),
                model_size_mib: mib,
            }
        } else {
            let active_dtype: FloatDType = model.token_embed.weight.val().dtype().into();
            let rope_cache = model.build_rope_cache(active_dtype, &device);
            let greedy_ctrl_mask = build_greedy_ctrl_mask(model_config.vocab_size, &device);
            let mib = (param_count as f32 * 4.0) / (1024.0 * 1024.0);
            LoadedRealizerEngine::Burn {
                model,
                device,
                rope_cache,
                greedy_ctrl_mask,
                loras: HashMap::new(),
                model_size_mib: mib,
            }
        };
        Ok(Self {
            engine,
            bpe,
            surface_lexicon,
            model_config,
            max_new_tokens: 160,
            prose_temp: 0.25,
            prose_top_p: 0.88,
            prose_rep_penalty: 1.06,
            deterministic: false,
            retry_temp: 0.25,
            retry_rep_penalty: 1.08,
            model_id: "thought_realizer_inmem".to_string(),
            lora_dir: None,
            recent_prose_openers: std::sync::Mutex::new(HashMap::new()),
            ftpo_failures: std::sync::Mutex::new(std::collections::VecDeque::new()),
            monitor_stats: std::sync::Mutex::new(Default::default()),
        })
    }

    pub fn lora_dir(&self) -> Option<&Path> {
        self.lora_dir.as_deref()
    }

    pub fn has_lora(&self, lang_tag: &str) -> bool {
        let key = lang_tag.trim().to_ascii_lowercase();
        match &self.engine {
            LoadedRealizerEngine::Burn { loras, .. } => loras.contains_key(&key),
            LoadedRealizerEngine::Q8 { loras, .. } => loras.contains_key(&key),
        }
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn drain_ftpo_failures(&self) -> Vec<crate::thought_realizer::FtpoFailureExample> {
        self.ftpo_failures
            .lock()
            .map(|mut q| q.drain(..).collect())
            .unwrap_or_default()
    }

    pub fn mouth_monitor_stats(&self) -> crate::thought_realizer::MouthMonitorStats {
        self.monitor_stats
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    pub fn reset_mouth_monitor_stats(&self) {
        if let Ok(mut s) = self.monitor_stats.lock() {
            *s = Default::default();
        }
    }

    fn record_ftpo_failure(&self, ex: crate::thought_realizer::FtpoFailureExample) {
        const MAX_FTPO_FAILURES: usize = 256;
        if let Ok(mut q) = self.ftpo_failures.lock() {
            q.push_back(ex);
            while q.len() > MAX_FTPO_FAILURES {
                q.pop_front();
            }
        }
    }

    pub fn model_size_mib(&self) -> f32 {
        match &self.engine {
            LoadedRealizerEngine::Burn { model_size_mib, .. } => *model_size_mib,
            LoadedRealizerEngine::Q8 { model_size_mib, .. } => *model_size_mib,
        }
    }

    /// Attaches a deterministic `:lang` LoRA pack without mutating Tier-1 trunk weights.
    pub fn attach_lora(&mut self, lang_tag: &str, pack: RealizerLoraPack) -> Result<(), WorkspaceError> {
        let key = lang_tag.trim().to_ascii_lowercase();
        match &mut self.engine {
            LoadedRealizerEngine::Burn { loras, .. } => {
                loras.insert(key, Arc::new(pack));
            }
            LoadedRealizerEngine::Q8 { loras, .. } => {
                let qp = Q8LoraPack::from_burn(&pack)
                    .map_err(|e| WorkspaceError::Store(format!("Q8 lora convert: {e}")))?;
                loras.insert(key, Arc::new(qp));
            }
        }
        Ok(())
    }

    /// Detaches a `:lang` LoRA pack, restoring exact Tier-1 trunk logits.
    pub fn detach_lora(&mut self, lang_tag: &str) -> bool {
        let key = lang_tag.trim().to_ascii_lowercase();
        match &mut self.engine {
            LoadedRealizerEngine::Burn { loras, .. } => loras.remove(&key).is_some(),
            LoadedRealizerEngine::Q8 { loras, .. } => loras.remove(&key).is_some(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_once(
        &self,
        prefix_ids: &[u16],
        lang_tag: &str,
        temperature: f32,
        top_p: f32,
        rep_penalty: f32,
        seed: u64,
        protected_tok_ids: &HashSet<u16>,
        banned_tok_ids: &HashSet<u16>,
        prev_opener_toks: &HashSet<u16>,
        opener_start_step: usize,
        copy_targets: &[VerbatimCopyTarget],
        first_tok_bias: f32,
        max_tokens_override: Option<usize>,
        prefilled_burn: Option<&mut Option<RealizerKvCache>>,
        prefilled_q8: Option<&mut Option<Q8KvCache>>,
    ) -> Result<(String, Vec<u16>), WorkspaceError> {
        const SOFT_SENTENCE_EXTEND: usize = 12;
        let max_ctx = self.model_config.max_seq_len;
        if prefix_ids.len() + 2 >= max_ctx {
            return Err(WorkspaceError::Store(format!(
                "prefix length {} exceeds max_seq_len {}",
                prefix_ids.len(),
                max_ctx
            )));
        }
        let max_possible = max_ctx - prefix_ids.len() - 1;
        let budget = max_tokens_override
            .unwrap_or(self.max_new_tokens)
            .min(max_possible);
        let soft_budget = if max_tokens_override.is_some() {
            (budget + SOFT_SENTENCE_EXTEND).min(max_possible)
        } else {
            budget
        };
        let lang_key = lang_tag.trim().to_ascii_lowercase();
        let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut generated: Vec<u16> = Vec::with_capacity(soft_budget);

        match &self.engine {
            LoadedRealizerEngine::Burn {
                model,
                device,
                rope_cache,
                greedy_ctrl_mask,
                loras,
                ..
            } => {
                let lora_ref = loras.get(&lang_key).map(Arc::as_ref);
                let mut cache = if let Some(slot) = prefilled_burn {
                    if let Some(cached) = slot.as_ref() {
                        cached.clone()
                    } else {
                        let p_i32: Vec<i32> = prefix_ids.iter().map(|&t| t as i32).collect();
                        let p_t = Tensor::<2, Int>::from_data(
                            TensorData::new(p_i32, [1, prefix_ids.len()]),
                            device,
                        );
                        let c = model.prefill_prefix_cached(p_t, rope_cache, lora_ref);
                        *slot = Some(c.clone());
                        c
                    }
                } else {
                    let p_i32: Vec<i32> = prefix_ids.iter().map(|&t| t as i32).collect();
                    let p_t = Tensor::<2, Int>::from_data(
                        TensorData::new(p_i32, [1, prefix_ids.len()]),
                        device,
                    );
                    model.prefill_prefix_cached(p_t, rope_cache, lora_ref)
                };
                let use_gpu_greedy = temperature <= 1e-4
                    && rep_penalty <= 1.0
                    && banned_tok_ids.is_empty()
                    && prev_opener_toks.is_empty()
                    && copy_targets.is_empty();
                let mut cur_tok = REALIZER_OUT_ID;
                for step in 0..soft_budget {
                    if step == budget {
                        let so_far = self.bpe.decode(&generated);
                        let t = so_far.trim_end();
                        if t.ends_with('.') || t.ends_with('!') || t.ends_with('?') || t.ends_with('"') {
                            break;
                        }
                    }
                    let pos = prefix_ids.len() + step;
                    let tok_t = Tensor::<2, Int>::from_data(
                        TensorData::new(vec![cur_tok as i32], [1, 1]),
                        device,
                    );
                    let logits_t = model.decode_step_cached(
                        tok_t,
                        pos,
                        &mut cache,
                        rope_cache,
                        lora_ref,
                    );
                    let next_tok = if use_gpu_greedy {
                        let masked = logits_t.cast(FloatDType::F32) + greedy_ctrl_mask.clone();
                        let next_vec = masked
                            .argmax(2)
                            .try_into_data()
                            .map_err(|e| WorkspaceError::Store(format!("argmax read: {e:?}")))?
                            .try_to_vec::<i32>()
                            .map_err(|e| WorkspaceError::Store(format!("argmax vec: {e:?}")))?;
                        next_vec.first().copied().unwrap_or(REALIZER_EOS_ID as i32) as u16
                    } else {
                        let mut logits = logits_t
                            .cast(FloatDType::F32)
                            .try_into_data()
                            .map_err(|e| WorkspaceError::Store(format!("logits read: {e:?}")))?
                            .try_to_vec::<f32>()
                            .map_err(|e| WorkspaceError::Store(format!("logits vec: {e:?}")))?;
                        sample_next_token(
                            &mut logits,
                            &generated,
                            protected_tok_ids,
                            banned_tok_ids,
                            prev_opener_toks,
                            opener_start_step,
                            copy_targets,
                            first_tok_bias,
                            temperature,
                            top_p,
                            rep_penalty,
                            &mut rng,
                        )
                    };
                    if next_tok == REALIZER_EOS_ID || next_tok == REALIZER_PAD_ID {
                        break;
                    }
                    generated.push(next_tok);
                    cur_tok = next_tok;
                    if step >= budget {
                        let piece = self.bpe.decode(&[next_tok]);
                        if piece.contains('.') || piece.contains('!') || piece.contains('?') {
                            break;
                        }
                    }
                }
            }
            LoadedRealizerEngine::Q8 { model, loras, .. } => {
                let lora_ref = loras.get(&lang_key).map(Arc::as_ref);
                let mut cache = if let Some(slot) = prefilled_q8 {
                    if let Some(cached) = slot.as_ref() {
                        cached.clone()
                    } else {
                        let c = model.prefill_prefix(prefix_ids, lora_ref);
                        *slot = Some(c.clone());
                        c
                    }
                } else {
                    model.prefill_prefix(prefix_ids, lora_ref)
                };
                let mut cur_tok = REALIZER_OUT_ID;
                for step in 0..soft_budget {
                    if step == budget {
                        let so_far = self.bpe.decode(&generated);
                        let t = so_far.trim_end();
                        if t.ends_with('.') || t.ends_with('!') || t.ends_with('?') || t.ends_with('"') {
                            break;
                        }
                    }
                    let pos = prefix_ids.len() + step;
                    let mut logits = model.decode_step(cur_tok, pos, &mut cache, lora_ref);
                    let next_tok = sample_next_token(
                        &mut logits,
                        &generated,
                        protected_tok_ids,
                        banned_tok_ids,
                        prev_opener_toks,
                        opener_start_step,
                        copy_targets,
                        first_tok_bias,
                        temperature,
                        top_p,
                        rep_penalty,
                        &mut rng,
                    );
                    if next_tok == REALIZER_EOS_ID || next_tok == REALIZER_PAD_ID {
                        break;
                    }
                    generated.push(next_tok);
                    cur_tok = next_tok;
                    if step >= budget {
                        let piece = self.bpe.decode(&[next_tok]);
                        if piece.contains('.') || piece.contains('!') || piece.contains('?') {
                            break;
                        }
                    }
                }
            }
        }

        Ok((self.bpe.decode(&generated).trim().to_string(), generated))
    }

    fn score_candidate(
        &self,
        ir: &ThoughtIR,
        text: &str,
        faith: &FaithfulnessReport,
    ) -> (i32, usize) {
        let is_code = ir.speech_act == neuroaxis_core::ThoughtSpeechAct::EmitCodeEdit;
        let degen = if is_code {
            is_code_degenerate(text)
        } else {
            LeveltSelfMonitor::is_degenerate(text)
        };
        let empty = text.trim().is_empty();
        let gib_count = if is_code {
            0
        } else {
            let copy_spans = ir.collect_grounding_spans();
            LeveltSelfMonitor::unknown_gibberish_words(
                text,
                ir.target_lang.as_str(),
                &copy_spans,
                &ir.verbatim_spans,
                self.surface_lexicon.as_ref(),
                None,
            )
            .len()
        };
        let mut score = 0i32;
        if faith.faithful {
            score += 100;
        }
        if faith.polarity_ok {
            score += 30;
        }
        if !degen {
            score += 20;
        }
        if !empty {
            score += 10;
        }
        score -= (faith.missing_spans.len() * 15) as i32;
        score -= (faith.extra_entities.len() * 10) as i32;
        score -= (gib_count * 8) as i32;
        (score, faith.warnings.len() + gib_count + usize::from(degen) + usize::from(empty))
    }
}

fn is_code_degenerate(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.len() < 3 {
        return true;
    }
    if trimmed
        .chars()
        .any(|c| c == '\u{FFFD}' || (c.is_control() && !c.is_whitespace()))
    {
        return true;
    }
    if trimmed.contains("[mask]") || trimmed.contains("{slot_") || trimmed.contains("(thought ") {
        return true;
    }
    let mut prev = "";
    let mut run = 0usize;
    for line in trimmed.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if line == prev {
            run += 1;
            if run >= 4 {
                return true;
            }
        } else {
            prev = line;
            run = 1;
        }
    }
    false
}

fn collect_protected_span_tokens<'a>(
    bpe: &RealizerBpeTokenizer,
    spans: impl IntoIterator<Item = &'a str>,
) -> HashSet<u16> {
    let mut protected: HashSet<u16> = HashSet::new();
    for raw in spans {
        let sp = raw.trim();
        if sp.is_empty() {
            continue;
        }
        let lower = sp.to_lowercase();
        let mut chars = lower.chars();
        let title = match chars.next() {
            Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
            None => String::new(),
        };
        for form in [
            sp.to_string(),
            format!(" {sp}"),
            lower.clone(),
            format!(" {lower}"),
            title.clone(),
            format!(" {title}"),
        ] {
            if !form.is_empty() {
                for id in bpe.encode(&form) {
                    protected.insert(id);
                }
            }
        }
    }
    protected
}

fn next_rand_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((z >> 40) as f32) / ((1u32 << 24) as f32)
}

/// Language-agnostic pointer-copy target built from `:strict-verbatim` spans (See et al.,
/// ACL 2017): tracks exact/title/lower BPE token sequences so multi-subword proper names and
/// Jabberwocky nonces finish intact without corrupting tied-embedding logits.
#[derive(Debug, Clone)]
struct VerbatimCopyTarget {
    seqs: Vec<Vec<u16>>,
}

fn ban_word_bpe_variants(
    bpe: &RealizerBpeTokenizer,
    word: &str,
    protected: &HashSet<u16>,
    banned: &mut HashSet<u16>,
) {
    let w = word.trim();
    if w.is_empty() {
        return;
    }
    let lc = w.to_lowercase();
    let mut chars = lc.chars();
    let title = match chars.next() {
        Some(c) => format!("{}{}", c.to_uppercase(), chars.as_str()),
        None => lc.clone(),
    };
    let variants = [
        w.to_string(),
        format!(" {w}"),
        lc.clone(),
        format!(" {lc}"),
        title.clone(),
        format!(" {title}"),
        format!("\"{w}"),
        format!("\"{lc}"),
        format!(" \"{w}"),
        format!(" \"{lc}"),
    ];
    for v in &variants {
        let toks = bpe.encode(v);
        // Never ban whitespace- or punctuation-only tokens (e.g. byte-level BPE space `" "` or `"`).
        let first_word_tok = toks.iter().copied().find(|&id| {
            id >= 16
                && !bpe
                    .decode(&[id])
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .is_empty()
        });
        if let Some(tok_id) = first_word_tok {
            if !protected.contains(&tok_id) {
                banned.insert(tok_id);
            }
        }
    }
}

/// Bans exact non-protected alphanumeric BPE token IDs from `emitted_ids` whose decoded text span
/// overlaps `word` (catching multi-subword or quote-split spellings of a non-word like `"ab"+"bar"`).
fn ban_emitted_word_tokens(
    bpe: &RealizerBpeTokenizer,
    emitted_ids: &[u16],
    word: &str,
    protected: &HashSet<u16>,
    banned: &mut HashSet<u16>,
) {
    let target = word.trim().to_lowercase();
    if target.is_empty() || emitted_ids.is_empty() {
        return;
    }
    let full = bpe.decode(emitted_ids);
    let full_lc = full.to_lowercase();
    // Use byte ranges only when lowercase length matches UTF-8 length; otherwise char-scan.
    if full.len() == full_lc.len() {
        let mut search_from = 0usize;
        let mut matched_ranges: Vec<(usize, usize)> = Vec::new();
        while let Some(rel) = full_lc[search_from..].find(&target) {
            let start = search_from + rel;
            let end = start + target.len();
            let prev_ok = start == 0
                || full_lc[..start]
                    .chars()
                    .next_back()
                    .is_none_or(|c| !c.is_alphanumeric());
            let next_ok = end >= full_lc.len()
                || full_lc[end..]
                    .chars()
                    .next()
                    .is_none_or(|c| !c.is_alphanumeric());
            if prev_ok && next_ok {
                matched_ranges.push((start, end));
            }
            search_from = end.max(search_from + 1);
            if search_from >= full_lc.len() {
                break;
            }
        }
        if !matched_ranges.is_empty() {
            let mut prev_len = 0usize;
            for idx in 0..emitted_ids.len() {
                let prefix_dec = bpe.decode(&emitted_ids[..=idx]);
                let cur_len = prefix_dec.len();
                let tok_id = emitted_ids[idx];
                if tok_id >= 16 && !protected.contains(&tok_id) {
                    let overlaps = matched_ranges
                        .iter()
                        .any(|&(s, e)| prev_len < e && cur_len > s);
                    if overlaps
                        && !bpe
                            .decode(&[tok_id])
                            .trim_matches(|c: char| !c.is_alphanumeric())
                            .is_empty()
                    {
                        banned.insert(tok_id);
                    }
                }
                prev_len = cur_len;
            }
        }
    }
}

fn push_alnum_opener_bpe_ids(
    bpe: &RealizerBpeTokenizer,
    word: &str,
    protected: &HashSet<u16>,
    out: &mut Vec<u16>,
) {
    let clean = word.trim_matches(|c: char| !c.is_alphanumeric());
    if clean.is_empty() {
        return;
    }
    for form in [clean.to_string(), format!(" {clean}")] {
        for id in bpe.encode(&form) {
            if id >= 16
                && !protected.contains(&id)
                && !bpe
                    .decode(&[id])
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .is_empty()
                && !out.contains(&id)
            {
                out.push(id);
            }
        }
    }
}

fn build_verbatim_copy_targets<'a>(
    bpe: &RealizerBpeTokenizer,
    spans: impl IntoIterator<Item = &'a str>,
) -> Vec<VerbatimCopyTarget> {
    let mut out = Vec::new();
    let mut seen_lc: HashSet<String> = HashSet::new();
    for raw in spans {
        let sp = raw.trim();
        if sp.is_empty() {
            continue;
        }
        let lower = sp.to_lowercase();
        if !seen_lc.insert(lower.clone()) {
            continue;
        }
        let mut chars = lower.chars();
        let title = match chars.next() {
            Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
            None => String::new(),
        };
        let mut seqs: Vec<Vec<u16>> = Vec::new();
        for form in [sp.to_string(), title, lower] {
            if form.is_empty() {
                continue;
            }
            let enc = bpe.encode(&form);
            if !enc.is_empty() && !seqs.contains(&enc) {
                seqs.push(enc);
            }
        }
        if !seqs.is_empty() {
            out.push(VerbatimCopyTarget { seqs });
        }
    }
    out
}

fn contains_subslice(haystack: &[u16], needle: &[u16]) -> bool {
    !needle.is_empty()
        && needle.len() <= haystack.len()
        && haystack.windows(needle.len()).any(|w| w == needle)
}

fn apply_pointer_copy_bias(
    logits: &mut [f32],
    generated: &[u16],
    copy_targets: &[VerbatimCopyTarget],
    first_tok_bias: f32,
) {
    if copy_targets.is_empty() {
        return;
    }
    let mut unemitted_first_toks: Vec<u16> = Vec::new();
    let mut mid_copy = false;
    for target in copy_targets {
        if target
            .seqs
            .iter()
            .any(|seq| contains_subslice(generated, seq))
        {
            continue;
        }
        let mut best_k = 0usize;
        let mut best_next: Option<u16> = None;
        for seq in &target.seqs {
            let max_k = (seq.len().saturating_sub(1)).min(generated.len());
            for k in (1..=max_k).rev() {
                if generated.ends_with(&seq[..k]) && k > best_k {
                    best_k = k;
                    best_next = Some(seq[k]);
                    break;
                }
            }
        }
        if let Some(next_id) = best_next {
            mid_copy = true;
            if next_id >= 16 {
                if let Some(v) = logits.get_mut(next_id as usize) {
                    if v.is_finite() {
                        *v += 14.0;
                    }
                }
            }
        } else {
            for seq in &target.seqs {
                if let Some(&t0) = seq.first() {
                    if t0 >= 16 && !unemitted_first_toks.contains(&t0) {
                        unemitted_first_toks.push(t0);
                    }
                }
            }
        }
    }
    if !mid_copy && first_tok_bias > 0.0 {
        for t0 in unemitted_first_toks {
            if let Some(v) = logits.get_mut(t0 as usize) {
                if v.is_finite() {
                    *v += first_tok_bias;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_next_token(
    logits: &mut [f32],
    generated: &[u16],
    protected: &HashSet<u16>,
    banned: &HashSet<u16>,
    prev_opener_toks: &HashSet<u16>,
    opener_start_step: usize,
    copy_targets: &[VerbatimCopyTarget],
    first_tok_bias: f32,
    temperature: f32,
    top_p: f32,
    rep_penalty: f32,
    rng: &mut u64,
) -> u16 {
    // Never emit structural control tokens other than <eos>.
    for (id, v) in logits.iter_mut().enumerate().take(16) {
        if id as u16 != REALIZER_EOS_ID {
            *v = f32::NEG_INFINITY;
        }
    }
    // Suppress Levelt-flagged out-of-lexicon tokens during deterministic k=1 repair.
    for &bid in banned {
        if bid >= 16 && !protected.contains(&bid) {
            if let Some(v) = logits.get_mut(bid as usize) {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    // Conversational opener diversity penalty: discourage repeating the opening 2 words of recent
    // spoken prose sentences across Space-Decoupled BPE (where punctuation `,` and space `" "` occupy
    // their own tokens; shifted by +1 on VerifyPolarity so Yes/No at step 0 is never penalized).
    if generated.len() >= opener_start_step
        && generated.len() < opener_start_step + 5
        && !prev_opener_toks.is_empty()
    {
        for &oid in prev_opener_toks {
            if oid >= 16 && !protected.contains(&oid) {
                if let Some(v) = logits.get_mut(oid as usize) {
                    if *v > 0.0 {
                        *v /= 1.65;
                    } else {
                        *v *= 1.65;
                    }
                }
            }
        }
    }
    if rep_penalty > 1.0 && !generated.is_empty() {
        let mut seen = HashSet::with_capacity(generated.len());
        for &prev in generated {
            if protected.contains(&prev) || !seen.insert(prev) {
                continue;
            }
            if let Some(v) = logits.get_mut(prev as usize) {
                if *v > 0.0 {
                    *v /= rep_penalty;
                } else {
                    *v *= rep_penalty;
                }
            }
        }
    }
    apply_pointer_copy_bias(logits, generated, copy_targets, first_tok_bias);
    if temperature <= 1e-4 {
        let mut best_id = REALIZER_EOS_ID;
        let mut best_v = f32::NEG_INFINITY;
        for (id, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > best_v {
                best_v = v;
                best_id = id as u16;
            }
        }
        return best_id;
    }

    // Low-temperature nucleus (top-p) sampling (`R-361`, Holtzman et al. ICLR 2020).
    let mut ranked: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i, v / temperature))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(64);
    if ranked.is_empty() {
        return REALIZER_EOS_ID;
    }
    let max_l = ranked[0].1;
    let mut probs: Vec<(u16, f32)> = Vec::with_capacity(ranked.len());
    let mut sum = 0.0f32;
    for (id, lv) in ranked {
        let p = (lv - max_l).exp();
        sum += p;
        probs.push((id as u16, p));
    }
    let total_sum = sum.max(1e-12);
    let p_cap = top_p.clamp(0.05, 1.0);
    let mut keep_sum = 0.0f32;
    let mut keep_len = 0usize;
    for &(_, p) in &probs {
        keep_sum += p;
        keep_len += 1;
        if (keep_sum / total_sum) >= p_cap {
            break;
        }
    }
    probs.truncate(keep_len.max(1));
    let draw = next_rand_f32(rng) * keep_sum.max(1e-12);
    let mut acc = 0.0f32;
    for (id, p) in &probs {
        acc += *p;
        if acc >= draw {
            return *id;
        }
    }
    probs[0].0
}

impl ThoughtIrRealizer for DedicatedNeuralRealizer {
    fn name(&self) -> &str {
        "dedicated_prefix_lm_realizer_m126"
    }

    fn backend_kind(&self) -> ThoughtRealizerBackend {
        ThoughtRealizerBackend::DedicatedNeuralRealizer
    }

    fn realize(&self, ir: &ThoughtIR) -> Result<RealizedUtterance, WorkspaceError> {
        if ir.speech_act == neuroaxis_core::ThoughtSpeechAct::EmitCodeEdit {
            return self.realize_code_edit_ir(ir);
        }
        let mut intent = neuroaxis_core::SpeakIntent::from_thought_ir(ir);
        // Preserve any non-dictionary (Jabberwocky nonce) span from legacy ThoughtIR verbatim_spans.
        for sp in &ir.verbatim_spans {
            let clean = sp.trim();
            if clean.is_empty()
                || intent
                    .strict_verbatim
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(clean))
            {
                continue;
            }
            let unknown_in_lex = self.surface_lexicon.as_ref().is_some_and(|lex| {
                !lex.contains(ir.target_lang.as_str(), clean)
            });
            if unknown_in_lex {
                intent.strict_verbatim.push(clean.to_string());
            }
        }
        self.realize_speak_internal(&intent, ir, None, &intent.to_sexpr(), true)
    }

    fn realize_speak_intent(
        &self,
        intent: &neuroaxis_core::SpeakIntent,
    ) -> Result<RealizedUtterance, WorkspaceError> {
        let ir = intent.to_thought_ir();
        if intent.act == neuroaxis_core::SpeakAct::EmitCodeEdit {
            return self.realize_code_edit_ir(&ir);
        }
        let sexpr = intent.to_sexpr();
        let ctx = intent.context.to_ctx_prefix();
        self.realize_speak_internal(intent, &ir, ctx.as_deref(), &sexpr, false)
    }
}

impl DedicatedNeuralRealizer {
    fn realize_speak_internal(
        &self,
        intent: &neuroaxis_core::SpeakIntent,
        ir: &ThoughtIR,
        ctx: Option<&str>,
        sexpr: &str,
        force_greedy: bool,
    ) -> Result<RealizedUtterance, WorkspaceError> {
        let t0 = Instant::now();
        let prefix_ids = self.bpe.encode_ctx_and_ir_prefix(ctx, sexpr);
        let lang = intent.target_lang.as_str();
        let copy_spans = intent.collect_grounding_spans();
        let protected = collect_protected_span_tokens(
            &self.bpe,
            intent
                .strict_verbatim
                .iter()
                .chain(copy_spans.iter())
                .map(String::as_str),
        );
        let empty_banned: HashSet<u16> = HashSet::new();
        let mut prev_opener_toks: HashSet<u16> = HashSet::new();
        let lang_key = lang.trim().to_ascii_lowercase();
        let use_opener_diversity = !force_greedy
            && !self.deterministic
            && intent.act != neuroaxis_core::SpeakAct::EmitCodeEdit;
        let opener_start_step = if intent.act == neuroaxis_core::SpeakAct::VerifyPolarity {
            1
        } else {
            0
        };
        if use_opener_diversity {
            let mut tmp_ids = Vec::new();
            for prev in &intent.context.prev_spoken {
                for word in prev.split_whitespace().take(2) {
                    push_alnum_opener_bpe_ids(&self.bpe, word, &protected, &mut tmp_ids);
                }
            }
            prev_opener_toks.extend(tmp_ids);
            if let Ok(map) = self.recent_prose_openers.lock() {
                if let Some(ring) = map.get(&lang_key) {
                    for entry in ring.iter() {
                        for &id in entry {
                            if id >= 16 && !protected.contains(&id) {
                                prev_opener_toks.insert(id);
                            }
                        }
                    }
                }
            }
        }
        let max_tok_override = if !force_greedy && intent.act != neuroaxis_core::SpeakAct::DescribePlan {
            Some(self.max_new_tokens.min(36))
        } else {
            None
        };
        let copy_targets0 = build_verbatim_copy_targets(
            &self.bpe,
            intent.strict_verbatim.iter().map(String::as_str),
        );
        let mut burn_prefill: Option<RealizerKvCache> = None;
        let mut q8_prefill: Option<Q8KvCache> = None;
        let (t0_temp, t0_top_p, t0_rp) = if self.deterministic || force_greedy {
            (0.0, 1.0, 1.0)
        } else {
            (self.prose_temp, self.prose_top_p, self.prose_rep_penalty)
        };
        let seed = stable_hash(sexpr.as_bytes()) ^ intent.epoch.wrapping_mul(0x9e37_79b9);
        let (text0, ids0) = self.decode_once(
            &prefix_ids,
            lang,
            t0_temp,
            t0_top_p,
            t0_rp,
            seed,
            &protected,
            &empty_banned,
            &prev_opener_toks,
            opener_start_step,
            &copy_targets0,
            3.2,
            max_tok_override,
            Some(&mut burn_prefill),
            Some(&mut q8_prefill),
        )?;
        let mon0 = crate::thought_realizer::MouthCycleMonitor::inspect(intent, &text0);
        let faith0 = mon0.faithfulness.clone();
        let (mut score0, mut issues0) = self.score_candidate(ir, &text0, &faith0);
        if mon0.doom_loop_detected {
            score0 -= 40;
            issues0 += 1;
        }
        if mon0.tag_leak_detected {
            score0 -= 60;
            issues0 += 1;
        }
        let mut total_mon_us = mon0.latency_us;
        let mut retries_triggered = 0usize;
        let mut retries_recovered = 0usize;
        let (best_text, best_faith, best_mon, best_ids) = if issues0 == 0 && mon0.hard_passed {
            (text0, faith0, mon0, ids0)
        } else {
            retries_triggered = 1;
            let orig_text0 = text0.clone();
            let orig_ids0 = ids0.clone();
            let orig_reasons0 = mon0.reasons.clone();
            let max_retries = if !faith0.extra_entities.is_empty()
                || !faith0.missing_spans.is_empty()
                || issues0 > 0
            {
                2
            } else {
                1
            };
            let mut best_t = text0.clone();
            let mut best_f = faith0.clone();
            let mut best_m = mon0.clone();
            let mut best_i = ids0.clone();
            let mut last_t = text0;
            let mut last_ids = ids0;
            let mut last_f = faith0;
            let mut best_sc = score0;
            let mut best_iss = issues0;
            let mut banned: HashSet<u16> = HashSet::new();

            for attempt in 0..max_retries {
                if best_iss == 0 && best_m.hard_passed {
                    break;
                }
                let gib_prev = LeveltSelfMonitor::unknown_gibberish_words(
                    &last_t,
                    lang,
                    &copy_spans,
                    &intent.strict_verbatim,
                    self.surface_lexicon.as_ref(),
                    None,
                );
                for word in &gib_prev {
                    ban_word_bpe_variants(&self.bpe, word, &protected, &mut banned);
                    ban_emitted_word_tokens(&self.bpe, &last_ids, word, &protected, &mut banned);
                }
                for ent in &last_f.extra_entities {
                    ban_word_bpe_variants(&self.bpe, ent, &protected, &mut banned);
                    ban_emitted_word_tokens(&self.bpe, &last_ids, ent, &protected, &mut banned);
                }
                if !last_f.missing_spans.is_empty() {
                    let emitted_words: Vec<&str> = last_t
                        .split(|c: char| !c.is_alphanumeric() && c != '_')
                        .filter(|w| w.len() >= 3)
                        .collect();
                    for miss in &last_f.missing_spans {
                        let miss_lc = miss.to_lowercase();
                        let miss_b = miss_lc.as_bytes();
                        let miss_toks = self.bpe.encode(&miss_lc);
                        for emitted in &emitted_words {
                            let em_lc = emitted.to_lowercase();
                            if em_lc == miss_lc {
                                continue;
                            }
                            let em_b = em_lc.as_bytes();
                            let common = miss_b
                                .iter()
                                .zip(em_b.iter())
                                .take_while(|(a, b)| a == b)
                                .count();
                            if common >= 2 && common < em_b.len() {
                                let em_toks = self.bpe.encode(emitted);
                                let div_idx = miss_toks
                                    .iter()
                                    .zip(em_toks.iter())
                                    .take_while(|(a, b)| a == b)
                                    .count();
                                if let Some(&div_id) = em_toks.get(div_idx) {
                                    if div_id >= 16 && !protected.contains(&div_id) {
                                        banned.insert(div_id);
                                    }
                                }
                            }
                        }
                    }
                }
                let (t_k, top_p_k, rp_k) = if !banned.is_empty() && last_f.faithful {
                    (0.0, 1.0, 1.0)
                } else {
                    (self.retry_temp, 0.90, 1.08)
                };
                let copy_targets_k = build_verbatim_copy_targets(
                    &self.bpe,
                    intent
                        .strict_verbatim
                        .iter()
                        .chain(last_f.missing_spans.iter())
                        .map(String::as_str),
                );
                let first_bias_k = if !last_f.missing_spans.is_empty() { 7.5 } else { 3.2 };
                let (text_k, ids_k) = self.decode_once(
                    &prefix_ids,
                    lang,
                    t_k,
                    top_p_k,
                    rp_k,
                    seed.wrapping_add(attempt as u64 + 1),
                    &protected,
                    &banned,
                    &prev_opener_toks,
                    opener_start_step,
                    &copy_targets_k,
                    first_bias_k,
                    max_tok_override,
                    Some(&mut burn_prefill),
                    Some(&mut q8_prefill),
                )?;
                let mon_k = crate::thought_realizer::MouthCycleMonitor::inspect(intent, &text_k);
                total_mon_us += mon_k.latency_us;
                let faith_k = mon_k.faithfulness.clone();
                let (mut score_k, mut issues_k) = self.score_candidate(ir, &text_k, &faith_k);
                if mon_k.doom_loop_detected {
                    score_k -= 40;
                    issues_k += 1;
                }
                if mon_k.tag_leak_detected {
                    score_k -= 60;
                    issues_k += 1;
                }
                if score_k > best_sc || (score_k == best_sc && issues_k < best_iss) {
                    best_t = text_k.clone();
                    best_f = faith_k.clone();
                    best_m = mon_k;
                    best_i = ids_k.clone();
                    best_sc = score_k;
                    best_iss = issues_k;
                }
                last_t = text_k;
                last_ids = ids_k;
                last_f = faith_k;
            }
            if best_m.hard_passed && !mon0.hard_passed {
                retries_recovered = 1;
            }
            let (fail_pos, rejected_token_id, preferred_token_ids) =
                crate::thought_realizer::locate_ftpo_fail_pos(&orig_ids0, &best_i);
            let repaired_text = if best_t != orig_text0 {
                Some(best_t.clone())
            } else {
                None
            };
            self.record_ftpo_failure(crate::thought_realizer::FtpoFailureExample {
                prefix_ids: prefix_ids.clone(),
                output_ids: orig_ids0,
                fail_pos,
                rejected_token_id,
                preferred_token_ids,
                reasons: orig_reasons0,
                lang: lang.to_string(),
                act: intent.act.as_sexpr_tag().to_string(),
                rejected_text: orig_text0,
                repaired_text,
            });
            (best_t, best_f, best_m, best_i)
        };
        let _ = best_ids;
        if let Ok(mut st) = self.monitor_stats.lock() {
            st.inspected += 1;
            st.total_monitor_us += total_mon_us;
            st.retries_triggered += retries_triggered;
            st.retries_recovered += retries_recovered;
            if !best_mon.hard_passed {
                st.hard_failures += 1;
            }
            if best_mon.doom_loop_detected {
                st.doom_loops += 1;
            }
            if best_mon.tag_leak_detected {
                st.tag_leaks += 1;
            }
            if best_mon.opener_repeat_detected {
                st.opener_repeats += 1;
            }
        }
        if use_opener_diversity {
            let mut opener_ids: Vec<u16> = Vec::new();
            let is_verify = intent.act == neuroaxis_core::SpeakAct::VerifyPolarity;
            let skip_words = usize::from(is_verify);
            for word in best_text.split_whitespace().skip(skip_words).take(2) {
                let clean = word.trim_matches(|c: char| !c.is_alphanumeric());
                if clean.is_empty() {
                    continue;
                }
                if !is_verify {
                    let lc = clean.to_lowercase();
                    if matches!(
                        lc.as_str(),
                        "a" | "an" | "the" | "o" | "os" | "as" | "um" | "uma"
                            | "el" | "la" | "un" | "una" | "ein" | "eine"
                            | "der" | "die" | "das"
                    ) {
                        continue;
                    }
                }
                push_alnum_opener_bpe_ids(&self.bpe, clean, &protected, &mut opener_ids);
            }
            if !opener_ids.is_empty() {
                if let Ok(mut map) = self.recent_prose_openers.lock() {
                    let ring = map.entry(lang_key).or_default();
                    ring.push_back(opener_ids);
                    while ring.len() > 3 {
                        ring.pop_front();
                    }
                }
            }
        }
        Ok(RealizedUtterance {
            text: best_text,
            language: intent.target_lang.clone(),
            backend: ThoughtRealizerBackend::DedicatedNeuralRealizer,
            latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
            faithfulness: best_faith,
            fallback_reason: None,
        })
    }

    /// Dedicated `CodeEditIR` realization path (`M143-3`: legacy non-`EmitCodeEdit` v1 prose
    /// branches deleted; all prose flows exclusively through `realize_speak_internal` + `MouthCycleMonitor`).
    fn realize_code_edit_ir(&self, ir: &ThoughtIR) -> Result<RealizedUtterance, WorkspaceError> {
        let t0 = Instant::now();
        let sexpr = ir.to_sexpr();
        let prefix_ids = self.bpe.encode_ctx_and_ir_prefix(None, &sexpr);
        let lang = ir.target_lang.as_str();

        // Protect verbatim + semantic grounding span subwords from suppression.
        let copy_spans = ir.collect_grounding_spans();
        let protected = collect_protected_span_tokens(
            &self.bpe,
            ir.verbatim_spans
                .iter()
                .chain(copy_spans.iter())
                .map(String::as_str),
        );

        let lora_lang = ir
            .nodes
            .iter()
            .find_map(|n| match n {
                neuroaxis_core::ThoughtNode::CodeEdit { lang, .. } if !lang.trim().is_empty() => {
                    Some(lang.as_str())
                }
                _ => None,
            })
            .unwrap_or(lang);
        let max_tok_override = Some(self.max_new_tokens.max(192));

        let empty_banned: HashSet<u16> = HashSet::new();
        let mut burn_prefill: Option<RealizerKvCache> = None;
        let mut q8_prefill: Option<Q8KvCache> = None;
        let empty_opener: HashSet<u16> = HashSet::new();
        let (text0, ids0) = self.decode_once(
            &prefix_ids,
            lora_lang,
            0.0,
            1.0,
            1.0,
            0,
            &protected,
            &empty_banned,
            &empty_opener,
            0,
            &[],
            0.0,
            max_tok_override,
            Some(&mut burn_prefill),
            Some(&mut q8_prefill),
        )?;
        let faith0 = verify_realization_faithfulness(ir, &text0);
        let (score0, issues0) = self.score_candidate(ir, &text0, &faith0);

        let (best_text, best_faith) = if issues0 == 0 {
            (text0, faith0)
        } else {
            let max_retries = 5usize;
            let mut best_t = text0.clone();
            let mut best_f = faith0.clone();
            let mut last_t = text0;
            let mut last_f = faith0;
            let mut best_sc = score0;
            let mut best_iss = issues0;
            let mut banned: HashSet<u16> = HashSet::new();
            let seed = stable_hash(sexpr.as_bytes());
            let _ = ids0;

            for attempt in 0..max_retries {
                if best_iss == 0 {
                    break;
                }
                let prev_banned_len = banned.len();
                if !last_f.missing_spans.is_empty() {
                    let emitted_idents: Vec<&str> = last_t
                        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .filter(|w| w.len() >= 4)
                        .collect();
                    for miss in &last_f.missing_spans {
                        let miss_b = miss.as_bytes();
                        let miss_toks = self.bpe.encode(miss);
                        for emitted in &emitted_idents {
                            if *emitted == miss.as_str() {
                                continue;
                            }
                            let em_b = emitted.as_bytes();
                            let common = miss_b
                                .iter()
                                .zip(em_b.iter())
                                .take_while(|(a, b)| a == b)
                                .count();
                            if common >= 2 && common < em_b.len() {
                                let em_toks = self.bpe.encode(emitted);
                                let div_idx = miss_toks
                                    .iter()
                                    .zip(em_toks.iter())
                                    .take_while(|(a, b)| a == b)
                                    .count();
                                if div_idx < em_toks.len() {
                                    let div_id = em_toks[div_idx];
                                    if div_id >= 16 && !protected.contains(&div_id) {
                                        banned.insert(div_id);
                                    } else {
                                        for &cand_id in &em_toks[div_idx + 1..] {
                                            if cand_id >= 16 && !protected.contains(&cand_id) {
                                                banned.insert(cand_id);
                                                break;
                                            }
                                        }
                                    }
                                }
                                if div_idx == 0 && common >= 3 {
                                    if let Some(&t0_id) = em_toks.first() {
                                        if t0_id >= 16 && !protected.contains(&t0_id) {
                                            banned.insert(t0_id);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if banned.len() == prev_banned_len {
                    break;
                }
                let (t_k, rp_k) = if !banned.is_empty() {
                    (0.0, 1.0)
                } else {
                    (self.retry_temp, self.retry_rep_penalty)
                };
                let (text_k, _ids_k) = self.decode_once(
                    &prefix_ids,
                    lora_lang,
                    t_k,
                    1.0,
                    rp_k,
                    seed.wrapping_add(attempt as u64),
                    &protected,
                    &banned,
                    &empty_opener,
                    0,
                    &[],
                    0.0,
                    max_tok_override,
                    Some(&mut burn_prefill),
                    Some(&mut q8_prefill),
                )?;
                let faith_k = verify_realization_faithfulness(ir, &text_k);
                let (score_k, issues_k) = self.score_candidate(ir, &text_k, &faith_k);
                if score_k > best_sc || (score_k == best_sc && issues_k < best_iss) {
                    best_t = text_k.clone();
                    best_f = faith_k.clone();
                    best_sc = score_k;
                    best_iss = issues_k;
                }
                last_t = text_k;
                last_f = faith_k;
            }
            (best_t, best_f)
        };

        Ok(RealizedUtterance {
            text: best_text,
            language: ir.target_lang.clone(),
            backend: ThoughtRealizerBackend::DedicatedNeuralRealizer,
            latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
            faithfulness: best_faith,
            fallback_reason: None,
        })
    }
}

/// Optional helper returning the default staging path for `M126` weights.
pub fn default_m126_realizer_paths(data_root: &Path) -> (PathBuf, PathBuf) {
    let dir = data_root.join("checkpoints_m126_realizer");
    (
        dir.join("thought_realizer_136m.bpk"),
        dir.join("thought_realizer_bpe.json"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{LanguageTag, ThoughtNode, ThoughtSpeechAct};
    use neuroaxis_grounding::RealizerLoraConfig;

    #[test]
    fn m126_4_dedicated_realizer_hot_swaps_and_lora_attach_detach_identical() {
        let device = Device::flex();
        device.seed(11);
        let cfg = ThoughtRealizerConfig {
            vocab_size: 384,
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            d_ff: 128,
            max_seq_len: 512,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
        };
        let bpe = RealizerBpeTokenizer::byte_only(cfg.vocab_size);
        let model = ThoughtRealizerPrefixLM::new(&cfg, &device);
        let mut realizer = DedicatedNeuralRealizer::from_burn_model(model, bpe, false, None).unwrap();
        realizer.max_new_tokens = 12;

        assert_eq!(
            realizer.backend_kind(),
            ThoughtRealizerBackend::DedicatedNeuralRealizer
        );
        assert_eq!(realizer.name(), "dedicated_prefix_lm_realizer_m126");

        let ir = ThoughtIR {
            schema_version: 1,
            speech_act: ThoughtSpeechAct::Assert,
            target_lang: LanguageTag::new("en"),
            listener_id: None,
            nodes: vec![ThoughtNode::EpistemicState {
                known: false,
                uncertainty: 0.9,
                gap: Some("evidence".into()),
            }],
            verbatim_spans: vec!["evidence".into()],
            affect_tone_hint: Default::default(),
            expected_polarity: None,
            epoch: 1,
        };
        let out1 = realizer.realize(&ir).unwrap();
        assert_eq!(out1.backend, ThoughtRealizerBackend::DedicatedNeuralRealizer);
        assert!(out1.fallback_reason.is_none());

        let lora = RealizerLoraPack::new(&RealizerLoraConfig::for_model(&cfg, 8, 16.0), &device);
        realizer.attach_lora("en", lora).unwrap();
        let out_lora = realizer.realize(&ir).unwrap();
        assert_eq!(out1.text, out_lora.text, "zero-init LoRA must match trunk");

        assert!(realizer.detach_lora("en"));
        let out2 = realizer.realize(&ir).unwrap();
        assert_eq!(out1.text, out2.text, "detached LoRA must match trunk bit-for-bit");
    }

    #[test]
    fn m138_pointer_copy_target_continuation_and_suppression() {
        let targets = vec![VerbatimCopyTarget {
            seqs: vec![vec![100, 101, 102], vec![200, 101, 102]],
        }];
        // Before emitting target: first_tok_bias boosts seq[0].
        let mut logits = vec![0.0f32; 256];
        apply_pointer_copy_bias(&mut logits, &[50], &targets, 2.2);
        assert!((logits[100] - 2.2).abs() < 1e-5);
        assert!((logits[200] - 2.2).abs() < 1e-5);
        assert!((logits[101] - 0.0).abs() < 1e-5);

        // Mid-copy after [100]: continuation gate boosts 101 strongly (+14.0) and disables first_tok_bias.
        let mut logits2 = vec![0.0f32; 256];
        apply_pointer_copy_bias(&mut logits2, &[50, 100], &targets, 2.2);
        assert!((logits2[101] - 14.0).abs() < 1e-5);
        assert!((logits2[200] - 0.0).abs() < 1e-5);

        // Once emitted contiguously: zero bias applied.
        let mut logits3 = vec![0.0f32; 256];
        apply_pointer_copy_bias(&mut logits3, &[50, 100, 101, 102, 51], &targets, 2.2);
        assert!(logits3.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn m138b_sample_next_token_dedups_rep_penalty() {
        let mut logits = vec![f32::NEG_INFINITY; 256];
        logits[40] = 2.0; // appears 3x in generated -> must divide by 1.25 ONCE (1.60), not 1.25^3 (1.024).
        logits[41] = 1.4; // unpenalized competitor -> 40 must still win!
        let empty = HashSet::new();
        let mut rng = 42u64;
        let pick = sample_next_token(
            &mut logits,
            &[40, 40, 40],
            &empty,
            &empty,
            &empty,
            0,
            &[],
            0.0,
            0.0,
            1.0,
            1.25,
            &mut rng,
        );
        assert_eq!(pick, 40, "rep_penalty must apply once per unique token");
        assert!((logits[40] - 1.6).abs() < 1e-5);
    }

    #[test]
    fn m138b_ban_word_bpe_variants_covers_leading_space_and_quote_and_respects_protected() {
        let bpe = RealizerBpeTokenizer::train_from_texts(&["sobre \"abbar\" abbar Abbar agua"], 512);
        let mut protected = HashSet::new();
        if let Some(&agua_id) = bpe.encode("agua").first() {
            protected.insert(agua_id);
        }
        let mut banned = HashSet::new();
        ban_word_bpe_variants(&bpe, "abbar", &protected, &mut banned);
        if let Some(&bare_id) = bpe.encode("abbar").first() {
            if bare_id >= 16 {
                assert!(banned.contains(&bare_id));
            }
        }
        if let Some(sp_id) = bpe.encode(" abbar").into_iter().find(|&id| {
            id >= 16
                && !bpe
                    .decode(&[id])
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .is_empty()
        }) {
            assert!(banned.contains(&sp_id));
        }
        for p in &protected {
            assert!(!banned.contains(p), "protected token {p} must never be banned");
        }
    }

    #[test]
    fn ban_emitted_word_tokens_catches_multi_subword_gibberish_and_skips_protected() {
        let bpe = RealizerBpeTokenizer::byte_only(384);
        let text = "No tengo información sobre \"abbar\".";
        let emitted = bpe.encode(text);
        let mut protected = HashSet::new();
        for id in bpe.encode("información") {
            if id >= 16 {
                protected.insert(id);
            }
        }
        let mut banned = HashSet::new();
        ban_emitted_word_tokens(&bpe, &emitted, "abbar", &protected, &mut banned);
        assert!(!banned.is_empty(), "must ban emitted byte/subword tokens of abbar");
        for id in bpe.encode("\" ") {
            assert!(!banned.contains(&id), "must never ban space or quote token {id}");
        }
    }
}
