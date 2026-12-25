//! Native Block-Masked-Diffusion Text Synthesizer (`TextVocoder`, `M57`, `R-090`/`R-091`/`R-078`).
//!
//! Pure-Rust `burn` `~19.3M`-parameter (`~73.8 MiB` FP32, `<= 100 MiB` extra Vulkan VRAM)
//! 6-layer bidirectional Block Masked Diffusion (`BD3-LM`, block size `B = 32`) synthesizer sitting
//! strictly downstream of `OutputRouterModule`:
//! - Cross-attends directly to all `16 × 512d` `JEPA-2 Core v3` working-memory slots +
//!   `LanguageTag` / `DiscourseIntent` / `AffectSnapshot` conditioning + up to `8` Plane-3
//!   verbatim span keys.
//! - Uses an explicit **Plane-3 Pointer-Copy Gate (`R-078`)** steering `[COPY_0]..[COPY_7]`
//!   so unseen proper names, numbers, dates, and identifiers copy verbatim with `100%` fidelity.
//! - Causal cross-block prefix (`0..P`) + bidirectional intra-block (`P..P+32`) attention mask
//!   supports arbitrary multi-paragraph continuation (`>= 96` tokens) with `8–12` parallel
//!   unmasking steps and confidence early exit (`<= 40 ms` per `32`-token block on Vulkan).

use std::path::Path;
use std::time::Instant;

use burn::nn::{
    Embedding, EmbeddingConfig, Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig,
};
use burn::prelude::*;
use burn::tensor::{Int, TensorData, activation};
use serde::{Deserialize, Serialize};

use crate::GroundingError;
use crate::bpe::{
    BPE_BOS_ID, BPE_BYTE_BASE_ID, BPE_COPY_BASE_ID, BPE_DEFAULT_VOCAB_SIZE, BPE_EOB_ID,
    BPE_EOS_ID, BPE_MASK_ID, BPE_MAX_COPY_SLOTS, BPE_PAD_ID, ByteBpeTokenizer,
};

pub const VOCODER_BLOCK_SIZE: usize = 32;
pub const VOCODER_MAX_PREFIX_BLOCKS: usize = 3;
pub const VOCODER_MAX_SEQ_LEN: usize = VOCODER_BLOCK_SIZE * (VOCODER_MAX_PREFIX_BLOCKS + 1); // 128
pub const VOCODER_MAX_SLOTS: usize = 16;
pub const VOCODER_COND_DIM: usize = 24;
pub const VOCODER_MAX_COPY_SLOTS: usize = BPE_MAX_COPY_SLOTS; // 8

/// Language index constants for [`build_vocoder_cond_vec`].
pub const VOCODER_LANG_EN: usize = 0;
pub const VOCODER_LANG_PT: usize = 1;
pub const VOCODER_LANG_CODE: usize = 2;
pub const VOCODER_LANG_OTHER: usize = 3;
pub const VOCODER_LANG_ES: usize = 4;
pub const VOCODER_LANG_DE: usize = 5;

/// Discourse intent index constants for [`build_vocoder_cond_vec`].
pub const VOCODER_INTENT_ANSWER: usize = 0;
pub const VOCODER_INTENT_STATEMENT: usize = 1;
pub const VOCODER_INTENT_ASK_CLARIFICATION: usize = 2;
pub const VOCODER_INTENT_EXPRESS_JOY: usize = 3;
pub const VOCODER_INTENT_EXPRESS_PAIN: usize = 4;
pub const VOCODER_INTENT_REPORT_FACT: usize = 5;
pub const VOCODER_INTENT_REFUSAL: usize = 6;
pub const VOCODER_INTENT_CODE: usize = 7;
pub const VOCODER_INTENT_NARRATIVE: usize = 8;
pub const VOCODER_INTENT_REPAIR: usize = 9;
pub const VOCODER_INTENT_FOLLOWUP: usize = 10;

/// Builds the fixed `[VOCODER_COND_DIM]` conditioning vector from language, discourse intent,
/// homeostatic Affect scalars, and epistemic dispersion.
#[allow(clippy::too_many_arguments)]
pub fn build_vocoder_cond_vec(
    lang_id: usize,
    intent_id: usize,
    affect_valence: f32,
    affect_arousal: f32,
    pain: f32,
    joy: f32,
    curiosity: f32,
    overload: f32,
    dispersion: f32,
) -> [f32; VOCODER_COND_DIM] {
    let mut out = [0.0f32; VOCODER_COND_DIM];
    match lang_id {
        VOCODER_LANG_EN | VOCODER_LANG_PT | VOCODER_LANG_CODE | VOCODER_LANG_OTHER => {
            out[lang_id] = 1.0;
        }
        VOCODER_LANG_ES => {
            out[VOCODER_LANG_OTHER] = 1.0;
            out[22] = 1.0;
        }
        VOCODER_LANG_DE => {
            out[VOCODER_LANG_OTHER] = 1.0;
            out[23] = 1.0;
        }
        _ => out[VOCODER_LANG_OTHER] = 1.0,
    }
    if intent_id <= 7 {
        out[4 + intent_id] = 1.0;
    } else if intent_id == VOCODER_INTENT_NARRATIVE {
        out[19] = 1.0;
    } else if intent_id == VOCODER_INTENT_REPAIR {
        out[20] = 1.0;
    } else if intent_id == VOCODER_INTENT_FOLLOWUP {
        out[21] = 1.0;
    } else {
        out[4 + 7] = 1.0;
    }
    let clamp_s = |v: f32| if v.is_finite() { v.clamp(-2.0, 2.0) } else { 0.0 };
    out[12] = clamp_s(affect_valence);
    out[13] = clamp_s(affect_arousal);
    out[14] = clamp_s(pain);
    out[15] = clamp_s(joy);
    out[16] = clamp_s(curiosity);
    out[17] = clamp_s(overload);
    out[18] = clamp_s(dispersion);
    out
}

/// Named sizing profiles for [`TextVocoder`] (`M57`–`M64`, `R-134`):
/// - `Compact19M`: `19.5M` (`74.4 MiB` FP32), preserved for `CodeVocoder` (`12/12` R1) & edge fallback.
/// - `Desktop60M`: `~59.95M` (`~228.7 MiB` FP32), pure power-of-2 `d=512, L=10, H=8, ff=2048, V=16384, seq=256`
///   for developer desktops (MacBook M-series & AMD Strix Halo MS-S1 Max).
/// - `DesktopLarge140M`: `~141.7M` (`~540 MiB` FP32), optional workstation scale-up (`d=768, L=12, H=12, ff=2560`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TextVocoderProfile {
    Compact19M,
    #[default]
    Desktop60M,
    DesktopLarge140M,
}

impl TextVocoderProfile {
    pub fn parse_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "compact" | "compact19m" | "19m" => Ok(Self::Compact19M),
            "desktop" | "desktop60m" | "60m" | "default" => Ok(Self::Desktop60M),
            "desktop-large" | "desktop_large" | "desktop140m" | "140m" | "large" => {
                Ok(Self::DesktopLarge140M)
            }
            other => Err(format!(
                "unknown TextVocoder profile '{other}' (expected compact|desktop|desktop-large)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Compact19M => "compact19m",
            Self::Desktop60M => "desktop60m",
            Self::DesktopLarge140M => "desktop140m",
        }
    }

    pub fn config_for_dim(self, slot_dim: usize) -> TextVocoderConfig {
        match self {
            Self::Compact19M => TextVocoderConfig::for_dim(slot_dim),
            Self::Desktop60M => TextVocoderConfig::desktop_60m(slot_dim),
            Self::DesktopLarge140M => TextVocoderConfig::desktop_large_140m(slot_dim),
        }
    }
}

/// Architecture configuration for [`TextVocoder`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextVocoderConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub block_size: usize,
    pub max_seq_len: usize,
    pub slot_dim: usize,
    pub max_slots: usize,
    pub cond_dim: usize,
    pub max_copy_slots: usize,
    /// Optional training lineage tag (e.g., `"childhood_m110"`, `"code_m115_permissive"`, `"m57_autoencoder"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_mode: Option<String>,
    /// Optional best held-out validation perplexity × 100 (integer for `Eq` compatibility).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_response_ppl_x100: Option<u32>,
}

impl TextVocoderConfig {
    /// Compact `512d` `TextVocoder` (`~19.5M` params, `~74.4 MiB` FP32 weights) — preserved for
    /// `CodeVocoder` (`M58b` `12/12` R1 `pass@1`) and legacy M57b checkpoints.
    pub fn for_dim(slot_dim: usize) -> Self {
        Self {
            vocab_size: BPE_DEFAULT_VOCAB_SIZE,
            d_model: 384,
            n_heads: 8,
            d_ff: 1_152,
            n_layers: 6,
            block_size: VOCODER_BLOCK_SIZE,
            max_seq_len: VOCODER_MAX_SEQ_LEN,
            slot_dim,
            max_slots: VOCODER_MAX_SLOTS,
            cond_dim: VOCODER_COND_DIM,
            max_copy_slots: VOCODER_MAX_COPY_SLOTS,
            training_mode: None,
            val_response_ppl_x100: None,
        }
    }

    /// Desktop-scale `512d` `TextVocoder` (`~59.95M` params, `~228.7 MiB` FP32, `M64`):
    /// pure power-of-2 tensor dimensions (`d=512, L=10, H=8, ff=2048, V=16_384, seq=256`) for
    /// peak `AMD rocWMMA` (MS-S1 Max) and `Apple Silicon Metal` (MacBook) throughput while
    /// keeping the `512d` cognitive hub 100% frozen.
    pub fn desktop_60m(slot_dim: usize) -> Self {
        Self {
            vocab_size: 16_384,
            d_model: 512,
            n_heads: 8,
            d_ff: 2_048,
            n_layers: 10,
            block_size: VOCODER_BLOCK_SIZE,
            max_seq_len: VOCODER_BLOCK_SIZE * 8, // 256 tokens (8 blocks)
            slot_dim,
            max_slots: VOCODER_MAX_SLOTS,
            cond_dim: VOCODER_COND_DIM,
            max_copy_slots: VOCODER_MAX_COPY_SLOTS,
            training_mode: None,
            val_response_ppl_x100: None,
        }
    }

    /// Workstation-scale `512d` `TextVocoder` (`~141.7M` params, `~540 MiB` FP32, `M64`):
    /// optional scale-up profile (`d=768, L=12, H=12, ff=2560, V=16_384, seq=256`).
    pub fn desktop_large_140m(slot_dim: usize) -> Self {
        Self {
            vocab_size: 16_384,
            d_model: 768,
            n_heads: 12,
            d_ff: 2_560,
            n_layers: 12,
            block_size: VOCODER_BLOCK_SIZE,
            max_seq_len: VOCODER_BLOCK_SIZE * 8, // 256 tokens (8 blocks)
            slot_dim,
            max_slots: VOCODER_MAX_SLOTS,
            cond_dim: VOCODER_COND_DIM,
            max_copy_slots: VOCODER_MAX_COPY_SLOTS,
            training_mode: None,
            val_response_ppl_x100: None,
        }
    }

    /// Sidecar metadata path (`<ckpt_stem>.meta.json`) recording exact architecture dimensions.
    pub fn meta_path_for_ckpt(ckpt_path: &Path) -> std::path::PathBuf {
        let mut os = ckpt_path.as_os_str().to_os_string();
        if let Some(stem) = ckpt_path.file_stem() {
            let mut p = ckpt_path.to_path_buf();
            p.set_file_name(format!("{}.meta.json", stem.to_string_lossy()));
            return p;
        }
        os.push(".meta.json");
        std::path::PathBuf::from(os)
    }

    /// Saves this `TextVocoderConfig` atomically alongside `ckpt_path` as `<stem>.meta.json`.
    pub fn save_meta_for_ckpt(&self, ckpt_path: &Path) -> Result<(), GroundingError> {
        let meta_path = Self::meta_path_for_ckpt(ckpt_path);
        if let Some(parent) = meta_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| GroundingError::Store(format!("meta mkdir failed: {e}")))?;
            }
        }
        let json = serde_json::to_vec_pretty(self)
            .map_err(|e| GroundingError::Store(format!("meta serialize failed: {e}")))?;
        let tmp = meta_path.with_extension("json.part");
        std::fs::write(&tmp, json)
            .map_err(|e| GroundingError::Store(format!("meta write failed: {e}")))?;
        std::fs::rename(&tmp, &meta_path)
            .map_err(|e| GroundingError::Store(format!("meta rename failed: {e}")))?;
        Ok(())
    }

    /// Loads `<stem>.meta.json` if present without falling back to defaults.
    pub fn load_meta_for_ckpt(ckpt_path: &Path) -> Option<Self> {
        let meta_path = Self::meta_path_for_ckpt(ckpt_path);
        let bytes = std::fs::read(&meta_path).ok()?;
        serde_json::from_slice::<Self>(&bytes).ok()
    }

    /// Fails closed when a `--warm-start` target architecture disagrees with an existing `.meta.json`.
    pub fn validate_warm_start_compat(&self, existing: &Self) -> Result<(), GroundingError> {
        let mut diffs = Vec::new();
        if self.block_size != existing.block_size {
            diffs.push(format!("block_size (cfg={} vs meta={})", self.block_size, existing.block_size));
        }
        if self.d_model != existing.d_model {
            diffs.push(format!("d_model (cfg={} vs meta={})", self.d_model, existing.d_model));
        }
        if self.n_layers != existing.n_layers {
            diffs.push(format!("n_layers (cfg={} vs meta={})", self.n_layers, existing.n_layers));
        }
        if self.n_heads != existing.n_heads {
            diffs.push(format!("n_heads (cfg={} vs meta={})", self.n_heads, existing.n_heads));
        }
        if self.d_ff != existing.d_ff {
            diffs.push(format!("d_ff (cfg={} vs meta={})", self.d_ff, existing.d_ff));
        }
        if self.vocab_size != existing.vocab_size {
            diffs.push(format!("vocab_size (cfg={} vs meta={})", self.vocab_size, existing.vocab_size));
        }
        if self.cond_dim != existing.cond_dim {
            diffs.push(format!("cond_dim (cfg={} vs meta={})", self.cond_dim, existing.cond_dim));
        }
        if !diffs.is_empty() {
            return Err(GroundingError::Store(format!(
                "warm-start metadata mismatch: {}; pass matching CLI flags or start fresh in a new --out-dir/--out-ckpt",
                diffs.join(", ")
            )));
        }
        Ok(())
    }

    /// Loads `<stem>.meta.json` if present, otherwise falls back to legacy `Compact19M`
    /// (`for_dim(slot_dim)`) with `vocab_size` applied — guaranteeing 100% backwards compatibility
    /// with `code_vocoder_512d.bpk` and legacy M57b checkpoints.
    pub fn load_or_default_for_ckpt(ckpt_path: &Path, slot_dim: usize, vocab_size: usize) -> Self {
        let meta_path = Self::meta_path_for_ckpt(ckpt_path);
        if meta_path.is_file() {
            if let Ok(bytes) = std::fs::read(&meta_path) {
                if let Ok(mut cfg) = serde_json::from_slice::<Self>(&bytes) {
                    if vocab_size > 0 {
                        cfg.vocab_size = vocab_size;
                    }
                    return cfg;
                }
            }
        }
        let mut cfg = Self::for_dim(slot_dim);
        if vocab_size > 0 {
            cfg.vocab_size = vocab_size;
        }
        cfg
    }

    /// Tiny configuration for fast CPU unit tests.
    pub fn tiny_for_test() -> Self {
        Self {
            vocab_size: 512,
            d_model: 64,
            n_heads: 4,
            d_ff: 128,
            n_layers: 2,
            block_size: 16,
            max_seq_len: 64,
            slot_dim: 64,
            max_slots: 8,
            cond_dim: VOCODER_COND_DIM,
            max_copy_slots: VOCODER_MAX_COPY_SLOTS,
            training_mode: None,
            val_response_ppl_x100: None,
        }
    }
}

impl Default for TextVocoderConfig {
    fn default() -> Self {
        Self::for_dim(neuroaxis_core::DEFAULT_CONCEPT_DIM)
    }
}

fn default_parallel_conf_threshold() -> f32 {
    0.94
}

fn default_remask_passes() -> usize {
    0
}

fn default_remask_conf_threshold() -> f32 {
    0.30
}

fn default_cfg_early_horizon_t() -> f32 {
    0.40
}

fn default_cfg_low_conf_threshold() -> f32 {
    0.65
}

/// Inference decoding configuration for parallel block unmasking (`BD3-LM` + `Fast-dLLM` + `ReMDM`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocoderDecodeConfig {
    /// Maximum number of `block_size`-token blocks to emit (`3`–`8` -> `96`–`256` tokens).
    pub max_blocks: usize,
    /// Parallel unmasking steps per block (`8`–`12`).
    pub denoise_steps: usize,
    /// If all remaining `[MASK]` positions exceed this probability, commit them and exit early.
    pub early_exit_conf: f32,
    /// Mild repetition penalty applied to already-unmasked tokens inside the current sequence.
    pub repetition_penalty: f32,
    /// Force emitting at least `min_blocks` before honoring `[EOS]`/`[EOB]` (for multi-block demos).
    pub min_blocks: usize,
    /// Optional boost added to active Plane-3 `[COPY_k]` tokens when the copy gate fires.
    pub copy_gate_boost: f32,
    /// `Fast-dLLM` (`R-133`/`R-134`) confidence-threshold parallel commit: when `> 0.0`, commit
    /// all masked positions with `p1 >= parallel_conf_threshold` in parallel, falling back to
    /// conservative top-margin sequential commit (`1`–`2` tokens) to suppress product-of-marginals
    /// independence errors.
    #[serde(default = "default_parallel_conf_threshold")]
    pub parallel_conf_threshold: f32,
    /// `ReMDM` (`R-132`) low-confidence remasking refinement passes after initial block unmasking
    /// (`0` disables remasking).
    #[serde(default = "default_remask_passes")]
    pub remask_passes: usize,
    /// Positions with commit confidence below this threshold are eligible for `ReMDM` remasking.
    #[serde(default = "default_remask_conf_threshold")]
    pub remask_conf_threshold: f32,
    /// M86 (`R-176` CDC + `R-132` ReMDM): maximum localized proposal-validation remask rounds
    /// after initial block unmasking (`0` disables proposal-guided remasking).
    #[serde(default)]
    pub proposal_remask_rounds: usize,
    /// M111 (`R-267`/`R-268`): Classifier-free guidance scale (`0.0` disables CFG).
    #[serde(default)]
    pub cfg_scale: f32,
    /// M111 (`R-267`): Early-horizon threshold; CFG is active when `noise_t >= cfg_early_horizon_t`.
    #[serde(default = "default_cfg_early_horizon_t")]
    pub cfg_early_horizon_t: f32,
    /// M111 (`R-268`): Dynamic low-confidence gating threshold for adaptive CFG.
    #[serde(default = "default_cfg_low_conf_threshold")]
    pub cfg_low_conf_threshold: f32,
    /// M111: Deterministic seeded Gumbel sampling temperature (`0.0` = greedy).
    #[serde(default)]
    pub temperature: f32,
    /// M111: Seed for deterministic Gumbel sampling across `K=3` free drafts.
    #[serde(default)]
    pub sample_seed: u64,
    /// M111: Optional prior clause token IDs prepended as causal prefix (stripped from output).
    #[serde(default)]
    pub prefix_tokens: Vec<u16>,
    /// M111 (`R-254`): When `true`, `ReMDM` remasking allows unemitted active `Plane-3` `[COPY_k]` tokens.
    #[serde(default)]
    pub remask_allow_unemitted_copy: bool,
    /// M115 (`CODE-4`): When `true`, already-emitted `Plane-3` `[COPY_k]` tokens are NOT penalized
    /// (essential for code where declared variable names like `val`, `lo`, `hi` repeat across lines).
    #[serde(default)]
    pub allow_copy_reuse: bool,
}

impl Default for VocoderDecodeConfig {
    fn default() -> Self {
        Self {
            max_blocks: 3,
            denoise_steps: 8,
            early_exit_conf: 0.82,
            repetition_penalty: 1.15,
            min_blocks: 1,
            copy_gate_boost: 1.25,
            parallel_conf_threshold: default_parallel_conf_threshold(),
            remask_passes: default_remask_passes(),
            remask_conf_threshold: default_remask_conf_threshold(),
            proposal_remask_rounds: 0,
            cfg_scale: 0.0,
            cfg_early_horizon_t: default_cfg_early_horizon_t(),
            cfg_low_conf_threshold: default_cfg_low_conf_threshold(),
            temperature: 0.0,
            sample_seed: 0,
            prefix_tokens: Vec::new(),
            remask_allow_unemitted_copy: false,
            allow_copy_reuse: false,
        }
    }
}

/// Output and timing/confidence diagnostics returned by [`TextVocoder::generate_blocks`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocoderDecodeResult {
    pub text: String,
    pub token_ids: Vec<u16>,
    pub blocks_generated: usize,
    pub total_denoise_steps: usize,
    pub mean_block_ms: f32,
    pub total_ms: f32,
    pub mean_confidence: f32,
    pub copy_hits: usize,
    pub all_finite: bool,
    /// For AST-hole inpainting: index inside `hole_positions` with lowest commit confidence
    /// (used to focus Active Inference compiler-guided repair on the model's most uncertain token).
    #[serde(default)]
    pub weakest_hole_idx: Option<usize>,
    /// Number of token revisions accepted during `ReMDM` (`R-132`) low-confidence remasking passes.
    #[serde(default)]
    pub remask_revisions: usize,
    /// Number of CDC-style localized proposal-validation remask rounds executed (`M86`).
    #[serde(default)]
    pub proposal_remask_rounds_used: usize,
    /// Total hole token positions remasked due to `ProposalValidator` invalid spans (`M86`).
    #[serde(default)]
    pub proposal_remasked_tokens: usize,
    /// Whether the final decoded proposal had `0` invalid spans under the active `ProposalValidator`
    /// (always `true` when no validator is configured).
    #[serde(default)]
    pub proposal_valid: bool,
}

/// Pre-LN Block-Diffusion Transformer layer:
/// 1. `BD3-LM` Self-Attention (causal prefix `0..P`, bidirectional active block `P..P+B`)
/// 2. Cross-Attention to `[JEPA slots | Cond | Plane-3 Copy Keys]`
/// 3. GELU FFN
#[derive(Module, Debug)]
struct BlockDiffusionLayer {
    norm1: LayerNorm,
    qkv: Linear,
    out_proj: Linear,
    norm_cross: LayerNorm,
    cross_q: Linear,
    cross_kv: Linear,
    cross_out: Linear,
    norm2: LayerNorm,
    ff1: Linear,
    ff2: Linear,
    d_model: usize,
    n_heads: usize,
}

struct PreparedLayerCrossKv {
    k_t: Tensor<4>, // [B, H, hd, M] (pre-transposed for direct cq.matmul(k_t))
    v: Tensor<4>,   // [B, H, M, hd]
}

/// Cached causal prefix `(K, V)` per layer (`BD3-LM` `R-091`): mathematically invariant across
/// all parallel denoising steps of the active block because prefix tokens never attend forward.
struct CachedPrefixKv {
    k: Tensor<4>, // [B, H, prefix_len, hd]
    v: Tensor<4>, // [B, H, prefix_len, hd]
}

impl BlockDiffusionLayer {
    fn new(d_model: usize, n_heads: usize, d_ff: usize, device: &Device) -> Self {
        Self {
            norm1: LayerNormConfig::new(d_model).init(device),
            qkv: LinearConfig::new(d_model, d_model * 3).init(device),
            out_proj: LinearConfig::new(d_model, d_model).init(device),
            norm_cross: LayerNormConfig::new(d_model).init(device),
            cross_q: LinearConfig::new(d_model, d_model).init(device),
            cross_kv: LinearConfig::new(d_model, d_model * 2).init(device),
            cross_out: LinearConfig::new(d_model, d_model).init(device),
            norm2: LayerNormConfig::new(d_model).init(device),
            ff1: LinearConfig::new(d_model, d_ff).init(device),
            ff2: LinearConfig::new(d_ff, d_model).init(device),
            d_model,
            n_heads,
        }
    }

    fn prepare_cross_kv(&self, memory: &Tensor<3>) -> PreparedLayerCrossKv {
        let [b, m, d] = memory.dims();
        let nh = self.n_heads;
        let hd = d / nh;
        let ckv = self.cross_kv.forward(memory.clone());
        let ck = ckv
            .clone()
            .slice([0..b, 0..m, 0..d])
            .reshape([b, m, nh, hd])
            .swap_dims(1, 2)
            .swap_dims(2, 3);
        let cv = ckv
            .slice([0..b, 0..m, d..(2 * d)])
            .reshape([b, m, nh, hd])
            .swap_dims(1, 2);
        PreparedLayerCrossKv { k_t: ck, v: cv }
    }

    fn forward_with_cross_kv(
        &self,
        x: Tensor<3>,
        self_bias_4d: &Tensor<4>,
        cross_kv: &PreparedLayerCrossKv,
        mem_bias_4d: &Tensor<4>,
    ) -> Tensor<3> {
        let [b, l, d] = x.dims();
        let nh = self.n_heads;
        let hd = d / nh;
        let scale = 1.0f32 / (hd as f32).sqrt();

        // 1. BD3-LM Self-Attention
        let h1 = self.norm1.forward(x.clone());
        let qkv = self.qkv.forward(h1);
        let q = qkv
            .clone()
            .slice([0..b, 0..l, 0..d])
            .reshape([b, l, nh, hd])
            .swap_dims(1, 2);
        let k = qkv
            .clone()
            .slice([0..b, 0..l, d..(2 * d)])
            .reshape([b, l, nh, hd])
            .swap_dims(1, 2);
        let v = qkv
            .slice([0..b, 0..l, (2 * d)..(3 * d)])
            .reshape([b, l, nh, hd])
            .swap_dims(1, 2);
        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale) + self_bias_4d.clone();
        let attn = activation::softmax(scores, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, l, d]);
        let x = x + self.out_proj.forward(ctx);

        // 2. Cross-Attention using precomputed per-layer (K^T, V)
        let hc = self.norm_cross.forward(x.clone());
        let cq = self
            .cross_q
            .forward(hc)
            .reshape([b, l, nh, hd])
            .swap_dims(1, 2);
        let cscores = cq.matmul(cross_kv.k_t.clone()).mul_scalar(scale) + mem_bias_4d.clone();
        let cattn = activation::softmax(cscores, 3);
        let cctx = cattn
            .matmul(cross_kv.v.clone())
            .swap_dims(1, 2)
            .reshape([b, l, d]);
        let x = x + self.cross_out.forward(cctx);

        // 3. FFN
        let h2 = self.norm2.forward(x.clone());
        let ff = self.ff2.forward(activation::gelu(self.ff1.forward(h2)));
        x + ff
    }

    fn forward_prefix_and_cache(
        &self,
        x_pref: Tensor<3>,
        pref_causal_bias: &Tensor<4>,
        cross_kv: &PreparedLayerCrossKv,
        mem_bias_4d: &Tensor<4>,
    ) -> (Tensor<3>, CachedPrefixKv) {
        let [b, p, d] = x_pref.dims();
        let nh = self.n_heads;
        let hd = d / nh;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let h1 = self.norm1.forward(x_pref.clone());
        let qkv = self.qkv.forward(h1);
        let q = qkv
            .clone()
            .slice([0..b, 0..p, 0..d])
            .reshape([b, p, nh, hd])
            .swap_dims(1, 2);
        let k = qkv
            .clone()
            .slice([0..b, 0..p, d..(2 * d)])
            .reshape([b, p, nh, hd])
            .swap_dims(1, 2);
        let v = qkv
            .slice([0..b, 0..p, (2 * d)..(3 * d)])
            .reshape([b, p, nh, hd])
            .swap_dims(1, 2);
        let scores = q.matmul(k.clone().swap_dims(2, 3)).mul_scalar(scale) + pref_causal_bias.clone();
        let attn = activation::softmax(scores, 3);
        let ctx = attn.matmul(v.clone()).swap_dims(1, 2).reshape([b, p, d]);
        let x = x_pref + self.out_proj.forward(ctx);

        let hc = self.norm_cross.forward(x.clone());
        let cq = self
            .cross_q
            .forward(hc)
            .reshape([b, p, nh, hd])
            .swap_dims(1, 2);
        let cscores = cq.matmul(cross_kv.k_t.clone()).mul_scalar(scale) + mem_bias_4d.clone();
        let cattn = activation::softmax(cscores, 3);
        let cctx = cattn
            .matmul(cross_kv.v.clone())
            .swap_dims(1, 2)
            .reshape([b, p, d]);
        let x = x + self.cross_out.forward(cctx);

        let h2 = self.norm2.forward(x.clone());
        let ff = self.ff2.forward(activation::gelu(self.ff1.forward(h2)));
        (x + ff, CachedPrefixKv { k, v })
    }

    fn forward_active_with_prefix_kv(
        &self,
        x_blk: Tensor<3>,
        pref_kv: Option<&CachedPrefixKv>,
        cross_kv: &PreparedLayerCrossKv,
        mem_bias_4d: &Tensor<4>,
    ) -> Tensor<3> {
        let [b, l, d] = x_blk.dims();
        let nh = self.n_heads;
        let hd = d / nh;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let h1 = self.norm1.forward(x_blk.clone());
        let qkv = self.qkv.forward(h1);
        let q = qkv
            .clone()
            .slice([0..b, 0..l, 0..d])
            .reshape([b, l, nh, hd])
            .swap_dims(1, 2);
        let k = qkv
            .clone()
            .slice([0..b, 0..l, d..(2 * d)])
            .reshape([b, l, nh, hd])
            .swap_dims(1, 2);
        let v = qkv
            .slice([0..b, 0..l, (2 * d)..(3 * d)])
            .reshape([b, l, nh, hd])
            .swap_dims(1, 2);
        let (full_k, full_v) = if let Some(pkv) = pref_kv {
            (
                Tensor::cat(vec![pkv.k.clone(), k], 2),
                Tensor::cat(vec![pkv.v.clone(), v], 2),
            )
        } else {
            (k, v)
        };
        // Active block tokens attend bidirectionally to ALL [prefix | active] with ZERO bias tensor!
        let scores = q.matmul(full_k.swap_dims(2, 3)).mul_scalar(scale);
        let attn = activation::softmax(scores, 3);
        let ctx = attn.matmul(full_v).swap_dims(1, 2).reshape([b, l, d]);
        let x = x_blk + self.out_proj.forward(ctx);

        let hc = self.norm_cross.forward(x.clone());
        let cq = self
            .cross_q
            .forward(hc)
            .reshape([b, l, nh, hd])
            .swap_dims(1, 2);
        let cscores = cq.matmul(cross_kv.k_t.clone()).mul_scalar(scale) + mem_bias_4d.clone();
        let cattn = activation::softmax(cscores, 3);
        let cctx = cattn
            .matmul(cross_kv.v.clone())
            .swap_dims(1, 2)
            .reshape([b, l, d]);
        let x = x + self.cross_out.forward(cctx);

        let h2 = self.norm2.forward(x.clone());
        let ff = self.ff2.forward(activation::gelu(self.ff1.forward(h2)));
        x + ff
    }

    fn forward(
        &self,
        x: Tensor<3>,
        self_bias_4d: &Tensor<4>,
        memory: &Tensor<3>,
        mem_bias_4d: &Tensor<4>,
    ) -> Tensor<3> {
        let kv = self.prepare_cross_kv(memory);
        self.forward_with_cross_kv(x, self_bias_4d, &kv, mem_bias_4d)
    }
}

/// Native pure-Rust `BD3-LM` Block-Masked-Diffusion Text Synthesizer with Plane-3 Pointer-Copy.
#[derive(Module, Debug)]
pub struct TextVocoder {
    token_embed: Embedding,
    pos_embed: Embedding,
    time_fc1: Linear,
    time_fc2: Linear,
    slot_proj: Linear,
    slot_norm: LayerNorm,
    cond_proj: Linear,
    cond_norm: LayerNorm,
    copy_key_proj: Linear,
    copy_key_norm: LayerNorm,
    layers: Vec<BlockDiffusionLayer>,
    final_norm: LayerNorm,
    lm_head: Linear,
    copy_gate: Linear,
    copy_q: Linear,
    vocab_size: usize,
    d_model: usize,
    block_size: usize,
    max_seq_len: usize,
    slot_dim: usize,
    max_slots: usize,
    max_copy_slots: usize,
}

fn sinusoidal_time_embedding(t_vals: &[f32], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; t_vals.len() * dim];
    for (bi, &t) in t_vals.iter().enumerate() {
        let off = bi * dim;
        for j in 0..half {
            let freq = (-(j as f32) * (10_000.0f32).ln() / (half.max(1) as f32)).exp();
            let angle = t * 100.0 * freq;
            out[off + 2 * j] = angle.sin();
            out[off + 2 * j + 1] = angle.cos();
        }
    }
    out
}

/// Pre-uploaded static `(pos_t, blk_mask_t, self_bias_4d)` tensors for a single
/// `(total_len, prefix_len)` `BD3-LM` training bucket so trainers upload them once per bucket
/// instead of re-allocating and copying 3 host→GPU tensors on every minibatch.
#[derive(Clone, Debug)]
pub struct VocoderBucketMasks {
    pub total_len: usize,
    pub prefix_len: usize,
    pub pos_t: Tensor<2, Int>,
    pub blk_mask_t: Tensor<3>,
    pub self_bias_4d: Tensor<4>,
}

impl VocoderBucketMasks {
    pub fn new(total_len: usize, prefix_len: usize, device: &Device) -> Self {
        let pos_idx: Vec<i32> = (0..total_len as i32).collect();
        let pos_t = Tensor::<2, Int>::from_data(TensorData::new(pos_idx, [1, total_len]), device);
        let mut blk_mask_v = vec![0.0f32; total_len];
        for flag in blk_mask_v.iter_mut().skip(prefix_len) {
            *flag = 1.0;
        }
        let blk_mask_t =
            Tensor::<3>::from_data(TensorData::new(blk_mask_v, [1, total_len, 1]), device);
        let self_bias_4d = build_bd3_self_attn_bias(total_len, prefix_len, device);
        Self {
            total_len,
            prefix_len,
            pos_t,
            blk_mask_t,
            self_bias_4d,
        }
    }
}

/// Builds the `[1, 1, L, L]` `BD3-LM` attention bias:
/// - Prefix tokens (`0..prefix_len`) attend causally within `0..prefix_len` ONLY (never seeing
///   the noisy active block).
/// - Active block tokens (`prefix_len..L`) attend bidirectionally to ALL tokens `0..L`.
fn build_bd3_self_attn_bias(total_len: usize, prefix_len: usize, device: &Device) -> Tensor<4> {
    let p = prefix_len.min(total_len);
    let mut flat = vec![0.0f32; total_len * total_len];
    for q in 0..p {
        for k in (q + 1)..total_len {
            flat[q * total_len + k] = -1.0e4;
        }
    }
    Tensor::<4>::from_data(TensorData::new(flat, [1, 1, total_len, total_len]), device)
}

impl TextVocoder {
    pub fn new(cfg: &TextVocoderConfig, device: &Device) -> Self {
        let d = cfg.d_model;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(BlockDiffusionLayer::new(d, cfg.n_heads, cfg.d_ff, device));
        }
        Self {
            token_embed: EmbeddingConfig::new(cfg.vocab_size, d)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
            pos_embed: EmbeddingConfig::new(cfg.max_seq_len, d)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
            time_fc1: LinearConfig::new(64, d).init(device),
            time_fc2: LinearConfig::new(d, d).init(device),
            slot_proj: LinearConfig::new(cfg.slot_dim, d).init(device),
            slot_norm: LayerNormConfig::new(d).init(device),
            cond_proj: LinearConfig::new(cfg.cond_dim, d).init(device),
            cond_norm: LayerNormConfig::new(d).init(device),
            copy_key_proj: LinearConfig::new(cfg.slot_dim, d).init(device),
            copy_key_norm: LayerNormConfig::new(d).init(device),
            layers,
            final_norm: LayerNormConfig::new(d).init(device),
            lm_head: LinearConfig::new(d, cfg.vocab_size).init(device),
            copy_gate: LinearConfig::new(d, 1).init(device),
            copy_q: LinearConfig::new(d, d).init(device),
            vocab_size: cfg.vocab_size,
            d_model: d,
            block_size: cfg.block_size,
            max_seq_len: cfg.max_seq_len,
            slot_dim: cfg.slot_dim,
            max_slots: cfg.max_slots,
            max_copy_slots: cfg.max_copy_slots,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn slot_dim(&self) -> usize {
        self.slot_dim
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn max_copy_slots(&self) -> usize {
        self.max_copy_slots
    }

    /// Exact trainable parameter count.
    pub fn param_count(&self) -> usize {
        let d = self.d_model;
        let v = self.vocab_size;
        let ff = self.layers.first().map_or(d * 3, |l| l.ff1.weight.dims()[1]);
        let n_l = self.layers.len();
        let emb = v * d + self.max_seq_len * d;
        let time = 64 * d + d + d * d + d;
        let proj = self.slot_dim * d + d + 2 * d
            + VOCODER_COND_DIM * d + d + 2 * d
            + self.slot_dim * d + d + 2 * d;
        let per_layer = (d * 3 * d + 3 * d)
            + (d * d + d)
            + (d * d + d)
            + (d * 2 * d + 2 * d)
            + (d * d + d)
            + (d * ff + ff)
            + (ff * d + d)
            + 6 * d;
        let head = 2 * d + (d * v + v) + (d + 1) + (d * d + d);
        emb + time + proj + n_l * per_layer + head
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_memory(
        &self,
        slots: Tensor<3>,
        slot_mask: Tensor<2>,
        cond: Tensor<2>,
        copy_keys: Tensor<3>,
        copy_mask: Tensor<2>,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<4>, Tensor<3>) {
        let b = slots.dims()[0];
        let device = slots.device();
        let s_mem = self.slot_norm.forward(self.slot_proj.forward(slots));
        let c_mem = self
            .cond_norm
            .forward(self.cond_proj.forward(cond))
            .reshape([b, 1, self.d_model]);
        let cp_mem = self
            .copy_key_norm
            .forward(self.copy_key_proj.forward(copy_keys));
        let memory = Tensor::cat(vec![s_mem, c_mem.clone(), cp_mem.clone()], 1);

        let ones_cond = Tensor::<2>::ones([b, 1], &device);
        let full_mem_mask = Tensor::cat(vec![slot_mask, ones_cond, copy_mask.clone()], 1);
        let m_len = full_mem_mask.dims()[1];
        let mem_bias_4d = (full_mem_mask.neg() + 1.0)
            .mul_scalar(-1.0e4)
            .reshape([b, 1, 1, m_len]);
        let copy_bias = (copy_mask.neg() + 1.0)
            .mul_scalar(-1.0e4)
            .reshape([b, 1, self.max_copy_slots]);
        (memory, c_mem, cp_mem, mem_bias_4d, copy_bias)
    }

    #[allow(clippy::too_many_arguments)]
    fn append_block_to_prefix_kvs(
        &self,
        block_ids: &[u16],
        pos_start: usize,
        prev_kvs: Option<&[CachedPrefixKv]>,
        layer_kvs: &[PreparedLayerCrossKv],
        mem_bias_4d: &Tensor<4>,
        adapter: Option<&TextVocoderLangAdapter>,
        device: &Device,
    ) -> Vec<CachedPrefixKv> {
        let b = mem_bias_4d.dims()[0];
        let p = block_ids.len();
        let blk_i32: Vec<i32> = block_ids.iter().map(|&id| id as i32).collect();
        let blk_t = Tensor::<2, Int>::from_data(TensorData::new(blk_i32, [1, p]), device);
        let blk_t = if b > 1 { blk_t.repeat_dim(0, b) } else { blk_t };
        let pos_idx: Vec<i32> = (pos_start as i32..(pos_start + p) as i32).collect();
        let pos_t = Tensor::<2, Int>::from_data(TensorData::new(pos_idx, [1, p]), device);
        let mut h = self.token_embed.forward(blk_t) + self.pos_embed.forward(pos_t);
        if let Some(adp) = adapter {
            h = h.clone() + adp.emb_residual(h);
        }
        let causal_bias = build_bd3_self_attn_bias(p, p, device);

        let mut next_kvs = Vec::with_capacity(self.layers.len());
        for (li, (layer, ckv)) in self.layers.iter().zip(layer_kvs.iter()).enumerate() {
            let prev = prev_kvs.and_then(|v| v.get(li));
            let (next_h, new_kv) = if let Some(pkv) = prev {
                // Attend causally within the new block and fully to all previous prefix KVs.
                let [b, l, d] = h.dims();
                let nh = layer.n_heads;
                let hd = d / nh;
                let scale = 1.0f32 / (hd as f32).sqrt();
                let prev_len = pkv.k.dims()[2];
                let h1 = layer.norm1.forward(h.clone());
                let qkv = layer.qkv.forward(h1);
                let q = qkv
                    .clone()
                    .slice([0..b, 0..l, 0..d])
                    .reshape([b, l, nh, hd])
                    .swap_dims(1, 2);
                let k = qkv
                    .clone()
                    .slice([0..b, 0..l, d..(2 * d)])
                    .reshape([b, l, nh, hd])
                    .swap_dims(1, 2);
                let v = qkv
                    .slice([0..b, 0..l, (2 * d)..(3 * d)])
                    .reshape([b, l, nh, hd])
                    .swap_dims(1, 2);
                let full_k = Tensor::cat(vec![pkv.k.clone(), k], 2);
                let full_v = Tensor::cat(vec![pkv.v.clone(), v], 2);
                let zeros_prev = Tensor::<4>::zeros([1, 1, l, prev_len], device);
                let full_bias = Tensor::cat(vec![zeros_prev, causal_bias.clone()], 3);
                let scores = q.matmul(full_k.clone().swap_dims(2, 3)).mul_scalar(scale) + full_bias;
                let attn = activation::softmax(scores, 3);
                let ctx = attn.matmul(full_v.clone()).swap_dims(1, 2).reshape([b, l, d]);
                let x = h + layer.out_proj.forward(ctx);

                let hc = layer.norm_cross.forward(x.clone());
                let cq = layer
                    .cross_q
                    .forward(hc)
                    .reshape([b, l, nh, hd])
                    .swap_dims(1, 2);
                let cscores = cq.matmul(ckv.k_t.clone()).mul_scalar(scale) + mem_bias_4d.clone();
                let cattn = activation::softmax(cscores, 3);
                let cctx = cattn.matmul(ckv.v.clone()).swap_dims(1, 2).reshape([b, l, d]);
                let x = x + layer.cross_out.forward(cctx);

                let h2 = layer.norm2.forward(x.clone());
                let ff = layer.ff2.forward(activation::gelu(layer.ff1.forward(h2)));
                (x + ff, CachedPrefixKv { k: full_k, v: full_v })
            } else {
                layer.forward_prefix_and_cache(h, &causal_bias, ckv, mem_bias_4d)
            };
            h = if let Some(la) = adapter.and_then(|a| a.layers.get(li)) {
                la.apply_residual(next_h)
            } else {
                next_h
            };
            next_kvs.push(new_kv);
        }
        next_kvs
    }

    fn cache_prefix_kvs(
        &self,
        prefix_ids: &[u16],
        layer_kvs: &[PreparedLayerCrossKv],
        mem_bias_4d: &Tensor<4>,
        adapter: Option<&TextVocoderLangAdapter>,
        device: &Device,
    ) -> Vec<CachedPrefixKv> {
        let b = mem_bias_4d.dims()[0];
        let p = prefix_ids.len();
        let pref_i32: Vec<i32> = prefix_ids.iter().map(|&id| id as i32).collect();
        let pref_t = Tensor::<2, Int>::from_data(TensorData::new(pref_i32, [1, p]), device);
        let pref_t = if b > 1 {
            pref_t.repeat_dim(0, b)
        } else {
            pref_t
        };
        let pos_idx: Vec<i32> = (0..p as i32).collect();
        let pos_t = Tensor::<2, Int>::from_data(TensorData::new(pos_idx, [1, p]), device);
        let mut h = self.token_embed.forward(pref_t) + self.pos_embed.forward(pos_t);
        if let Some(adp) = adapter {
            h = h.clone() + adp.emb_residual(h);
        }
        let causal_bias = build_bd3_self_attn_bias(p, p, device);

        let mut cached = Vec::with_capacity(self.layers.len());
        for (li, (layer, ckv)) in self.layers.iter().zip(layer_kvs.iter()).enumerate() {
            let (next_h, pkv) = layer.forward_prefix_and_cache(h, &causal_bias, ckv, mem_bias_4d);
            h = if let Some(la) = adapter.and_then(|a| a.layers.get(li)) {
                la.apply_residual(next_h)
            } else {
                next_h
            };
            cached.push(pkv);
        }
        cached
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_active_block_cached(
        &self,
        active_ids: Tensor<2, Int>,
        pos_blk: &Tensor<3>,
        c_mem: &Tensor<3>,
        prefix_kvs: Option<&[CachedPrefixKv]>,
        layer_kvs: &[PreparedLayerCrossKv],
        cp_mem_t: Option<&Tensor<3>>,
        mem_bias_4d: &Tensor<4>,
        copy_bias: Option<&Tensor<3>>,
        noise_t_vals: &[f32],
        adapter: Option<&TextVocoderLangAdapter>,
    ) -> (Tensor<3>, Option<(Tensor<3>, Tensor<3>)>) {
        let b = active_ids.dims()[0];
        let device = active_ids.device();

        let tok_e = self.token_embed.forward(active_ids);
        let mut base_h = tok_e + pos_blk.clone();
        if let Some(adp) = adapter {
            base_h = base_h.clone() + adp.emb_residual(base_h);
        }
        let t_sin = sinusoidal_time_embedding(noise_t_vals, 64);
        let t_in = Tensor::<2>::from_data(TensorData::new(t_sin, [b, 64]), &device);
        let t_emb = self
            .time_fc2
            .forward(activation::gelu(self.time_fc1.forward(t_in)))
            .reshape([b, 1, self.d_model]);
        let mut h = base_h + t_emb + c_mem.clone();

        for (li, (layer, ckv)) in self.layers.iter().zip(layer_kvs.iter()).enumerate() {
            let pkv = prefix_kvs.and_then(|v| v.get(li));
            h = layer.forward_active_with_prefix_kv(h, pkv, ckv, mem_bias_4d);
            if let Some(la) = adapter.and_then(|a| a.layers.get(li)) {
                h = la.apply_residual(h);
            }
        }
        let h_blk = self.final_norm.forward(h);

        let vocab_logits = self.forward_lm_head_with_adapter(h_blk.clone(), adapter);
        let copy_out = if let (Some(cp_t), Some(cb)) = (cp_mem_t, copy_bias) {
            // When CFG runs batched `[2, blk]` while `cp_mem_t` is `[1, ...]`, only compute copy
            // logits for the conditional branch (batch index 0).
            let h_copy = if b > 1 && cp_t.dims()[0] == 1 {
                let l = h_blk.dims()[1];
                h_blk.slice([0..1, 0..l, 0..self.d_model])
            } else {
                h_blk
            };
            let copy_gate_logits = self.copy_gate.forward(h_copy.clone());
            let q_copy = self.copy_q.forward(h_copy);
            let scale = 1.0f32 / (self.d_model as f32).sqrt();
            let copy_slot_logits = q_copy.matmul(cp_t.clone()).mul_scalar(scale) + cb.clone();
            Some((copy_gate_logits, copy_slot_logits))
        } else {
            None
        };
        (vocab_logits, copy_out)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_block_backbone_prepared(
        &self,
        seq_ids: Tensor<2, Int>,
        prefix_len: usize,
        pos_e: &Tensor<3>,
        blk_mask_t: &Tensor<3>,
        self_bias_4d: &Tensor<4>,
        memory: &Tensor<3>,
        c_mem: &Tensor<3>,
        cp_mem: &Tensor<3>,
        mem_bias_4d: &Tensor<4>,
        copy_bias: &Tensor<3>,
        noise_t_vals: &[f32],
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let [b, total_len] = seq_ids.dims();
        let device = seq_ids.device();

        let tok_e = self.token_embed.forward(seq_ids);
        let t_sin = sinusoidal_time_embedding(noise_t_vals, 64);
        let t_in = Tensor::<2>::from_data(TensorData::new(t_sin, [b, 64]), &device);
        let t_emb = self
            .time_fc2
            .forward(activation::gelu(self.time_fc1.forward(t_in)))
            .reshape([b, 1, self.d_model]);
        let mut h = tok_e + pos_e.clone() + (t_emb + c_mem.clone()) * blk_mask_t.clone();

        for layer in &self.layers {
            h = layer.forward(h, self_bias_4d, memory, mem_bias_4d);
        }
        let h_blk = self
            .final_norm
            .forward(h.slice([0..b, prefix_len..total_len, 0..self.d_model]));

        let copy_gate_logits = self.copy_gate.forward(h_blk.clone());
        let q_copy = self.copy_q.forward(h_blk.clone());
        let scale = 1.0f32 / (self.d_model as f32).sqrt();
        let copy_slot_logits =
            q_copy.matmul(cp_mem.clone().swap_dims(1, 2)).mul_scalar(scale) + copy_bias.clone();
        (h_blk, copy_gate_logits, copy_slot_logits)
    }

    /// Pre-uploaded static `(pos_t, blk_mask_t, self_bias_4d)` variant of
    /// [`Self::forward_block_backbone`], avoiding 3 host→GPU `from_data` transfers on every
    /// training step for fixed `(total_len, prefix_len)` buckets.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block_backbone_cached(
        &self,
        seq_ids: Tensor<2, Int>,
        masks: &VocoderBucketMasks,
        slots: Tensor<3>,
        slot_mask: Tensor<2>,
        cond: Tensor<2>,
        copy_keys: Tensor<3>,
        copy_mask: Tensor<2>,
        noise_t_vals: &[f32],
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let pos_e = self.pos_embed.forward(masks.pos_t.clone());
        let (memory, c_mem, cp_mem, mem_bias_4d, copy_bias) =
            self.prepare_memory(slots, slot_mask, cond, copy_keys, copy_mask);
        self.forward_block_backbone_prepared(
            seq_ids,
            masks.prefix_len,
            &pos_e,
            &masks.blk_mask_t,
            &masks.self_bias_4d,
            &memory,
            &c_mem,
            &cp_mem,
            &mem_bias_4d,
            &copy_bias,
            noise_t_vals,
        )
    }

    /// Runs the 6-layer `BD3-LM` backbone and copy heads, returning `(h_blk [B, blk, d], copy_gate, copy_slot)`.
    /// Callers can apply [`Self::forward_lm_head`] or [`Self::forward_lm_head_2d`] on only masked positions.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block_backbone(
        &self,
        seq_ids: Tensor<2, Int>,
        prefix_len: usize,
        slots: Tensor<3>,
        slot_mask: Tensor<2>,
        cond: Tensor<2>,
        copy_keys: Tensor<3>,
        copy_mask: Tensor<2>,
        noise_t_vals: &[f32],
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let total_len = seq_ids.dims()[1];
        let device = seq_ids.device();
        let masks = VocoderBucketMasks::new(total_len, prefix_len, &device);
        self.forward_block_backbone_cached(
            seq_ids,
            &masks,
            slots,
            slot_mask,
            cond,
            copy_keys,
            copy_mask,
            noise_t_vals,
        )
    }

    /// Projects `[B, blk, d]` backbone hidden states to `[B, blk, vocab_size]` logits.
    pub fn forward_lm_head(&self, h_blk: Tensor<3>) -> Tensor<3> {
        self.lm_head.forward(h_blk)
    }

    /// Projects `[N_masked, d]` selected hidden states to `[N_masked, vocab_size]` logits.
    pub fn forward_lm_head_2d(&self, h_2d: Tensor<2>) -> Tensor<2> {
        self.lm_head.forward(h_2d)
    }

    /// Forward pass over `[prefix (prefix_len) | active_block (block_size)]`, returning:
    /// - `vocab_logits: [B, block_size, vocab_size]`
    /// - `copy_gate_logits: [B, block_size, 1]`
    /// - `copy_slot_logits: [B, block_size, max_copy_slots]`
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block(
        &self,
        seq_ids: Tensor<2, Int>,
        prefix_len: usize,
        slots: Tensor<3>,
        slot_mask: Tensor<2>,
        cond: Tensor<2>,
        copy_keys: Tensor<3>,
        copy_mask: Tensor<2>,
        noise_t_vals: &[f32],
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let (h_blk, copy_gate_logits, copy_slot_logits) = self.forward_block_backbone(
            seq_ids,
            prefix_len,
            slots,
            slot_mask,
            cond,
            copy_keys,
            copy_mask,
            noise_t_vals,
        );
        let vocab_logits = self.forward_lm_head(h_blk);
        (vocab_logits, copy_gate_logits, copy_slot_logits)
    }

    /// Pre-warms WGPU/Vulkan compute shaders across single-block, multi-block prefix KV-cache,
    /// and Plane-3 Pointer-Copy execution paths so Turn 1 incurs zero inline JIT compilation stall.
    pub fn warmup(&self, bpe: &ByteBpeTokenizer, device: &Device) {
        let slots = vec![vec![0.0f32; self.slot_dim]; self.max_slots.min(4)];
        let cond = build_vocoder_cond_vec(
            VOCODER_LANG_EN,
            VOCODER_INTENT_STATEMENT,
            0.0,
            0.2,
            0.0,
            0.1,
            0.2,
            0.0,
            0.1,
        );
        let copy_keys = vec![vec![0.0f32; self.slot_dim]];
        let copy_spans = vec!["warmup".to_string()];
        let w_nocopy = VocoderDecodeConfig {
            max_blocks: 2,
            min_blocks: 2,
            denoise_steps: 2,
            parallel_conf_threshold: 0.0,
            remask_passes: 0,
            ..Default::default()
        };
        let _ = self.generate_blocks(bpe, &slots, &cond, &[], &[], &w_nocopy, device);
        let w_copy = VocoderDecodeConfig {
            max_blocks: 2,
            min_blocks: 2,
            denoise_steps: 2,
            parallel_conf_threshold: 0.0,
            remask_passes: 0,
            ..Default::default()
        };
        let _ = self.generate_blocks(bpe, &slots, &cond, &copy_keys, &copy_spans, &w_copy, device);
    }

    /// Parallel `BD3-LM` block unmasking with confidence early exit, GPU-side argmax/softmax
    /// (precomputed cross-attention memory & `256`-byte readback per step), and Plane-3 Pointer-Copy.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_blocks(
        &self,
        bpe: &ByteBpeTokenizer,
        slots: &[Vec<f32>],
        cond: &[f32; VOCODER_COND_DIM],
        copy_keys: &[Vec<f32>],
        copy_spans: &[String],
        cfg: &VocoderDecodeConfig,
        device: &Device,
    ) -> Result<VocoderDecodeResult, GroundingError> {
        self.generate_blocks_impl(bpe, slots, cond, copy_keys, copy_spans, cfg, None, device)
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_blocks_impl(
        &self,
        bpe: &ByteBpeTokenizer,
        slots: &[Vec<f32>],
        cond: &[f32; VOCODER_COND_DIM],
        copy_keys: &[Vec<f32>],
        copy_spans: &[String],
        cfg: &VocoderDecodeConfig,
        adapter: Option<&TextVocoderLangAdapter>,
        device: &Device,
    ) -> Result<VocoderDecodeResult, GroundingError> {
        let t_total = Instant::now();
        let infer_dev = device.clone().without_autodiff();
        let k_slots = self.max_slots;
        let c_slots = self.max_copy_slots;
        let blk = self.block_size;
        let v_size = self.vocab_size;

        // Pack slots [1, k_slots, slot_dim] & mask [1, k_slots]
        let mut s_flat = vec![0.0f32; k_slots * self.slot_dim];
        let mut s_mask = vec![0.0f32; k_slots];
        for (i, sv) in slots.iter().take(k_slots).enumerate() {
            if sv.len() == self.slot_dim {
                s_flat[i * self.slot_dim..(i + 1) * self.slot_dim].copy_from_slice(sv);
                s_mask[i] = 1.0;
            }
        }
        if s_mask.iter().all(|&m| m == 0.0) {
            s_mask[0] = 1.0;
        }
        let slots_t = Tensor::<3>::from_data(
            TensorData::new(s_flat, [1, k_slots, self.slot_dim]),
            &infer_dev,
        );
        let slot_mask_t = Tensor::<2>::from_data(TensorData::new(s_mask, [1, k_slots]), &infer_dev);
        let cond_t = Tensor::<2>::from_data(
            TensorData::new(cond.to_vec(), [1, VOCODER_COND_DIM]),
            &infer_dev,
        );

        // Pack Plane-3 copy keys [1, c_slots, slot_dim] & mask [1, c_slots]
        let n_copy = copy_spans.len().min(c_slots);
        let mut ck_flat = vec![0.0f32; c_slots * self.slot_dim];
        let mut cm_vec = vec![0.0f32; c_slots];
        for i in 0..n_copy {
            if !copy_spans[i].is_empty() {
                cm_vec[i] = 1.0;
                if let Some(kv) = copy_keys.get(i) {
                    if kv.len() == self.slot_dim {
                        ck_flat[i * self.slot_dim..(i + 1) * self.slot_dim].copy_from_slice(kv);
                    }
                }
            }
        }
        let copy_keys_t = Tensor::<3>::from_data(
            TensorData::new(ck_flat, [1, c_slots, self.slot_dim]),
            &infer_dev,
        );
        let copy_mask_t =
            Tensor::<2>::from_data(TensorData::new(cm_vec.clone(), [1, c_slots]), &infer_dev);

        // Precompute cross-attention memory AND per-layer Cross-KV ONCE for all blocks & steps.
        let (memory, c_mem, cp_mem, mem_bias_4d, copy_bias) =
            self.prepare_memory(slots_t, slot_mask_t, cond_t, copy_keys_t, copy_mask_t);
        let layer_kvs: Vec<PreparedLayerCrossKv> = self
            .layers
            .iter()
            .map(|l| l.prepare_cross_kv(&memory))
            .collect();
        let has_copy = cm_vec.iter().any(|&v| v > 0.5);
        let cp_mem_t = has_copy.then(|| cp_mem.swap_dims(1, 2));
        let zeros_pre_copy = has_copy
            .then(|| Tensor::<3>::zeros([1, blk, BPE_COPY_BASE_ID as usize], &infer_dev));
        let post_copy_len = v_size.saturating_sub(BPE_COPY_BASE_ID as usize + c_slots);
        let zeros_post_copy =
            has_copy.then(|| Tensor::<3>::zeros([1, blk, post_copy_len], &infer_dev));

        let max_blocks = cfg.max_blocks.max(1);
        let min_blocks = cfg.min_blocks.min(max_blocks);
        let max_steps = cfg.denoise_steps.max(1);
        let max_prefix = self.max_seq_len.saturating_sub(blk);

        // M111 (`R-267`/`R-268`) + `P1-C`: Precompute batched `[2, ...]` (cond + uncond) CFG
        // conditioning tensors once so each CFG denoise/prefix step runs a SINGLE `[2, blk]` call.
        let use_cfg = cfg.cfg_scale > 1e-4;
        let cfg_ctx = if use_cfg {
            let u_slots = Tensor::<3>::zeros([1, k_slots, self.slot_dim], &infer_dev);
            let mut u_sm = vec![0.0f32; k_slots];
            u_sm[0] = 1.0;
            let u_slot_mask =
                Tensor::<2>::from_data(TensorData::new(u_sm, [1, k_slots]), &infer_dev);
            let u_cond = Tensor::<2>::zeros([1, VOCODER_COND_DIM], &infer_dev);
            let u_ck = Tensor::<3>::zeros([1, c_slots, self.slot_dim], &infer_dev);
            let u_cm = Tensor::<2>::zeros([1, c_slots], &infer_dev);
            let (u_mem, u_c_mem, _u_cp, u_mem_bias, _u_cb) =
                self.prepare_memory(u_slots, u_slot_mask, u_cond, u_ck, u_cm);
            let u_layer_kvs: Vec<PreparedLayerCrossKv> = self
                .layers
                .iter()
                .map(|l| l.prepare_cross_kv(&u_mem))
                .collect();
            let c_mem_2 = Tensor::cat(vec![c_mem.clone(), u_c_mem], 0);
            let mem_bias_2 = Tensor::cat(vec![mem_bias_4d.clone(), u_mem_bias], 0);
            let layer_kvs_2: Vec<PreparedLayerCrossKv> = layer_kvs
                .iter()
                .zip(u_layer_kvs.iter())
                .map(|(ck, uk)| PreparedLayerCrossKv {
                    k_t: Tensor::cat(vec![ck.k_t.clone(), uk.k_t.clone()], 0),
                    v: Tensor::cat(vec![ck.v.clone(), uk.v.clone()], 0),
                })
                .collect();
            Some((c_mem_2, layer_kvs_2, mem_bias_2))
        } else {
            None
        };

        let mut all_tokens: Vec<u16> = Vec::with_capacity(cfg.prefix_tokens.len() + max_blocks * blk);
        if !cfg.prefix_tokens.is_empty() {
            let p_keep = cfg.prefix_tokens.len().min(max_prefix);
            let p_start = cfg.prefix_tokens.len() - p_keep;
            all_tokens.extend_from_slice(&cfg.prefix_tokens[p_start..]);
        }
        let initial_prefix_len = all_tokens.len();
        let mut blocks_generated = 0usize;
        let mut total_denoise_steps = 0usize;
        let mut block_ms_sum = 0.0f32;
        let mut conf_sum = 0.0f32;
        let mut conf_cnt = 0usize;
        let mut all_finite = true;
        let mut cached_prefix_kvs: Option<Vec<CachedPrefixKv>> = None;
        let mut cached_prefix_kvs_2: Option<Vec<CachedPrefixKv>> = None;
        let mut cached_prefix_len = 0usize;
        let mut used_copy_slots = [false; VOCODER_MAX_COPY_SLOTS];
        let mut remask_revisions = 0usize;

        let is_dup_exempt = |tid: u16| -> bool { tid < BPE_COPY_BASE_ID };
        let mut sample_rng = cfg.sample_seed ^ 0xA5A5_5A5A_1234_5678u64;
        let next_uniform = |st: &mut u64| -> f32 {
            *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z = z ^ (z >> 31);
            (((z >> 40) as f32) / ((1u32 << 24) as f32)).clamp(1e-6, 1.0 - 1e-6)
        };

        for blk_idx in 0..max_blocks {
            let blk_t0 = Instant::now();
            // For multi-block continuations (`max_blocks > 1`), reset copy-slot tracking at each
            // new block boundary so Blocks 1..N can keep referencing grounded concepts instead of
            // being permanently banned (`-14.0`). Single-block (`max_blocks == 1`) retains strict
            // copy-once precision (`Act 2` 4/4 recall & precision).
            if max_blocks > 1 {
                used_copy_slots = [false; VOCODER_MAX_COPY_SLOTS];
            }
            // Sliding causal prefix up to `max_prefix` (`96` tokens = 3 prior blocks).
            let pref_start = all_tokens.len().saturating_sub(max_prefix);
            let prefix_slice = &all_tokens[pref_start..];
            let prefix_len = prefix_slice.len();
            let total_len = prefix_len + blk;

            // Incrementally append ONLY the newly finalized block to `cached_prefix_kvs` (`BD3-LM` `R-091`).
            // When CFG is active, batch both cond+uncond into a single `[2, delta]` pass (`P1-C`).
            if prefix_len == 0 {
                cached_prefix_kvs = None;
                cached_prefix_kvs_2 = None;
                cached_prefix_len = 0;
            } else if pref_start == 0 && prefix_len > cached_prefix_len {
                let delta = &prefix_slice[cached_prefix_len..prefix_len];
                if let Some((ref _cm2, ref lkvs2, ref mb2)) = cfg_ctx {
                    let kvs2 = self.append_block_to_prefix_kvs(
                        delta,
                        cached_prefix_len,
                        cached_prefix_kvs_2.as_deref(),
                        lkvs2,
                        mb2,
                        adapter,
                        &infer_dev,
                    );
                    cached_prefix_kvs = Some(
                        kvs2.iter()
                            .map(|kv| {
                                let [_, nh, l, hd] = kv.k.dims();
                                CachedPrefixKv {
                                    k: kv.k.clone().slice([0..1, 0..nh, 0..l, 0..hd]),
                                    v: kv.v.clone().slice([0..1, 0..nh, 0..l, 0..hd]),
                                }
                            })
                            .collect(),
                    );
                    cached_prefix_kvs_2 = Some(kvs2);
                } else {
                    cached_prefix_kvs = Some(self.append_block_to_prefix_kvs(
                        delta,
                        cached_prefix_len,
                        cached_prefix_kvs.as_deref(),
                        &layer_kvs,
                        &mem_bias_4d,
                        adapter,
                        &infer_dev,
                    ));
                }
                cached_prefix_len = prefix_len;
            } else if prefix_len != cached_prefix_len || pref_start > 0 {
                if let Some((ref _cm2, ref lkvs2, ref mb2)) = cfg_ctx {
                    let kvs2 = self.cache_prefix_kvs(prefix_slice, lkvs2, mb2, adapter, &infer_dev);
                    cached_prefix_kvs = Some(
                        kvs2.iter()
                            .map(|kv| {
                                let [_, nh, l, hd] = kv.k.dims();
                                CachedPrefixKv {
                                    k: kv.k.clone().slice([0..1, 0..nh, 0..l, 0..hd]),
                                    v: kv.v.clone().slice([0..1, 0..nh, 0..l, 0..hd]),
                                }
                            })
                            .collect(),
                    );
                    cached_prefix_kvs_2 = Some(kvs2);
                } else {
                    cached_prefix_kvs = Some(self.cache_prefix_kvs(
                        prefix_slice,
                        &layer_kvs,
                        &mem_bias_4d,
                        adapter,
                        &infer_dev,
                    ));
                }
                cached_prefix_len = prefix_len;
            }
            let pos_blk_idx: Vec<i32> = (prefix_len as i32..total_len as i32).collect();
            let pos_blk_t =
                Tensor::<2, Int>::from_data(TensorData::new(pos_blk_idx, [1, blk]), &infer_dev);
            let pos_blk = self.pos_embed.forward(pos_blk_t);

            // Static logit bias for this block (masks specials, inactive & already-emitted copy slots).
            // Allow `BPE_PAD_ID` once `min_blocks` is satisfied so short replies terminate crisply
            // instead of stretching across all 32 positions (`LLaDA` / `BD3-LM` masked-PAD).
            let mut base_bias = vec![0.0f32; v_size];
            if (blk_idx + 1) < min_blocks {
                base_bias[BPE_PAD_ID as usize] = -1.0e4;
                base_bias[BPE_EOS_ID as usize] = -1.0e4;
                base_bias[BPE_EOB_ID as usize] = -1.0e4;
            }
            base_bias[BPE_MASK_ID as usize] = -1.0e4;
            base_bias[BPE_BOS_ID as usize] = -1.0e4;
            for slot in &mut base_bias[5..=7] {
                *slot = -1.0e4;
            }
            // M111: Ban orphan non-ASCII raw byte tokens (0x80..=0xFF = IDs 144..272, NOT 128..256!)
            // so free generation never emits standalone invalid UTF-8 bytes (`\u{FFFD}`) while
            // keeping ASCII `'p'..'z'`, `'{'`, `'|'`, and `'}'` (`141`) completely legal.
            let non_ascii_start = (BPE_BYTE_BASE_ID as usize) + 128;
            let non_ascii_end = ((BPE_BYTE_BASE_ID as usize) + 256).min(v_size);
            if v_size > 300 && non_ascii_start < non_ascii_end {
                for slot in &mut base_bias[non_ascii_start..non_ascii_end] {
                    *slot = -1.0e4;
                }
            }
            let copy_repeat_penalty = if cfg.allow_copy_reuse {
                0.0f32
            } else if max_blocks == 1 {
                -14.0f32
            } else {
                -4.0f32
            };
            for (slot, &active_f) in cm_vec.iter().enumerate() {
                if active_f < 0.5 {
                    base_bias[BPE_COPY_BASE_ID as usize + slot] = -1.0e4;
                } else if !cfg.allow_copy_reuse && used_copy_slots[slot] {
                    base_bias[BPE_COPY_BASE_ID as usize + slot] = copy_repeat_penalty;
                }
            }
            // Cross-block trailing repetition damping on non-special content tokens to prevent
            // multi-block filler loops (`blk_idx > 0`).
            if cfg.repetition_penalty > 1.0 && blk_idx > 0 && !all_tokens.is_empty() {
                let tail_start = all_tokens.len().saturating_sub(10);
                for &prev_tok in &all_tokens[tail_start..] {
                    let tid = prev_tok as usize;
                    if tid < v_size && !is_dup_exempt(prev_tok) && prev_tok >= 256 {
                        base_bias[tid] -= 1.5;
                    }
                }
            }
            let base_bias_t = Tensor::<3>::from_data(
                TensorData::new(base_bias.clone(), [1, 1, v_size]),
                &infer_dev,
            );

            let mut active = vec![BPE_MASK_ID; blk];
            let mut is_masked = vec![true; blk];
            let mut pos_conf = vec![0.0f32; blk];
            let mut remaining = blk;

            for step in 0..max_steps {
                if remaining == 0 {
                    break;
                }
                total_denoise_steps += 1;
                let noise_t = (remaining as f32 / blk as f32).clamp(0.05, 1.0);
                let act_i32: Vec<i32> = active.iter().map(|&id| id as i32).collect();
                let act_t =
                    Tensor::<2, Int>::from_data(TensorData::new(act_i32, [1, blk]), &infer_dev);
                // M111 (`R-267`/`R-268`) + `P1-C`: Batched `[2, blk]` CFG forward pass cuts
                // sequential GPU kernel launches in half.
                let (v_logits_t, copy_out) = if let (true, Some((ref c_mem_2, ref lkvs_2, ref mb_2))) =
                    (noise_t >= cfg.cfg_early_horizon_t, cfg_ctx.as_ref())
                {
                    let act_2 = act_t.repeat_dim(0, 2);
                    let (v_logits_2, copy_out) = self.forward_active_block_cached(
                        act_2,
                        &pos_blk,
                        c_mem_2,
                        cached_prefix_kvs_2.as_deref(),
                        lkvs_2,
                        cp_mem_t.as_ref(),
                        mb_2,
                        has_copy.then_some(&copy_bias),
                        &[noise_t, noise_t],
                        adapter,
                    );
                    let v_logits_cond = v_logits_2.clone().slice([0..1, 0..blk, 0..v_size]);
                    let v_logits_uncond = v_logits_2.slice([1..2, 0..blk, 0..v_size]);
                    let log_p_c = activation::log_softmax(v_logits_cond.clone(), 2);
                    let log_p_u = activation::log_softmax(v_logits_uncond, 2);
                    let p_c_max = activation::softmax(v_logits_cond, 2).max_dim(2);
                    let horizon_w = ((noise_t - cfg.cfg_early_horizon_t)
                        / (1.0 - cfg.cfg_early_horizon_t).max(0.05))
                    .clamp(0.0, 1.0);
                    let lc_denom = cfg.cfg_low_conf_threshold.max(0.05);
                    let low_conf_w = ((p_c_max.mul_scalar(-1.0) + cfg.cfg_low_conf_threshold)
                        .div_scalar(lc_denom))
                    .clamp(0.0, 1.0);
                    let delta = (log_p_c.clone() - log_p_u).clamp(-2.5, 2.5);
                    (
                        log_p_c + delta * low_conf_w.mul_scalar(cfg.cfg_scale * horizon_w),
                        copy_out,
                    )
                } else {
                    self.forward_active_block_cached(
                        act_t,
                        &pos_blk,
                        &c_mem,
                        cached_prefix_kvs.as_deref(),
                        &layer_kvs,
                        cp_mem_t.as_ref(),
                        &mem_bias_4d,
                        has_copy.then_some(&copy_bias),
                        &[noise_t],
                        adapter,
                    )
                };

                // Reuse base_bias_t on step 0; apply dynamic copy-once & repetition damping on subsequent steps.
                let bias_t = if step == 0 {
                    base_bias_t.clone()
                } else {
                    let mut step_bias = base_bias.clone();
                    let has_sentence_break = (0..blk.saturating_sub(1)).any(|p| {
                        !is_masked[p] && {
                            let s = bpe.decode_with_copy_spans(&[active[p]], copy_spans);
                            let st = s.trim();
                            st.ends_with('.') || st.ends_with('!') || st.ends_with('?')
                        }
                    });
                    let dyn_copy_pen = if max_blocks > 1 && has_sentence_break {
                        -1.0f32
                    } else {
                        copy_repeat_penalty
                    };
                    if !cfg.allow_copy_reuse {
                        for (slot, &used) in used_copy_slots.iter().enumerate() {
                            if used {
                                step_bias[BPE_COPY_BASE_ID as usize + slot] = dyn_copy_pen;
                            }
                        }
                    }
                    for (p, &tok) in active.iter().enumerate() {
                        if !is_masked[p] {
                            let tid = tok as usize;
                            if tid >= BPE_COPY_BASE_ID as usize
                                && tid < (BPE_COPY_BASE_ID as usize + c_slots)
                            {
                                if !cfg.allow_copy_reuse {
                                    step_bias[tid] = dyn_copy_pen;
                                }
                            } else if cfg.repetition_penalty > 1.0
                                && tid >= 16
                                && tid < v_size
                                && !is_dup_exempt(tok)
                            {
                                step_bias[tid] -= 1.8;
                            }
                        }
                    }
                    Tensor::<3>::from_data(TensorData::new(step_bias, [1, 1, v_size]), &infer_dev)
                };

                let adj_logits = if let (Some((cg_logits_t, cs_logits_t)), Some(z_pre), Some(z_post)) =
                    (copy_out, zeros_pre_copy.as_ref(), zeros_post_copy.as_ref())
                {
                    let copy_boost = activation::sigmoid(cg_logits_t)
                        * activation::softmax(cs_logits_t, 2).mul_scalar(cfg.copy_gate_boost);
                    let copy_boost_full =
                        Tensor::cat(vec![z_pre.clone(), copy_boost, z_post.clone()], 2);
                    v_logits_t + bias_t + copy_boost_full
                } else {
                    v_logits_t + bias_t
                };
                let adj_logits = if cfg.temperature > 1e-3 {
                    let mut n_buf = vec![0.0f32; blk * v_size];
                    let temp = cfg.temperature.clamp(0.05, 0.35);
                    for (p, &masked) in is_masked.iter().enumerate().take(blk) {
                        if masked {
                            let row = p * v_size;
                            for v in 0..v_size {
                                let u = next_uniform(&mut sample_rng);
                                n_buf[row + v] = (u - 0.5) * 2.0 * temp;
                            }
                        }
                    }
                    let n_t = Tensor::<3>::from_data(
                        TensorData::new(n_buf, [1, blk, v_size]),
                        &infer_dev,
                    );
                    adj_logits + n_t
                } else {
                    adj_logits
                };
                let probs = activation::softmax(adj_logits, 2);
                let (max_probs_t, best_ids_t) = probs.clone().max_dim_with_indices(2);
                // 100% GPU top-2 margin computation (`margin = p1 - p2`) with zero host upload.
                let top1_mask = probs.clone().equal(max_probs_t.clone()).float();
                let probs2 = probs - top1_mask.mul_scalar(2.0);
                let (second_probs_t, second_ids_t) = probs2.max_dim_with_indices(2);

                let top2_probs = Tensor::cat(vec![max_probs_t, second_probs_t], 2)
                    .try_into_data()
                    .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
                let top2_ids = Tensor::cat(vec![best_ids_t, second_ids_t], 2)
                    .try_into_data()
                    .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                    .try_to_vec::<i32>()
                    .map_err(|e| GroundingError::TensorRead(e.to_string()))?;

                if !top2_probs.iter().all(|x| x.is_finite()) {
                    all_finite = false;
                    break;
                }

                // (pos, tid1, p1, margin, tid2, p2)
                let mut cands: Vec<(usize, u16, f32, f32, u16, f32)> =
                    Vec::with_capacity(remaining);
                for pos in 0..blk {
                    if !is_masked[pos] {
                        continue;
                    }
                    let tid1 = top2_ids[pos * 2].clamp(0, (v_size - 1) as i32) as u16;
                    let p1 = top2_probs[pos * 2].clamp(0.0, 1.0);
                    let tid2 = top2_ids[pos * 2 + 1].clamp(0, (v_size - 1) as i32) as u16;
                    let p2 = top2_probs[pos * 2 + 1].clamp(0.0, 1.0);
                    let margin = (p1 - p2).max(0.0);
                    cands.push((pos, tid1, p1, margin, tid2, p2));
                }

                let all_confident = !cands.is_empty()
                    && cands.iter().all(|&(_, _, c, _, _, _)| c >= cfg.early_exit_conf);
                let steps_left = max_steps - step;
                let high_conf_count = if cfg.parallel_conf_threshold > 0.0 {
                    cands
                        .iter()
                        .filter(|&&(_, _, p1, _, _, _)| p1 >= cfg.parallel_conf_threshold)
                        .count()
                } else {
                    0
                };
                // `Fast-dLLM` (`R-133`/`R-134`): keep step 0 anchored to top-2 margin tokens, then
                // bulk-commit positions exceeding the strict parallel confidence threshold (`>= 0.94`)
                // on `step >= 1` to suppress product-of-marginals independence errors.
                let commit_n = if all_confident || steps_left <= 1 {
                    cands.len()
                } else if step == 0 {
                    2.min(remaining)
                } else if high_conf_count > 0 {
                    high_conf_count.min(remaining)
                } else if step == 1 {
                    3.min(remaining)
                } else {
                    remaining.div_ceil(steps_left).max(1)
                };

                // Sort by top-2 margin descending, tie-breaking by p1 descending, then pos ascending.
                cands.sort_by(|a, b| {
                    b.3.partial_cmp(&a.3)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| {
                            b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .then_with(|| a.0.cmp(&b.0))
                });

                let mut step_used_copy = used_copy_slots;
                let mut committed_this_step = 0usize;
                let mut eos_committed_at: Option<usize> = None;

                let is_copy_tok = |t: u16| -> Option<usize> {
                    if t >= BPE_COPY_BASE_ID && t < BPE_COPY_BASE_ID + (c_slots as u16) {
                        Some((t - BPE_COPY_BASE_ID) as usize)
                    } else {
                        None
                    }
                };
                let tok_word = |t: u16| -> String {
                    bpe.decode_with_copy_spans(&[t], copy_spans)
                        .trim()
                        .to_ascii_lowercase()
                };
                let is_sent_boundary = |t: u16| -> bool {
                    let s = bpe.decode_with_copy_spans(&[t], copy_spans);
                    let st = s.trim();
                    st.ends_with('.') || st.ends_with('!') || st.ends_with('?')
                };
                let copy_used_in_clause = |p: usize,
                                           cslot: usize,
                                           active_buf: &[u16],
                                           masked_buf: &[bool],
                                           step_used_buf: &[bool]|
                 -> bool {
                    let target_tid = BPE_COPY_BASE_ID + (cslot as u16);
                    if max_blocks == 1 {
                        return step_used_buf[cslot];
                    }
                    let mut saw_boundary_left = false;
                    for j in (0..p).rev() {
                        if !masked_buf[j] {
                            if is_sent_boundary(active_buf[j]) {
                                saw_boundary_left = true;
                                break;
                            }
                            if active_buf[j] == target_tid {
                                return true;
                            }
                        }
                    }
                    for j in (p + 1)..blk {
                        if !masked_buf[j] {
                            if is_sent_boundary(active_buf[j]) {
                                break;
                            }
                            if active_buf[j] == target_tid {
                                return true;
                            }
                        }
                    }
                    if !saw_boundary_left && blk_idx == 0 {
                        step_used_buf[cslot]
                    } else {
                        false
                    }
                };
                let has_adj_word_dup =
                    |p: usize, t: u16, active_buf: &[u16], masked_buf: &[bool]| -> bool {
                        if is_dup_exempt(t) {
                            return false;
                        }
                        let cur_w = tok_word(t);
                        let left_dup = p > 0
                            && !masked_buf[p - 1]
                            && (active_buf[p - 1] == t
                                || (cur_w.len() >= 2 && tok_word(active_buf[p - 1]) == cur_w));
                        let right_dup = p + 1 < blk
                            && !masked_buf[p + 1]
                            && (active_buf[p + 1] == t
                                || (cur_w.len() >= 2 && tok_word(active_buf[p + 1]) == cur_w));
                        left_dup || right_dup
                    };

                for &(pos, tid1, p1, _, tid2, p2) in &cands {
                    if committed_this_step >= commit_n {
                        break;
                    }
                    if !is_masked[pos] {
                        continue;
                    }
                    let mut chosen = tid1;
                    let mut chosen_p = p1;

                    // Guard 1: Prevent duplicate Plane-3 [COPY_k] within the same sentence/clause
                    // (disabled when `allow_copy_reuse = true` so code variables can repeat freely).
                    if !cfg.allow_copy_reuse {
                        if let Some(cslot) = is_copy_tok(chosen) {
                            if copy_used_in_clause(pos, cslot, &active, &is_masked, &step_used_copy) {
                                if steps_left <= 1 {
                                    chosen = tid2;
                                    chosen_p = p2;
                                } else {
                                    continue;
                                }
                            }
                        }
                    }
                    // Guard 2: Prevent adjacent identical token OR normalized-word stutter.
                    // When `allow_copy_reuse = true`, only suppress non-copy alphanumeric word
                    // stutters (`else else`, `returnreturn`, `pub pub`), leaving braces/spaces/
                    // newlines and `[COPY_k]` variable reuse unrestricted.
                    let check_dup = if cfg.allow_copy_reuse {
                        is_copy_tok(chosen).is_none() && {
                            let w = tok_word(chosen);
                            w.len() >= 2 && w.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                        }
                    } else {
                        true
                    };
                    if check_dup && has_adj_word_dup(pos, chosen, &active, &is_masked) {
                        if steps_left <= 1 {
                            if !has_adj_word_dup(pos, tid2, &active, &is_masked)
                                && (cfg.allow_copy_reuse
                                    || is_copy_tok(tid2).is_none_or(|cs| {
                                        !copy_used_in_clause(
                                            pos,
                                            cs,
                                            &active,
                                            &is_masked,
                                            &step_used_copy,
                                        )
                                    }))
                            {
                                chosen = tid2;
                                chosen_p = p2;
                            }
                        } else {
                            continue;
                        }
                    }

                    active[pos] = chosen;
                    is_masked[pos] = false;
                    pos_conf[pos] = chosen_p;
                    remaining = remaining.saturating_sub(1);
                    conf_sum += chosen_p;
                    conf_cnt += 1;
                    committed_this_step += 1;
                    if let Some(cslot) = is_copy_tok(chosen) {
                        step_used_copy[cslot] = true;
                        used_copy_slots[cslot] = true;
                    }
                    if (chosen == BPE_EOS_ID || chosen == BPE_EOB_ID)
                        && (blk_idx + 1) >= min_blocks
                    {
                        eos_committed_at = Some(match eos_committed_at {
                            Some(prev) => prev.min(pos),
                            None => pos,
                        });
                    }
                }

                // Guarantee forward progress if every candidate was skipped by duplicate guards.
                if committed_this_step == 0 {
                    if let Some(&(pos, tid1, p1, _, tid2, p2)) = cands.first() {
                        let use_alt = is_copy_tok(tid1).is_some_and(|cs| {
                            copy_used_in_clause(pos, cs, &active, &is_masked, &step_used_copy)
                        }) || has_adj_word_dup(pos, tid1, &active, &is_masked);
                        let (chosen, chosen_p) = if use_alt { (tid2, p2) } else { (tid1, p1) };
                        active[pos] = chosen;
                        is_masked[pos] = false;
                        pos_conf[pos] = chosen_p;
                        remaining = remaining.saturating_sub(1);
                        conf_sum += chosen_p;
                        conf_cnt += 1;
                        if chosen >= BPE_COPY_BASE_ID
                            && chosen < BPE_COPY_BASE_ID + (c_slots as u16)
                        {
                            used_copy_slots[(chosen - BPE_COPY_BASE_ID) as usize] = true;
                        }
                        if (chosen == BPE_EOS_ID || chosen == BPE_EOB_ID)
                            && (blk_idx + 1) >= min_blocks
                        {
                            eos_committed_at = Some(pos);
                        }
                    }
                }

                // Immediate EOS truncation: freeze all positions after committed EOS as PAD.
                if let Some(eos_pos) = eos_committed_at {
                    for p in (eos_pos + 1)..blk {
                        if is_masked[p] {
                            active[p] = BPE_PAD_ID;
                            is_masked[p] = false;
                            pos_conf[p] = 1.0;
                            remaining = remaining.saturating_sub(1);
                        }
                    }
                }
                if all_confident {
                    break;
                }
            }

            // `ReMDM` (`R-132`, Wang et al. NeurIPS 2025): principled post-block low-confidence
            // remasking refinement — revises early-step unmasking mistakes conditioned on the
            // complete surrounding block with zero training-objective change.
            if all_finite && cfg.remask_passes > 0 && cfg.remask_conf_threshold > 0.0 {
                let stop_pos = active
                    .iter()
                    .position(|&t| t == BPE_EOS_ID || t == BPE_EOB_ID || t == BPE_PAD_ID)
                    .unwrap_or(blk);
                for _rpass in 0..cfg.remask_passes {
                    let mut low_pos: Vec<(usize, f32)> = (0..stop_pos)
                        .filter(|&p| {
                            let tok = active[p];
                            let is_copy = tok >= BPE_COPY_BASE_ID
                                && tok < BPE_COPY_BASE_ID + (c_slots as u16);
                            !is_copy && pos_conf[p] < cfg.remask_conf_threshold
                        })
                        .map(|p| (p, pos_conf[p]))
                        .collect();
                    if low_pos.is_empty() {
                        break;
                    }
                    low_pos.sort_by(|a, b| {
                        a.1.partial_cmp(&b.1)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.0.cmp(&b.0))
                    });
                    // Select up to 2 strictly non-adjacent positions to prevent product-of-marginals
                    // stutter collisions during parallel ReMDM refinement (`R-132`/`R-134`).
                    let mut picked: Vec<(usize, f32)> = Vec::with_capacity(2);
                    for (p, c) in low_pos {
                        if picked.iter().all(|&(q, _)| p.abs_diff(q) > 1) {
                            picked.push((p, c));
                            if picked.len() >= 2 {
                                break;
                            }
                        }
                    }
                    let low_pos = picked;

                    let mut remasked_seq = active.clone();
                    for &(p, _) in &low_pos {
                        remasked_seq[p] = BPE_MASK_ID;
                    }
                    let remask_t = (low_pos.len() as f32 / blk as f32).clamp(0.08, 1.0);
                    let act_i32: Vec<i32> = remasked_seq.iter().map(|&id| id as i32).collect();
                    let act_t = Tensor::<2, Int>::from_data(
                        TensorData::new(act_i32, [1, blk]),
                        &infer_dev,
                    );
                    total_denoise_steps += 1;
                    let (v_logits_t, r_copy_out) = if let Some((ref c_mem_2, ref lkvs_2, ref mb_2)) =
                        cfg_ctx.as_ref()
                    {
                        let act_2 = act_t.repeat_dim(0, 2);
                        let (v_logits_2, r_copy_out) = self.forward_active_block_cached(
                            act_2,
                            &pos_blk,
                            c_mem_2,
                            cached_prefix_kvs_2.as_deref(),
                            lkvs_2,
                            if cfg.remask_allow_unemitted_copy && has_copy {
                                cp_mem_t.as_ref()
                            } else {
                                None
                            },
                            mb_2,
                            if cfg.remask_allow_unemitted_copy && has_copy {
                                Some(&copy_bias)
                            } else {
                                None
                            },
                            &[remask_t, remask_t],
                            adapter,
                        );
                        let v_logits_r_cond = v_logits_2.clone().slice([0..1, 0..blk, 0..v_size]);
                        let v_logits_r_uncond = v_logits_2.slice([1..2, 0..blk, 0..v_size]);
                        let log_p_c = activation::log_softmax(v_logits_r_cond, 2);
                        let log_p_u = activation::log_softmax(v_logits_r_uncond, 2);
                        let delta = (log_p_c.clone() - log_p_u).clamp(-2.5, 2.5);
                        (log_p_c + delta.mul_scalar(cfg.cfg_scale * 0.75), r_copy_out)
                    } else {
                        self.forward_active_block_cached(
                            act_t,
                            &pos_blk,
                            &c_mem,
                            cached_prefix_kvs.as_deref(),
                            &layer_kvs,
                            if cfg.remask_allow_unemitted_copy && has_copy {
                                cp_mem_t.as_ref()
                            } else {
                                None
                            },
                            &mem_bias_4d,
                            if cfg.remask_allow_unemitted_copy && has_copy {
                                Some(&copy_bias)
                            } else {
                                None
                            },
                            &[remask_t],
                            adapter,
                        )
                    };
                    let mut r_bias = base_bias.clone();
                    // Keep EOS/PAD out of interior remask revisions to preserve length.
                    r_bias[BPE_PAD_ID as usize] = -1.0e4;
                    r_bias[BPE_EOS_ID as usize] = -1.0e4;
                    r_bias[BPE_EOB_ID as usize] = -1.0e4;
                    if cfg.remask_allow_unemitted_copy && has_copy {
                        for (s, &active_f) in cm_vec.iter().enumerate() {
                            if active_f < 0.5 || (!cfg.allow_copy_reuse && used_copy_slots[s]) {
                                r_bias[BPE_COPY_BASE_ID as usize + s] = -1.0e4;
                            }
                        }
                    } else {
                        for s in 0..c_slots {
                            r_bias[BPE_COPY_BASE_ID as usize + s] = -1.0e4;
                        }
                    }
                    let r_bias_t = Tensor::<3>::from_data(
                        TensorData::new(r_bias, [1, 1, v_size]),
                        &infer_dev,
                    );
                    let r_adj_logits = if let (
                        Some((cg_logits_t, cs_logits_t)),
                        Some(z_pre),
                        Some(z_post),
                    ) = (r_copy_out, zeros_pre_copy.as_ref(), zeros_post_copy.as_ref())
                    {
                        let copy_boost = activation::sigmoid(cg_logits_t)
                            * activation::softmax(cs_logits_t, 2).mul_scalar(cfg.copy_gate_boost);
                        let copy_boost_full =
                            Tensor::cat(vec![z_pre.clone(), copy_boost, z_post.clone()], 2);
                        v_logits_t + r_bias_t + copy_boost_full
                    } else {
                        v_logits_t + r_bias_t
                    };
                    let probs = activation::softmax(r_adj_logits, 2);
                    let (max_p_t, best_id_t) = probs.max_dim_with_indices(2);
                    let Some(max_p_vec) = max_p_t
                        .try_into_data()
                        .ok()
                        .and_then(|d| d.convert::<f32>().try_to_vec::<f32>().ok())
                    else {
                        break;
                    };
                    let Some(best_id_vec) = best_id_t
                        .try_into_data()
                        .ok()
                        .and_then(|d| d.try_to_vec::<i32>().ok())
                    else {
                        break;
                    };
                    if !max_p_vec.iter().all(|x| x.is_finite()) {
                        all_finite = false;
                        break;
                    }
                    let mut any_changed = false;
                    for &(p, old_c) in &low_pos {
                        let new_tid = best_id_vec[p].clamp(0, (v_size - 1) as i32) as u16;
                        let new_p = max_p_vec[p].clamp(0.0, 1.0);
                        let adj_dup = !is_dup_exempt(new_tid)
                            && ((p > 0 && active[p - 1] == new_tid)
                                || (p + 1 < stop_pos && active[p + 1] == new_tid));
                        let word_stutter = if !adj_dup && new_tid != active[p] {
                            let new_w = bpe
                                .decode_with_copy_spans(&[new_tid], copy_spans)
                                .trim()
                                .to_ascii_lowercase();
                            let prev_w = if p > 0 {
                                bpe.decode_with_copy_spans(&[active[p - 1]], copy_spans)
                                    .trim()
                                    .to_ascii_lowercase()
                            } else {
                                String::new()
                            };
                            let next_w = if p + 1 < stop_pos {
                                bpe.decode_with_copy_spans(&[active[p + 1]], copy_spans)
                                    .trim()
                                    .to_ascii_lowercase()
                            } else {
                                String::new()
                            };
                            new_w.len() >= 2 && (new_w == prev_w || new_w == next_w)
                        } else {
                            false
                        };
                        if !adj_dup && !word_stutter && new_tid != active[p] && new_p > old_c + 0.08 {
                            active[p] = new_tid;
                            pos_conf[p] = new_p;
                            remask_revisions += 1;
                            any_changed = true;
                        }
                    }
                    if !any_changed {
                        break;
                    }
                }
            }

            block_ms_sum += blk_t0.elapsed().as_secs_f32() * 1000.0;
            blocks_generated += 1;

            let mut hit_stop = false;
            for &tok in &active {
                if tok == BPE_EOS_ID || tok == BPE_EOB_ID || tok == BPE_PAD_ID {
                    hit_stop = true;
                    break;
                }
                all_tokens.push(tok);
            }
            if hit_stop && blocks_generated >= min_blocks {
                break;
            }
            if !all_finite {
                break;
            }
        }

        let out_tokens = all_tokens[initial_prefix_len..].to_vec();
        let copy_hits = out_tokens
            .iter()
            .filter(|&&id| {
                id >= BPE_COPY_BASE_ID && id < BPE_COPY_BASE_ID + (c_slots as u16)
            })
            .count();
        let text = bpe.decode_with_copy_spans(&out_tokens, copy_spans);
        let mean_block_ms = if blocks_generated > 0 {
            block_ms_sum / (blocks_generated as f32)
        } else {
            0.0
        };
        let mean_confidence = if conf_cnt > 0 {
            conf_sum / (conf_cnt as f32)
        } else {
            0.0
        };

        Ok(VocoderDecodeResult {
            text,
            token_ids: out_tokens,
            blocks_generated,
            total_denoise_steps,
            mean_block_ms,
            total_ms: t_total.elapsed().as_secs_f32() * 1000.0,
            mean_confidence,
            copy_hits,
            all_finite,
            weakest_hole_idx: None,
            remask_revisions,
            proposal_remask_rounds_used: 0,
            proposal_remasked_tokens: 0,
            proposal_valid: true,
        })
    }

    /// Grammar-masked parallel `BD3-LM` AST-hole inpainting (`M58`, `R-092`):
    /// - Positions where `!hole_mask[pos]` stay **100% locked** to `template_block[pos]`
    ///   (valid surrounding code is never modified or regenerated).
    /// - Positions where `hole_mask[pos]` start as `[MASK]` and denoise in parallel with
    ///   per-position formal grammar masking (`allowed_per_pos`) and `banned_tuples` avoidance
    ///   for Active Inference compiler-guided repair.
    #[allow(clippy::too_many_arguments)]
    pub fn inpaint_block_with_grammar_mask(
        &self,
        bpe: &ByteBpeTokenizer,
        prefix_ids: &[u16],
        template_block: &[u16],
        hole_mask: &[bool],
        allowed_per_pos: &[Option<Vec<u16>>],
        banned_tuples: &[Vec<u16>],
        slots: &[Vec<f32>],
        cond: &[f32; VOCODER_COND_DIM],
        copy_keys: &[Vec<f32>],
        copy_spans: &[String],
        cfg: &VocoderDecodeConfig,
        device: &Device,
    ) -> Result<VocoderDecodeResult, GroundingError> {
        self.inpaint_block_with_grammar_mask_guided(
            bpe,
            prefix_ids,
            template_block,
            hole_mask,
            allowed_per_pos,
            banned_tuples,
            &[],
            slots,
            cond,
            copy_keys,
            copy_spans,
            cfg,
            device,
        )
    }

    /// Confidence-guided variant of [`Self::inpaint_block_with_grammar_mask`] accepting per-tuple
    /// `banned_focus` hints (`weakest_hole_idx` from prior failed repair rounds).
    #[allow(clippy::too_many_arguments)]
    pub fn inpaint_block_with_grammar_mask_guided(
        &self,
        bpe: &ByteBpeTokenizer,
        prefix_ids: &[u16],
        template_block: &[u16],
        hole_mask: &[bool],
        allowed_per_pos: &[Option<Vec<u16>>],
        banned_tuples: &[Vec<u16>],
        banned_focus: &[Option<usize>],
        slots: &[Vec<f32>],
        cond: &[f32; VOCODER_COND_DIM],
        copy_keys: &[Vec<f32>],
        copy_spans: &[String],
        cfg: &VocoderDecodeConfig,
        device: &Device,
    ) -> Result<VocoderDecodeResult, GroundingError> {
        self.inpaint_block_with_proposal_remask(
            bpe,
            prefix_ids,
            template_block,
            hole_mask,
            allowed_per_pos,
            banned_tuples,
            banned_focus,
            slots,
            cond,
            copy_keys,
            copy_spans,
            cfg,
            "",
            "",
            "",
            None,
            device,
        )
    }

    /// CDC-style (`R-176`) + ReMDM (`R-132`) localized proposal-validation remasking inside
    /// the cached `BD3-LM` block inpainting loop (`M86`):
    /// - Runs initial parallel unmasking over `hole_mask`.
    /// - If `validator` is provided and `cfg.proposal_remask_rounds > 0`, validates the full
    ///   materialized proposal (`locked_head + block_text + locked_tail`).
    /// - On `0` invalid spans, exits immediately with zero extra forward passes.
    /// - On invalid spans, maps byte ranges strictly onto `hole_mask` positions, applies a
    ///   soft logit penalty to the violating token IDs (avoiding rigid hard lockouts, `R-179`),
    ///   remasks ONLY those violating positions, and re-denoises them reusing cached prefix/slot KV.
    /// - Parser failures return `Err(GroundingError::ProposalValidation(_))` and never panic.
    #[allow(clippy::too_many_arguments)]
    pub fn inpaint_block_with_proposal_remask(
        &self,
        bpe: &ByteBpeTokenizer,
        prefix_ids: &[u16],
        template_block: &[u16],
        hole_mask: &[bool],
        allowed_per_pos: &[Option<Vec<u16>>],
        banned_tuples: &[Vec<u16>],
        banned_focus: &[Option<usize>],
        slots: &[Vec<f32>],
        cond: &[f32; VOCODER_COND_DIM],
        copy_keys: &[Vec<f32>],
        copy_spans: &[String],
        cfg: &VocoderDecodeConfig,
        lang_id: &str,
        locked_head: &str,
        locked_tail: &str,
        validator: Option<&dyn crate::proposal_validator::ProposalValidator>,
        device: &Device,
    ) -> Result<VocoderDecodeResult, GroundingError> {
        let t_total = Instant::now();
        let infer_dev = device.clone().without_autodiff();
        let k_slots = self.max_slots;
        let c_slots = self.max_copy_slots;
        let blk = if template_block.is_empty() {
            self.block_size
        } else {
            template_block.len().min(self.max_seq_len)
        };
        let v_size = self.vocab_size;

        // Pack slots, cond, copy_keys, and precompute per-layer Cross-KV once.
        let mut s_flat = vec![0.0f32; k_slots * self.slot_dim];
        let mut s_mask = vec![0.0f32; k_slots];
        for (i, sv) in slots.iter().take(k_slots).enumerate() {
            if sv.len() == self.slot_dim {
                s_flat[i * self.slot_dim..(i + 1) * self.slot_dim].copy_from_slice(sv);
                s_mask[i] = 1.0;
            }
        }
        if s_mask.iter().all(|&m| m == 0.0) {
            s_mask[0] = 1.0;
        }
        let slots_t = Tensor::<3>::from_data(
            TensorData::new(s_flat, [1, k_slots, self.slot_dim]),
            &infer_dev,
        );
        let slot_mask_t = Tensor::<2>::from_data(TensorData::new(s_mask, [1, k_slots]), &infer_dev);
        let cond_t = Tensor::<2>::from_data(
            TensorData::new(cond.to_vec(), [1, VOCODER_COND_DIM]),
            &infer_dev,
        );

        let n_copy = copy_spans.len().min(c_slots);
        let mut ck_flat = vec![0.0f32; c_slots * self.slot_dim];
        let mut cm_vec = vec![0.0f32; c_slots];
        for i in 0..n_copy {
            if !copy_spans[i].is_empty() {
                cm_vec[i] = 1.0;
                if let Some(kv) = copy_keys.get(i) {
                    if kv.len() == self.slot_dim {
                        ck_flat[i * self.slot_dim..(i + 1) * self.slot_dim].copy_from_slice(kv);
                    }
                }
            }
        }
        let copy_keys_t = Tensor::<3>::from_data(
            TensorData::new(ck_flat, [1, c_slots, self.slot_dim]),
            &infer_dev,
        );
        let copy_mask_t =
            Tensor::<2>::from_data(TensorData::new(cm_vec.clone(), [1, c_slots]), &infer_dev);

        let (memory, c_mem, cp_mem, mem_bias_4d, copy_bias) =
            self.prepare_memory(slots_t, slot_mask_t, cond_t, copy_keys_t, copy_mask_t);
        let layer_kvs: Vec<PreparedLayerCrossKv> = self
            .layers
            .iter()
            .map(|l| l.prepare_cross_kv(&memory))
            .collect();
        let has_copy = cm_vec.iter().any(|&v| v > 0.5);
        let cp_mem_t = has_copy.then(|| cp_mem.swap_dims(1, 2));
        let zeros_pre_copy = has_copy
            .then(|| Tensor::<3>::zeros([1, blk, BPE_COPY_BASE_ID as usize], &infer_dev));
        let post_copy_len = v_size.saturating_sub(BPE_COPY_BASE_ID as usize + c_slots);
        let zeros_post_copy =
            has_copy.then(|| Tensor::<3>::zeros([1, blk, post_copy_len], &infer_dev));

        // Cache causal prefix (if any) once.
        let max_prefix = self.max_seq_len.saturating_sub(blk);
        let pref_start = prefix_ids.len().saturating_sub(max_prefix);
        let prefix_slice = &prefix_ids[pref_start..];
        let prefix_len = prefix_slice.len();
        let total_len = prefix_len + blk;
        let cached_prefix_kvs = if prefix_len > 0 {
            Some(self.cache_prefix_kvs(prefix_slice, &layer_kvs, &mem_bias_4d, None, &infer_dev))
        } else {
            None
        };
        let pos_blk_idx: Vec<i32> = (prefix_len as i32..total_len as i32).collect();
        let pos_blk_t =
            Tensor::<2, Int>::from_data(TensorData::new(pos_blk_idx, [1, blk]), &infer_dev);
        let pos_blk = self.pos_embed.forward(pos_blk_t);

        // Initialize locked template + masked AST holes.
        let mut active = vec![BPE_PAD_ID; blk];
        let mut is_masked = vec![false; blk];
        let mut hole_positions = Vec::new();
        for pos in 0..blk {
            let locked_tok = template_block.get(pos).copied().unwrap_or(BPE_PAD_ID);
            let is_h = hole_mask.get(pos).copied().unwrap_or(false);
            if is_h {
                active[pos] = BPE_MASK_ID;
                is_masked[pos] = true;
                hole_positions.push(pos);
            } else {
                active[pos] = locked_tok;
            }
        }
        let mut remaining = hole_positions.len();

        // Build per-position grammar mask `[1, blk, v_size]` ONCE (`-1e4` for every illegal token!).
        let mut gram_bias = vec![0.0f32; blk * v_size];
        for pos in 0..blk {
            let row = &mut gram_bias[pos * v_size..(pos + 1) * v_size];
            if let Some(Some(allowed)) = allowed_per_pos.get(pos) {
                row.fill(-1.0e4);
                for &tid in allowed {
                    if (tid as usize) < v_size {
                        row[tid as usize] = 0.0;
                    }
                }
            } else {
                row[BPE_PAD_ID as usize] = -1.0e4;
                row[BPE_MASK_ID as usize] = -1.0e4;
                row[BPE_BOS_ID as usize] = -1.0e4;
            }
        }

        let max_steps = cfg.denoise_steps.max(1).min(remaining.max(1));
        let mut total_denoise_steps = 0usize;
        let mut conf_sum = 0.0f32;
        let mut conf_cnt = 0usize;
        let mut all_finite = true;
        let mut hole_confs = vec![1.0f32; hole_positions.len()];
        let sp_enc = bpe.encode(" ");
        let space_tid = (sp_enc.len() == 1).then(|| sp_enc[0]);
        let is_copy_tid = |tid: u16| -> bool {
            tid >= BPE_COPY_BASE_ID && tid < BPE_COPY_BASE_ID + (c_slots as u16)
        };

        for step in 0..max_steps {
            if remaining == 0 {
                break;
            }
            total_denoise_steps += 1;
            let noise_t = (remaining as f32 / blk as f32).clamp(0.05, 1.0);
            let act_i32: Vec<i32> = active.iter().map(|&id| id as i32).collect();
            let act_t =
                Tensor::<2, Int>::from_data(TensorData::new(act_i32, [1, blk]), &infer_dev);
            let (v_logits_t, copy_out) = self.forward_active_block_cached(
                act_t,
                &pos_blk,
                &c_mem,
                cached_prefix_kvs.as_deref(),
                &layer_kvs,
                cp_mem_t.as_ref(),
                &mem_bias_4d,
                has_copy.then_some(&copy_bias),
                &[noise_t],
                None,
            );

            // Apply per-position grammar mask + banned-tuple avoidance for Active Inference repair.
            let mut step_bias = gram_bias.clone();
            if !banned_tuples.is_empty() && !hole_positions.is_empty() {
                for (bi, banned) in banned_tuples.iter().enumerate() {
                    if banned.len() != hole_positions.len() {
                        continue;
                    }
                    let mut all_filled_match = true;
                    let mut unfilled_indices = Vec::new();
                    for (hi, &pos) in hole_positions.iter().enumerate() {
                        if is_masked[pos] {
                            unfilled_indices.push((hi, pos));
                        } else if active[pos] != banned[hi] {
                            all_filled_match = false;
                            break;
                        }
                    }
                    if all_filled_match && !unfilled_indices.is_empty() {
                        if unfilled_indices.len() == 1 {
                            let (hi, pos) = unfilled_indices[0];
                            let tid = banned[hi] as usize;
                            if tid < v_size {
                                step_bias[pos * v_size + tid] -= 50.0;
                            }
                        } else {
                            // Prefer targeting the lowest-confidence hole from the failed round
                            // (`banned_focus[bi]`) so retries flip the exact uncertain token rather
                            // than penalizing a high-confidence leading keyword/operator.
                            let focus_target = banned_focus
                                .get(bi)
                                .copied()
                                .flatten()
                                .and_then(|fhi| {
                                    unfilled_indices.iter().copied().find(|&(hi, _)| hi == fhi)
                                });
                            let target = focus_target.unwrap_or_else(|| {
                                unfilled_indices
                                    .iter()
                                    .copied()
                                    .find(|&(hi, _)| {
                                        let t = banned[hi];
                                        t >= 16 && bpe.decode(&[t]) != " "
                                    })
                                    .unwrap_or(unfilled_indices[0])
                            });
                            let (hi, pos) = target;
                            let tid = banned[hi] as usize;
                            if tid < v_size {
                                step_bias[pos * v_size + tid] -= 14.0;
                            }
                        }
                    }
                }
            }
            // Formal Rust/Python ExprBody canvas invariants (multi-token holes only):
            // 1. No two `[COPY_*]` identifiers adjacent with 0 or 1 space between them.
            // 2. No PAD gap before an already-committed non-PAD expression token.
            if hole_positions.len() > 1 {
                for &pos in &hole_positions {
                    if !is_masked[pos] {
                        continue;
                    }
                    let adj_left_copy = (pos > 0 && !is_masked[pos - 1] && is_copy_tid(active[pos - 1]))
                        || (pos >= 2
                            && space_tid.is_some_and(|sp| !is_masked[pos - 1] && active[pos - 1] == sp)
                            && !is_masked[pos - 2]
                            && is_copy_tid(active[pos - 2]));
                    let adj_right_copy = (pos + 1 < blk
                        && !is_masked[pos + 1]
                        && is_copy_tid(active[pos + 1]))
                        || (pos + 2 < blk
                            && space_tid.is_some_and(|sp| !is_masked[pos + 1] && active[pos + 1] == sp)
                            && !is_masked[pos + 2]
                            && is_copy_tid(active[pos + 2]));
                    if adj_left_copy || adj_right_copy {
                        let has_non_copy = match allowed_per_pos.get(pos) {
                            Some(Some(allowed)) => allowed.iter().any(|&t| !is_copy_tid(t)),
                            _ => true,
                        };
                        if has_non_copy {
                            for cs in 0..c_slots {
                                let cid = BPE_COPY_BASE_ID as usize + cs;
                                if cid < v_size {
                                    step_bias[pos * v_size + cid] -= 1.0e4;
                                }
                            }
                        }
                    }

                    let has_right_nonpad = hole_positions
                        .iter()
                        .any(|&q| q > pos && !is_masked[q] && active[q] != BPE_PAD_ID);
                    if has_right_nonpad {
                        step_bias[pos * v_size + BPE_PAD_ID as usize] = -1.0e4;
                    }
                }
            }
            let bias_t =
                Tensor::<3>::from_data(TensorData::new(step_bias, [1, blk, v_size]), &infer_dev);
            let adj_logits = if let (Some((cg_logits_t, cs_logits_t)), Some(z_pre), Some(z_post)) =
                (copy_out, zeros_pre_copy.as_ref(), zeros_post_copy.as_ref())
            {
                let copy_boost = activation::sigmoid(cg_logits_t)
                    * activation::softmax(cs_logits_t, 2).mul_scalar(cfg.copy_gate_boost);
                let copy_boost_full =
                    Tensor::cat(vec![z_pre.clone(), copy_boost, z_post.clone()], 2);
                v_logits_t + bias_t + copy_boost_full
            } else {
                v_logits_t + bias_t
            };

            let probs = activation::softmax(adj_logits, 2);
            let (max_probs_t, best_ids_t) = probs.clone().max_dim_with_indices(2);
            let top1_mask = probs.clone().equal(max_probs_t.clone()).float();
            let probs2 = probs - top1_mask.mul_scalar(2.0);
            let (second_probs_t, second_ids_t) = probs2.max_dim_with_indices(2);

            let top2_probs = Tensor::cat(vec![max_probs_t, second_probs_t], 2)
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
            let top2_ids = Tensor::cat(vec![best_ids_t, second_ids_t], 2)
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                .try_to_vec::<i32>()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?;

            if !top2_probs.iter().all(|x| x.is_finite()) {
                all_finite = false;
                break;
            }

            // (pos, tid, p1, margin)
            let mut cands: Vec<(usize, u16, f32, f32)> = Vec::with_capacity(remaining);
            for &pos in &hole_positions {
                if !is_masked[pos] {
                    continue;
                }
                let mut tid = top2_ids[pos * 2].clamp(0, (v_size - 1) as i32) as u16;
                let p1 = top2_probs[pos * 2].clamp(0.0, 1.0);
                let p2 = top2_probs[pos * 2 + 1].clamp(0.0, 1.0);
                let margin = (p1 - p2).max(0.0);
                // Hard safety invariant: guarantee returned token strictly lies in `allowed_per_pos[pos]`.
                if let Some(Some(allowed)) = allowed_per_pos.get(pos) {
                    if !allowed.contains(&tid) {
                        let tid2 = top2_ids[pos * 2 + 1].clamp(0, (v_size - 1) as i32) as u16;
                        if allowed.contains(&tid2) {
                            tid = tid2;
                        } else if let Some(&fallback) = allowed.first() {
                            tid = fallback;
                        }
                    }
                }
                cands.push((pos, tid, p1, margin));
            }
            // Fast-dLLM confidence-threshold parallel unmasking + 1-by-1 uncertain refinement:
            // commit ALL positions >= `early_exit_conf` in one parallel pass (clearing certain
            // trailing PADs & anchored tokens together), else commit exactly 1 highest-margin token.
            cands.sort_by(|a, b| {
                (b.2 >= cfg.early_exit_conf)
                    .cmp(&(a.2 >= cfg.early_exit_conf))
                    .then_with(|| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| a.0.cmp(&b.0))
            });
            let hi_conf_n = cands
                .iter()
                .filter(|&&(_, _, c, _)| c >= cfg.early_exit_conf)
                .count();
            let all_confident = !cands.is_empty() && hi_conf_n == cands.len();
            let steps_left = max_steps - step;
            let commit_n = if all_confident || steps_left <= 1 {
                cands.len()
            } else if hi_conf_n > 0 {
                hi_conf_n
            } else {
                1
            };
            let mut committed_this_step = 0usize;
            for &(pos, tid, conf, _) in cands.iter().take(commit_n) {
                if hole_positions.len() > 1 && is_copy_tid(tid) && steps_left > 1 {
                    let adj_copy = (pos > 0 && !is_masked[pos - 1] && is_copy_tid(active[pos - 1]))
                        || (pos + 1 < blk && !is_masked[pos + 1] && is_copy_tid(active[pos + 1]))
                        || (pos >= 2
                            && space_tid.is_some_and(|sp| !is_masked[pos - 1] && active[pos - 1] == sp)
                            && !is_masked[pos - 2]
                            && is_copy_tid(active[pos - 2]))
                        || (pos + 2 < blk
                            && space_tid.is_some_and(|sp| !is_masked[pos + 1] && active[pos + 1] == sp)
                            && !is_masked[pos + 2]
                            && is_copy_tid(active[pos + 2]));
                    if adj_copy {
                        continue;
                    }
                }
                active[pos] = tid;
                is_masked[pos] = false;
                remaining = remaining.saturating_sub(1);
                conf_sum += conf;
                conf_cnt += 1;
                committed_this_step += 1;
                if let Some(hi) = hole_positions.iter().position(|&p| p == pos) {
                    hole_confs[hi] = conf;
                }
            }
            if committed_this_step == 0 {
                if let Some(&(pos, tid, conf, _)) = cands.first() {
                    active[pos] = tid;
                    is_masked[pos] = false;
                    remaining = remaining.saturating_sub(1);
                    conf_sum += conf;
                    conf_cnt += 1;
                    if let Some(hi) = hole_positions.iter().position(|&p| p == pos) {
                        hole_confs[hi] = conf;
                    }
                }
            }
        }

        // M86 (`R-176` CDC + `R-132` ReMDM): localized proposal-validation remasking rounds.
        // Zero extra forward passes when the initial proposal is already syntactically valid.
        let mut proposal_remask_rounds_used = 0usize;
        let mut proposal_remasked_tokens = 0usize;
        let mut proposal_valid = true;

        if all_finite && cfg.proposal_remask_rounds > 0 {
            if let Some(val) = validator {
                let mut soft_penalties: Vec<(usize, u16)> = Vec::new();
                for _round in 0..cfg.proposal_remask_rounds {
                    let mut trim_active = active.clone();
                    while trim_active.last() == Some(&BPE_PAD_ID) {
                        trim_active.pop();
                    }
                    let (block_text, tok_offsets) =
                        bpe.decode_with_copy_spans_and_offsets(&trim_active, copy_spans);
                    let full_code = format!("{locked_head}{block_text}{locked_tail}");
                    let invalid_spans = val.validate_proposal(lang_id, &full_code)?;
                    if invalid_spans.is_empty() {
                        proposal_valid = true;
                        break;
                    }
                    proposal_valid = false;

                    let mut remask_positions =
                        crate::proposal_validator::map_invalid_spans_to_hole_positions(
                            &tok_offsets,
                            hole_mask,
                            locked_head.len(),
                            &invalid_spans,
                        );
                    if remask_positions.is_empty() && !hole_positions.is_empty() {
                        // Fallback: remask the single lowest-confidence hole position.
                        if let Some((hi, _)) = hole_positions
                            .iter()
                            .enumerate()
                            .min_by(|&(a, _), &(b, _)| {
                                hole_confs[a]
                                    .partial_cmp(&hole_confs[b])
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                        {
                            remask_positions.push(hole_positions[hi]);
                        }
                    }
                    if remask_positions.is_empty() {
                        break;
                    }

                    // Record soft penalties on the exact violating tokens (avoiding hard lockouts, R-179)
                    // and revert ONLY `remask_positions` back to `[MASK]`.
                    for &pos in &remask_positions {
                        if pos < blk && hole_mask.get(pos).copied().unwrap_or(false) {
                            soft_penalties.push((pos, active[pos]));
                            active[pos] = BPE_MASK_ID;
                            is_masked[pos] = true;
                        }
                    }
                    let mut rem_left = is_masked.iter().filter(|&&m| m).count();
                    if rem_left == 0 {
                        break;
                    }
                    proposal_remask_rounds_used += 1;
                    proposal_remasked_tokens += rem_left;

                    let micro_steps = rem_left.min(max_steps).max(1);
                    for mstep in 0..micro_steps {
                        if rem_left == 0 {
                            break;
                        }
                        total_denoise_steps += 1;
                        let noise_t = (rem_left as f32 / blk as f32).clamp(0.05, 1.0);
                        let act_i32: Vec<i32> = active.iter().map(|&id| id as i32).collect();
                        let act_t = Tensor::<2, Int>::from_data(
                            TensorData::new(act_i32, [1, blk]),
                            &infer_dev,
                        );
                        let (v_logits_t, copy_out) = self.forward_active_block_cached(
                            act_t,
                            &pos_blk,
                            &c_mem,
                            cached_prefix_kvs.as_deref(),
                            &layer_kvs,
                            cp_mem_t.as_ref(),
                            &mem_bias_4d,
                            has_copy.then_some(&copy_bias),
                            &[noise_t],
                            None,
                        );

                        let mut step_bias = gram_bias.clone();
                        for &(p_pos, p_tid) in &soft_penalties {
                            let tid_idx = p_tid as usize;
                            if p_pos < blk && tid_idx < v_size {
                                step_bias[p_pos * v_size + tid_idx] -= 10.0;
                            }
                        }
                        let bias_t = Tensor::<3>::from_data(
                            TensorData::new(step_bias, [1, blk, v_size]),
                            &infer_dev,
                        );
                        let adj_logits = if let (
                            Some((cg_logits_t, cs_logits_t)),
                            Some(z_pre),
                            Some(z_post),
                        ) = (copy_out, zeros_pre_copy.as_ref(), zeros_post_copy.as_ref())
                        {
                            let copy_boost = activation::sigmoid(cg_logits_t)
                                * activation::softmax(cs_logits_t, 2).mul_scalar(cfg.copy_gate_boost);
                            let copy_boost_full =
                                Tensor::cat(vec![z_pre.clone(), copy_boost, z_post.clone()], 2);
                            v_logits_t + bias_t + copy_boost_full
                        } else {
                            v_logits_t + bias_t
                        };

                        let probs = activation::softmax(adj_logits, 2);
                        let (max_probs_t, best_ids_t) = probs.clone().max_dim_with_indices(2);
                        let top1_mask = probs.clone().equal(max_probs_t.clone()).float();
                        let probs2 = probs - top1_mask.mul_scalar(2.0);
                        let (second_probs_t, second_ids_t) = probs2.max_dim_with_indices(2);

                        let top2_probs = Tensor::cat(vec![max_probs_t, second_probs_t], 2)
                            .try_into_data()
                            .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                            .convert::<f32>()
                            .try_to_vec::<f32>()
                            .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
                        let top2_ids = Tensor::cat(vec![best_ids_t, second_ids_t], 2)
                            .try_into_data()
                            .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                            .try_to_vec::<i32>()
                            .map_err(|e| GroundingError::TensorRead(e.to_string()))?;

                        if !top2_probs.iter().all(|x| x.is_finite()) {
                            all_finite = false;
                            break;
                        }

                        let mut cands: Vec<(usize, u16, f32, f32)> = Vec::with_capacity(rem_left);
                        for &pos in &hole_positions {
                            if !is_masked[pos] {
                                continue;
                            }
                            let mut tid = top2_ids[pos * 2].clamp(0, (v_size - 1) as i32) as u16;
                            let p1 = top2_probs[pos * 2].clamp(0.0, 1.0);
                            let p2 = top2_probs[pos * 2 + 1].clamp(0.0, 1.0);
                            let margin = (p1 - p2).max(0.0);
                            if let Some(Some(allowed)) = allowed_per_pos.get(pos) {
                                if !allowed.contains(&tid) {
                                    let tid2 =
                                        top2_ids[pos * 2 + 1].clamp(0, (v_size - 1) as i32) as u16;
                                    if allowed.contains(&tid2) {
                                        tid = tid2;
                                    } else if let Some(&fallback) = allowed.first() {
                                        tid = fallback;
                                    }
                                }
                            }
                            cands.push((pos, tid, p1, margin));
                        }
                        cands.sort_by(|a, b| {
                            b.3.partial_cmp(&a.3)
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then_with(|| {
                                    b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal)
                                })
                                .then_with(|| a.0.cmp(&b.0))
                        });
                        let steps_left = micro_steps - mstep;
                        let commit_n = if steps_left <= 1 { cands.len() } else { 1 };
                        for &(pos, tid, conf, _) in cands.iter().take(commit_n) {
                            active[pos] = tid;
                            is_masked[pos] = false;
                            rem_left = rem_left.saturating_sub(1);
                            conf_sum += conf;
                            conf_cnt += 1;
                            if let Some(hi) = hole_positions.iter().position(|&p| p == pos) {
                                hole_confs[hi] = conf;
                            }
                        }
                    }
                    if !all_finite {
                        break;
                    }
                }

                // Final validity check if we executed at least one remask round.
                if all_finite && !proposal_valid {
                    let mut trim_active = active.clone();
                    while trim_active.last() == Some(&BPE_PAD_ID) {
                        trim_active.pop();
                    }
                    let (block_text, _) =
                        bpe.decode_with_copy_spans_and_offsets(&trim_active, copy_spans);
                    let full_code = format!("{locked_head}{block_text}{locked_tail}");
                    proposal_valid = val.validate_proposal(lang_id, &full_code)?.is_empty();
                }
            }
        }

        let weakest_hole_idx = hole_positions
            .iter()
            .enumerate()
            .filter(|&(hi, &pos)| {
                let tok = active[pos];
                tok != BPE_PAD_ID
                    || hi == 0
                    || active[hole_positions[hi - 1]] != BPE_PAD_ID
            })
            .min_by(|&(hi_a, _), &(hi_b, _)| {
                hole_confs[hi_a]
                    .partial_cmp(&hole_confs[hi_b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(hi, _)| hi);

        // Trim trailing PAD tokens from the template block.
        let mut out_ids = active;
        while out_ids.last() == Some(&BPE_PAD_ID) {
            out_ids.pop();
        }
        let copy_hits = out_ids
            .iter()
            .filter(|&&id| {
                id >= BPE_COPY_BASE_ID && id < BPE_COPY_BASE_ID + (c_slots as u16)
            })
            .count();
        let text = bpe.decode_with_copy_spans(&out_ids, copy_spans);
        let elapsed_ms = t_total.elapsed().as_secs_f32() * 1000.0;
        let mean_confidence = if conf_cnt > 0 {
            conf_sum / (conf_cnt as f32)
        } else {
            1.0
        };
        Ok(VocoderDecodeResult {
            text,
            token_ids: out_ids,
            blocks_generated: 1,
            total_denoise_steps,
            mean_block_ms: elapsed_ms,
            total_ms: elapsed_ms,
            mean_confidence,
            copy_hits,
            all_finite,
            weakest_hole_idx,
            remask_revisions: proposal_remasked_tokens,
            proposal_remask_rounds_used,
            proposal_remasked_tokens,
            proposal_valid,
        })
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), GroundingError> {
        crate::save_module_checkpoint_fp32(self, path).map_err(GroundingError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, GroundingError> {
        crate::load_module_checkpoint_cast(self, path).map_err(GroundingError::Store)
    }

    /// Pre-uploaded bucket-mask variant of [`Self::forward_block_backbone_with_adapter`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block_backbone_with_adapter_cached(
        &self,
        seq_ids: Tensor<2, Int>,
        masks: &VocoderBucketMasks,
        slots: Tensor<3>,
        slot_mask: Tensor<2>,
        cond: Tensor<2>,
        copy_keys: Tensor<3>,
        copy_mask: Tensor<2>,
        noise_t_vals: &[f32],
        adapter: Option<&TextVocoderLangAdapter>,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let Some(adp) = adapter else {
            return self.forward_block_backbone_cached(
                seq_ids,
                masks,
                slots,
                slot_mask,
                cond,
                copy_keys,
                copy_mask,
                noise_t_vals,
            );
        };
        let [b, total_len] = seq_ids.dims();
        let device = seq_ids.device();
        let pos_e = self.pos_embed.forward(masks.pos_t.clone());
        let (memory, c_mem, cp_mem, mem_bias_4d, copy_bias) =
            self.prepare_memory(slots, slot_mask, cond, copy_keys, copy_mask);

        let tok_e = self.token_embed.forward(seq_ids);
        let mut h = tok_e + pos_e;
        // M107 / R-260 (MAD-X): Invertible input-embedding residual adapter (zero-init identity).
        h = h.clone() + adp.emb_residual(h);
        let t_sin = sinusoidal_time_embedding(noise_t_vals, 64);
        let t_in = Tensor::<2>::from_data(TensorData::new(t_sin, [b, 64]), &device);
        let t_emb = self
            .time_fc2
            .forward(activation::gelu(self.time_fc1.forward(t_in)))
            .reshape([b, 1, self.d_model]);
        h = h + (t_emb + c_mem) * masks.blk_mask_t.clone();
        for (li, layer) in self.layers.iter().enumerate() {
            h = layer.forward(h, &masks.self_bias_4d, &memory, &mem_bias_4d);
            if let Some(la) = adp.layers.get(li) {
                h = la.apply_residual(h);
            }
        }
        let h_blk = self
            .final_norm
            .forward(h.slice([0..b, masks.prefix_len..total_len, 0..self.d_model]));
        let copy_gate_logits = self.copy_gate.forward(h_blk.clone());
        let q_copy = self.copy_q.forward(h_blk.clone());
        let scale = 1.0f32 / (self.d_model as f32).sqrt();
        let copy_slot_logits = q_copy.matmul(cp_mem.swap_dims(1, 2)).mul_scalar(scale) + copy_bias;
        (h_blk, copy_gate_logits, copy_slot_logits)
    }

    /// Adapter-aware backbone forward pass (`M99` per-language residual adapters).
    /// When `adapter` is `None`, matches [`Self::forward_block_backbone`] bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block_backbone_with_adapter(
        &self,
        seq_ids: Tensor<2, Int>,
        prefix_len: usize,
        slots: Tensor<3>,
        slot_mask: Tensor<2>,
        cond: Tensor<2>,
        copy_keys: Tensor<3>,
        copy_mask: Tensor<2>,
        noise_t_vals: &[f32],
        adapter: Option<&TextVocoderLangAdapter>,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let total_len = seq_ids.dims()[1];
        let device = seq_ids.device();
        let masks = VocoderBucketMasks::new(total_len, prefix_len, &device);
        self.forward_block_backbone_with_adapter_cached(
            seq_ids,
            &masks,
            slots,
            slot_mask,
            cond,
            copy_keys,
            copy_mask,
            noise_t_vals,
            adapter,
        )
    }

    /// Adapter-aware LM head projection `[B, blk, d] -> [B, blk, vocab_size]`.
    pub fn forward_lm_head_with_adapter(
        &self,
        h_blk: Tensor<3>,
        adapter: Option<&TextVocoderLangAdapter>,
    ) -> Tensor<3> {
        let base = self.lm_head.forward(h_blk.clone());
        if let Some(adp) = adapter {
            base + adp.lm_residual_3d(h_blk)
        } else {
            base
        }
    }

    /// Adapter-aware 2D LM head projection `[N_masked, d] -> [N_masked, vocab_size]`.
    pub fn forward_lm_head_2d_with_adapter(
        &self,
        h_2d: Tensor<2>,
        adapter: Option<&TextVocoderLangAdapter>,
    ) -> Tensor<2> {
        let base = self.lm_head.forward(h_2d.clone());
        if let Some(adp) = adapter {
            base + adp.lm_residual_2d(h_2d)
        } else {
            base
        }
    }

    /// Adapter-aware full block forward pass.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block_with_adapter(
        &self,
        seq_ids: Tensor<2, Int>,
        prefix_len: usize,
        slots: Tensor<3>,
        slot_mask: Tensor<2>,
        cond: Tensor<2>,
        copy_keys: Tensor<3>,
        copy_mask: Tensor<2>,
        noise_t_vals: &[f32],
        adapter: Option<&TextVocoderLangAdapter>,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let (h_blk, cg, cs) = self.forward_block_backbone_with_adapter(
            seq_ids,
            prefix_len,
            slots,
            slot_mask,
            cond,
            copy_keys,
            copy_mask,
            noise_t_vals,
            adapter,
        );
        let logits = self.forward_lm_head_with_adapter(h_blk, adapter);
        (logits, cg, cs)
    }

    /// Adapter-aware multi-block generation (`M107`/`M111`: `ReMDM` + adaptive CFG + `PUNT`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_blocks_with_adapter(
        &self,
        bpe: &ByteBpeTokenizer,
        slots: &[Vec<f32>],
        cond: &[f32; VOCODER_COND_DIM],
        copy_keys: &[Vec<f32>],
        copy_spans: &[String],
        cfg: &VocoderDecodeConfig,
        adapter: Option<&TextVocoderLangAdapter>,
        device: &Device,
    ) -> Result<VocoderDecodeResult, GroundingError> {
        self.generate_blocks_impl(bpe, slots, cond, copy_keys, copy_spans, cfg, adapter, device)
    }

    /// `M99`/`M107` Retrieve-and-Inpaint canvas decoder: locks every position where `hole_mask[p] == false`
    /// (including `Plane-3` `BPE_COPY_BASE_ID + k` tokens) and iteratively unmasks `hole_mask[p] == true`
    /// positions using chunked block-causal `BD3-LM` (supports `B=4`/`B=8` templates longer than
    /// `self.block_size`), `PUNT`-style non-adjacent margin commit, and `ReMDM` remasking refinement.
    #[allow(clippy::too_many_arguments)]
    pub fn inpaint_canvas_with_adapter(
        &self,
        bpe: &ByteBpeTokenizer,
        prefix_ids: &[u16],
        template_block: &[u16],
        hole_mask: &[bool],
        slots: &[Vec<f32>],
        cond: &[f32; VOCODER_COND_DIM],
        copy_keys: &[Vec<f32>],
        copy_spans: &[String],
        denoise_steps: usize,
        temperature: f32,
        seed: u64,
        adapter: Option<&TextVocoderLangAdapter>,
        device: &Device,
    ) -> Result<VocoderDecodeResult, GroundingError> {
        // M107: Chunked block-causal delegation when template exceeds `self.block_size` (e.g. B=4 / B=8).
        if template_block.len() > self.block_size {
            let t_chunk_all = Instant::now();
            let blk = self.block_size.max(1);
            let max_pref = self.max_seq_len.saturating_sub(blk);
            let mut running_pref: Vec<u16> = prefix_ids.to_vec();
            let mut merged_ids: Vec<u16> = Vec::with_capacity(template_block.len());
            let mut total_steps = 0usize;
            let mut total_copy_hits = 0usize;
            let mut conf_sum = 0.0f32;
            let mut chunks = 0usize;
            let mut total_remask = 0usize;
            let mut all_finite = true;
            let mut off = 0usize;
            while off < template_block.len() {
                let end = (off + blk).min(template_block.len());
                let slice_tpl = &template_block[off..end];
                let slice_hole = if off < hole_mask.len() {
                    &hole_mask[off..end.min(hole_mask.len())]
                } else {
                    &[]
                };
                if slice_tpl.iter().all(|&t| t == BPE_PAD_ID)
                    && slice_hole.iter().all(|&h| !h)
                {
                    break;
                }
                let p_start = running_pref.len().saturating_sub(max_pref);
                let res = self.inpaint_canvas_with_adapter(
                    bpe,
                    &running_pref[p_start..],
                    slice_tpl,
                    slice_hole,
                    slots,
                    cond,
                    copy_keys,
                    copy_spans,
                    denoise_steps,
                    temperature,
                    seed ^ ((chunks as u64 + 1) * 0x9E37),
                    adapter,
                    device,
                )?;
                all_finite &= res.all_finite;
                total_steps += res.total_denoise_steps;
                total_copy_hits += res.copy_hits;
                conf_sum += res.mean_confidence;
                total_remask += res.remask_revisions;
                chunks += 1;
                merged_ids.extend_from_slice(&res.token_ids);
                running_pref.extend(res.token_ids.iter().copied().filter(|&t| t != BPE_PAD_ID));
                off = end;
            }
            let elapsed_ms = t_chunk_all.elapsed().as_secs_f32() * 1000.0;
            let text = bpe.decode_with_copy_spans(&merged_ids, copy_spans);
            return Ok(VocoderDecodeResult {
                token_ids: merged_ids,
                text,
                blocks_generated: chunks.max(1),
                total_denoise_steps: total_steps,
                mean_block_ms: elapsed_ms / (chunks.max(1) as f32),
                total_ms: elapsed_ms,
                copy_hits: total_copy_hits,
                mean_confidence: conf_sum / (chunks.max(1) as f32),
                all_finite,
                weakest_hole_idx: None,
                remask_revisions: total_remask,
                proposal_remask_rounds_used: 0,
                proposal_remasked_tokens: 0,
                proposal_valid: true,
            });
        }
        let t_total = Instant::now();
        let infer_dev = device.clone().without_autodiff();
        let k_slots = self.max_slots;
        let c_slots = self.max_copy_slots;
        let blk = template_block.len().min(self.block_size).max(1);
        let pref_len = prefix_ids.len().min(self.max_seq_len.saturating_sub(blk));
        let total_len = pref_len + blk;
        let v_size = self.vocab_size;

        let mut s_flat = vec![0.0f32; k_slots * self.slot_dim];
        let mut s_mask = vec![0.0f32; k_slots];
        for (i, sv) in slots.iter().take(k_slots).enumerate() {
            if sv.len() == self.slot_dim {
                s_flat[i * self.slot_dim..(i + 1) * self.slot_dim].copy_from_slice(sv);
                s_mask[i] = 1.0;
            }
        }
        if s_mask.iter().all(|&m| m == 0.0) {
            s_mask[0] = 1.0;
        }
        let slots_t = Tensor::<3>::from_data(
            TensorData::new(s_flat, [1, k_slots, self.slot_dim]),
            &infer_dev,
        );
        let slot_mask_t = Tensor::<2>::from_data(TensorData::new(s_mask, [1, k_slots]), &infer_dev);
        let cond_t = Tensor::<2>::from_data(
            TensorData::new(cond.to_vec(), [1, VOCODER_COND_DIM]),
            &infer_dev,
        );

        let n_copy = copy_spans.len().min(c_slots);
        let mut ck_flat = vec![0.0f32; c_slots * self.slot_dim];
        let mut ck_mask = vec![0.0f32; c_slots];
        for (i, kv) in copy_keys.iter().take(n_copy).enumerate() {
            if kv.len() == self.slot_dim {
                ck_flat[i * self.slot_dim..(i + 1) * self.slot_dim].copy_from_slice(kv);
                ck_mask[i] = 1.0;
            }
        }
        let copy_keys_t = Tensor::<3>::from_data(
            TensorData::new(ck_flat, [1, c_slots, self.slot_dim]),
            &infer_dev,
        );
        let copy_mask_t = Tensor::<2>::from_data(TensorData::new(ck_mask, [1, c_slots]), &infer_dev);

        let mut work = vec![BPE_PAD_ID; blk];
        let mut is_masked = vec![false; blk];
        for i in 0..blk {
            let locked = !hole_mask.get(i).copied().unwrap_or(false);
            if locked {
                work[i] = template_block[i];
                is_masked[i] = false;
            } else {
                work[i] = BPE_MASK_ID;
                is_masked[i] = true;
            }
        }

        let total_holes = is_masked.iter().filter(|&&m| m).count();
        let steps = denoise_steps.max(1);
        let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
        let next_f32 = |st: &mut u64| -> f32 {
            *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z = z ^ (z >> 31);
            ((z >> 40) as f32) / ((1u32 << 24) as f32)
        };

        let mut all_finite = true;
        let mut conf_sum = 0.0f32;
        let mut conf_cnt = 0usize;
        let mut steps_used = 0usize;
        let mut remask_revisions = 0usize;
        let mut hole_conf = vec![1.0f32; blk];
        let orig_hole = is_masked.clone();

        // M105: Precompute tokens disallowed inside non-trailing interior `[MASK]` holes
        // (empty/whitespace, punctuation fragments, or stray 1-char alphabetic subwords).
        let interior_banned: Vec<bool> = (0..v_size)
            .map(|tid| {
                let s = bpe.decode(&[tid as u16]);
                let tr = s.trim();
                if tr.is_empty() {
                    return true;
                }
                if tr
                    .chars()
                    .any(|c| matches!(c, '"' | ',' | '.' | ';' | ':' | '(' | ')' | '!' | '?'))
                {
                    return true;
                }
                let mut chs = tr.chars();
                if let (Some(c), None) = (chs.next(), chs.next()) {
                    if c.is_alphabetic() {
                        let lc = c.to_lowercase().next().unwrap_or(c);
                        return !matches!(lc, 'a' | 'i' | 'o' | 'e' | 'é' | 'á' | 'à' | 'y' | 'u' | 'ó');
                    }
                }
                // M106b: Reject detached non-word suffix stubs inside non-trailing holes (e.g. "is ed feline").
                let low = tr.to_lowercase();
                matches!(
                    low.as_str(),
                    "ed" | "ing" | "ly" | "tion" | "ment" | "ness" | "ão" | "ção"
                )
            })
            .collect();

        if total_holes > 0 {
            let non_pad_len = work.iter().filter(|&&tok| tok != BPE_PAD_ID).count().max(1);
            let mut seq_buf = Vec::with_capacity(total_len);
            for step in 0..steps {
                let remaining: Vec<usize> = is_masked
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &m)| if m { Some(i) } else { None })
                    .collect();
                if remaining.is_empty() {
                    break;
                }
                steps_used += 1;
                // M105: Pass true active mask ratio matching `t in [0.12, 0.42]` partial-mask training.
                let t_val = ((remaining.len() as f32) / (non_pad_len as f32)).clamp(0.05, 1.0);
                seq_buf.clear();
                seq_buf.extend(prefix_ids.iter().take(pref_len).map(|&x| x as i32));
                seq_buf.extend(work.iter().map(|&x| x as i32));
                let seq_t = Tensor::<2, Int>::from_data(
                    TensorData::new(seq_buf.clone(), [1, total_len]),
                    &infer_dev,
                );
                let (logits_t, _, _) = self.forward_block_with_adapter(
                    seq_t,
                    pref_len,
                    slots_t.clone(),
                    slot_mask_t.clone(),
                    cond_t.clone(),
                    copy_keys_t.clone(),
                    copy_mask_t.clone(),
                    &[t_val],
                    adapter,
                );
                let logits = logits_t
                    .to_data()
                    .try_to_vec::<f32>()
                    .map_err(|e| GroundingError::TensorRead(format!("{e:?}")))?;
                if !logits.iter().all(|x| x.is_finite()) {
                    all_finite = false;
                    break;
                }

                // Rank remaining masked positions by top-1 confidence (or Gumbel-perturbed confidence).
                let inv_temp = if temperature > 1e-3 {
                    1.0 / temperature.clamp(0.05, 2.0)
                } else {
                    1.0
                };
                let mut candidates: Vec<(usize, u16, f32)> = Vec::with_capacity(remaining.len());
                for &pos in &remaining {
                    let row = &logits[pos * v_size..(pos + 1) * v_size];
                    let has_locked_after = (pos + 1..blk)
                        .any(|j| !is_masked[j] && work[j] != BPE_PAD_ID);
                    let mut best_id = BPE_EOS_ID;
                    let mut best_score = f32::NEG_INFINITY;
                    let mut max_raw = f32::NEG_INFINITY;
                    for (tid, &lv) in row.iter().enumerate() {
                        // Suppress PAD, MASK, BOS, unused COPY tokens, and EOS/EOB/junk fragments inside non-trailing holes.
                        if tid == BPE_PAD_ID as usize
                            || tid == BPE_MASK_ID as usize
                            || tid == BPE_BOS_ID as usize
                            || (has_locked_after
                                && (tid == BPE_EOS_ID as usize
                                    || tid == BPE_EOB_ID as usize
                                    || interior_banned[tid]))
                            || (tid >= BPE_COPY_BASE_ID as usize
                                && tid < (BPE_COPY_BASE_ID as usize + c_slots))
                        {
                            continue;
                        }
                        if lv > max_raw {
                            max_raw = lv;
                        }
                        let s = if temperature > 1e-3 {
                            let u = next_f32(&mut rng).clamp(1e-6, 1.0 - 1e-6);
                            let g = -(-u.ln()).ln();
                            lv * inv_temp + g * 0.65
                        } else {
                            lv
                        };
                        if s > best_score {
                            best_score = s;
                            best_id = tid as u16;
                        }
                    }
                    // Safe fallback if every token was masked out by interior_banned.
                    if best_score == f32::NEG_INFINITY {
                        for (tid, &lv) in row.iter().enumerate() {
                            if tid == BPE_PAD_ID as usize
                                || tid == BPE_MASK_ID as usize
                                || tid == BPE_BOS_ID as usize
                                || (tid >= BPE_COPY_BASE_ID as usize
                                    && tid < (BPE_COPY_BASE_ID as usize + c_slots))
                            {
                                continue;
                            }
                            if lv > max_raw {
                                max_raw = lv;
                            }
                            if lv > best_score {
                                best_score = lv;
                                best_id = tid as u16;
                            }
                        }
                    }
                    let mut denom = 0.0f32;
                    for (tid, &lv) in row.iter().enumerate() {
                        if tid == BPE_PAD_ID as usize
                            || tid == BPE_MASK_ID as usize
                            || tid == BPE_BOS_ID as usize
                        {
                            continue;
                        }
                        denom += (lv - max_raw).exp();
                    }
                    let conf = if denom > 0.0 {
                        ((row[best_id as usize] - max_raw).exp() / denom).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    candidates.push((pos, best_id, conf));
                }
                candidates.sort_by(|a, b| b.2.total_cmp(&a.2));
                let target_commit = if step + 1 >= steps {
                    candidates.len()
                } else {
                    remaining.len().div_ceil(steps - step).max(1)
                };
                // M107 / R-256 (PUNT): on multi-hole blocks, avoid unmasking immediately adjacent
                // holes in the same parallel step when non-adjacent candidates are available.
                let mut committed_this_step: Vec<usize> = Vec::with_capacity(target_commit);
                if total_holes >= 2 && target_commit < candidates.len() {
                    for &(pos, tid, conf) in &candidates {
                        if committed_this_step.len() >= target_commit {
                            break;
                        }
                        if committed_this_step.iter().any(|&p| p.abs_diff(pos) == 1) {
                            continue;
                        }
                        work[pos] = tid;
                        is_masked[pos] = false;
                        hole_conf[pos] = conf;
                        conf_sum += conf;
                        conf_cnt += 1;
                        committed_this_step.push(pos);
                    }
                }
                for &(pos, tid, conf) in &candidates {
                    if committed_this_step.len() >= target_commit {
                        break;
                    }
                    if committed_this_step.contains(&pos) {
                        continue;
                    }
                    work[pos] = tid;
                    is_masked[pos] = false;
                    hole_conf[pos] = conf;
                    conf_sum += conf;
                    conf_cnt += 1;
                    committed_this_step.push(pos);
                }
            }
            // M107 / R-254 (ReMDM): On multi-hole blocks, remask & refine the single weakest
            // committed hole when its confidence falls below 0.55.
            if total_holes >= 2 && all_finite {
                if let Some((weak_pos, &weak_c)) = orig_hole
                    .iter()
                    .enumerate()
                    .filter(|(_, &was_h)| was_h)
                    .map(|(p, _)| (p, &hole_conf[p]))
                    .min_by(|a, b| a.1.total_cmp(b.1))
                {
                    if weak_c < 0.55 {
                        work[weak_pos] = BPE_MASK_ID;
                        let non_pad_len = work.iter().filter(|&&tok| tok != BPE_PAD_ID).count().max(1);
                        let t_val = (1.0f32 / (non_pad_len as f32)).clamp(0.05, 1.0);
                        seq_buf.clear();
                        seq_buf.extend(prefix_ids.iter().take(pref_len).map(|&x| x as i32));
                        seq_buf.extend(work.iter().map(|&x| x as i32));
                        let seq_t = Tensor::<2, Int>::from_data(
                            TensorData::new(seq_buf.clone(), [1, total_len]),
                            &infer_dev,
                        );
                        let (logits_t, _, _) = self.forward_block_with_adapter(
                            seq_t,
                            pref_len,
                            slots_t.clone(),
                            slot_mask_t.clone(),
                            cond_t.clone(),
                            copy_keys_t.clone(),
                            copy_mask_t.clone(),
                            &[t_val],
                            adapter,
                        );
                        if let Ok(logits) = logits_t.to_data().try_to_vec::<f32>() {
                            let row = &logits[weak_pos * v_size..(weak_pos + 1) * v_size];
                            let has_locked_after = (weak_pos + 1..blk)
                                .any(|j| work[j] != BPE_PAD_ID && work[j] != BPE_MASK_ID);
                            let mut best_id = BPE_EOS_ID;
                            let mut best_lv = f32::NEG_INFINITY;
                            for (tid, &lv) in row.iter().enumerate() {
                                if !lv.is_finite()
                                    || tid == BPE_PAD_ID as usize
                                    || tid == BPE_MASK_ID as usize
                                    || tid == BPE_BOS_ID as usize
                                    || (has_locked_after
                                        && (tid == BPE_EOS_ID as usize
                                            || tid == BPE_EOB_ID as usize
                                            || interior_banned[tid]))
                                    || (tid >= BPE_COPY_BASE_ID as usize
                                        && tid < (BPE_COPY_BASE_ID as usize + c_slots))
                                {
                                    continue;
                                }
                                if lv > best_lv {
                                    best_lv = lv;
                                    best_id = tid as u16;
                                }
                            }
                            if best_lv.is_finite() {
                                work[weak_pos] = best_id;
                                remask_revisions = 1;
                            }
                        }
                    }
                }
            }
        }

        let mut copy_hits = 0usize;
        for &tid in &work {
            if tid >= BPE_COPY_BASE_ID && (tid - BPE_COPY_BASE_ID) < n_copy as u16 {
                copy_hits += 1;
            }
        }
        let text = bpe.decode_with_copy_spans(&work, copy_spans);
        let mean_confidence = if conf_cnt > 0 {
            conf_sum / (conf_cnt as f32)
        } else {
            1.0
        };
        let elapsed_ms = t_total.elapsed().as_secs_f32() * 1000.0;
        Ok(VocoderDecodeResult {
            token_ids: work,
            text,
            blocks_generated: 1,
            total_denoise_steps: steps_used,
            mean_block_ms: elapsed_ms,
            total_ms: elapsed_ms,
            copy_hits,
            mean_confidence,
            all_finite,
            weakest_hole_idx: None,
            remask_revisions,
            proposal_remask_rounds_used: 0,
            proposal_remasked_tokens: 0,
            proposal_valid: true,
        })
    }
}

// ---------------------------------------------------------------------------
// M99: Per-Language Low-Rank Residual Adapters (`<= 20 MB` FP32 / lang)
// ---------------------------------------------------------------------------

/// Configuration for a lazy-loaded per-language residual adapter (`M99`, `R-150`, `R-246`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextVocoderLangAdapterConfig {
    pub lang: String,
    pub d_model: usize,
    pub n_layers: usize,
    pub vocab_size: usize,
    pub rank: usize,
    pub lm_rank: usize,
}

impl TextVocoderLangAdapterConfig {
    /// Default `Desktop60M` adapter sizing (`rank=96`, `lm_rank=128` -> `~4.13M` params / `15.75 MiB` FP32).
    pub fn for_vocoder(lang: &str, voc_cfg: &TextVocoderConfig) -> Self {
        let rank = (voc_cfg.d_model / 5).clamp(16, 96);
        let lm_rank = (voc_cfg.d_model / 4).clamp(16, 128);
        Self {
            lang: lang.trim().to_ascii_lowercase(),
            d_model: voc_cfg.d_model,
            n_layers: voc_cfg.n_layers,
            vocab_size: voc_cfg.vocab_size,
            rank,
            lm_rank,
        }
    }

    pub fn meta_path_for_ckpt(ckpt_path: &Path) -> std::path::PathBuf {
        TextVocoderConfig::meta_path_for_ckpt(ckpt_path)
    }

    pub fn save_meta_for_ckpt(&self, ckpt_path: &Path) -> Result<(), GroundingError> {
        let meta_path = Self::meta_path_for_ckpt(ckpt_path);
        if let Some(parent) = meta_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| GroundingError::Store(format!("adapter meta mkdir failed: {e}")))?;
            }
        }
        let json = serde_json::to_vec_pretty(self)
            .map_err(|e| GroundingError::Store(format!("adapter meta serialize failed: {e}")))?;
        let tmp = meta_path.with_extension("json.part");
        std::fs::write(&tmp, json)
            .map_err(|e| GroundingError::Store(format!("adapter meta write failed: {e}")))?;
        std::fs::rename(&tmp, &meta_path)
            .map_err(|e| GroundingError::Store(format!("adapter meta rename failed: {e}")))?;
        Ok(())
    }

    pub fn load_or_default_for_ckpt(
        ckpt_path: &Path,
        lang: &str,
        voc_cfg: &TextVocoderConfig,
    ) -> Self {
        let meta_path = Self::meta_path_for_ckpt(ckpt_path);
        if meta_path.is_file() {
            if let Ok(bytes) = std::fs::read(&meta_path) {
                if let Ok(cfg) = serde_json::from_slice::<Self>(&bytes) {
                    return cfg;
                }
            }
        }
        Self::for_vocoder(lang, voc_cfg)
    }
}

/// Low-rank bottleneck residual block applied after each frozen `BlockDiffusionLayer`.
#[derive(Module, Debug)]
pub struct LangAdapterLayer {
    attn_down: Linear,
    attn_up: Linear,
    ff_down: Linear,
    ff_up: Linear,
}

impl LangAdapterLayer {
    pub fn new(d_model: usize, rank: usize, device: &Device) -> Self {
        let std = (2.0 / (d_model + rank) as f64).sqrt();
        let down_init = Initializer::Normal { mean: 0.0, std };
        let up_init = Initializer::Zeros;
        Self {
            attn_down: LinearConfig::new(d_model, rank)
                .with_bias(false)
                .with_initializer(down_init.clone())
                .init(device),
            attn_up: LinearConfig::new(rank, d_model)
                .with_bias(false)
                .with_initializer(up_init.clone())
                .init(device),
            ff_down: LinearConfig::new(d_model, rank)
                .with_bias(false)
                .with_initializer(down_init)
                .init(device),
            ff_up: LinearConfig::new(rank, d_model)
                .with_bias(false)
                .with_initializer(up_init)
                .init(device),
        }
    }

    pub fn apply_residual(&self, h: Tensor<3>) -> Tensor<3> {
        let a = self.attn_up.forward(activation::gelu(self.attn_down.forward(h.clone())));
        let x = h + a;
        let f = self.ff_up.forward(activation::gelu(self.ff_down.forward(x.clone())));
        x + f
    }

    pub fn param_count(&self) -> usize {
        self.attn_down.weight.val().dims().iter().product::<usize>()
            + self.attn_up.weight.val().dims().iter().product::<usize>()
            + self.ff_down.weight.val().dims().iter().product::<usize>()
            + self.ff_up.weight.val().dims().iter().product::<usize>()
    }
}

/// Detached per-language adapter for `TextVocoder` (`M99` + `M107` `MAD-X` invertible input
/// embedding residual; `~4.23M` params / `16.13 MiB` FP32 on `Desktop60M`, `<= 20 MiB`).
#[derive(Module, Debug)]
pub struct TextVocoderLangAdapter {
    pub layers: Vec<LangAdapterLayer>,
    emb_down: Linear,
    emb_up: Linear,
    lm_down: Linear,
    lm_up: Linear,
}

impl TextVocoderLangAdapter {
    pub fn new(cfg: &TextVocoderLangAdapterConfig, device: &Device) -> Self {
        let layers = (0..cfg.n_layers)
            .map(|_| LangAdapterLayer::new(cfg.d_model, cfg.rank, device))
            .collect();
        let emb_std = (2.0 / (cfg.d_model + cfg.rank) as f64).sqrt();
        let down_std = (2.0 / (cfg.d_model + cfg.lm_rank) as f64).sqrt();
        Self {
            layers,
            emb_down: LinearConfig::new(cfg.d_model, cfg.rank)
                .with_bias(false)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: emb_std,
                })
                .init(device),
            emb_up: LinearConfig::new(cfg.rank, cfg.d_model)
                .with_bias(false)
                .with_initializer(Initializer::Zeros)
                .init(device),
            lm_down: LinearConfig::new(cfg.d_model, cfg.lm_rank)
                .with_bias(false)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: down_std,
                })
                .init(device),
            lm_up: LinearConfig::new(cfg.lm_rank, cfg.vocab_size)
                .with_bias(false)
                .with_initializer(Initializer::Zeros)
                .init(device),
        }
    }

    pub fn emb_residual(&self, h: Tensor<3>) -> Tensor<3> {
        self.emb_up.forward(activation::gelu(self.emb_down.forward(h)))
    }

    pub fn lm_residual_3d(&self, h: Tensor<3>) -> Tensor<3> {
        self.lm_up.forward(activation::gelu(self.lm_down.forward(h)))
    }

    pub fn lm_residual_2d(&self, h: Tensor<2>) -> Tensor<2> {
        self.lm_up.forward(activation::gelu(self.lm_down.forward(h)))
    }

    pub fn param_count(&self) -> usize {
        let layer_p: usize = self.layers.iter().map(LangAdapterLayer::param_count).sum();
        let emb_p = self.emb_down.weight.val().dims().iter().product::<usize>()
            + self.emb_up.weight.val().dims().iter().product::<usize>();
        let lm_p = self.lm_down.weight.val().dims().iter().product::<usize>()
            + self.lm_up.weight.val().dims().iter().product::<usize>();
        layer_p + emb_p + lm_p
    }

    pub fn ram_bytes_fp32(&self) -> usize {
        self.param_count() * std::mem::size_of::<f32>()
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), GroundingError> {
        crate::save_module_checkpoint_fp32(self, path).map_err(GroundingError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, GroundingError> {
        crate::load_module_checkpoint_cast(self, path).map_err(GroundingError::Store)
    }
}

/// Lazy-loading cache holding **at most 1** active per-language adapter in memory (`<= 20 MB`).
pub struct LazyLangAdapterCache {
    ckpt_dir: std::path::PathBuf,
    voc_cfg: TextVocoderConfig,
    active: Option<(String, TextVocoderLangAdapter)>,
}

impl LazyLangAdapterCache {
    pub fn new(ckpt_dir: impl Into<std::path::PathBuf>, voc_cfg: TextVocoderConfig) -> Self {
        Self {
            ckpt_dir: ckpt_dir.into(),
            voc_cfg,
            active: None,
        }
    }

    pub fn set_ckpt_dir(&mut self, ckpt_dir: impl Into<std::path::PathBuf>) {
        self.ckpt_dir = ckpt_dir.into();
        self.active = None;
    }

    pub fn ckpt_path_for(&self, lang: &str) -> std::path::PathBuf {
        let l = lang.trim().to_ascii_lowercase();
        let short = l.split(['-', '_']).next().unwrap_or("en");
        self.ckpt_dir
            .join(format!("text_vocoder_adapter_{short}_{}d.bpk", self.voc_cfg.slot_dim))
    }

    /// Returns the active adapter for `lang`, evicting any previously loaded language first.
    pub fn get_or_load(&mut self, lang: &str, device: &Device) -> Option<&TextVocoderLangAdapter> {
        let short = lang
            .trim()
            .to_ascii_lowercase()
            .split(['-', '_'])
            .next()
            .unwrap_or("en")
            .to_string();
        if self.active.as_ref().map(|(l, _)| l.as_str()) == Some(short.as_str()) {
            return self.active.as_ref().map(|(_, a)| a);
        }
        let path = self.ckpt_path_for(&short);
        if !path.is_file() {
            return None;
        }
        let adp_cfg = TextVocoderLangAdapterConfig::load_or_default_for_ckpt(&path, &short, &self.voc_cfg);
        let infer_dev = device.clone().without_autodiff();
        match TextVocoderLangAdapter::new(&adp_cfg, &infer_dev).load_checkpoint(&path) {
            Ok(adp) => {
                self.active = Some((short, adp));
                self.active.as_ref().map(|(_, a)| a)
            }
            Err(_) => {
                self.active = None;
                None
            }
        }
    }

    pub fn active_lang(&self) -> Option<&str> {
        self.active.as_ref().map(|(l, _)| l.as_str())
    }

    pub fn active_adapter_ram_mb(&self) -> f32 {
        self.active
            .as_ref()
            .map(|(_, a)| (a.ram_bytes_fp32() as f32) / (1024.0 * 1024.0))
            .unwrap_or(0.0)
    }

    pub fn unload(&mut self) {
        self.active = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::deterministic_unit_vec;

    #[test]
    fn text_vocoder_tiny_forward_decode_copy_and_checkpoint_roundtrip() {
        let device = Device::flex();
        device.seed(57);
        let cfg = TextVocoderConfig::tiny_for_test();
        let voc = TextVocoder::new(&cfg, &device);
        assert!(voc.param_count() > 50_000);

        let bpe = ByteBpeTokenizer::byte_only();
        let slots: Vec<Vec<f32>> = (0..4)
            .map(|i| deterministic_unit_vec(100 + i as u64, cfg.slot_dim))
            .collect();
        let cond = build_vocoder_cond_vec(
            VOCODER_LANG_EN,
            VOCODER_INTENT_STATEMENT,
            0.2,
            0.3,
            0.0,
            0.4,
            0.5,
            0.0,
            0.1,
        );
        let copy_keys = vec![deterministic_unit_vec(900, cfg.slot_dim)];
        let copy_spans = vec!["Kaelen-Voss".to_string()];

        // Forward shape check with prefix_len = 8 + active block = 16
        let seq_ids = Tensor::<2, Int>::from_data(
            TensorData::new(vec![BPE_MASK_ID as i32; 24], [1, 24]),
            &device,
        );
        let s_t = Tensor::<3>::zeros([1, cfg.max_slots, cfg.slot_dim], &device);
        let sm_t = Tensor::<2>::ones([1, cfg.max_slots], &device);
        let c_t = Tensor::<2>::from_data(TensorData::new(cond.to_vec(), [1, VOCODER_COND_DIM]), &device);
        let ck_t = Tensor::<3>::zeros([1, cfg.max_copy_slots, cfg.slot_dim], &device);
        let cm_t = Tensor::<2>::ones([1, cfg.max_copy_slots], &device);
        let (vl, cgl, csl) = voc.forward_block(seq_ids, 8, s_t, sm_t, c_t, ck_t, cm_t, &[0.5]);
        assert_eq!(vl.dims(), [1, cfg.block_size, cfg.vocab_size]);
        assert_eq!(cgl.dims(), [1, cfg.block_size, 1]);
        assert_eq!(csl.dims(), [1, cfg.block_size, cfg.max_copy_slots]);

        // Decode check
        let dec_cfg = VocoderDecodeConfig {
            max_blocks: 2,
            denoise_steps: 4,
            min_blocks: 2,
            ..Default::default()
        };
        let res = voc
            .generate_blocks(&bpe, &slots, &cond, &copy_keys, &copy_spans, &dec_cfg, &device)
            .expect("generate blocks");
        assert!(res.all_finite);
        assert_eq!(res.blocks_generated, 2);
        assert!(res.total_denoise_steps <= 2 * (4 + dec_cfg.remask_passes));

        // Checkpoint roundtrip
        let ckpt = std::env::temp_dir().join(format!("neuroaxis_voc_tiny_{}.bpk", std::process::id()));
        voc.save_checkpoint(&ckpt).expect("save vocoder");
        let reloaded = TextVocoder::new(&cfg, &device)
            .load_checkpoint(&ckpt)
            .expect("reload vocoder");
        let res2 = reloaded
            .generate_blocks(&bpe, &slots, &cond, &copy_keys, &copy_spans, &dec_cfg, &device)
            .expect("reloaded generate");
        assert_eq!(res.token_ids, res2.token_ids);
        let _ = std::fs::remove_file(&ckpt);
    }

    #[test]
    fn production_text_vocoder_param_count_stays_within_budget() {
        let cfg = TextVocoderConfig::for_dim(512);
        let device = Device::flex();
        let voc = TextVocoder::new(&cfg, &device);
        let n = voc.param_count();
        // Expect ~15–21M params (~60–80 MiB FP32, <= 100 MiB VRAM).
        assert!(
            (15_000_000..=21_000_000).contains(&n),
            "expected ~15-21M params, got {n}"
        );
    }

    #[test]
    fn bd3_prefix_kv_cache_matches_full_forward_block_within_1e4() {
        let device = Device::flex();
        device.seed(5701);
        let cfg = TextVocoderConfig::tiny_for_test();
        let voc = TextVocoder::new(&cfg, &device);
        let p = 16usize;
        let blk = cfg.block_size;
        let prefix_u16: Vec<u16> = (0..p).map(|i| 20 + (i as u16) * 3).collect();
        let active_u16: Vec<u16> = (0..blk)
            .map(|i| if i % 2 == 0 { BPE_MASK_ID } else { 40 + (i as u16) })
            .collect();
        let mut full_i32: Vec<i32> = prefix_u16.iter().map(|&id| id as i32).collect();
        full_i32.extend(active_u16.iter().map(|&id| id as i32));

        let seq_t = Tensor::<2, Int>::from_data(TensorData::new(full_i32, [1, p + blk]), &device);
        let s_t = Tensor::<3>::ones([1, cfg.max_slots, cfg.slot_dim], &device).mul_scalar(0.1);
        let sm_t = Tensor::<2>::ones([1, cfg.max_slots], &device);
        let cond = build_vocoder_cond_vec(
            VOCODER_LANG_EN,
            VOCODER_INTENT_STATEMENT,
            0.1,
            0.2,
            0.0,
            0.3,
            0.4,
            0.0,
            0.1,
        );
        let c_t = Tensor::<2>::from_data(TensorData::new(cond.to_vec(), [1, VOCODER_COND_DIM]), &device);
        let ck_t = Tensor::<3>::ones([1, cfg.max_copy_slots, cfg.slot_dim], &device).mul_scalar(0.05);
        let cm_t = Tensor::<2>::ones([1, cfg.max_copy_slots], &device);

        let (full_logits_t, _, _) = voc.forward_block(
            seq_t,
            p,
            s_t.clone(),
            sm_t.clone(),
            c_t.clone(),
            ck_t.clone(),
            cm_t.clone(),
            &[0.45],
        );

        let (memory, c_mem, cp_mem, mem_bias_4d, copy_bias) =
            voc.prepare_memory(s_t, sm_t, c_t, ck_t, cm_t);
        let layer_kvs: Vec<PreparedLayerCrossKv> = voc
            .layers
            .iter()
            .map(|l| l.prepare_cross_kv(&memory))
            .collect();
        let pref_kvs = voc.cache_prefix_kvs(&prefix_u16, &layer_kvs, &mem_bias_4d, None, &device);
        let act_t = Tensor::<2, Int>::from_data(
            TensorData::new(active_u16.iter().map(|&id| id as i32).collect(), [1, blk]),
            &device,
        );
        let pos_blk_t = Tensor::<2, Int>::from_data(
            TensorData::new((p as i32..(p + blk) as i32).collect(), [1, blk]),
            &device,
        );
        let pos_blk = voc.pos_embed.forward(pos_blk_t);
        let cp_t = cp_mem.swap_dims(1, 2);
        let (cached_logits_t, _) = voc.forward_active_block_cached(
            act_t,
            &pos_blk,
            &c_mem,
            Some(&pref_kvs),
            &layer_kvs,
            Some(&cp_t),
            &mem_bias_4d,
            Some(&copy_bias),
            &[0.45],
            None,
        );

        let full_v = full_logits_t.into_data().try_to_vec::<f32>().expect("full logits");
        let cached_v = cached_logits_t
            .into_data()
            .try_to_vec::<f32>()
            .expect("cached logits");
        let max_diff = full_v
            .iter()
            .zip(cached_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "expected BD3-LM prefix KV cache parity < 1e-4, got max_diff={max_diff}"
        );
    }

    #[test]
    fn grammar_masked_inpainting_locks_surrounding_code_and_avoids_banned_tuples() {
        let device = Device::flex();
        device.seed(5801);
        let cfg = TextVocoderConfig::tiny_for_test();
        let voc = TextVocoder::new(&cfg, &device);
        let bpe = ByteBpeTokenizer::byte_only();
        let syms = vec!["val_a".to_string(), "val_b".to_string()];

        let tmpl = crate::code_grammar::compile_ast_template(
            &bpe,
            crate::code_grammar::CodeLang::Rust,
            "fn f(val_a:i32,val_b:i32)->i32{val_a/*HOLE:binop*/val_b}",
            &syms,
            cfg.block_size,
        )
        .expect("compile template");
        assert_eq!(tmpl.hole_positions.len(), 1);
        let hpos = tmpl.hole_positions[0];
        let allowed = tmpl.allowed_per_pos[hpos].clone().expect("allowed ops");
        assert!(allowed.len() >= 3);

        let slots = vec![deterministic_unit_vec(88, cfg.slot_dim)];
        let cond = build_vocoder_cond_vec(
            VOCODER_LANG_CODE,
            VOCODER_INTENT_CODE,
            0.0,
            0.2,
            0.0,
            0.1,
            0.3,
            0.0,
            0.1,
        );
        let copy_keys = vec![
            deterministic_unit_vec(89, cfg.slot_dim),
            deterministic_unit_vec(90, cfg.slot_dim),
        ];
        let dec = VocoderDecodeConfig {
            denoise_steps: 4,
            ..Default::default()
        };

        let r1 = voc
            .inpaint_block_with_grammar_mask(
                &bpe,
                &tmpl.prefix_ids,
                &tmpl.template_block,
                &tmpl.hole_mask,
                &tmpl.allowed_per_pos,
                &[],
                &slots,
                &cond,
                &copy_keys,
                &syms,
                &dec,
                &device,
            )
            .expect("inpaint round 1");
        assert!(r1.all_finite);
        let first_choice = r1.token_ids[hpos];
        assert!(allowed.contains(&first_choice));
        // Locked tokens must remain 100% identical to template_block.
        for (pos, &is_h) in tmpl.hole_mask.iter().enumerate() {
            if !is_h && pos < r1.token_ids.len() {
                assert_eq!(r1.token_ids[pos], tmpl.template_block[pos]);
            }
        }

        // Round 2 banning `first_choice` must deterministically select a different allowed token.
        let r2 = voc
            .inpaint_block_with_grammar_mask(
                &bpe,
                &tmpl.prefix_ids,
                &tmpl.template_block,
                &tmpl.hole_mask,
                &tmpl.allowed_per_pos,
                &[vec![first_choice]],
                &slots,
                &cond,
                &copy_keys,
                &syms,
                &dec,
                &device,
            )
            .expect("inpaint round 2");
        assert!(r2.all_finite);
        let second_choice = r2.token_ids[hpos];
        assert!(allowed.contains(&second_choice));
        assert_ne!(
            first_choice, second_choice,
            "banned tuple should force next-best grammatically valid candidate"
        );
    }

    #[test]
    fn narrative_intent_uses_spare_cond_dim_and_copy_once_prevents_spam() {
        let cond_nar = build_vocoder_cond_vec(
            VOCODER_LANG_EN,
            VOCODER_INTENT_NARRATIVE,
            0.2,
            0.3,
            0.0,
            0.5,
            0.2,
            0.0,
            0.1,
        );
        assert_eq!(cond_nar[19], 1.0);
        for &v in &cond_nar[4..12] {
            assert_eq!(v, 0.0);
        }

        let device = Device::flex();
        device.seed(5712);
        let cfg = TextVocoderConfig::tiny_for_test();
        let voc = TextVocoder::new(&cfg, &device);
        let bpe = ByteBpeTokenizer::byte_only();
        let slots = vec![deterministic_unit_vec(77, cfg.slot_dim)];
        let copy_keys = vec![
            deterministic_unit_vec(78, cfg.slot_dim),
            deterministic_unit_vec(79, cfg.slot_dim),
        ];
        let copy_spans = vec!["Alpha-99".to_string(), "Beta-42".to_string()];
        let dec = VocoderDecodeConfig {
            max_blocks: 2,
            min_blocks: 2,
            denoise_steps: 6,
            copy_gate_boost: 6.0,
            ..Default::default()
        };
        let res = voc
            .generate_blocks(&bpe, &slots, &cond_nar, &copy_keys, &copy_spans, &dec, &device)
            .expect("generate blocks with copy-once");
        assert!(res.all_finite);
        // Each copy slot must appear at most once per block across the utterance (zero spam!).
        let c0 = res
            .token_ids
            .iter()
            .filter(|&&id| id == BPE_COPY_BASE_ID)
            .count();
        let c1 = res
            .token_ids
            .iter()
            .filter(|&&id| id == BPE_COPY_BASE_ID + 1)
            .count();
        assert!(c0 <= dec.max_blocks, "COPY_0 spammed {c0} times across {} blocks", dec.max_blocks);
        assert!(c1 <= dec.max_blocks, "COPY_1 spammed {c1} times across {} blocks", dec.max_blocks);
    }

    #[test]
    fn masked_only_lm_head_matches_full_forward_block_loss_within_1e4() {
        let device = Device::flex();
        device.seed(5802);
        let cfg = TextVocoderConfig::tiny_for_test();
        let voc = TextVocoder::new(&cfg, &device);
        let bs = 2usize;
        let p = 8usize;
        let blk = cfg.block_size;
        let seq_ids = Tensor::<2, Int>::from_data(
            TensorData::new(vec![BPE_MASK_ID as i32; bs * (p + blk)], [bs, p + blk]),
            &device,
        );
        let s_t = Tensor::<3>::ones([bs, cfg.max_slots, cfg.slot_dim], &device).mul_scalar(0.05);
        let sm_t = Tensor::<2>::ones([bs, cfg.max_slots], &device);
        let cond = build_vocoder_cond_vec(
            VOCODER_LANG_EN,
            VOCODER_INTENT_STATEMENT,
            0.1,
            0.2,
            0.0,
            0.2,
            0.2,
            0.0,
            0.1,
        );
        let mut c_flat = Vec::with_capacity(bs * VOCODER_COND_DIM);
        for _ in 0..bs {
            c_flat.extend_from_slice(&cond);
        }
        let c_t = Tensor::<2>::from_data(TensorData::new(c_flat, [bs, VOCODER_COND_DIM]), &device);
        let ck_t =
            Tensor::<3>::ones([bs, cfg.max_copy_slots, cfg.slot_dim], &device).mul_scalar(0.02);
        let cm_t = Tensor::<2>::ones([bs, cfg.max_copy_slots], &device);

        let n_tok = bs * blk;
        let mut tgt_i32 = Vec::with_capacity(n_tok);
        let mut mask_w = Vec::with_capacity(n_tok);
        let mut masked_idx = Vec::new();
        let mut masked_tgt = Vec::new();
        let mut masked_w = Vec::new();
        let mut tot_w = 0.0f32;
        for idx in 0..n_tok {
            let tok = 20 + ((idx * 7) % 120) as i32;
            tgt_i32.push(tok);
            if idx % 3 == 0 {
                mask_w.push(1.5);
                masked_idx.push(idx as i32);
                masked_tgt.push(tok);
                masked_w.push(1.5);
                tot_w += 1.5;
            } else {
                mask_w.push(0.0);
            }
        }

        let (v_full, _, _) = voc.forward_block(
            seq_ids.clone(),
            p,
            s_t.clone(),
            sm_t.clone(),
            c_t.clone(),
            ck_t.clone(),
            cm_t.clone(),
            &[0.5, 0.5],
        );
        let lp_full = activation::log_softmax(v_full.reshape([n_tok, cfg.vocab_size]), 1);
        let tgt_full =
            Tensor::<2, Int>::from_data(TensorData::new(tgt_i32, [n_tok, 1]), &device);
        let mw_full = Tensor::<1>::from_data(TensorData::new(mask_w, [n_tok]), &device);
        let loss_full = (-lp_full.gather(1, tgt_full).reshape([n_tok]) * mw_full)
            .sum()
            .div_scalar(tot_w)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("full loss")[0];

        let (h_blk, _, _) = voc.forward_block_backbone(
            seq_ids,
            p,
            s_t,
            sm_t,
            c_t,
            ck_t,
            cm_t,
            &[0.5, 0.5],
        );
        let n_m = masked_idx.len();
        let idx_t = Tensor::<1, Int>::from_data(TensorData::new(masked_idx, [n_m]), &device);
        let h_sel = h_blk.reshape([n_tok, cfg.d_model]).select(0, idx_t);
        let v_sel = voc.forward_lm_head_2d(h_sel);
        let lp_sel = activation::log_softmax(v_sel, 1);
        let tgt_sel = Tensor::<2, Int>::from_data(TensorData::new(masked_tgt, [n_m, 1]), &device);
        let mw_sel = Tensor::<1>::from_data(TensorData::new(masked_w, [n_m]), &device);
        let loss_sel = (-lp_sel.gather(1, tgt_sel).reshape([n_m]) * mw_sel)
            .sum()
            .div_scalar(tot_w)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("sel loss")[0];

        assert!(
            (loss_full - loss_sel).abs() < 1e-4,
            "masked-only lm_head loss diverged: full={loss_full} sel={loss_sel}"
        );
    }

    #[test]
    fn desktop_60m_config_param_count_meta_roundtrip_and_remdm_decode() {
        let cfg60 = TextVocoderConfig::desktop_60m(512);
        let device = Device::flex();
        let d = cfg60.d_model;
        let v = cfg60.vocab_size;
        let ff = cfg60.d_ff;
        let n_l = cfg60.n_layers;
        let expected_params = (v * d + cfg60.max_seq_len * d)
            + (64 * d + d + d * d + d)
            + (cfg60.slot_dim * d + d + 2 * d
                + VOCODER_COND_DIM * d + d + 2 * d
                + cfg60.slot_dim * d + d + 2 * d)
            + n_l
                * ((d * 3 * d + 3 * d)
                    + (d * d + d)
                    + (d * d + d)
                    + (d * 2 * d + 2 * d)
                    + (d * d + d)
                    + (d * ff + ff)
                    + (ff * d + d)
                    + 6 * d)
            + (2 * d + (d * v + v) + (d + 1) + (d * d + d));
        assert!(
            (55_000_000..=65_000_000).contains(&expected_params),
            "Desktop60M expected ~60M params, got {expected_params}"
        );
        assert_eq!(cfg60.max_seq_len, 256);

        let fake_ckpt = std::env::temp_dir().join(format!(
            "neuroaxis_m64_meta_test_{}.bpk",
            std::process::id()
        ));
        cfg60.save_meta_for_ckpt(&fake_ckpt).expect("save meta");
        let loaded = TextVocoderConfig::load_or_default_for_ckpt(&fake_ckpt, 512, 16_384);
        assert_eq!(loaded, cfg60);
        let _ = std::fs::remove_file(TextVocoderConfig::meta_path_for_ckpt(&fake_ckpt));

        // Verify Fast-dLLM + ReMDM decode stays finite on tiny model across sliding prefix windows.
        device.seed(6401);
        let tiny = TextVocoderConfig::tiny_for_test();
        let voc = TextVocoder::new(&tiny, &device);
        let bpe = ByteBpeTokenizer::byte_only();
        let slots = vec![vec![0.1f32; tiny.slot_dim]; 4];
        let cond = build_vocoder_cond_vec(
            VOCODER_LANG_EN,
            VOCODER_INTENT_ANSWER,
            0.2,
            0.2,
            0.0,
            0.3,
            0.2,
            0.0,
            0.1,
        );
        let dec = VocoderDecodeConfig {
            max_blocks: 5,
            min_blocks: 4,
            denoise_steps: 4,
            parallel_conf_threshold: 0.90,
            remask_passes: 2,
            remask_conf_threshold: 0.95,
            ..Default::default()
        };
        let res = voc
            .generate_blocks(&bpe, &slots, &cond, &[], &[], &dec, &device)
            .expect("remdm sliding prefix decode");
        assert!(res.all_finite);
        assert!(res.blocks_generated >= 4);
    }

    #[test]
    fn m111_adaptive_cfg_remdm_and_prefix_tokens_finite() {
        let device = Device::flex();
        device.seed(11101);
        let tiny = TextVocoderConfig::tiny_for_test();
        let voc = TextVocoder::new(&tiny, &device);
        let bpe = ByteBpeTokenizer::byte_only();
        let slots = vec![vec![0.15f32; tiny.slot_dim]; 4];
        let cond = build_vocoder_cond_vec(
            VOCODER_LANG_EN,
            VOCODER_INTENT_ANSWER,
            0.1,
            0.25,
            0.0,
            0.15,
            0.35,
            0.0,
            0.18,
        );
        let copy_keys = vec![vec![0.2f32; tiny.slot_dim]];
        let copy_spans = vec!["aurora".to_string()];
        let prefix = bpe.encode("Hello! ");
        let mut results = Vec::new();
        for k in 0..3u64 {
            let dec = VocoderDecodeConfig {
                max_blocks: 2,
                min_blocks: 1,
                denoise_steps: 4,
                parallel_conf_threshold: 0.92,
                remask_passes: 1,
                remask_conf_threshold: 0.99,
                remask_allow_unemitted_copy: true,
                cfg_scale: 1.6 + 0.3 * (k as f32),
                cfg_early_horizon_t: 0.40,
                cfg_low_conf_threshold: 0.70,
                temperature: 0.45,
                sample_seed: 1000 + k * 77,
                prefix_tokens: prefix.clone(),
                ..Default::default()
            };
            let res = voc
                .generate_blocks(&bpe, &slots, &cond, &copy_keys, &copy_spans, &dec, &device)
                .expect("m111 adaptive cfg decode");
            assert!(res.all_finite);
            assert!(!res.text.starts_with("Hello! "));
            assert!(res.blocks_generated >= 1);
            results.push(res.token_ids);
        }
        // Determinism check for seed 1000.
        let dec_det = VocoderDecodeConfig {
            max_blocks: 2,
            min_blocks: 1,
            denoise_steps: 4,
            parallel_conf_threshold: 0.92,
            remask_passes: 1,
            remask_conf_threshold: 0.99,
            remask_allow_unemitted_copy: true,
            cfg_scale: 1.6,
            cfg_early_horizon_t: 0.40,
            cfg_low_conf_threshold: 0.70,
            temperature: 0.45,
            sample_seed: 1000,
            prefix_tokens: prefix,
            ..Default::default()
        };
        let det_res = voc
            .generate_blocks(&bpe, &slots, &cond, &copy_keys, &copy_spans, &dec_det, &device)
            .expect("determinism decode");
        assert_eq!(det_res.token_ids, results[0]);
    }

    #[test]
    fn m86_localized_proposal_remask_preserves_locked_tokens_and_propagates_parser_error() {
        use crate::proposal_validator::{
            InvalidSpan, ProposalValidationError, ProposalValidator,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct FlagFirstProposalValidator {
            calls: AtomicUsize,
        }
        impl ProposalValidator for FlagFirstProposalValidator {
            fn name(&self) -> &'static str {
                "mock_flag_first"
            }
            fn validate_proposal(
                &self,
                _lang_id: &str,
                code: &str,
            ) -> Result<Vec<InvalidSpan>, ProposalValidationError> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    // Flag a byte inside the hole region (right after locked_head)
                    Ok(vec![InvalidSpan {
                        start_byte: 4,
                        end_byte: 6.min(code.len()),
                        reason: "mock_syntax_error".to_string(),
                    }])
                } else {
                    Ok(Vec::new())
                }
            }
        }

        struct FailingValidator;
        impl ProposalValidator for FailingValidator {
            fn name(&self) -> &'static str {
                "mock_failing"
            }
            fn validate_proposal(
                &self,
                lang_id: &str,
                _code: &str,
            ) -> Result<Vec<InvalidSpan>, ProposalValidationError> {
                Err(ProposalValidationError::ParseFailed {
                    lang: lang_id.to_string(),
                    detail: "simulated parser error".to_string(),
                })
            }
        }

        let device = Device::flex();
        let bpe = ByteBpeTokenizer::byte_only();
        let cfg = TextVocoderConfig {
            slot_dim: 16,
            d_model: 32,
            n_layers: 1,
            n_heads: 2,
            d_ff: 64,
            cond_dim: VOCODER_COND_DIM,
            vocab_size: bpe.vocab_size(),
            block_size: 8,
            max_seq_len: 16,
            max_slots: 2,
            max_copy_slots: 2,
            training_mode: None,
            val_response_ppl_x100: None,
        };
        let voc = TextVocoder::new(&cfg, &device);
        let slots = vec![vec![0.1f32; 16]; 2];
        let cond = build_vocoder_cond_vec(
            VOCODER_LANG_CODE,
            VOCODER_INTENT_CODE,
            0.1,
            0.1,
            0.0,
            0.1,
            0.1,
            0.0,
            0.0,
        );
        let locked_tok = bpe.encode("x")[0];
        let template_block = vec![locked_tok, locked_tok, BPE_MASK_ID, BPE_MASK_ID, locked_tok, BPE_PAD_ID, BPE_PAD_ID, BPE_PAD_ID];
        let hole_mask = vec![false, false, true, true, false, false, false, false];
        let allowed_per_pos = vec![None; 8];
        let dec = VocoderDecodeConfig {
            denoise_steps: 2,
            proposal_remask_rounds: 2,
            ..Default::default()
        };

        let mock_val = FlagFirstProposalValidator {
            calls: AtomicUsize::new(0),
        };
        let res = voc
            .inpaint_block_with_proposal_remask(
                &bpe,
                &[],
                &template_block,
                &hole_mask,
                &allowed_per_pos,
                &[],
                &[],
                &slots,
                &cond,
                &[],
                &[],
                &dec,
                "rust",
                "fn ",
                " }",
                Some(&mock_val),
                &device,
            )
            .expect("localized proposal remask");
        assert!(res.all_finite);
        assert_eq!(res.proposal_remask_rounds_used, 1);
        assert!(res.proposal_remasked_tokens >= 1);
        assert!(res.proposal_valid);
        // Locked tokens must remain 100% preserved
        assert_eq!(res.token_ids[0], locked_tok);
        assert_eq!(res.token_ids[1], locked_tok);
        assert_eq!(res.token_ids[4], locked_tok);

        // Parser failure must return structured Err, never panic
        let err = voc.inpaint_block_with_proposal_remask(
            &bpe,
            &[],
            &template_block,
            &hole_mask,
            &allowed_per_pos,
            &[],
            &[],
            &slots,
            &cond,
            &[],
            &[],
            &dec,
            "rust",
            "fn ",
            " }",
            Some(&FailingValidator),
            &device,
        );
        assert!(matches!(
            err,
            Err(GroundingError::ProposalValidation(
                ProposalValidationError::ParseFailed { .. }
            ))
        ));
    }

    #[test]
    fn m99_lang_adapter_zero_init_identity_ram_budget_and_inpainting() {
        let device = Device::flex();
        let desk_cfg = TextVocoderConfig::desktop_60m(512);
        let adp_cfg = TextVocoderLangAdapterConfig::for_vocoder("es", &desk_cfg);
        let adp_desk = TextVocoderLangAdapter::new(&adp_cfg, &device);
        let ram_mb = (adp_desk.ram_bytes_fp32() as f64) / (1024.0 * 1024.0);
        assert!(ram_mb <= 20.0, "adapter RAM {ram_mb:.2} MiB exceeded 20 MiB gate");

        let tiny = TextVocoderConfig::tiny_for_test();
        let voc = TextVocoder::new(&tiny, &device);
        let t_adp_cfg = TextVocoderLangAdapterConfig::for_vocoder("de", &tiny);
        let t_adp = TextVocoderLangAdapter::new(&t_adp_cfg, &device);
        let seq = Tensor::<2, Int>::from_data(TensorData::new(vec![1i32; tiny.block_size], [1, tiny.block_size]), &device);
        let slots = Tensor::<3>::zeros([1, tiny.max_slots, tiny.slot_dim], &device);
        let smask = Tensor::<2>::ones([1, tiny.max_slots], &device);
        let cond_es = build_vocoder_cond_vec(VOCODER_LANG_ES, VOCODER_INTENT_REPAIR, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let cond_de = build_vocoder_cond_vec(VOCODER_LANG_DE, VOCODER_INTENT_FOLLOWUP, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(cond_es[22], 1.0);
        assert_eq!(cond_es[20], 1.0);
        assert_eq!(cond_de[23], 1.0);
        assert_eq!(cond_de[21], 1.0);

        let cond_t = Tensor::<2>::from_data(TensorData::new(cond_es.to_vec(), [1, VOCODER_COND_DIM]), &device);
        let ck = Tensor::<3>::zeros([1, tiny.max_copy_slots, tiny.slot_dim], &device);
        let cm = Tensor::<2>::zeros([1, tiny.max_copy_slots], &device);
        let (l_base, _, _) = voc.forward_block(seq.clone(), 0, slots.clone(), smask.clone(), cond_t.clone(), ck.clone(), cm.clone(), &[0.5]);
        let (l_adp, _, _) = voc.forward_block_with_adapter(seq, 0, slots, smask, cond_t, ck, cm, &[0.5], Some(&t_adp));
        let v_base = l_base.to_data().try_to_vec::<f32>().expect("base");
        let v_adp = l_adp.to_data().try_to_vec::<f32>().expect("adp");
        let max_diff = v_base.iter().zip(v_adp.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "zero-init adapter should be identity, got max_diff={max_diff}");

        let path = std::env::temp_dir().join("m99_adapter_roundtrip.bpk");
        t_adp.save_checkpoint(&path).expect("save adapter");
        let _loaded = TextVocoderLangAdapter::new(&t_adp_cfg, &device).load_checkpoint(&path).expect("load adapter");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(TextVocoderLangAdapterConfig::meta_path_for_ckpt(&path));

        let bpe = ByteBpeTokenizer::train_from_texts(&["hello world".to_string()], tiny.vocab_size);
        let mut tpl = vec![BPE_PAD_ID; tiny.block_size];
        tpl[0] = BPE_COPY_BASE_ID;
        tpl[1] = BPE_MASK_ID;
        let mut holes = vec![false; tiny.block_size];
        holes[1] = true;
        let res = voc.inpaint_canvas_with_adapter(
            &bpe,
            &[],
            &tpl,
            &holes,
            &[vec![0.0f32; tiny.slot_dim]],
            &cond_es,
            &[vec![0.0f32; tiny.slot_dim]],
            &["dog".to_string()],
            4,
            0.0,
            42,
            Some(&t_adp),
            &device,
        ).expect("inpaint");
        assert!(res.all_finite);
        assert_eq!(res.token_ids[0], BPE_COPY_BASE_ID);
        assert!(res.text.contains("dog"));
    }

    #[test]
    fn p1c_batched_cfg_matches_sequential_forward() {
        let device = Device::default().without_autodiff();
        device.seed(111);
        let tiny = TextVocoderConfig::tiny_for_test();
        let voc = TextVocoder::new(&tiny, &device);
        let blk = tiny.block_size;
        let k_slots = 4usize;
        let c_slots = VOCODER_MAX_COPY_SLOTS;

        let cond_slots = Tensor::<3>::ones([1, k_slots, tiny.slot_dim], &device).mul_scalar(0.2);
        let cond_sm = Tensor::<2>::ones([1, k_slots], &device);
        let cond_vec = Tensor::<2>::ones([1, VOCODER_COND_DIM], &device).mul_scalar(0.1);
        let cond_ck = Tensor::<3>::ones([1, c_slots, tiny.slot_dim], &device).mul_scalar(0.15);
        let cond_cm = Tensor::<2>::ones([1, c_slots], &device);
        let (c_mem_all, c_mem, cp_mem, mem_bias, copy_bias) =
            voc.prepare_memory(cond_slots, cond_sm, cond_vec, cond_ck, cond_cm);
        let cp_mem_t = cp_mem.swap_dims(1, 2);
        let layer_kvs: Vec<PreparedLayerCrossKv> = voc
            .layers
            .iter()
            .map(|l| l.prepare_cross_kv(&c_mem_all))
            .collect();

        let u_slots = Tensor::<3>::zeros([1, k_slots, tiny.slot_dim], &device);
        let mut u_sm_vec = vec![0.0f32; k_slots];
        u_sm_vec[0] = 1.0;
        let u_sm = Tensor::<2>::from_data(TensorData::new(u_sm_vec, [1, k_slots]), &device);
        let u_vec = Tensor::<2>::zeros([1, VOCODER_COND_DIM], &device);
        let u_ck = Tensor::<3>::zeros([1, c_slots, tiny.slot_dim], &device);
        let u_cm = Tensor::<2>::zeros([1, c_slots], &device);
        let (u_mem_all, u_c_mem, _u_cp, u_mem_bias, _u_cb) =
            voc.prepare_memory(u_slots, u_sm, u_vec, u_ck, u_cm);
        let u_layer_kvs: Vec<PreparedLayerCrossKv> = voc
            .layers
            .iter()
            .map(|l| l.prepare_cross_kv(&u_mem_all))
            .collect();

        let pos_idx: Vec<i32> = (0..blk as i32).collect();
        let pos_blk = voc
            .pos_embed
            .forward(Tensor::<2, Int>::from_data(TensorData::new(pos_idx, [1, blk]), &device));
        let act_t = Tensor::<2, Int>::from_data(
            TensorData::new(vec![BPE_MASK_ID as i32; blk], [1, blk]),
            &device,
        );

        let (seq_c, _) = voc.forward_active_block_cached(
            act_t.clone(),
            &pos_blk,
            &c_mem,
            None,
            &layer_kvs,
            Some(&cp_mem_t),
            &mem_bias,
            Some(&copy_bias),
            &[0.75],
            None,
        );
        let (seq_u, _) = voc.forward_active_block_cached(
            act_t.clone(),
            &pos_blk,
            &u_c_mem,
            None,
            &u_layer_kvs,
            None,
            &u_mem_bias,
            None,
            &[0.75],
            None,
        );

        let c_mem_2 = Tensor::cat(vec![c_mem, u_c_mem], 0);
        let mb_2 = Tensor::cat(vec![mem_bias, u_mem_bias], 0);
        let lkvs_2: Vec<PreparedLayerCrossKv> = layer_kvs
            .iter()
            .zip(u_layer_kvs.iter())
            .map(|(ck, uk)| PreparedLayerCrossKv {
                k_t: Tensor::cat(vec![ck.k_t.clone(), uk.k_t.clone()], 0),
                v: Tensor::cat(vec![ck.v.clone(), uk.v.clone()], 0),
            })
            .collect();
        let (bat_2, bat_copy) = voc.forward_active_block_cached(
            act_t.repeat_dim(0, 2),
            &pos_blk,
            &c_mem_2,
            None,
            &lkvs_2,
            Some(&cp_mem_t),
            &mb_2,
            Some(&copy_bias),
            &[0.75, 0.75],
            None,
        );
        assert!(bat_copy.is_some());
        let bat_c = bat_2.clone().slice([0..1, 0..blk, 0..tiny.vocab_size]);
        let bat_u = bat_2.slice([1..2, 0..blk, 0..tiny.vocab_size]);

        let max_diff = |a: Tensor<3>, b: Tensor<3>| -> f32 {
            (a - b)
                .abs()
                .max()
                .try_into_scalar::<f32>()
                .unwrap_or(f32::INFINITY)
        };
        let dc = max_diff(seq_c, bat_c);
        let du = max_diff(seq_u, bat_u);
        assert!(dc < 1e-4, "batched cond diff too large: {dc}");
        assert!(du < 1e-4, "batched uncond diff too large: {du}");
    }

    #[test]
    fn m124_vocoder_meta_warm_start_compat_and_backward_serde() {
        let legacy_json = r#"{
            "vocab_size": 16384,
            "d_model": 512,
            "n_heads": 8,
            "d_ff": 2048,
            "n_layers": 10,
            "block_size": 8,
            "max_seq_len": 256,
            "slot_dim": 512,
            "max_slots": 16,
            "cond_dim": 24,
            "max_copy_slots": 8
        }"#;
        let existing: TextVocoderConfig =
            serde_json::from_str(legacy_json).expect("legacy meta json should deserialize");
        assert_eq!(existing.training_mode, None);
        assert_eq!(existing.val_response_ppl_x100, None);

        let mut wrong = existing.clone();
        wrong.block_size = 32;
        let err = wrong
            .validate_warm_start_compat(&existing)
            .expect_err("block_size mismatch must fail closed");
        assert!(err.to_string().contains("block_size"), "got: {err}");

        assert!(existing.validate_warm_start_compat(&existing).is_ok());
    }
}
