//! Multimodal `512d` conceptual grounding for `neuroaxis`:
//! - Single shared [`VisionBackbone`] (`Conv2d` + `GroupNorm` residual network)
//! - Dictionary/POS [`DefinitionProjector`]
//! - Dual InfoNCE contrastive alignment over WordNet 3.0 + permissive captioned vision
//! - Hydration of `AssociativeMemory(512)` with real concepts, relations, and optional visual prototypes

pub mod atomic2020_hydrate;
pub mod bpe;
pub mod code_grammar;
pub mod code_lang_spec;
pub mod contextual_text;
pub mod eval;
pub mod features;
pub mod hydrate;
pub mod lexicon;
pub mod mixed_precision;
pub mod model;
pub mod plausibility;
pub mod prefix_realizer;
pub mod proposal_validator;
pub mod sense_head;
pub mod text_vocoder;
pub mod train;
pub mod visual_genome_hydrate;

use thiserror::Error;

pub use atomic2020_hydrate::{
    Atomic2020HydrationConfig, Atomic2020HydrationReport, hydrate_atomic2020,
    map_atomic2020_relation,
};
pub use visual_genome_hydrate::{
    VgHydrationConfig, VgHydrationReport, VgPredicateBinding, hydrate_visual_genome,
};
pub use bpe::{
    BPE_BOS_ID, BPE_BYTE_BASE_ID, BPE_COPY_BASE_ID, BPE_DEFAULT_VOCAB_SIZE, BPE_EOB_ID, BPE_EOS_ID,
    BPE_LANG_CODE_ID, BPE_LANG_EN_ID, BPE_LANG_PT_ID, BPE_MASK_ID, BPE_MAX_COPY_SLOTS,
    BPE_MERGES_BASE_ID, BPE_PAD_ID, ByteBpeTokenizer,
};
pub use code_grammar::{
    AstHoleKind, AutoLocalizedHole, CodeLang, CompiledAstTemplate,
    allowed_token_ids_for_expr_body, allowed_token_ids_for_expr_body_with_spec,
    allowed_token_ids_for_hole, allowed_token_ids_for_hole_with_spec, auto_mask_failing_line,
    auto_mask_failing_line_with_spec, canonicalize_code_goal, canonicalize_code_goal_for_lang, compile_ast_template,
    compile_ast_template_with_spec, is_valid_expr_body_surface_with_spec,
    locate_failing_line_span, locate_failing_line_span_with_spec, materialize_full_code,
    validate_scoped_syntax, validate_scoped_syntax_with_spec,
};
pub use code_lang_spec::{
    CodeLangRegistry, CodeLangSpec, DiagMatch, ToolchainSpec, extract_diag_line, match_diag_regex,
};
pub use contextual_text::{
    CTX_CLS_ID, CTX_MASK_ID, CTX_MAX_SEQ_LEN, CTX_PAD_ID, CTX_SEQ_WITH_CLS, CTX_VOCAB_BUCKETS,
    ContextualTextBatch, ContextualTextConfig, ContextualTextEncoder, ContextualTextMeta,
    build_contextual_text_batch, build_contextual_text_batch_fixed_with_lex,
    build_contextual_text_batch_trimmed, build_contextual_text_batch_trimmed_with_lex,
    build_contextual_text_batch_with_lex,
    contextual_text_meta_path, encode_contextual_tokens, lookup_with_morph,
};
pub use eval::{GroundingMetrics, encode_raw_glosses_matrix, evaluate_grounding, top_k_cosine};
pub use features::{
    MAX_SEQ_TOKENS, MAX_TEXT_FEATURES, VOCAB_BUCKETS, build_concept_text_batch, build_image_batch,
    build_raw_gloss_batch, cat_to_id, encode_ordered_seq_tokens, pos_to_id,
};
pub use hydrate::{
    DEFAULT_INTERACTIVE_CONCEPTS, MultiSenseExpansionReport, OpenWordNetPtHydrationReport,
    WordNetLexicalRelationsReport, compute_wordnet_anchor_embeddings,
    expand_wordnet_multisense_coverage, hydrate_grounded_memory, hydrate_openwordnet_lang,
    hydrate_openwordnet_pt,
    hydrate_wordnet_lexical_relations, load_or_hydrate_cached_memory,
    load_or_hydrate_cached_memory_for_dim,
};
pub use lexicon::SelectedLexicon;
pub use mixed_precision::{
    BatchedHybridOptimizer, Fp32MasterAdamW, Fp32MasterAdamWState, Fp32MasterNorMuon,
    Fp32MasterNorMuonState, VocoderOptimizerKind, init_fp32_master_adamw,
    init_fp32_master_adamw_with_cwd, init_hybrid_normuon, sparse_cross_entropy_nll,
};
pub use model::{ConceptualGroundingModel, DefinitionProjector, VisionBackbone};
pub use plausibility::{PlausibilityConfig, PlausibilityScorer};
pub use prefix_realizer::{
    LayerKvCache, PrefixRealizerLayer, Q8KvCache, Q8Layer, Q8LoraLayer, Q8LoraLinear, Q8LoraPack,
    Q8Matrix, REALIZER_BOS_ID, REALIZER_BYTE_BASE_ID, REALIZER_CANONICAL_MAGIC,
    REALIZER_CTX_CLOSE_ID, REALIZER_CTX_OPEN_ID, REALIZER_DEFAULT_VOCAB_SIZE, REALIZER_EOS_ID,
    REALIZER_IR_CLOSE_ID, REALIZER_IR_OPEN_ID, REALIZER_MERGES_BASE_ID, REALIZER_OUT_ID,
    REALIZER_PAD_ID, RealizerBpeTokenizer, RealizerKvCache, RealizerLoraConfig,
    RealizerLoraLayer, RealizerLoraMeta, RealizerLoraPack, RealizerRmsNorm, RealizerRopeCache,
    ThoughtRealizerConfig, ThoughtRealizerMeta, ThoughtRealizerPrefixLM, ThoughtRealizerProfile,
    ThoughtRealizerQ8Cpu, build_1d_rope_cos_sin_table, build_prefix_lm_attn_bias,
    pretokenize_polyglot_text_code, realizer_meta_path,
};
pub use proposal_validator::{
    DelimiterTreeValidator, InvalidSpan, ProposalValidationError, ProposalValidator,
    default_proposal_validator, map_invalid_spans_to_hole_positions, merge_invalid_spans,
    set_default_proposal_validator,
};
pub use sense_head::{SENSE_DIM, SENSE_LOGIT_SCALE, SenseHead, maxsim, maxsim_matrix};
pub use text_vocoder::{
    LangAdapterLayer, LazyLangAdapterCache, TextVocoder, TextVocoderConfig,
    TextVocoderLangAdapter, TextVocoderLangAdapterConfig, TextVocoderProfile, VOCODER_BLOCK_SIZE,
    VOCODER_COND_DIM, VOCODER_INTENT_ANSWER, VOCODER_INTENT_ASK_CLARIFICATION, VOCODER_INTENT_CODE,
    VOCODER_INTENT_EXPRESS_JOY, VOCODER_INTENT_EXPRESS_PAIN, VOCODER_INTENT_FOLLOWUP,
    VOCODER_INTENT_NARRATIVE, VOCODER_INTENT_REFUSAL, VOCODER_INTENT_REPAIR,
    VOCODER_INTENT_REPORT_FACT, VOCODER_INTENT_STATEMENT, VOCODER_LANG_CODE, VOCODER_LANG_DE,
    VOCODER_LANG_EN, VOCODER_LANG_ES, VOCODER_LANG_OTHER, VOCODER_LANG_PT, VOCODER_MAX_COPY_SLOTS,
    VOCODER_MAX_PREFIX_BLOCKS, VOCODER_MAX_SEQ_LEN, VOCODER_MAX_SLOTS, VocoderBucketMasks,
    VocoderDecodeConfig, VocoderDecodeResult, build_vocoder_cond_vec,
};
pub use train::{
    GroundingEpochReport, GroundingTrainConfig, VISUAL_GROUNDING_IMAGE_BYTES, VisualGroundingSplit,
    train_grounding,
};

/// Errors raised during grounding model training, evaluation, checkpointing, or hydration.
#[derive(Debug, Error)]
pub enum GroundingError {
    #[error("tensor read error: {0}")]
    TensorRead(String),
    #[error("checkpoint store error: {0}")]
    Store(String),
    #[error("invalid grounding configuration: {0}")]
    InvalidConfig(String),
    #[error("memory error: {0}")]
    Memory(#[from] neuroaxis_memory::MemoryError),
    #[error("proposal validation error: {0}")]
    ProposalValidation(#[from] ProposalValidationError),
    #[error("ingest error: {0}")]
    Ingest(#[from] neuroaxis_ingest::IngestError),
}

/// Casts all float parameters of a Burn `Module` to canonical `FP32` before saving its `.bpk`
/// `ModuleRecord`, ensuring checkpoints trained in `BF16` (`ROCm + rocWMMA`) remain 100%
/// backwards-compatible with host `wgpu` (`FP32`) and CPU `flex` loaders.
pub fn save_module_checkpoint_fp32<M: burn::module::Module>(
    module: &M,
    path: &std::path::Path,
) -> Result<(), String> {
    struct CastFloatToF32;
    impl burn::module::ModuleMapper for CastFloatToF32 {
        fn map_float<const D: usize>(
            &mut self,
            param: burn::module::Param<burn::tensor::Tensor<D>>,
        ) -> burn::module::Param<burn::tensor::Tensor<D>> {
            param.map(|t| t.cast(burn::tensor::FloatDType::F32))
        }
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("checkpoint mkdir failed: {e}"))?;
        }
    }
    let mut mapper = CastFloatToF32;
    module
        .clone()
        .map(&mut mapper)
        .into_record()
        .save(path)
        .map_err(|e| e.to_string())
}

/// Loads a `.bpk` `ModuleRecord` and casts stored parameter dtypes to the target module's active
/// device dtype (`FP32` on host `wgpu`/`flex`, `BF16` on `--bf16` `ROCm` devices).
pub fn load_module_checkpoint_cast<M: burn::module::Module>(
    module: M,
    path: &std::path::Path,
) -> Result<M, String> {
    let record = burn::store::ModuleRecord::load(path)
        .map_err(|e| e.to_string())?
        .cast_to_module_dtype();
    module.try_load_record(record).map_err(|e| e.to_string())
}
