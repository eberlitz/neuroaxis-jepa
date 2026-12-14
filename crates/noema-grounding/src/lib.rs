//! Multimodal `256d` conceptual grounding for `noema`:
//! - Single shared [`VisionBackbone`] (`Conv2d` + `GroupNorm` residual network)
//! - Dictionary/POS [`DefinitionProjector`]
//! - Dual InfoNCE contrastive alignment over WordNet 3.0 + CIFAR-100
//! - Hydration of `AssociativeMemory(256)` with real concepts, relations, and visual prototypes

pub mod conceptnet_hydrate;
pub mod contextual_text;
pub mod eval;
pub mod features;
pub mod hydrate;
pub mod lexicon;
pub mod model;
pub mod plausibility;
pub mod train;

use thiserror::Error;

pub use conceptnet_hydrate::{
    ConceptNetHydrationConfig, ConceptNetHydrationReport, hydrate_conceptnet_and_collect_features,
};
pub use contextual_text::{
    CTX_CLS_ID, CTX_MASK_ID, CTX_MAX_SEQ_LEN, CTX_PAD_ID, CTX_SEQ_WITH_CLS, CTX_VOCAB_BUCKETS,
    ContextualTextBatch, ContextualTextConfig, ContextualTextEncoder, ContextualTextMeta,
    build_contextual_text_batch, build_contextual_text_batch_trimmed,
    build_contextual_text_batch_trimmed_with_lex, build_contextual_text_batch_with_lex,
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
    expand_wordnet_multisense_coverage, hydrate_grounded_memory, hydrate_openwordnet_pt,
    hydrate_wordnet_lexical_relations, load_or_hydrate_cached_memory,
    load_or_hydrate_cached_memory_for_dim,
};
pub use lexicon::SelectedLexicon;
pub use model::{ConceptualGroundingModel, DefinitionProjector, VisionBackbone};
pub use plausibility::{PlausibilityConfig, PlausibilityScorer};
pub use train::{GroundingEpochReport, GroundingTrainConfig, train_grounding};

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
    Memory(#[from] noema_memory::MemoryError),
    #[error("ingest error: {0}")]
    Ingest(#[from] noema_ingest::IngestError),
}
