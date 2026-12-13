//! Dataset download, parsing, and alignment for `noema`:
//! - Princeton WordNet 3.0 (`WNdb-3.0.tar.gz`)
//! - CIFAR-100 Binary (`cifar-100-binary.tar.gz`)

pub mod cifar100;
pub mod conceptnet;
pub mod curriculum;
pub mod download;
pub mod openwordnet_pt;
pub mod robotics;
pub mod wordnet;

use std::path::PathBuf;

use thiserror::Error;

pub use cifar100::{Cifar100Dataset, Cifar100Split, align_cifar100_to_wordnet};
pub use conceptnet::{
    ConceptNetEdge, ConceptNetNode, ConceptNetRel, ConceptNetStreamStats,
    extract_conceptnet_weight, parse_conceptnet_node, stream_conceptnet_edges,
};
pub use curriculum::{
    AudioFolderCurriculumIndex, CocoCurriculumIndex, CurriculumChunk, CurriculumItem,
    CurriculumSourceKind, CurriculumSourceSpec, Esc50CurriculumIndex, clean_markdown_paragraphs,
    clean_wiki_text, discover_curriculum_sources, extract_lead_study_paragraph,
    read_tech_docs_chunk, read_tinystories_chunk, read_wiki_jsonl_chunk,
};
pub use download::{DatasetPaths, ensure_datasets};
pub use openwordnet_pt::OpenWordNetPt;
pub use robotics::{
    RoboticsDatasetIndex, RoboticsEpisodeMeta, RoboticsFrameRecord, RoboticsSplit,
};
pub use wordnet::{
    SynsetKey, WordNetCorpus, WordNetPointer, WordNetSynset, extended_pointer_to_relation,
    pointer_to_relation,
};

/// Errors produced during dataset acquisition, parsing, or alignment.
#[derive(Debug, Error)]
pub enum IngestError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("HTTP download failed for {url}: {message}")]
    Http { url: String, message: String },
    #[error("parse error in {context}: {message}")]
    Parse { context: String, message: String },
    #[error("missing expected archive entry '{name}'")]
    MissingArchiveEntry { name: String },
    #[error("failed to align CIFAR-100 class '{fine_name}' ({coarse_name}) to a WordNet noun synset")]
    AlignmentFailed {
        fine_name: String,
        coarse_name: String,
    },
}
