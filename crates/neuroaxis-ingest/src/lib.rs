//! Permissive dataset download, parsing, and alignment for `neuroaxis`:
//! - Princeton WordNet 3.0 (`WNdb-3.0.tar.gz`)
//! - ATOMIC 2020, Visual Genome scene graphs, FSD50K, LibriSpeech, OpenWordNet-PT, and Tri-Modal shards

pub mod atomic2020;
pub mod curriculum;
pub mod download;
pub mod fsd50k;
pub mod librispeech;
pub mod openwordnet_pt;
pub mod robotics;
pub mod trimodal_shards;
pub mod visual_genome;
pub mod wordnet;

use std::path::{Path, PathBuf};

use thiserror::Error;

pub use atomic2020::{
    Atomic2020Edge, Atomic2020StreamStats, EvalLeakIndex, clean_atomic_text,
    normalize_for_dedup, stream_atomic2020_edges,
};
pub use fsd50k::{
    Esc50SourceFilter, Fsd50kAuditReport, Fsd50kClipEntry, Fsd50kError, Fsd50kManifest,
    is_permissive_license, load_fsd50k_vocabulary, normalize_fsd50k_label,
};
pub use librispeech::{
    ReadSpeechClip, load_librispeech_wav_clips, resolve_librispeech_split_dir,
    verify_speaker_disjoint,
};
pub use curriculum::{
    AudioFolderCurriculumIndex, CocoCurriculumIndex, CurriculumChunk, CurriculumItem,
    CurriculumSourceKind, CurriculumSourceSpec, PermissiveVisionIndex,
    clean_markdown_paragraphs, clean_wiki_text, discover_curriculum_sources,
    extract_lead_study_paragraph, read_permissive_jsonl_chunk, read_tech_docs_chunk,
};
pub use download::{WordNetPaths, ensure_wordnet30};
pub use trimodal_shards::{
    TRIMODAL_DEFAULT_FRAME_SIZE, TRIMODAL_DEFAULT_MEL_BANDS, TRIMODAL_DEFAULT_MEL_FRAMES,
    TRIMODAL_DEFAULT_NUM_FRAMES, TRIMODAL_PERMISSIVE_ALLOWLIST, TRIMODAL_SHARD_MAGIC,
    TriModalAuditStats, TriModalClip, TriModalShardDataset, TriModalShardManifestEntry,
    is_trimodal_permissive_license,
};
pub use visual_genome::{
    VgAttributePair, VgCocoExcludeSet, VgRelationTriple, VgStreamStats, build_vg_coco_exclusions,
    load_coco_val_image_ids, stream_vg_attributes, stream_vg_relationships,
};

/// Resolves the physical training-split root (`<data_root>/train` if present, else legacy
/// `<data_root>/cache/datasets`). Held-out eval splits belong under `eval/`.
pub fn resolve_train_dir(data_root: &Path) -> PathBuf {
    let split = data_root.join("train");
    if split.is_dir() {
        split
    } else {
        data_root.join("cache").join("datasets")
    }
}

/// Resolves the physical held-out evaluation root (`<data_root>/eval` if present, else legacy
/// `<data_root>/cache/benchmarks`).
pub fn resolve_eval_dir(data_root: &Path) -> PathBuf {
    let split = data_root.join("eval");
    if split.is_dir() {
        split
    } else {
        data_root.join("cache").join("benchmarks")
    }
}

/// Resolves held-out `coco2017` evaluation directory (`<data_root>/eval/coco2017`, else
/// `<data_root>/cache/benchmarks/coco2017`, else legacy `<data_root>/cache/datasets/coco2017`).
pub fn resolve_eval_coco_dir(data_root: &Path) -> PathBuf {
    for cand in [
        data_root.join("eval").join("coco2017"),
        data_root.join("cache").join("benchmarks").join("coco2017"),
        data_root.join("cache").join("datasets").join("coco2017"),
    ] {
        if cand.is_dir() {
            return cand;
        }
    }
    data_root.join("eval").join("coco2017")
}

/// Resolves held-out `esc50` evaluation directory (`<data_root>/eval/esc50`, else
/// `<data_root>/cache/benchmarks/esc50`, else legacy `<data_root>/cache/datasets/esc50`).
pub fn resolve_eval_esc50_dir(data_root: &Path) -> PathBuf {
    for cand in [
        data_root.join("eval").join("esc50"),
        data_root.join("cache").join("benchmarks").join("esc50"),
        data_root.join("cache").join("datasets").join("esc50"),
    ] {
        if cand.is_dir() {
            return cand;
        }
    }
    data_root.join("eval").join("esc50")
}

/// Resolves held-out `speech_commands_v2` evaluation directory (`<data_root>/eval/speech_commands_v2`,
/// else `cache/benchmarks/speech_commands_v2`, else `cache/datasets/speech_commands_v2`).
pub fn resolve_eval_speechcmd_dir(data_root: &Path) -> PathBuf {
    for cand in [
        data_root.join("eval").join("speech_commands_v2"),
        data_root
            .join("cache")
            .join("benchmarks")
            .join("speech_commands_v2"),
        data_root
            .join("cache")
            .join("datasets")
            .join("speech_commands_v2"),
    ] {
        if cand.is_dir() {
            return cand;
        }
    }
    data_root.join("eval").join("speech_commands_v2")
}

/// Resolves the held-out evaluation Wikipedia JSONL file for `lang` if present (`eval/text/wiki_<lang>_eval.jsonl`).
pub fn resolve_eval_wiki_path(data_root: &Path, lang: &str) -> Option<PathBuf> {
    let suffix = format!("wiki_{lang}_eval.jsonl");
    [
        data_root.join("eval").join("text").join(&suffix),
        data_root
            .join("cache")
            .join("benchmarks")
            .join("text")
            .join(&suffix),
    ]
    .into_iter()
    .find(|cand| cand.is_file())
}

/// Discovers training-only permissive text shards under `<train_dir>/` (`childhood_m110/{en,pt,es,de}.jsonl`,
/// `common_pile_m122/{libretexts,pressbooks,oercommons}.jsonl`, `cosmopedia_m122/openstax.jsonl`, and any
/// legacy `<train_dir>/text/*_<lang>.jsonl`), strictly skipping `val_*.jsonl` and `*_eval.jsonl`.
pub fn discover_train_text_shards(data_root: &Path) -> Vec<(neuroaxis_core::LanguageTag, PathBuf)> {
    let train_dir = resolve_train_dir(data_root);
    let mut found = discover_text_shards_in_dir(&train_dir.join("text"));

    let childhood_dir = train_dir.join("childhood_m110");
    if let Ok(entries) = std::fs::read_dir(&childhood_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.ends_with(".jsonl") || name.starts_with("val_") || name.ends_with("_eval.jsonl") {
                continue;
            }
            let stem = name.trim_end_matches(".jsonl");
            if (2..=8).contains(&stem.len()) && stem.chars().all(|c| c.is_ascii_alphabetic()) {
                found.push((neuroaxis_core::LanguageTag::new(stem.to_lowercase()), path));
            }
        }
    }

    let en_prose_candidates = [
        train_dir.join("common_pile_m122").join("libretexts.jsonl"),
        train_dir.join("common_pile_m122").join("pressbooks.jsonl"),
        train_dir.join("common_pile_m122").join("oercommons.jsonl"),
        train_dir.join("cosmopedia_m122").join("openstax.jsonl"),
    ];
    for p in en_prose_candidates {
        if p.is_file() {
            found.push((neuroaxis_core::LanguageTag::new("en"), p));
        }
    }

    found.sort_by(|a, b| {
        let a_en = a.0.as_str() == "en";
        let b_en = b.0.as_str() == "en";
        b_en.cmp(&a_en)
            .then_with(|| a.0.as_str().cmp(b.0.as_str()))
            .then_with(|| a.1.cmp(&b.1))
    });
    found
}

/// Discovers training-only `*_<lang>.jsonl` text shards directly inside `text_dir` (strictly
/// skipping `*_eval.jsonl` and non-jsonl files), inferring `LanguageTag` from `<stem>_<lang>`.
pub fn discover_text_shards_in_dir(text_dir: &Path) -> Vec<(neuroaxis_core::LanguageTag, PathBuf)> {
    let Ok(entries) = std::fs::read_dir(text_dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.ends_with(".jsonl") || name.ends_with("_eval.jsonl") {
            continue;
        }
        let stem = name.trim_end_matches(".jsonl");
        let lang_code = stem.rsplit('_').next().unwrap_or("").trim();
        if (2..=8).contains(&lang_code.len())
            && lang_code.chars().all(|c| c.is_ascii_alphabetic())
        {
            found.push((neuroaxis_core::LanguageTag::new(lang_code.to_lowercase()), path));
        }
    }
    found.sort_by(|a, b| {
        let a_en = a.0.as_str() == "en";
        let b_en = b.0.as_str() == "en";
        b_en.cmp(&a_en)
            .then_with(|| a.0.as_str().cmp(b.0.as_str()))
            .then_with(|| a.1.cmp(&b.1))
    });
    found
}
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
}
