//! Streaming parser for ConceptNet 5.7.0 multilingual assertions (`conceptnet-assertions-5.7.0.csv.gz`,
//! CC BY-SA 4.0; Speer, Chin & Havasi, AAAI 2017).
//!
//! Streams directly through `flate2::read::GzDecoder` (or plain `.csv`/`.tsv` for tests) with zero
//! full-file decompression and fast `"weight":` scanning over the metadata JSON column.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use flate2::read::GzDecoder;
use neuroaxis_core::SemanticRelationKind;

use crate::IngestError;

/// Supported ConceptNet 5 relation predicates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConceptNetRel {
    Synonym,
    SimilarTo,
    IsA,
    MannerOf,
    Antonym,
    DistinctFrom,
    PartOf,
    HasA,
    UsedFor,
    CapableOf,
    ReceivesAction,
    AtLocation,
    Causes,
    CausesDesire,
    MotivatedByGoal,
    HasPrerequisite,
    HasProperty,
    RelatedTo,
    HasContext,
    HasSubevent,
    MadeOf,
    CreatedBy,
    DerivedFrom,
    FormOf,
}

impl ConceptNetRel {
    /// Parses a ConceptNet relation URI (`/r/...`).
    pub fn from_uri(uri: &str) -> Option<Self> {
        match uri {
            "/r/Synonym" => Some(Self::Synonym),
            "/r/SimilarTo" => Some(Self::SimilarTo),
            "/r/IsA" => Some(Self::IsA),
            "/r/MannerOf" => Some(Self::MannerOf),
            "/r/Antonym" => Some(Self::Antonym),
            "/r/DistinctFrom" => Some(Self::DistinctFrom),
            "/r/PartOf" => Some(Self::PartOf),
            "/r/HasA" => Some(Self::HasA),
            "/r/UsedFor" => Some(Self::UsedFor),
            "/r/CapableOf" => Some(Self::CapableOf),
            "/r/ReceivesAction" => Some(Self::ReceivesAction),
            "/r/AtLocation" => Some(Self::AtLocation),
            "/r/Causes" => Some(Self::Causes),
            "/r/CausesDesire" => Some(Self::CausesDesire),
            "/r/MotivatedByGoal" => Some(Self::MotivatedByGoal),
            "/r/HasPrerequisite" => Some(Self::HasPrerequisite),
            "/r/HasProperty" => Some(Self::HasProperty),
            "/r/RelatedTo" => Some(Self::RelatedTo),
            "/r/HasContext" => Some(Self::HasContext),
            "/r/HasSubevent" => Some(Self::HasSubevent),
            "/r/MadeOf" => Some(Self::MadeOf),
            "/r/CreatedBy" => Some(Self::CreatedBy),
            "/r/DerivedFrom" => Some(Self::DerivedFrom),
            "/r/FormOf" => Some(Self::FormOf),
            _ => None,
        }
    }

    /// Maps a ConceptNet relation onto `neuroaxis_core::SemanticRelationKind` and whether the
    /// direction should be inverted (`HasA(container, part)` -> `PartOf(part, container)`).
    pub fn to_semantic_relation(self) -> (SemanticRelationKind, bool) {
        match self {
            Self::Synonym | Self::SimilarTo => (SemanticRelationKind::Similar, false),
            Self::IsA | Self::MannerOf => (SemanticRelationKind::Hypernym, false),
            Self::Antonym | Self::DistinctFrom => (SemanticRelationKind::Antonym, false),
            Self::PartOf => (SemanticRelationKind::PartOf, false),
            Self::HasA => (SemanticRelationKind::PartOf, true),
            Self::UsedFor | Self::CapableOf | Self::ReceivesAction => {
                (SemanticRelationKind::UsedFor, false)
            }
            Self::AtLocation => (SemanticRelationKind::LocatedIn, false),
            Self::Causes | Self::CausesDesire | Self::MotivatedByGoal | Self::HasPrerequisite => {
                (SemanticRelationKind::Causes, false)
            }
            Self::HasProperty => (SemanticRelationKind::HasProperty, false),
            Self::RelatedTo
            | Self::HasContext
            | Self::HasSubevent
            | Self::MadeOf
            | Self::CreatedBy
            | Self::DerivedFrom
            | Self::FormOf => (SemanticRelationKind::Associated, false),
        }
    }

    /// Returns true if this relation expresses contrast/antonymy (never used as positive PPMI
    /// or positive Hebbian synapse).
    pub fn is_antonym_like(self) -> bool {
        matches!(self, Self::Antonym | Self::DistinctFrom)
    }

    /// Compact bucket ID for typed PPMI context features (`rel_bucket`).
    pub fn ppmi_bucket(self) -> u8 {
        match self {
            Self::Synonym => 1,
            Self::SimilarTo => 2,
            Self::IsA => 3,
            Self::MannerOf => 4,
            Self::PartOf => 5,
            Self::HasA => 6,
            Self::UsedFor => 7,
            Self::CapableOf => 8,
            Self::ReceivesAction => 9,
            Self::AtLocation => 10,
            Self::Causes | Self::CausesDesire | Self::MotivatedByGoal | Self::HasPrerequisite => 11,
            Self::HasProperty => 12,
            Self::RelatedTo => 13,
            Self::HasContext => 14,
            Self::HasSubevent => 15,
            Self::MadeOf => 16,
            Self::CreatedBy => 17,
            Self::DerivedFrom | Self::FormOf => 18,
            Self::Antonym | Self::DistinctFrom => 0,
        }
    }
}

/// Parsed ConceptNet node (`/c/{lang}/{term}[/{pos}...]`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ConceptNetNode {
    pub lang: String,
    pub lemma: String,
    pub pos: Option<char>,
}

/// One filtered ConceptNet assertion edge.
#[derive(Debug, Clone, PartialEq)]
pub struct ConceptNetEdge {
    pub rel: ConceptNetRel,
    pub start: ConceptNetNode,
    pub end: ConceptNetNode,
    pub weight: f32,
}

/// Summary counters returned by [`stream_conceptnet_edges`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConceptNetStreamStats {
    pub lines_scanned: usize,
    pub edges_kept: usize,
    pub en_en_edges: usize,
    pub pt_pt_edges: usize,
    pub cross_lingual_edges: usize,
}

/// Parses a ConceptNet node URI `/c/{lang}/{term}[/{pos}...]` if its language is in `allowed_langs`
/// and its normalized term is clean (2..=32 chars, at most 2 words, contains at least one letter).
pub fn parse_conceptnet_node(uri: &str, allowed_langs: &[&str]) -> Option<ConceptNetNode> {
    let rest = uri.strip_prefix("/c/")?;
    let mut parts = rest.split('/');
    let lang = parts.next()?;
    if !allowed_langs.contains(&lang) {
        return None;
    }
    let raw_term = parts.next()?;
    if raw_term.is_empty() || raw_term.len() > 40 {
        return None;
    }

    let mut lemma = String::with_capacity(raw_term.len());
    let mut word_count = 1usize;
    let mut has_alpha = false;
    let mut prev_space = false;
    for ch in raw_term.chars() {
        if ch == '_' || ch == ' ' {
            if !lemma.is_empty() && !prev_space {
                lemma.push(' ');
                word_count += 1;
                prev_space = true;
                if word_count > 2 {
                    return None;
                }
            }
        } else if ch.is_alphabetic() {
            for low in ch.to_lowercase() {
                lemma.push(low);
            }
            has_alpha = true;
            prev_space = false;
        } else if ch == '-' || ch == '\'' {
            if !lemma.is_empty() && !prev_space {
                lemma.push(ch);
            }
        } else {
            return None;
        }
    }
    let lemma = lemma.trim().to_string();
    let char_len = lemma.chars().count();
    if !has_alpha || !(2..=32).contains(&char_len) {
        return None;
    }

    let pos = parts.next().and_then(|p| match p {
        "n" => Some('n'),
        "v" => Some('v'),
        "a" | "s" => Some('a'),
        "r" => Some('r'),
        _ => None,
    });

    Some(ConceptNetNode {
        lang: lang.to_string(),
        lemma,
        pos,
    })
}

/// Fast extractor for `"weight": <float>` in ConceptNet's JSON metadata column without full
/// JSON DOM allocation per line.
pub fn extract_conceptnet_weight(meta_json: &str) -> Option<f32> {
    let idx = meta_json.find("\"weight\":")?;
    let after = meta_json[idx + 9..].trim_start();
    let end = after
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E'))
        .unwrap_or(after.len());
    if end == 0 {
        return None;
    }
    let val = after[..end].parse::<f32>().ok()?;
    val.is_finite().then_some(val)
}

/// Streams ConceptNet 5.7.0 assertions from a `.csv.gz` or plain `.csv`/`.tsv` file, invoking
/// `on_edge` for every filtered edge matching `langs`, `min_weight`, and supported predicates.
pub fn stream_conceptnet_edges<F>(
    path: &Path,
    min_weight: f32,
    langs: &[&str],
    mut on_edge: F,
) -> Result<ConceptNetStreamStats, IngestError>
where
    F: FnMut(ConceptNetEdge),
{
    let file = File::open(path).map_err(|source| IngestError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let is_gz = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));

    if is_gz {
        let decoder = GzDecoder::new(file);
        let reader = BufReader::with_capacity(256 * 1024, decoder);
        stream_reader(reader, path, min_weight, langs, &mut on_edge)
    } else {
        let reader = BufReader::with_capacity(256 * 1024, file);
        stream_reader(reader, path, min_weight, langs, &mut on_edge)
    }
}

fn stream_reader<R, F>(
    mut reader: R,
    path: &Path,
    min_weight: f32,
    langs: &[&str],
    on_edge: &mut F,
) -> Result<ConceptNetStreamStats, IngestError>
where
    R: BufRead,
    F: FnMut(ConceptNetEdge),
{
    let mut stats = ConceptNetStreamStats::default();
    let mut line = String::with_capacity(512);
    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|source| IngestError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        stats.lines_scanned += 1;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            continue;
        }
        let mut cols = trimmed.split('\t');
        let Some(_uri) = cols.next() else {
            continue;
        };
        let Some(rel_uri) = cols.next() else {
            continue;
        };
        let Some(start_uri) = cols.next() else {
            continue;
        };
        let Some(end_uri) = cols.next() else {
            continue;
        };
        let Some(meta_json) = cols.next() else {
            continue;
        };

        let Some(rel) = ConceptNetRel::from_uri(rel_uri) else {
            continue;
        };
        let Some(start) = parse_conceptnet_node(start_uri, langs) else {
            continue;
        };
        let Some(end) = parse_conceptnet_node(end_uri, langs) else {
            continue;
        };
        if start.lang == end.lang && start.lemma == end.lemma {
            continue;
        }
        let weight = extract_conceptnet_weight(meta_json).unwrap_or(1.0);
        if weight < min_weight {
            continue;
        }

        stats.edges_kept += 1;
        if start.lang == "en" && end.lang == "en" {
            stats.en_en_edges += 1;
        } else if start.lang == "pt" && end.lang == "pt" {
            stats.pt_pt_edges += 1;
        } else if start.lang != end.lang {
            stats.cross_lingual_edges += 1;
        }

        on_edge(ConceptNetEdge {
            rel,
            start,
            end,
            weight,
        });
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;

    #[test]
    fn parses_conceptnet_nodes_weights_and_gz_stream() {
        let n1 = parse_conceptnet_node("/c/en/coffee_cup/n/wn/artifact", &["en", "pt"])
            .expect("valid en node");
        assert_eq!(n1.lang, "en");
        assert_eq!(n1.lemma, "coffee cup");
        assert_eq!(n1.pos, Some('n'));

        assert!(parse_conceptnet_node("/c/fr/chat/n", &["en", "pt"]).is_none());
        assert!(parse_conceptnet_node("/c/en/a_very_long_phrase_with_words", &["en"]).is_none());
        assert_eq!(
            extract_conceptnet_weight(r#"{"dataset": "/d/wiktionary", "weight": 2.5}"#),
            Some(2.5)
        );

        let sample = "\
/a/[/r/Synonym/,/c/en/rapid/a/,/c/en/fast/a/]\t/r/Synonym\t/c/en/rapid/a\t/c/en/fast/a\t{\"weight\": 2.0}\n\
/a/[/r/Antonym/,/c/en/hot/a/,/c/en/cold/a/]\t/r/Antonym\t/c/en/hot/a\t/c/en/cold/a\t{\"weight\": 3.25}\n\
/a/[/r/Synonym/,/c/pt/rápido/,/c/en/fast/]\t/r/Synonym\t/c/pt/rápido\t/c/en/fast\t{\"weight\": 2.0}\n\
/a/[/r/RelatedTo/,/c/en/low/,/c/en/weight/]\t/r/RelatedTo\t/c/en/low\t/c/en/weight\t{\"weight\": 0.5}\n\
/a/[/r/Synonym/,/c/fr/rapide/,/c/en/fast/]\t/r/Synonym\t/c/fr/rapide\t/c/en/fast\t{\"weight\": 2.0}\n";

        let tmp = std::env::temp_dir().join("neuroaxis_test_conceptnet_sample.csv.gz");
        {
            let f = File::create(&tmp).expect("create gz");
            let mut enc = GzEncoder::new(f, Compression::fast());
            enc.write_all(sample.as_bytes()).expect("write gz");
            enc.finish().expect("finish gz");
        }

        let mut edges = Vec::new();
        let stats = stream_conceptnet_edges(&tmp, 1.0, &["en", "pt"], |e| edges.push(e))
            .expect("stream gz");
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(stats.lines_scanned, 5);
        assert_eq!(stats.edges_kept, 3);
        assert_eq!(stats.en_en_edges, 2);
        assert_eq!(stats.cross_lingual_edges, 1);
        assert_eq!(edges[0].rel, ConceptNetRel::Synonym);
        assert_eq!(edges[1].rel, ConceptNetRel::Antonym);
        assert!(edges[1].rel.is_antonym_like());
        assert_eq!(edges[2].start.lang, "pt");
        assert_eq!(edges[2].start.lemma, "rápido");
    }
}
