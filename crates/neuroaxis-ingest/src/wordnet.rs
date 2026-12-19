//! Princeton WordNet 3.0 (`WNdb-3.0`) parser.
//!
//! Handles the raw WNDB ASCII/Latin-1 format:
//! - skips leading-space license/comment lines;
//! - parses hex `w_cnt` vs decimal `p_cnt`;
//! - normalizes satellite adjective `'s'` pointers onto `'a'`;
//! - strips syntactic `(a)` / `(p)` / `(ip)` markers from lemmas;
//! - parses irregular morphology exceptions (`noun.exc`, `verb.exc`, `adj.exc`, `adv.exc`).

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::Path;

use neuroaxis_core::{PartOfSpeech, SemanticCategory, SemanticRelationKind};

use crate::IngestError;

/// Canonical WordNet synset key (`'s'` normalized to `'a'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SynsetKey {
    pub pos_code: char,
    pub offset: u32,
}

impl SynsetKey {
    /// Creates a normalized [`SynsetKey`], folding `'s'` (adjective satellite) to `'a'`.
    pub fn new(pos_code: char, offset: u32) -> Self {
        let normalized = if pos_code == 's' { 'a' } else { pos_code };
        Self {
            pos_code: normalized,
            offset,
        }
    }
}

impl fmt::Display for SynsetKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{:08}", self.pos_code, self.offset)
    }
}

/// Directed semantic pointer from one WordNet synset to another.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordNetPointer {
    pub symbol: String,
    pub target: SynsetKey,
}

/// Parsed WordNet synset entry.
#[derive(Debug, Clone)]
pub struct WordNetSynset {
    pub key: SynsetKey,
    pub lex_filenum: u8,
    pub pos: PartOfSpeech,
    pub category: SemanticCategory,
    pub lemmas: Vec<String>,
    pub gloss: String,
    pub raw_gloss: String,
    pub pointers: Vec<WordNetPointer>,
}

/// In-memory WordNet 3.0 corpus with lemma reverse index, sense ordering, and irregular exceptions.
#[derive(Debug, Clone)]
pub struct WordNetCorpus {
    pub synsets: HashMap<SynsetKey, WordNetSynset>,
    pub lemma_index: HashMap<String, Vec<SynsetKey>>,
    pub sense_ranks: HashMap<(String, SynsetKey), u16>,
    pub exceptions: Vec<(PartOfSpeech, String, String)>,
}

impl WordNetCorpus {
    /// Returns the 0-based WordNet frequency/sense rank for `(lemma, key)` when `index.*`
    /// metadata is loaded (`Some(0)` is WordNet Sense #1).
    pub fn sense_rank(&self, lemma: &str, key: SynsetKey) -> Option<u16> {
        let norm = clean_wn_lemma(lemma);
        self.sense_ranks.get(&(norm, key)).copied()
    }

    /// Returns WordNet Sense #1 (`rank == Some(0)`) for `lemma` in `pos_code`, if available.
    pub fn primary_sense_for_pos(&self, lemma: &str, pos_code: char) -> Option<SynsetKey> {
        let norm = clean_wn_lemma(lemma);
        let norm_pos = if pos_code == 's' { 'a' } else { pos_code };
        let keys = self.lemma_index.get(&norm)?;
        keys.iter().copied().find(|&k| {
            k.pos_code == norm_pos && self.sense_ranks.get(&(norm.clone(), k)) == Some(&0)
        })
    }

    /// Parses all 4 WordNet `data.*` files, optional `index.*` sense rankings, and 4 `*.exc`
    /// files from `wordnet_dir`.
    pub fn load_from_dir(wordnet_dir: &Path) -> Result<Self, IngestError> {
        let mut synsets = HashMap::new();
        let mut lemma_index: HashMap<String, Vec<SynsetKey>> = HashMap::new();
        let mut sense_ranks: HashMap<(String, SynsetKey), u16> = HashMap::new();

        for (file_name, expected_pos) in [
            ("data.noun", 'n'),
            ("data.verb", 'v'),
            ("data.adj", 'a'),
            ("data.adv", 'r'),
        ] {
            let path = wordnet_dir.join(file_name);
            let bytes = fs::read(&path).map_err(|source| IngestError::Io {
                path: path.clone(),
                source,
            })?;
            let text = String::from_utf8_lossy(&bytes);
            parse_data_str(&text, expected_pos, &mut synsets, &mut lemma_index)?;
        }

        for (file_name, expected_pos) in [
            ("index.noun", 'n'),
            ("index.verb", 'v'),
            ("index.adj", 'a'),
            ("index.adv", 'r'),
        ] {
            let path = wordnet_dir.join(file_name);
            if path.is_file() {
                let bytes = fs::read(&path).map_err(|source| IngestError::Io {
                    path: path.clone(),
                    source,
                })?;
                let text = String::from_utf8_lossy(&bytes);
                parse_index_str(&text, expected_pos, &mut sense_ranks);
            }
        }
        sort_lemma_index_by_sense(&mut lemma_index, &sense_ranks);

        let mut exceptions = Vec::new();
        for (file_name, pos) in [
            ("noun.exc", PartOfSpeech::Noun),
            ("verb.exc", PartOfSpeech::Verb),
            ("adj.exc", PartOfSpeech::Adjective),
            ("adv.exc", PartOfSpeech::Adverb),
        ] {
            let path = wordnet_dir.join(file_name);
            if path.is_file() {
                let bytes = fs::read(&path).map_err(|source| IngestError::Io {
                    path: path.clone(),
                    source,
                })?;
                let text = String::from_utf8_lossy(&bytes);
                parse_exc_str(&text, pos, &mut exceptions);
            }
        }

        Ok(Self {
            synsets,
            lemma_index,
            sense_ranks,
            exceptions,
        })
    }

    /// Parses a WNDB data string slice (useful for unit tests without disk archives).
    pub fn from_data_chunks(chunks: &[(&str, char)]) -> Result<Self, IngestError> {
        Self::from_data_and_index_chunks(chunks, &[])
    }

    /// Parses WNDB `data.*` and `index.*` chunks directly from string slices (useful for tests).
    pub fn from_data_and_index_chunks(
        data_chunks: &[(&str, char)],
        index_chunks: &[(&str, char)],
    ) -> Result<Self, IngestError> {
        let mut synsets = HashMap::new();
        let mut lemma_index = HashMap::new();
        let mut sense_ranks = HashMap::new();
        for &(text, pos) in data_chunks {
            parse_data_str(text, pos, &mut synsets, &mut lemma_index)?;
        }
        for &(text, pos) in index_chunks {
            parse_index_str(text, pos, &mut sense_ranks);
        }
        if !sense_ranks.is_empty() {
            sort_lemma_index_by_sense(&mut lemma_index, &sense_ranks);
        }
        Ok(Self {
            synsets,
            lemma_index,
            sense_ranks,
            exceptions: Vec::new(),
        })
    }
}

fn pos_sort_rank(pos: char) -> u8 {
    match pos {
        'n' => 0,
        'v' => 1,
        'a' | 's' => 2,
        'r' => 3,
        _ => 4,
    }
}

fn sort_lemma_index_by_sense(
    lemma_index: &mut HashMap<String, Vec<SynsetKey>>,
    sense_ranks: &HashMap<(String, SynsetKey), u16>,
) {
    if sense_ranks.is_empty() {
        return;
    }
    for (lemma, keys) in lemma_index.iter_mut() {
        keys.sort_by_key(|&k| {
            let rank = sense_ranks
                .get(&(lemma.clone(), k))
                .copied()
                .unwrap_or(u16::MAX);
            (rank, pos_sort_rank(k.pos_code), k.offset)
        });
    }
}

fn parse_index_str(
    text: &str,
    default_pos: char,
    sense_ranks: &mut HashMap<(String, SynsetKey), u16>,
) {
    for line in text.lines() {
        if line.is_empty() || line.starts_with(' ') {
            continue;
        }
        let tokens: Vec<&str> = line.split_ascii_whitespace().collect();
        if tokens.len() < 7 {
            continue;
        }
        let lemma = clean_wn_lemma(tokens[0]);
        if lemma.is_empty() {
            continue;
        }
        let pos_char = tokens[1].chars().next().unwrap_or(default_pos);
        let Ok(synset_cnt) = tokens[2].parse::<usize>() else {
            continue;
        };
        let Ok(p_cnt) = tokens[3].parse::<usize>() else {
            continue;
        };
        let offsets_start = 4 + p_cnt + 2;
        if offsets_start + synset_cnt > tokens.len() {
            continue;
        }
        for rank in 0..synset_cnt {
            if let Ok(offset) = tokens[offsets_start + rank].parse::<u32>() {
                let key = SynsetKey::new(pos_char, offset);
                sense_ranks
                    .entry((lemma.clone(), key))
                    .and_modify(|prev| *prev = (*prev).min(rank as u16))
                    .or_insert(rank as u16);
            }
        }
    }
}

/// Maps a WordNet pointer symbol onto `neuroaxis_core::SemanticRelationKind`.
pub fn pointer_to_relation(symbol: &str) -> Option<SemanticRelationKind> {
    match symbol {
        "@" | "@i" => Some(SemanticRelationKind::Hypernym),
        "~" | "~i" => Some(SemanticRelationKind::Hyponym),
        "#m" | "#s" | "#p" => Some(SemanticRelationKind::Holonym),
        "%m" | "%s" | "%p" => Some(SemanticRelationKind::Meronym),
        "&" | "$" => Some(SemanticRelationKind::Similar),
        "=" => Some(SemanticRelationKind::Associated),
        "!" => Some(SemanticRelationKind::Antonym),
        _ => None,
    }
}

/// Maps extended WordNet semantic pointers (`*` entailment, `>` cause, `+` derivational form,
/// `;c` topic domain) onto `neuroaxis_core::SemanticRelationKind` for richer WSD & commonsense graphs.
pub fn extended_pointer_to_relation(symbol: &str) -> Option<SemanticRelationKind> {
    match symbol {
        "*" | ">" => Some(SemanticRelationKind::Causes),
        "+" | ";c" => Some(SemanticRelationKind::Associated),
        _ => None,
    }
}

fn map_lex_to_pos_cat(ss_type: char, lex_filenum: u8) -> (PartOfSpeech, SemanticCategory) {
    match ss_type {
        'n' => {
            let cat = match lex_filenum {
                15 => SemanticCategory::Location,
                5 | 18 | 20 => SemanticCategory::LivingBeing,
                6 | 13 | 17 | 27 => SemanticCategory::PhysicalObject,
                4 => SemanticCategory::Action,
                7 => SemanticCategory::Property,
                _ => SemanticCategory::Abstract,
            };
            (PartOfSpeech::Noun, cat)
        }
        'v' => {
            let pos = if lex_filenum == 38 {
                PartOfSpeech::MotionVerb
            } else {
                PartOfSpeech::Verb
            };
            (pos, SemanticCategory::Action)
        }
        'a' | 's' => (PartOfSpeech::Adjective, SemanticCategory::Property),
        'r' => (PartOfSpeech::Adverb, SemanticCategory::Property),
        _ => (PartOfSpeech::Unknown, SemanticCategory::Unknown),
    }
}

fn clean_wn_lemma(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    if let Some(idx) = lower.find('(') {
        lower[..idx].to_string()
    } else {
        lower
    }
}

fn clean_gloss(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(idx) = trimmed.find("; \"") {
        let head = trimmed[..idx].trim();
        if !head.is_empty() {
            return head.to_string();
        }
    }
    trimmed.to_string()
}

fn parse_data_str(
    text: &str,
    default_pos: char,
    synsets: &mut HashMap<SynsetKey, WordNetSynset>,
    lemma_index: &mut HashMap<String, Vec<SynsetKey>>,
) -> Result<(), IngestError> {
    for (line_idx, line) in text.lines().enumerate() {
        if line.is_empty() || line.starts_with(' ') {
            continue;
        }
        let Some((meta, raw_gloss_part)) = line.split_once(" | ") else {
            continue;
        };
        let tokens: Vec<&str> = meta.split_ascii_whitespace().collect();
        if tokens.len() < 5 {
            return Err(IngestError::Parse {
                context: format!("WordNet data.{default_pos} line {}", line_idx + 1),
                message: "fewer than 5 metadata fields".to_string(),
            });
        }

        let offset: u32 = tokens[0].parse().map_err(|e| IngestError::Parse {
            context: format!("WordNet offset line {}", line_idx + 1),
            message: format!("{e}"),
        })?;
        let lex_filenum: u8 = tokens[1].parse().map_err(|e| IngestError::Parse {
            context: format!("WordNet lex_filenum line {}", line_idx + 1),
            message: format!("{e}"),
        })?;
        let ss_type = tokens[2].chars().next().unwrap_or(default_pos);
        let w_cnt = usize::from_str_radix(tokens[3], 16).map_err(|e| IngestError::Parse {
            context: format!("WordNet hex w_cnt line {}", line_idx + 1),
            message: format!("{e}"),
        })?;

        let mut cursor = 4usize;
        if cursor + w_cnt * 2 >= tokens.len() {
            return Err(IngestError::Parse {
                context: format!("WordNet words line {}", line_idx + 1),
                message: "truncated lemma list".to_string(),
            });
        }

        let mut lemmas = Vec::with_capacity(w_cnt);
        for _ in 0..w_cnt {
            let lemma = clean_wn_lemma(tokens[cursor]);
            if !lemma.is_empty() {
                lemmas.push(lemma);
            }
            cursor += 2;
        }

        let p_cnt: usize = tokens[cursor].parse().map_err(|e| IngestError::Parse {
            context: format!("WordNet p_cnt line {}", line_idx + 1),
            message: format!("{e}"),
        })?;
        cursor += 1;

        let mut pointers = Vec::with_capacity(p_cnt);
        for _ in 0..p_cnt {
            if cursor + 4 > tokens.len() {
                break;
            }
            let symbol = tokens[cursor].to_string();
            let target_offset: u32 = tokens[cursor + 1].parse().map_err(|e| IngestError::Parse {
                context: format!("WordNet ptr offset line {}", line_idx + 1),
                message: format!("{e}"),
            })?;
            let target_pos = tokens[cursor + 2].chars().next().unwrap_or('n');
            pointers.push(WordNetPointer {
                symbol,
                target: SynsetKey::new(target_pos, target_offset),
            });
            cursor += 4;
        }

        let key = SynsetKey::new(ss_type, offset);
        let (pos, category) = map_lex_to_pos_cat(ss_type, lex_filenum);
        let raw_gloss = raw_gloss_part.trim().to_string();
        let gloss = clean_gloss(&raw_gloss);

        for lemma in &lemmas {
            lemma_index.entry(lemma.clone()).or_default().push(key);
        }

        synsets.insert(
            key,
            WordNetSynset {
                key,
                lex_filenum,
                pos,
                category,
                lemmas,
                gloss,
                raw_gloss,
                pointers,
            },
        );
    }

    Ok(())
}

fn parse_exc_str(
    text: &str,
    pos: PartOfSpeech,
    out: &mut Vec<(PartOfSpeech, String, String)>,
) {
    for line in text.lines() {
        let mut parts = line.split_ascii_whitespace();
        let Some(inflected) = parts.next() else {
            continue;
        };
        let Some(base) = parts.next() else {
            continue;
        };
        out.push((pos, inflected.to_ascii_lowercase(), base.to_ascii_lowercase()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_wndb_hex_counts_latin1_and_categories() {
        let noun_sample = "  1 This is a WordNet license comment line\n\
            09217230 17 n 01 beach 0 001 @ 09428293 n 0000 | an area of sand sloping down to the water of a sea or lake; \"we walked on the beach\"\n\
            08541379 15 n 02 desert 0 arid_region 0 000 | arid land with little or no vegetation\n\
            00000100 06 n 0a ten_synset 0 w2 0 w3 0 w4 0 w5 0 w6 0 w7 0 w8 0 w9 0 w10 0 000 | synthetic ten-lemma hex count check with caf\u{00e9}\n";

        let verb_sample = "01904930 38 v 01 walk 0 000 01 + 00 01 | use one's feet to advance; advance by steps\n";

        let mut raw_bytes = noun_sample.as_bytes().to_vec();
        // Inject raw Latin-1 0xE9 byte directly inside a gloss to verify lossy UTF-8 handling.
        raw_bytes.extend_from_slice(
            b"00000200 13 n 01 espresso 0 000 | strong dark coffee brewed under caf\xe9 pressure\n",
        );
        let lossy_noun = String::from_utf8_lossy(&raw_bytes).into_owned();

        let corpus = WordNetCorpus::from_data_chunks(&[(&lossy_noun, 'n'), (verb_sample, 'v')])
            .expect("WNDB parse succeeds");

        let beach = &corpus.synsets[&SynsetKey::new('n', 9217230)];
        assert_eq!(beach.category, SemanticCategory::PhysicalObject);
        assert_eq!(beach.gloss, "an area of sand sloping down to the water of a sea or lake");
        assert_eq!(beach.pointers.len(), 1);
        assert_eq!(beach.pointers[0].symbol, "@");

        let desert = &corpus.synsets[&SynsetKey::new('n', 8541379)];
        assert_eq!(desert.category, SemanticCategory::Location);
        assert_eq!(desert.lemmas, vec!["desert", "arid_region"]);

        let ten = &corpus.synsets[&SynsetKey::new('n', 100)];
        assert_eq!(ten.lemmas.len(), 10);

        let walk = &corpus.synsets[&SynsetKey::new('v', 1904930)];
        assert_eq!(walk.pos, PartOfSpeech::MotionVerb);
        assert_eq!(walk.category, SemanticCategory::Action);

        assert!(corpus.synsets.contains_key(&SynsetKey::new('n', 200)));
    }

    #[test]
    fn index_sense_ordering_ranks_sense_one_before_earlier_offsets() {
        let noun_data = "\
            010153414 18 n 01 cat 0 000 | a spiteful woman gossip\n\
            002121620 05 n 02 cat 0 true_cat 0 000 | feline mammal usually having thick soft fur\n";
        let noun_index = "\
            cat n 2 2 @ ~ 2 1 02121620 10153414  \n";

        let corpus = WordNetCorpus::from_data_and_index_chunks(
            &[(noun_data, 'n')],
            &[(noun_index, 'n')],
        )
        .expect("parse data + index");

        let sense1 = SynsetKey::new('n', 2121620);
        let sense2 = SynsetKey::new('n', 10153414);
        assert_eq!(corpus.sense_rank("cat", sense1), Some(0));
        assert_eq!(corpus.sense_rank("cat", sense2), Some(1));
        assert_eq!(corpus.lemma_index.get("cat").map(|v| v.as_slice()), Some(&[sense1, sense2][..]));
    }

    #[test]
    fn pointer_to_relation_maps_antonym_similar_and_attribute() {
        assert_eq!(pointer_to_relation("!"), Some(SemanticRelationKind::Antonym));
        assert_eq!(pointer_to_relation("&"), Some(SemanticRelationKind::Similar));
        assert_eq!(pointer_to_relation("$"), Some(SemanticRelationKind::Similar));
        assert_eq!(pointer_to_relation("="), Some(SemanticRelationKind::Associated));
        assert_eq!(pointer_to_relation("@"), Some(SemanticRelationKind::Hypernym));
    }
}
