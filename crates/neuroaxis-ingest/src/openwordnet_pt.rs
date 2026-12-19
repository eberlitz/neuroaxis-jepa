//! Parser for OpenWordNet-PT (`wn-data-por.tab`, Open Multilingual Wordnet CC BY-SA)
//! aligning Portuguese lemmas directly to Princeton WordNet 3.0 synset offsets.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::IngestError;

/// Indexed OpenWordNet-PT mapping from `neuroaxis`'s `SynsetKey` string (`"{pos}:{offset:08}"`)
/// to deduplicated Portuguese lemmas in file order.
#[derive(Debug, Clone, Default)]
pub struct OpenWordNetPt {
    synset_to_lemmas: HashMap<String, Vec<String>>,
    total_lemmas: usize,
}

impl OpenWordNetPt {
    /// Parses an OMW `wn-data-por.tab` file from disk.
    pub fn load(path: &Path) -> Result<Self, IngestError> {
        let raw = fs::read_to_string(path).map_err(|source| IngestError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(Self::from_tab_str(&raw))
    }

    /// Parses OMW `wn-data-por.tab` lines (`"{offset:08}-{pos}\tlemma\t{pt_lemma}"`).
    pub fn from_tab_str(raw: &str) -> Self {
        let mut synset_to_lemmas: HashMap<String, Vec<String>> = HashMap::new();
        let mut total_lemmas = 0usize;

        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut cols = trimmed.split('\t');
            let Some(raw_syn) = cols.next() else {
                continue;
            };
            let Some(kind) = cols.next() else {
                continue;
            };
            let Some(raw_lemma) = cols.next() else {
                continue;
            };
            if kind.trim() != "lemma" && !kind.trim().ends_with(":lemma") {
                continue;
            }
            let Some((offset_str, pos_str)) = raw_syn.trim().split_once('-') else {
                continue;
            };
            let pos = pos_str.trim();
            let offset = offset_str.trim();
            if pos.len() != 1 || offset.len() != 8 || !offset.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let lemma = raw_lemma.trim().replace('_', " ").to_lowercase();
            if lemma.is_empty() || lemma.chars().count() > 48 {
                continue;
            }
            let key = format!("{pos}:{offset}");
            let entry = synset_to_lemmas.entry(key).or_default();
            if !entry.iter().any(|existing| existing == &lemma) {
                entry.push(lemma);
                total_lemmas += 1;
            }
        }

        Self {
            synset_to_lemmas,
            total_lemmas,
        }
    }

    /// Looks up Portuguese lemmas for a `ConceptNode::synset_key` (`"{pos}:{offset:08}"`),
    /// falling back from adjective satellite `"s:<offset>"` to `"a:<offset>"`.
    pub fn lemmas_for_synset_key(&self, key: &str) -> Option<&[String]> {
        if let Some(v) = self.synset_to_lemmas.get(key) {
            return Some(v.as_slice());
        }
        if let Some(rest) = key.strip_prefix("s:") {
            let alt = format!("a:{rest}");
            if let Some(v) = self.synset_to_lemmas.get(&alt) {
                return Some(v.as_slice());
            }
        }
        None
    }

    pub fn synset_count(&self) -> usize {
        self.synset_to_lemmas.len()
    }

    pub fn lemma_count(&self) -> usize {
        self.total_lemmas
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openwordnet_pt_tab_and_maps_satellite_adjectives() {
        let sample = "\
# OpenWN-PT\tpor\thttps://github.com/arademaker/openWordnet-PT\tCC BY-SA
00001740-a\tlemma\tcapaz
00001740-n\tlemma\tente
00001740-n\tlemma\tentidade
00001740-n\tlemma\tentidade
00001740-v\tpor:lemma\trespirar
";
        let own = OpenWordNetPt::from_tab_str(sample);
        assert_eq!(own.synset_count(), 3);
        assert_eq!(own.lemma_count(), 4);
        assert_eq!(
            own.lemmas_for_synset_key("n:00001740"),
            Some(&["ente".to_string(), "entidade".to_string()][..])
        );
        assert_eq!(
            own.lemmas_for_synset_key("a:00001740"),
            Some(&["capaz".to_string()][..])
        );
        assert_eq!(
            own.lemmas_for_synset_key("s:00001740"),
            Some(&["capaz".to_string()][..])
        );
        assert_eq!(
            own.lemmas_for_synset_key("v:00001740"),
            Some(&["respirar".to_string()][..])
        );
    }
}
