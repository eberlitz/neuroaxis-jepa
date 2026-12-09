//! CIFAR-100 binary loader and deterministic 100-class WordNet synset alignment.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use crate::IngestError;
use crate::wordnet::{SynsetKey, WordNetCorpus};

pub const CIFAR_IMAGE_BYTES: usize = 3 * 32 * 32;
pub const CIFAR_RECORD_BYTES: usize = 2 + CIFAR_IMAGE_BYTES; // 3074 bytes: [coarse, fine, 3072 CHW RGB]

/// One split (`train.bin` or `test.bin`) stored compactly in CPU RAM.
#[derive(Debug, Clone)]
pub struct Cifar100Split {
    pub num_images: usize,
    pub coarse_labels: Vec<u8>,
    pub fine_labels: Vec<u8>,
    pub pixels_chw: Vec<u8>,
}

impl Cifar100Split {
    /// Parses raw CIFAR-100 binary bytes (`3074` bytes per image).
    pub fn from_bytes(bytes: &[u8], context: &str) -> Result<Self, IngestError> {
        if bytes.is_empty() || !bytes.len().is_multiple_of(CIFAR_RECORD_BYTES) {
            return Err(IngestError::Parse {
                context: context.to_string(),
                message: format!(
                    "byte length {} is not a positive multiple of {CIFAR_RECORD_BYTES}",
                    bytes.len()
                ),
            });
        }
        let num_images = bytes.len() / CIFAR_RECORD_BYTES;
        let mut coarse_labels = Vec::with_capacity(num_images);
        let mut fine_labels = Vec::with_capacity(num_images);
        let mut pixels_chw = Vec::with_capacity(num_images * CIFAR_IMAGE_BYTES);

        for rec in bytes.chunks_exact(CIFAR_RECORD_BYTES) {
            coarse_labels.push(rec[0]);
            fine_labels.push(rec[1]);
            pixels_chw.extend_from_slice(&rec[2..]);
        }

        Ok(Self {
            num_images,
            coarse_labels,
            fine_labels,
            pixels_chw,
        })
    }

    /// Returns the `[3072]` CHW RGB byte slice for image `idx`.
    pub fn image_slice(&self, idx: usize) -> Option<&[u8]> {
        let start = idx.checked_mul(CIFAR_IMAGE_BYTES)?;
        let end = start.checked_add(CIFAR_IMAGE_BYTES)?;
        self.pixels_chw.get(start..end)
    }

    /// Returns all image indices matching `fine_class`.
    pub fn indices_for_fine_class(&self, fine_class: usize) -> Vec<usize> {
        self.fine_labels
            .iter()
            .enumerate()
            .filter_map(|(i, &lbl)| (usize::from(lbl) == fine_class).then_some(i))
            .collect()
    }
}

/// Complete CIFAR-100 dataset (50,000 train + 10,000 test images across 100 classes).
#[derive(Debug, Clone)]
pub struct Cifar100Dataset {
    pub fine_names: Vec<String>,
    pub coarse_names: Vec<String>,
    pub train: Cifar100Split,
    pub test: Cifar100Split,
}

impl Cifar100Dataset {
    /// Loads `fine_label_names.txt`, `coarse_label_names.txt`, `train.bin`, and `test.bin`.
    pub fn load_from_dir(dir: &Path) -> Result<Self, IngestError> {
        let fine_names = read_label_names(&dir.join("fine_label_names.txt"))?;
        let coarse_names = read_label_names(&dir.join("coarse_label_names.txt"))?;

        let train_bytes = fs::read(dir.join("train.bin")).map_err(|source| IngestError::Io {
            path: dir.join("train.bin"),
            source,
        })?;
        let test_bytes = fs::read(dir.join("test.bin")).map_err(|source| IngestError::Io {
            path: dir.join("test.bin"),
            source,
        })?;

        let train = Cifar100Split::from_bytes(&train_bytes, "cifar100/train.bin")?;
        let test = Cifar100Split::from_bytes(&test_bytes, "cifar100/test.bin")?;

        Ok(Self {
            fine_names,
            coarse_names,
            train,
            test,
        })
    }

    /// Maps each fine class index (`0..100`) to its most frequent coarse class name.
    pub fn fine_to_coarse_names(&self) -> Vec<String> {
        let mut result = vec![String::new(); self.fine_names.len()];
        for (&fine, &coarse) in self
            .train
            .fine_labels
            .iter()
            .zip(self.train.coarse_labels.iter())
        {
            let f_idx = usize::from(fine);
            let c_idx = usize::from(coarse);
            if f_idx < result.len() && c_idx < self.coarse_names.len() && result[f_idx].is_empty()
            {
                result[f_idx] = self.coarse_names[c_idx].clone();
            }
        }
        result
    }
}

fn read_label_names(path: &Path) -> Result<Vec<String>, IngestError> {
    let raw = fs::read_to_string(path).map_err(|source| IngestError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect())
}

fn fine_lemma_candidates(fine_name: &str) -> Vec<&str> {
    match fine_name {
        "aquarium_fish" => vec!["aquarium_fish", "goldfish", "fish"],
        "maple_tree" => vec!["maple_tree", "maple"],
        "oak_tree" => vec!["oak_tree", "oak"],
        "palm_tree" => vec!["palm_tree", "palm"],
        "pine_tree" => vec!["pine_tree", "pine"],
        "willow_tree" => vec!["willow_tree", "willow"],
        "pickup_truck" => vec!["pickup_truck", "pickup"],
        "lawn_mower" => vec!["lawn_mower", "mower"],
        "sweet_pepper" => vec!["sweet_pepper", "bell_pepper", "pepper"],
        "flatfish" => vec!["flatfish", "flounder"],
        "streetcar" => vec!["streetcar", "tram"],
        other => vec![other],
    }
}

fn has_hypernym_keyword(wn: &WordNetCorpus, key: SynsetKey, keywords: &[&str], depth: usize) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(syn) = wn.synsets.get(&key) else {
        return false;
    };
    let gloss_low = syn.raw_gloss.to_ascii_lowercase();
    for &kw in keywords {
        if gloss_low.contains(kw) || syn.lemmas.iter().any(|l| l.contains(kw)) {
            return true;
        }
    }
    for ptr in &syn.pointers {
        if ptr.symbol == "@" || ptr.symbol == "@i" {
            if has_hypernym_keyword(wn, ptr.target, keywords, depth - 1) {
                return true;
            }
        }
    }
    false
}

fn score_synset_for_coarse(
    wn: &WordNetCorpus,
    key: SynsetKey,
    coarse_name: &str,
    fine_name: &str,
) -> i32 {
    let Some(syn) = wn.synsets.get(&key) else {
        return i32::MIN;
    };
    if key.pos_code != 'n' {
        return i32::MIN / 2;
    }
    let mut score = 0i32;
    if syn.lemmas.iter().any(|l| l == fine_name) {
        score += 30;
    }

    match coarse_name {
        "aquatic_mammals" | "fish" | "insects" | "large_carnivores"
        | "large_omnivores_and_herbivores" | "medium_mammals"
        | "non-insect_invertebrates" | "reptiles" | "small_mammals" => {
            if syn.lex_filenum == 5 {
                score += 120;
            }
            if has_hypernym_keyword(wn, key, &["animal", "mammal", "fish", "insect", "bird", "reptile", "creature", "rodent"], 4) {
                score += 50;
            }
        }
        "people" => {
            if syn.lex_filenum == 18 {
                score += 120;
            }
            if has_hypernym_keyword(wn, key, &["person", "human", "child", "male", "female", "adult"], 3) {
                score += 50;
            }
        }
        "flowers" | "trees" => {
            if syn.lex_filenum == 20 {
                score += 120;
            }
            if has_hypernym_keyword(wn, key, &["plant", "tree", "flower", "woody"], 3) {
                score += 50;
            }
        }
        "fruit_and_vegetables" => {
            if matches!(syn.lex_filenum, 13 | 20) {
                score += 100;
            }
            if has_hypernym_keyword(wn, key, &["fruit", "vegetable", "edible", "citrus", "fungus"], 4) {
                score += 60;
            }
        }
        "food_containers" => {
            if syn.lex_filenum == 6 {
                score += 110;
            }
            if has_hypernym_keyword(wn, key, &["container", "vessel", "dish", "tableware", "drink", "food"], 4) {
                score += 60;
            }
        }
        "household_electrical_devices" | "household_furniture" => {
            if syn.lex_filenum == 6 {
                score += 110;
            }
            if has_hypernym_keyword(wn, key, &["device", "furniture", "instrument", "machine", "appliance", "seat", "bed"], 4) {
                score += 50;
            }
        }
        "vehicles_1" | "vehicles_2" => {
            if syn.lex_filenum == 6 {
                score += 110;
            }
            if has_hypernym_keyword(wn, key, &["vehicle", "wheeled", "armored", "transport", "aircraft", "spacecraft", "train", "car"], 4) {
                score += 70;
            }
        }
        "large_natural_outdoor_scenes" => {
            if matches!(syn.lex_filenum, 17 | 15 | 19 | 14) {
                score += 110;
            }
            if has_hypernym_keyword(wn, key, &["water", "trees", "land", "elevation", "vapor", "sky", "area", "natural"], 3) {
                score += 50;
            }
        }
        "large_man-made_outdoor_things" => {
            if matches!(syn.lex_filenum, 6 | 15) {
                score += 110;
            }
            if has_hypernym_keyword(wn, key, &["structure", "building", "way", "road", "bridge", "house", "fortified"], 4) {
                score += 60;
            }
        }
        _ => {}
    }

    score
}

/// Deterministically aligns all 100 CIFAR-100 fine classes to unique-intended WordNet noun synsets
/// using `coarse_label`, `lex_filenum`, and WordNet hypernym/gloss cues.
pub fn align_cifar100_to_wordnet(
    cifar: &Cifar100Dataset,
    wn: &WordNetCorpus,
) -> Result<Vec<SynsetKey>, IngestError> {
    let fine_to_coarse = cifar.fine_to_coarse_names();
    let mut aligned = Vec::with_capacity(cifar.fine_names.len());
    let mut used = HashSet::new();

    for (idx, fine_name) in cifar.fine_names.iter().enumerate() {
        let coarse_name = fine_to_coarse
            .get(idx)
            .map(String::as_str)
            .unwrap_or("");

        let mut best: Option<(i32, SynsetKey)> = None;
        for cand_lemma in fine_lemma_candidates(fine_name) {
            if let Some(keys) = wn.lemma_index.get(cand_lemma) {
                for &k in keys {
                    if k.pos_code != 'n' {
                        continue;
                    }
                    let mut score = score_synset_for_coarse(wn, k, coarse_name, fine_name);
                    if !used.contains(&k) {
                        score += 5;
                    }
                    if best.map(|(b_score, _)| score > b_score).unwrap_or(true) {
                        best = Some((score, k));
                    }
                }
            }
        }

        let Some((_, chosen_key)) = best else {
            return Err(IngestError::AlignmentFailed {
                fine_name: fine_name.clone(),
                coarse_name: coarse_name.to_string(),
            });
        };
        used.insert(chosen_key);
        aligned.push(chosen_key);
    }

    Ok(aligned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cifar100_binary_records() {
        let mut raw = vec![0u8; CIFAR_RECORD_BYTES * 2];
        raw[0] = 10; // coarse 0
        raw[1] = 71; // fine 0 ("sea")
        raw[2] = 128; // first pixel

        raw[CIFAR_RECORD_BYTES] = 17; // coarse 1
        raw[CIFAR_RECORD_BYTES + 1] = 33; // fine 1 ("forest")
        raw[CIFAR_RECORD_BYTES + 2 + CIFAR_IMAGE_BYTES - 1] = 255; // last pixel

        let split = Cifar100Split::from_bytes(&raw, "test_mem").expect("valid CIFAR records");
        assert_eq!(split.num_images, 2);
        assert_eq!(split.coarse_labels, vec![10, 17]);
        assert_eq!(split.fine_labels, vec![71, 33]);
        assert_eq!(split.image_slice(0).unwrap()[0], 128);
        assert_eq!(
            split.image_slice(1).unwrap()[CIFAR_IMAGE_BYTES - 1],
            255
        );
        assert_eq!(split.indices_for_fine_class(33), vec![1]);
    }
}
