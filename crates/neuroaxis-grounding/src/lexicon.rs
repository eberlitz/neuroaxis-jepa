//! Curated subgraph extraction from WordNet 3.0 around visual and narrative concepts.

use std::collections::{HashMap, VecDeque};

use neuroaxis_core::SemanticRelationKind;
use neuroaxis_ingest::{SynsetKey, WordNetCorpus, WordNetSynset, pointer_to_relation};

/// Core anchor words kept alongside CIFAR-100 visual synsets so narrative reasoning,
/// spatial grounding, and zero-shot induction operate over rich real WordNet concepts.
const CORE_ANCHOR_LEMMAS: &[&str] = &[
    "beach",
    "ocean",
    "sand",
    "water",
    "wave",
    "sun",
    "warm",
    "forest",
    "tree",
    "river",
    "kitchen",
    "refrigerator",
    "hospital",
    "city",
    "place",
    "traveler",
    "person",
    "walk",
    "travel",
    "enter",
    "arrive",
    "see",
    "open",
    "go",
    "run",
];

/// Bounded WordNet subgraph whose first `visual_indices.len()` indices correspond 1-to-1
/// with the aligned visual concept classes.
#[derive(Debug, Clone)]
pub struct SelectedLexicon {
    pub concepts: Vec<WordNetSynset>,
    pub key_to_idx: HashMap<SynsetKey, usize>,
    pub visual_indices: Vec<usize>,
    pub relation_edges: Vec<(usize, usize, SemanticRelationKind)>,
}

impl SelectedLexicon {
    /// Builds a [`SelectedLexicon`] capped at `max_concepts` via BFS from `visual_seed_keys`
    /// and core narrative/spatial anchor lemmas.
    pub fn build(wn: &WordNetCorpus, visual_seed_keys: &[SynsetKey], max_concepts: usize) -> Self {
        let mut concepts = Vec::new();
        let mut key_to_idx = HashMap::new();
        let mut queue = VecDeque::new();
        let mut visual_indices = Vec::with_capacity(visual_seed_keys.len());

        let push_key = |k: SynsetKey, concepts: &mut Vec<WordNetSynset>, key_to_idx: &mut HashMap<SynsetKey, usize>, queue: &mut VecDeque<SynsetKey>| -> Option<usize> {
            if let Some(&idx) = key_to_idx.get(&k) {
                return Some(idx);
            }
            if concepts.len() >= max_concepts {
                return None;
            }
            let syn = wn.synsets.get(&k)?.clone();
            let idx = concepts.len();
            key_to_idx.insert(k, idx);
            concepts.push(syn);
            queue.push_back(k);
            Some(idx)
        };

        let push_with_primary_senses = |k: SynsetKey, concepts: &mut Vec<WordNetSynset>, key_to_idx: &mut HashMap<SynsetKey, usize>, queue: &mut VecDeque<SynsetKey>| {
            let Some(idx) = push_key(k, concepts, key_to_idx, queue) else {
                return;
            };
            let Some(lemmas) = concepts.get(idx).map(|s| s.lemmas.clone()) else {
                return;
            };
            for lemma in lemmas {
                if concepts.len() >= max_concepts {
                    break;
                }
                if lemma.contains('_') {
                    continue;
                }
                if wn.sense_rank(&lemma, k) != Some(0) {
                    if let Some(p_key) = wn.primary_sense_for_pos(&lemma, k.pos_code) {
                        push_key(p_key, concepts, key_to_idx, queue);
                    }
                }
            }
        };

        // 1. Reserve indices 0..visual_seed_keys.len() for the visual WordNet classes.
        for &k in visual_seed_keys {
            if let Some(idx) = push_key(k, &mut concepts, &mut key_to_idx, &mut queue) {
                visual_indices.push(idx);
            }
        }

        // 2. Ensure core narrative and spatial anchors cover distinct grammatical roles (Noun, Verb, MotionVerb, etc.).
        for &lemma in CORE_ANCHOR_LEMMAS {
            if let Some(keys) = wn.lemma_index.get(lemma) {
                let mut seen_roles = Vec::new();
                for &k in keys {
                    if concepts.len() >= max_concepts {
                        break;
                    }
                    let role = wn
                        .synsets
                        .get(&k)
                        .map(|s| s.pos)
                        .unwrap_or(neuroaxis_core::PartOfSpeech::Unknown);
                    if !seen_roles.contains(&role) {
                        seen_roles.push(role);
                        push_with_primary_senses(k, &mut concepts, &mut key_to_idx, &mut queue);
                    }
                }
            }
        }

        // 3. BFS over WordNet semantic relations up to max_concepts, automatically pulling Sense #1
        //    whenever BFS lands on a secondary sense of a single-word lemma.
        while concepts.len() < max_concepts {
            let Some(k) = queue.pop_front() else {
                break;
            };
            let Some(syn) = wn.synsets.get(&k) else {
                continue;
            };
            for ptr in &syn.pointers {
                if concepts.len() >= max_concepts {
                    break;
                }
                if pointer_to_relation(&ptr.symbol).is_some() {
                    push_with_primary_senses(ptr.target, &mut concepts, &mut key_to_idx, &mut queue);
                }
            }
        }

        // 4. Deterministically top up to max_concepts (e.g. 100,000+ synsets) if BFS components
        //    finished before reaching max_concepts.
        if concepts.len() < max_concepts {
            let mut remaining: Vec<SynsetKey> = wn
                .synsets
                .keys()
                .copied()
                .filter(|k| !key_to_idx.contains_key(k))
                .collect();
            remaining.sort();
            for k in remaining {
                if concepts.len() >= max_concepts {
                    break;
                }
                push_with_primary_senses(k, &mut concepts, &mut key_to_idx, &mut queue);
            }
        }

        // 4. Collect internal semantic edges.
        let mut relation_edges = Vec::new();
        for (u_idx, syn) in concepts.iter().enumerate() {
            for ptr in &syn.pointers {
                if let Some(rel) = pointer_to_relation(&ptr.symbol) {
                    if let Some(&v_idx) = key_to_idx.get(&ptr.target) {
                        if u_idx != v_idx {
                            relation_edges.push((u_idx, v_idx, rel));
                        }
                    }
                }
            }
        }

        Self {
            concepts,
            key_to_idx,
            visual_indices,
            relation_edges,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_lexicon_pulls_primary_senses_when_bfs_lands_on_secondary_sense() {
        let noun_data = "\
            09217230 17 n 01 beach 0 002 @ 00815320 n 0000 @ 10153414 n 0000 | sandy shore\n\
            00815320 04 n 03 steering 0 guidance 0 direction 1 000 | the act of setting and holding a course\n\
            08679972 15 n 02 direction 0 way 0 000 | a line leading to a place or point\n\
            10153414 18 n 01 cat 0 000 | a spiteful woman gossip\n\
            02121620 05 n 02 cat 0 true_cat 0 000 | feline mammal usually having thick soft fur\n";
        let noun_index = "\
            beach n 1 0 1 1 09217230\n\
            direction n 2 0 2 1 08679972 00815320\n\
            cat n 2 0 2 1 02121620 10153414\n";

        let wn = WordNetCorpus::from_data_and_index_chunks(&[(noun_data, 'n')], &[(noun_index, 'n')])
            .expect("parse data + index");
        // Seed BFS strictly from `beach`, whose hypernyms hit secondary senses of `direction` and `cat`.
        let beach_key = SynsetKey::new('n', 9217230);
        let lexicon = SelectedLexicon::build(&wn, &[beach_key], 16);

        assert!(lexicon.key_to_idx.contains_key(&SynsetKey::new('n', 8679972)));
        assert!(lexicon.key_to_idx.contains_key(&SynsetKey::new('n', 2121620)));
    }
}
