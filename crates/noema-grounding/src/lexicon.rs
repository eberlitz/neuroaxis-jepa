//! Curated subgraph extraction from WordNet 3.0 around visual and narrative concepts.

use std::collections::{HashMap, VecDeque};

use noema_core::SemanticRelationKind;
use noema_ingest::{SynsetKey, WordNetCorpus, WordNetSynset, pointer_to_relation};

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

/// Bounded WordNet subgraph (`~4,000` synsets) whose first `100` indices correspond 1-to-1
/// with the 100 aligned CIFAR-100 visual classes.
#[derive(Debug, Clone)]
pub struct SelectedLexicon {
    pub concepts: Vec<WordNetSynset>,
    pub key_to_idx: HashMap<SynsetKey, usize>,
    pub cifar_indices: Vec<usize>,
    pub relation_edges: Vec<(usize, usize, SemanticRelationKind)>,
}

impl SelectedLexicon {
    /// Builds a [`SelectedLexicon`] capped at `max_concepts` via BFS from the 100 CIFAR-100
    /// synsets and core narrative/spatial anchor lemmas.
    pub fn build(wn: &WordNetCorpus, cifar_keys: &[SynsetKey], max_concepts: usize) -> Self {
        let mut concepts = Vec::new();
        let mut key_to_idx = HashMap::new();
        let mut queue = VecDeque::new();
        let mut cifar_indices = Vec::with_capacity(cifar_keys.len());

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

        // 1. Reserve indices 0..cifar_keys.len() for the visual CIFAR-100 classes.
        for &k in cifar_keys {
            if let Some(idx) = push_key(k, &mut concepts, &mut key_to_idx, &mut queue) {
                cifar_indices.push(idx);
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
                        .unwrap_or(noema_core::PartOfSpeech::Unknown);
                    if !seen_roles.contains(&role) {
                        seen_roles.push(role);
                        push_key(k, &mut concepts, &mut key_to_idx, &mut queue);
                    }
                }
            }
        }

        // 3. BFS over WordNet semantic relations up to max_concepts.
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
                    push_key(ptr.target, &mut concepts, &mut key_to_idx, &mut queue);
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
                push_key(k, &mut concepts, &mut key_to_idx, &mut queue);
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
            cifar_indices,
            relation_edges,
        }
    }
}
