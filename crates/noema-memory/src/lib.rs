//! Dual-tier associative memory and multilingual lexical grounding.
//!
//! `noema-memory` stores:
//! 1. **Concept Store:** language-agnostic [`ConceptNode`] entries, conceptual
//!    embeddings, and optional visual prototype vectors.
//! 2. **Multilingual Lexical Binding Table:** maps `(LanguageTag, surface_word)`
//!    pairs to weighted [`ConceptId`] references.
//! 3. **Semantic Hebbian Graph:** dynamic associative synapses updated online
//!    when concepts co-activate in the Global Workspace.
//! 4. **Episodic Modern Hopfield Bank:** recent workspace snapshots queried via
//!    temperature-scaled softmax attention.

use std::collections::{HashMap, VecDeque};

use noema_core::{
    ConceptId, ConceptNode, LanguageTag, PartOfSpeech, SemanticCategory, blend_unit_vecs,
    cosine_similarity, deterministic_unit_vec, english_lemma_candidates, l2_normalize,
    normalize_token, stable_hash,
};
use thiserror::Error;

/// Errors returned by [`AssociativeMemory`] operations.
#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("embedding dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
}

/// Dual-tier associative memory combining Hebbian concept graphs and a
/// Modern Hopfield episodic buffer.
#[derive(Debug, Clone)]
pub struct AssociativeMemory {
    dim: usize,
    next_id: u32,
    concepts: HashMap<ConceptId, ConceptNode>,
    concept_embeddings: HashMap<ConceptId, Vec<f32>>,
    visual_prototypes: HashMap<ConceptId, Vec<f32>>,
    lexicon: HashMap<(LanguageTag, String), Vec<(ConceptId, f32)>>,
    reverse_lexicon: HashMap<(ConceptId, LanguageTag), Vec<(String, f32)>>,
    exceptions: HashMap<(LanguageTag, String), String>,
    synapses: HashMap<ConceptId, HashMap<ConceptId, f32>>,
    episodes: VecDeque<Vec<f32>>,
    max_episodes: usize,
    location_anchor: Vec<f32>,
}

impl AssociativeMemory {
    /// Creates an empty [`AssociativeMemory`] with embedding dimension `dim`.
    pub fn new(dim: usize) -> Self {
        let location_anchor = deterministic_unit_vec(stable_hash(b"category:Location"), dim);
        Self {
            dim,
            next_id: 1,
            concepts: HashMap::new(),
            concept_embeddings: HashMap::new(),
            visual_prototypes: HashMap::new(),
            lexicon: HashMap::new(),
            reverse_lexicon: HashMap::new(),
            exceptions: HashMap::new(),
            synapses: HashMap::new(),
            episodes: VecDeque::new(),
            max_episodes: 256,
            location_anchor,
        }
    }

    /// Embedding vector dimension.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of registered concepts.
    pub fn concept_count(&self) -> usize {
        self.concepts.len()
    }

    /// Number of stored episodic snapshots.
    pub fn episode_count(&self) -> usize {
        self.episodes.len()
    }

    /// Prototype vector representing the `Location` semantic category.
    pub fn location_prototype(&self) -> &[f32] {
        &self.location_anchor
    }

    /// Registers a concept with its conceptual embedding and optional visual prototype.
    pub fn insert_concept(
        &mut self,
        category: SemanticCategory,
        canonical_pos: PartOfSpeech,
        definition: Option<String>,
        embedding: Vec<f32>,
        visual_prototype: Option<Vec<f32>>,
        origin_epoch: u64,
    ) -> Result<ConceptId, MemoryError> {
        self.insert_concept_with_synset(
            category,
            canonical_pos,
            definition,
            None,
            embedding,
            visual_prototype,
            origin_epoch,
        )
    }

    /// Registers a concept with an optional WordNet synset identifier, conceptual embedding,
    /// and optional visual prototype.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_concept_with_synset(
        &mut self,
        category: SemanticCategory,
        canonical_pos: PartOfSpeech,
        definition: Option<String>,
        synset_key: Option<String>,
        embedding: Vec<f32>,
        visual_prototype: Option<Vec<f32>>,
        origin_epoch: u64,
    ) -> Result<ConceptId, MemoryError> {
        if embedding.len() != self.dim {
            return Err(MemoryError::DimensionMismatch {
                expected: self.dim,
                actual: embedding.len(),
            });
        }
        if let Some(ref vis) = visual_prototype {
            if vis.len() != self.dim {
                return Err(MemoryError::DimensionMismatch {
                    expected: self.dim,
                    actual: vis.len(),
                });
            }
        }

        let id = ConceptId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);

        let node = ConceptNode {
            id,
            category,
            canonical_pos,
            definition,
            synset_key,
            has_visual_prototype: visual_prototype.is_some(),
            origin_epoch,
        };

        self.concepts.insert(id, node);
        self.concept_embeddings
            .insert(id, l2_normalize(&embedding));
        if let Some(vis) = visual_prototype {
            self.visual_prototypes.insert(id, l2_normalize(&vis));
        }

        Ok(id)
    }

    /// Registers an irregular morphological exception (`inflected -> base_lemma`) for `lang`.
    pub fn register_inflection(&mut self, lang: LanguageTag, inflected: &str, base_lemma: &str) {
        let inf = normalize_token(inflected);
        let base = normalize_token(base_lemma);
        if !inf.is_empty() && !base.is_empty() && inf != base {
            self.exceptions.insert((lang, inf), base);
        }
    }

    /// Resolves a surface token to candidate `(ConceptId, confidence)` pairs, checking exact
    /// lexical entries first, then registered irregular exceptions, then English lemma candidates.
    pub fn resolve_lexeme(&self, lang: &LanguageTag, surface: &str) -> Vec<(ConceptId, f32)> {
        let norm = normalize_token(surface);
        if norm.is_empty() {
            return Vec::new();
        }
        if let Some(hits) = self.lexicon.get(&(lang.clone(), norm.clone())) {
            return hits.clone();
        }
        if let Some(base) = self.exceptions.get(&(lang.clone(), norm.clone())) {
            if let Some(hits) = self.lexicon.get(&(lang.clone(), base.clone())) {
                return hits.clone();
            }
        }
        if lang.as_str() == "en" {
            for candidate in english_lemma_candidates(&norm) {
                if let Some(hits) = self.lexicon.get(&(lang.clone(), candidate)) {
                    return hits.clone();
                }
            }
        }
        Vec::new()
    }

    /// Returns metadata for a concept if present.
    pub fn concept(&self, id: ConceptId) -> Option<&ConceptNode> {
        self.concepts.get(&id)
    }

    /// Returns the concept embedding slice if present.
    pub fn concept_embedding(&self, id: ConceptId) -> Option<&[f32]> {
        self.concept_embeddings.get(&id).map(Vec::as_slice)
    }

    /// Returns the visual prototype embedding for a concept if grounded visually.
    pub fn visual_prototype(&self, id: ConceptId) -> Option<&[f32]> {
        self.visual_prototypes.get(&id).map(Vec::as_slice)
    }

    /// Looks up all `(ConceptId, confidence)` bindings for `(lang, surface)`.
    pub fn lookup_lexeme(&self, lang: &LanguageTag, surface: &str) -> Option<&[(ConceptId, f32)]> {
        let key = (lang.clone(), normalize_token(surface));
        self.lexicon.get(&key).map(Vec::as_slice)
    }

    /// Returns the canonical `PartOfSpeech` for the highest-confidence concept bound to `surface`.
    pub fn primary_pos(&self, lang: &LanguageTag, surface: &str) -> Option<PartOfSpeech> {
        let hits = self.lookup_lexeme(lang, surface)?;
        let top_id = hits.first()?.0;
        self.concepts.get(&top_id).map(|c| c.canonical_pos)
    }

    /// Returns a human-readable label for `id` in `preferred_lang`, falling back to `"en"`,
    /// any other bound language, or `#<id>`.
    pub fn label_for(&self, id: ConceptId, preferred_lang: &LanguageTag) -> String {
        if let Some(entries) = self.reverse_lexicon.get(&(id, preferred_lang.clone())) {
            if let Some((word, _)) = entries.first() {
                return word.clone();
            }
        }
        if let Some(entries) = self.reverse_lexicon.get(&(id, LanguageTag::en())) {
            if let Some((word, _)) = entries.first() {
                return word.clone();
            }
        }
        for ((cid, _lang), entries) in &self.reverse_lexicon {
            if *cid == id {
                if let Some((word, _)) = entries.first() {
                    return word.clone();
                }
            }
        }
        format!("{id}")
    }

    /// Binds or strengthens `(lang, surface) -> concept` online without retraining neural weights.
    pub fn bind_lexeme_hebbian(
        &mut self,
        surface: &str,
        lang: LanguageTag,
        concept: ConceptId,
        confidence_delta: f32,
    ) -> f32 {
        let normalized = normalize_token(surface);
        if normalized.is_empty() || !self.concepts.contains_key(&concept) {
            return 0.0;
        }

        let entries = self.lexicon.entry((lang.clone(), normalized.clone())).or_default();
        let new_conf = if let Some(existing) = entries.iter_mut().find(|(cid, _)| *cid == concept) {
            existing.1 = (existing.1 + confidence_delta).clamp(0.0, 1.0);
            existing.1
        } else {
            let c = confidence_delta.clamp(0.0, 1.0);
            entries.push((concept, c));
            c
        };
        entries.sort_by(|a, b| b.1.total_cmp(&a.1));

        let rev = self.reverse_lexicon.entry((concept, lang)).or_default();
        if let Some(existing) = rev.iter_mut().find(|(w, _)| *w == normalized) {
            existing.1 = new_conf;
        } else {
            rev.push((normalized, new_conf));
        }
        rev.sort_by(|a, b| b.1.total_cmp(&a.1));

        new_conf
    }

    /// Adds or reinforces a symmetric associative synapse between two concepts.
    pub fn add_synapse(&mut self, a: ConceptId, b: ConceptId, weight: f32) {
        if a == b || !self.concepts.contains_key(&a) || !self.concepts.contains_key(&b) {
            return;
        }
        let clamped = weight.clamp(0.0, 1.0);
        self.synapses.entry(a).or_default().insert(b, clamped);
        self.synapses.entry(b).or_default().insert(a, clamped);
    }

    /// Returns the synaptic weight between `a` and `b`.
    pub fn synapse_weight(&self, a: ConceptId, b: ConceptId) -> f32 {
        self.synapses
            .get(&a)
            .and_then(|neighbors| neighbors.get(&b))
            .copied()
            .unwrap_or(0.0)
    }

    /// Bounded online Hebbian update over co-active concepts in the current epoch.
    pub fn strengthen_hebbian(&mut self, activations: &[(ConceptId, f32)], lr: f32, decay: f32) {
        for i in 0..activations.len() {
            let (ci, ai) = activations[i];
            if ai <= 0.0 {
                continue;
            }
            for j in (i + 1)..activations.len() {
                let (cj, aj) = activations[j];
                if ci == cj || aj <= 0.0 {
                    continue;
                }
                let prev = self.synapse_weight(ci, cj);
                let updated = ((1.0 - decay) * prev + lr * ai * aj).clamp(0.0, 1.0);
                self.add_synapse(ci, cj, updated);
            }
        }
    }

    /// Stores a context vector snapshot in the bounded episodic Modern Hopfield ring buffer.
    pub fn store_episode(&mut self, context_vec: Vec<f32>) {
        if context_vec.len() != self.dim {
            return;
        }
        let normalized = l2_normalize(&context_vec);
        if self.episodes.len() >= self.max_episodes {
            self.episodes.pop_front();
        }
        self.episodes.push_back(normalized);
    }

    /// Modern Hopfield retrieval over stored episodic context vectors:
    /// $\text{softmax}(\beta \langle q, E^T \rangle) E$.
    pub fn hopfield_retrieve(&self, query: &[f32], beta: f32) -> Vec<f32> {
        if self.episodes.is_empty() || query.len() != self.dim {
            return vec![0.0; self.dim];
        }
        let q = l2_normalize(query);
        let mut logits = Vec::with_capacity(self.episodes.len());
        let mut max_logit = f32::NEG_INFINITY;
        for ep in &self.episodes {
            let dot: f32 = q.iter().zip(ep.iter()).map(|(&a, &b)| a * b).sum();
            let logit = beta * dot;
            if logit > max_logit {
                max_logit = logit;
            }
            logits.push(logit);
        }

        let mut weights = Vec::with_capacity(logits.len());
        let mut sum_w = 0.0f32;
        for l in logits {
            let w = (l - max_logit).exp();
            sum_w += w;
            weights.push(w);
        }
        if sum_w <= 1e-8 || !sum_w.is_finite() {
            return vec![0.0; self.dim];
        }

        let mut out = vec![0.0f32; self.dim];
        for (ep, w) in self.episodes.iter().zip(weights.iter()) {
            let p = *w / sum_w;
            for (dst, &src) in out.iter_mut().zip(ep.iter()) {
                *dst += p * src;
            }
        }
        l2_normalize(&out)
    }

    /// Combines Hebbian spreading activation, conceptual embedding similarity, and
    /// Modern Hopfield episodic retrieval to return `(blended_memory_vec, top_recalled_concepts)`.
    pub fn recall(
        &self,
        query: &[f32],
        active: &[(ConceptId, f32)],
        preferred_lang: &LanguageTag,
        top_k: usize,
    ) -> (Vec<f32>, Vec<(ConceptId, String, f32)>) {
        let mut scores: HashMap<ConceptId, f32> = HashMap::new();

        // 1. Hebbian spreading activation from currently active concepts.
        for &(cid, act) in active {
            if let Some(neighbors) = self.synapses.get(&cid) {
                for (&neighbor_id, &w) in neighbors {
                    *scores.entry(neighbor_id).or_insert(0.0) += act * w * 1.4;
                }
            }
        }

        // 2. Semantic embedding cosine similarity against workspace query.
        if query.len() == self.dim && noema_core::l2_norm(query) > 1e-4 {
            for (&cid, emb) in &self.concept_embeddings {
                let sim = cosine_similarity(query, emb).max(0.0);
                if sim > 0.15 {
                    *scores.entry(cid).or_insert(0.0) += sim * 0.65;
                }
            }
        }

        // Exclude concepts explicitly present in the active direct input set so recalls highlight
        // genuinely associated concepts brought into consciousness.
        for &(cid, _) in active {
            scores.remove(&cid);
        }

        let mut ranked: Vec<(ConceptId, f32)> = scores
            .into_iter()
            .filter(|(_, s)| *s > 0.05 && s.is_finite())
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_k);

        let recalled_labels: Vec<(ConceptId, String, f32)> = ranked
            .iter()
            .map(|&(cid, s)| (cid, self.label_for(cid, preferred_lang), s))
            .collect();

        // 3. Blend recalled concept embeddings with Hopfield episodic trace.
        let mut weighted_vecs: Vec<(&[f32], f32)> = Vec::new();
        for &(cid, score) in &ranked {
            if let Some(emb) = self.concept_embeddings.get(&cid) {
                weighted_vecs.push((emb.as_slice(), score));
            }
        }
        let hopfield = self.hopfield_retrieve(query, 4.0);
        weighted_vecs.push((hopfield.as_slice(), 0.45));

        let blended = blend_unit_vecs(&weighted_vecs, self.dim);
        (blended, recalled_labels)
    }

    /// Finds visually grounded concepts matching `visual_embedding` above `min_similarity`.
    pub fn match_visual_prototype(
        &self,
        visual_embedding: &[f32],
        min_similarity: f32,
    ) -> Vec<(ConceptId, f32)> {
        if visual_embedding.len() != self.dim {
            return Vec::new();
        }
        let mut matches: Vec<(ConceptId, f32)> = self
            .visual_prototypes
            .iter()
            .filter_map(|(&cid, proto)| {
                let sim = cosine_similarity(visual_embedding, proto);
                (sim >= min_similarity).then_some((cid, sim))
            })
            .collect();
        matches.sort_by(|a, b| b.1.total_cmp(&a.1));
        matches
    }

    /// Induces a new concept dynamically (e.g. a novel location inferred from syntax without labeled samples).
    pub fn induce_concept(
        &mut self,
        surface: &str,
        lang: LanguageTag,
        pos: PartOfSpeech,
        category: SemanticCategory,
        context_hint: &[f32],
        active_neighbors: &[(ConceptId, f32)],
        epoch: u64,
    ) -> Result<ConceptId, MemoryError> {
        let normalized = normalize_token(surface);
        if let Some(existing) = self.lexicon.get(&(lang.clone(), normalized.clone())) {
            if let Some(&(cid, _)) = existing.first() {
                return Ok(cid);
            }
        }

        let surface_basis =
            deterministic_unit_vec(stable_hash(normalized.as_bytes()), self.dim);
        let cat_anchor = match category {
            SemanticCategory::Location => self.location_anchor.clone(),
            _ => deterministic_unit_vec(stable_hash(format!("{category:?}").as_bytes()), self.dim),
        };

        let mut parts: Vec<(&[f32], f32)> = vec![(&cat_anchor, 0.55), (&surface_basis, 0.35)];
        if context_hint.len() == self.dim {
            parts.push((context_hint, 0.25));
        }
        let emb = blend_unit_vecs(&parts, self.dim);

        let id = self.insert_concept(
            category,
            pos,
            Some(format!("Induced {:?} concept for '{}'", category, normalized)),
            emb,
            None,
            epoch,
        )?;
        self.bind_lexeme_hebbian(&normalized, lang, id, 0.85);

        // Link newly induced concept to active context concepts (and canonical location prototype).
        for &(neighbor, act) in active_neighbors {
            self.add_synapse(id, neighbor, (0.45 * act).clamp(0.25, 0.80));
        }
        if category == SemanticCategory::Location {
            if let Some(hits) = self.lookup_lexeme(&LanguageTag::en(), "place") {
                if let Some(&(place_id, _)) = hits.first() {
                    self.add_synapse(id, place_id, 0.70);
                }
            }
        }

        Ok(id)
    }
}

/// Seeds a compact English dictionary with parts of speech, definitions, semantic clusters,
/// Hebbian associations, and grounded visual prototypes.
pub fn seed_english_lexicon(dim: usize) -> AssociativeMemory {
    let mut mem = AssociativeMemory::new(dim);

    let coastal_cluster = deterministic_unit_vec(stable_hash(b"cluster:coastal"), dim);
    let forest_cluster = deterministic_unit_vec(stable_hash(b"cluster:forest"), dim);
    let indoor_cluster = deterministic_unit_vec(stable_hash(b"cluster:indoor"), dim);
    let motion_cluster = deterministic_unit_vec(stable_hash(b"cluster:motion"), dim);
    let loc_anchor = mem.location_prototype().to_vec();

    struct SeedEntry {
        word: &'static str,
        pos: PartOfSpeech,
        cat: SemanticCategory,
        def: &'static str,
        cluster: Option<&'static str>,
        has_visual: bool,
    }

    let entries = [
        // Determiners & Pronouns
        SeedEntry { word: "the", pos: PartOfSpeech::Determiner, cat: SemanticCategory::Abstract, def: "definite article", cluster: None, has_visual: false },
        SeedEntry { word: "a", pos: PartOfSpeech::Determiner, cat: SemanticCategory::Abstract, def: "indefinite article", cluster: None, has_visual: false },
        SeedEntry { word: "an", pos: PartOfSpeech::Determiner, cat: SemanticCategory::Abstract, def: "indefinite article before vowel", cluster: None, has_visual: false },
        SeedEntry { word: "she", pos: PartOfSpeech::Pronoun, cat: SemanticCategory::LivingBeing, def: "third-person singular feminine pronoun", cluster: None, has_visual: false },
        SeedEntry { word: "he", pos: PartOfSpeech::Pronoun, cat: SemanticCategory::LivingBeing, def: "third-person singular masculine pronoun", cluster: None, has_visual: false },
        SeedEntry { word: "they", pos: PartOfSpeech::Pronoun, cat: SemanticCategory::LivingBeing, def: "third-person plural pronoun", cluster: None, has_visual: false },
        // Conjunctions & Spatial Prepositions
        SeedEntry { word: "and", pos: PartOfSpeech::Conjunction, cat: SemanticCategory::Abstract, def: "logical connective joining phrases", cluster: None, has_visual: false },
        SeedEntry { word: "with", pos: PartOfSpeech::Preposition, cat: SemanticCategory::Abstract, def: "accompanied by or using", cluster: None, has_visual: false },
        SeedEntry { word: "to", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "expressing motion in the direction of a location", cluster: Some("motion"), has_visual: false },
        SeedEntry { word: "toward", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "in the direction of a destination", cluster: Some("motion"), has_visual: false },
        SeedEntry { word: "towards", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "in the direction of a destination", cluster: Some("motion"), has_visual: false },
        SeedEntry { word: "into", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "expressing movement inside an enclosed place", cluster: Some("motion"), has_visual: false },
        SeedEntry { word: "in", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "situated within a space or location", cluster: None, has_visual: false },
        SeedEntry { word: "near", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "at a short distance from", cluster: None, has_visual: false },
        SeedEntry { word: "at", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "expressing location or arrival point", cluster: None, has_visual: false },
        SeedEntry { word: "from", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "indicating point of origin", cluster: Some("motion"), has_visual: false },
        // Motion & General Verbs
        SeedEntry { word: "walked", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "moved on foot at a regular pace", cluster: Some("motion"), has_visual: false },
        SeedEntry { word: "walk", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "move on foot", cluster: Some("motion"), has_visual: false },
        SeedEntry { word: "traveled", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "made a journey from one place to another", cluster: Some("motion"), has_visual: false },
        SeedEntry { word: "went", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "moved or traveled to another place", cluster: Some("motion"), has_visual: false },
        SeedEntry { word: "arrived", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "reached a destination", cluster: Some("motion"), has_visual: false },
        SeedEntry { word: "entered", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "came or went into a place", cluster: Some("motion"), has_visual: false },
        SeedEntry { word: "saw", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "perceived with the eyes", cluster: None, has_visual: false },
        SeedEntry { word: "opened", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "moved to allow access inside", cluster: None, has_visual: false },
        SeedEntry { word: "is", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "copula expressing identity or state", cluster: None, has_visual: false },
        // Agents
        SeedEntry { word: "traveler", pos: PartOfSpeech::Noun, cat: SemanticCategory::LivingBeing, def: "a person who journeys across places", cluster: Some("motion"), has_visual: true },
        SeedEntry { word: "person", pos: PartOfSpeech::Noun, cat: SemanticCategory::LivingBeing, def: "a human individual", cluster: None, has_visual: true },
        SeedEntry { word: "maria", pos: PartOfSpeech::ProperNoun, cat: SemanticCategory::LivingBeing, def: "a named person", cluster: None, has_visual: false },
        // Coastal Cluster
        SeedEntry { word: "beach", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "pebbly or sandy shore beside the ocean", cluster: Some("coastal"), has_visual: true },
        SeedEntry { word: "ocean", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "vast body of salt water covering the earth", cluster: Some("coastal"), has_visual: true },
        SeedEntry { word: "sand", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "loose granular material on beaches", cluster: Some("coastal"), has_visual: true },
        SeedEntry { word: "water", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "clear liquid essential to life", cluster: Some("coastal"), has_visual: true },
        SeedEntry { word: "sun", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "star providing light and warmth to earth", cluster: Some("coastal"), has_visual: true },
        SeedEntry { word: "wave", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "moving ridge on the surface of water", cluster: Some("coastal"), has_visual: true },
        SeedEntry { word: "warm", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "having comfortable heat", cluster: Some("coastal"), has_visual: false },
        // Forest Cluster
        SeedEntry { word: "forest", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "large area covered chiefly with trees", cluster: Some("forest"), has_visual: true },
        SeedEntry { word: "tree", pos: PartOfSpeech::Noun, cat: SemanticCategory::LivingBeing, def: "woody perennial plant with trunk and branches", cluster: Some("forest"), has_visual: true },
        SeedEntry { word: "river", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "large natural stream of water", cluster: Some("forest"), has_visual: true },
        // Indoor / Urban Locations
        SeedEntry { word: "kitchen", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "room equipped for preparing and cooking food", cluster: Some("indoor"), has_visual: true },
        SeedEntry { word: "fridge", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "refrigerated cabinet for preserving food", cluster: Some("indoor"), has_visual: true },
        SeedEntry { word: "hospital", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "institution providing medical treatment", cluster: Some("indoor"), has_visual: true },
        SeedEntry { word: "city", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "large densely populated urban settlement", cluster: Some("indoor"), has_visual: true },
        SeedEntry { word: "place", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "a particular position or region in space", cluster: None, has_visual: false },
    ];

    let mut word_ids: HashMap<&'static str, ConceptId> = HashMap::new();

    for entry in entries {
        let word_basis = deterministic_unit_vec(stable_hash(entry.word.as_bytes()), dim);
        let mut parts: Vec<(&[f32], f32)> = vec![(&word_basis, 0.55)];
        if entry.cat == SemanticCategory::Location {
            parts.push((&loc_anchor, 0.30));
        }
        match entry.cluster {
            Some("coastal") => parts.push((&coastal_cluster, 0.45)),
            Some("forest") => parts.push((&forest_cluster, 0.45)),
            Some("indoor") => parts.push((&indoor_cluster, 0.45)),
            Some("motion") => parts.push((&motion_cluster, 0.35)),
            _ => {}
        }
        let emb = blend_unit_vecs(&parts, dim);

        let visual_proto = if entry.has_visual {
            let vis_noise = deterministic_unit_vec(
                stable_hash(format!("visual:{}", entry.word).as_bytes()),
                dim,
            );
            Some(blend_unit_vecs(&[(&emb, 0.92), (&vis_noise, 0.12)], dim))
        } else {
            None
        };

        if let Ok(cid) = mem.insert_concept(
            entry.cat,
            entry.pos,
            Some(entry.def.to_string()),
            emb,
            visual_proto,
            0,
        ) {
            mem.bind_lexeme_hebbian(entry.word, LanguageTag::en(), cid, 0.95);
            word_ids.insert(entry.word, cid);
        }
    }

    let link_pairs = [
        ("beach", "ocean", 0.92),
        ("beach", "sand", 0.90),
        ("beach", "water", 0.82),
        ("beach", "sun", 0.76),
        ("beach", "warm", 0.72),
        ("beach", "wave", 0.80),
        ("ocean", "water", 0.90),
        ("ocean", "wave", 0.88),
        ("forest", "tree", 0.92),
        ("forest", "river", 0.75),
        ("river", "water", 0.84),
        ("kitchen", "fridge", 0.88),
        ("traveler", "walked", 0.75),
        ("traveler", "traveled", 0.85),
    ];
    for (a, b, w) in link_pairs {
        if let (Some(&ca), Some(&cb)) = (word_ids.get(a), word_ids.get(b)) {
            mem.add_synapse(ca, cb, w);
        }
    }

    mem
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn associative_priming_recalls_related_concepts() {
        let mem = seed_english_lexicon(64);
        let en = LanguageTag::en();
        let beach_id = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        let beach_emb = mem.concept_embedding(beach_id).unwrap();

        let (_, recalls) = mem.recall(beach_emb, &[(beach_id, 1.0)], &en, 5);
        let recalled_labels: Vec<&str> = recalls.iter().map(|(_, l, _)| l.as_str()).collect();
        assert!(
            recalled_labels.contains(&"ocean") && recalled_labels.contains(&"sand"),
            "expected 'ocean' and 'sand' in recalls for 'beach', got {:?}",
            recalled_labels
        );
    }

    #[test]
    fn resolve_lexeme_handles_exceptions_and_inflections() {
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();
        let goose_id = mem
            .insert_concept_with_synset(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("web-footed swimming bird".to_string()),
                Some("n:01855672".to_string()),
                deterministic_unit_vec(1, 16),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("goose", en.clone(), goose_id, 0.9);
        mem.register_inflection(en.clone(), "geese", "goose");

        let walk_id = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::MotionVerb,
                Some("use one's feet to advance".to_string()),
                deterministic_unit_vec(2, 16),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("walk", en.clone(), walk_id, 0.9);

        assert_eq!(mem.resolve_lexeme(&en, "geese")[0].0, goose_id);
        assert_eq!(mem.resolve_lexeme(&en, "walked")[0].0, walk_id);
        assert_eq!(mem.resolve_lexeme(&en, "walking")[0].0, walk_id);
    }
}
