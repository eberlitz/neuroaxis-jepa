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
    cosine_similarity, deterministic_unit_vec, english_lemma_candidates_with_pos, l2_normalize,
    normalize_token, stable_hash,
};
use thiserror::Error;

/// Errors returned by [`AssociativeMemory`] operations.
#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("embedding dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
}

/// Episodic snapshot retained in the Modern Hopfield ring buffer for recall and sleep replay.
#[derive(Debug, Clone)]
pub struct EpisodicTrace {
    pub context_vec: Vec<f32>,
    pub active_concepts: Vec<(ConceptId, f32)>,
    pub prediction_surprise: f32,
    pub origin_epoch: u64,
    pub replay_count: u32,
    pub consolidated: bool,
}

/// Configuration for homeostatic synaptic scaling and structural pruning.
#[derive(Debug, Clone)]
pub struct HomeostasisConfig {
    pub max_degree_per_concept: usize,
    pub target_weight_budget: f32,
    pub prune_threshold: f32,
    pub global_decay: f32,
}

impl Default for HomeostasisConfig {
    fn default() -> Self {
        Self {
            max_degree_per_concept: 48,
            target_weight_budget: 12.0,
            prune_threshold: 0.08,
            global_decay: 0.02,
        }
    }
}

/// Summary telemetry emitted after homeostatic scaling and pruning.
#[derive(Debug, Clone, Default)]
pub struct HomeostasisReport {
    pub concepts_scaled: usize,
    pub synapses_pruned: usize,
    pub total_synapses_before: usize,
    pub total_synapses_after: usize,
    pub mean_degree: f32,
    pub max_degree: usize,
}

/// Configuration for offline sleep replay and consolidation during `Idle` streaks.
#[derive(Debug, Clone)]
pub struct SleepConfig {
    pub idle_trigger_streak: u64,
    pub sleep_interval_ticks: u64,
    pub max_replay_episodes: usize,
    pub replay_hebbian_lr: f32,
    pub bridge_weight: f32,
    pub homeostasis: HomeostasisConfig,
}

impl Default for SleepConfig {
    fn default() -> Self {
        Self {
            idle_trigger_streak: 12,
            sleep_interval_ticks: 25,
            max_replay_episodes: 8,
            replay_hebbian_lr: 0.12,
            bridge_weight: 0.35,
            homeostasis: HomeostasisConfig::default(),
        }
    }
}

/// Summary telemetry emitted after one offline sleep consolidation cycle.
#[derive(Debug, Clone, Default)]
pub struct SleepConsolidationReport {
    pub replayed_episodes: usize,
    pub synapses_strengthened: usize,
    pub homeostasis: HomeostasisReport,
}

/// Dual-tier associative memory combining compact flat embeddings, Hebbian concept
/// graphs, and a Modern Hopfield episodic buffer.
#[derive(Debug, Clone)]
pub struct AssociativeMemory {
    dim: usize,
    next_id: u32,
    concepts: HashMap<ConceptId, ConceptNode>,
    embedding_data: Vec<f32>,
    concept_order: Vec<ConceptId>,
    concept_to_row: HashMap<ConceptId, usize>,
    visual_prototypes: HashMap<ConceptId, Vec<f32>>,
    lexicon: HashMap<(LanguageTag, String), Vec<(ConceptId, f32)>>,
    reverse_lexicon: HashMap<(ConceptId, LanguageTag), Vec<(String, f32)>>,
    exceptions: HashMap<(LanguageTag, String), String>,
    synapses: Vec<Vec<(ConceptId, f32)>>,
    episodes: VecDeque<EpisodicTrace>,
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
            embedding_data: Vec::new(),
            concept_order: Vec::new(),
            concept_to_row: HashMap::new(),
            visual_prototypes: HashMap::new(),
            lexicon: HashMap::new(),
            reverse_lexicon: HashMap::new(),
            exceptions: HashMap::new(),
            synapses: Vec::new(),
            episodes: VecDeque::new(),
            max_episodes: 1024,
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

    /// Read-only access to the Modern Hopfield episodic ring buffer.
    pub fn episodes(&self) -> &VecDeque<EpisodicTrace> {
        &self.episodes
    }

    /// Adjusts the bounded episodic ring-buffer capacity.
    pub fn set_max_episodes(&mut self, max_episodes: usize) {
        self.max_episodes = max_episodes.max(1);
        while self.episodes.len() > self.max_episodes {
            self.episodes.pop_front();
        }
    }

    /// Returns the dense slice of L2-normalized embeddings for rows `[start_row..end_row]`.
    pub fn embedding_slice_range(&self, start_row: usize, end_row: usize) -> &[f32] {
        let n = self.concept_order.len();
        let s_row = start_row.min(n);
        let e_row = end_row.min(n).max(s_row);
        let Some(s) = s_row.checked_mul(self.dim) else {
            return &[];
        };
        let Some(e) = e_row.checked_mul(self.dim) else {
            return &[];
        };
        self.embedding_data.get(s..e).unwrap_or(&[])
    }

    /// Maps a dense matrix row `0..N` back to its [`ConceptId`].
    pub fn concept_id_at_row(&self, row: usize) -> Option<ConceptId> {
        self.concept_order.get(row).copied()
    }

    /// Dense ordered slice of registered concept IDs matching `embedding_data` rows.
    pub fn concept_order(&self) -> &[ConceptId] {
        &self.concept_order
    }

    /// Total number of undirected associative synapses across memory.
    pub fn total_synapse_count(&self) -> usize {
        self.synapses.iter().map(Vec::len).sum::<usize>() / 2
    }

    /// Average outgoing synaptic degree across all stored concepts.
    pub fn mean_synapse_degree(&self) -> f32 {
        if self.concept_order.is_empty() {
            return 0.0;
        }
        let sum: usize = self.synapses.iter().map(Vec::len).sum();
        sum as f32 / (self.concept_order.len() as f32)
    }

    /// Maximum outgoing synaptic degree of any concept in memory.
    pub fn max_synapse_degree(&self) -> usize {
        self.synapses.iter().map(Vec::len).max().unwrap_or(0)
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

        let row = self.concept_order.len();
        self.concepts.insert(id, node);
        self.concept_to_row.insert(id, row);
        self.concept_order.push(id);
        self.embedding_data.extend_from_slice(&l2_normalize(&embedding));
        self.synapses.push(Vec::new());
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

    fn pos_match_bonus(&self, cid: ConceptId, hint: PartOfSpeech) -> f32 {
        let actual = self
            .concepts
            .get(&cid)
            .map(|c| c.canonical_pos)
            .unwrap_or(PartOfSpeech::Unknown);
        match hint {
            PartOfSpeech::MotionVerb => match actual {
                PartOfSpeech::MotionVerb => 0.35,
                PartOfSpeech::Verb => 0.20,
                _ => 0.0,
            },
            PartOfSpeech::Verb => match actual {
                PartOfSpeech::MotionVerb => 0.30,
                PartOfSpeech::Verb => 0.25,
                _ => 0.0,
            },
            PartOfSpeech::Noun => match actual {
                PartOfSpeech::Noun | PartOfSpeech::ProperNoun => 0.20,
                _ => 0.0,
            },
            other if other != PartOfSpeech::Unknown && actual == other => 0.25,
            _ => 0.0,
        }
    }

    fn rank_hits_by_pos(
        &self,
        hits: &[(ConceptId, f32)],
        pos_hint: Option<PartOfSpeech>,
    ) -> Vec<(ConceptId, f32)> {
        let Some(hint) = pos_hint else {
            return hits.to_vec();
        };
        let mut ranked = hits.to_vec();
        ranked.sort_by(|&(cid_a, conf_a), &(cid_b, conf_b)| {
            let score_a = conf_a + self.pos_match_bonus(cid_a, hint);
            let score_b = conf_b + self.pos_match_bonus(cid_b, hint);
            score_b
                .total_cmp(&score_a)
                .then_with(|| conf_b.total_cmp(&conf_a))
                .then_with(|| cid_a.cmp(&cid_b))
        });
        ranked
    }

    /// Resolves a surface token to candidate `(ConceptId, confidence)` pairs, checking exact
    /// lexical entries first, then registered irregular exceptions, then English lemma candidates.
    pub fn resolve_lexeme(&self, lang: &LanguageTag, surface: &str) -> Vec<(ConceptId, f32)> {
        self.resolve_lexeme_with_hint(lang, surface, None)
    }

    /// Resolves a surface token with an optional syntactic POS preference so ambiguous inflected
    /// forms (e.g., `"walked"` -> motion verb `"walk"` rather than noun `"base_on_balls"`) pick
    /// the matching grammatical sense.
    pub fn resolve_lexeme_with_hint(
        &self,
        lang: &LanguageTag,
        surface: &str,
        pos_hint: Option<PartOfSpeech>,
    ) -> Vec<(ConceptId, f32)> {
        let norm = normalize_token(surface);
        if norm.is_empty() {
            return Vec::new();
        }
        if let Some(hits) = self.lexicon.get(&(lang.clone(), norm.clone())) {
            return self.rank_hits_by_pos(hits, pos_hint);
        }
        if let Some(base) = self.exceptions.get(&(lang.clone(), norm.clone())) {
            if let Some(hits) = self.lexicon.get(&(lang.clone(), base.clone())) {
                return self.rank_hits_by_pos(hits, pos_hint);
            }
        }
        if lang.as_str() == "en" {
            for (candidate, morph_hint) in english_lemma_candidates_with_pos(&norm) {
                if let Some(hits) = self.lexicon.get(&(lang.clone(), candidate)) {
                    let effective_hint = morph_hint.or(pos_hint);
                    return self.rank_hits_by_pos(hits, effective_hint);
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
        let &row = self.concept_to_row.get(&id)?;
        let start = row.checked_mul(self.dim)?;
        let end = start.checked_add(self.dim)?;
        self.embedding_data.get(start..end)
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

    fn upsert_directed_synapse(&mut self, row: usize, target: ConceptId, weight: f32) {
        if let Some(adj) = self.synapses.get_mut(row) {
            if let Some(existing) = adj.iter_mut().find(|(cid, _)| *cid == target) {
                existing.1 = weight;
            } else {
                adj.push((target, weight));
            }
        }
    }

    /// Adds or reinforces a symmetric associative synapse between two concepts.
    pub fn add_synapse(&mut self, a: ConceptId, b: ConceptId, weight: f32) {
        if a == b {
            return;
        }
        let (Some(&row_a), Some(&row_b)) = (self.concept_to_row.get(&a), self.concept_to_row.get(&b))
        else {
            return;
        };
        let clamped = weight.clamp(0.0, 1.0);
        self.upsert_directed_synapse(row_a, b, clamped);
        self.upsert_directed_synapse(row_b, a, clamped);
    }

    /// Returns the synaptic weight between `a` and `b`.
    pub fn synapse_weight(&self, a: ConceptId, b: ConceptId) -> f32 {
        let Some(&row_a) = self.concept_to_row.get(&a) else {
            return 0.0;
        };
        self.synapses
            .get(row_a)
            .and_then(|adj| adj.iter().find(|(cid, _)| *cid == b).map(|(_, w)| *w))
            .unwrap_or(0.0)
    }

    fn strengthen_hebbian_counting(
        &mut self,
        activations: &[(ConceptId, f32)],
        lr: f32,
        decay: f32,
    ) -> usize {
        let mut strengthened = 0usize;
        for (i, &(ci, ai)) in activations.iter().enumerate() {
            if ai <= 0.0 {
                continue;
            }
            for &(cj, aj) in activations.iter().skip(i + 1) {
                if ci == cj || aj <= 0.0 {
                    continue;
                }
                if !self.concepts.contains_key(&ci) || !self.concepts.contains_key(&cj) {
                    continue;
                }
                let prev = self.synapse_weight(ci, cj);
                let updated = ((1.0 - decay) * prev + lr * ai * aj).clamp(0.0, 1.0);
                self.add_synapse(ci, cj, updated);
                if updated > prev + 1e-6 {
                    strengthened += 1;
                }
            }
        }
        strengthened
    }

    /// Bounded online Hebbian update over co-active concepts in the current epoch.
    pub fn strengthen_hebbian(&mut self, activations: &[(ConceptId, f32)], lr: f32, decay: f32) {
        let _ = self.strengthen_hebbian_counting(activations, lr, decay);
    }

    /// Stores a context vector snapshot in the bounded episodic Modern Hopfield ring buffer.
    pub fn store_episode(&mut self, context_vec: Vec<f32>) {
        self.store_episodic_trace(context_vec, Vec::new(), 0.0, 0);
    }

    /// Stores a full episodic trace (context vector, co-active concepts, surprise, and epoch)
    /// for both Modern Hopfield retrieval and offline sleep replay.
    pub fn store_episodic_trace(
        &mut self,
        context_vec: Vec<f32>,
        active_concepts: Vec<(ConceptId, f32)>,
        prediction_surprise: f32,
        epoch: u64,
    ) {
        if context_vec.len() != self.dim || self.max_episodes == 0 {
            return;
        }
        let normalized = l2_normalize(&context_vec);
        while self.episodes.len() >= self.max_episodes {
            self.episodes.pop_front();
        }
        let clean_surprise = if prediction_surprise.is_finite() {
            prediction_surprise.max(0.0)
        } else {
            0.0
        };
        self.episodes.push_back(EpisodicTrace {
            context_vec: normalized,
            active_concepts,
            prediction_surprise: clean_surprise,
            origin_epoch: epoch,
            replay_count: 0,
            consolidated: false,
        });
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
            let dot: f32 = q
                .iter()
                .zip(ep.context_vec.iter())
                .map(|(&a, &b)| a * b)
                .sum();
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
            for (dst, &src) in out.iter_mut().zip(ep.context_vec.iter()) {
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
        let mut semantic_hits = Vec::new();
        if query.len() == self.dim && noema_core::l2_norm(query) > 1e-4 && self.dim > 0 {
            for (row, emb) in self.embedding_data.chunks_exact(self.dim).enumerate() {
                let sim = cosine_similarity(query, emb).max(0.0);
                if sim > 0.15 {
                    if let Some(&cid) = self.concept_order.get(row) {
                        semantic_hits.push((cid, sim));
                    }
                }
            }
        }
        self.recall_with_candidates(query, active, preferred_lang, top_k, &semantic_hits, None)
    }

    /// Same recall combination as [`Self::recall`], accepting GPU-accelerated semantic cosine
    /// candidates and an optional GPU-computed Modern Hopfield trace.
    pub fn recall_with_candidates(
        &self,
        query: &[f32],
        active: &[(ConceptId, f32)],
        preferred_lang: &LanguageTag,
        top_k: usize,
        semantic_hits: &[(ConceptId, f32)],
        precomputed_hopfield: Option<&[f32]>,
    ) -> (Vec<f32>, Vec<(ConceptId, String, f32)>) {
        let mut scores: HashMap<ConceptId, f32> = HashMap::new();

        // 1. Hebbian spreading activation from currently active concepts.
        for &(cid, act) in active {
            if let Some(&row) = self.concept_to_row.get(&cid) {
                if let Some(neighbors) = self.synapses.get(row) {
                    for &(neighbor_id, w) in neighbors {
                        *scores.entry(neighbor_id).or_insert(0.0) += act * w * 1.4;
                    }
                }
            }
        }

        // 2. Semantic embedding cosine candidates from workspace query.
        for &(cid, sim) in semantic_hits {
            if sim > 0.15 && sim.is_finite() {
                *scores.entry(cid).or_insert(0.0) += sim * 0.65;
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
            if let Some(emb) = self.concept_embedding(cid) {
                weighted_vecs.push((emb, score));
            }
        }
        let fallback_hopfield;
        let hopfield_slice = match precomputed_hopfield {
            Some(vec) if vec.len() == self.dim => vec,
            _ => {
                fallback_hopfield = self.hopfield_retrieve(query, 4.0);
                fallback_hopfield.as_slice()
            }
        };
        weighted_vecs.push((hopfield_slice, 0.45));

        let blended = blend_unit_vecs(&weighted_vecs, self.dim);
        (blended, recalled_labels)
    }

    /// Applies multiplicative homeostatic synaptic scaling, weak-link pruning, degree capping,
    /// and strict symmetry enforcement across the associative graph.
    pub fn apply_homeostasis(
        &mut self,
        cfg: &HomeostasisConfig,
        apply_global_decay: bool,
    ) -> HomeostasisReport {
        let total_synapses_before = self.total_synapse_count();
        let mut concepts_scaled = 0usize;
        let decay_factor = if apply_global_decay && cfg.global_decay > 0.0 {
            (1.0 - cfg.global_decay).clamp(0.0, 1.0)
        } else {
            1.0
        };

        for adj in &mut self.synapses {
            if (decay_factor - 1.0).abs() > f32::EPSILON {
                for (_, w) in adj.iter_mut() {
                    *w *= decay_factor;
                }
            }

            let weight_sum: f32 = adj.iter().map(|(_, w)| (*w).max(0.0)).sum();
            if cfg.target_weight_budget > 0.0 && weight_sum > cfg.target_weight_budget {
                let scale = cfg.target_weight_budget / weight_sum;
                for (_, w) in adj.iter_mut() {
                    *w *= scale;
                }
                concepts_scaled += 1;
            }

            adj.retain(|(_, w)| w.is_finite() && *w >= cfg.prune_threshold);
            for (_, w) in adj.iter_mut() {
                *w = w.clamp(0.0, 1.0);
            }
            adj.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            adj.truncate(cfg.max_degree_per_concept);
        }

        // Enforce strict symmetry: keep (u, v) only when both u and v retained the link,
        // averaging directional weights so degree bounds remain intact on both endpoints.
        let n = self.concept_order.len();
        let mut symmetric: Vec<Vec<(ConceptId, f32)>> = vec![Vec::new(); n];
        for (row_u, &cid_u) in self.concept_order.iter().enumerate() {
            let Some(adj_u) = self.synapses.get(row_u) else {
                continue;
            };
            for &(cid_v, w_uv) in adj_u {
                let Some(&row_v) = self.concept_to_row.get(&cid_v) else {
                    continue;
                };
                if row_v <= row_u {
                    continue;
                }
                let Some(adj_v) = self.synapses.get(row_v) else {
                    continue;
                };
                if let Some(&(_, w_vu)) = adj_v.iter().find(|&&(c, _)| c == cid_u) {
                    let avg = (0.5 * (w_uv + w_vu)).clamp(0.0, 1.0);
                    if avg >= cfg.prune_threshold {
                        if let Some(su) = symmetric.get_mut(row_u) {
                            su.push((cid_v, avg));
                        }
                        if let Some(sv) = symmetric.get_mut(row_v) {
                            sv.push((cid_u, avg));
                        }
                    }
                }
            }
        }
        self.synapses = symmetric;

        let total_synapses_after = self.total_synapse_count();
        HomeostasisReport {
            concepts_scaled,
            synapses_pruned: total_synapses_before.saturating_sub(total_synapses_after),
            total_synapses_before,
            total_synapses_after,
            mean_degree: self.mean_synapse_degree(),
            max_degree: self.max_synapse_degree(),
        }
    }

    /// Selects the highest-priority episodic traces for offline sleep consolidation, weighting
    /// high prediction surprise while down-ranking repeatedly replayed traces.
    pub fn select_sleep_replay_indices(&self, max_episodes: usize) -> Vec<usize> {
        if max_episodes == 0 {
            return Vec::new();
        }
        let mut candidates: Vec<(usize, f32, u64)> = self
            .episodes
            .iter()
            .enumerate()
            .filter_map(|(idx, ep)| {
                if ep.active_concepts.is_empty()
                    || (ep.replay_count >= 3 && ep.prediction_surprise < 0.15)
                {
                    return None;
                }
                let priority = (ep.prediction_surprise + 0.10) / (1.0 + ep.replay_count as f32);
                Some((idx, priority, ep.origin_epoch))
            })
            .collect();

        candidates.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| b.0.cmp(&a.0))
        });
        candidates.truncate(max_episodes);
        candidates.into_iter().map(|(idx, _, _)| idx).collect()
    }

    /// Performs one offline sleep consolidation cycle: applies global downscaling first, replays
    /// high-surprise episodes to strengthen Hebbian clusters and semantic bridges, and finishes
    /// with structural homeostasis + pruning.
    pub fn consolidate_sleep(
        &mut self,
        cfg: &SleepConfig,
        episode_semantic_bridges: &[(usize, Vec<(ConceptId, f32)>)],
    ) -> SleepConsolidationReport {
        if cfg.homeostasis.global_decay > 0.0 {
            let decay_factor = (1.0 - cfg.homeostasis.global_decay).clamp(0.0, 1.0);
            for adj in &mut self.synapses {
                for (_, w) in adj.iter_mut() {
                    *w *= decay_factor;
                }
            }
        }

        let mut replayed_episodes = 0usize;
        let mut synapses_strengthened = 0usize;

        for (ep_idx, bridges) in episode_semantic_bridges {
            let Some((active, surprise)) = self
                .episodes
                .get(*ep_idx)
                .map(|ep| (ep.active_concepts.clone(), ep.prediction_surprise))
            else {
                continue;
            };
            replayed_episodes += 1;

            if active.len() >= 2 {
                let lr = cfg.replay_hebbian_lr * (1.0 + surprise.min(1.5));
                synapses_strengthened += self.strengthen_hebbian_counting(&active, lr, 0.0);
            }

            if let Some(&(top_cid, _)) = active.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                for &(bridge_cid, sim) in bridges {
                    if bridge_cid == top_cid
                        || sim <= 0.35
                        || !sim.is_finite()
                        || active.iter().any(|&(c, _)| c == bridge_cid)
                    {
                        continue;
                    }
                    let prev = self.synapse_weight(top_cid, bridge_cid);
                    let updated = prev.max((cfg.bridge_weight * sim).clamp(0.0, 1.0));
                    if updated > prev + 1e-6 {
                        self.add_synapse(top_cid, bridge_cid, updated);
                        synapses_strengthened += 1;
                    }
                }
            }

            if let Some(ep) = self.episodes.get_mut(*ep_idx) {
                ep.replay_count = ep.replay_count.saturating_add(1);
                ep.consolidated = true;
            }
        }

        let homeostasis = self.apply_homeostasis(&cfg.homeostasis, false);
        SleepConsolidationReport {
            replayed_episodes,
            synapses_strengthened,
            homeostasis,
        }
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
    #[allow(clippy::too_many_arguments)]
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

    #[test]
    fn resolve_lexeme_with_hint_prefers_verb_sense_for_walked() {
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();

        // Register a higher-confidence noun sense ("base_on_balls" / "walk") first, then motion verb.
        let noun_walk = mem
            .insert_concept_with_synset(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("baseball base on balls".to_string()),
                Some("n:00000001".to_string()),
                deterministic_unit_vec(10, 16),
                None,
                0,
            )
            .unwrap();
        let verb_walk = mem
            .insert_concept_with_synset(
                SemanticCategory::Action,
                PartOfSpeech::MotionVerb,
                Some("use one's feet to advance".to_string()),
                Some("v:01904930".to_string()),
                deterministic_unit_vec(20, 16),
                None,
                0,
            )
            .unwrap();

        mem.bind_lexeme_hebbian("walk", en.clone(), noun_walk, 0.90);
        mem.bind_lexeme_hebbian("walk", en.clone(), verb_walk, 0.76);

        assert_eq!(mem.resolve_lexeme(&en, "walk")[0].0, noun_walk);
        assert_eq!(mem.resolve_lexeme(&en, "walked")[0].0, verb_walk);
        assert_eq!(
            mem.resolve_lexeme_with_hint(&en, "walk", Some(PartOfSpeech::Verb))[0].0,
            verb_walk
        );
    }

    #[test]
    fn homeostasis_scales_and_prunes_without_losing_symmetry() {
        let mut mem = AssociativeMemory::new(16);
        let center = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(1, 16),
                None,
                0,
            )
            .unwrap();

        let mut neighbors = Vec::new();
        for i in 0..8u64 {
            let cid = mem
                .insert_concept(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    None,
                    deterministic_unit_vec(100 + i, 16),
                    None,
                    0,
                )
                .unwrap();
            let weight = if i < 2 { 0.05 } else { 0.90 };
            mem.add_synapse(center, cid, weight);
            neighbors.push(cid);
        }

        let cfg = HomeostasisConfig {
            max_degree_per_concept: 4,
            target_weight_budget: 2.0,
            prune_threshold: 0.08,
            global_decay: 0.05,
        };
        let report = mem.apply_homeostasis(&cfg, true);

        assert!(report.concepts_scaled >= 1);
        assert!(report.synapses_pruned >= 4);
        assert!(report.max_degree <= 4);
        for &n_id in &neighbors {
            assert!(
                (mem.synapse_weight(center, n_id) - mem.synapse_weight(n_id, center)).abs() < 1e-6
            );
        }
    }

    #[test]
    fn sleep_consolidation_strengthens_high_surprise_and_prunes_noise() {
        let mut mem = AssociativeMemory::new(16);
        let a = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(1, 16),
                None,
                0,
            )
            .unwrap();
        let b = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(2, 16),
                None,
                0,
            )
            .unwrap();
        let bridge = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(3, 16),
                None,
                0,
            )
            .unwrap();
        let noise = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Unknown,
                None,
                deterministic_unit_vec(4, 16),
                None,
                0,
            )
            .unwrap();

        mem.add_synapse(a, noise, 0.081);
        mem.store_episodic_trace(
            deterministic_unit_vec(1, 16),
            vec![(a, 0.95), (b, 0.90)],
            0.85,
            10,
        );

        let replay_indices = mem.select_sleep_replay_indices(4);
        assert_eq!(replay_indices, vec![0]);

        let cfg = SleepConfig::default();
        let report = mem.consolidate_sleep(&cfg, &[(0, vec![(bridge, 0.65)])]);
        assert_eq!(report.replayed_episodes, 1);
        assert!(report.synapses_strengthened >= 2);
        assert!(mem.synapse_weight(a, b) > 0.15);
        assert!(mem.synapse_weight(a, bridge) > 0.15);
        assert_eq!(mem.synapse_weight(a, noise), 0.0);
        assert!(mem.episodes()[0].consolidated);
        assert_eq!(mem.episodes()[0].replay_count, 1);
    }
}
