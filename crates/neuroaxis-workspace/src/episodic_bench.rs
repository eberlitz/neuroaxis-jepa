//! Milestone 61 Measure-First Eviction-Cliff & Hierarchical Episodic Compression Benchmark
//! (`neuroaxis-cli episodic-mem-bench`).
//!
//! Quantifies three long-horizon episodic memory probes across `6,000+` episodes (nearly `3×`
//! the `2,048`-episode fast Modern Hopfield ring):
//! 1. **Autobiographical Eviction Cliff (`n = 6,000`, `ring_cap = 2,048`):** Early (`0..1800`,
//!    evicted), Mid (`2100..3800`, evicted), and Recent (`4200..5950`, fast ring) landmark
//!    concept recall, `before`/`after` temporal ordering, and semantic vector Top-5 recall.
//! 2. **Scaled `> 5,000`-Episode Real `LongMemEval` Haystack:** Real `longmemeval_oracle.json`
//!    target evidence turns planted strictly in the evicted early/mid region (`0..3,000`) and
//!    buried under `2,200+` real distractor turns so ALL target turns evict past the `2,048` ring.
//! 3. **Cold Disk Persistence & Memory Efficiency:** Full `IncrementalMemoryStore` +
//!    `cold_episodes.cborlog` cold reload verification, RAM bytes per evicted episode, and mean
//!    hierarchical query latency.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use neuroaxis_core::{
    ConceptId, DEFAULT_CONCEPT_DIM, LanguageTag, ModalityId, PartOfSpeech, SemanticCategory,
    deterministic_unit_vec, l2_normalize, normalize_token, stable_hash, tokenize_words,
};
use neuroaxis_memory::{
    AssociativeMemory, ColdEpisodeArchive, IncrementalMemoryStore, SleepConfig,
    seed_english_lexicon,
};
use serde::{Deserialize, Serialize};

use crate::model::WorkspaceError;
use crate::qa::try_answer_memory_query_at;

/// Configuration for [`run_episodic_mem_bench`].
#[derive(Debug, Clone)]
pub struct EpisodicBenchConfig {
    pub total_episodes: usize,
    pub ring_cap: usize,
    pub sleep_every: usize,
    pub compression_enabled: bool,
    pub lme_items: usize,
    pub lme_total_episodes: usize,
    pub bench_dir: PathBuf,
}

impl Default for EpisodicBenchConfig {
    fn default() -> Self {
        Self {
            total_episodes: 6_000,
            ring_cap: 2_048,
            sleep_every: 500,
            compression_enabled: true,
            lme_items: 60,
            lme_total_episodes: 5_200,
            bench_dir: PathBuf::from("data/cache/benchmarks"),
        }
    }
}

/// JSON-serializable report emitted by [`run_episodic_mem_bench`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodicBenchReport {
    pub compression_enabled: bool,
    pub total_episodes: usize,
    pub ring_cap: usize,
    // Probe 1: Autobiographical eviction cliff (120 landmarks across Early / Mid / Recent)
    pub early_concept_recall: f32,
    pub mid_concept_recall: f32,
    pub recent_concept_recall: f32,
    pub qa_how_long_ago_evicted_recall: f32,
    pub temporal_order_recall: f32,
    pub semantic_vector_r5: f32,
    pub overall_evicted_recall: f32,
    // Probe 2: Scaled >5,000-episode real LongMemEval haystack
    pub lme_items_evaluated: usize,
    pub lme_total_episodes: usize,
    pub lme_scaled_evicted_r5: f32,
    pub lme_scaled_ku_acc: f32,
    pub lme_scaled_tr_acc: f32,
    // Probe 3: Cold disk reload & efficiency
    pub cold_reload_evicted_recall: f32,
    pub chapter_count: usize,
    pub total_evicted_episodes: u64,
    pub ram_bytes_per_evicted_ep: f64,
    pub cold_archive_bytes: u64,
    pub mean_query_ms: f64,
    pub elapsed_secs: f64,
}

#[derive(Debug, Deserialize)]
struct BenchLmeTurn {
    #[serde(default)]
    role: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    has_answer: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct BenchLmeItem {
    #[serde(default)]
    question_id: String,
    #[serde(default)]
    question_type: String,
    #[serde(default)]
    question: String,
    #[serde(default)]
    haystack_sessions: Vec<Vec<BenchLmeTurn>>,
}

fn is_bench_stopword(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "a"
            | "an"
            | "and"
            | "or"
            | "but"
            | "of"
            | "to"
            | "in"
            | "on"
            | "at"
            | "for"
            | "with"
            | "by"
            | "from"
            | "as"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "have"
            | "has"
            | "had"
            | "do"
            | "does"
            | "did"
            | "i"
            | "you"
            | "he"
            | "she"
            | "it"
            | "we"
            | "they"
            | "my"
            | "your"
            | "this"
            | "that"
            | "these"
            | "those"
            | "what"
            | "which"
            | "who"
            | "when"
            | "where"
            | "why"
            | "how"
            | "can"
            | "could"
            | "would"
            | "should"
            | "will"
            | "just"
            | "about"
            | "not"
            | "so"
            | "if"
            | "me"
            | "there"
            | "their"
            | "them"
            | "then"
            | "than"
            | "also"
            | "very"
            | "some"
            | "any"
            | "all"
            | "out"
            | "up"
            | "into"
            | "over"
            | "more"
            | "much"
            | "like"
            | "sure"
            | "here"
            | "thanks"
            | "thank"
            | "please"
            | "yes"
            | "no"
    )
}

fn extract_bench_tokens(text: &str, max_tokens: usize) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in tokenize_words(text) {
        let tok = normalize_token(&raw);
        if tok.len() >= 3 && !is_bench_stopword(&tok) && seen.insert(tok.clone()) {
            out.push(tok);
            if out.len() >= max_tokens {
                break;
            }
        }
    }
    out
}

fn hash_tokens_vec(tokens: &[String], dim: usize) -> Vec<f32> {
    let mut acc = vec![0.0f32; dim];
    for tok in tokens {
        let v = deterministic_unit_vec(stable_hash(tok.as_bytes()), dim);
        for (dst, &src) in acc.iter_mut().zip(v.iter()) {
            *dst += src;
        }
    }
    l2_normalize(&acc)
}

fn intern_bench_token(
    mem: &mut AssociativeMemory,
    tok_map: &mut HashMap<String, ConceptId>,
    tok: &str,
    dim: usize,
) -> ConceptId {
    if let Some(&cid) = tok_map.get(tok) {
        return cid;
    }
    let emb = deterministic_unit_vec(stable_hash(tok.as_bytes()), dim);
    let cid = mem
        .insert_concept(
            SemanticCategory::Abstract,
            PartOfSpeech::Noun,
            None,
            emb,
            None,
            0,
        )
        .unwrap_or(ConceptId(1));
    tok_map.insert(tok.to_string(), cid);
    cid
}

/// Runs the 3-probe Milestone 61 episodic memory benchmark (`episodic-mem-bench`).
pub fn run_episodic_mem_bench(
    cfg: &EpisodicBenchConfig,
) -> Result<EpisodicBenchReport, WorkspaceError> {
    let t_start = Instant::now();
    let dim = DEFAULT_CONCEPT_DIM;
    let total_eps = cfg.total_episodes.max(cfg.ring_cap + 600);
    let ring_cap = cfg.ring_cap.max(128);
    let sleep_every = cfg.sleep_every.max(100);

    let root = std::env::temp_dir().join(format!(
        "neuroaxis_m61_episodic_bench_{}_{}",
        std::process::id(),
        if cfg.compression_enabled { "on" } else { "off" }
    ));
    let _ = fs::remove_dir_all(&root);
    let p1_dir = root.join("probe1");
    let p2_dir = root.join("probe2");
    fs::create_dir_all(&p1_dir)
        .map_err(|e| WorkspaceError::Store(format!("mkdir probe1: {e}")))?;
    fs::create_dir_all(&p2_dir)
        .map_err(|e| WorkspaceError::Store(format!("mkdir probe2: {e}")))?;

    // =========================================================================
    // PROBE 1: 6,000-Episode Autobiographical Eviction Cliff (ring_cap = 2,048)
    // =========================================================================
    let mut mem = seed_english_lexicon(dim);
    mem.set_max_episodes(ring_cap);
    mem.set_episodic_compression_enabled(cfg.compression_enabled);
    if cfg.compression_enabled {
        mem.set_cold_archive_path(Some(ColdEpisodeArchive::archive_path(&p1_dir)));
    }
    let en = LanguageTag::en();

    #[derive(Clone)]
    struct Landmark {
        era: u8, // 0=early, 1=mid, 2=recent
        epoch: u64,
        surface: String,
        cid: ConceptId,
        prev_cid: ConceptId,
        next_cid: ConceptId,
        vec: Vec<f32>,
    }

    let n_per_era = 40usize;
    let mut landmarks: Vec<Landmark> = Vec::with_capacity(n_per_era * 3);
    let mut epoch_to_role: HashMap<u64, (ConceptId, Vec<f32>)> = HashMap::new();

    // Era epoch bands (guaranteed non-overlapping and strictly separated across ring_cap)
    let early_end = (total_eps.saturating_sub(ring_cap)) / 2;
    let mid_start = early_end + 80;
    let mid_end = total_eps.saturating_sub(ring_cap).saturating_sub(80);
    let recent_start = total_eps.saturating_sub(ring_cap) + 120;
    let recent_end = total_eps.saturating_sub(40);

    let era_ranges = [
        (0u8, 40usize, early_end.max(200)),
        (1u8, mid_start.max(240), mid_end.max(mid_start + 200)),
        (2u8, recent_start, recent_end.max(recent_start + 200)),
    ];

    for (era, lo, hi) in era_ranges {
        let span = hi.saturating_sub(lo).max(n_per_era * 3);
        let step = (span / n_per_era).max(4);
        for k in 0..n_per_era {
            let ep = (lo + k * step) as u64;
            let idx = (era as usize) * n_per_era + k;
            let c1 = (b'a' + (era * 2 + (k / 26) as u8)) as char;
            let c2 = (b'a' + (k % 26) as u8) as char;
            let surf = format!("landmark{c1}{c2}");
            let cid = mem
                .insert_concept(
                    SemanticCategory::Location,
                    PartOfSpeech::Noun,
                    Some(format!("autobiographical landmark {idx}")),
                    deterministic_unit_vec(stable_hash(format!("m61:lm:{idx}").as_bytes()), dim),
                    None,
                    ep,
                )
                .map_err(|e| WorkspaceError::Store(format!("insert lm: {e}")))?;
            mem.bind_lexeme_hebbian(&surf, en.clone(), cid, 0.96);

            let prev_cid = mem
                .insert_concept(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    None,
                    deterministic_unit_vec(stable_hash(format!("m61:prev:{idx}").as_bytes()), dim),
                    None,
                    ep.saturating_sub(1),
                )
                .map_err(|e| WorkspaceError::Store(format!("insert prev: {e}")))?;
            let next_cid = mem
                .insert_concept(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    None,
                    deterministic_unit_vec(stable_hash(format!("m61:next:{idx}").as_bytes()), dim),
                    None,
                    ep + 1,
                )
                .map_err(|e| WorkspaceError::Store(format!("insert next: {e}")))?;

            let vec = deterministic_unit_vec(stable_hash(format!("m61:ctx:{idx}").as_bytes()), dim);
            let prev_vec =
                deterministic_unit_vec(stable_hash(format!("m61:pctx:{idx}").as_bytes()), dim);
            let next_vec =
                deterministic_unit_vec(stable_hash(format!("m61:nctx:{idx}").as_bytes()), dim);

            epoch_to_role.insert(ep - 1, (prev_cid, prev_vec));
            epoch_to_role.insert(ep, (cid, vec.clone()));
            epoch_to_role.insert(ep + 1, (next_cid, next_vec));

            landmarks.push(Landmark {
                era,
                epoch: ep,
                surface: surf,
                cid,
                prev_cid,
                next_cid,
                vec,
            });
        }
    }

    // Distractor pool concepts
    let mut distractors = Vec::with_capacity(64);
    for d in 0..64usize {
        let cid = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(stable_hash(format!("m61:dist:{d}").as_bytes()), dim),
                None,
                1,
            )
            .map_err(|e| WorkspaceError::Store(format!("insert dist: {e}")))?;
        distractors.push(cid);
    }

    let base_ts = 1_700_000_000u64;
    let sleep_cfg = SleepConfig::default();
    for ep in 1..=(total_eps as u64) {
        let (ctx_vec, active) = if let Some((cid, v)) = epoch_to_role.get(&ep) {
            (v.clone(), vec![(*cid, 0.96)])
        } else {
            let d1 = distractors[(ep as usize * 7) % distractors.len()];
            let d2 = distractors[(ep as usize * 13 + 5) % distractors.len()];
            let v = deterministic_unit_vec(stable_hash(&ep.to_le_bytes()), dim);
            (v, vec![(d1, 0.72), (d2, 0.55)])
        };
        mem.store_episodic_trace_with_modalities_and_timestamp(
            ctx_vec,
            active,
            0.30,
            ep,
            vec![ModalityId::text()],
            base_ts + ep * 30,
        );
        if (ep as usize).is_multiple_of(sleep_every) {
            let _ = mem.consolidate_sleep_at_cycle_and_epoch(
                &sleep_cfg,
                &[],
                ep / (sleep_every as u64),
                ep,
            );
        }
    }
    let _ = mem.compress_evicted_episodes_in_sleep();

    let now_ts = base_ts + (total_eps as u64 + 10) * 30;
    let mut early_hits = 0usize;
    let mut mid_hits = 0usize;
    let mut recent_hits = 0usize;
    let mut qa_evicted_hits = 0usize;
    let mut order_hits = 0usize;
    let mut sem_r5_hits = 0usize;
    let mut query_lat_ms_sum = 0.0f64;
    let mut query_count = 0usize;

    for lm in &landmarks {
        let tq = Instant::now();
        let found = mem.latest_episode_hierarchical(&[lm.cid]);
        query_lat_ms_sum += tq.elapsed().as_secs_f64() * 1000.0;
        query_count += 1;

        let ok = found.as_ref().is_some_and(|e| e.origin_epoch == lm.epoch);
        match lm.era {
            0 => {
                if ok {
                    early_hits += 1;
                }
            }
            1 => {
                if ok {
                    mid_hits += 1;
                }
            }
            _ => {
                if ok {
                    recent_hits += 1;
                }
            }
        }

        if lm.era < 2 {
            // Live QA HowLongAgo check on evicted landmark
            let q = format!("how long ago did you see {}?", lm.surface);
            if let Some(qa_res) = try_answer_memory_query_at(&mem, &en, &q, now_ts) {
                if qa_res.grounded {
                    qa_evicted_hits += 1;
                }
            }
            // Temporal before/after ordering check
            let before = mem.episodes_before_hierarchical(&[lm.cid], 2);
            let after = mem.episodes_after_hierarchical(&[lm.cid], 2);
            let has_prev = before.iter().any(|e| {
                e.active_concepts
                    .iter()
                    .any(|&(c, _)| mem.canonical_id(c) == lm.prev_cid)
            });
            let has_next = after.iter().any(|e| {
                e.active_concepts
                    .iter()
                    .any(|&(c, _)| mem.canonical_id(c) == lm.next_cid)
            });
            if has_prev && has_next {
                order_hits += 1;
            }
            // Semantic + concept Top-5 hierarchical search with slightly perturbed query vector
            let noise = deterministic_unit_vec(stable_hash(&lm.epoch.to_le_bytes()), dim);
            let mut q_vec = vec![0.0f32; dim];
            for i in 0..dim {
                q_vec[i] = 0.85 * lm.vec[i] + 0.15 * noise[i];
            }
            let q_vec = l2_normalize(&q_vec);
            let tq2 = Instant::now();
            let top5 = mem.search_episodes_hierarchical(&q_vec, &[lm.cid], 5, 12);
            query_lat_ms_sum += tq2.elapsed().as_secs_f64() * 1000.0;
            query_count += 1;
            if top5.iter().any(|(e, _)| e.origin_epoch == lm.epoch) {
                sem_r5_hits += 1;
            }
        }
    }

    let evicted_total = (n_per_era * 2) as f32;
    let early_concept_recall = (early_hits as f32) / (n_per_era as f32);
    let mid_concept_recall = (mid_hits as f32) / (n_per_era as f32);
    let recent_concept_recall = (recent_hits as f32) / (n_per_era as f32);
    let qa_how_long_ago_evicted_recall = (qa_evicted_hits as f32) / evicted_total;
    let temporal_order_recall = (order_hits as f32) / evicted_total;
    let semantic_vector_r5 = (sem_r5_hits as f32) / evicted_total;
    let overall_evicted_recall =
        0.25 * (early_concept_recall + mid_concept_recall + temporal_order_recall + semantic_vector_r5);

    let chapter_count = mem.episodic_chapter_count();
    let total_evicted_episodes = mem.total_evicted_episodes();
    let chapter_ram_bytes = mem.estimated_episodic_chapter_ram_bytes();
    let ram_bytes_per_evicted_ep = if total_evicted_episodes > 0 {
        (chapter_ram_bytes as f64) / (total_evicted_episodes as f64)
    } else {
        0.0
    };

    // =========================================================================
    // PROBE 3: Cold Disk Persistence & Reload Verification (on Probe 1 memory)
    // =========================================================================
    let cold_archive_bytes = fs::metadata(ColdEpisodeArchive::archive_path(&p1_dir))
        .map(|m| m.len())
        .unwrap_or(0);
    IncrementalMemoryStore::save_base(&p1_dir, &mut mem)
        .map_err(|e| WorkspaceError::Store(format!("save_base probe1: {e}")))?;
    drop(mem);

    let (mut reloaded, _) = IncrementalMemoryStore::load_with_wal(&p1_dir)
        .map_err(|e| WorkspaceError::Store(format!("load_with_wal probe1: {e}")))?;
    reloaded.set_episodic_compression_enabled(cfg.compression_enabled);

    let mut reload_hits = 0usize;
    for lm in landmarks.iter().filter(|l| l.era < 2) {
        if reloaded
            .latest_episode_hierarchical(&[lm.cid])
            .is_some_and(|e| e.origin_epoch == lm.epoch)
        {
            reload_hits += 1;
        }
    }
    let cold_reload_evicted_recall = (reload_hits as f32) / evicted_total;
    drop(reloaded);

    // =========================================================================
    // PROBE 2: Scaled >5,000-Episode Real LongMemEval Haystack
    // =========================================================================
    let (lme_items_evaluated, lme_total_episodes, lme_scaled_evicted_r5, lme_scaled_ku_acc, lme_scaled_tr_acc) =
        run_scaled_longmemeval_probe(cfg, &p2_dir, dim)?;

    let _ = fs::remove_dir_all(&root);

    let mean_query_ms = if query_count > 0 {
        query_lat_ms_sum / (query_count as f64)
    } else {
        0.0
    };

    Ok(EpisodicBenchReport {
        compression_enabled: cfg.compression_enabled,
        total_episodes: total_eps,
        ring_cap,
        early_concept_recall,
        mid_concept_recall,
        recent_concept_recall,
        qa_how_long_ago_evicted_recall,
        temporal_order_recall,
        semantic_vector_r5,
        overall_evicted_recall,
        lme_items_evaluated,
        lme_total_episodes,
        lme_scaled_evicted_r5,
        lme_scaled_ku_acc,
        lme_scaled_tr_acc,
        cold_reload_evicted_recall,
        chapter_count,
        total_evicted_episodes,
        ram_bytes_per_evicted_ep,
        cold_archive_bytes,
        mean_query_ms,
        elapsed_secs: t_start.elapsed().as_secs_f64(),
    })
}

fn run_scaled_longmemeval_probe(
    cfg: &EpisodicBenchConfig,
    dir: &Path,
    dim: usize,
) -> Result<(usize, usize, f32, f32, f32), WorkspaceError> {
    let lme_path = cfg.bench_dir.join("longmemeval").join("longmemeval_oracle.json");
    let Ok(raw) = fs::read_to_string(&lme_path) else {
        return Ok((0, 0, 0.0, 0.0, 0.0));
    };
    let all_items: Vec<BenchLmeItem> = serde_json::from_str(&raw)
        .map_err(|e| WorkspaceError::Store(format!("parse longmemeval_oracle.json: {e}")))?;

    // Select deterministic stratified answerable items (non-_abs)
    let mut by_type: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, it) in all_items.iter().enumerate() {
        if it.question_id.ends_with("_abs") {
            continue;
        }
        let has_gt = it
            .haystack_sessions
            .iter()
            .any(|s| s.iter().any(|t| t.has_answer.unwrap_or(false)));
        if has_gt {
            by_type
                .entry(it.question_type.clone())
                .or_default()
                .push(idx);
        }
    }
    let mut type_keys: Vec<String> = by_type.keys().cloned().collect();
    type_keys.sort();
    let mut selected = Vec::new();
    let mut cursor = 0usize;
    while selected.len() < cfg.lme_items {
        let mut added = false;
        for k in &type_keys {
            if let Some(list) = by_type.get(k) {
                if let Some(&idx) = list.get(cursor) {
                    selected.push(idx);
                    added = true;
                    if selected.len() >= cfg.lme_items {
                        break;
                    }
                }
            }
        }
        if !added {
            break;
        }
        cursor += 1;
    }
    if selected.is_empty() {
        return Ok((0, 0, 0.0, 0.0, 0.0));
    }

    let selected_set: HashSet<usize> = selected.iter().copied().collect();
    let mut mem = AssociativeMemory::new(dim);
    mem.set_max_episodes(cfg.ring_cap.max(128));
    mem.set_episodic_compression_enabled(cfg.compression_enabled);
    if cfg.compression_enabled {
        mem.set_cold_archive_path(Some(ColdEpisodeArchive::archive_path(dir)));
    }
    let mut tok_map: HashMap<String, ConceptId> = HashMap::new();

    struct LmePlanted {
        item_idx: usize,
        gt_epochs: HashSet<u64>,
        latest_gt_epoch: u64,
    }
    let mut planted: Vec<LmePlanted> = Vec::with_capacity(selected.len());

    let base_ts = 1_710_000_000u64;
    let mut ep = 0u64;
    let sleep_cfg = SleepConfig::default();

    // 1. Stream all selected target items FIRST so they occupy early/mid evicted episodes
    for &item_idx in &selected {
        let item = &all_items[item_idx];
        let mut gt_epochs = HashSet::new();
        let mut latest_gt_epoch = 0u64;
        for sess in &item.haystack_sessions {
            for turn in sess.iter().take(6) {
                let toks = extract_bench_tokens(&turn.content, 64);
                if toks.is_empty() {
                    continue;
                }
                ep += 1;
                let vec = hash_tokens_vec(&toks, dim);
                let mut active = Vec::with_capacity(toks.len());
                for t in &toks {
                    let cid = intern_bench_token(&mut mem, &mut tok_map, t, dim);
                    active.push((cid, if turn.role.eq_ignore_ascii_case("user") { 0.95 } else { 0.75 }));
                }
                if turn.has_answer.unwrap_or(false) {
                    gt_epochs.insert(ep);
                    latest_gt_epoch = latest_gt_epoch.max(ep);
                }
                mem.store_episodic_trace_with_modalities_and_timestamp(
                    vec,
                    active,
                    0.35,
                    ep,
                    vec![ModalityId::text()],
                    base_ts + ep * 60,
                );
                if ep.is_multiple_of(512) {
                    let _ = mem.consolidate_sleep_at_cycle_and_epoch(
                        &sleep_cfg,
                        &[],
                        ep / 512,
                        ep,
                    );
                }
            }
        }
        if !gt_epochs.is_empty() {
            planted.push(LmePlanted {
                item_idx,
                gt_epochs,
                latest_gt_epoch,
            });
        }
    }

    // 2. Bury ALL planted target sessions under real distractor turns so every target session
    //    is strictly evicted past the `ring_cap` (2,048) fast-ring boundary!
    let min_total = (ep as usize + cfg.ring_cap + 256).max(cfg.lme_total_episodes);
    let mut dist_turn_pool: Vec<&str> = Vec::new();
    for (idx, it) in all_items.iter().enumerate() {
        if selected_set.contains(&idx) {
            continue;
        }
        for sess in &it.haystack_sessions {
            for turn in sess.iter().take(4) {
                if turn.content.len() >= 20 {
                    dist_turn_pool.push(&turn.content);
                }
            }
        }
    }
    let mut dist_cursor = 0usize;
    while (ep as usize) < min_total && !dist_turn_pool.is_empty() {
        let text = dist_turn_pool[dist_cursor % dist_turn_pool.len()];
        dist_cursor += 1;
        let toks = extract_bench_tokens(text, 48);
        if toks.is_empty() {
            continue;
        }
        ep += 1;
        let vec = hash_tokens_vec(&toks, dim);
        let mut active = Vec::with_capacity(toks.len());
        for t in &toks {
            let cid = intern_bench_token(&mut mem, &mut tok_map, t, dim);
            active.push((cid, 0.70));
        }
        mem.store_episodic_trace_with_modalities_and_timestamp(
            vec,
            active,
            0.25,
            ep,
            vec![ModalityId::text()],
            base_ts + ep * 60,
        );
        if ep.is_multiple_of(512) {
            let _ = mem.consolidate_sleep_at_cycle_and_epoch(&sleep_cfg, &[], ep / 512, ep);
        }
    }
    let _ = mem.compress_evicted_episodes_in_sleep();

    let mut r5_hits = 0usize;
    let mut ku_total = 0usize;
    let mut ku_hits = 0usize;
    let mut tr_total = 0usize;
    let mut tr_hits = 0usize;

    for p in &planted {
        let item = &all_items[p.item_idx];
        let q_toks = extract_bench_tokens(&item.question, 16);
        let q_vec = hash_tokens_vec(&q_toks, dim);
        let q_cids: Vec<ConceptId> = q_toks
            .iter()
            .filter_map(|t| tok_map.get(t).copied())
            .collect();

        let top5 = mem.search_episodes_hierarchical(&q_vec, &q_cids, 5, 16);
        let hit_r5 = top5.iter().any(|(e, _)| p.gt_epochs.contains(&e.origin_epoch));
        if hit_r5 {
            r5_hits += 1;
        }
        if item.question_type == "knowledge-update" {
            ku_total += 1;
            if top5.iter().any(|(e, _)| e.origin_epoch == p.latest_gt_epoch) {
                ku_hits += 1;
            }
        } else if item.question_type == "temporal-reasoning" {
            tr_total += 1;
            if hit_r5 {
                tr_hits += 1;
            }
        }
    }

    let n = planted.len();
    let r5 = if n > 0 { (r5_hits as f32) / (n as f32) } else { 0.0 };
    let ku = if ku_total > 0 { (ku_hits as f32) / (ku_total as f32) } else { 0.0 };
    let tr = if tr_total > 0 { (tr_hits as f32) / (tr_total as f32) } else { 0.0 };
    Ok((n, ep as usize, r5, ku, tr))
}

/// Prints a formatted human-readable scorecard for [`EpisodicBenchReport`].
pub fn print_episodic_bench_report(r: &EpisodicBenchReport) {
    println!(
        "\n=== M61 Hierarchical Episodic Memory Benchmark (compression={}, eps={}, ring_cap={}) ===",
        r.compression_enabled, r.total_episodes, r.ring_cap
    );
    println!("  [Probe 1 — Autobiographical Eviction Cliff ({} eps)]", r.total_episodes);
    println!(
        "    early_concept_recall (evicted):    {:6.2}%",
        r.early_concept_recall * 100.0
    );
    println!(
        "    mid_concept_recall   (evicted):    {:6.2}%",
        r.mid_concept_recall * 100.0
    );
    println!(
        "    recent_concept_recall (fast ring): {:6.2}%",
        r.recent_concept_recall * 100.0
    );
    println!(
        "    qa_how_long_ago_evicted_recall:    {:6.2}%",
        r.qa_how_long_ago_evicted_recall * 100.0
    );
    println!(
        "    temporal_order_recall (bef+aft):   {:6.2}%",
        r.temporal_order_recall * 100.0
    );
    println!(
        "    semantic_vector_r5   (evicted):    {:6.2}%",
        r.semantic_vector_r5 * 100.0
    );
    println!(
        "    overall_evicted_recall:            {:6.2}%",
        r.overall_evicted_recall * 100.0
    );
    println!(
        "  [Probe 2 — Scaled LongMemEval Haystack (n={} items, {} eps)]",
        r.lme_items_evaluated, r.lme_total_episodes
    );
    println!(
        "    lme_scaled_evicted_r5:             {:6.2}%",
        r.lme_scaled_evicted_r5 * 100.0
    );
    println!(
        "    lme_scaled_ku_acc:                 {:6.2}%",
        r.lme_scaled_ku_acc * 100.0
    );
    println!(
        "    lme_scaled_tr_acc:                 {:6.2}%",
        r.lme_scaled_tr_acc * 100.0
    );
    println!("  [Probe 3 — Cold Disk Reload & Efficiency]");
    println!(
        "    cold_reload_evicted_recall:        {:6.2}%",
        r.cold_reload_evicted_recall * 100.0
    );
    println!(
        "    chapters={} | evicted={} | ram_B/evicted={:.1} B | cold_archive={:.2} MiB | mean_query={:.3} ms | elapsed={:.2}s",
        r.chapter_count,
        r.total_evicted_episodes,
        r.ram_bytes_per_evicted_ep,
        (r.cold_archive_bytes as f64) / (1024.0 * 1024.0),
        r.mean_query_ms,
        r.elapsed_secs
    );
}

/// Prints a side-by-side A/B comparison table against a saved baseline [`EpisodicBenchReport`].
pub fn print_episodic_bench_comparison(base: &EpisodicBenchReport, cur: &EpisodicBenchReport) {
    println!("\n=== M61 A/B Comparison (Baseline -> Hierarchical Chapter Compression) ===");
    let rows = [
        ("early_concept_recall", base.early_concept_recall * 100.0, cur.early_concept_recall * 100.0),
        ("mid_concept_recall", base.mid_concept_recall * 100.0, cur.mid_concept_recall * 100.0),
        ("recent_concept_recall", base.recent_concept_recall * 100.0, cur.recent_concept_recall * 100.0),
        ("qa_how_long_ago_evicted", base.qa_how_long_ago_evicted_recall * 100.0, cur.qa_how_long_ago_evicted_recall * 100.0),
        ("temporal_order_recall", base.temporal_order_recall * 100.0, cur.temporal_order_recall * 100.0),
        ("semantic_vector_r5", base.semantic_vector_r5 * 100.0, cur.semantic_vector_r5 * 100.0),
        ("overall_evicted_recall", base.overall_evicted_recall * 100.0, cur.overall_evicted_recall * 100.0),
        ("lme_scaled_evicted_r5", base.lme_scaled_evicted_r5 * 100.0, cur.lme_scaled_evicted_r5 * 100.0),
        ("lme_scaled_ku_acc", base.lme_scaled_ku_acc * 100.0, cur.lme_scaled_ku_acc * 100.0),
        ("lme_scaled_tr_acc", base.lme_scaled_tr_acc * 100.0, cur.lme_scaled_tr_acc * 100.0),
        ("cold_reload_evicted", base.cold_reload_evicted_recall * 100.0, cur.cold_reload_evicted_recall * 100.0),
    ];
    for (name, b, c) in rows {
        let d = c - b;
        println!("  {name:<26} {:6.2}% -> {:6.2}% ({:+6.2} pp)", b, c, d);
    }
}
