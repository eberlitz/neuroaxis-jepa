//! Automated 24h-grade long-running stability harness (`run_soak_campaign`) exercising mixed
//! EN/PT text, perceptual frames, synthetic noise floods, frequent sleep cycles, automated
//! retention rollbacks, row reuse, incremental WAL checkpoints, and torn-tail crash recovery.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use neuroaxis_core::{CognitiveAction, LanguageTag, ModalityId, SensoryInput};
use neuroaxis_memory::{
    IncrementalMemoryStore, IngestionCursorStore, StudyCursor, WalConfig,
};

use crate::engine::CognitiveEngine;
use crate::input_pipeline::InputPipeline;
use crate::model::WorkspaceError;
use crate::perceptual::{
    AudioRawInput, AudioSpectrogramPipeline, RgbImageFrame, SensorRawInput,
    SensorTelemetryPipeline, VisionFileOrFramePipeline,
};
use crate::session::{load_live_session, save_incremental_session};

/// Configuration controlling a multi-thousand-epoch unattended soak verification run.
#[derive(Debug, Clone)]
pub struct SoakConfig {
    pub total_epochs: u64,
    pub sleep_every_epochs: u64,
    pub noise_every_epochs: u64,
    pub perceptual_every_epochs: u64,
    pub checkpoint_dir: PathBuf,
    pub inject_drift_at_sleep: Option<u64>,
    pub log_every_epochs: u64,
    pub wal_config: WalConfig,
}

impl Default for SoakConfig {
    fn default() -> Self {
        Self {
            total_epochs: 50_000,
            sleep_every_epochs: 750,
            noise_every_epochs: 15,
            perceptual_every_epochs: 40,
            checkpoint_dir: std::env::temp_dir().join("neuroaxis_soak_checkpoint"),
            inject_drift_at_sleep: Some(10),
            log_every_epochs: 5_000,
            wal_config: WalConfig::default(),
        }
    }
}

/// Quantitative health & stability report emitted by [`run_soak_campaign`].
#[derive(Debug, Clone)]
pub struct SoakReport {
    pub total_epochs_executed: u64,
    pub elapsed_secs: f64,
    pub sleep_cycles: u64,
    pub rollbacks: u64,
    pub synthetic_drift_rollback_verified: bool,
    pub concepts_start: usize,
    pub concepts_peak: usize,
    pub concepts_end: usize,
    pub embedding_rows_start: usize,
    pub embedding_rows_peak: usize,
    pub embedding_rows_end: usize,
    pub free_rows_end: usize,
    pub quarantined_end: usize,
    pub quarantine_expired_total: usize,
    pub quarantine_promoted_total: usize,
    pub max_synapse_degree: usize,
    pub rss_start_mib: f64,
    pub rss_peak_mib: f64,
    pub rss_end_mib: f64,
    pub vram_start_mib: f64,
    pub vram_end_mib: f64,
    pub energy_min: f32,
    pub energy_max: f32,
    pub mean_step_ms: f64,
    pub p95_step_ms: f64,
    pub delta_checkpoint_count: usize,
    pub mean_delta_checkpoint_ms: f64,
    pub max_delta_checkpoint_ms: f64,
    pub compaction_count: usize,
    pub mean_compaction_ms: f64,
    pub wal_recovery_replayed_frames: usize,
    pub wal_truncated_tail_recovered: bool,
    pub reload_verified: bool,
    pub zero_nan_or_inf: bool,
}

/// Reads current process resident memory (`VmRSS`) in MiB from Linux `/proc/self/status`.
pub fn read_process_rss_mib() -> f64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb_str = rest.split_whitespace().next().unwrap_or("0");
            if let Ok(kb) = kb_str.parse::<f64>() {
                return kb / 1024.0;
            }
        }
    }
    0.0
}

fn solid_rgb_frame(r: u8, g: u8, b: u8, accent_row: usize) -> Result<RgbImageFrame, WorkspaceError> {
    let w = 48usize;
    let h = 32usize;
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let stripe = (y == accent_row % h) || ((x / 8 + y / 8) % 2 == 0);
            rgb[idx] = if stripe { r } else { r.saturating_sub(35) };
            rgb[idx + 1] = if stripe { g } else { g.saturating_sub(25) };
            rgb[idx + 2] = if stripe { b } else { b.saturating_add(20) };
        }
    }
    RgbImageFrame::new(w as u32, h as u32, rgb)
}

struct SoakMetricsAccum {
    concepts_peak: usize,
    embedding_rows_peak: usize,
    energy_min: f32,
    energy_max: f32,
    zero_nan_or_inf: bool,
    quarantine_expired_total: usize,
    quarantine_promoted_total: usize,
    synthetic_drift_rollback_verified: bool,
    step_latencies: Vec<f64>,
}

fn execute_soak_step(
    eng: &mut CognitiveEngine,
    input: SensoryInput,
    accum: &mut SoakMetricsAccum,
    record_lat: bool,
    expect_drift_rollback: bool,
) -> Result<(), WorkspaceError> {
    let t0 = Instant::now();
    let tel = eng.step(input)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if record_lat {
        accum.step_latencies.push(elapsed_ms);
    }
    if !tel.workspace_energy.is_finite()
        || !tel.prediction_surprise.is_finite()
        || !tel.free_energy.is_finite()
    {
        accum.zero_nan_or_inf = false;
    }
    accum.energy_min = accum.energy_min.min(tel.workspace_energy);
    accum.energy_max = accum.energy_max.max(tel.workspace_energy);
    for act in &tel.actions {
        match act {
            CognitiveAction::PruneQuarantine {
                expired_count,
                promoted_count,
                ..
            } => {
                accum.quarantine_expired_total =
                    accum.quarantine_expired_total.saturating_add(*expired_count);
                accum.quarantine_promoted_total =
                    accum.quarantine_promoted_total.saturating_add(*promoted_count);
            }
            CognitiveAction::SleepRetentionCheck {
                rolled_back,
                jepa_finite,
                ..
            } => {
                if *rolled_back && expect_drift_rollback {
                    accum.synthetic_drift_rollback_verified = true;
                }
                if !*jepa_finite {
                    accum.zero_nan_or_inf = false;
                }
            }
            _ => {}
        }
    }
    accum.concepts_peak = accum.concepts_peak.max(eng.memory().concept_count());
    accum.embedding_rows_peak = accum.embedding_rows_peak.max(eng.memory().embedding_row_count());
    Ok(())
}

/// Executes an unattended multi-epoch soak test validating bounded VRAM rows, noise expiration,
/// post-sleep retention safety rollbacks, incremental WAL checkpoints, and crash recovery.
pub fn run_soak_campaign(
    engine: &mut CognitiveEngine,
    cfg: &SoakConfig,
) -> Result<SoakReport, WorkspaceError> {
    if cfg.checkpoint_dir.exists() {
        let _ = fs::remove_dir_all(&cfg.checkpoint_dir);
    }
    fs::create_dir_all(&cfg.checkpoint_dir)
        .map_err(|e| WorkspaceError::Store(format!("failed creating soak checkpoint dir: {e}")))?;

    let t_start = Instant::now();
    let en = LanguageTag::en();
    let pt = LanguageTag::pt();
    let dim = engine.workspace_config().dim.max(1);
    let vis_pipe = VisionFileOrFramePipeline::new();
    let aud_pipe = AudioSpectrogramPipeline::new();
    let sens_pipe = SensorTelemetryPipeline::sensor();

    let vis_a = vis_pipe.encode_rgb_frame(&solid_rgb_frame(215, 165, 45, 8)?, dim)?;
    let vis_b = vis_pipe.encode_rgb_frame(&solid_rgb_frame(45, 175, 225, 16)?, dim)?;
    let waveform: Vec<f32> = (0..512)
        .map(|i| (std::f32::consts::TAU * 440.0 * (i as f32) / 8000.0).sin() * 0.65)
        .collect();
    let aud_a = aud_pipe.encode_frame(
        AudioRawInput::Waveform {
            samples: waveform,
            sample_rate: 8000,
        },
        dim,
    )?;
    let sens_a = sens_pipe.encode_frame(
        SensorRawInput::Snapshot(vec![0.1, 0.2, 0.8, 0.9, 0.1, 0.0, 0.4, 0.0]),
        dim,
    )?;

    let concepts_start = engine.memory().concept_count();
    let embedding_rows_start = engine.memory().embedding_row_count();
    let rss_start_mib = read_process_rss_mib();
    let mut rss_peak_mib = rss_start_mib;
    let vram_start_mib = (engine.vram_index().vram_bytes_estimate() as f64) / (1024.0 * 1024.0);

    let mut accum = SoakMetricsAccum {
        concepts_peak: concepts_start,
        embedding_rows_peak: embedding_rows_start,
        energy_min: f32::INFINITY,
        energy_max: f32::NEG_INFINITY,
        zero_nan_or_inf: true,
        quarantine_expired_total: 0,
        quarantine_promoted_total: 0,
        synthetic_drift_rollback_verified: false,
        step_latencies: Vec::with_capacity(cfg.total_epochs as usize),
    };
    let mut drift_injected = false;

    let mut delta_ms_list: Vec<f64> = Vec::new();
    let mut compact_ms_list: Vec<f64> = Vec::new();
    let mut cursors = IngestionCursorStore::new();

    let sleep_interval = cfg.sleep_every_epochs.max(25);
    let sleep_ticks = engine.sleep_config().idle_trigger_streak.max(1);
    let mut executed = 0u64;
    let mut awake_since_sleep = 0u64;
    let mut next_log_at = cfg.log_every_epochs.max(1);

    let clean_utterances = [
        ("en", "the traveler walked toward forest"),
        ("en", "she sees ocean near beach"),
        ("pt", "floresta verde"),
        ("en", "what is walk?"),
        ("pt", "o que é forest?"),
        ("en", "what did you see earlier?"),
        ("en", "northward is a direction"),
        ("en", "the sun warmed the deep ocean"),
    ];

    while executed < cfg.total_epochs {
        if awake_since_sleep >= sleep_interval && executed + sleep_ticks <= cfg.total_epochs {
            let next_sleep_idx = engine.sleep_cycles().saturating_add(1);
            let expect_drift_rollback =
                if !drift_injected && cfg.inject_drift_at_sleep == Some(next_sleep_idx) {
                    engine.inject_synthetic_sleep_drift_once();
                    drift_injected = true;
                    true
                } else {
                    false
                };
            for _ in 0..sleep_ticks {
                execute_soak_step(
                    engine,
                    SensoryInput::Idle,
                    &mut accum,
                    false,
                    expect_drift_rollback,
                )?;
                executed = executed.saturating_add(1);
            }
            awake_since_sleep = 0;

            cursors.update(StudyCursor {
                source_id: "soak_stream".to_string(),
                modality: ModalityId::text(),
                byte_offset: executed.saturating_mul(32),
                record_index: executed,
                items_ingested: executed,
                last_epoch: engine.epoch(),
                completed: false,
            });
            let save_rep = save_incremental_session(
                engine,
                &cfg.checkpoint_dir,
                Some(&cursors),
                &cfg.wal_config,
            )?;
            if save_rep.delta_stats.compacted {
                compact_ms_list.push(save_rep.delta_stats.write_ms);
            } else {
                delta_ms_list.push(save_rep.delta_stats.write_ms);
            }
            rss_peak_mib = rss_peak_mib.max(read_process_rss_mib());
        } else {
            let noise_due =
                cfg.noise_every_epochs > 0 && executed.is_multiple_of(cfg.noise_every_epochs);
            let perc_due = cfg.perceptual_every_epochs > 0
                && executed.is_multiple_of(cfg.perceptual_every_epochs);

            let input = if noise_due {
                let kind = (executed / cfg.noise_every_epochs.max(1)) % 4;
                let text = match kind {
                    0 => format!("she saw dead{:04x} quickly", executed & 0xFFFF),
                    1 => format!("traveler checked tmp_id_{} near river", executed),
                    2 => "whats river near ocean".to_string(),
                    _ => format!("notice xxxxx{} near tree", executed % 97),
                };
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text,
                }
            } else if perc_due {
                let slot = (executed / cfg.perceptual_every_epochs.max(1)) % 4;
                let frame = match slot {
                    0 => vis_a.clone(),
                    1 => vis_b.clone(),
                    2 => aud_a.clone(),
                    _ => sens_a.clone(),
                };
                SensoryInput::PerceptualFrame(frame)
            } else {
                let (l, txt) = clean_utterances[(executed as usize) % clean_utterances.len()];
                SensoryInput::Utterance {
                    lang: if l == "pt" { pt.clone() } else { en.clone() },
                    text: txt.to_string(),
                }
            };
            execute_soak_step(engine, input, &mut accum, true, false)?;
            executed = executed.saturating_add(1);
            awake_since_sleep = awake_since_sleep.saturating_add(1);
        }

        if cfg.log_every_epochs > 0 && executed >= next_log_at {
            let cur_rss = read_process_rss_mib();
            rss_peak_mib = rss_peak_mib.max(cur_rss);
            let mean_so_far = if accum.step_latencies.is_empty() {
                0.0
            } else {
                accum.step_latencies.iter().sum::<f64>() / (accum.step_latencies.len() as f64)
            };
            println!(
                "  [Soak {}/{}] sleeps={} rollbacks={} expired={} emb_rows={} quarantined={} mean_step={:.2}ms rss={:.1}MiB",
                executed,
                cfg.total_epochs,
                engine.sleep_cycles(),
                engine.retention_rollbacks(),
                accum.quarantine_expired_total,
                engine.memory().embedding_row_count(),
                engine.memory().quarantined_count(),
                mean_so_far,
                cur_rss
            );
            next_log_at = next_log_at.saturating_add(cfg.log_every_epochs);
        }
    }

    // Ensure at least one delta frame is written into memory_delta.wal after base snapshot so
    // torn-tail WAL crash recovery is exercised on the real soak directory.
    cursors.update(StudyCursor {
        source_id: "soak_stream".to_string(),
        modality: ModalityId::text(),
        byte_offset: executed.saturating_mul(32),
        record_index: executed,
        items_ingested: executed,
        last_epoch: engine.epoch(),
        completed: true,
    });
    execute_soak_step(
        engine,
        SensoryInput::Utterance {
            lang: en,
            text: "northward is a direction".to_string(),
        },
        &mut accum,
        true,
        false,
    )?;
    let final_save = save_incremental_session(
        engine,
        &cfg.checkpoint_dir,
        Some(&cursors),
        &cfg.wal_config,
    )?;
    if final_save.delta_stats.compacted {
        compact_ms_list.push(final_save.delta_stats.write_ms);
    } else {
        delta_ms_list.push(final_save.delta_stats.write_ms);
    }

    let wal_path = IncrementalMemoryStore::wal_path(&cfg.checkpoint_dir);
    if !wal_path.is_file() {
        execute_soak_step(engine, SensoryInput::Idle, &mut accum, false, false)?;
        let extra_save = save_incremental_session(
            engine,
            &cfg.checkpoint_dir,
            Some(&cursors),
            &cfg.wal_config,
        )?;
        if !extra_save.delta_stats.compacted {
            delta_ms_list.push(extra_save.delta_stats.write_ms);
        }
    }
    if wal_path.is_file() {
        let mut f = OpenOptions::new()
            .append(true)
            .open(&wal_path)
            .map_err(|e| WorkspaceError::Store(format!("failed opening soak WAL: {e}")))?;
        f.write_all(b"NMW1\x14\x00\x00\x00corrupt_tail_test")
            .map_err(|e| WorkspaceError::Store(format!("failed appending torn WAL bytes: {e}")))?;
    }

    let (reloaded_mem, wal_report) = IncrementalMemoryStore::load_with_wal(&cfg.checkpoint_dir)?;
    let reload_session_ok = load_live_session(&cfg.checkpoint_dir)?.is_some();
    let reload_verified = reload_session_ok
        && reloaded_mem.concept_count() == engine.memory().concept_count()
        && reloaded_mem.dim() == engine.memory().dim();

    accum.step_latencies.sort_by(|a, b| a.total_cmp(b));
    let mean_step_ms = if accum.step_latencies.is_empty() {
        0.0
    } else {
        accum.step_latencies.iter().sum::<f64>() / (accum.step_latencies.len() as f64)
    };
    let p95_step_ms = if accum.step_latencies.is_empty() {
        0.0
    } else {
        let idx = ((accum.step_latencies.len() as f64) * 0.95).floor() as usize;
        accum.step_latencies[idx.min(accum.step_latencies.len() - 1)]
    };

    let mean_delta_checkpoint_ms = if delta_ms_list.is_empty() {
        0.0
    } else {
        delta_ms_list.iter().sum::<f64>() / (delta_ms_list.len() as f64)
    };
    let max_delta_checkpoint_ms = delta_ms_list.iter().copied().fold(0.0f64, f64::max);
    let mean_compaction_ms = if compact_ms_list.is_empty() {
        0.0
    } else {
        compact_ms_list.iter().sum::<f64>() / (compact_ms_list.len() as f64)
    };

    let rss_end_mib = read_process_rss_mib();
    rss_peak_mib = rss_peak_mib.max(rss_end_mib);
    let vram_end_mib = (engine.vram_index().vram_bytes_estimate() as f64) / (1024.0 * 1024.0);

    Ok(SoakReport {
        total_epochs_executed: executed,
        elapsed_secs: t_start.elapsed().as_secs_f64(),
        sleep_cycles: engine.sleep_cycles(),
        rollbacks: engine.retention_rollbacks(),
        synthetic_drift_rollback_verified: accum.synthetic_drift_rollback_verified,
        concepts_start,
        concepts_peak: accum.concepts_peak,
        concepts_end: engine.memory().concept_count(),
        embedding_rows_start,
        embedding_rows_peak: accum.embedding_rows_peak,
        embedding_rows_end: engine.memory().embedding_row_count(),
        free_rows_end: engine.memory().free_row_count(),
        quarantined_end: engine.memory().quarantined_count(),
        quarantine_expired_total: accum.quarantine_expired_total,
        quarantine_promoted_total: accum.quarantine_promoted_total,
        max_synapse_degree: engine.memory().max_synapse_degree(),
        rss_start_mib,
        rss_peak_mib,
        rss_end_mib,
        vram_start_mib,
        vram_end_mib,
        energy_min: if accum.energy_min.is_finite() {
            accum.energy_min
        } else {
            0.0
        },
        energy_max: if accum.energy_max.is_finite() {
            accum.energy_max
        } else {
            0.0
        },
        mean_step_ms,
        p95_step_ms,
        delta_checkpoint_count: delta_ms_list.len(),
        mean_delta_checkpoint_ms,
        max_delta_checkpoint_ms,
        compaction_count: compact_ms_list.len(),
        mean_compaction_ms,
        wal_recovery_replayed_frames: wal_report.replayed_frames,
        wal_truncated_tail_recovered: wal_report.truncated_tail_recovered,
        reload_verified,
        zero_nan_or_inf: accum.zero_nan_or_inf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;
    use neuroaxis_core::SemanticCategory;
    use neuroaxis_memory::{AssociativeMemory, seed_english_lexicon};

    use crate::model::{WorkspaceConfig, WorkspaceModel};

    #[test]
    fn sleep_retention_gate_rolls_back_synthetic_drift_without_degrading_baseline() {
        let device = Device::flex();
        device.seed(42);
        let config = WorkspaceConfig::default();
        let mem = seed_english_lexicon(config.dim);
        let model = WorkspaceModel::new(&config, &device);
        let mut engine = CognitiveEngine::new(model, mem, config, device);
        let en = LanguageTag::en();

        engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "the traveler walked toward beach".to_string(),
            })
            .expect("warm epoch");

        engine.inject_synthetic_sleep_drift_once();
        let mut saw_rollback = false;
        for _ in 0..12 {
            let t = engine.step(SensoryInput::Idle).expect("idle sleep");
            if t.actions.iter().any(|a| {
                matches!(
                    a,
                    CognitiveAction::SleepRetentionCheck {
                        passed: false,
                        rolled_back: true,
                        ..
                    }
                )
            }) {
                saw_rollback = true;
            }
        }
        assert!(saw_rollback, "expected SleepRetentionCheck rollback");
        assert_eq!(engine.retention_rollbacks(), 1);
        assert!(engine.policy().precision_gamma() > 0.0);

        // Next clean sleep must pass without rolling back.
        let mut passed_clean = false;
        for _ in 0..25 {
            let t = engine.step(SensoryInput::Idle).expect("clean sleep");
            if t.actions.iter().any(|a| {
                matches!(
                    a,
                    CognitiveAction::SleepRetentionCheck {
                        passed: true,
                        rolled_back: false,
                        ..
                    }
                )
            }) {
                passed_clean = true;
            }
        }
        assert!(passed_clean, "expected subsequent clean sleep to pass retention gate");
    }

    #[test]
    fn quarantine_sweeps_noise_flood_and_keeps_vram_rows_bounded() {
        let device = Device::flex();
        device.seed(7);
        let config = WorkspaceConfig::default();
        let mem = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(WorkspaceModel::new(&config, &device), mem, config, device);
        let en = LanguageTag::en();

        let base_rows = engine.memory().embedding_row_count();
        for i in 0..24u32 {
            engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: format!("she saw deadbeef{i:04x} quickly"),
                })
                .expect("noise flood");
        }
        assert!(engine.memory().quarantined_count() >= 20);

        // Sleep sweep expires all 24 noise hashes and frees their VRAM rows.
        for _ in 0..12 {
            engine.step(SensoryInput::Idle).expect("sleep 1");
        }
        assert!(engine.memory().free_row_count() >= 20);

        let peak_rows = engine.memory().embedding_row_count();
        // Inject second wave of 16 noises -> must reuse freed rows cleanly without growing embedding_rows!
        for i in 0..16u32 {
            engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: format!("notice cafe{i:04x} near river"),
                })
                .expect("noise wave 2");
        }
        assert_eq!(engine.memory().embedding_row_count(), peak_rows);
        assert!(peak_rows <= base_rows + 28);
    }

    #[test]
    fn incremental_session_checkpoint_and_wal_recovery_roundtrip() {
        let dir = std::env::temp_dir().join(format!("neuroaxis_inc_sess_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let device = Device::flex();
        device.seed(99);
        let config = WorkspaceConfig::default();
        let mem = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(WorkspaceModel::new(&config, &device), mem, config, device);
        let en = LanguageTag::en();

        let wal_cfg = WalConfig {
            max_wal_frames: 8,
            max_wal_bytes: 1024 * 1024,
        };
        let rep0 = save_incremental_session(&mut engine, &dir, None, &wal_cfg).expect("base save");
        assert!(rep0.delta_stats.compacted);

        engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "she walked toward zentrix_city".to_string(),
            })
            .expect("learn zentrix_city");
        let rep1 = save_incremental_session(&mut engine, &dir, None, &wal_cfg).expect("delta 1");
        assert!(!rep1.delta_stats.compacted);

        let (reloaded, _) = load_live_session(&dir).expect("load").expect("present");
        let hits = reloaded.resolve_lexeme(&en, "zentrix_city");
        assert!(!hits.is_empty());
        let cid = hits[0].0;
        assert_eq!(
            reloaded.concept(cid).map(|c| c.category),
            Some(SemanticCategory::Location)
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn short_soak_campaign_passes_all_stability_invariants() {
        let dir = std::env::temp_dir().join(format!("neuroaxis_short_soak_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let device = Device::flex();
        device.seed(123);
        let config = WorkspaceConfig::default();
        let mem: AssociativeMemory = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(WorkspaceModel::new(&config, &device), mem, config, device);

        let soak_cfg = SoakConfig {
            total_epochs: 360,
            sleep_every_epochs: 70,
            noise_every_epochs: 10,
            perceptual_every_epochs: 25,
            checkpoint_dir: dir.clone(),
            inject_drift_at_sleep: Some(2),
            log_every_epochs: 0,
            wal_config: WalConfig {
                max_wal_frames: 16,
                max_wal_bytes: 2 * 1024 * 1024,
            },
        };

        let rep = run_soak_campaign(&mut engine, &soak_cfg).expect("short soak succeeds");
        let _ = fs::remove_dir_all(&dir);

        assert!(rep.total_epochs_executed >= 360);
        assert!(rep.sleep_cycles >= 3);
        assert!(rep.zero_nan_or_inf);
        assert!(rep.synthetic_drift_rollback_verified);
        assert_eq!(rep.rollbacks, 1);
        assert!(rep.quarantine_expired_total >= 5);
        assert!(rep.wal_truncated_tail_recovered);
        assert!(rep.reload_verified);
        assert!(rep.max_synapse_degree <= 48);
    }
}
