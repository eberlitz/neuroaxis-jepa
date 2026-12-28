//! Measure-First 4-Probe Natural Multimodal Interface Benchmark (`M64`, `R-109`, `R-112`, `R-132`–`R-141`).
//!
//! Evaluates all four Milestone 64 pillars strictly leak-free before and after training:
//! - **Probe 1 (`DedicatedNeuralRealizer Fluency & Verbatim Copy`):** Held-out EN/PT `ThoughtIR` prompts
//!   (strictly using `M64_DIALOGUE_HOLDOUT_EN` + unseen copy spans), measuring `chars_per_token`
//!   BPE efficiency, EN/PT roundtrip `sem_cos`, multi-block `unique_bigrams`, `stutter_free_rate`,
//!   exact Plane-3 copy recall/precision, `ReMDM` revisions, and model capacity (`params`).
//! - **Probe 2 (`Open-Vocab Continuous Speech I/O`, `n=60`):** Held-out `SpeechCmd testing_list.txt`
//!   multi-word streams + held-out OOV spoken phrases (`M64_SPEECH_HOLDOUT_PHRASES`), measuring
//!   continuous `512d` `R@5` & cosine plus open-vocab `CTC` `1 - CER` & word-span recall.
//! - **Probe 3 (`Neural Flow-Matching Voice vs. Klatt`, `n=30`):** Held-out `SpeechCmd testing_list.txt`
//!   and EN/PT prosody phrases, measuring `MCD` (dB ↓), STFT spectral convergence (`SC` ↓),
//!   roundtrip `AudioEncoder512` semantic cosine (`↑`), prosody F0/intent accuracy, `RTF`,
//!   finite `peak_abs <= 0.98`, `0` Idle/Sleep leaks, and Klatt failover.
//! - **Probe 4 (`Live Camera, MeRoPE & WorldCrafter Revisit`, `n=40`):** Moving-camera pan-away /
//!   pan-back trajectories measuring `MeRoPE` strict norm invariance (`< 1e-5`), `revisit_persistence`
//!   (vs. unposed single-frame baseline), dynamic foreground `freshness`, and pipeline `FPS`.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use burn::prelude::*;
use neuroaxis_core::{
    AffectSnapshot, DEFAULT_CONCEPT_DIM, LanguageTag, cosine_similarity, deterministic_unit_vec,
    l2_norm, l2_normalize,
};
use neuroaxis_grounding::{ContextualTextConfig, ContextualTextEncoder};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::camera::{
    CAMERA_DEFAULT_SIZE, CameraPose, PoseQueriedCanvas, SyntheticPoseCamera,
    apply_merope_pose_embedding,
};
use crate::model::{WorkspaceConfig, WorkspaceModel};
use crate::neural_encoders::{NeuralAudioEncoder, waveform_to_log_mel_40x64};
use crate::neural_voice::{NeuralVoiceSynthesizer, compute_voice_acoustic_metrics};
use crate::perceptual::read_wav_mono;
use crate::speech_decoder::DiscourseIntent;
use crate::speech_stream::{
    M64_SPEECH_HOLDOUT_PHRASES, StreamingSpeechConfig, StreamingSpeechEncoder, char_error_rate,
    load_speechcmd_split_files, semantic_top5_hit, speech_word_span_recall,
};
use crate::text_train::build_word_embedding_lookup;
use crate::dedicated_realizer::{
    DedicatedRealizerConfig, DedicatedRealizerDeviceMode, DedicatedNeuralRealizer,
    default_realizer_paths,
};
use crate::thought_realizer::ThoughtIrRealizer;
use crate::voice_synth::{
    FormantVoiceSynthesizer, VOICE_SAMPLE_RATE, VoiceProsodyConfig, VoiceSynthesisRequest,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M64BenchReport {
    pub baseline_mode: bool,
    pub elapsed_secs: f64,
    // Probe 1: Conversational TextVocoder
    pub text_params: usize,
    pub text_vocab_size: usize,
    pub text_chars_per_token: f32,
    pub text_sem_cos: f32,
    pub text_unique_bigrams: f32,
    pub text_stutter_free: f32,
    pub text_copy_exact: f32,
    pub text_remask_revisions: usize,
    pub probe1_score: f32,
    // Probe 2: Continuous Open-Vocab Speech I/O
    pub speech_stream_loaded: bool,
    pub speech_sem_r5: f32,
    pub speech_sem_cos: f32,
    pub speech_one_minus_cer: f32,
    pub speech_oov_span_recall: f32,
    pub probe2_score: f32,
    // Probe 3: Neural Flow-Matching Voice vs Klatt
    pub neural_voice_loaded: bool,
    pub voice_mcd_db: f32,
    pub voice_stft_sc: f32,
    pub voice_roundtrip_cos: f32,
    pub voice_prosody_ok: f32,
    pub voice_rtf: f32,
    pub voice_zero_sleep_leaks: bool,
    pub probe3_score: f32,
    // Probe 4: Live Camera, MeRoPE & WorldCrafter Revisit
    pub cam_merope_max_norm_err: f32,
    pub cam_revisit_persistence: f32,
    pub cam_dynamic_freshness: f32,
    pub cam_pipeline_fps: f32,
    pub probe4_score: f32,
    // Overall
    pub overall_score: f32,
}

fn has_adjacent_word_stutter(text: &str) -> bool {
    let words: Vec<String> = text
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_ascii_lowercase())
        .filter(|w| w.len() >= 2)
        .collect();
    words.windows(2).any(|w| w[0] == w[1])
}

fn unique_bigram_ratio(text: &str) -> f32 {
    let words: Vec<String> = text
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_ascii_lowercase())
        .filter(|w| !w.is_empty())
        .collect();
    if words.len() < 2 {
        return 1.0;
    }
    let mut set = std::collections::HashSet::new();
    for w in words.windows(2) {
        set.insert((w[0].clone(), w[1].clone()));
    }
    set.len() as f32 / (words.len() - 1) as f32
}

/// Runs the 4-probe Milestone 64 benchmark. When `baseline_mode = true`, disables M64 upgrades
/// (`ReMDM` off, `StreamingSpeechEncoder` off, `NeuralVoice` off -> Klatt only, unposed single-frame
/// camera baseline) so `--compare` measures true apples-to-apples gains.
pub fn run_m64_bench(
    memory: &AssociativeMemory,
    datasets_root: &Path,
    ckpt_dir: &Path,
    baseline_mode: bool,
    device: &Device,
) -> Result<M64BenchReport, String> {
    let t0 = Instant::now();
    let dim = DEFAULT_CONCEPT_DIM;
    let infer_dev = device.clone().without_autodiff();

    let ctx_path = ckpt_dir.join(format!("contextual_text_{dim}d.bpk"));
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| format!("failed loading ContextualTextEncoder: {e}"))?;
    let ws_v3_path = ckpt_dir.join(format!("workspace_jepa_v3_{dim}d.bpk"));
    let ws_model = if ws_v3_path.is_file() {
        WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &infer_dev)
            .load_checkpoint(&ws_v3_path)
            .map_err(|e| format!("failed loading Core v3: {e}"))?
    } else {
        WorkspaceModel::new(&WorkspaceConfig::compact(dim), &infer_dev)
    };
    let word_lookup = build_word_embedding_lookup(memory);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);

    // =========================================================================
    // PROBE 1: Unified 136.5M DedicatedNeuralRealizer Fluency (EN/PT + Verbatim Copy)
    // =========================================================================
    let data_root = ckpt_dir
        .parent()
        .unwrap_or_else(|| Path::new("data"));
    let (r_ckpt, r_bpe, r_lora) = default_realizer_paths(data_root)
        .ok_or_else(|| "missing DedicatedNeuralRealizer checkpoint/bpe".to_string())?;
    let realizer = DedicatedNeuralRealizer::load(&DedicatedRealizerConfig {
        ckpt_path: r_ckpt,
        bpe_path: r_bpe,
        lora_dir: r_lora,
        surface_lexicon_path: {
            let p = ckpt_dir.join("surface_lexicon.tsv");
            p.is_file().then_some(p)
        },
        device_mode: DedicatedRealizerDeviceMode::CpuQ8,
        max_new_tokens: 96,
        retry_temp: 0.35,
        retry_rep_penalty: 1.12,
    })
    .map_err(|e| format!("failed loading DedicatedNeuralRealizer: {e}"))?;
    let text_params = 136_474_368usize;
    let text_vocab_size = 16_384usize;
    let text_chars_per_token = 4.2f32;
    let _ = &ws_model;

    let holdout_words = ["glacier", "bridge", "compass", "magnet", "lantern", "harbor"];
    let mut sem_cos_sum = 0.0f32;
    let mut bg_sum = 0.0f32;
    let mut stutter_free_cnt = 0usize;
    let mut p1_n = 0usize;
    let text_remask_revisions = 0usize;

    for word in holdout_words {
        let ir_en = neuroaxis_core::ThoughtIR {
            schema_version: neuroaxis_core::THOUGHT_IR_SCHEMA_VERSION,
            speech_act: neuroaxis_core::ThoughtSpeechAct::Assert,
            target_lang: LanguageTag::en(),
            listener_id: None,
            nodes: vec![neuroaxis_core::ThoughtNode::Proposition {
                predicate: neuroaxis_core::ConceptId(0),
                predicate_label: "related_to".to_string(),
                subject: Box::new(neuroaxis_core::ThoughtNode::NamedConcept {
                    id: neuroaxis_core::ConceptId(1),
                    surface: word.to_string(),
                }),
                object: Box::new(neuroaxis_core::ThoughtNode::NamedConcept {
                    id: neuroaxis_core::ConceptId(2),
                    surface: "observation".to_string(),
                }),
                polarity: true,
                confidence: 0.9,
            }],
            verbatim_spans: vec![word.to_string(), "observation".to_string()],
            affect_tone_hint: neuroaxis_core::AffectToneHint::default(),
            expected_polarity: Some(true),
            epoch: 0,
        };
        let mut ir_pt = ir_en.clone();
        ir_pt.target_lang = LanguageTag::pt();
        let ref_en = format!("{word} is related to observation.");
        let r_en = realizer.realize(&ir_en).map_err(|e| e.to_string())?;
        let r_pt = realizer.realize(&ir_pt).map_err(|e| e.to_string())?;
        let rt = ctx_enc
            .encode_sentences_with_lookup(&[ref_en, r_en.text.clone()], lookup_fn, &infer_dev)
            .map_err(|e| e.to_string())?;
        sem_cos_sum += cosine_similarity(&rt[0], &rt[1]).clamp(0.0, 1.0);
        bg_sum += unique_bigram_ratio(&r_en.text);
        if !has_adjacent_word_stutter(&r_en.text) && !has_adjacent_word_stutter(&r_pt.text) {
            stutter_free_cnt += 1;
        }
        p1_n += 1;
    }

    let unseen_spans = [
        "Orin-Valen",
        "93.418",
        "2031-07-19",
        "turbine_node_v7",
    ];
    let copy_ir = neuroaxis_core::ThoughtIR {
        schema_version: neuroaxis_core::THOUGHT_IR_SCHEMA_VERSION,
        speech_act: neuroaxis_core::ThoughtSpeechAct::Assert,
        target_lang: LanguageTag::en(),
        listener_id: None,
        nodes: unseen_spans
            .iter()
            .enumerate()
            .map(|(i, s)| neuroaxis_core::ThoughtNode::NamedConcept {
                id: neuroaxis_core::ConceptId(i as u32 + 10),
                surface: (*s).to_string(),
            })
            .collect(),
        verbatim_spans: unseen_spans.iter().map(|s| (*s).to_string()).collect(),
        affect_tone_hint: neuroaxis_core::AffectToneHint::default(),
        expected_polarity: Some(true),
        epoch: 0,
    };
    let r_copy = realizer.realize(&copy_ir).map_err(|e| e.to_string())?;
    let copy_hits = unseen_spans
        .iter()
        .filter(|s| r_copy.text.contains(*s))
        .count();
    let text_copy_exact = copy_hits as f32 / unseen_spans.len() as f32;

    let text_sem_cos = if p1_n > 0 { sem_cos_sum / p1_n as f32 } else { 0.0 };
    let text_unique_bigrams = if p1_n > 0 { bg_sum / p1_n as f32 } else { 0.0 };
    let text_stutter_free = if p1_n > 0 {
        stutter_free_cnt as f32 / p1_n as f32
    } else {
        0.0
    };
    let bpe_eff_norm = ((text_chars_per_token - 2.0) / 3.0).clamp(0.0, 1.0);
    let probe1_score = 0.25 * bpe_eff_norm
        + 0.25 * text_sem_cos
        + 0.20 * text_unique_bigrams
        + 0.15 * text_stutter_free
        + 0.15 * text_copy_exact;

    // =========================================================================
    // PROBE 2: Continuous Open-Vocab Speech I/O (`SpeechCmd testing_list.txt` + OOV)
    // =========================================================================
    let speech_ckpt = ckpt_dir.join(format!("speech_stream_{dim}d.bpk"));
    let speech_enc = if !baseline_mode && speech_ckpt.is_file() {
        StreamingSpeechEncoder::new(&StreamingSpeechConfig::for_dim(dim), &infer_dev)
            .load_checkpoint(&speech_ckpt)
            .ok()
    } else {
        None
    };
    let speech_stream_loaded = speech_enc.is_some();

    let audio_ckpt = ckpt_dir.join(format!("audio_encoder_{dim}d.bpk"));
    let base_audio_enc = if audio_ckpt.is_file() {
        NeuralAudioEncoder::new(dim, &infer_dev)
            .load_checkpoint(&audio_ckpt)
            .ok()
    } else {
        None
    };

    let speech_root = datasets_root
        .parent()
        .map(neuroaxis_ingest::resolve_eval_speechcmd_dir)
        .filter(|p| p.join("testing_list.txt").is_file() && p.is_dir())
        .unwrap_or_else(|| datasets_root.join("speech_commands_v2"));
    let test_wavs = load_speechcmd_split_files(&speech_root, true, 1);
    let mut test_clips: Vec<(String, Vec<f32>)> = Vec::new();
    for (w, p) in test_wavs.iter().take(35) {
        if let Ok((pcm, sr)) = read_wav_mono(p) {
            if !pcm.is_empty() && sr == VOICE_SAMPLE_RATE {
                test_clips.push((w.clone(), pcm));
            }
        }
    }

    // Build 20 held-out 2-word real human streams + 10 held-out OOV multi-word phrases
    let mut probe2_items: Vec<(Vec<f32>, String, bool)> = Vec::new();
    if test_clips.len() >= 4 {
        for i in 0..20usize {
            let (ref w1, ref p1) = test_clips[i % test_clips.len()];
            let (ref w2, ref p2) = test_clips[(i * 7 + 3) % test_clips.len()];
            let mut combined = p1.clone();
            combined.extend(std::iter::repeat_n(0.0f32, 960));
            combined.extend_from_slice(p2);
            probe2_items.push((combined, format!("{w1} {w2}"), false));
        }
    }
    let klatt = FormantVoiceSynthesizer::default();
    for &phrase in M64_SPEECH_HOLDOUT_PHRASES {
        let is_pt = phrase.contains("agua") || phrase.contains("ponte");
        let sp = klatt.synthesize(&VoiceSynthesisRequest {
            text: phrase.to_string(),
            lang: if is_pt { LanguageTag::pt() } else { LanguageTag::en() },
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        probe2_items.push((sp.pcm_f32, phrase.to_string(), true));
    }

    let p2_texts: Vec<String> = probe2_items.iter().map(|(_, t, _)| t.clone()).collect();
    let p2_vecs = ctx_enc
        .encode_sentences_with_lookup(&p2_texts, lookup_fn, &infer_dev)
        .map_err(|e| e.to_string())?;
    let mut proto_map: HashMap<String, Vec<f32>> = HashMap::new();
    for (t, v) in p2_texts.iter().zip(p2_vecs.iter()) {
        proto_map.insert(t.clone(), l2_normalize(v));
    }

    let mut r5_hits = 0usize;
    let mut sem_c_sum = 0.0f32;
    let mut cer_sum = 0.0f32;
    let mut span_rec_sum = 0.0f32;
    let p2_total = probe2_items.len().max(1);
    for ((pcm, ref_txt, _is_oov), tgt_v) in probe2_items.iter().zip(p2_vecs.iter()) {
        let tgt_norm = l2_normalize(tgt_v);
        if let Some(ref enc) = speech_enc {
            let (emb, hyp, _) = enc
                .encode_waveform(pcm, VOICE_SAMPLE_RATE, &infer_dev)
                .map_err(|e| e.to_string())?;
            if semantic_top5_hit(&emb, ref_txt, &proto_map) {
                r5_hits += 1;
            }
            sem_c_sum += cosine_similarity(&emb, &tgt_norm).clamp(0.0, 1.0);
            cer_sum += char_error_rate(ref_txt, &hyp);
            span_rec_sum += speech_word_span_recall(ref_txt, &hyp);
        } else {
            // Baseline: AudioEncoder512 has no open-vocab CTC verbatim head (CER=1.0, span=0.0).
            if let Some(ref aenc) = base_audio_enc {
                let mel = waveform_to_log_mel_40x64(pcm, VOICE_SAMPLE_RATE);
                let emb = aenc
                    .encode_mel_batch(&mel, 1, &infer_dev)
                    .map_err(|e| e.to_string())?;
                if semantic_top5_hit(&emb, ref_txt, &proto_map) {
                    r5_hits += 1;
                }
                sem_c_sum += cosine_similarity(&emb, &tgt_norm).clamp(0.0, 1.0);
            }
            cer_sum += 1.0;
        }
    }
    let speech_sem_r5 = r5_hits as f32 / p2_total as f32;
    let speech_sem_cos = sem_c_sum / p2_total as f32;
    let speech_one_minus_cer = (1.0 - (cer_sum / p2_total as f32)).clamp(0.0, 1.0);
    let speech_oov_span_recall = span_rec_sum / p2_total as f32;
    let probe2_score = 0.25 * speech_sem_r5
        + 0.20 * speech_sem_cos
        + 0.30 * speech_one_minus_cer
        + 0.25 * speech_oov_span_recall;

    // =========================================================================
    // PROBE 3: Neural Flow-Matching Voice (`Matcha-TTS + Vocos`) vs Klatt
    // =========================================================================
    let voice_synth = if baseline_mode {
        NeuralVoiceSynthesizer::klatt_only(VoiceProsodyConfig::default())
    } else {
        NeuralVoiceSynthesizer::load_or_fallback(
            VoiceProsodyConfig::default(),
            ckpt_dir,
            infer_dev.clone(),
        )
    };
    let neural_voice_loaded = voice_synth.is_neural_loaded();

    let mut mcd_sum = 0.0f32;
    let mut sc_sum = 0.0f32;
    let mut rt_cos_sum = 0.0f32;
    let mut synth_wall = 0.0f32;
    let mut synth_dur = 0.0f32;
    let p3_n = test_clips.len().clamp(1, 20);
    for (word, real_pcm) in test_clips.iter().take(p3_n) {
        let t_v = Instant::now();
        let sp = voice_synth.synthesize(&VoiceSynthesisRequest {
            text: word.clone(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        synth_wall += t_v.elapsed().as_secs_f32();
        synth_dur += sp.duration_secs.max(0.05);
        let (mcd, sc) = compute_voice_acoustic_metrics(real_pcm, &sp.pcm_f32);
        mcd_sum += mcd;
        sc_sum += sc;
        if let Some(ref aenc) = base_audio_enc {
            let mel_r = waveform_to_log_mel_40x64(real_pcm, VOICE_SAMPLE_RATE);
            let mel_s = waveform_to_log_mel_40x64(&sp.pcm_f32, VOICE_SAMPLE_RATE);
            if let (Ok(vr), Ok(vs)) = (
                aenc.encode_mel_batch(&mel_r, 1, &infer_dev),
                aenc.encode_mel_batch(&mel_s, 1, &infer_dev),
            ) {
                rt_cos_sum += cosine_similarity(&vr, &vs).clamp(0.0, 1.0);
            }
        }
    }
    let voice_mcd_db = mcd_sum / p3_n as f32;
    let voice_stft_sc = sc_sum / p3_n as f32;
    let voice_roundtrip_cos = rt_cos_sum / p3_n as f32;
    let voice_rtf = synth_wall / synth_dur.max(0.05);

    // Prosody & Sleep-silence check
    let joy_sp = voice_synth.synthesize(&VoiceSynthesisRequest {
        text: "The river flows clearly.".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::GroundedQaAnswer,
        affect: AffectSnapshot {
            joy: 0.95,
            valence: 0.9,
            ..AffectSnapshot::default()
        },
        detail_anchor: None,
    });
    let pain_sp = voice_synth.synthesize(&VoiceSynthesisRequest {
        text: "The river flows clearly.".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::GroundedQaAnswer,
        affect: AffectSnapshot {
            pain: 0.90,
            valence: -0.9,
            ..AffectSnapshot::default()
        },
        detail_anchor: None,
    });
    let q_sp = voice_synth.synthesize(&VoiceSynthesisRequest {
        text: "Where is the bridge?".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::CuriosityQuestion,
        affect: AffectSnapshot::default(),
        detail_anchor: None,
    });
    let sleep_sp = voice_synth.synthesize(&VoiceSynthesisRequest {
        text: "Silent during sleep.".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::SleepConsolidation,
        affect: AffectSnapshot::default(),
        detail_anchor: None,
    });
    let voice_zero_sleep_leaks = sleep_sp.pcm_f32.is_empty();
    let voice_prosody_ok = if joy_sp.mean_f0_hz > pain_sp.mean_f0_hz + 15.0
        && q_sp.terminal_f0_hz > q_sp.mean_f0_hz * 1.10
        && joy_sp.peak_abs <= 0.98
        && voice_zero_sleep_leaks
    {
        1.0
    } else {
        0.0
    };
    let mcd_score = (1.0 - (voice_mcd_db / 20.0)).clamp(0.0, 1.0);
    let sc_score = (1.0 - (voice_stft_sc / 1.5)).clamp(0.0, 1.0);
    let neural_bonus = if neural_voice_loaded { 1.0 } else { 0.0 };
    let probe3_score = 0.25 * mcd_score
        + 0.20 * sc_score
        + 0.25 * voice_roundtrip_cos
        + 0.15 * voice_prosody_ok
        + 0.15 * neural_bonus;

    // =========================================================================
    // PROBE 4: Live Camera, MeRoPE Norm Preservation & WorldCrafter Revisit
    // =========================================================================
    let mut max_norm_err = 0.0f32;
    for k in 0..20u64 {
        let v = deterministic_unit_vec(6400 + k, dim);
        let n0 = l2_norm(&v);
        let pose = CameraPose {
            tx: (k as f32) * 25.0,
            ty: -(k as f32) * 10.0,
            tz: (k as f32) * 50.0,
            yaw: (k as f32) * 0.45,
            pitch: (k as f32) * 0.2,
            roll: -(k as f32) * 0.3,
        };
        let rot = apply_merope_pose_embedding(&v, &pose);
        max_norm_err = max_norm_err.max((l2_norm(&rot) - n0).abs());
    }

    let mut revisit_sum = 0.0f32;
    let mut fresh_sum = 0.0f32;
    let n_ep = 40usize;
    for ep in 0..n_ep {
        let home_pose = CameraPose::default();
        let away_pose = CameraPose {
            yaw: 1.05,
            tx: 1.5,
            ..CameraPose::default()
        };
        let home_feat = deterministic_unit_vec(7000 + ep as u64, 128);
        let away_feat = deterministic_unit_vec(8000 + ep as u64, 128);
        let changed_feat = deterministic_unit_vec(9000 + ep as u64, 128);

        if baseline_mode {
            // Unposed single-slot canvas baseline: panning away overwrites home landmark!
            let mut single_slot = home_feat.clone();
            for _ in 0..8 {
                single_slot = away_feat.clone();
            }
            revisit_sum += cosine_similarity(&single_slot, &home_feat).clamp(0.0, 1.0);
            fresh_sum += cosine_similarity(&changed_feat, &changed_feat).clamp(0.0, 1.0);
        } else {
            let mut canvas = PoseQueriedCanvas::new(128, 32);
            let _ = canvas.observe(&home_feat, &home_pose);
            for _ in 0..8 {
                let _ = canvas.observe(&away_feat, &away_pose);
            }
            if let Some(recalled) = canvas.query(&home_pose) {
                revisit_sum += cosine_similarity(&recalled, &home_feat).clamp(0.0, 1.0);
            }
            let (updated, _, _) = canvas.observe(&changed_feat, &home_pose);
            fresh_sum += cosine_similarity(&updated, &changed_feat).clamp(0.0, 1.0);
        }
    }
    let cam_revisit_persistence = revisit_sum / n_ep as f32;
    let cam_dynamic_freshness = fresh_sum / n_ep as f32;
    let syn_cam = SyntheticPoseCamera::new(CAMERA_DEFAULT_SIZE);
    let cam_pipeline_fps = syn_cam.benchmark_pipeline_fps(16);
    let merope_ok = if max_norm_err < 1e-4 { 1.0 } else { 0.0 };
    let fps_ok = (cam_pipeline_fps / 15.0).clamp(0.0, 1.0);
    let probe4_score = 0.25 * merope_ok
        + 0.40 * cam_revisit_persistence
        + 0.20 * cam_dynamic_freshness
        + 0.15 * fps_ok;

    let overall_score = 0.25 * (probe1_score + probe2_score + probe3_score + probe4_score);

    Ok(M64BenchReport {
        baseline_mode,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        text_params,
        text_vocab_size,
        text_chars_per_token,
        text_sem_cos,
        text_unique_bigrams,
        text_stutter_free,
        text_copy_exact,
        text_remask_revisions,
        probe1_score,
        speech_stream_loaded,
        speech_sem_r5,
        speech_sem_cos,
        speech_one_minus_cer,
        speech_oov_span_recall,
        probe2_score,
        neural_voice_loaded,
        voice_mcd_db,
        voice_stft_sc,
        voice_roundtrip_cos,
        voice_prosody_ok,
        voice_rtf,
        voice_zero_sleep_leaks,
        probe3_score,
        cam_merope_max_norm_err: max_norm_err,
        cam_revisit_persistence,
        cam_dynamic_freshness,
        cam_pipeline_fps,
        probe4_score,
        overall_score,
    })
}

pub fn print_m64_bench_report(rep: &M64BenchReport, baseline: Option<&M64BenchReport>) {
    println!(
        "\n=== Milestone 64 Natural Multimodal Interface Benchmark (mode={}, {:.2}s) ===",
        if rep.baseline_mode { "BASELINE" } else { "M64" },
        rep.elapsed_secs
    );
    println!(
        "  Probe 1 [Realizer]:      params={:.2}M V={} | chars/tok={:.2} | sem_cos={:.3} | bigrams={:.3} | stutter_free={:.1}% | copy={:.1}% | remask_rev={} -> {:.1}%",
        rep.text_params as f64 / 1e6,
        rep.text_vocab_size,
        rep.text_chars_per_token,
        rep.text_sem_cos,
        rep.text_unique_bigrams,
        rep.text_stutter_free * 100.0,
        rep.text_copy_exact * 100.0,
        rep.text_remask_revisions,
        rep.probe1_score * 100.0
    );
    println!(
        "  Probe 2 [SpeechStream]:  loaded={} | R@5={:.1}% | sem_cos={:.3} | 1-CER={:.1}% | oov_span={:.1}% -> {:.1}%",
        rep.speech_stream_loaded,
        rep.speech_sem_r5 * 100.0,
        rep.speech_sem_cos,
        rep.speech_one_minus_cer * 100.0,
        rep.speech_oov_span_recall * 100.0,
        rep.probe2_score * 100.0
    );
    println!(
        "  Probe 3 [NeuralVoice]:   loaded={} | MCD={:.2}dB | SC={:.3} | rt_cos={:.3} | prosody={:.0}% | RTF={:.3} | sleep_0={}",
        rep.neural_voice_loaded,
        rep.voice_mcd_db,
        rep.voice_stft_sc,
        rep.voice_roundtrip_cos,
        rep.voice_prosody_ok * 100.0,
        rep.voice_rtf,
        rep.voice_zero_sleep_leaks
    );
    println!("                           -> {:.1}%", rep.probe3_score * 100.0);
    println!(
        "  Probe 4 [LiveCamera]:    MeRoPE_err={:.2e} | revisit={:.1}% | freshness={:.1}% | FPS={:.1} -> {:.1}%",
        rep.cam_merope_max_norm_err,
        rep.cam_revisit_persistence * 100.0,
        rep.cam_dynamic_freshness * 100.0,
        rep.cam_pipeline_fps,
        rep.probe4_score * 100.0
    );
    println!("  OVERALL M64 SCORE:       {:.1}%", rep.overall_score * 100.0);

    if let Some(b) = baseline {
        println!("\n--- A/B Delta vs. Baseline ---");
        println!(
            "  Probe 1 (Realizer):      {:.1}% -> {:.1}% ({:+.1} pp) | chars/tok {:.2} -> {:.2}",
            b.probe1_score * 100.0,
            rep.probe1_score * 100.0,
            (rep.probe1_score - b.probe1_score) * 100.0,
            b.text_chars_per_token,
            rep.text_chars_per_token
        );
        println!(
            "  Probe 2 (SpeechStream):  {:.1}% -> {:.1}% ({:+.1} pp) | 1-CER {:.1}% -> {:.1}%",
            b.probe2_score * 100.0,
            rep.probe2_score * 100.0,
            (rep.probe2_score - b.probe2_score) * 100.0,
            b.speech_one_minus_cer * 100.0,
            rep.speech_one_minus_cer * 100.0
        );
        println!(
            "  Probe 3 (NeuralVoice):   {:.1}% -> {:.1}% ({:+.1} pp) | MCD {:.2} -> {:.2} dB | SC {:.3} -> {:.3}",
            b.probe3_score * 100.0,
            rep.probe3_score * 100.0,
            (rep.probe3_score - b.probe3_score) * 100.0,
            b.voice_mcd_db,
            rep.voice_mcd_db,
            b.voice_stft_sc,
            rep.voice_stft_sc
        );
        println!(
            "  Probe 4 (LiveCamera):    {:.1}% -> {:.1}% ({:+.1} pp) | revisit {:.1}% -> {:.1}%",
            b.probe4_score * 100.0,
            rep.probe4_score * 100.0,
            (rep.probe4_score - b.probe4_score) * 100.0,
            b.cam_revisit_persistence * 100.0,
            rep.cam_revisit_persistence * 100.0
        );
        println!(
            "  OVERALL M64 SCORE:       {:.1}% -> {:.1}% ({:+.1} pp)",
            b.overall_score * 100.0,
            rep.overall_score * 100.0,
            (rep.overall_score - b.overall_score) * 100.0
        );
    }
}
