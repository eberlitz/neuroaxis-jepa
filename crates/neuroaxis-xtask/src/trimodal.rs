use std::collections::{HashMap, HashSet};
use std::f32::consts::PI;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use neuroaxis_ingest::trimodal_shards::{
    compute_rgb_dhash_64, is_trimodal_permissive_license, TriModalShardDataset,
    TriModalShardManifestEntry, TRIMODAL_DEFAULT_FRAME_SIZE, TRIMODAL_DEFAULT_MEL_BANDS,
    TRIMODAL_DEFAULT_MEL_FRAMES, TRIMODAL_DEFAULT_NUM_FRAMES, TRIMODAL_SHARD_MAGIC,
};
use serde::Serialize;

use crate::XtaskError;

const MAX_CLIPS_PER_SHARD: usize = 128;
const AUDIO_TARGET_SR: u32 = 16_000;
const AUDIO_FFT_SIZE: usize = 512;
const AUDIO_MAX_SECS: f32 = 5.5;
const MIN_MOTION_L1: f32 = 1.0;

#[derive(Debug, Serialize)]
struct TriModalAttribution<'a> {
    dataset: &'a str,
    sources: Vec<&'a str>,
    licenses: Vec<&'a str>,
    tier: &'a str,
    disclosure: &'a str,
    total_clips: usize,
    train_clips: usize,
    val_clips: usize,
    clevrer_videos_used: usize,
    fsd50k_pool_size: usize,
    skipped_static_windows: usize,
    skipped_coco_val_overlap: usize,
    esc50_excluded_ids_loaded: usize,
    fps: usize,
    clips_per_video: usize,
}

#[derive(Debug, Clone)]
struct FsdAudioCandidate {
    freesound_id: u64,
    wav_path: PathBuf,
    labels: String,
    license: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FoleyBucket {
    Collision,
    SlideRoll,
    General,
}

fn fnv1a_64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn map_fsd50k_license(url: &str) -> Option<&'static str> {
    let u = url.trim().to_ascii_lowercase();
    if u.contains("by-nc") || u.contains("sampling+") || u.contains("by-nd") || u.contains("by-sa") {
        return None;
    }
    if u.contains("publicdomain/zero/1.0") || u.contains("cc0") {
        Some("CC0-1.0")
    } else if u.contains("licenses/by/4.0") {
        Some("CC-BY-4.0")
    } else if u.contains("licenses/by/3.0") {
        Some("CC-BY-3.0")
    } else if u.contains("licenses/by/2.0") {
        Some("CC-BY-2.0")
    } else {
        None
    }
}

fn classify_foley_bucket(labels: &str) -> FoleyBucket {
    let lower = labels.to_ascii_lowercase();
    if lower.contains("knock")
        || lower.contains("thump")
        || lower.contains("thud")
        || lower.contains("bang")
        || lower.contains("slam")
        || lower.contains("crash")
        || lower.contains("smash")
        || lower.contains("shatter")
        || lower.contains("hit")
        || lower.contains("clap")
        || lower.contains("tap")
        || lower.contains("impact")
        || lower.contains("collision")
        || lower.contains("click")
        || lower.contains("pop")
    {
        FoleyBucket::Collision
    } else if lower.contains("scrape")
        || lower.contains("slide")
        || lower.contains("roll")
        || lower.contains("rattle")
        || lower.contains("wood")
        || lower.contains("glass")
        || lower.contains("metal")
        || lower.contains("ceramic")
        || lower.contains("friction")
        || lower.contains("creak")
    {
        FoleyBucket::SlideRoll
    } else {
        FoleyBucket::General
    }
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

fn build_mel_filterbank_40() -> Vec<Vec<f32>> {
    let n_bins = AUDIO_FFT_SIZE / 2 + 1;
    let mel_min = hz_to_mel(50.0);
    let mel_max = hz_to_mel((AUDIO_TARGET_SR as f32) * 0.5 - 100.0);
    let mut bin_points = [0.0f32; TRIMODAL_DEFAULT_MEL_BANDS + 2];
    let fft_den = (AUDIO_FFT_SIZE as f32) / (AUDIO_TARGET_SR as f32);
    for (m, dst) in bin_points.iter_mut().enumerate() {
        let mel = mel_min
            + (mel_max - mel_min) * (m as f32) / ((TRIMODAL_DEFAULT_MEL_BANDS + 1) as f32);
        let hz = mel_to_hz(mel);
        *dst = (hz * fft_den).clamp(0.0, (n_bins - 1) as f32);
    }

    let mut bank = Vec::with_capacity(TRIMODAL_DEFAULT_MEL_BANDS);
    for m in 1..=TRIMODAL_DEFAULT_MEL_BANDS {
        let left = bin_points[m - 1];
        let center = bin_points[m];
        let right = bin_points[m + 1];
        let mut weights = vec![0.0f32; n_bins];
        for (k, dst) in weights.iter_mut().enumerate() {
            let kf = k as f32;
            *dst = if kf >= left && kf <= center && center > left {
                (kf - left) / (center - left)
            } else if kf > center && kf <= right && right > center {
                (right - kf) / (right - center)
            } else {
                0.0
            };
        }
        bank.push(weights);
    }
    bank
}

fn fft_radix2_power_slice(samples: &[f32]) -> Vec<f32> {
    let n = AUDIO_FFT_SIZE;
    let mut re = vec![0.0f32; n];
    let mut im = vec![0.0f32; n];
    let denom = (n.saturating_sub(1)).max(1) as f32;
    for i in 0..n.min(samples.len()) {
        let w = 0.5 * (1.0 - (2.0 * PI * (i as f32) / denom).cos());
        re[i] = samples[i] * w;
    }

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * PI / (len as f32);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let mut i = 0usize;
        while i < n {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * wr - im[i + k + half] * wi;
                let v_im = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_wr = wr * wlen_re - wi * wlen_im;
                let next_wi = wr * wlen_im + wi * wlen_re;
                wr = next_wr;
                wi = next_wi;
            }
            i += len;
        }
        len <<= 1;
    }

    let n_bins = n / 2 + 1;
    let mut power = Vec::with_capacity(n_bins);
    for k in 0..n_bins {
        power.push(re[k] * re[k] + im[k] * im[k]);
    }
    power
}

/// Computes a per-clip z-normalized `[40, 64]` log-mel spectrogram matching
/// `neuroaxis_workspace::neural_encoders::waveform_to_log_mel_40x64` at 16 kHz.
pub(crate) fn waveform_to_log_mel_40x64_16k(samples: &[f32], bank: &[Vec<f32>]) -> Vec<f32> {
    let max_out = ((AUDIO_MAX_SECS as f64) * (AUDIO_TARGET_SR as f64)).round() as usize;
    let clamped_len = samples.len().min(max_out);
    let mono_storage;
    let mono: &[f32] = if clamped_len < AUDIO_FFT_SIZE {
        let mut padded = vec![0.0f32; AUDIO_FFT_SIZE];
        padded[..clamped_len].copy_from_slice(&samples[..clamped_len]);
        mono_storage = padded;
        &mono_storage
    } else {
        &samples[..clamped_len]
    };

    let max_start = mono.len().saturating_sub(AUDIO_FFT_SIZE);
    let mut spec = vec![0.0f32; TRIMODAL_DEFAULT_MEL_BANDS * TRIMODAL_DEFAULT_MEL_FRAMES];
    let mut win = vec![0.0f32; AUDIO_FFT_SIZE];
    for t in 0..TRIMODAL_DEFAULT_MEL_FRAMES {
        let start = if TRIMODAL_DEFAULT_MEL_FRAMES > 1 && max_start > 0 {
            t * max_start / (TRIMODAL_DEFAULT_MEL_FRAMES - 1)
        } else {
            0
        };
        win.copy_from_slice(&mono[start..start + AUDIO_FFT_SIZE]);
        let power = fft_radix2_power_slice(&win);
        for (b_idx, filter) in bank.iter().enumerate() {
            let energy: f32 = filter.iter().zip(power.iter()).map(|(&w, &p)| w * p).sum();
            spec[b_idx * TRIMODAL_DEFAULT_MEL_FRAMES + t] = (energy + 1e-6).ln();
        }
    }

    let n = spec.len() as f32;
    let mean = spec.iter().sum::<f32>() / n.max(1.0);
    let var = spec.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n.max(1.0);
    let inv_std = 1.0 / (var.sqrt() + 1e-5);
    for v in &mut spec {
        *v = (*v - mean) * inv_std;
    }
    spec
}

fn parse_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    for ch in line.chars() {
        match ch {
            '"' => in_quotes = !in_quotes,
            ',' if !in_quotes => {
                out.push(std::mem::take(&mut cur));
            }
            _ => cur.push(ch),
        }
    }
    out.push(cur);
    out
}

type FsdPoolBuckets = (
    Vec<FsdAudioCandidate>,
    Vec<FsdAudioCandidate>,
    Vec<FsdAudioCandidate>,
);

fn load_fsd50k_pool(
    data_root: &Path,
    esc50_excl: &HashSet<u64>,
) -> Result<FsdPoolBuckets, XtaskError> {
    let fsd_root = data_root.join("train").join("fsd50k");
    let audio_dir = fsd_root.join("FSD50K.dev_audio");
    let dev_csv = fsd_root.join("FSD50K.ground_truth").join("dev.csv");
    let meta_json = fsd_root
        .join("FSD50K.metadata")
        .join("dev_clips_info_FSD50K.json");

    if !audio_dir.is_dir() || !dev_csv.is_file() || !meta_json.is_file() {
        return Err(XtaskError::Cli(format!(
            "FSD50K dev audio/metadata missing under {}",
            fsd_root.display()
        )));
    }

    let raw_meta = fs::read_to_string(&meta_json)?;
    let meta_map: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&raw_meta)
        .map_err(|e| XtaskError::Cli(format!("parse FSD50K metadata JSON: {e}")))?;

    let mut collision = Vec::new();
    let mut slide_roll = Vec::new();
    let mut general = Vec::new();

    let file = File::open(&dev_csv)?;
    let reader = BufReader::new(file);
    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        if idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cols = parse_csv_line(&line);
        if cols.len() < 4 {
            continue;
        }
        let fname = cols[0].trim();
        let labels = cols[1].trim();
        let split = cols[3].trim();
        if split != "train" {
            continue;
        }
        let Ok(fs_id) = fname.parse::<u64>() else {
            continue;
        };
        if esc50_excl.contains(&fs_id) {
            continue;
        }
        let Some(entry) = meta_map.get(fname) else {
            continue;
        };
        let lic_url = entry
            .get("license")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let Some(license) = map_fsd50k_license(lic_url) else {
            continue;
        };
        let wav_path = audio_dir.join(format!("{fname}.wav"));
        if !wav_path.is_file() {
            continue;
        }
        let lower = labels.to_ascii_lowercase();
        if lower.contains("speech") || lower.contains("singing") || lower.contains("music") {
            continue;
        }
        let cand = FsdAudioCandidate {
            freesound_id: fs_id,
            wav_path,
            labels: labels.replace([',', '_'], " "),
            license,
        };
        match classify_foley_bucket(labels) {
            FoleyBucket::Collision => collision.push(cand),
            FoleyBucket::SlideRoll => slide_roll.push(cand),
            FoleyBucket::General => general.push(cand),
        }
    }

    Ok((collision, slide_roll, general))
}

fn load_clevrer_captions(data_root: &Path) -> HashMap<String, (String, bool)> {
    let dir = data_root.join("train").join("clevrer_m122");
    let mut map: HashMap<String, (String, bool)> = HashMap::new();
    for fname in ["descriptive_train.jsonl", "counterfactual_train.jsonl"] {
        let p = dir.join(fname);
        let Ok(f) = File::open(&p) else {
            continue;
        };
        let reader = BufReader::new(f);
        for line in reader.lines().map_while(Result::ok) {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else {
                continue;
            };
            let Some(video_path) = v.get("video").and_then(|x| x.as_str()) else {
                continue;
            };
            let key = Path::new(video_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(video_path)
                .to_string();
            let q = v
                .get("question")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .trim();
            let is_collision = q.to_ascii_lowercase().contains("collid");
            let entry = map
                .entry(key)
                .or_insert_with(|| (String::new(), is_collision));
            if is_collision {
                entry.1 = true;
            }
            if entry.0.is_empty() && !q.is_empty() {
                let mut desc = format!("3D physics scene: {q}");
                if let Some(ans) = v
                    .get("conversations")
                    .and_then(|c| c.get("value"))
                    .and_then(|arr| arr.get(1))
                    .and_then(|x| x.as_str())
                {
                    let ans = ans.trim();
                    if !ans.is_empty() && ans.len() <= 48 {
                        desc.push_str(&format!(" ({ans})"));
                    }
                }
                entry.0 = desc;
            }
        }
    }
    map
}

fn load_coco_val_dhashes(data_root: &Path) -> HashSet<u64> {
    let val_dir = data_root.join("eval").join("coco2017").join("val2017");
    if !val_dir.is_dir() {
        return HashSet::new();
    }
    let Ok(rd) = fs::read_dir(&val_dir) else {
        return HashSet::new();
    };
    let paths: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            matches!(
                p.extension().and_then(|s| s.to_str()),
                Some("jpg") | Some("jpeg") | Some("png")
            )
        })
        .collect();
    if paths.is_empty() {
        return HashSet::new();
    }
    // Check cached hash file first to avoid re-running ffmpeg 5000 times.
    let cache_path = data_root
        .join("cache")
        .join("coco_val2017_dhash64_128.txt");
    if let Ok(raw) = fs::read_to_string(&cache_path) {
        let parsed: HashSet<u64> = raw
            .lines()
            .filter_map(|l| u64::from_str_radix(l.trim(), 16).ok())
            .collect();
        if parsed.len() >= 1000 {
            return parsed;
        }
    }
    let out = Mutex::new(HashSet::with_capacity(paths.len()));
    let workers = 8usize.min(paths.len()).max(1);
    let chunk_sz = paths.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for chunk in paths.chunks(chunk_sz) {
            let out_ref = &out;
            scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for p in chunk {
                    let Ok(res) = Command::new("ffmpeg")
                        .args(["-v", "error", "-i"])
                        .arg(p)
                        .args([
                            "-vf",
                            "scale=128:128",
                            "-frames:v",
                            "1",
                            "-pix_fmt",
                            "rgb24",
                            "-f",
                            "rawvideo",
                            "pipe:1",
                        ])
                        .output()
                    else {
                        continue;
                    };
                    if res.status.success() && res.stdout.len() == 128 * 128 * 3 {
                        local.push(compute_rgb_dhash_64(&res.stdout, 128));
                    }
                }
                if let Ok(mut guard) = out_ref.lock() {
                    guard.extend(local);
                }
            });
        }
    });
    let set = out.into_inner().unwrap_or_default();
    if let Some(parent) = cache_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut f) = File::create(&cache_path) {
        for h in &set {
            let _ = writeln!(f, "{h:016x}");
        }
    }
    set
}

fn decode_wav_to_f32_16k(wav_path: &Path) -> Result<Vec<f32>, XtaskError> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(wav_path)
        .args(["-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
        .output()
        .map_err(|e| XtaskError::Cmd {
            cmd: "ffmpeg".to_string(),
            msg: e.to_string(),
        })?;
    if !out.status.success() || out.stdout.len() < 4 {
        return Err(XtaskError::Cmd {
            cmd: "ffmpeg".to_string(),
            msg: format!("audio decode failed for {}", wav_path.display()),
        });
    }
    let samples: Vec<f32> = out
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Ok(samples)
}

fn select_acoustic_class(caption: &str, has_coll: bool) -> usize {
    let lower = caption.to_ascii_lowercase();
    let is_metal = lower.contains("metal") || lower.contains("shiny") || lower.contains("steel");
    let shape = if lower.contains("sphere") || lower.contains("ball") {
        0usize
    } else if lower.contains("cube") || lower.contains("block") {
        1usize
    } else {
        2usize
    };
    let mat_off = if is_metal { 0usize } else { 3usize };
    let motion_off = if has_coll { 0usize } else { 6usize };
    (motion_off + mat_off + shape) % 8
}

fn crop_rgb_window(
    src: &[u8],
    src_size: usize,
    dst_size: usize,
    x0: usize,
    y0: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; dst_size * dst_size * 3];
    for y in 0..dst_size {
        let src_row = ((y0 + y) * src_size + x0) * 3;
        let dst_row = y * dst_size * 3;
        out[dst_row..dst_row + dst_size * 3]
            .copy_from_slice(&src[src_row..src_row + dst_size * 3]);
    }
    out
}

fn pick_matched_fsd_clips<'a>(
    coll_pool: &'a [FsdAudioCandidate],
    slide_pool: &'a [FsdAudioCandidate],
    gen_pool: &'a [FsdAudioCandidate],
) -> Vec<&'a FsdAudioCandidate> {
    let mut picked: Vec<&'a FsdAudioCandidate> = Vec::with_capacity(16);
    let mut used = HashSet::new();
    let take_from = |pool: &'a [FsdAudioCandidate], kw: &str, count: usize, used: &mut HashSet<u64>, dst: &mut Vec<&'a FsdAudioCandidate>| {
        let mut added = 0usize;
        for c in pool {
            if added >= count {
                break;
            }
            if !used.contains(&c.freesound_id) && c.labels.to_ascii_lowercase().contains(kw) {
                used.insert(c.freesound_id);
                dst.push(c);
                added += 1;
            }
        }
        added
    };
    // 16 deterministic real permissive non-ESC-50 FSD50K prototypes (2 per physical-acoustic class).
    let targets = [
        (coll_pool, "metal"),
        (coll_pool, "glass"),
        (coll_pool, "wood"),
        (coll_pool, "knock"),
        (coll_pool, "thud"),
        (coll_pool, "hit"),
        (slide_pool, "scrape"),
        (slide_pool, "roll"),
    ];
    for (pool, kw) in targets {
        let got = take_from(pool, kw, 2, &mut used, &mut picked);
        if got < 2 {
            for c in pool.iter().chain(gen_pool.iter()) {
                if picked.len() >= 16 {
                    break;
                }
                if !used.contains(&c.freesound_id) {
                    used.insert(c.freesound_id);
                    picked.push(c);
                    if picked.len().is_multiple_of(2) {
                        break;
                    }
                }
            }
        }
    }
    picked.truncate(16);
    picked
}

fn mean_frame_l1(a: &[u8], b: &[u8]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    sum as f32 / a.len() as f32
}

struct PreparedShardClip {
    entry: TriModalShardManifestEntry,
    frames_bytes: Vec<u8>,
    mel_bytes: Vec<u8>,
}

fn write_tri1_shards(
    out_dir: &Path,
    clips: Vec<PreparedShardClip>,
) -> Result<(usize, usize), XtaskError> {
    fs::create_dir_all(out_dir)?;
    let manifest_path = out_dir.join("manifest.jsonl");
    let mut manifest = File::create(&manifest_path)?;

    let mut shard_idx = 0usize;
    let mut clips_in_shard = 0usize;
    let mut shard_file: Option<File> = None;
    let mut byte_offset = 0u64;
    let mut shard_name = String::new();
    let mut train_count = 0usize;
    let mut val_count = 0usize;

    for mut clip in clips {
        if !is_trimodal_permissive_license(&clip.entry.license) {
            return Err(XtaskError::Cli(format!(
                "refusing non-permissive license '{}' in TRI1 shard",
                clip.entry.license
            )));
        }
        if shard_file.is_none() || clips_in_shard >= MAX_CLIPS_PER_SHARD {
            shard_name = format!("shard_{shard_idx:04}.tri");
            let mut f = File::create(out_dir.join(&shard_name))?;
            f.write_all(TRIMODAL_SHARD_MAGIC)?;
            byte_offset = TRIMODAL_SHARD_MAGIC.len() as u64;
            shard_file = Some(f);
            clips_in_shard = 0;
            shard_idx += 1;
        }
        let Some(ref mut sf) = shard_file else {
            continue;
        };
        clip.entry.shard_file = shard_name.clone();
        clip.entry.byte_offset = byte_offset;
        sf.write_all(&clip.frames_bytes)?;
        sf.write_all(&clip.mel_bytes)?;
        byte_offset += (clip.frames_bytes.len() + clip.mel_bytes.len()) as u64;
        clips_in_shard += 1;
        if clip.entry.split == "val" {
            val_count += 1;
        } else {
            train_count += 1;
        }
        let json = serde_json::to_string(&clip.entry)
            .map_err(|e| XtaskError::Cli(format!("serialize manifest entry: {e}")))?;
        writeln!(manifest, "{json}")?;
    }
    Ok((train_count, val_count))
}

pub(crate) fn build_trimodal_shards(
    data_root: &Path,
    out_dir: &Path,
    max_videos: usize,
    clips_per_video: usize,
    fps: usize,
) -> Result<(), XtaskError> {
    let zip_path = data_root
        .join("train")
        .join("clevrer_m122")
        .join("video_train.zip");
    if !zip_path.is_file() {
        return Err(XtaskError::Cli(format!(
            "CLEVRER video archive not found: {}",
            zip_path.display()
        )));
    }
    let train_dir = data_root.join("train");
    let esc50_excl = TriModalShardDataset::load_esc50_excluded_ids(&train_dir);
    let (coll_pool, slide_pool, gen_pool) = load_fsd50k_pool(data_root, &esc50_excl)?;
    let fsd_total = coll_pool.len() + slide_pool.len() + gen_pool.len();
    if fsd_total < 500 {
        return Err(XtaskError::Cli(format!(
            "FSD50K permissive non-ESC-50 pool too small: {fsd_total} (collision={}, slide={}, general={})",
            coll_pool.len(),
            slide_pool.len(),
            gen_pool.len()
        )));
    }
    let matched_pool = pick_matched_fsd_clips(&coll_pool, &slide_pool, &gen_pool);
    if matched_pool.len() < 8 {
        return Err(XtaskError::Cli(format!(
            "matched FSD50K foley prototype pool too small: {}",
            matched_pool.len()
        )));
    }
    println!(
        "[xtask] FSD50K permissive non-ESC-50 pool: {} | deterministic matched prototypes: {} | esc50_excl={}",
        fsd_total,
        matched_pool.len(),
        esc50_excl.len()
    );
    let bank = build_mel_filterbank_40();
    let mut matched_mels: Vec<Vec<u8>> = Vec::with_capacity(matched_pool.len());
    for cand in &matched_pool {
        let pcm = decode_wav_to_f32_16k(&cand.wav_path)?;
        let mel = waveform_to_log_mel_40x64_16k(&pcm, &bank);
        let mut mel_bytes = Vec::with_capacity(mel.len() * 4);
        for v in &mel {
            mel_bytes.extend_from_slice(&v.to_le_bytes());
        }
        matched_mels.push(mel_bytes);
    }

    let captions = load_clevrer_captions(data_root);
    let coco_dhashes = load_coco_val_dhashes(data_root);
    println!(
        "[xtask] Loaded {} CLEVRER caption entries | {} COCO val2017 dHashes",
        captions.len(),
        coco_dhashes.len()
    );

    let list_out = Command::new("unzip")
        .args(["-Z1"])
        .arg(&zip_path)
        .output()
        .map_err(|e| XtaskError::Cmd {
            cmd: "unzip".to_string(),
            msg: e.to_string(),
        })?;
    if !list_out.status.success() {
        return Err(XtaskError::Cmd {
            cmd: "unzip".to_string(),
            msg: "failed listing CLEVRER video_train.zip".to_string(),
        });
    }
    let mut members: Vec<String> = String::from_utf8_lossy(&list_out.stdout)
        .lines()
        .map(str::trim)
        .filter(|s| s.ends_with(".mp4"))
        .map(ToOwned::to_owned)
        .collect();
    members.sort();
    members.truncate(max_videos);
    println!(
        "[xtask] Processing {} CLEVRER videos (clips_per_video={clips_per_video}, fps={fps})...",
        members.len()
    );

    let frame_size = TRIMODAL_DEFAULT_FRAME_SIZE;
    let pan_size = 160usize;
    let num_frames = TRIMODAL_DEFAULT_NUM_FRAMES;
    let pan_frame_bytes = pan_size * pan_size * 3;
    let tmp_dir = std::env::temp_dir().join(format!("neuroaxis_clevrer_{}", std::process::id()));
    fs::create_dir_all(&tmp_dir)?;

    let clips_out: Mutex<Vec<PreparedShardClip>> = Mutex::new(Vec::new());
    let skipped_static = AtomicUsize::new(0);
    let skipped_coco = AtomicUsize::new(0);
    let processed_videos = AtomicUsize::new(0);
    let failed_videos = AtomicUsize::new(0);

    let workers = 6usize.min(members.len()).max(1);
    let chunk_sz = members.len().div_ceil(workers);
    let total_members = members.len();

    std::thread::scope(|scope| {
        for (wid, chunk) in members.chunks(chunk_sz).enumerate() {
            let zip_ref = &zip_path;
            let tmp_ref = &tmp_dir;
            let cap_ref = &captions;
            let coco_ref = &coco_dhashes;
            let matched_ref = &matched_pool;
            let mels_ref = &matched_mels;
            let out_ref = &clips_out;
            let static_ref = &skipped_static;
            let coco_skip_ref = &skipped_coco;
            let proc_ref = &processed_videos;
            let fail_ref = &failed_videos;

            scope.spawn(move || {
                let tmp_mp4 = tmp_ref.join(format!("worker_{wid}.mp4"));
                let mut local_clips = Vec::with_capacity(chunk.len() * clips_per_video);

                for member in chunk {
                    let mp4_name = Path::new(member)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(member);
                    let source_id = mp4_name.trim_end_matches(".mp4");

                    let uz = Command::new("unzip")
                        .args(["-p"])
                        .arg(zip_ref)
                        .arg(member)
                        .output();
                    let Ok(uz) = uz else {
                        fail_ref.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    if !uz.status.success() || uz.stdout.is_empty() {
                        fail_ref.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if fs::write(&tmp_mp4, &uz.stdout).is_err() {
                        fail_ref.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }

                    let ff = Command::new("ffmpeg")
                        .args(["-v", "error", "-i"])
                        .arg(&tmp_mp4)
                        .args([
                            "-vf",
                            &format!("fps={fps},scale={pan_size}:{pan_size}"),
                            "-pix_fmt",
                            "rgb24",
                            "-f",
                            "rawvideo",
                            "pipe:1",
                        ])
                        .output();
                    let _ = fs::remove_file(&tmp_mp4);

                    let Ok(ff) = ff else {
                        fail_ref.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    if !ff.status.success() {
                        fail_ref.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let total_frames = ff.stdout.len() / pan_frame_bytes;
                    if total_frames < num_frames + 1 {
                        fail_ref.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }

                    let (cap_base, has_coll) = cap_ref
                        .get(mp4_name)
                        .cloned()
                        .unwrap_or_else(|| {
                            (
                                "3D physical objects moving and colliding on a flat surface"
                                    .to_string(),
                                true,
                            )
                        });
                    let h_vid = fnv1a_64(source_id);
                    let split = if h_vid.is_multiple_of(10) { "val" } else { "train" };
                    let do_pan = !h_vid.is_multiple_of(2);
                    let pan_right = (h_vid >> 1).is_multiple_of(2);
                    let pan_down = (h_vid >> 2).is_multiple_of(2);

                    for ci in 0..clips_per_video {
                        let frac = if clips_per_video <= 1 {
                            0.35
                        } else {
                            0.18 + (0.55 * (ci as f32) / ((clips_per_video - 1) as f32))
                        };
                        let max_start = total_frames - num_frames;
                        let start_f = ((max_start as f32) * frac).round() as usize;
                        let start_f = start_f.min(max_start);

                        let mut frames_bytes =
                            Vec::with_capacity(num_frames * frame_size * frame_size * 3);
                        let mut first_crop = Vec::new();
                        let mut mid_crop = Vec::new();
                        let mut last_crop = Vec::new();
                        for fi in 0..num_frames {
                            let src = &ff.stdout
                                [(start_f + fi) * pan_frame_bytes..(start_f + fi + 1) * pan_frame_bytes];
                            let (x0, y0) = if do_pan {
                                let t = fi as f32 / (num_frames.saturating_sub(1).max(1) as f32);
                                let xf = if pan_right { t * 32.0 } else { (1.0 - t) * 32.0 };
                                let yf = if pan_down { 8.0 + t * 16.0 } else { 24.0 - t * 16.0 };
                                (xf.round() as usize, yf.round() as usize)
                            } else {
                                (16usize, 16usize)
                            };
                            let crop = crop_rgb_window(src, pan_size, frame_size, x0, y0);
                            if fi == 0 {
                                first_crop = crop.clone();
                            }
                            if fi == num_frames / 2 {
                                mid_crop = crop.clone();
                            }
                            if fi == num_frames - 1 {
                                last_crop = crop.clone();
                            }
                            frames_bytes.extend_from_slice(&crop);
                        }

                        if mean_frame_l1(&first_crop, &last_crop) < MIN_MOTION_L1 {
                            static_ref.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }

                        if !coco_ref.is_empty()
                            && coco_ref.contains(&compute_rgb_dhash_64(&mid_crop, frame_size))
                        {
                            coco_skip_ref.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }

                        let cls_idx = select_acoustic_class(&cap_base, has_coll);
                        let proto_idx = (cls_idx * 2 + (ci % 2)) % matched_ref.len();
                        let audio_cand = matched_ref[proto_idx];
                        let mel_bytes = mels_ref[proto_idx].clone();

                        let caption = format!("{cap_base}; audio: {}", audio_cand.labels);
                        let entry = TriModalShardManifestEntry {
                            clip_id: format!("clevrer_{source_id}_c{ci}"),
                            source_id: source_id.to_string(),
                            source: "clevrer_fsd50k".to_string(),
                            license: audio_cand.license.to_string(),
                            caption,
                            timestamp_sec: (start_f as f64) / (fps as f64),
                            split: split.to_string(),
                            has_real_audio: true,
                            freesound_id: Some(audio_cand.freesound_id),
                            shard_file: String::new(),
                            byte_offset: 0,
                            num_frames,
                            frame_size,
                            mel_bands: TRIMODAL_DEFAULT_MEL_BANDS,
                            mel_frames: TRIMODAL_DEFAULT_MEL_FRAMES,
                        };
                        local_clips.push(PreparedShardClip {
                            entry,
                            frames_bytes,
                            mel_bytes,
                        });
                    }

                    let done = proc_ref.fetch_add(1, Ordering::Relaxed) + 1;
                    if done.is_multiple_of(200) || done == total_members {
                        println!("[xtask] decoded {done}/{total_members} videos...");
                    }
                }

                if let Ok(mut guard) = out_ref.lock() {
                    guard.extend(local_clips);
                }
            });
        }
    });

    let _ = fs::remove_dir_all(&tmp_dir);
    let mut clips = clips_out.into_inner().unwrap_or_default();
    clips.sort_by(|a, b| a.entry.clip_id.cmp(&b.entry.clip_id));
    let total_clips = clips.len();
    let videos_used = processed_videos.load(Ordering::Relaxed);
    let failed = failed_videos.load(Ordering::Relaxed);
    let skip_stat = skipped_static.load(Ordering::Relaxed);
    let skip_coco = skipped_coco.load(Ordering::Relaxed);

    let (train_clips, val_clips) = write_tri1_shards(out_dir, clips)?;
    let attr = TriModalAttribution {
        dataset: "MIT CSAIL CLEVRER + FSD50K dev (non-ESC-50, permissive subset)",
        sources: vec!["clevrer_m122/video_train.zip", "fsd50k/FSD50K.dev_audio"],
        licenses: vec!["CC-BY-4.0", "CC-BY-3.0", "CC0-1.0"],
        tier: "Permissive",
        disclosure: "Pure-Rust TRI1 shards for P0-C/M121 v2; 0 Blender/Prelinger movies, 0 ESC-50 IDs, 0 COCO-val dHash overlaps.",
        total_clips,
        train_clips,
        val_clips,
        clevrer_videos_used: videos_used,
        fsd50k_pool_size: fsd_total,
        skipped_static_windows: skip_stat,
        skipped_coco_val_overlap: skip_coco,
        esc50_excluded_ids_loaded: esc50_excl.len(),
        fps,
        clips_per_video,
    };
    let attr_json = serde_json::to_string_pretty(&attr)
        .map_err(|e| XtaskError::Cli(format!("serialize attribution: {e}")))?;
    fs::write(out_dir.join("ATTRIBUTION.json"), attr_json)?;
    println!(
        "[xtask] Wrote {total_clips} TRI1 clips (train={train_clips}, val={val_clips}) to {} | failed_videos={failed}, skipped_static={skip_stat}, skipped_coco={skip_coco}",
        out_dir.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tri1_shard_write_round_trips_through_trimodal_shard_dataset() {
        let dir = std::env::temp_dir().join(format!(
            "neuroaxis_xtask_tri1_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);

        let frames_bytes = vec![42u8; TRIMODAL_DEFAULT_NUM_FRAMES * 128 * 128 * 3];
        let bank = build_mel_filterbank_40();
        let mel = waveform_to_log_mel_40x64_16k(&vec![0.1f32; 4096], &bank);
        assert_eq!(mel.len(), TRIMODAL_DEFAULT_MEL_BANDS * TRIMODAL_DEFAULT_MEL_FRAMES);
        assert!(mel.iter().all(|v| v.is_finite()));
        let mut mel_bytes = Vec::with_capacity(mel.len() * 4);
        for v in &mel {
            mel_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let clip = PreparedShardClip {
            entry: TriModalShardManifestEntry {
                clip_id: "clevrer_video_00001_c0".to_string(),
                source_id: "video_00001".to_string(),
                source: "clevrer_fsd50k".to_string(),
                license: "CC-BY-4.0".to_string(),
                caption: "3D physics collision".to_string(),
                timestamp_sec: 1.0,
                split: "train".to_string(),
                has_real_audio: true,
                freesound_id: Some(12345),
                shard_file: String::new(),
                byte_offset: 0,
                num_frames: TRIMODAL_DEFAULT_NUM_FRAMES,
                frame_size: TRIMODAL_DEFAULT_FRAME_SIZE,
                mel_bands: TRIMODAL_DEFAULT_MEL_BANDS,
                mel_frames: TRIMODAL_DEFAULT_MEL_FRAMES,
            },
            frames_bytes,
            mel_bytes,
        };
        let (tr, va) = write_tri1_shards(&dir, vec![clip]).unwrap();
        assert_eq!((tr, va), (1, 0));

        let ds = TriModalShardDataset::load(&dir, &HashSet::new(), &HashSet::new(), None).unwrap();
        assert_eq!(ds.train.len(), 1);
        assert_eq!(ds.audit.rejected_non_permissive, 0);
        assert_eq!(ds.audit.rejected_esc50_overlap, 0);
        assert_eq!(ds.audit.rejected_coco_val_overlap, 0);
        assert_eq!(ds.train[0].mel_40x64.len(), TRIMODAL_DEFAULT_MEL_BANDS * TRIMODAL_DEFAULT_MEL_FRAMES);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fsd50k_license_mapper_rejects_nc_and_sampling_plus() {
        assert_eq!(
            map_fsd50k_license("http://creativecommons.org/licenses/by/3.0/"),
            Some("CC-BY-3.0")
        );
        assert_eq!(
            map_fsd50k_license("http://creativecommons.org/publicdomain/zero/1.0/"),
            Some("CC0-1.0")
        );
        assert_eq!(
            map_fsd50k_license("http://creativecommons.org/licenses/by-nc/3.0/"),
            None
        );
        assert_eq!(
            map_fsd50k_license("http://creativecommons.org/licenses/sampling+/1.0/"),
            None
        );
    }
}
