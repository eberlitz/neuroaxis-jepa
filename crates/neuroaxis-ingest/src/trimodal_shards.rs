//! M121 (`DATA-6`): Pre-extracted compact permissive tri-modal shard reader
//! (`Video + Sound + Text`).
//!
//! Enforces strict permissive licence allowlisting and eval-split isolation
//! (`COCO val2017` dHash and `ESC-50` Freesound-ID exclusions) at load time.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::IngestError;

pub const TRIMODAL_SHARD_MAGIC: &[u8; 4] = b"TRI1";
pub const TRIMODAL_DEFAULT_NUM_FRAMES: usize = 5;
pub const TRIMODAL_DEFAULT_FRAME_SIZE: usize = 128;
pub const TRIMODAL_DEFAULT_MEL_BANDS: usize = 40;
pub const TRIMODAL_DEFAULT_MEL_FRAMES: usize = 64;

/// Strictly allowlisted permissive licences for the default `M121` pack.
pub const TRIMODAL_PERMISSIVE_ALLOWLIST: &[&str] = &[
    "PD",
    "CC0-1.0",
    "CC-BY-2.0",
    "CC-BY-3.0",
    "CC-BY-4.0",
    "MIT",
    "APACHE-2.0",
];

/// Returns `true` iff `license` is in the strict permissive allowlist.
pub fn is_trimodal_permissive_license(license: &str) -> bool {
    let norm = license.trim().to_ascii_uppercase();
    TRIMODAL_PERMISSIVE_ALLOWLIST.iter().any(|&a| a == norm)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriModalShardManifestEntry {
    pub clip_id: String,
    pub source_id: String,
    pub source: String,
    pub license: String,
    pub caption: String,
    #[serde(default)]
    pub timestamp_sec: f64,
    #[serde(default = "default_train_split")]
    pub split: String,
    #[serde(default)]
    pub has_real_audio: bool,
    #[serde(default)]
    pub freesound_id: Option<u64>,
    pub shard_file: String,
    pub byte_offset: u64,
    #[serde(default = "default_num_frames")]
    pub num_frames: usize,
    #[serde(default = "default_frame_size")]
    pub frame_size: usize,
    #[serde(default = "default_mel_bands")]
    pub mel_bands: usize,
    #[serde(default = "default_mel_frames")]
    pub mel_frames: usize,
}

fn default_train_split() -> String {
    "train".to_string()
}
fn default_num_frames() -> usize {
    TRIMODAL_DEFAULT_NUM_FRAMES
}
fn default_frame_size() -> usize {
    TRIMODAL_DEFAULT_FRAME_SIZE
}
fn default_mel_bands() -> usize {
    TRIMODAL_DEFAULT_MEL_BANDS
}
fn default_mel_frames() -> usize {
    TRIMODAL_DEFAULT_MEL_FRAMES
}

#[derive(Debug, Clone)]
pub struct TriModalClip {
    pub entry: TriModalShardManifestEntry,
    /// `num_frames` RGB frames, each `frame_size * frame_size * 3` u8 bytes.
    pub frames_rgb_u8: Vec<Vec<u8>>,
    /// Synchronized log-mel spectrogram `[mel_bands * mel_frames]` f32 row-major.
    pub mel_40x64: Vec<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TriModalAuditStats {
    pub total_manifest_entries: usize,
    pub loaded_train_clips: usize,
    pub loaded_val_clips: usize,
    pub rejected_non_permissive: usize,
    pub rejected_coco_val_overlap: usize,
    pub rejected_esc50_overlap: usize,
    pub real_audio_clips: usize,
    pub source_counts: HashMap<String, usize>,
    pub license_counts: HashMap<String, usize>,
}

#[derive(Debug, Clone)]
pub struct TriModalShardDataset {
    pub train: Vec<TriModalClip>,
    pub val: Vec<TriModalClip>,
    pub audit: TriModalAuditStats,
}

pub fn compute_rgb_dhash_64(rgb: &[u8], size: usize) -> u64 {
    if size < 9 || rgb.len() < size * size * 3 {
        return 0;
    }
    let mut gray = [0.0f32; 9 * 8];
    for gy in 0..8 {
        let sy = (gy * size) / 8;
        for gx in 0..9 {
            let sx = (gx * size) / 9;
            let idx = (sy * size + sx) * 3;
            let r = rgb[idx] as f32;
            let g = rgb[idx + 1] as f32;
            let b = rgb[idx + 2] as f32;
            gray[gy * 9 + gx] = 0.299 * r + 0.587 * g + 0.114 * b;
        }
    }
    let mut bits = 0u64;
    for gy in 0..8 {
        for gx in 0..8 {
            bits = (bits << 1) | u64::from(gray[gy * 9 + gx + 1] > gray[gy * 9 + gx]);
        }
    }
    bits
}

impl TriModalShardDataset {
    /// Audits `manifest.jsonl` without loading raw RGB/mel buffers into RAM.
    pub fn audit_manifest(
        shards_dir: &Path,
        esc50_excluded_ids: &HashSet<u64>,
    ) -> Result<TriModalAuditStats, IngestError> {
        let manifest_path = shards_dir.join("manifest.jsonl");
        let file = File::open(&manifest_path).map_err(|source| IngestError::Io {
            path: manifest_path.clone(),
            source,
        })?;
        let reader = BufReader::new(file);
        let mut stats = TriModalAuditStats::default();
        for line in reader.lines() {
            let line = line.map_err(|source| IngestError::Io {
                path: manifest_path.clone(),
                source,
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: TriModalShardManifestEntry =
                serde_json::from_str(trimmed).map_err(|e| IngestError::Parse {
                    context: manifest_path.display().to_string(),
                    message: format!("trimodal manifest JSON error: {e}"),
                })?;
            stats.total_manifest_entries += 1;
            if !is_trimodal_permissive_license(&entry.license) {
                stats.rejected_non_permissive += 1;
                continue;
            }
            if let Some(fs_id) = entry.freesound_id {
                if esc50_excluded_ids.contains(&fs_id) {
                    stats.rejected_esc50_overlap += 1;
                    continue;
                }
            }
            if entry.has_real_audio {
                stats.real_audio_clips += 1;
            }
            *stats.source_counts.entry(entry.source).or_insert(0) += 1;
            *stats.license_counts.entry(entry.license).or_insert(0) += 1;
            if entry.split == "val" {
                stats.loaded_val_clips += 1;
            } else {
                stats.loaded_train_clips += 1;
            }
        }
        Ok(stats)
    }

    /// Loads compact binary `.tri` shards while enforcing strict permissive licensing
    /// and eval-split isolation.
    pub fn load(
        shards_dir: &Path,
        coco_val_dhashes: &HashSet<u64>,
        esc50_excluded_ids: &HashSet<u64>,
        max_clips: Option<usize>,
    ) -> Result<Self, IngestError> {
        let manifest_path = shards_dir.join("manifest.jsonl");
        let file = File::open(&manifest_path).map_err(|source| IngestError::Io {
            path: manifest_path.clone(),
            source,
        })?;
        let reader = BufReader::new(file);

        let mut audit = TriModalAuditStats::default();
        let mut shard_handles: HashMap<String, File> = HashMap::new();
        let mut train = Vec::new();
        let mut val = Vec::new();

        for line in reader.lines() {
            if let Some(cap) = max_clips {
                if train.len() + val.len() >= cap {
                    break;
                }
            }
            let line = line.map_err(|source| IngestError::Io {
                path: manifest_path.clone(),
                source,
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: TriModalShardManifestEntry =
                serde_json::from_str(trimmed).map_err(|e| IngestError::Parse {
                    context: manifest_path.display().to_string(),
                    message: format!("trimodal manifest JSON error: {e}"),
                })?;
            audit.total_manifest_entries += 1;

            if !is_trimodal_permissive_license(&entry.license) {
                audit.rejected_non_permissive += 1;
                continue;
            }
            if let Some(fs_id) = entry.freesound_id {
                if esc50_excluded_ids.contains(&fs_id) {
                    audit.rejected_esc50_overlap += 1;
                    continue;
                }
            }

            let shard_path = shards_dir.join(&entry.shard_file);
            let fh = match shard_handles.get_mut(&entry.shard_file) {
                Some(f) => f,
                None => {
                    let mut f = File::open(&shard_path).map_err(|source| IngestError::Io {
                        path: shard_path.clone(),
                        source,
                    })?;
                    let mut hdr = [0u8; 4];
                    f.read_exact(&mut hdr).map_err(|source| IngestError::Io {
                        path: shard_path.clone(),
                        source,
                    })?;
                    if &hdr != TRIMODAL_SHARD_MAGIC {
                        return Err(IngestError::Parse {
                            context: shard_path.display().to_string(),
                            message: "invalid shard magic: expected TRI1".to_string(),
                        });
                    }
                    shard_handles.insert(entry.shard_file.clone(), f);
                    shard_handles
                        .get_mut(&entry.shard_file)
                        .ok_or_else(|| IngestError::Parse {
                            context: shard_path.display().to_string(),
                            message: "shard handle missing".to_string(),
                        })?
                }
            };

            fh.seek(SeekFrom::Start(entry.byte_offset))
                .map_err(|source| IngestError::Io {
                    path: shard_path.clone(),
                    source,
                })?;
            let frame_bytes = entry.frame_size * entry.frame_size * 3;
            let mut frames_rgb_u8 = Vec::with_capacity(entry.num_frames);
            for _ in 0..entry.num_frames {
                let mut buf = vec![0u8; frame_bytes];
                fh.read_exact(&mut buf).map_err(|source| IngestError::Io {
                    path: shard_path.clone(),
                    source,
                })?;
                frames_rgb_u8.push(buf);
            }
            let mel_len = entry.mel_bands * entry.mel_frames;
            let mut mel_raw = vec![0u8; mel_len * 4];
            fh.read_exact(&mut mel_raw)
                .map_err(|source| IngestError::Io {
                    path: shard_path.clone(),
                    source,
                })?;
            let mel_40x64: Vec<f32> = mel_raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();

            if !coco_val_dhashes.is_empty() {
                let mid = entry.num_frames / 2;
                let h = compute_rgb_dhash_64(&frames_rgb_u8[mid], entry.frame_size);
                if coco_val_dhashes.contains(&h) {
                    audit.rejected_coco_val_overlap += 1;
                    continue;
                }
            }

            if entry.has_real_audio {
                audit.real_audio_clips += 1;
            }
            *audit.source_counts.entry(entry.source.clone()).or_insert(0) += 1;
            *audit
                .license_counts
                .entry(entry.license.clone())
                .or_insert(0) += 1;

            let is_val = entry.split == "val";
            let clip = TriModalClip {
                entry,
                frames_rgb_u8,
                mel_40x64,
            };
            if is_val {
                audit.loaded_val_clips += 1;
                val.push(clip);
            } else {
                audit.loaded_train_clips += 1;
                train.push(clip);
            }
        }

        Ok(Self { train, val, audit })
    }

    /// Reads `esc50_excluded_ids.txt` if present, otherwise returns an empty set.
    pub fn load_esc50_excluded_ids(train_dir: &Path) -> HashSet<u64> {
        let p = train_dir.join("fsd50k").join("esc50_excluded_ids.txt");
        let Ok(text) = fs::read_to_string(p) else {
            return HashSet::new();
        };
        text.lines()
            .filter_map(|l| l.trim().parse::<u64>().ok())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn m121_shard_reader_enforces_permissive_allowlist_and_eval_dedup() {
        let dir = std::env::temp_dir().join(format!(
            "neuroaxis_m121_shard_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let frame_size = 16usize;
        let num_frames = 5usize;
        let mel_bands = 4usize;
        let mel_frames = 8usize;
        let frame_bytes = frame_size * frame_size * 3;
        let mel_len = mel_bands * mel_frames;

        let mut shard = File::create(dir.join("shard_0000.tri")).unwrap();
        shard.write_all(TRIMODAL_SHARD_MAGIC).unwrap();
        for b in [num_frames, frame_size, mel_bands, mel_frames] {
            shard.write_all(&(b as u32).to_le_bytes()).unwrap();
        }

        let mut write_clip = |val: u8, mel_val: f32| -> u64 {
            let off = shard.stream_position().unwrap();
            let frame = vec![val; frame_bytes];
            for _ in 0..num_frames {
                shard.write_all(&frame).unwrap();
            }
            for _ in 0..mel_len {
                shard.write_all(&mel_val.to_le_bytes()).unwrap();
            }
            off
        };

        let off_ok = write_clip(10, 0.25);
        let off_bad_lic = write_clip(20, 0.5);
        let off_bad_esc = write_clip(30, 0.75);
        let off_val = write_clip(40, 1.0);
        drop(shard);

        let entries = [
            TriModalShardManifestEntry {
                clip_id: "ok".into(),
                source_id: "s1".into(),
                source: "simworld2d_physics".into(),
                license: "MIT".into(),
                caption: "ball bounces".into(),
                timestamp_sec: 0.0,
                split: "train".into(),
                has_real_audio: false,
                freesound_id: None,
                shard_file: "shard_0000.tri".into(),
                byte_offset: off_ok,
                num_frames,
                frame_size,
                mel_bands,
                mel_frames,
            },
            TriModalShardManifestEntry {
                clip_id: "bad_lic".into(),
                source_id: "s2".into(),
                source: "youtube_scrape".into(),
                license: "CC-BY-NC-4.0".into(),
                caption: "non-permissive".into(),
                timestamp_sec: 0.0,
                split: "train".into(),
                has_real_audio: true,
                freesound_id: None,
                shard_file: "shard_0000.tri".into(),
                byte_offset: off_bad_lic,
                num_frames,
                frame_size,
                mel_bands,
                mel_frames,
            },
            TriModalShardManifestEntry {
                clip_id: "bad_esc".into(),
                source_id: "s3".into(),
                source: "fsd50k".into(),
                license: "CC0-1.0".into(),
                caption: "overlap".into(),
                timestamp_sec: 0.0,
                split: "train".into(),
                has_real_audio: true,
                freesound_id: Some(999),
                shard_file: "shard_0000.tri".into(),
                byte_offset: off_bad_esc,
                num_frames,
                frame_size,
                mel_bands,
                mel_frames,
            },
            TriModalShardManifestEntry {
                clip_id: "val_ok".into(),
                source_id: "s4".into(),
                source: "blender_open_movie".into(),
                license: "CC-BY-3.0".into(),
                caption: "val clip".into(),
                timestamp_sec: 1.0,
                split: "val".into(),
                has_real_audio: true,
                freesound_id: Some(123),
                shard_file: "shard_0000.tri".into(),
                byte_offset: off_val,
                num_frames,
                frame_size,
                mel_bands,
                mel_frames,
            },
        ];

        let manifest: String = entries
            .iter()
            .map(|e| serde_json::to_string(e).unwrap())
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(dir.join("manifest.jsonl"), manifest).unwrap();

        let mut excl = HashSet::new();
        excl.insert(999);
        let ds = TriModalShardDataset::load(&dir, &HashSet::new(), &excl, None).unwrap();
        assert_eq!(ds.audit.rejected_non_permissive, 1);
        assert_eq!(ds.audit.rejected_esc50_overlap, 1);
        assert_eq!(ds.train.len(), 1);
        assert_eq!(ds.val.len(), 1);
        assert_eq!(ds.train[0].entry.clip_id, "ok");
        assert_eq!(ds.val[0].entry.clip_id, "val_ok");

        let _ = fs::remove_dir_all(&dir);
    }
}
