//! Pure-Rust streaming multimodal robotics episode reader (`M51`) with strict disjoint
//! `Train` (`episode_index % 5 != 0`) vs. `Eval` (`episode_index % 5 == 0`) split isolation.

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::IngestError;

/// Strict train/eval split selector for multimodal robotics episodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoboticsSplit {
    /// `episode_index % 5 != 0` (`80%` of episodes).
    Train,
    /// `episode_index % 5 == 0` (`20%` held-out eval episodes; NEVER ingested during training).
    Eval,
}

impl RoboticsSplit {
    #[inline]
    pub fn matches_episode(self, episode_index: usize) -> bool {
        match self {
            Self::Train => !episode_index.is_multiple_of(5),
            Self::Eval => episode_index.is_multiple_of(5),
        }
    }
}

/// One synchronized multimodal robotics timestep parsed from `episode.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoboticsFrameRecord {
    #[serde(default)]
    pub dataset: String,
    pub episode_index: usize,
    pub frame_index: usize,
    #[serde(default)]
    pub timestamp: f32,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub state: Vec<f32>,
    #[serde(default)]
    pub action: Vec<f32>,
    #[serde(default)]
    pub tactile: Option<Vec<f32>>,
    #[serde(default)]
    pub tactile_rows: usize,
    #[serde(default)]
    pub tactile_cols: usize,
    #[serde(default)]
    pub image_path: Option<String>,
    #[serde(default)]
    pub audio_path: Option<String>,
}

/// Metadata for one discovered robotics episode on disk.
#[derive(Debug, Clone)]
pub struct RoboticsEpisodeMeta {
    pub dataset: String,
    pub episode_index: usize,
    pub episode_dir: PathBuf,
    pub jsonl_path: PathBuf,
}

/// Indexed collection of robotics episodes belonging strictly to one [`RoboticsSplit`].
#[derive(Debug, Clone)]
pub struct RoboticsDatasetIndex {
    pub split: RoboticsSplit,
    pub episodes: Vec<RoboticsEpisodeMeta>,
}

impl RoboticsDatasetIndex {
    /// Discovers all staged episodes under `robotics_root/<dataset>/ep_XXXX/episode.jsonl`
    /// matching `split`, sorted deterministically by `(dataset, episode_index)`.
    pub fn discover(robotics_root: &Path, split: RoboticsSplit) -> Result<Self, IngestError> {
        let mut episodes = Vec::new();
        if !robotics_root.is_dir() {
            return Ok(Self { split, episodes });
        }

        let ds_entries = fs::read_dir(robotics_root).map_err(|source| IngestError::Io {
            path: robotics_root.to_path_buf(),
            source,
        })?;

        for ds_entry in ds_entries {
            let ds_entry = ds_entry.map_err(|source| IngestError::Io {
                path: robotics_root.to_path_buf(),
                source,
            })?;
            let ds_path = ds_entry.path();
            if !ds_path.is_dir() {
                continue;
            }
            let dataset = ds_entry.file_name().to_string_lossy().to_string();
            let ep_entries = fs::read_dir(&ds_path).map_err(|source| IngestError::Io {
                path: ds_path.clone(),
                source,
            })?;
            for ep_entry in ep_entries {
                let ep_entry = ep_entry.map_err(|source| IngestError::Io {
                    path: ds_path.clone(),
                    source,
                })?;
                let ep_dir = ep_entry.path();
                if !ep_dir.is_dir() {
                    continue;
                }
                let ep_name = ep_entry.file_name().to_string_lossy().to_string();
                let Some(num_str) = ep_name.strip_prefix("ep_") else {
                    continue;
                };
                let Ok(ep_idx) = num_str.parse::<usize>() else {
                    continue;
                };
                if !split.matches_episode(ep_idx) {
                    continue;
                }
                let jsonl_path = ep_dir.join("episode.jsonl");
                if jsonl_path.is_file() {
                    episodes.push(RoboticsEpisodeMeta {
                        dataset: dataset.clone(),
                        episode_index: ep_idx,
                        episode_dir: ep_dir,
                        jsonl_path,
                    });
                }
            }
        }

        episodes.sort_by(|a, b| {
            a.dataset
                .cmp(&b.dataset)
                .then_with(|| a.episode_index.cmp(&b.episode_index))
        });

        Ok(Self { split, episodes })
    }

    pub fn len(&self) -> usize {
        self.episodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.episodes.is_empty()
    }

    /// Streams and parses all [`RoboticsFrameRecord`]s for episode `index`.
    pub fn read_episode_frames(
        &self,
        index: usize,
    ) -> Result<Vec<RoboticsFrameRecord>, IngestError> {
        let Some(meta) = self.episodes.get(index) else {
            return Err(IngestError::Parse {
                context: "RoboticsDatasetIndex::read_episode_frames".to_string(),
                message: format!("episode index {index} out of bounds ({})", self.episodes.len()),
            });
        };
        let file = File::open(&meta.jsonl_path).map_err(|source| IngestError::Io {
            path: meta.jsonl_path.clone(),
            source,
        })?;
        let reader = BufReader::new(file);
        let mut frames = Vec::new();
        for (line_no, line) in reader.lines().enumerate() {
            let raw = line.map_err(|source| IngestError::Io {
                path: meta.jsonl_path.clone(),
                source,
            })?;
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: RoboticsFrameRecord =
                serde_json::from_str(trimmed).map_err(|e| IngestError::Parse {
                    context: format!("{}:{}", meta.jsonl_path.display(), line_no + 1),
                    message: e.to_string(),
                })?;
            frames.push(rec);
        }
        Ok(frames)
    }

    /// Resolves a frame's optional relative `image_path` to an absolute file path on disk.
    pub fn resolve_image_path(
        &self,
        index: usize,
        frame: &RoboticsFrameRecord,
    ) -> Option<PathBuf> {
        let meta = self.episodes.get(index)?;
        let rel = frame.image_path.as_deref()?;
        let full = meta.episode_dir.join(rel);
        full.is_file().then_some(full)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn robotics_index_discovers_parses_and_enforces_disjoint_train_eval_splits() {
        let root = std::env::temp_dir().join(format!("neuroaxis_robotics_ingest_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);

        for ep in 0..10usize {
            let ep_dir = root.join("libero").join(format!("ep_{ep:04}"));
            fs::create_dir_all(&ep_dir).expect("mkdir ep");
            let line = serde_json::json!({
                "dataset": "libero",
                "episode_index": ep,
                "frame_index": 0,
                "timestamp": 0.0,
                "language": "put the mug on the plate",
                "state": [0.1, 0.2, 0.3],
                "action": [0.05, -0.05, 0.0],
                "tactile": [0.0, 1.5, 2.0, 0.0],
                "tactile_rows": 2,
                "tactile_cols": 2,
                "image_path": null,
                "audio_path": null
            });
            fs::write(ep_dir.join("episode.jsonl"), format!("{line}\n")).expect("write jsonl");
        }

        let train_idx = RoboticsDatasetIndex::discover(&root, RoboticsSplit::Train).expect("train");
        let eval_idx = RoboticsDatasetIndex::discover(&root, RoboticsSplit::Eval).expect("eval");
        assert_eq!(train_idx.len(), 8);
        assert_eq!(eval_idx.len(), 2);

        let train_eps: std::collections::HashSet<usize> =
            train_idx.episodes.iter().map(|e| e.episode_index).collect();
        let eval_eps: std::collections::HashSet<usize> =
            eval_idx.episodes.iter().map(|e| e.episode_index).collect();
        assert!(train_eps.is_disjoint(&eval_eps));
        assert!(eval_eps.contains(&0) && eval_eps.contains(&5));

        let frames = train_idx.read_episode_frames(0).expect("read frames");
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].language.as_deref(), Some("put the mug on the plate"));
        assert_eq!(frames[0].tactile_rows, 2);
        assert_eq!(frames[0].action.len(), 3);

        let missing = RoboticsDatasetIndex::discover(&root.join("nonexistent"), RoboticsSplit::Train)
            .expect("missing root ok");
        assert!(missing.is_empty());

        let _ = fs::remove_dir_all(&root);
    }
}
