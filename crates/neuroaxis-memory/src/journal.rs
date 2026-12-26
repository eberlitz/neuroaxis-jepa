//! Incremental WAL session journal (`memory_delta.wal`) and resumable ingestion cursors
//! (`cursors.json`) for long-running [`AssociativeMemory`] durability without stalling the
//! real-time cognitive loop.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use neuroaxis_core::{
    ConceptId, ConceptNode, ConceptProgramLibrary, EmergentCategory, LanguageTag, ModalityId,
    ProceduralSkillLibrary, RelationalAbstraction,
};
use serde::{Deserialize, Serialize};

use crate::{
    AssociativeMemory, ConceptRelation, EpisodicChapter, EpisodicTrace, EpistemicWorldSnapshot,
    MemoryError, QuarantineEntry, SavedFrameContext,
};

const WAL_FRAME_MAGIC: &[u8; 4] = b"NMW1";
const COLD_ARCHIVE_MAGIC: &[u8; 4] = b"NMC1";

/// Pure-Rust IEEE 802.3 CRC-32 checksum used to detect torn WAL writes or corrupt tails.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Serialized lexical bucket updated inside a [`MemoryDeltaFrame`].
pub type DeltaLexemeEntry = (LanguageTag, String, Vec<(ConceptId, f32)>);

/// Sparse mutation frame appended to `memory_delta.wal` between atomic CBOR compactions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryDeltaFrame {
    pub seq: u64,
    pub epoch: u64,
    #[serde(default)]
    pub last_observed_unix_secs: u64,
    pub next_id: u32,
    pub next_category_id: u32,
    pub global_synapse_decay_factor: f32,
    #[serde(default)]
    pub global_synapse_decay_floor: f32,
    pub upserted_concepts: Vec<(ConceptNode, Vec<f32>)>,
    pub expired_concept_ids: Vec<ConceptId>,
    pub new_merged_into: Vec<(ConceptId, ConceptId)>,
    pub upserted_lexemes: Vec<DeltaLexemeEntry>,
    pub upserted_canonical_labels: Vec<(ConceptId, LanguageTag, Option<String>)>,
    pub upserted_modality_prototypes: Vec<(ConceptId, ModalityId, Option<Vec<f32>>)>,
    pub updated_synapse_rows: Vec<(ConceptId, Vec<(ConceptId, f32)>)>,
    pub appended_relations: Vec<ConceptRelation>,
    pub relations_override: Option<Vec<ConceptRelation>>,
    pub appended_episodes: Vec<EpisodicTrace>,
    pub episode_updates: Vec<(u64, u32, bool)>,
    pub emergent_categories_override: Option<Vec<EmergentCategory>>,
    pub upserted_quarantine: Vec<(ConceptId, QuarantineEntry)>,
    pub appended_saved_frames: Vec<SavedFrameContext>,
    pub exceptions_override: Option<Vec<(LanguageTag, String, String)>>,
    #[serde(default)]
    pub appended_chapters: Vec<EpisodicChapter>,
    #[serde(default)]
    pub chapters_override: Option<Vec<EpisodicChapter>>,
    #[serde(default)]
    pub total_evicted_episodes: u64,
    #[serde(default)]
    pub procedural_skills_override: Option<ProceduralSkillLibrary>,
    #[serde(default)]
    pub relational_abstractions_override: Option<Vec<RelationalAbstraction>>,
    #[serde(default)]
    pub concept_programs_override: Option<ConceptProgramLibrary>,
    #[serde(default)]
    pub epistemic_snapshot_override: Option<EpistemicWorldSnapshot>,
}

/// Bounds controlling when `memory_delta.wal` automatically compacts back into `memory.cbor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalConfig {
    pub max_wal_frames: usize,
    pub max_wal_bytes: u64,
}

impl Default for WalConfig {
    fn default() -> Self {
        Self {
            max_wal_frames: 32,
            max_wal_bytes: 8 * 1024 * 1024,
        }
    }
}

/// Summary metrics returned after writing a base snapshot or incremental WAL frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeltaWriteStats {
    pub seq: u64,
    pub bytes_written: usize,
    pub write_ms: f64,
    pub compacted: bool,
    pub wal_frames_after: usize,
}

/// Recovery summary returned by [`IncrementalMemoryStore::load_with_wal`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalLoadReport {
    pub replayed_frames: usize,
    pub truncated_tail_recovered: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct WalMeta {
    next_seq: u64,
    wal_frames: usize,
    wal_bytes: u64,
}

/// Incremental WAL-backed session snapshot store managing `memory.cbor` + `memory_delta.wal`.
pub struct IncrementalMemoryStore;

impl IncrementalMemoryStore {
    pub fn base_path(dir: &Path) -> PathBuf {
        dir.join("memory.cbor")
    }

    pub fn wal_path(dir: &Path) -> PathBuf {
        dir.join("memory_delta.wal")
    }

    fn meta_path(dir: &Path) -> PathBuf {
        dir.join("wal_meta.json")
    }

    fn save_meta(dir: &Path, meta: &WalMeta) -> Result<(), MemoryError> {
        fs::create_dir_all(dir).map_err(|e| MemoryError::Io {
            path: dir.display().to_string(),
            message: e.to_string(),
        })?;
        let path = Self::meta_path(dir);
        let tmp = path.with_extension("json.part");
        let bytes = serde_json::to_vec_pretty(meta)
            .map_err(|e| MemoryError::Serialization(e.to_string()))?;
        {
            let mut f = fs::File::create(&tmp).map_err(|e| MemoryError::Io {
                path: tmp.display().to_string(),
                message: e.to_string(),
            })?;
            f.write_all(&bytes).map_err(|e| MemoryError::Io {
                path: tmp.display().to_string(),
                message: e.to_string(),
            })?;
            f.sync_data().map_err(|e| MemoryError::Io {
                path: tmp.display().to_string(),
                message: e.to_string(),
            })?;
        }
        fs::rename(&tmp, &path).map_err(|e| MemoryError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        Ok(())
    }

    fn load_meta(dir: &Path) -> WalMeta {
        let path = Self::meta_path(dir);
        fs::read(path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<WalMeta>(&bytes).ok())
            .unwrap_or(WalMeta {
                next_seq: 1,
                wal_frames: 0,
                wal_bytes: 0,
            })
    }

    /// Writes a clean full CBOR snapshot (`memory.cbor`), removes `memory_delta.wal`, and
    /// resets `memory`'s incremental change tracker.
    pub fn save_base(
        dir: &Path,
        memory: &mut AssociativeMemory,
    ) -> Result<DeltaWriteStats, MemoryError> {
        let t0 = Instant::now();
        fs::create_dir_all(dir).map_err(|e| MemoryError::Io {
            path: dir.display().to_string(),
            message: e.to_string(),
        })?;
        let base = Self::base_path(dir);
        memory.set_cold_archive_path(Some(ColdEpisodeArchive::archive_path(dir)));
        let _ = memory.flush_evicted_staging_to_chapters();
        memory.save_cbor(&base)?;
        let wal = Self::wal_path(dir);
        if wal.is_file() {
            let _ = fs::remove_file(&wal);
        }
        memory.reset_change_tracker();
        let meta = WalMeta {
            next_seq: 1,
            wal_frames: 0,
            wal_bytes: 0,
        };
        Self::save_meta(dir, &meta)?;
        let bytes_written = fs::metadata(&base).map(|m| m.len() as usize).unwrap_or(0);
        Ok(DeltaWriteStats {
            seq: 0,
            bytes_written,
            write_ms: t0.elapsed().as_secs_f64() * 1000.0,
            compacted: true,
            wal_frames_after: 0,
        })
    }

    /// Appends a CRC32-framed CBOR mutation delta to `memory_delta.wal`, compacting back into
    /// `memory.cbor` automatically whenever `cfg` limits or structural compaction thresholds trip.
    pub fn append_delta(
        dir: &Path,
        memory: &mut AssociativeMemory,
        epoch: u64,
        cfg: &WalConfig,
    ) -> Result<DeltaWriteStats, MemoryError> {
        let base = Self::base_path(dir);
        memory.set_cold_archive_path(Some(ColdEpisodeArchive::archive_path(dir)));
        if !base.is_file() {
            return Self::save_base(dir, memory);
        }

        let mut meta = Self::load_meta(dir);
        if memory.needs_compaction() || meta.wal_frames >= cfg.max_wal_frames.max(1) {
            return Self::save_base(dir, memory);
        }

        let t0 = Instant::now();
        let seq = meta.next_seq.max(1);
        let frame = memory.extract_delta_since_checkpoint(seq, epoch);
        let mut payload = Vec::new();
        ciborium::into_writer(&frame, &mut payload)
            .map_err(|e| MemoryError::Serialization(e.to_string()))?;

        let frame_total_len = 12usize.saturating_add(payload.len());
        let wal_path = Self::wal_path(dir);
        let existing_wal_bytes = fs::metadata(&wal_path).map(|m| m.len()).unwrap_or(meta.wal_bytes);
        if existing_wal_bytes.saturating_add(frame_total_len as u64) > cfg.max_wal_bytes
            && meta.wal_frames > 0
        {
            return Self::save_base(dir, memory);
        }

        let payload_len_u32 = u32::try_from(payload.len()).map_err(|_| {
            MemoryError::Serialization("WAL frame payload exceeded 4 GiB".to_string())
        })?;
        let crc = crc32_ieee(&payload);

        fs::create_dir_all(dir).map_err(|e| MemoryError::Io {
            path: dir.display().to_string(),
            message: e.to_string(),
        })?;
        {
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&wal_path)
                .map_err(|e| MemoryError::Io {
                    path: wal_path.display().to_string(),
                    message: e.to_string(),
                })?;
            f.write_all(WAL_FRAME_MAGIC).map_err(|e| MemoryError::Io {
                path: wal_path.display().to_string(),
                message: e.to_string(),
            })?;
            f.write_all(&payload_len_u32.to_le_bytes())
                .map_err(|e| MemoryError::Io {
                    path: wal_path.display().to_string(),
                    message: e.to_string(),
                })?;
            f.write_all(&crc.to_le_bytes())
                .map_err(|e| MemoryError::Io {
                    path: wal_path.display().to_string(),
                    message: e.to_string(),
                })?;
            f.write_all(&payload).map_err(|e| MemoryError::Io {
                path: wal_path.display().to_string(),
                message: e.to_string(),
            })?;
            f.flush().map_err(|e| MemoryError::Io {
                path: wal_path.display().to_string(),
                message: e.to_string(),
            })?;
            f.sync_data().map_err(|e| MemoryError::Io {
                path: wal_path.display().to_string(),
                message: e.to_string(),
            })?;
        }

        meta.next_seq = seq.saturating_add(1);
        meta.wal_frames = meta.wal_frames.saturating_add(1);
        meta.wal_bytes = existing_wal_bytes.saturating_add(frame_total_len as u64);
        Self::save_meta(dir, &meta)?;
        memory.reset_change_tracker();

        Ok(DeltaWriteStats {
            seq,
            bytes_written: frame_total_len,
            write_ms: t0.elapsed().as_secs_f64() * 1000.0,
            compacted: false,
            wal_frames_after: meta.wal_frames,
        })
    }

    /// Loads `memory.cbor` and cleanly replays any valid frames in `memory_delta.wal`,
    /// safely truncating and recovering if a torn/corrupt trailing WAL frame is detected.
    pub fn load_with_wal(dir: &Path) -> Result<(AssociativeMemory, WalLoadReport), MemoryError> {
        let base = Self::base_path(dir);
        let mut memory = AssociativeMemory::load_cbor(&base)?;
        memory.set_cold_archive_path(Some(ColdEpisodeArchive::archive_path(dir)));
        memory.reset_change_tracker();

        let wal = Self::wal_path(dir);
        if !wal.is_file() {
            return Ok((memory, WalLoadReport::default()));
        }

        let mut raw = Vec::new();
        {
            let mut file = fs::File::open(&wal).map_err(|e| MemoryError::Io {
                path: wal.display().to_string(),
                message: e.to_string(),
            })?;
            file.read_to_end(&mut raw).map_err(|e| MemoryError::Io {
                path: wal.display().to_string(),
                message: e.to_string(),
            })?;
        }

        let mut pos = 0usize;
        let mut good_end = 0usize;
        let mut replayed_frames = 0usize;
        let mut truncated_tail_recovered = false;

        while pos < raw.len() {
            let Some(header) = raw.get(pos..pos + 12) else {
                truncated_tail_recovered = true;
                break;
            };
            if &header[0..4] != WAL_FRAME_MAGIC {
                truncated_tail_recovered = true;
                break;
            }
            let len_bytes: [u8; 4] = [header[4], header[5], header[6], header[7]];
            let crc_bytes: [u8; 4] = [header[8], header[9], header[10], header[11]];
            let payload_len = u32::from_le_bytes(len_bytes) as usize;
            let expected_crc = u32::from_le_bytes(crc_bytes);

            let Some(end) = pos.checked_add(12).and_then(|v| v.checked_add(payload_len)) else {
                truncated_tail_recovered = true;
                break;
            };
            let Some(payload) = raw.get(pos + 12..end) else {
                truncated_tail_recovered = true;
                break;
            };
            if crc32_ieee(payload) != expected_crc {
                truncated_tail_recovered = true;
                break;
            }

            let Ok(frame) = ciborium::from_reader::<MemoryDeltaFrame, _>(payload) else {
                truncated_tail_recovered = true;
                break;
            };
            memory.apply_delta_frame(&frame)?;
            pos = end;
            good_end = end;
            replayed_frames = replayed_frames.saturating_add(1);
        }

        if truncated_tail_recovered {
            let file = OpenOptions::new()
                .write(true)
                .open(&wal)
                .map_err(|e| MemoryError::Io {
                    path: wal.display().to_string(),
                    message: e.to_string(),
                })?;
            file.set_len(good_end as u64).map_err(|e| MemoryError::Io {
                path: wal.display().to_string(),
                message: e.to_string(),
            })?;
        }
        memory.reset_change_tracker();

        Ok((
            memory,
            WalLoadReport {
                replayed_frames,
                truncated_tail_recovered,
            },
        ))
    }
}

/// Append-only CRC32-framed disk archive (`cold_episodes.cborlog`) storing raw evicted
/// [`EpisodicTrace`] clusters indexed by byte offset from [`EpisodicChapter`] nodes (`M61`).
///
/// Frame layout: `[magic: b"NMC1" (4B)][payload_len: u32 LE (4B)][crc32_ieee: u32 LE (4B)][cbor(Vec<EpisodicTrace>)]`.
pub struct ColdEpisodeArchive;

impl ColdEpisodeArchive {
    /// Canonical cold episodic archive path inside a session directory.
    pub fn archive_path(dir: &Path) -> PathBuf {
        dir.join("cold_episodes.cborlog")
    }

    /// Appends one chapter's raw `episodes` cluster to `path` and returns `(byte_offset, payload_len)`.
    pub fn append_chapter_episodes(
        path: &Path,
        episodes: &[EpisodicTrace],
    ) -> Result<(u64, u32), MemoryError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| MemoryError::Io {
                    path: parent.display().to_string(),
                    message: e.to_string(),
                })?;
            }
        }
        let mut payload = Vec::new();
        ciborium::into_writer(episodes, &mut payload)
            .map_err(|e| MemoryError::Serialization(e.to_string()))?;
        let payload_len = u32::try_from(payload.len()).map_err(|_| {
            MemoryError::Serialization("cold episode chapter payload exceeded 4 GiB".to_string())
        })?;
        let crc = crc32_ieee(&payload);

        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| MemoryError::Io {
                path: path.display().to_string(),
                message: e.to_string(),
            })?;
        let offset = f.seek(SeekFrom::End(0)).map_err(|e| MemoryError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        f.write_all(COLD_ARCHIVE_MAGIC).map_err(|e| MemoryError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        f.write_all(&payload_len.to_le_bytes())
            .map_err(|e| MemoryError::Io {
                path: path.display().to_string(),
                message: e.to_string(),
            })?;
        f.write_all(&crc.to_le_bytes())
            .map_err(|e| MemoryError::Io {
                path: path.display().to_string(),
                message: e.to_string(),
            })?;
        f.write_all(&payload).map_err(|e| MemoryError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        f.flush().map_err(|e| MemoryError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        f.sync_data().map_err(|e| MemoryError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        Ok((offset, payload_len))
    }

    /// Reads and CRC32-verifies one chapter's raw `Vec<EpisodicTrace>` from `path` at `offset`.
    pub fn read_chapter_episodes(
        path: &Path,
        offset: u64,
        expected_payload_len: u32,
    ) -> Result<Vec<EpisodicTrace>, MemoryError> {
        let mut f = fs::File::open(path).map_err(|e| MemoryError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        f.seek(SeekFrom::Start(offset)).map_err(|e| MemoryError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        let mut header = [0u8; 12];
        f.read_exact(&mut header).map_err(|e| MemoryError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        if &header[0..4] != COLD_ARCHIVE_MAGIC {
            return Err(MemoryError::Serialization(format!(
                "invalid cold episode archive magic at offset {offset}"
            )));
        }
        let len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        let stored_crc = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        if len != expected_payload_len {
            return Err(MemoryError::Serialization(format!(
                "cold episode archive length mismatch at offset {offset}: expected {expected_payload_len}, found {len}"
            )));
        }
        let mut payload = vec![0u8; len as usize];
        f.read_exact(&mut payload).map_err(|e| MemoryError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        if crc32_ieee(&payload) != stored_crc {
            return Err(MemoryError::Serialization(format!(
                "cold episode archive CRC32 mismatch at offset {offset}"
            )));
        }
        ciborium::from_reader(payload.as_slice())
            .map_err(|e| MemoryError::Serialization(e.to_string()))
    }
}

/// Resumable progress marker for an input stream or internet curriculum file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudyCursor {
    pub source_id: String,
    pub modality: ModalityId,
    pub byte_offset: u64,
    pub record_index: u64,
    pub items_ingested: u64,
    pub last_epoch: u64,
    pub completed: bool,
}

/// Persistent table of [`StudyCursor`] records serialized atomically to `cursors.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestionCursorStore {
    pub cursors: BTreeMap<String, StudyCursor>,
}

impl IngestionCursorStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(&mut self, cursor: StudyCursor) {
        self.cursors.insert(cursor.source_id.clone(), cursor);
    }

    pub fn get(&self, source_id: &str) -> Option<&StudyCursor> {
        self.cursors.get(source_id)
    }

    pub fn save_json(&self, path: &Path) -> Result<(), MemoryError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| MemoryError::Io {
                    path: parent.display().to_string(),
                    message: e.to_string(),
                })?;
            }
        }
        let tmp = path.with_extension("json.part");
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|e| MemoryError::Serialization(e.to_string()))?;
        {
            let mut f = fs::File::create(&tmp).map_err(|e| MemoryError::Io {
                path: tmp.display().to_string(),
                message: e.to_string(),
            })?;
            f.write_all(&bytes).map_err(|e| MemoryError::Io {
                path: tmp.display().to_string(),
                message: e.to_string(),
            })?;
            f.sync_data().map_err(|e| MemoryError::Io {
                path: tmp.display().to_string(),
                message: e.to_string(),
            })?;
        }
        fs::rename(&tmp, path).map_err(|e| MemoryError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        Ok(())
    }

    pub fn load_json(path: &Path) -> Result<Self, MemoryError> {
        if !path.is_file() {
            return Ok(Self::new());
        }
        let bytes = fs::read(path).map_err(|e| MemoryError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        serde_json::from_slice(&bytes).map_err(|e| MemoryError::Serialization(e.to_string()))
    }
}
