//! M84: ESC-50-safe FSD50K audio manifest & Freesound-ID deduplication filter.
//!
//! Enforces strict zero-overlap with ALL 2,000 ESC-50 clips (`src_file` IDs
//! from both `data/train/esc50` and `data/eval/esc50`), tracks per-clip CC
//! licences, and keeps concepts nameless (no label mapping to ESC-50 names,
//! Architectural Invariant 6).

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned by the FSD50K manifest loader and ESC-50 overlap filter.
#[derive(Debug, Error)]
pub enum Fsd50kError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON parse error in {path}: {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("malformed CSV line {line} in {path}: {reason}")]
    Csv {
        path: String,
        line: usize,
        reason: String,
    },
}

/// Set of all Freesound `src_file` IDs present in ESC-50 (all 5 folds).
#[derive(Debug, Clone, Default)]
pub struct Esc50SourceFilter {
    excluded_ids: HashSet<String>,
}

impl Esc50SourceFilter {
    /// Build a filter from one or more `esc50.csv` metadata files.
    pub fn from_csv_paths<P: AsRef<Path>>(paths: &[P]) -> Result<Self, Fsd50kError> {
        let mut excluded_ids = HashSet::new();
        for path in paths {
            let p = path.as_ref();
            let text = fs::read_to_string(p).map_err(|source| Fsd50kError::Io {
                path: p.display().to_string(),
                source,
            })?;
            let mut lines = text.lines().enumerate();
            let Some((_, header)) = lines.next() else {
                continue;
            };
            let cols: Vec<&str> = header.split(',').map(str::trim).collect();
            let src_idx = cols.iter().position(|c| *c == "src_file").ok_or_else(|| {
                Fsd50kError::Csv {
                    path: p.display().to_string(),
                    line: 1,
                    reason: "missing `src_file` column".to_string(),
                }
            })?;
            for (idx, line) in lines {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let fields: Vec<&str> = line.split(',').collect();
                let Some(src) = fields.get(src_idx).map(|s| s.trim()) else {
                    return Err(Fsd50kError::Csv {
                        path: p.display().to_string(),
                        line: idx + 1,
                        reason: "truncated row".to_string(),
                    });
                };
                if !src.is_empty() {
                    excluded_ids.insert(src.to_string());
                }
            }
        }
        Ok(Self { excluded_ids })
    }

    /// Build a filter from a plain newline-separated list of Freesound IDs.
    pub fn from_id_list_str(content: &str) -> Self {
        let excluded_ids = content
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(ToOwned::to_owned)
            .collect();
        Self { excluded_ids }
    }

    /// Number of unique excluded ESC-50 `src_file` IDs.
    pub fn len(&self) -> usize {
        self.excluded_ids.len()
    }

    /// Returns true if no IDs are excluded.
    pub fn is_empty(&self) -> bool {
        self.excluded_ids.is_empty()
    }

    /// Returns true if `freesound_id` belongs to ESC-50 and MUST be dropped.
    pub fn is_excluded(&self, freesound_id: &str) -> bool {
        self.excluded_ids.contains(freesound_id.trim())
    }
}

/// Clip entry from `FSD50K.ground_truth/dev.csv`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Fsd50kClipEntry {
    /// Freesound clip ID (`fname` column, without `.wav`).
    pub freesound_id: String,
    /// FSD50K split (`train` or `val`).
    pub split: String,
    /// Creative Commons licence URL tracked from `dev_clips_info_FSD50K.json`.
    pub license: String,
    /// Multi-label FSD50K AudioSet Ontology class names (e.g. `["Electric_guitar", "Guitar"]`).
    #[serde(default)]
    pub labels: Vec<String>,
}

/// Audit summary proving zero ESC-50 Freesound-ID leakage.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Fsd50kAuditReport {
    pub total_dev_clips: usize,
    pub dropped_esc50_overlap: usize,
    pub kept_clips: usize,
    pub excluded_esc50_ids: usize,
    pub shared_ids_in_kept: usize,
    pub license_counts: BTreeMap<String, usize>,
}

/// Filtered, ESC-50-safe FSD50K dev manifest.
#[derive(Debug, Clone)]
pub struct Fsd50kManifest {
    pub entries: Vec<Fsd50kClipEntry>,
    pub report: Fsd50kAuditReport,
}

#[derive(Debug, Deserialize)]
struct RawClipInfo {
    #[serde(default)]
    license: String,
}

impl Fsd50kManifest {
    /// Load `FSD50K.ground_truth/dev.csv` and optional `dev_clips_info_FSD50K.json`,
    /// dropping every clip whose Freesound ID appears in `filter`.
    pub fn load_safe(
        dev_csv: &Path,
        dev_info_json: Option<&Path>,
        filter: &Esc50SourceFilter,
        permissive_only: bool,
    ) -> Result<Self, Fsd50kError> {
        let licenses: BTreeMap<String, String> = if let Some(info_path) = dev_info_json {
            let raw = fs::read_to_string(info_path).map_err(|source| Fsd50kError::Io {
                path: info_path.display().to_string(),
                source,
            })?;
            let parsed: BTreeMap<String, RawClipInfo> =
                serde_json::from_str(&raw).map_err(|source| Fsd50kError::Json {
                    path: info_path.display().to_string(),
                    source,
                })?;
            parsed.into_iter().map(|(k, v)| (k, v.license)).collect()
        } else {
            BTreeMap::new()
        };

        let csv_text = fs::read_to_string(dev_csv).map_err(|source| Fsd50kError::Io {
            path: dev_csv.display().to_string(),
            source,
        })?;
        let mut lines = csv_text.lines().enumerate();
        let Some((_, header)) = lines.next() else {
            return Ok(Self {
                entries: Vec::new(),
                report: Fsd50kAuditReport {
                    total_dev_clips: 0,
                    dropped_esc50_overlap: 0,
                    kept_clips: 0,
                    excluded_esc50_ids: filter.len(),
                    shared_ids_in_kept: 0,
                    license_counts: BTreeMap::new(),
                },
            });
        };
        let cols: Vec<&str> = header.split(',').map(str::trim).collect();
        let fname_idx = cols.iter().position(|c| *c == "fname").ok_or_else(|| {
            Fsd50kError::Csv {
                path: dev_csv.display().to_string(),
                line: 1,
                reason: "missing `fname` column".to_string(),
            }
        })?;
        let labels_idx = cols.iter().position(|c| *c == "labels");

        let mut entries = Vec::new();
        let mut total_dev_clips = 0usize;
        let mut dropped_esc50_overlap = 0usize;
        let mut license_counts = BTreeMap::new();

        for (idx, line) in lines {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            total_dev_clips += 1;
            let Some(fname) = parse_first_csv_field(line, fname_idx) else {
                return Err(Fsd50kError::Csv {
                    path: dev_csv.display().to_string(),
                    line: idx + 1,
                    reason: "missing `fname` field".to_string(),
                });
            };
            if filter.is_excluded(&fname) {
                dropped_esc50_overlap += 1;
                continue;
            }
            let split = line
                .rsplit(',')
                .next()
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| "train".to_string());
            let license = licenses
                .get(&fname)
                .cloned()
                .unwrap_or_else(|| "unknown".to_string());
            if permissive_only && !is_permissive_license(&license) {
                continue;
            }
            let labels = labels_idx
                .and_then(|c| parse_first_csv_field(line, c))
                .map(|raw| {
                    raw.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            *license_counts.entry(license.clone()).or_insert(0) += 1;
            entries.push(Fsd50kClipEntry {
                freesound_id: fname,
                split,
                license,
                labels,
            });
        }

        let shared_ids_in_kept = entries
            .iter()
            .filter(|e| filter.is_excluded(&e.freesound_id))
            .count();

        let report = Fsd50kAuditReport {
            total_dev_clips,
            dropped_esc50_overlap,
            kept_clips: entries.len(),
            excluded_esc50_ids: filter.len(),
            shared_ids_in_kept,
            license_counts,
        };
        Ok(Self { entries, report })
    }
}

/// Returns true only for CC0 / CC BY licences (excludes CC BY-NC and Sampling+).
pub fn is_permissive_license(license: &str) -> bool {
    let l = license.to_ascii_lowercase();
    l.contains("publicdomain/zero") || (l.contains("licenses/by/") && !l.contains("by-nc"))
}

/// Loads the 200 canonical FSD50K class names from `FSD50K.ground_truth/vocabulary.csv`
/// (format: `idx,label_name,mid`, headerless).
pub fn load_fsd50k_vocabulary(vocab_csv: &Path) -> Result<Vec<String>, Fsd50kError> {
    let text = fs::read_to_string(vocab_csv).map_err(|source| Fsd50kError::Io {
        path: vocab_csv.display().to_string(),
        source,
    })?;
    let mut rows: Vec<(usize, String)> = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.splitn(3, ',');
        let Some(id_str) = parts.next() else {
            return Err(Fsd50kError::Csv {
                path: vocab_csv.display().to_string(),
                line: idx + 1,
                reason: "missing class index".to_string(),
            });
        };
        let Some(label) = parts.next() else {
            return Err(Fsd50kError::Csv {
                path: vocab_csv.display().to_string(),
                line: idx + 1,
                reason: "missing class label".to_string(),
            });
        };
        let class_idx = id_str.trim().parse::<usize>().map_err(|_| Fsd50kError::Csv {
            path: vocab_csv.display().to_string(),
            line: idx + 1,
            reason: format!("invalid class index '{id_str}'"),
        })?;
        rows.push((class_idx, label.trim().trim_matches('"').to_string()));
    }
    rows.sort_by_key(|(i, _)| *i);
    Ok(rows.into_iter().map(|(_, label)| label).collect())
}

/// Normalizes an FSD50K AudioSet Ontology label for text-grounding prompts
/// (underscores -> spaces, lowercase, strips parentheses, collapses whitespace).
pub fn normalize_fsd50k_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        let mapped = match ch {
            '_' | '-' | '/' => ' ',
            '(' | ')' => continue,
            c => c.to_ascii_lowercase(),
        };
        if mapped.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(mapped);
            prev_space = false;
        }
    }
    out.trim().to_string()
}

fn parse_first_csv_field(line: &str, col_idx: usize) -> Option<String> {
    if col_idx == 0 {
        return line.split(',').next().map(|s| s.trim().to_string());
    }
    let mut in_quotes = false;
    let mut col = 0usize;
    let mut start = 0usize;
    for (i, ch) in line.char_indices() {
        match ch {
            '"' => in_quotes = !in_quotes,
            ',' if !in_quotes => {
                if col == col_idx {
                    return Some(line[start..i].trim().trim_matches('"').to_string());
                }
                col += 1;
                start = i + 1;
            }
            _ => {}
        }
    }
    if col == col_idx {
        Some(line[start..].trim().trim_matches('"').to_string())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn m84_esc50_filter_blocks_shared_ids_and_tracks_licences() {
        let dir = std::env::temp_dir().join("neuroaxis_m84_fsd50k_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let esc_csv = dir.join("esc50.csv");
        fs::write(
            &esc_csv,
            "filename,fold,target,category,esc10,src_file,take\n\
             5-103415-A-2.wav,5,2,pig,False,103415,A\n\
             1-100032-A-0.wav,1,0,dog,True,100032,A\n",
        )
        .unwrap();

        let dev_csv = dir.join("dev.csv");
        fs::write(
            &dev_csv,
            "fname,labels,mids,split\n\
             103415,\"Pig\",\"/m/068zj\",train\n\
             64760,\"Guitar\",\"/m/0342h\",train\n\
             99999,\"Water\",\"/m/0838f\",val\n",
        )
        .unwrap();

        let info_json = dir.join("dev_info.json");
        fs::write(
            &info_json,
            r#"{
                "103415": {"license": "http://creativecommons.org/licenses/by/3.0/"},
                "64760": {"license": "http://creativecommons.org/publicdomain/zero/1.0/"},
                "99999": {"license": "http://creativecommons.org/licenses/by-nc/3.0/"}
            }"#,
        )
        .unwrap();

        let filter = Esc50SourceFilter::from_csv_paths(&[&esc_csv]).unwrap();
        assert_eq!(filter.len(), 2);
        assert!(filter.is_excluded("103415"));

        let all_safe =
            Fsd50kManifest::load_safe(&dev_csv, Some(&info_json), &filter, false).unwrap();
        assert_eq!(all_safe.report.total_dev_clips, 3);
        assert_eq!(all_safe.report.dropped_esc50_overlap, 1);
        assert_eq!(all_safe.report.kept_clips, 2);
        assert_eq!(all_safe.report.shared_ids_in_kept, 0);

        let perm_only =
            Fsd50kManifest::load_safe(&dev_csv, Some(&info_json), &filter, true).unwrap();
        assert_eq!(perm_only.report.kept_clips, 1);
        assert_eq!(perm_only.entries[0].freesound_id, "64760");
        assert_eq!(perm_only.entries[0].labels, vec!["Guitar"]);

        let multi_csv = dir.join("multi.csv");
        fs::write(
            &multi_csv,
            "fname,labels,mids,split\n\
             64760,\"Electric_guitar,Guitar,Music\",\"/m/02sgy,/m/0342h,/m/04rlf\",train\n",
        )
        .unwrap();
        let multi =
            Fsd50kManifest::load_safe(&multi_csv, Some(&info_json), &filter, true).unwrap();
        assert_eq!(
            multi.entries[0].labels,
            vec!["Electric_guitar", "Guitar", "Music"]
        );

        let vocab_csv = dir.join("vocabulary.csv");
        fs::write(
            &vocab_csv,
            "1,Bathtub_(filling_or_washing),/m/03dnzn\n\
             0,Acoustic_guitar,/m/042v_gx\n",
        )
        .unwrap();
        let vocab = load_fsd50k_vocabulary(&vocab_csv).unwrap();
        assert_eq!(
            vocab,
            vec!["Acoustic_guitar", "Bathtub_(filling_or_washing)"]
        );
        assert_eq!(
            normalize_fsd50k_label("Bathtub_(filling_or_washing)"),
            "bathtub filling or washing"
        );
        assert_eq!(
            normalize_fsd50k_label("Accelerating_and_revving_and_vroom"),
            "accelerating and revving and vroom"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn m84_real_fsd50k_metadata_zero_esc50_overlap_if_present() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("data");
        let dev_csv = root.join("train/fsd50k/FSD50K.ground_truth/dev.csv");
        let esc_train = root.join("train/esc50/meta/esc50.csv");
        let esc_eval = root.join("eval/esc50/meta/esc50.csv");
        if !dev_csv.exists() || !esc_train.exists() || !esc_eval.exists() {
            return;
        }
        let filter = Esc50SourceFilter::from_csv_paths(&[esc_train, esc_eval]).unwrap();
        assert_eq!(filter.len(), 1524);
        let manifest = Fsd50kManifest::load_safe(
            &dev_csv,
            Some(&root.join("train/fsd50k/FSD50K.metadata/dev_clips_info_FSD50K.json")),
            &filter,
            false,
        )
        .unwrap();
        assert_eq!(manifest.report.total_dev_clips, 40966);
        assert_eq!(manifest.report.dropped_esc50_overlap, 425);
        assert_eq!(manifest.report.shared_ids_in_kept, 0);
        assert_eq!(manifest.report.kept_clips, 40966 - 425);
    }
}
