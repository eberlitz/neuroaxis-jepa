//! Streaming download and safe extraction for WordNet 3.0 and CIFAR-100 archives.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use flate2::read::GzDecoder;
use tar::Archive;
use ureq::Agent;

use crate::IngestError;

pub const WORDNET_URL: &str = "https://wordnetcode.princeton.edu/3.0/WNdb-3.0.tar.gz";
pub const CIFAR100_URL: &str = "https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz";

const WORDNET_FILES: &[&str] = &[
    "data.noun",
    "data.verb",
    "data.adj",
    "data.adv",
    "index.noun",
    "index.verb",
    "index.adj",
    "index.adv",
];

const CIFAR100_FILES: &[&str] = &[
    "train.bin",
    "test.bin",
    "fine_label_names.txt",
    "coarse_label_names.txt",
];

/// Paths to the extracted local dataset directories.
#[derive(Debug, Clone)]
pub struct DatasetPaths {
    pub wordnet_dir: PathBuf,
    pub cifar100_dir: PathBuf,
}

/// Ensures Princeton WordNet 3.0 and CIFAR-100 binary files are downloaded, cached,
/// and extracted under `cache_dir`.
pub fn ensure_datasets(cache_dir: &Path) -> Result<DatasetPaths, IngestError> {
    let wordnet_dir = cache_dir.join("wordnet30");
    let cifar100_dir = cache_dir.join("cifar100");
    let downloads_dir = cache_dir.join("downloads");
    fs::create_dir_all(&downloads_dir).map_err(|source| IngestError::Io {
        path: downloads_dir.clone(),
        source,
    })?;

    ensure_archive_files(
        WORDNET_URL,
        &downloads_dir.join("WNdb-3.0.tar.gz"),
        &wordnet_dir,
        WORDNET_FILES,
    )?;

    ensure_archive_files(
        CIFAR100_URL,
        &downloads_dir.join("cifar-100-binary.tar.gz"),
        &cifar100_dir,
        CIFAR100_FILES,
    )?;

    Ok(DatasetPaths {
        wordnet_dir,
        cifar100_dir,
    })
}

fn ensure_archive_files(
    url: &str,
    archive_path: &Path,
    dest_dir: &Path,
    expected_files: &[&str],
) -> Result<(), IngestError> {
    let all_present = expected_files
        .iter()
        .all(|name| dest_dir.join(name).is_file());
    if all_present {
        return Ok(());
    }

    if !archive_path.is_file() {
        download_streaming(url, archive_path)?;
    }

    fs::create_dir_all(dest_dir).map_err(|source| IngestError::Io {
        path: dest_dir.to_path_buf(),
        source,
    })?;
    extract_selected_basenames(archive_path, dest_dir, expected_files)?;

    for name in expected_files {
        let p = dest_dir.join(name);
        if !p.is_file() {
            return Err(IngestError::MissingArchiveEntry {
                name: (*name).to_string(),
            });
        }
    }
    Ok(())
}

fn download_streaming(url: &str, dest_path: &Path) -> Result<(), IngestError> {
    let config = Agent::config_builder()
        .timeout_global(None)
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(60)))
        .build();
    let agent: Agent = config.into();

    let mut resp = agent.get(url).call().map_err(|err| IngestError::Http {
        url: url.to_string(),
        message: err.to_string(),
    })?;

    let part_path = dest_path.with_extension("part");
    {
        let mut out = File::create(&part_path).map_err(|source| IngestError::Io {
            path: part_path.clone(),
            source,
        })?;
        let mut reader = resp.body_mut().as_reader();
        let mut buf = vec![0u8; 64 * 1024];
        let mut downloaded = 0u64;
        let mut next_log = 16 * 1024 * 1024u64;
        loop {
            let n = reader.read(&mut buf).map_err(|source| IngestError::Io {
                path: part_path.clone(),
                source,
            })?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n]).map_err(|source| IngestError::Io {
                path: part_path.clone(),
                source,
            })?;
            downloaded += n as u64;
            if downloaded >= next_log {
                println!(
                    "  downloaded {:.1} MiB ({})...",
                    downloaded as f64 / (1024.0 * 1024.0),
                    dest_path
                        .file_name()
                        .map(|f| f.to_string_lossy().into_owned())
                        .unwrap_or_default()
                );
                next_log += 16 * 1024 * 1024;
            }
        }
        out.flush().map_err(|source| IngestError::Io {
            path: part_path.clone(),
            source,
        })?;
    }

    fs::rename(&part_path, dest_path).map_err(|source| IngestError::Io {
        path: dest_path.to_path_buf(),
        source,
    })?;
    Ok(())
}

fn extract_selected_basenames(
    archive_path: &Path,
    dest_dir: &Path,
    expected_files: &[&str],
) -> Result<(), IngestError> {
    let file = File::open(archive_path).map_err(|source| IngestError::Io {
        path: archive_path.to_path_buf(),
        source,
    })?;
    let gz = GzDecoder::new(file);
    let mut tar = Archive::new(gz);

    let entries = tar.entries().map_err(|source| IngestError::Io {
        path: archive_path.to_path_buf(),
        source,
    })?;

    for entry_res in entries {
        let mut entry = entry_res.map_err(|source| IngestError::Io {
            path: archive_path.to_path_buf(),
            source,
        })?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let Some(file_name) = entry
            .path()
            .ok()
            .and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned()))
        else {
            continue;
        };

        if expected_files.contains(&file_name.as_str()) {
            let target = dest_dir.join(&file_name);
            let tmp_target = dest_dir.join(format!("{file_name}.part"));
            {
                let mut out = File::create(&tmp_target).map_err(|source| IngestError::Io {
                    path: tmp_target.clone(),
                    source,
                })?;
                io::copy(&mut entry, &mut out).map_err(|source| IngestError::Io {
                    path: tmp_target.clone(),
                    source,
                })?;
            }
            fs::rename(&tmp_target, &target).map_err(|source| IngestError::Io {
                path: target,
                source,
            })?;
        }
    }

    Ok(())
}
