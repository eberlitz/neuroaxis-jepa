//! Pure-Rust task runner for `neuroaxis` dataset fetching & hygiene (`cargo xtask`).
//!
//! Uses only workspace dependencies (`serde`, `serde_json`, `thiserror`, `ureq`)
//! — zero `burn`, zero `image`, zero new `.sh`/`.py` scripts.
//!
//! Subcommands:
//! - `cargo xtask fetch-openwordnet-pt [--data-root data]`
//! - `cargo xtask fetch-cosmopedia [--data-root data] [--rows-per-config 6000]`
//! - `cargo xtask fetch-clevrer [--data-root data] [--qa-rows 5000] [--skip-videos]`
//! - `cargo xtask fetch-code-m122 [--data-root data] [--sc2-rows 20000]`
//! - `cargo xtask fetch-common-pile-m122 [--data-root data]`
//! - `cargo xtask fetch-m122-all [--data-root data] [--rows-per-config 6000] [--qa-rows 5000] [--sc2-rows 20000] [--skip-videos]`
//! - `cargo xtask fetch-coco-eval [--data-root data]`
//! - `cargo xtask fetch-speech-commands [--data-root data]`
//! - `cargo xtask fetch-vg-graphs [--data-root data]`
//! - `cargo xtask fetch-atomic2020 [--data-root data] [--max-rows 200000]`
//! - `cargo xtask fetch-base-datasets [--data-root data]`
//! - `cargo xtask audit-licenses [--data-root data]`

mod downloaders;
mod m139_shards;
mod realizer_data;
mod trimodal;
mod vision3d_shards;

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::Value;
use thiserror::Error;

const MIN_FREE_DISK_GIB: f64 = 100.0;
const USER_AGENT: &str = "neuroaxis-xtask/0.1 (permissive research corpus)";
const OWN_PT_URL: &str =
    "https://github.com/own-pt/openWordnet-PT/releases/download/v1.1.0/own-pt-2026.04.07.tar.xz";
const OWN_PT_XML_MEMBER: &str = "own-pt/own-pt-2026.04.07.xml";
const COSMOPEDIA_CONFIGS: &[&str] = &["stories", "wikihow", "khanacademy", "openstax"];
const CLEVRER_QA_CONFIGS: &[&str] = &["descriptive", "explanatory", "predictive", "counterfactual"];
const CLEVRER_VIDEO_ZIP_URL: &str =
    "https://huggingface.co/datasets/pengxiang/clevrer/resolve/main/video_train.zip";
const COMMITPACKFT_LANGS: &[&str] = &[
    "rust",
    "python",
    "go",
    "typescript",
    "javascript",
    "html",
    "css",
];
const COMMITPACKFT_BASE_URL: &str =
    "https://huggingface.co/datasets/bigcode/commitpackft/resolve/main/data";
const BACKOFF_429_SECS: &[u64] = &[15, 30, 60, 90, 120];
const HF_DATASETS_SERVER_SLEEP_MS: u64 = 1100;

const COMMON_PILE_LIBRETEXTS_URL: &str =
    "https://huggingface.co/datasets/common-pile/libretexts_filtered/resolve/main/libretexts-0000.json.gz";
const COMMON_PILE_PRESSBOOKS_URL: &str =
    "https://huggingface.co/datasets/common-pile/pressbooks_filtered/resolve/main/pressbooks-0000.json.gz";
const COMMON_PILE_OERCOMMONS_URL: &str =
    "https://huggingface.co/datasets/common-pile/oercommons_filtered/resolve/main/oercommons-0000.json.gz";
const COMMON_PILE_PEPS_URL: &str =
    "https://huggingface.co/datasets/common-pile/python_enhancement_proposals_filtered/resolve/main/peps-dolma-0000.json.gz";
const COMMON_PILE_DPI_URL: &str =
    "https://huggingface.co/datasets/common-pile/data_provenance_initiative_filtered/resolve/main/dpi-common-pile-0000.json.gz";
const COMMON_PILE_GHARCHIVE_URL: &str =
    "https://huggingface.co/datasets/common-pile/github_archive_filtered/resolve/main/gharchive-dolma-0000.json.gz";
const COMMON_PILE_STACKV2_EDU_SHARDS: &[(&str, &str, &str)] = &[
    (
        "rust",
        "Rust",
        "https://huggingface.co/datasets/common-pile/stackv2_edu_filtered/resolve/main/stack-edu-0086.json.gz",
    ),
    (
        "python",
        "Python",
        "https://huggingface.co/datasets/common-pile/stackv2_edu_filtered/resolve/main/stack-edu-0080.json.gz",
    ),
    (
        "go",
        "Go",
        "https://huggingface.co/datasets/common-pile/stackv2_edu_filtered/resolve/main/stack-edu-0035.json.gz",
    ),
    (
        "javascript",
        "JavaScript",
        "https://huggingface.co/datasets/common-pile/stackv2_edu_filtered/resolve/main/stack-edu-0050.json.gz",
    ),
    (
        "typescript",
        "TypeScript",
        "https://huggingface.co/datasets/common-pile/stackv2_edu_filtered/resolve/main/stack-edu-0094.json.gz",
    ),
];
const MIB: usize = 1024 * 1024;

#[derive(Debug, Error)]
enum XtaskError {
    #[error("invalid CLI arguments: {0}")]
    Cli(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("HTTP error for '{url}': {msg}")]
    Http { url: String, msg: String },
    #[error("external command '{cmd}' failed: {msg}")]
    Cmd { cmd: String, msg: String },
    #[error("insufficient disk space: {free_gib:.1} GiB free (minimum {min_gib:.1} GiB)")]
    LowDisk { free_gib: f64, min_gib: f64 },
    #[error("license audit failed with {0} violation(s)")]
    LicenseAudit(usize),
}

fn download_url_atomic(url: &str, dest: &Path) -> Result<(), XtaskError> {
    if dest.is_file() && fs::metadata(dest).map(|m| m.len() > 0).unwrap_or(false) {
        println!("[xtask] skip existing {}", dest.display());
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let part = dest.with_extension(format!(
        "{}.part",
        dest.extension().and_then(|e| e.to_str()).unwrap_or("tmp")
    ));
    println!("[xtask] downloading {url} -> {}", dest.display());
    let status = Command::new("curl")
        .args([
            "-fSL",
            "-C",
            "-",
            "--retry",
            "5",
            "--retry-delay",
            "5",
            "--connect-timeout",
            "30",
            "--user-agent",
            USER_AGENT,
            "-o",
        ])
        .arg(&part)
        .arg(url)
        .status()
        .map_err(|e| XtaskError::Cmd {
            cmd: "curl".to_string(),
            msg: e.to_string(),
        })?;
    if !status.success() {
        return Err(XtaskError::Cmd {
            cmd: "curl".to_string(),
            msg: format!("exit={status} for {url}"),
        });
    }
    fs::rename(&part, dest)?;
    Ok(())
}

fn sanitize_atomic_tsv_field(raw: &str) -> String {
    raw.replace(['\t', '\n', '\r'], " ").trim().to_string()
}

fn is_speech_command_excluded(rel_path: &str, excluded: &std::collections::HashSet<String>) -> bool {
    let norm = rel_path.trim().replace('\\', "/");
    if norm.starts_with("_background_noise_/") {
        return false;
    }
    excluded.contains(&norm)
}

fn fetch_coco_eval(data_root: &Path) -> Result<(), XtaskError> {
    let coco_dir = data_root.join("eval").join("coco2017");
    let archive_dir = data_root.join("cache").join("datasets").join("archives");
    fs::create_dir_all(&coco_dir)?;
    fs::create_dir_all(&archive_dir)?;

    let ann_dir = coco_dir.join("annotations");
    if !ann_dir.join("captions_val2017.json").is_file()
        || !ann_dir.join("instances_val2017.json").is_file()
    {
        let ann_zip = archive_dir.join("annotations_trainval2017.zip");
        download_url_atomic(
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            &ann_zip,
        )?;
        let st = Command::new("unzip")
            .args(["-q", "-o"])
            .arg(&ann_zip)
            .args(["annotations/captions_val2017.json", "annotations/instances_val2017.json", "-d"])
            .arg(&coco_dir)
            .status()
            .map_err(|e| XtaskError::Cmd {
                cmd: "unzip".to_string(),
                msg: e.to_string(),
            })?;
        if !st.success() {
            return Err(XtaskError::Cmd {
                cmd: "unzip".to_string(),
                msg: format!("exit={st} unpacking COCO annotations"),
            });
        }
    } else {
        println!("[xtask] COCO val2017 annotations already present");
    }

    let val_dir = coco_dir.join("val2017");
    let jpg_count = fs::read_dir(&val_dir)
        .ok()
        .map(|it| {
            it.filter_map(Result::ok)
                .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("jpg"))
                .count()
        })
        .unwrap_or(0);
    if jpg_count < 4900 {
        let val_zip = archive_dir.join("val2017.zip");
        download_url_atomic("http://images.cocodataset.org/zips/val2017.zip", &val_zip)?;
        let st = Command::new("unzip")
            .args(["-q", "-o"])
            .arg(&val_zip)
            .args(["val2017/*.jpg", "-d"])
            .arg(&coco_dir)
            .status()
            .map_err(|e| XtaskError::Cmd {
                cmd: "unzip".to_string(),
                msg: e.to_string(),
            })?;
        if !st.success() {
            return Err(XtaskError::Cmd {
                cmd: "unzip".to_string(),
                msg: format!("exit={st} unpacking COCO val2017 images"),
            });
        }
    } else {
        println!("[xtask] COCO val2017 images already present ({jpg_count} JPGs)");
    }
    Ok(())
}

fn fetch_speech_commands(data_root: &Path) -> Result<(), XtaskError> {
    let out_dir = data_root.join("train").join("speech_commands_v2");
    if out_dir.join("validation_list.txt").is_file() && out_dir.join("testing_list.txt").is_file() {
        println!("[xtask] Speech Commands v2 already present at {}", out_dir.display());
        return Ok(());
    }
    let tmp_dir = data_root.join("cache").join(".tmp_speech_cmd");
    let archive = tmp_dir.join("speech_commands_v0.02.tar.gz");
    let extract_dir = tmp_dir.join("extract");
    fs::create_dir_all(&extract_dir)?;
    download_url_atomic(
        "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
        &archive,
    )?;
    let st = Command::new("tar")
        .args(["-xzf"])
        .arg(&archive)
        .args(["-C"])
        .arg(&extract_dir)
        .status()
        .map_err(|e| XtaskError::Cmd {
            cmd: "tar".to_string(),
            msg: e.to_string(),
        })?;
    if !st.success() {
        return Err(XtaskError::Cmd {
            cmd: "tar".to_string(),
            msg: format!("exit={st} extracting Speech Commands v2"),
        });
    }

    let mut excluded = std::collections::HashSet::new();
    fs::create_dir_all(&out_dir)?;
    for list_name in ["testing_list.txt", "validation_list.txt"] {
        let lp = extract_dir.join(list_name);
        if lp.is_file() {
            let content = fs::read_to_string(&lp)?;
            for line in content.lines() {
                let rel = line.trim().replace('\\', "/");
                if !rel.is_empty() {
                    excluded.insert(rel);
                }
            }
            fs::copy(&lp, out_dir.join(list_name))?;
        }
    }

    let mut kept = 0usize;
    for entry in fs::read_dir(&extract_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let cat = entry.file_name().to_string_lossy().into_owned();
        let dst_cat = out_dir.join(&cat);
        fs::create_dir_all(&dst_cat)?;
        for wav in fs::read_dir(entry.path())? {
            let wav = wav?;
            let wp = wav.path();
            if wp.extension().and_then(|e| e.to_str()) != Some("wav") {
                continue;
            }
            let fname = wav.file_name().to_string_lossy().into_owned();
            let rel = format!("{cat}/{fname}");
            if is_speech_command_excluded(&rel, &excluded) {
                continue;
            }
            fs::rename(&wp, dst_cat.join(&fname))?;
            kept += 1;
        }
    }
    let _ = fs::remove_dir_all(&tmp_dir);
    write_attribution(
        &out_dir.join("ATTRIBUTION.json"),
        &AttributionMeta {
            dataset: "Google Speech Commands v2 (train split only)",
            source_url: "https://arxiv.org/abs/1804.03209",
            license: "CC-BY-4.0",
            tier: "Permissive",
            synthetic_model: None,
            disclosure: "testing_list.txt and validation_list.txt excluded from training",
            item_count: kept,
        },
    )?;
    println!("[xtask] Speech Commands v2 ready: {kept} train WAVs");
    Ok(())
}

fn fetch_vg_graphs(data_root: &Path) -> Result<(), XtaskError> {
    let vg_dir = data_root.join("train").join("visual_genome");
    fs::create_dir_all(&vg_dir)?;
    let files = [
        "image_data.json",
        "relationships.json",
        "attributes.json",
        "region_descriptions.json",
    ];
    for base in files {
        let json_path = vg_dir.join(base);
        if json_path.is_file() && fs::metadata(&json_path).map(|m| m.len() > 0).unwrap_or(false) {
            println!("[xtask] visual_genome/{base}: already present");
            continue;
        }
        let zip_path = vg_dir.join(format!("{base}.zip"));
        let url = format!("https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/{base}.zip");
        download_url_atomic(&url, &zip_path)?;
        let st = Command::new("unzip")
            .args(["-o", "-q"])
            .arg(&zip_path)
            .args(["-d"])
            .arg(&vg_dir)
            .status()
            .map_err(|e| XtaskError::Cmd {
                cmd: "unzip".to_string(),
                msg: e.to_string(),
            })?;
        if !st.success() {
            return Err(XtaskError::Cmd {
                cmd: "unzip".to_string(),
                msg: format!("exit={st} unpacking visual_genome/{base}.zip"),
            });
        }
        let _ = fs::remove_file(&zip_path);
        println!("[xtask] visual_genome/{base}: extracted (zip removed)");
    }
    write_attribution(
        &vg_dir.join("ATTRIBUTION.json"),
        &AttributionMeta {
            dataset: "Visual Genome scene graphs (JSON only, zero raw images)",
            source_url: "https://homes.cs.washington.edu/~ranjay/visualgenome/about.html",
            license: "CC-BY-4.0",
            tier: "Permissive",
            synthetic_model: None,
            disclosure: "scene graph annotations only; zero raw image pixels downloaded",
            item_count: files.len(),
        },
    )?;
    Ok(())
}

fn fetch_atomic2020(data_root: &Path, max_rows: usize) -> Result<(), XtaskError> {
    let out_dir = data_root.join("train").join("atomic2020");
    let out_tsv = out_dir.join("train.tsv");
    if out_tsv.is_file() && fs::metadata(&out_tsv).map(|m| m.len() > 0).unwrap_or(false) {
        println!("[xtask] atomic2020/train.tsv already present");
        return Ok(());
    }
    fs::create_dir_all(&out_dir)?;
    let tmp_tsv = out_dir.join("train.tsv.tmp");
    let mut writer = BufWriter::new(File::create(&tmp_tsv)?);
    writeln!(writer, "head\trelation\ttail")?;

    let mut offset = 0usize;
    let mut written = 0usize;
    let page_len = 100usize;
    while written < max_rows {
        let len = page_len.min(max_rows - written);
        let url = format!(
            "https://datasets-server.huggingface.co/rows?dataset=Estwld%2Fatomic2020-origin&config=default&split=train&offset={offset}&length={len}"
        );
        let val = fetch_json_with_retry(&url, 5)?;
        let Some(rows) = val.get("rows").and_then(|r| r.as_array()) else {
            break;
        };
        if rows.is_empty() {
            break;
        }
        for item in rows {
            let Some(row) = item.get("row") else {
                continue;
            };
            let head = row
                .get("event")
                .or_else(|| row.get("head"))
                .and_then(|v| v.as_str())
                .map(sanitize_atomic_tsv_field)
                .unwrap_or_default();
            let rel = row
                .get("relation")
                .and_then(|v| v.as_str())
                .map(sanitize_atomic_tsv_field)
                .unwrap_or_default();
            let tail = row
                .get("tail")
                .and_then(|v| v.as_str())
                .map(sanitize_atomic_tsv_field)
                .unwrap_or_default();
            if head.is_empty() || rel.is_empty() || tail.is_empty() {
                continue;
            }
            writeln!(writer, "{head}\t{rel}\t{tail}")?;
            written += 1;
        }
        offset += rows.len();
        thread::sleep(Duration::from_millis(HF_DATASETS_SERVER_SLEEP_MS));
    }
    writer.flush()?;
    drop(writer);
    fs::rename(&tmp_tsv, &out_tsv)?;
    write_attribution(
        &out_dir.join("ATTRIBUTION.json"),
        &AttributionMeta {
            dataset: "ATOMIC 2020 (train split only)",
            source_url: "https://huggingface.co/datasets/Estwld/atomic2020-origin",
            license: "CC-BY-4.0",
            tier: "Permissive",
            synthetic_model: None,
            disclosure: "train split only; dev/test excluded",
            item_count: written,
        },
    )?;
    println!("[xtask] atomic2020/train.tsv: wrote {written} rows");
    Ok(())
}

const BANNED_PATH_TOKENS: &[&str] = &[
    "cc3m",
    "flickr30k",
    "conceptnet",
    "polyglot_code",
    "cifar100",
    "simplewiki",
    "ptwiki",
    "eswiki",
    "dewiki",
    "tinystories",
    "sciq",
    "openbookqa",
    "trimodal_downloads",
    "rosetta",
];

const BANNED_LICENSE_TOKENS: &[&str] = &[
    "by-sa",
    "by-nc",
    "gfdl",
    "gpl",
    "lgpl",
    "agpl",
    "synthetic-restricted",
    "unclear",
];

fn audit_licenses_in_root(data_root: &Path) -> Result<Vec<String>, XtaskError> {
    let mut violations = Vec::new();
    let train_dir = data_root.join("train");
    let cache_dir = data_root.join("cache");
    for root in [&train_dir, &cache_dir] {
        if !root.exists() {
            continue;
        }
        walk_audit_dir(root, &train_dir, &mut violations)?;
    }
    violations.sort();
    Ok(violations)
}

fn walk_audit_dir(
    dir: &Path,
    train_dir: &Path,
    violations: &mut Vec<String>,
) -> Result<(), XtaskError> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name_lc = entry.file_name().to_string_lossy().to_ascii_lowercase();

        // Check banned tokens in directory/file names
        if BANNED_PATH_TOKENS.iter().any(|tok| name_lc.contains(tok)) {
            violations.push(format!("banned path token in '{}'", path.display()));
        }
        // Specific rule: data/train/esc50 is forbidden (eval/esc50 is outside train/cache)
        if path == train_dir.join("esc50") {
            violations.push(format!("banned training dataset '{}'", path.display()));
        }

        let ft = entry.file_type()?;
        if ft.is_dir() {
            walk_audit_dir(&path, train_dir, violations)?;
        } else if name_lc == "attribution.json" {
            let raw = fs::read_to_string(&path)?;
            let parsed: Value = serde_json::from_str(&raw).map_err(|e| {
                XtaskError::Cli(format!("invalid JSON in '{}': {e}", path.display()))
            })?;
            for field in ["license", "tier"] {
                if let Some(val) = parsed.get(field).and_then(|v| v.as_str()) {
                    let val_lc = val.to_ascii_lowercase();
                    if let Some(hit) = BANNED_LICENSE_TOKENS
                        .iter()
                        .find(|tok| val_lc.contains(**tok))
                    {
                        violations.push(format!(
                            "banned {field} token '{hit}' (value='{val}') in '{}'",
                            path.display()
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

fn run_audit_licenses(data_root: &Path) -> Result<(), XtaskError> {
    let violations = audit_licenses_in_root(data_root)?;
    if violations.is_empty() {
        println!(
            "[audit-licenses] PASS: 0 violations under '{}/train' and '{}/cache'",
            data_root.display(),
            data_root.display()
        );
        Ok(())
    } else {
        eprintln!(
            "[audit-licenses] FAIL: {} violation(s) found:",
            violations.len()
        );
        for v in &violations {
            eprintln!("  - {v}");
        }
        Err(XtaskError::LicenseAudit(violations.len()))
    }
}

#[derive(Debug, Clone, Serialize)]
struct AttributionMeta<'a> {
    dataset: &'a str,
    source_url: &'a str,
    license: &'a str,
    tier: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    synthetic_model: Option<&'a str>,
    disclosure: &'a str,
    item_count: usize,
}

fn free_disk_gib(path: &Path) -> Result<f64, XtaskError> {
    let check = if path.exists() {
        path
    } else {
        Path::new(".")
    };
    let out = Command::new("df")
        .args(["-PB1", &check.to_string_lossy()])
        .output()
        .map_err(|e| XtaskError::Cmd {
            cmd: "df".to_string(),
            msg: e.to_string(),
        })?;
    if !out.status.success() {
        return Err(XtaskError::Cmd {
            cmd: "df".to_string(),
            msg: String::from_utf8_lossy(&out.stderr).into_owned(),
        });
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let avail_bytes = stdout
        .lines()
        .nth(1)
        .and_then(|line| line.split_whitespace().nth(3))
        .and_then(|v| v.parse::<u64>().ok())
        .ok_or_else(|| XtaskError::Cmd {
            cmd: "df".to_string(),
            msg: format!("could not parse df output: {stdout}"),
        })?;
    Ok(avail_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

fn count_existing_lines(path: &Path) -> usize {
    let Ok(f) = File::open(path) else {
        return 0;
    };
    BufReader::new(f)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .count()
}

fn write_attribution(path: &Path, meta: &AttributionMeta<'_>) -> Result<(), XtaskError> {
    let tmp = path.with_extension("json.tmp");
    let json = serde_json::to_string_pretty(meta)?;
    fs::write(&tmp, format!("{json}\n"))?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn is_permissive_spdx(lic: &str) -> bool {
    matches!(
        lic.trim().to_ascii_lowercase().as_str(),
        "mit"
            | "apache-2.0"
            | "bsd-2-clause"
            | "bsd-3-clause"
            | "isc"
            | "unlicense"
            | "cc0-1.0"
            | "0bsd"
            | "zlib"
    )
}

fn is_permissive_common_pile_token(tok: &str) -> bool {
    let s = tok.trim().to_ascii_lowercase();
    if s.is_empty() {
        return false;
    }
    // Hard denylist FIRST (fail closed against share-alike, non-commercial, ND, and copyleft).
    const DENY: &[&str] = &[
        "share-alike",
        "sharealike",
        "by-sa",
        "cc-by-sa",
        "non-commercial",
        "noncommercial",
        "by-nc",
        "cc-by-nc",
        "by-nd",
        "no-deriv",
        "gpl",
        "lgpl",
        "agpl",
        "gfdl",
        "copyleft",
        "mpl-",
        "mpl ",
        "epl-",
        "cddl",
        "open publication",
        "proprietary",
        "all rights reserved",
        "unknown",
        "unspecified",
    ];
    if DENY.iter().any(|pat| s.contains(pat)) {
        return false;
    }
    if is_permissive_spdx(&s) {
        return true;
    }
    if matches!(
        s.as_str(),
        "public domain"
            | "cc0"
            | "cc0 1.0"
            | "cc-0"
            | "cc-by-4.0"
            | "cc-by-3.0"
            | "cc-by-2.5"
            | "cc-by-2.0"
            | "cc-by-1.0"
            | "cc by 4.0"
            | "cc by 3.0"
            | "cc by 2.5"
            | "cc by 2.0"
            | "cc by 1.0"
            | "cc by"
            | "cc-by"
            | "mit license"
            | "apache 2.0"
            | "apache-2"
            | "apache 2"
            | "apache 2 license"
            | "bsd"
            | "bsd-3-clause-clear"
            | "bsd-2-clause-freebsd"
            | "bsd-2-clause-netbsd"
            | "artistic-2.0"
            | "bsl-1.0"
            | "postgresql"
            | "odc-by"
            | "odc-by-1.0"
            | "pddl"
            | "pddl-1.0"
    ) {
        return true;
    }
    const ALLOW_PREFIXES: &[&str] = &[
        "creative commons - attribution -",
        "creative commons - cc0",
        "creative commons zero",
        "public domain",
        "apache 2 license",
        "apache license 2",
        "mit license",
        "bsd ",
    ];
    if ALLOW_PREFIXES.iter().any(|p| s.starts_with(p)) {
        return true;
    }
    s.contains("creativecommons.org/licenses/by/")
        || s.contains("creativecommons.org/publicdomain/")
}

fn push_license_str(raw: &str, out: &mut Vec<String>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    if !trimmed.contains("://") && trimmed.contains(',') {
        for part in trimmed.split(',') {
            let p = part.trim();
            if !p.is_empty() {
                out.push(p.to_string());
            }
        }
    } else {
        out.push(trimmed.to_string());
    }
}

fn extract_common_pile_licenses(meta: &Value) -> Vec<String> {
    let mut out = Vec::new();
    for field in ["license", "detected_licenses"] {
        match meta.get(field) {
            Some(Value::String(s)) => push_license_str(s, &mut out),
            Some(Value::Array(arr)) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        push_license_str(s, &mut out);
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn is_common_pile_permissive(meta: &Value) -> bool {
    let tokens = extract_common_pile_licenses(meta);
    !tokens.is_empty() && tokens.iter().all(|t| is_permissive_common_pile_token(t))
}

fn fetch_json_with_retry(url: &str, max_retries: usize) -> Result<Value, XtaskError> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(30)))
        .user_agent(USER_AGENT)
        .build()
        .new_agent();
    let hf_token = env::var("HF_TOKEN").ok().filter(|s| !s.trim().is_empty());
    let mut last_err = String::new();
    for attempt in 0..=max_retries {
        let mut req = agent.get(url);
        if let Some(ref tok) = hf_token {
            req = req.header("Authorization", &format!("Bearer {}", tok.trim()));
        }
        match req.call() {
            Ok(mut resp) => match resp.body_mut().read_to_string() {
                Ok(body) => {
                    return serde_json::from_str::<Value>(&body).map_err(XtaskError::Json);
                }
                Err(e) => last_err = format!("read body failed: {e}"),
            },
            Err(e) => last_err = e.to_string(),
        }
        if attempt < max_retries {
            if last_err.contains("429") {
                let secs = BACKOFF_429_SECS
                    .get(attempt)
                    .copied()
                    .unwrap_or(*BACKOFF_429_SECS.last().unwrap_or(&120));
                eprintln!(
                    "[xtask] HTTP 429 on {url}; backing off {secs}s (retry {}/{max_retries})",
                    attempt + 1
                );
                thread::sleep(Duration::from_secs(secs));
            } else {
                let sleep_ms = 1200u64.saturating_mul((attempt + 1) as u64);
                thread::sleep(Duration::from_millis(sleep_ms));
            }
        }
    }
    Err(XtaskError::Http {
        url: url.to_string(),
        msg: last_err,
    })
}

fn url_encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(*b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn unescape_xml(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch != '&' {
            out.push(ch);
            continue;
        }
        let mut ent = String::new();
        let mut closed = false;
        for ec in chars.by_ref() {
            if ec == ';' {
                closed = true;
                break;
            }
            if ent.len() > 10 {
                break;
            }
            ent.push(ec);
        }
        if !closed {
            out.push('&');
            out.push_str(&ent);
            continue;
        }
        match ent.as_str() {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            num if num.starts_with('#') => {
                let parsed = if let Some(hex) = num.strip_prefix("#x").or_else(|| num.strip_prefix("#X")) {
                    u32::from_str_radix(hex, 16).ok()
                } else {
                    num[1..].parse::<u32>().ok()
                };
                if let Some(c) = parsed.and_then(char::from_u32) {
                    out.push(c);
                }
            }
            other => {
                out.push('&');
                out.push_str(other);
                out.push(';');
            }
        }
    }
    out
}

fn extract_xml_attr(tag: &str, attr: &str) -> Option<String> {
    let needle_dq = format!("{attr}=\"");
    if let Some(start) = tag.find(&needle_dq) {
        let rest = &tag[start + needle_dq.len()..];
        let end = rest.find('"')?;
        return Some(unescape_xml(&rest[..end]));
    }
    let needle_sq = format!("{attr}='");
    if let Some(start) = tag.find(&needle_sq) {
        let rest = &tag[start + needle_sq.len()..];
        let end = rest.find('\'')?;
        return Some(unescape_xml(&rest[..end]));
    }
    None
}

fn normalize_own_pt_synset(raw: &str) -> Option<&str> {
    let stripped = raw.strip_prefix("own-pt-synset-").unwrap_or(raw);
    if stripped.len() >= 3 && stripped.contains('-') {
        Some(stripped)
    } else {
        None
    }
}

type SynsetEntryList = Vec<(String, String)>;

/// Parses OpenWordNet-PT WN-LMF XML into `(synset_id, "lemma"|"def", value)` rows.
fn parse_own_pt_lmf_xml(xml: &str) -> (SynsetEntryList, SynsetEntryList) {
    let mut lemmas: SynsetEntryList = Vec::new();
    let mut defs: SynsetEntryList = Vec::new();

    let mut cur_lemma: Option<String> = None;
    let mut cur_synset: Option<String> = None;

    for raw_line in xml.lines() {
        let line = raw_line.trim();
        if line.starts_with("<LexicalEntry ") || line.starts_with("</LexicalEntry>") {
            cur_lemma = None;
        } else if line.starts_with("<Lemma ") {
            cur_lemma = extract_xml_attr(line, "writtenForm")
                .map(|s| s.replace(['\t', '\r', '\n'], " ").trim().to_string())
                .filter(|s| !s.is_empty());
        } else if line.starts_with("<Sense ") {
            if let (Some(lemma), Some(syn_raw)) = (&cur_lemma, extract_xml_attr(line, "synset")) {
                if let Some(syn) = normalize_own_pt_synset(&syn_raw) {
                    lemmas.push((syn.to_string(), lemma.clone()));
                }
            }
        } else if line.starts_with("<Synset ") {
            cur_synset = extract_xml_attr(line, "id")
                .and_then(|s| normalize_own_pt_synset(&s).map(str::to_string));
        } else if line.starts_with("</Synset>") {
            cur_synset = None;
        } else if line.starts_with("<Definition>") || line.starts_with("<Definition ") {
            if let Some(syn) = &cur_synset {
                if let (Some(gt), Some(end)) = (line.find('>'), line.find("</Definition>")) {
                    if end > gt {
                        let txt = unescape_xml(&line[gt + 1..end])
                            .replace(['\t', '\r', '\n'], " ")
                            .trim()
                            .to_string();
                        if !txt.is_empty() {
                            defs.push((syn.clone(), txt));
                        }
                    }
                }
            }
        }
    }
    (lemmas, defs)
}

fn fetch_openwordnet_pt(data_root: &Path) -> Result<(), XtaskError> {
    let out_dir = data_root.join("train").join("wordnet_pt");
    fs::create_dir_all(&out_dir)?;

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_tar = env::temp_dir().join(format!("own_pt_{}_{nanos}.tar.xz", std::process::id()));
    println!("[xtask] downloading own-pt/openWordnet-PT v1.1.0 (CC BY 4.0) from {OWN_PT_URL}...");
    let dl = Command::new("curl")
        .args([
            "-fsSL",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "-A",
            USER_AGENT,
            "-o",
            &tmp_tar.to_string_lossy(),
            OWN_PT_URL,
        ])
        .status()
        .map_err(|e| XtaskError::Cmd {
            cmd: "curl".to_string(),
            msg: e.to_string(),
        })?;
    if !dl.success() {
        let _ = fs::remove_file(&tmp_tar);
        return Err(XtaskError::Cmd {
            cmd: "curl".to_string(),
            msg: format!("failed to download {OWN_PT_URL}"),
        });
    }

    let xml_out = Command::new("tar")
        .args(["-xJOf", &tmp_tar.to_string_lossy(), OWN_PT_XML_MEMBER])
        .output()
        .map_err(|e| XtaskError::Cmd {
            cmd: "tar".to_string(),
            msg: e.to_string(),
        })?;
    let _ = fs::remove_file(&tmp_tar);
    if !xml_out.status.success() {
        return Err(XtaskError::Cmd {
            cmd: "tar".to_string(),
            msg: String::from_utf8_lossy(&xml_out.stderr).into_owned(),
        });
    }

    let xml_str = String::from_utf8_lossy(&xml_out.stdout);
    let (lemmas, defs) = parse_own_pt_lmf_xml(&xml_str);
    println!(
        "[xtask] parsed own-pt XML: lemmas={} defs={}",
        lemmas.len(),
        defs.len()
    );
    if lemmas.len() < 10_000 {
        return Err(XtaskError::Cmd {
            cmd: "parse_own_pt_lmf_xml".to_string(),
            msg: format!("expected >= 10,000 lemmas, got {}", lemmas.len()),
        });
    }

    let tab_path = out_dir.join("wn-data-por.tab");
    let tmp_tab = out_dir.join("wn-data-por.tab.tmp");
    {
        let mut w = BufWriter::new(File::create(&tmp_tab)?);
        writeln!(
            w,
            "# OpenWN-PT\tpor\thttps://github.com/own-pt/openWordnet-PT\tCC BY 4.0"
        )?;
        for (syn, lemma) in &lemmas {
            writeln!(w, "{syn}\tlemma\t{lemma}")?;
        }
        for (syn, def) in &defs {
            writeln!(w, "{syn}\tdef\t{def}")?;
        }
        w.flush()?;
    }
    fs::rename(&tmp_tab, &tab_path)?;

    let meta = AttributionMeta {
        dataset: "own-pt/openWordnet-PT (v1.1.0, 2026.04.07)",
        source_url: OWN_PT_URL,
        license: "CC-BY-4.0",
        tier: "Permissive",
        synthetic_model: None,
        disclosure: "Replaces omwn/omw-data CC BY-SA 3.0 wn-data-por.tab snapshot.",
        item_count: lemmas.len() + defs.len(),
    };
    write_attribution(&out_dir.join("ATTRIBUTION.json"), &meta)?;
    println!(
        "[xtask] wrote {} ({} lemmas + {} defs, CC BY 4.0)",
        tab_path.display(),
        lemmas.len(),
        defs.len()
    );
    Ok(())
}

fn fetch_hf_rows_to_jsonl(
    dataset: &str,
    config: &str,
    split: &str,
    out_path: &Path,
    target_rows: usize,
    mut transform: impl FnMut(&Value) -> Option<Value>,
) -> Result<usize, XtaskError> {
    let mut fetched = count_existing_lines(out_path);
    if fetched >= target_rows {
        println!(
            "[xtask] {dataset}/{config} ({split}): already has {fetched}/{target_rows} rows"
        );
        return Ok(fetched);
    }
    let mut offset = fetched;
    let file = OpenOptions::new().create(true).append(true).open(out_path)?;
    let mut writer = BufWriter::new(file);

    println!(
        "[xtask] {dataset}/{config} ({split}): resuming at {fetched}/{target_rows} -> {}",
        out_path.display()
    );
    while fetched < target_rows {
        let length = 100usize.min(target_rows - fetched);
        let url = format!(
            "https://datasets-server.huggingface.co/rows?dataset={}&config={}&split={}&offset={offset}&length={length}",
            url_encode_query(dataset),
            url_encode_query(config),
            url_encode_query(split),
        );
        let data = match fetch_json_with_retry(&url, 8) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[xtask] stopping {dataset}/{config} early at {fetched}: {e}");
                break;
            }
        };
        let Some(rows) = data.get("rows").and_then(Value::as_array) else {
            break;
        };
        if rows.is_empty() {
            break;
        }
        let mut wrote_in_page = 0usize;
        for item in rows {
            let row = item.get("row").unwrap_or(item);
            if let Some(clean) = transform(row) {
                let line = serde_json::to_string(&clean)?;
                writeln!(writer, "{line}")?;
                fetched += 1;
                wrote_in_page += 1;
            }
        }
        writer.flush()?;
        offset += rows.len();
        if fetched.is_multiple_of(1000) || wrote_in_page == 0 {
            println!("[xtask]   {dataset}/{config}: {fetched}/{target_rows} rows");
        }
        thread::sleep(Duration::from_millis(HF_DATASETS_SERVER_SLEEP_MS));
    }
    writer.flush()?;
    println!("[xtask] {dataset}/{config}: done ({fetched} rows)");
    Ok(fetched)
}

fn fetch_cosmopedia(data_root: &Path, rows_per_config: usize) -> Result<(), XtaskError> {
    let out_dir = data_root.join("train").join("cosmopedia_m122");
    fs::create_dir_all(&out_dir)?;
    let mut total_rows = 0usize;

    for &cfg in COSMOPEDIA_CONFIGS {
        let out_path = out_dir.join(format!("{cfg}.jsonl"));
        let n = fetch_hf_rows_to_jsonl(
            "HuggingFaceTB/cosmopedia",
            cfg,
            "train",
            &out_path,
            rows_per_config,
            |row| {
                let text = row.get("text")?.as_str()?.trim();
                if text.is_empty() {
                    return None;
                }
                let prompt = row.get("prompt").and_then(Value::as_str).unwrap_or("");
                let format = row.get("format").and_then(Value::as_str).unwrap_or("");
                let audience = row.get("audience").and_then(Value::as_str).unwrap_or("");
                Some(serde_json::json!({
                    "config": cfg,
                    "prompt": prompt,
                    "text": text,
                    "format": format,
                    "audience": audience,
                    "license": "Apache-2.0",
                    "synthetic_model": "Mixtral-8x7B-Instruct-v0.1"
                }))
            },
        )?;
        total_rows += n;
    }

    let meta = AttributionMeta {
        dataset: "HuggingFaceTB/cosmopedia (stories, wikihow, khanacademy, openstax)",
        source_url: "https://huggingface.co/datasets/HuggingFaceTB/cosmopedia",
        license: "Apache-2.0",
        tier: "Synthetic-distillable",
        synthetic_model: Some("Mixtral-8x7B-Instruct-v0.1"),
        disclosure: "Synthetic text generated by Mixtral-8x7B-Instruct-v0.1 (Apache-2.0); disclose provenance and 13-gram eval-dedup before training (D-066).",
        item_count: total_rows,
    };
    write_attribution(&out_dir.join("ATTRIBUTION.json"), &meta)?;
    println!("[xtask] cosmopedia total rows={total_rows}");
    Ok(())
}

fn fetch_clevrer(data_root: &Path, qa_rows: usize, skip_videos: bool) -> Result<(), XtaskError> {
    let free = free_disk_gib(data_root)?;
    let min_gib = if skip_videos { 2.0 } else { MIN_FREE_DISK_GIB };
    if free < min_gib {
        return Err(XtaskError::LowDisk {
            free_gib: free,
            min_gib,
        });
    }
    let out_dir = data_root.join("train").join("clevrer_m122");
    fs::create_dir_all(&out_dir)?;

    let mut total_qa = 0usize;
    for &cfg in CLEVRER_QA_CONFIGS {
        let out_path = out_dir.join(format!("{cfg}_train.jsonl"));
        let n = fetch_hf_rows_to_jsonl(
            "zechen-nlp/clevrer",
            cfg,
            "train",
            &out_path,
            qa_rows,
            |row| Some(row.clone()),
        )?;
        total_qa += n;
    }

    if !skip_videos {
        let zip_path = out_dir.join("video_train.zip");
        println!(
            "[xtask] downloading CLEVRER video_train.zip (~12.3 GB, resumable, free={free:.1} GiB)..."
        );
        let st = Command::new("curl")
            .args([
                "-fL",
                "-C",
                "-",
                "--retry",
                "3",
                "--retry-delay",
                "3",
                "--connect-timeout",
                "20",
                "-A",
                USER_AGENT,
                "-o",
                &zip_path.to_string_lossy(),
                CLEVRER_VIDEO_ZIP_URL,
            ])
            .status()
            .map_err(|e| XtaskError::Cmd {
                cmd: "curl".to_string(),
                msg: e.to_string(),
            })?;
        if !st.success() {
            return Err(XtaskError::Cmd {
                cmd: "curl".to_string(),
                msg: format!("failed to download {CLEVRER_VIDEO_ZIP_URL}"),
            });
        }
        let sz = fs::metadata(&zip_path)?.len();
        println!(
            "[xtask] CLEVRER video_train.zip ready ({:.2} GiB)",
            sz as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }

    let meta = AttributionMeta {
        dataset: "MIT CSAIL CLEVRER (pengxiang/clevrer + zechen-nlp/clevrer)",
        source_url: CLEVRER_VIDEO_ZIP_URL,
        license: "CC-BY-4.0",
        tier: "Permissive",
        synthetic_model: None,
        disclosure: "3D collision/occlusion/counterfactual physics videos and Q&A for M121/M122.",
        item_count: total_qa,
    };
    write_attribution(&out_dir.join("ATTRIBUTION.json"), &meta)?;
    Ok(())
}

fn fetch_commitpackft(code_dir: &Path) -> Result<usize, XtaskError> {
    let cp_dir = code_dir.join("commitpackft");
    fs::create_dir_all(&cp_dir)?;
    let mut total_kept = 0usize;

    for &lang in COMMITPACKFT_LANGS {
        let out_path = cp_dir.join(format!("{lang}.jsonl"));
        let existing = count_existing_lines(&out_path);
        if existing > 0 {
            println!("[xtask] commitpackft/{lang}: already has {existing} rows, skipping");
            total_kept += existing;
            continue;
        }
        let url = format!("{COMMITPACKFT_BASE_URL}/{lang}/data.jsonl");
        let part_path = cp_dir.join(format!(".{lang}.jsonl.part"));
        println!("[xtask] downloading commitpackft/{lang} from {url}...");
        let st = Command::new("curl")
            .args([
                "-fL",
                "-C",
                "-",
                "--retry",
                "3",
                "--retry-delay",
                "3",
                "--connect-timeout",
                "20",
                "-A",
                USER_AGENT,
                "-o",
                &part_path.to_string_lossy(),
                &url,
            ])
            .status()
            .map_err(|e| XtaskError::Cmd {
                cmd: "curl".to_string(),
                msg: e.to_string(),
            })?;
        if !st.success() {
            return Err(XtaskError::Cmd {
                cmd: "curl".to_string(),
                msg: format!("failed to download {url}"),
            });
        }

        let tmp_path = cp_dir.join(format!("{lang}.jsonl.tmp"));
        let mut kept = 0usize;
        let mut dropped = 0usize;
        {
            let reader = BufReader::new(File::open(&part_path)?);
            let mut writer = BufWriter::new(File::create(&tmp_path)?);
            for line_res in reader.lines() {
                let line = line_res?;
                if line.trim().is_empty() {
                    continue;
                }
                let Ok(row) = serde_json::from_str::<Value>(&line) else {
                    dropped += 1;
                    continue;
                };
                let lic = row.get("license").and_then(Value::as_str).unwrap_or("");
                if !is_permissive_spdx(lic) {
                    dropped += 1;
                    continue;
                }
                let new_contents = row
                    .get("new_contents")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let old_contents = row
                    .get("old_contents")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if new_contents.is_empty() {
                    dropped += 1;
                    continue;
                }
                let subject = row.get("subject").and_then(Value::as_str).unwrap_or("");
                let message = row.get("message").and_then(Value::as_str).unwrap_or("");
                let clean = serde_json::json!({
                    "lang": lang,
                    "license": lic,
                    "subject": subject,
                    "message": message,
                    "old_contents": old_contents,
                    "new_contents": new_contents,
                });
                writeln!(writer, "{}", serde_json::to_string(&clean)?)?;
                kept += 1;
            }
            writer.flush()?;
        }
        fs::rename(&tmp_path, &out_path)?;
        let _ = fs::remove_file(&part_path);
        println!("[xtask] commitpackft/{lang}: kept={kept} dropped={dropped}");
        total_kept += kept;
    }

    let meta = AttributionMeta {
        dataset: "bigcode/commitpackft (rust, python, go, typescript, javascript, html, css)",
        source_url: "https://huggingface.co/datasets/bigcode/commitpackft",
        license: "MIT + per-repo SPDX allowlist (MIT, Apache-2.0, BSD-2/3-Clause, ISC, Unlicense, CC0-1.0, 0BSD, Zlib)",
        tier: "Permissive",
        synthetic_model: None,
        disclosure: "Stream-filtered per row by SPDX allowlist; excludes copyleft, NC, and SA licenses.",
        item_count: total_kept,
    };
    write_attribution(&cp_dir.join("ATTRIBUTION.json"), &meta)?;
    Ok(total_kept)
}

fn fetch_code_m122(data_root: &Path, sc2_rows: usize) -> Result<(), XtaskError> {
    let free = free_disk_gib(data_root)?;
    if free < MIN_FREE_DISK_GIB {
        return Err(XtaskError::LowDisk {
            free_gib: free,
            min_gib: MIN_FREE_DISK_GIB,
        });
    }
    let code_dir = data_root.join("train").join("code_m122");
    fs::create_dir_all(&code_dir)?;

    let cp_kept = fetch_commitpackft(&code_dir)?;
    println!("[xtask] commitpackft total kept rows={cp_kept}");

    let mbpp_path = code_dir.join("mbpp_train.jsonl");
    let mbpp_rows = fetch_hf_rows_to_jsonl(
        "google-research-datasets/mbpp",
        "full",
        "train",
        &mbpp_path,
        500,
        |row| {
            let text = row.get("text")?.as_str()?.trim();
            let code = row.get("code")?.as_str()?;
            if text.is_empty() || code.trim().is_empty() {
                return None;
            }
            Some(serde_json::json!({
                "task_id": row.get("task_id").cloned().unwrap_or(Value::Null),
                "text": text,
                "code": code,
                "test_setup_code": row.get("test_setup_code").cloned().unwrap_or(Value::Null),
                "test_list": row.get("test_list").cloned().unwrap_or(Value::Null),
                "challenge_test_list": row.get("challenge_test_list").cloned().unwrap_or(Value::Null),
                "license": "CC-BY-4.0",
                "split": "train",
            }))
        },
    )?;
    let mbpp_meta = AttributionMeta {
        dataset: "google-research-datasets/mbpp (config=full, split=train ONLY)",
        source_url: "https://huggingface.co/datasets/google-research-datasets/mbpp",
        license: "CC-BY-4.0",
        tier: "Permissive",
        synthetic_model: None,
        disclosure: "Training split only (374 rows). Test and validation splits are strictly excluded for eval hygiene.",
        item_count: mbpp_rows,
    };
    write_attribution(&code_dir.join("mbpp_ATTRIBUTION.json"), &mbpp_meta)?;

    let sc2_path = code_dir.join("self_oss_instruct_sc2.jsonl");
    let sc2_kept = fetch_hf_rows_to_jsonl(
        "bigcode/self-oss-instruct-sc2-exec-filter-50k",
        "default",
        "train",
        &sc2_path,
        sc2_rows,
        |row| {
            let instruction = row.get("instruction").and_then(Value::as_str).unwrap_or("").trim();
            let response = row.get("response").and_then(Value::as_str).unwrap_or("");
            if instruction.is_empty() || response.trim().is_empty() {
                return None;
            }
            Some(serde_json::json!({
                "instruction": instruction,
                "response": response,
                "concepts": row.get("concepts").cloned().unwrap_or(Value::Null),
                "license": "ODC-By-1.0",
                "synthetic_model": "StarCoder2-15B",
            }))
        },
    )?;
    let sc2_meta = AttributionMeta {
        dataset: "bigcode/self-oss-instruct-sc2-exec-filter-50k",
        source_url: "https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k",
        license: "ODC-By-1.0",
        tier: "Synthetic-distillable",
        synthetic_model: Some("StarCoder2-15B"),
        disclosure: "Synthetic Python instruction/solution pairs generated by StarCoder2-15B (BigCode OpenRAIL-M / ODC-By 1.0); disclose provenance and eval-dedup before training (D-066).",
        item_count: sc2_kept,
    };
    write_attribution(&code_dir.join("sc2_ATTRIBUTION.json"), &sc2_meta)?;
    Ok(())
}

fn stream_gz_jsonl_filtered(
    label: &str,
    url: &str,
    out_path: &Path,
    max_rows: usize,
    max_bytes: usize,
    mut transform: impl FnMut(&Value) -> Option<Value>,
) -> Result<usize, XtaskError> {
    let existing = count_existing_lines(out_path);
    if existing > 0 {
        println!("[xtask] {label}: already has {existing} rows, skipping");
        return Ok(existing);
    }
    println!(
        "[xtask] streaming {label} (cap={max_rows} rows / {:.0} MiB)...",
        max_bytes as f64 / MIB as f64
    );

    let mut curl_child = Command::new("curl")
        .args([
            "-fsSL",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "20",
            "-A",
            USER_AGENT,
            url,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| XtaskError::Cmd {
            cmd: "curl".to_string(),
            msg: e.to_string(),
        })?;
    let curl_stdout = curl_child.stdout.take().ok_or_else(|| XtaskError::Cmd {
        cmd: "curl".to_string(),
        msg: "missing stdout pipe".to_string(),
    })?;

    let mut gzip_child = Command::new("gzip")
        .args(["-dc"])
        .stdin(Stdio::from(curl_stdout))
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| {
            let _ = curl_child.kill();
            let _ = curl_child.wait();
            XtaskError::Cmd {
                cmd: "gzip".to_string(),
                msg: e.to_string(),
            }
        })?;
    let gzip_stdout = gzip_child.stdout.take().ok_or_else(|| {
        let _ = gzip_child.kill();
        let _ = curl_child.kill();
        let _ = gzip_child.wait();
        let _ = curl_child.wait();
        XtaskError::Cmd {
            cmd: "gzip".to_string(),
            msg: "missing stdout pipe".to_string(),
        }
    })?;

    let tmp_path = out_path.with_extension("jsonl.tmp");
    let mut kept = 0usize;
    let mut dropped = 0usize;
    let mut written_bytes = 0usize;
    let mut hit_cap = false;

    let stream_res: Result<(), XtaskError> = (|| {
        let reader = BufReader::new(gzip_stdout);
        let mut writer = BufWriter::new(File::create(&tmp_path)?);
        for line_res in reader.lines() {
            let line = line_res?;
            if line.trim().is_empty() {
                continue;
            }
            let Ok(row) = serde_json::from_str::<Value>(&line) else {
                dropped += 1;
                continue;
            };
            let Some(clean) = transform(&row) else {
                dropped += 1;
                continue;
            };
            let serialized = serde_json::to_string(&clean)?;
            writeln!(writer, "{serialized}")?;
            kept += 1;
            written_bytes += serialized.len() + 1;
            if kept >= max_rows || written_bytes >= max_bytes {
                hit_cap = true;
                break;
            }
        }
        writer.flush()?;
        Ok(())
    })();

    if stream_res.is_err() || hit_cap {
        let _ = gzip_child.kill();
        let _ = curl_child.kill();
        let _ = gzip_child.wait();
        let _ = curl_child.wait();
        if let Err(e) = stream_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
    } else {
        let gz_st = gzip_child.wait().map_err(|e| XtaskError::Cmd {
            cmd: "gzip".to_string(),
            msg: e.to_string(),
        })?;
        let curl_st = curl_child.wait().map_err(|e| XtaskError::Cmd {
            cmd: "curl".to_string(),
            msg: e.to_string(),
        })?;
        if !curl_st.success() || !gz_st.success() {
            let _ = fs::remove_file(&tmp_path);
            return Err(XtaskError::Cmd {
                cmd: "stream_gz_jsonl_filtered".to_string(),
                msg: format!("{label} failed (curl={curl_st}, gzip={gz_st})"),
            });
        }
    }

    fs::rename(&tmp_path, out_path)?;
    println!(
        "[xtask] {label}: kept={kept} dropped={dropped} ({:.1} MiB)",
        written_bytes as f64 / MIB as f64
    );
    Ok(kept)
}

fn transform_common_pile_text(row: &Value, source: &str, min_text_bytes: usize) -> Option<Value> {
    let meta = row.get("metadata")?;
    if !is_common_pile_permissive(meta) {
        return None;
    }
    let text = row.get("text")?.as_str()?.trim();
    if text.len() < min_text_bytes {
        return None;
    }
    let mut obj = serde_json::Map::new();
    obj.insert("source".to_string(), Value::String(source.to_string()));
    if let Some(id) = row.get("id") {
        obj.insert("id".to_string(), id.clone());
    }
    let lics = extract_common_pile_licenses(meta);
    obj.insert(
        "license".to_string(),
        Value::Array(lics.into_iter().map(Value::String).collect()),
    );
    if let Some(title) = meta.get("title") {
        obj.insert("title".to_string(), title.clone());
    }
    if let Some(dataset_id) = meta.get("dataset_id") {
        obj.insert("dataset_id".to_string(), dataset_id.clone());
    }
    obj.insert("text".to_string(), Value::String(text.to_string()));
    Some(Value::Object(obj))
}

fn fetch_common_pile_m122(data_root: &Path) -> Result<(), XtaskError> {
    let free = free_disk_gib(data_root)?;
    if free < MIN_FREE_DISK_GIB {
        return Err(XtaskError::LowDisk {
            free_gib: free,
            min_gib: MIN_FREE_DISK_GIB,
        });
    }
    let out_dir = data_root.join("train").join("common_pile_m122");
    let stack_dir = out_dir.join("stackv2_edu");
    fs::create_dir_all(&stack_dir)?;

    let mut total_rows = 0usize;
    let text_sources: &[(&str, &str, &str, usize, usize, usize)] = &[
        (
            "libretexts",
            COMMON_PILE_LIBRETEXTS_URL,
            "libretexts.jsonl",
            25_000,
            120 * MIB,
            1,
        ),
        (
            "pressbooks",
            COMMON_PILE_PRESSBOOKS_URL,
            "pressbooks.jsonl",
            25_000,
            120 * MIB,
            1,
        ),
        (
            "oercommons",
            COMMON_PILE_OERCOMMONS_URL,
            "oercommons.jsonl",
            10_000,
            40 * MIB,
            1,
        ),
        (
            "peps",
            COMMON_PILE_PEPS_URL,
            "peps.jsonl",
            2_000,
            20 * MIB,
            1,
        ),
        (
            "dpi",
            COMMON_PILE_DPI_URL,
            "dpi.jsonl",
            40_000,
            120 * MIB,
            1,
        ),
        (
            "github_archive",
            COMMON_PILE_GHARCHIVE_URL,
            "github_archive.jsonl",
            25_000,
            120 * MIB,
            200,
        ),
    ];

    for &(src, url, filename, max_rows, max_bytes, min_len) in text_sources {
        let path = out_dir.join(filename);
        let n = stream_gz_jsonl_filtered(
            &format!("common-pile/{src}"),
            url,
            &path,
            max_rows,
            max_bytes,
            |row| transform_common_pile_text(row, src, min_len),
        )?;
        total_rows += n;
    }

    for &(slug, expected_lang, url) in COMMON_PILE_STACKV2_EDU_SHARDS {
        let path = stack_dir.join(format!("{slug}.jsonl"));
        let n = stream_gz_jsonl_filtered(
            &format!("common-pile/stackv2_edu/{slug}"),
            url,
            &path,
            8_000,
            35 * MIB,
            |row| {
                let meta = row.get("metadata")?;
                if !is_common_pile_permissive(meta) {
                    return None;
                }
                if let Some(lang) = meta.get("language").and_then(Value::as_str) {
                    if !lang.eq_ignore_ascii_case(expected_lang) {
                        return None;
                    }
                }
                let text = row.get("text")?.as_str()?.trim();
                if text.is_empty() {
                    return None;
                }
                let lics = extract_common_pile_licenses(meta);
                let mut obj = serde_json::Map::new();
                obj.insert(
                    "source".to_string(),
                    Value::String("stackv2_edu".to_string()),
                );
                if let Some(id) = row.get("id") {
                    obj.insert("id".to_string(), id.clone());
                }
                obj.insert(
                    "language".to_string(),
                    Value::String(
                        meta.get("language")
                            .and_then(Value::as_str)
                            .unwrap_or(expected_lang)
                            .to_string(),
                    ),
                );
                obj.insert(
                    "license".to_string(),
                    Value::Array(lics.into_iter().map(Value::String).collect()),
                );
                if let Some(int_score) = row.get("int_score") {
                    obj.insert("int_score".to_string(), int_score.clone());
                }
                obj.insert("text".to_string(), Value::String(text.to_string()));
                Some(Value::Object(obj))
            },
        )?;
        total_rows += n;
    }

    let meta = AttributionMeta {
        dataset: "Common Pile v0.1 non-SA slice (libretexts_filtered, pressbooks_filtered, oercommons_filtered, python_enhancement_proposals_filtered, data_provenance_initiative_filtered, github_archive_filtered, stackv2_edu_filtered [rust/python/go/javascript/typescript])",
        source_url: "https://huggingface.co/common-pile",
        license: "Per-document non-SA permissive allowlist (PD, CC0, CC BY, MIT, Apache-2.0, BSD, ISC, Unlicense, ODC-By, PDDL)",
        tier: "Permissive",
        synthetic_model: None,
        disclosure: "Stream-filtered fail-closed per row on metadata.license and metadata.detected_licenses; all CC BY-SA, NC, ND, and copyleft rows rejected. Excluded wikimedia_filtered, stackexchange_filtered, wikiteam_filtered, and comma_v0.1_training_dataset.",
        item_count: total_rows,
    };
    write_attribution(&out_dir.join("ATTRIBUTION.json"), &meta)?;
    println!("[xtask] common-pile total kept rows={total_rows}");
    Ok(())
}

fn run_build_surface_lexicon(
    data_root: &Path,
    out_path: &Path,
    min_freq: usize,
    max_per_lang: usize,
) -> Result<(), XtaskError> {
    use std::collections::{BTreeMap, HashMap};

    let childhood_dir = data_root.join("train/childhood_m110");
    if !childhood_dir.is_dir() {
        return Err(XtaskError::Cli(format!(
            "missing childhood_m110 directory: {}",
            childhood_dir.display()
        )));
    }
    let mut lang_files: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&childhood_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("jsonl") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        // Strict eval isolation (Invariant 7): never read validation splits.
        if stem.starts_with("val_") {
            continue;
        }
        lang_files.push((stem.to_ascii_lowercase(), path));
    }
    lang_files.sort();
    if lang_files.is_empty() {
        return Err(XtaskError::Cli(format!(
            "no non-val *.jsonl files found under {}",
            childhood_dir.display()
        )));
    }

    let mut by_lang: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut total_words = 0usize;
    for (lang, path) in lang_files {
        let file = File::open(&path)?;
        let reader = BufReader::new(file);
        let mut counts: HashMap<String, usize> = HashMap::new();
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let Ok(obj) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            let txt = obj
                .get("target_clause")
                .and_then(Value::as_str)
                .or_else(|| obj.get("text").and_then(Value::as_str))
                .unwrap_or("");
            if txt.is_empty() {
                continue;
            }
            for raw_tok in txt.split(|c: char| !c.is_alphabetic()) {
                if raw_tok.chars().count() < 2 {
                    continue;
                }
                *counts.entry(raw_tok.to_lowercase()).or_insert(0) += 1;
            }
        }
        let mut kept: Vec<(String, usize)> = counts
            .into_iter()
            .filter(|(_, c)| *c >= min_freq)
            .collect();
        kept.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        kept.truncate(max_per_lang);
        let mut words: Vec<String> = kept.into_iter().map(|(w, _)| w).collect();
        words.sort();
        println!(
            "[build-surface-lexicon] lang={lang} kept={} (min_freq={min_freq}, max={max_per_lang})",
            words.len()
        );
        total_words += words.len();
        by_lang.insert(lang, words);
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = out_path.with_extension("tsv.tmp");
    {
        let mut w = BufWriter::new(File::create(&tmp_path)?);
        for (lang, words) in &by_lang {
            for word in words {
                writeln!(w, "{lang}\t{word}")?;
            }
        }
        w.flush()?;
    }
    fs::rename(&tmp_path, out_path)?;
    let size = fs::metadata(out_path)?.len();
    println!(
        "[build-surface-lexicon] wrote {} ({total_words} words, {:.2} MiB)",
        out_path.display(),
        size as f64 / MIB as f64
    );
    Ok(())
}

fn parse_flag_value(args: &[String], flag: &str) -> Result<Option<String>, XtaskError> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .ok_or_else(|| XtaskError::Cli(format!("missing value for {flag}")))?;
            return Ok(Some(val.clone()));
        }
        i += 1;
    }
    Ok(None)
}

fn main() -> Result<(), XtaskError> {
    let args: Vec<String> = env::args().collect();
    let Some(cmd) = args.get(1).map(String::as_str) else {
        return Err(XtaskError::Cli(
            "usage: cargo xtask <fetch-openwordnet-pt|fetch-cosmopedia|fetch-clevrer|fetch-code-m122|fetch-common-pile-m122|fetch-m122-all|build-trimodal-shards> [flags]".to_string(),
        ));
    };
    let rest = &args[2..];
    let data_root = parse_flag_value(rest, "--data-root")?
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data"));
    let rows_per_config = parse_flag_value(rest, "--rows-per-config")?
        .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
        .transpose()?
        .unwrap_or(6000);
    let qa_rows = parse_flag_value(rest, "--qa-rows")?
        .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
        .transpose()?
        .unwrap_or(5000);
    let sc2_rows = parse_flag_value(rest, "--sc2-rows")?
        .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
        .transpose()?
        .unwrap_or(20000);
    let skip_videos = rest.iter().any(|a| a == "--skip-videos");
    let out_dir = parse_flag_value(rest, "--out-dir")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("train").join("trimodal_shards_m121_v2"));
    let max_videos = parse_flag_value(rest, "--max-videos")?
        .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
        .transpose()?
        .unwrap_or(2000);
    let clips_per_video = parse_flag_value(rest, "--clips-per-video")?
        .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
        .transpose()?
        .unwrap_or(2);
    let fps = parse_flag_value(rest, "--fps")?
        .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
        .transpose()?
        .unwrap_or(5);

    match cmd {
        "fetch-openwordnet-pt" => fetch_openwordnet_pt(&data_root),
        "fetch-cosmopedia" => fetch_cosmopedia(&data_root, rows_per_config),
        "fetch-clevrer" => fetch_clevrer(&data_root, qa_rows, skip_videos),
        "fetch-code-m122" => fetch_code_m122(&data_root, sc2_rows),
        "fetch-common-pile-m122" => fetch_common_pile_m122(&data_root),
        "build-trimodal-shards" => {
            trimodal::build_trimodal_shards(&data_root, &out_dir, max_videos, clips_per_video, fps)
        }
        "fetch-coco-eval" => fetch_coco_eval(&data_root),
        "fetch-concept-arc" => {
            let force = rest.iter().any(|a| a == "--force");
            downloaders::fetch_concept_arc(&data_root, force)
        }
        "fetch-longmemeval-s" => {
            let force = rest.iter().any(|a| a == "--force");
            downloaders::fetch_longmemeval_s(&data_root, force)
        }
        "fetch-speech-commands" => fetch_speech_commands(&data_root),
        "fetch-vg-graphs" => fetch_vg_graphs(&data_root),
        "fetch-atomic2020" => {
            let max_rows = parse_flag_value(rest, "--max-rows")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(200_000);
            fetch_atomic2020(&data_root, max_rows)
        }
        "fetch-base-datasets" => {
            fetch_vg_graphs(&data_root)?;
            fetch_atomic2020(&data_root, 200_000)?;
            fetch_speech_commands(&data_root)?;
            Ok(())
        }
        "fetch-eval-benchmarks" => downloaders::fetch_eval_benchmarks(&data_root),
        "fetch-eval-data" => downloaders::fetch_eval_data(&data_root),
        "fetch-fsd50k" => {
            let include_audio = rest.iter().any(|a| a == "--audio");
            downloaders::fetch_fsd50k(&data_root, include_audio)
        }
        "fetch-intphys2" => {
            let include_debug = rest.iter().any(|a| a == "--debug");
            downloaders::fetch_intphys2(&data_root, include_debug)
        }
        "fetch-childhood-m110" => downloaders::fetch_childhood_m110(&data_root),
        "fetch-permissive-code-m115" => downloaders::fetch_permissive_code_m115(&data_root),
        "fetch-massive" => downloaders::fetch_massive(&data_root),
        "fetch-mujoco" => {
            let ver = parse_flag_value(rest, "--version")?.unwrap_or_else(|| "3.17.0".to_string());
            downloaders::fetch_mujoco(&data_root, &ver)
        }
        "fetch-oasst1" => downloaders::fetch_oasst1(&data_root),
        "fetch-permissive-vision" => downloaders::fetch_permissive_vision(&data_root),
        "fetch-read-speech" => {
            let include_100h = rest.iter().any(|a| a == "--librispeech-100");
            downloaders::fetch_read_speech(&data_root, include_100h)
        }
        "fetch-robotics" => {
            let libero_eps = parse_flag_value(rest, "--libero-episodes")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(100);
            let tactile_eps = parse_flag_value(rest, "--tactile-episodes")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(80);
            downloaders::fetch_robotics(&data_root, libero_eps, tactile_eps)
        }
        "audit-licenses" => run_audit_licenses(&data_root),
        "build-vision3d-shards" => {
            let out_dir = parse_flag_value(rest, "--out-dir")?
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m136_shards"));
            let pinhole_clips = parse_flag_value(rest, "--pinhole-clips")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(200);
            let n_frames = parse_flag_value(rest, "--frames")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(14);
            let min_parallax = parse_flag_value(rest, "--min-parallax")?
                .map(|s| s.parse::<f32>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(0.02);
            let seed_offset = parse_flag_value(rest, "--seed-offset")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(0);
            vision3d_shards::run_build_vision3d_shards(
                &data_root,
                &out_dir,
                pinhole_clips,
                n_frames,
                min_parallax,
                seed_offset,
            )
        }
        "fetch-kubric-m36d" => {
            let out_dir = parse_flag_value(rest, "--out-dir")?
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m139_shards/train"));
            let dataset = parse_flag_value(rest, "--dataset")?
                .unwrap_or_else(|| "movi_e".to_string());
            let split = parse_flag_value(rest, "--split")?
                .unwrap_or_else(|| "train".to_string());
            let num_shards = parse_flag_value(rest, "--num-shards")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(40);
            let total_shards = parse_flag_value(rest, "--total-shards")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(1024);
            let min_parallax = parse_flag_value(rest, "--min-parallax")?
                .map(|s| s.parse::<f32>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(0.012);
            let start_shard = parse_flag_value(rest, "--start-shard")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(0);
            m139_shards::run_fetch_kubric_m36d(
                &data_root,
                &out_dir,
                &dataset,
                &split,
                start_shard,
                num_shards,
                total_shards,
                min_parallax,
            )
        }
        "fetch-tartanair-m36d" => {
            let out_dir = parse_flag_value(rest, "--out-dir")?
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m139_shards/train"));
            let val_dir = parse_flag_value(rest, "--val-dir")?
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m139_shards/val"));
            let max_per_env = parse_flag_value(rest, "--max-per-env")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(600);
            let min_parallax = parse_flag_value(rest, "--min-parallax")?
                .map(|s| s.parse::<f32>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(0.015);
            let envs_raw = parse_flag_value(rest, "--envs")?
                .unwrap_or_else(|| "office,office2,hospital,neighborhood,japanesealley,amusement".to_string());
            let envs: Vec<&str> = envs_raw.split(',').filter(|s| !s.is_empty()).collect();
            m139_shards::run_fetch_tartanair_m36d(
                &data_root,
                &out_dir,
                &val_dir,
                &envs,
                max_per_env,
                min_parallax,
            )
        }
        "extract-clevrer-m36d" => {
            let train_dir = parse_flag_value(rest, "--train-dir")?
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m139_shards/train"));
            let val_dir = parse_flag_value(rest, "--val-dir")?
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m139_shards/val"));
            let max_train = parse_flag_value(rest, "--max-train")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(4500);
            let max_val = parse_flag_value(rest, "--max-val")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(200);
            let min_parallax = parse_flag_value(rest, "--min-parallax")?
                .map(|s| s.parse::<f32>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(0.008);
            let second_window = rest.iter().any(|a| a == "--second-window");
            m139_shards::run_extract_clevrer_m36d(
                &data_root,
                &train_dir,
                &val_dir,
                max_train,
                max_val,
                min_parallax,
                second_window,
            )
        }
        "fetch-pointodyssey-m36d" => {
            let out_dir = parse_flag_value(rest, "--out-dir")?
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m139_shards/train"));
            let val_dir = parse_flag_value(rest, "--val-dir")?
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m139_shards/val"));
            let max_clips = parse_flag_value(rest, "--max-clips")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(2000);
            let min_parallax = parse_flag_value(rest, "--min-parallax")?
                .map(|s| s.parse::<f32>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(0.012);
            m139_shards::run_fetch_pointodyssey_m36d(
                &data_root,
                &out_dir,
                &val_dir,
                max_clips,
                min_parallax,
            )
        }
        "generate-mujoco-m36d" => {
            let out_dir = parse_flag_value(rest, "--out-dir")?
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m139_shards/train"));
            let val_dir = parse_flag_value(rest, "--val-dir")?
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m139_shards/val"));
            let n_train = parse_flag_value(rest, "--n-train")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(5000);
            let n_val = parse_flag_value(rest, "--n-val")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(300);
            let seed_offset = parse_flag_value(rest, "--seed-offset")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(0);
            m139_shards::run_generate_mujoco_m36d(&out_dir, &val_dir, n_train, n_val, seed_offset)
        }
        "build-voe-dev" => {
            let out_dir = parse_flag_value(rest, "--out-dir")?
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m139_shards/voe_dev"));
            let pairs_per = parse_flag_value(rest, "--pairs-per-principle")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(100);
            m139_shards::run_build_voe_dev_suite(&data_root, &out_dir, pairs_per)
        }
        "build-m126-realizer-data" => realizer_data::audit_m126_realizer_staging(&data_root),
        "build-surface-lexicon" => {
            let out_lex = parse_flag_value(rest, "--out")?
                .map(PathBuf::from)
                .unwrap_or_else(|| data_root.join("checkpoints/surface_lexicon.tsv"));
            let min_freq = parse_flag_value(rest, "--min-freq")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(3);
            let max_per_lang = parse_flag_value(rest, "--max-per-lang")?
                .map(|s| s.parse::<usize>().map_err(|e| XtaskError::Cli(e.to_string())))
                .transpose()?
                .unwrap_or(60_000);
            run_build_surface_lexicon(&data_root, &out_lex, min_freq, max_per_lang)
        }
        "fetch-m122-all" => {
            fetch_openwordnet_pt(&data_root)?;
            fetch_code_m122(&data_root, sc2_rows)?;
            fetch_common_pile_m122(&data_root)?;
            fetch_cosmopedia(&data_root, rows_per_config)?;
            fetch_clevrer(&data_root, qa_rows, skip_videos)?;
            Ok(())
        }
        other => Err(XtaskError::Cli(format!("unknown subcommand '{other}'"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xml_unescape_handles_named_and_numeric_entities() {
        assert_eq!(unescape_xml("a &amp; b &lt;c&gt; &quot;d&quot; &#39;e&#39;"), "a & b <c> \"d\" 'e'");
        assert_eq!(unescape_xml("caf&#x00E9;"), "café");
    }

    #[test]
    fn parse_own_pt_lmf_xml_extracts_lemmas_and_definitions() {
        let sample = r#"
<Lexicon id="own-pt" license="https://creativecommons.org/licenses/by/4.0/">
  <LexicalEntry id="e1">
    <Lemma partOfSpeech="n" writtenForm="gato"/>
    <Sense id="s1" synset="own-pt-synset-02121620-n"/>
  </LexicalEntry>
  <LexicalEntry id="e2">
    <Lemma partOfSpeech="n" writtenForm="cão &amp; lobo"/>
    <Sense id="s2" synset="own-pt-synset-02084071-n"/>
  </LexicalEntry>
  <Synset id="own-pt-synset-02121620-n" partOfSpeech="n">
    <Definition>animal felino doméstico</Definition>
  </Synset>
</Lexicon>
"#;
        let (lemmas, defs) = parse_own_pt_lmf_xml(sample);
        assert_eq!(
            lemmas,
            vec![
                ("02121620-n".to_string(), "gato".to_string()),
                ("02084071-n".to_string(), "cão & lobo".to_string()),
            ]
        );
        assert_eq!(
            defs,
            vec![("02121620-n".to_string(), "animal felino doméstico".to_string())]
        );
    }

    #[test]
    fn attribution_meta_serializes_disclosure_and_optional_model() {
        let meta = AttributionMeta {
            dataset: "HuggingFaceTB/cosmopedia",
            source_url: "https://huggingface.co/datasets/HuggingFaceTB/cosmopedia",
            license: "Apache-2.0",
            tier: "Synthetic-distillable",
            synthetic_model: Some("Mixtral-8x7B-Instruct-v0.1"),
            disclosure: "disclosed",
            item_count: 42,
        };
        let json = serde_json::to_string(&meta).expect("serialize");
        assert!(json.contains("Mixtral-8x7B-Instruct-v0.1"));
        assert!(json.contains("Synthetic-distillable"));
        assert!(json.contains("\"item_count\":42"));
    }

    #[test]
    fn permissive_spdx_allowlist_filters_copyleft_and_noncommercial() {
        for lic in ["MIT", "Apache-2.0", "bsd-3-clause", "  CC0-1.0 ", "ISC", "Unlicense", "0BSD", "Zlib"] {
            assert!(is_permissive_spdx(lic), "expected permissive: {lic}");
        }
        for lic in ["GPL-3.0", "AGPL-3.0", "GFDL-1.2", "CC-BY-NC-4.0", "CC-BY-SA-4.0", "LGPL-2.1", ""] {
            assert!(!is_permissive_spdx(lic), "expected rejected: {lic}");
        }
    }

    #[test]
    fn common_pile_license_filter_enforces_strict_non_sa_permissive() {
        let accepted = [
            serde_json::json!({"license": "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/"}),
            serde_json::json!({"license": "Public Domain"}),
            serde_json::json!({"license": "MIT"}),
            serde_json::json!({"license": "BSD-2-Clause,Apache-2.0"}),
            serde_json::json!({"detected_licenses": ["Unlicense"]}),
            serde_json::json!({"license": ["Apache 2 License - https://www.apache.org/licenses/LICENSE-2.0"]}),
        ];
        for meta in &accepted {
            assert!(is_common_pile_permissive(meta), "expected permissive: {meta}");
        }

        let rejected = [
            serde_json::json!({"license": ["Apache 2 License - https://www.apache.org/licenses/LICENSE-2.0", "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/3.0/"]}),
            serde_json::json!({"license": "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/"}),
            serde_json::json!({"license": "CC-BY-NC-4.0"}),
            serde_json::json!({"license": "GPL-3.0"}),
            serde_json::json!({"license": ""}),
            serde_json::json!({}),
        ];
        for meta in &rejected {
            assert!(!is_common_pile_permissive(meta), "expected rejected: {meta}");
        }
    }

    #[test]
    fn audit_licenses_allows_permissive_and_rejects_banned() {
        let base = std::env::temp_dir().join(format!(
            "neuroaxis_xtask_audit_test_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let clean_dir = base.join("clean");
        fs::create_dir_all(clean_dir.join("train/atomic2020")).expect("mkdir clean");
        fs::write(
            clean_dir.join("train/atomic2020/ATTRIBUTION.json"),
            r#"{"dataset":"atomic2020","license":"CC-BY-4.0","tier":"Permissive"}"#,
        )
        .expect("write clean attr");
        let ok = audit_licenses_in_root(&clean_dir).expect("audit clean");
        assert!(ok.is_empty(), "expected 0 violations, got {ok:?}");

        let dirty_dir = base.join("dirty");
        fs::create_dir_all(dirty_dir.join("train/flickr30k")).expect("mkdir flickr");
        fs::create_dir_all(dirty_dir.join("train/esc50")).expect("mkdir esc50");
        fs::create_dir_all(dirty_dir.join("train/bad_attr")).expect("mkdir bad_attr");
        fs::write(
            dirty_dir.join("train/bad_attr/ATTRIBUTION.json"),
            r#"{"dataset":"x","license":"CC-BY-SA-4.0","tier":"Share-alike"}"#,
        )
        .expect("write bad attr");
        fs::create_dir_all(dirty_dir.join("cache/cifar100")).expect("mkdir cifar");
        let bad = audit_licenses_in_root(&dirty_dir).expect("audit dirty");
        assert!(
            bad.len() >= 4,
            "expected >= 4 violations (flickr30k, esc50, cifar100, BY-SA), got {bad:?}"
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn base_dataset_helpers_sanitize_tsv_and_exclude_eval_wavs() {
        assert_eq!(sanitize_atomic_tsv_field("  PersonX\tbuys\nfood\r "), "PersonX buys food");
        let mut excl = std::collections::HashSet::new();
        excl.insert("yes/00f0204f_nohash_0.wav".to_string());
        assert!(is_speech_command_excluded("yes/00f0204f_nohash_0.wav", &excl));
        assert!(!is_speech_command_excluded("yes/other_nohash_0.wav", &excl));
        assert!(!is_speech_command_excluded("_background_noise_/pink_noise.wav", &excl));
    }
}
