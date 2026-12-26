//! Pure-Rust dataset & benchmark downloaders replacing all legacy `scripts/download_*.sh` scripts.
//!
//! Uses `ureq`, `serde_json`, and host archive utilities (`curl`, `tar`, `unzip`, `gzip`) via
//! `std::process::Command` — zero Python scripts, zero shell wrappers.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Cursor, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::Duration;

use flate2::read::GzDecoder;
use serde_json::{Value, json};
use tar::Archive;

use crate::{
    AttributionMeta, USER_AGENT, XtaskError, download_url_atomic, fetch_json_with_retry,
    is_permissive_spdx, write_attribution,
};

const CONCEPT_ARC_COMMIT: &str = "0e67da6af879e4bad3d7cd3c196e8d551b445725";
const CONCEPT_ARC_TARBALL_URL: &str = "https://github.com/victorvikram/ConceptARC/archive/0e67da6af879e4bad3d7cd3c196e8d551b445725.tar.gz";
const CONCEPT_ARC_EXPECTED_TASKS: usize = 160;
const CONCEPT_ARC_MAX_ARCHIVE_BYTES: u64 = 16 * 1024 * 1024;

fn run_cmd(prog: &str, args: &[&str]) -> Result<(), XtaskError> {
    let status = Command::new(prog).args(args).status().map_err(|e| XtaskError::Cmd {
        cmd: prog.to_string(),
        msg: e.to_string(),
    })?;
    if !status.success() {
        return Err(XtaskError::Cmd {
            cmd: prog.to_string(),
            msg: format!("exit={status} args={args:?}"),
        });
    }
    Ok(())
}

fn dir_has_files(path: &Path) -> bool {
    fs::read_dir(path)
        .ok()
        .map(|mut it| it.next().is_some())
        .unwrap_or(false)
}

/// Downloads held-out Suite G/I/J evaluation benchmarks into `<data_root>/cache/benchmarks/`.
pub(crate) fn fetch_eval_benchmarks(data_root: &Path) -> Result<(), XtaskError> {
    let bench_dir = data_root.join("cache").join("benchmarks");
    let archive_dir = bench_dir.join("archives");
    fs::create_dir_all(&archive_dir)?;

    let downloads: &[(&str, &str)] = &[
        ("https://fh295.github.io/SimLex-999.zip", "SimLex-999.zip"),
        (
            "https://raw.githubusercontent.com/siabar/Multilingual_Wordpairs/master/Gold_Standards/pt-simlex.dataset",
            "pt-simlex.dataset",
        ),
        ("https://pilehvar.github.io/wic/package/WiC_dataset.zip", "WiC_dataset.zip"),
        ("https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz", "babi_tasks_1-20_v1-2.tar.gz"),
        (
            "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip",
            "physicaliqa-train-dev.zip",
        ),
        ("https://s3.amazonaws.com/commensenseqa/dev_rand_split.jsonl", "csqa_dev_rand_split.jsonl"),
        (
            "https://storage.googleapis.com/ai2-mosaic/public/winogrande/winogrande_1.1.zip",
            "winogrande_1.1.zip",
        ),
        ("https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json", "locomo10.json"),
        (
            "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json",
            "longmemeval_oracle.json",
        ),
    ];
    for &(url, fname) in downloads {
        download_url_atomic(url, &archive_dir.join(fname))?;
    }

    let sugar_dir = bench_dir.join("sugarcrepe");
    fs::create_dir_all(&sugar_dir)?;
    for subset in [
        "replace_obj",
        "replace_att",
        "replace_rel",
        "swap_obj",
        "swap_att",
        "add_obj",
        "add_att",
    ] {
        let url = format!("https://raw.githubusercontent.com/RAIVNLab/sugar-crepe/main/data/{subset}.json");
        download_url_atomic(&url, &sugar_dir.join(format!("{subset}.json")))?;
    }

    // Unpack archives idempotently.
    for (zip_name, sub) in [
        ("SimLex-999.zip", "simlex999"),
        ("WiC_dataset.zip", "wic"),
        ("physicaliqa-train-dev.zip", "piqa"),
        ("winogrande_1.1.zip", "winogrande"),
    ] {
        let dest = bench_dir.join(sub);
        if !dir_has_files(&dest) {
            fs::create_dir_all(&dest)?;
            run_cmd(
                "unzip",
                &[
                    "-q",
                    "-o",
                    &archive_dir.join(zip_name).to_string_lossy(),
                    "-d",
                    &dest.to_string_lossy(),
                ],
            )?;
        }
    }
    let babi_dir = bench_dir.join("babi");
    if !dir_has_files(&babi_dir) {
        fs::create_dir_all(&babi_dir)?;
        run_cmd(
            "tar",
            &[
                "-xzf",
                &archive_dir.join("babi_tasks_1-20_v1-2.tar.gz").to_string_lossy(),
                "-C",
                &babi_dir.to_string_lossy(),
            ],
        )?;
    }

    // Fetch ARC-Easy & ARC-Challenge test splits via HF Datasets Server JSON API.
    let arc_dir = bench_dir.join("arc");
    fs::create_dir_all(&arc_dir)?;
    for cfg in ["ARC-Easy", "ARC-Challenge"] {
        let out_jsonl = arc_dir.join(format!("{cfg}_test.jsonl"));
        if out_jsonl.is_file() && fs::metadata(&out_jsonl).map(|m| m.len() > 0).unwrap_or(false) {
            println!("[xtask] skip existing {}", out_jsonl.display());
            continue;
        }
        let mut writer = BufWriter::new(File::create(&out_jsonl)?);
        let mut offset = 0usize;
        loop {
            let url = format!(
                "https://datasets-server.huggingface.co/rows?dataset=allenai/ai2_arc&config={cfg}&split=test&offset={offset}&length=100"
            );
            let val = fetch_json_with_retry(&url, 5)?;
            let Some(rows) = val.get("rows").and_then(|r| r.as_array()) else {
                break;
            };
            if rows.is_empty() {
                break;
            }
            for item in rows {
                if let Some(row) = item.get("row") {
                    writeln!(writer, "{}", serde_json::to_string(row)?)?;
                }
            }
            offset += rows.len();
            if rows.len() < 100 {
                break;
            }
        }
        writer.flush()?;
        println!("[xtask] wrote {} ({offset} rows)", out_jsonl.display());
    }
    Ok(())
}

/// Ensures held-out evaluation tree `<data_root>/eval/` (COCO val2017 + benchmarks).
pub(crate) fn fetch_eval_data(data_root: &Path) -> Result<(), XtaskError> {
    crate::fetch_coco_eval(data_root)?;
    fetch_eval_benchmarks(data_root)?;
    let eval_dir = data_root.join("eval");
    let bench_dir = data_root.join("cache").join("benchmarks");
    for sub in ["arc", "babi", "piqa", "simlex999", "sugarcrepe", "wic", "winogrande"] {
        let src = bench_dir.join(sub);
        let dst = eval_dir.join(sub);
        if src.is_dir() && !dst.exists() {
            run_cmd(
                "cp",
                &["-a", &src.to_string_lossy(), &dst.to_string_lossy()],
            )?;
        }
    }
    Ok(())
}

/// Downloads FSD50K metadata/ground-truth (and optional dev audio) from Zenodo 4060432.
pub(crate) fn fetch_fsd50k(data_root: &Path, include_audio: bool) -> Result<(), XtaskError> {
    let dest = data_root.join("train").join("fsd50k");
    fs::create_dir_all(&dest)?;
    let base = "https://zenodo.org/records/4060432/files";
    let mut files = vec!["FSD50K.ground_truth.zip", "FSD50K.metadata.zip"];
    if include_audio {
        files.extend([
            "FSD50K.dev_audio.z01",
            "FSD50K.dev_audio.z02",
            "FSD50K.dev_audio.z03",
            "FSD50K.dev_audio.z04",
            "FSD50K.dev_audio.z05",
            "FSD50K.dev_audio.zip",
        ]);
    }
    for fname in files {
        let url = format!("{base}/{fname}?download=1");
        download_url_atomic(&url, &dest.join(fname))?;
    }
    for zname in ["FSD50K.ground_truth.zip", "FSD50K.metadata.zip"] {
        let zp = dest.join(zname);
        if zp.is_file() {
            run_cmd("unzip", &["-q", "-o", &zp.to_string_lossy(), "-d", &dest.to_string_lossy()])?;
        }
    }
    write_attribution(
        &dest.join("ATTRIBUTION.json"),
        &AttributionMeta {
            dataset: "FSD50K dev (per-clip CC0/CC-BY-3.0 filtered at load time)",
            source_url: "https://zenodo.org/records/4060432",
            license: "CC0-1.0, CC-BY-3.0",
            tier: "Permissive",
            synthetic_model: None,
            disclosure: "CC-BY-NC and Sampling+ clips plus all ESC-50 Freesound IDs are excluded at load time",
            item_count: 34_976,
        },
    )?;
    Ok(())
}

/// Downloads IntPhys 2 (`facebook/IntPhys2`, evaluation-only) into `<data_root>/eval/intphys2/`.
pub(crate) fn fetch_intphys2(data_root: &Path, include_debug: bool) -> Result<(), XtaskError> {
    let dest = data_root.join("eval").join("intphys2");
    fs::create_dir_all(&dest)?;
    let mut splits = vec!["Main"];
    if include_debug {
        splits.push("Debug");
    }
    for split in splits {
        let split_dir = dest.join(split);
        fs::create_dir_all(&split_dir)?;
        let meta_url = format!(
            "https://huggingface.co/datasets/facebook/IntPhys2/resolve/main/{split}/metadata.csv"
        );
        download_url_atomic(&meta_url, &split_dir.join("metadata.csv"))?;
        let tar_url = format!(
            "https://huggingface.co/datasets/facebook/IntPhys2/resolve/main/{split}/{split}.tar.gz"
        );
        let tar_path = split_dir.join(format!("{split}.tar.gz"));
        download_url_atomic(&tar_url, &tar_path)?;
        run_cmd("tar", &["-xzf", &tar_path.to_string_lossy(), "-C", &split_dir.to_string_lossy()])?;
    }
    Ok(())
}

/// Downloads official Amazon MASSIVE v1.0 (`CC BY 4.0`), strictly splitting train/dev vs test.
pub(crate) fn fetch_massive(data_root: &Path) -> Result<(), XtaskError> {
    let train_out = data_root.join("train").join("massive");
    let eval_out = data_root.join("eval").join("massive");
    fs::create_dir_all(&train_out)?;
    fs::create_dir_all(&eval_out)?;
    let tmp_tar = data_root.join("cache").join(".tmp_massive_1.0.tar.gz");
    let tmp_dir = data_root.join("cache").join(".tmp_massive_extract");
    fs::create_dir_all(&tmp_dir)?;
    download_url_atomic(
        "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz",
        &tmp_tar,
    )?;
    run_cmd("tar", &["-xzf", &tmp_tar.to_string_lossy(), "-C", &tmp_dir.to_string_lossy()])?;

    let data_dir = tmp_dir.join("1.0").join("data");
    for locale in ["en-US", "pt-PT", "es-ES", "de-DE"] {
        let src = data_dir.join(format!("{locale}.jsonl"));
        if !src.is_file() {
            continue;
        }
        let reader = BufReader::new(File::open(&src)?);
        let mut tr_w = BufWriter::new(File::create(train_out.join(format!("{locale}.jsonl")))?);
        let mut ev_w = BufWriter::new(File::create(eval_out.join(format!("{locale}.jsonl")))?);
        for line in reader.lines().map_while(Result::ok) {
            if let Ok(v) = serde_json::from_str::<Value>(&line) {
                let part = v.get("partition").and_then(|x| x.as_str()).unwrap_or("");
                if part == "test" {
                    writeln!(ev_w, "{line}")?;
                } else if part == "train" || part == "dev" {
                    writeln!(tr_w, "{line}")?;
                }
            }
        }
        tr_w.flush()?;
        ev_w.flush()?;
    }
    let _ = fs::remove_dir_all(&tmp_dir);
    let _ = fs::remove_file(&tmp_tar);
    write_attribution(
        &train_out.join("ATTRIBUTION.json"),
        &AttributionMeta {
            dataset: "Amazon MASSIVE v1.0 (train+dev splits only)",
            source_url: "https://huggingface.co/datasets/AmazonScience/massive",
            license: "CC-BY-4.0",
            tier: "Permissive",
            synthetic_model: None,
            disclosure: "test partition strictly separated into data/eval/massive",
            item_count: 4,
        },
    )?;
    Ok(())
}

/// Downloads MuJoCo release binary into `<data_root>/cache/mujoco/mujoco-<version>/`.
pub(crate) fn fetch_mujoco(data_root: &Path, version: &str) -> Result<(), XtaskError> {
    let base = data_root.join("cache").join("mujoco");
    let extract_dir = base.join(format!("mujoco-{version}"));
    if extract_dir.join("lib").is_dir() {
        println!("[xtask] MuJoCo {version} already present at {}", extract_dir.display());
        return Ok(());
    }
    fs::create_dir_all(&base)?;
    let arch = std::env::consts::ARCH;
    let archive_name = format!("mujoco-{version}-linux-{arch}.tar.gz");
    let url = format!(
        "https://github.com/google-deepmind/mujoco/releases/download/{version}/{archive_name}"
    );
    let archive_path = base.join(&archive_name);
    download_url_atomic(&url, &archive_path)?;
    run_cmd("tar", &["-xzf", &archive_path.to_string_lossy(), "-C", &base.to_string_lossy()])?;
    let _ = fs::remove_file(&archive_path);
    println!("[xtask] MuJoCo {version} ready at {}", extract_dir.display());
    Ok(())
}

/// Downloads OpenAssistant `oasst1` (`Apache-2.0`) multi-turn dialogue pairs into `<data_root>/train/oasst1/`.
pub(crate) fn fetch_oasst1(data_root: &Path) -> Result<(), XtaskError> {
    let out_dir = data_root.join("train").join("oasst1");
    fs::create_dir_all(&out_dir)?;
    let gz_path = out_dir.join("2023-04-12_oasst_ready.messages.jsonl.gz");
    download_url_atomic(
        "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.messages.jsonl.gz",
        &gz_path,
    )?;
    write_attribution(
        &out_dir.join("ATTRIBUTION.json"),
        &AttributionMeta {
            dataset: "OpenAssistant oasst1",
            source_url: "https://huggingface.co/datasets/OpenAssistant/oasst1",
            license: "Apache-2.0",
            tier: "Permissive",
            synthetic_model: None,
            disclosure: "human-written multilingual conversation trees",
            item_count: 1,
        },
    )?;
    Ok(())
}

/// Downloads permissive `M110` childhood corpus raw archives (`oasst2`, `Tatoeba` en/pt/es/de).
pub(crate) fn fetch_childhood_m110(data_root: &Path) -> Result<(), XtaskError> {
    let out_dir = data_root.join("train").join("childhood_m110");
    fs::create_dir_all(&out_dir)?;
    let dl_dir = data_root.join("cache").join(".tmp_childhood_m110");
    fs::create_dir_all(&dl_dir)?;
    download_url_atomic(
        "https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/main/2023-11-05_oasst2_ready.messages.jsonl.gz",
        &dl_dir.join("oasst2.messages.jsonl.gz"),
    )?;
    for iso3 in ["eng", "por", "spa", "deu"] {
        let url = format!(
            "https://downloads.tatoeba.org/exports/per_language/{iso3}/{iso3}_sentences.tsv.bz2"
        );
        download_url_atomic(&url, &dl_dir.join(format!("{iso3}_sentences.tsv.bz2")))?;
    }
    write_attribution(
        &out_dir.join("ATTRIBUTION.json"),
        &AttributionMeta {
            dataset: "childhood_m110 (oasst1 + oasst2 + Tatoeba + FineWeb-Edu/2 + Gutenberg)",
            source_url: "https://huggingface.co/datasets/OpenAssistant/oasst2",
            license: "Apache-2.0, CC-BY-2.0, ODC-By-1.0, PD",
            tier: "Permissive",
            synthetic_model: None,
            disclosure: "permissive multilingual dialogue & prose corpus; zero CC-BY-SA",
            item_count: 4,
        },
    )?;
    Ok(())
}

/// Downloads permissive SPDX-filtered `bigcode/the-stack-smol-xl` slices (`M115`).
pub(crate) fn fetch_permissive_code_m115(data_root: &Path) -> Result<(), XtaskError> {
    let out_dir = data_root.join("train").join("permissive_code_m115");
    fs::create_dir_all(&out_dir)?;
    let langs = ["rust", "python", "go", "typescript", "javascript", "html", "css"];
    let mut total_kept = 0usize;
    for lang in langs {
        let url = format!(
            "https://huggingface.co/datasets/bigcode/the-stack-smol-xl/resolve/main/data/{lang}/data.json"
        );
        let raw_path = data_root
            .join("cache")
            .join(".tmp_stack_smol_xl")
            .join(format!("{lang}.json"));
        download_url_atomic(&url, &raw_path)?;
        let out_jsonl = out_dir.join(format!("{lang}.jsonl"));
        let mut writer = BufWriter::new(File::create(&out_jsonl)?);
        let mut kept = 0usize;
        if let Ok(f) = File::open(&raw_path) {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                let Ok(v) = serde_json::from_str::<Value>(line.trim()) else {
                    continue;
                };
                let ok_lic = v
                    .get("max_stars_repo_licenses")
                    .and_then(|x| x.as_array())
                    .map(|arr| {
                        !arr.is_empty()
                            && arr
                                .iter()
                                .filter_map(|l| l.as_str())
                                .all(is_permissive_spdx)
                    })
                    .unwrap_or(false);
                if !ok_lic {
                    continue;
                }
                if let Some(code) = v.get("content").and_then(|x| x.as_str()) {
                    if code.len() >= 16 && code.len() <= 2400 {
                        let rec = json!({ "lang": lang, "code": code });
                        writeln!(writer, "{rec}")?;
                        kept += 1;
                    }
                }
            }
        }
        writer.flush()?;
        total_kept += kept;
        println!("[xtask] permissive_code_m115/{lang}.jsonl: kept {kept} permissive rows");
    }
    write_attribution(
        &out_dir.join("ATTRIBUTION.json"),
        &AttributionMeta {
            dataset: "bigcode/the-stack-smol-xl (permissive SPDX subset)",
            source_url: "https://huggingface.co/datasets/bigcode/the-stack-smol-xl",
            license: "MIT, Apache-2.0, BSD, ISC, Unlicense, CC0-1.0, 0BSD, Zlib",
            tier: "Permissive",
            synthetic_model: None,
            disclosure: "strict per-repo SPDX allowlist; zero GPL/LGPL/AGPL/GFDL/CC-BY-SA",
            item_count: total_kept,
        },
    )?;
    Ok(())
}

/// Downloads permissive vision corpus metadata & archives (`DOCCI` CC BY 4.0, `Open Images` CC BY 2.0, `PD12M`).
pub(crate) fn fetch_permissive_vision(data_root: &Path) -> Result<(), XtaskError> {
    let out_dir = data_root.join("train").join("permissive_vision");
    let dl_dir = data_root.join("cache").join(".tmp_permissive_vision");
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&dl_dir)?;
    download_url_atomic(
        "https://storage.googleapis.com/docci/data/docci_descriptions.jsonlines",
        &dl_dir.join("docci_descriptions.jsonlines"),
    )?;
    download_url_atomic(
        "https://storage.googleapis.com/docci/data/docci_images.tar.gz",
        &dl_dir.join("docci_images.tar.gz"),
    )?;
    download_url_atomic(
        "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
        &dl_dir.join("openimages_train.csv"),
    )?;
    download_url_atomic(
        "https://storage.googleapis.com/localized-narratives/annotations/open_images_train_v6_captions.jsonl",
        &dl_dir.join("openimages_captions.jsonl"),
    )?;
    write_attribution(
        &out_dir.join("ATTRIBUTION.json"),
        &AttributionMeta {
            dataset: "DOCCI + Open Images (CC BY 2.0) + PD12M",
            source_url: "https://google.github.io/docci/",
            license: "CC-BY-4.0, CC-BY-2.0, CC0-1.0, MIT",
            tier: "Permissive",
            synthetic_model: Some("Florence-2 (PD12M captions only)"),
            disclosure: "PD12M synthetic Florence-2 captions disclosed; DOCCI and Open Images are human-captioned",
            item_count: 54_543,
        },
    )?;
    Ok(())
}

/// Downloads OpenSLR-12 LibriSpeech `dev-clean` (train) and `test-clean` (eval), `CC BY 4.0`.
pub(crate) fn fetch_read_speech(data_root: &Path, include_100h: bool) -> Result<(), XtaskError> {
    let out_dir = data_root.join("train").join("librispeech");
    let eval_dir = data_root.join("eval").join("librispeech");
    fs::create_dir_all(&out_dir)?;
    fs::create_dir_all(&eval_dir)?;
    let dl_dir = data_root.join("cache").join(".tmp_librispeech");
    fs::create_dir_all(&dl_dir)?;

    let mut splits: Vec<(&str, &Path)> = vec![("dev-clean", &out_dir), ("test-clean", &eval_dir)];
    if include_100h {
        splits.push(("train-clean-100", &out_dir));
    }
    for (split, dst) in splits {
        let tgz = dl_dir.join(format!("{split}.tar.gz"));
        let url = format!("https://www.openslr.org/resources/12/{split}.tar.gz");
        download_url_atomic(&url, &tgz)?;
        run_cmd("tar", &["-xzf", &tgz.to_string_lossy(), "-C", &dst.to_string_lossy()])?;
    }
    write_attribution(
        &out_dir.join("ATTRIBUTION.json"),
        &AttributionMeta {
            dataset: "LibriSpeech (OpenSLR-12, dev-clean/train-clean-100)",
            source_url: "https://www.openslr.org/12/",
            license: "CC-BY-4.0",
            tier: "Permissive",
            synthetic_model: None,
            disclosure: "test-clean strictly separated into data/eval/librispeech",
            item_count: if include_100h { 2 } else { 1 },
        },
    )?;
    Ok(())
}

/// Downloads permissive robotics episode chunks (`LIBERO` MIT + `WT-MM/lerobot_tactile` Apache-2.0).
pub(crate) fn fetch_robotics(data_root: &Path, libero_eps: usize, tactile_eps: usize) -> Result<(), XtaskError> {
    let rob_dir = data_root.join("cache").join("robotics");
    let libero_dir = rob_dir.join("libero");
    let tactile_dir = rob_dir.join("lerobot_tactile");
    fs::create_dir_all(&libero_dir)?;
    fs::create_dir_all(&tactile_dir)?;

    download_url_atomic(
        "https://huggingface.co/datasets/physical-intelligence/libero/resolve/main/meta/tasks.jsonl",
        &libero_dir.join("tasks.jsonl"),
    )?;

    for (api_url, dl_base, dst_dir, limit) in [
        (
            "https://huggingface.co/api/datasets/HuggingFaceVLA/libero/tree/main/data/chunk-000",
            "https://huggingface.co/datasets/HuggingFaceVLA/libero/resolve/main/data/chunk-000",
            &libero_dir,
            libero_eps,
        ),
        (
            "https://huggingface.co/api/datasets/WT-MM/lerobot_tactile/tree/main/data/chunk-000",
            "https://huggingface.co/datasets/WT-MM/lerobot_tactile/resolve/main/data/chunk-000",
            &tactile_dir,
            tactile_eps,
        ),
    ] {
        let mut seen = HashSet::new();
        let tree = fetch_json_with_retry(api_url, 4)?;
        if let Some(arr) = tree.as_array() {
            for item in arr {
                if seen.len() >= limit {
                    break;
                }
                let Some(path) = item.get("path").and_then(|x| x.as_str()) else {
                    continue;
                };
                if !path.ends_with(".parquet") {
                    continue;
                }
                let fname = PathBuf::from(path)
                    .file_name()
                    .and_then(|x| x.to_str())
                    .unwrap_or("")
                    .to_string();
                if fname.is_empty() || !seen.insert(fname.clone()) {
                    continue;
                }
                download_url_atomic(&format!("{dl_base}/{fname}"), &dst_dir.join(&fname))?;
            }
        }
    }
    Ok(())
}

fn is_valid_arc_grid(val: &Value) -> bool {
    let Some(rows) = val.as_array() else {
        return false;
    };
    if rows.is_empty() || rows.len() > 30 {
        return false;
    }
    let Some(first_row) = rows[0].as_array() else {
        return false;
    };
    let width = first_row.len();
    if width == 0 || width > 30 {
        return false;
    }
    for row in rows {
        let Some(cells) = row.as_array() else {
            return false;
        };
        if cells.len() != width {
            return false;
        }
        for cell in cells {
            let Some(color) = cell.as_u64() else {
                return false;
            };
            if color > 9 {
                return false;
            }
        }
    }
    true
}

fn is_valid_arc_task_json(bytes: &[u8]) -> bool {
    let Ok(val) = serde_json::from_slice::<Value>(bytes) else {
        return false;
    };
    for split in ["train", "test"] {
        let Some(pairs) = val.get(split).and_then(|v| v.as_array()) else {
            return false;
        };
        if pairs.is_empty() {
            return false;
        }
        for pair in pairs {
            let Some(inp) = pair.get("input") else {
                return false;
            };
            let Some(out) = pair.get("output") else {
                return false;
            };
            if !is_valid_arc_grid(inp) || !is_valid_arc_grid(out) {
                return false;
            }
        }
    }
    true
}

fn write_file_atomic(dest: &Path, bytes: &[u8]) -> Result<(), XtaskError> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        "{}.tmp",
        dest.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("concept_arc")
    );
    let tmp = dest.with_file_name(tmp_name);
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, dest)?;
    Ok(())
}

fn count_concept_arc_json_files(corpus_dir: &Path) -> usize {
    let Ok(groups) = fs::read_dir(corpus_dir) else {
        return 0;
    };
    let mut total = 0usize;
    for g in groups.flatten() {
        let gp = g.path();
        if !gp.is_dir() {
            continue;
        }
        if let Ok(files) = fs::read_dir(&gp) {
            for f in files.flatten() {
                let fp = f.path();
                if fp.is_file() && fp.extension().and_then(|e| e.to_str()) == Some("json") {
                    total += 1;
                }
            }
        }
    }
    total
}

fn extract_concept_arc_tar_gz(tar_gz_bytes: &[u8], out_root: &Path) -> Result<usize, XtaskError> {
    let decoder = GzDecoder::new(Cursor::new(tar_gz_bytes));
    let mut archive = Archive::new(decoder);
    let mut extracted_tasks = 0usize;

    for entry_res in archive.entries()? {
        let mut entry = entry_res?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let raw_path = entry.path()?.into_owned();
        let mut parts: Vec<String> = Vec::new();
        let mut unsafe_path = false;
        for comp in raw_path.components() {
            match comp {
                Component::Normal(os) => parts.push(os.to_string_lossy().into_owned()),
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    unsafe_path = true;
                    break;
                }
            }
        }
        if unsafe_path || parts.len() < 2 {
            continue;
        }
        // Strip single top-level GitHub archive prefix directory (e.g. ConceptARC-<sha>/).
        let rel = &parts[1..];
        let dest = if rel.len() == 1 && (rel[0] == "LICENSE" || rel[0] == "README.md") {
            out_root.join(&rel[0])
        } else if rel.len() == 3 && rel[0] == "corpus" && rel[2].ends_with(".json") {
            out_root.join("corpus").join(&rel[1]).join(&rel[2])
        } else {
            // Explicitly ignore MinimalTasks/, editor/, data.xlsx, .gitmodules, etc.
            continue;
        };

        let mut buf = Vec::new();
        entry
            .by_ref()
            .take(4 * 1024 * 1024)
            .read_to_end(&mut buf)?;
        if rel.len() == 3 && !is_valid_arc_task_json(&buf) {
            return Err(XtaskError::Cli(format!(
                "invalid ConceptARC task JSON in archive entry '{}'",
                raw_path.display()
            )));
        }
        write_file_atomic(&dest, &buf)?;
        if rel.len() == 3 {
            extracted_tasks += 1;
        }
    }
    Ok(extracted_tasks)
}

pub(crate) fn fetch_concept_arc(data_root: &Path, force: bool) -> Result<(), XtaskError> {
    let dest_dir = data_root.join("eval").join("concept_arc");
    let corpus_dir = dest_dir.join("corpus");
    let attr_path = dest_dir.join("ATTRIBUTION.json");
    let license_path = dest_dir.join("LICENSE");

    if !force && attr_path.is_file() && license_path.is_file() {
        let existing = count_concept_arc_json_files(&corpus_dir);
        if existing >= CONCEPT_ARC_EXPECTED_TASKS {
            println!(
                "[xtask] skip existing {} ({existing} tasks)",
                dest_dir.display()
            );
            return Ok(());
        }
    }

    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(60)))
        .user_agent(USER_AGENT)
        .build()
        .new_agent();
    let mut last_err = String::new();
    let mut archive_bytes: Option<Vec<u8>> = None;
    for attempt in 0..3usize {
        match agent.get(CONCEPT_ARC_TARBALL_URL).call() {
            Ok(mut resp) => match resp
                .body_mut()
                .with_config()
                .limit(CONCEPT_ARC_MAX_ARCHIVE_BYTES)
                .read_to_vec()
            {
                Ok(bytes) => {
                    archive_bytes = Some(bytes);
                    break;
                }
                Err(e) => last_err = format!("read body failed: {e}"),
            },
            Err(e) => last_err = e.to_string(),
        }
        if attempt < 2 {
            thread::sleep(Duration::from_millis(1200 * (attempt as u64 + 1)));
        }
    }
    let Some(bytes) = archive_bytes else {
        return Err(XtaskError::Http {
            url: CONCEPT_ARC_TARBALL_URL.to_string(),
            msg: last_err,
        });
    };

    if force && corpus_dir.exists() {
        fs::remove_dir_all(&corpus_dir)?;
    }
    fs::create_dir_all(&dest_dir)?;
    let count = extract_concept_arc_tar_gz(&bytes, &dest_dir)?;
    if count != CONCEPT_ARC_EXPECTED_TASKS {
        return Err(XtaskError::Cli(format!(
            "ConceptARC expected {CONCEPT_ARC_EXPECTED_TASKS} tasks, extracted {count}"
        )));
    }
    let disclosure = format!(
        "Moskvichev, Odouard & Mitchell (TMLR 2023), ConceptARC corpus pinned at {} (16 concept groups x 10 tasks = 160 tasks, 480 test grids; MinimalTasks excluded). Strictly eval-only; never ingested into training corpora.",
        &CONCEPT_ARC_COMMIT[..8]
    );
    write_attribution(
        &attr_path,
        &AttributionMeta {
            dataset: "ConceptARC",
            source_url: CONCEPT_ARC_TARBALL_URL,
            license: "MIT",
            tier: "Permissive (eval-only)",
            synthetic_model: None,
            disclosure: &disclosure,
            item_count: count,
        },
    )?;
    println!(
        "[xtask] fetched ConceptARC ({count} tasks, {} bytes archive) -> {}",
        bytes.len(),
        dest_dir.display()
    );
    Ok(())
}

const LONGMEMEVAL_S_URL: &str =
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json";
const LONGMEMEVAL_S_EXPECTED_ITEMS: usize = 500;

#[derive(serde::Deserialize)]
struct LmeIdOnly {
    question_id: String,
}

fn validate_longmemeval_s_json(path: &Path) -> Result<usize, XtaskError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let items: Vec<LmeIdOnly> = serde_json::from_reader(reader).map_err(|e| {
        XtaskError::Cli(format!(
            "invalid LongMemEval-S JSON {}: {e}",
            path.display()
        ))
    })?;
    if items.len() != LONGMEMEVAL_S_EXPECTED_ITEMS {
        return Err(XtaskError::Cli(format!(
            "LongMemEval-S expected {LONGMEMEVAL_S_EXPECTED_ITEMS} items, found {}",
            items.len()
        )));
    }
    if items.iter().any(|it| it.question_id.trim().is_empty()) {
        return Err(XtaskError::Cli(
            "LongMemEval-S contains an item with empty question_id".to_string(),
        ));
    }
    Ok(items.len())
}

pub(crate) fn fetch_longmemeval_s(data_root: &Path, force: bool) -> Result<(), XtaskError> {
    let dest_dir = data_root.join("eval").join("longmemeval");
    let dest_file = dest_dir.join("longmemeval_s_cleaned.json");
    let attr_path = dest_dir.join("ATTRIBUTION.json");
    fs::create_dir_all(&dest_dir)?;

    if !force && dest_file.is_file() && fs::metadata(&dest_file).map(|m| m.len() > 0).unwrap_or(false) {
        let count = validate_longmemeval_s_json(&dest_file)?;
        if !attr_path.is_file() {
            write_attribution(
                &attr_path,
                &AttributionMeta {
                    dataset: "LongMemEval-S (cleaned)",
                    source_url: LONGMEMEVAL_S_URL,
                    license: "MIT",
                    tier: "Permissive (eval-only)",
                    synthetic_model: None,
                    disclosure: "Wu et al. (ICLR 2025, arXiv:2410.10813), LongMemEval-S cleaned split (500 questions, full multi-session histories). Strictly eval-only; never ingested into training corpora.",
                    item_count: count,
                },
            )?;
        }
        println!(
            "[xtask] skip existing {} ({count} items)",
            dest_file.display()
        );
        return Ok(());
    }

    if force && dest_file.exists() {
        fs::remove_file(&dest_file)?;
    }
    download_url_atomic(LONGMEMEVAL_S_URL, &dest_file)?;
    let count = validate_longmemeval_s_json(&dest_file)?;
    write_attribution(
        &attr_path,
        &AttributionMeta {
            dataset: "LongMemEval-S (cleaned)",
            source_url: LONGMEMEVAL_S_URL,
            license: "MIT",
            tier: "Permissive (eval-only)",
            synthetic_model: None,
            disclosure: "Wu et al. (ICLR 2025, arXiv:2410.10813), LongMemEval-S cleaned split (500 questions, full multi-session histories). Strictly eval-only; never ingested into training corpora.",
            item_count: count,
        },
    )?;
    println!(
        "[xtask] fetched LongMemEval-S ({count} items) -> {}",
        dest_file.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use tar::{Builder, Header};

    const ALL_FETCH_SUBCOMMANDS: &[&str] = &[
        "fetch-coco-eval",
        "fetch-concept-arc",
        "fetch-longmemeval-s",
        "fetch-speech-commands",
        "fetch-vg-graphs",
        "fetch-atomic2020",
        "fetch-base-datasets",
        "fetch-eval-benchmarks",
        "fetch-eval-data",
        "fetch-fsd50k",
        "fetch-intphys2",
        "fetch-childhood-m110",
        "fetch-permissive-code-m115",
        "fetch-massive",
        "fetch-mujoco",
        "fetch-oasst1",
        "fetch-permissive-vision",
        "fetch-read-speech",
        "fetch-robotics",
    ];

    #[test]
    fn all_fetch_subcommands_are_unique_and_prefixed() {
        let mut set = HashSet::new();
        for &cmd in ALL_FETCH_SUBCOMMANDS {
            assert!(cmd.starts_with("fetch-"), "expected fetch- prefix: {cmd}");
            assert!(set.insert(cmd), "duplicate subcommand: {cmd}");
        }
        assert_eq!(ALL_FETCH_SUBCOMMANDS.len(), 19);
    }

    #[test]
    fn validate_longmemeval_s_json_rejects_invalid_payloads() {
        let tmp_root = std::env::temp_dir().join(format!(
            "neuroaxis_xtask_lme_s_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).expect("mkdir");
        let bad_syntax = tmp_root.join("bad.json");
        fs::write(&bad_syntax, b"{not json").expect("write");
        assert!(validate_longmemeval_s_json(&bad_syntax).is_err());

        let short_arr = tmp_root.join("short.json");
        fs::write(&short_arr, br#"[{"question_id":"q1"}]"#).expect("write");
        assert!(validate_longmemeval_s_json(&short_arr).is_err());

        let valid_arr = tmp_root.join("valid.json");
        let mut items = Vec::with_capacity(LONGMEMEVAL_S_EXPECTED_ITEMS);
        for i in 0..LONGMEMEVAL_S_EXPECTED_ITEMS {
            items.push(serde_json::json!({ "question_id": format!("q_{i}") }));
        }
        fs::write(&valid_arr, serde_json::to_vec(&items).expect("ser")).expect("write");
        assert_eq!(
            validate_longmemeval_s_json(&valid_arr).expect("valid"),
            LONGMEMEVAL_S_EXPECTED_ITEMS
        );
        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn extract_concept_arc_tar_gz_extracts_corpus_and_rejects_minimal_and_traversal() {
        let mut gz_buf = Vec::new();
        {
            let enc = GzEncoder::new(&mut gz_buf, Compression::default());
            let mut tar = Builder::new(enc);
            let add_file = |tar: &mut Builder<_>, path: &str, data: &[u8]| {
                let mut hdr = Header::new_gnu();
                hdr.set_size(data.len() as u64);
                hdr.set_mode(0o644);
                hdr.set_cksum();
                let _ = tar.append_data(&mut hdr, path, data);
            };
            let task_json =
                br#"{"train":[{"input":[[0,1]],"output":[[1,0]]}],"test":[{"input":[[2,0]],"output":[[0,2]]}]}"#;
            add_file(&mut tar, "ConceptARC-test/LICENSE", b"MIT License\n");
            add_file(
                &mut tar,
                "ConceptARC-test/corpus/Center/Center1.json",
                task_json,
            );
            add_file(
                &mut tar,
                "ConceptARC-test/MinimalTasks/CenterMinimal.json",
                task_json,
            );
            let mut bad_hdr = Header::new_gnu();
            bad_hdr.set_size(task_json.len() as u64);
            bad_hdr.set_mode(0o644);
            let _ = bad_hdr.set_path("ConceptARC-test/corpus/../../evil.json");
            bad_hdr.set_cksum();
            let _ = tar.append(&bad_hdr, &task_json[..]);
            let enc = tar.into_inner().expect("tar finish");
            enc.finish().expect("gzip finish");
        }

        let tmp_root = std::env::temp_dir().join(format!(
            "neuroaxis_xtask_concept_arc_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let count = extract_concept_arc_tar_gz(&gz_buf, &tmp_root).expect("extract succeeds");
        assert_eq!(count, 1);
        assert!(tmp_root.join("LICENSE").is_file());
        assert!(tmp_root.join("corpus/Center/Center1.json").is_file());
        assert!(!tmp_root.join("MinimalTasks").exists());
        assert!(!tmp_root.join("evil.json").exists());
        let _ = fs::remove_dir_all(&tmp_root);
    }
}
