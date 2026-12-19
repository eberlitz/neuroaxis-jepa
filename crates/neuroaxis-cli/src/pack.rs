//! Portable tarball packer for sharing checkpoints and a live session without git.
//!
//! Uses only workspace `flate2` + `tar` + a small pure-Rust SHA-256 (FIPS 180-4).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use tar::{Archive, Builder, EntryType, Header};

use crate::common;

const MANIFEST_ARCHIVE_PATH: &str = "data/pack-manifest.json";
const PACK_FORMAT_VERSION: u32 = 1;
const DEFAULT_OUTPUT_NAME: &str = "neuroaxis-pack.tar.gz";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct PackFileEntry {
    path: String,
    bytes: u64,
    sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PackManifest {
    format_version: u32,
    created_unix_secs: u64,
    includes_session: bool,
    file_count: usize,
    total_bytes: u64,
    files: Vec<PackFileEntry>,
}

struct CollectedFile {
    source: PathBuf,
    archive_path: String,
}

pub(crate) fn run_pack(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("help" | "--help" | "-h") => {
            print_pack_usage();
            Ok(())
        }
        Some("create") => run_pack_create(&args[1..]),
        Some("unpack") => run_pack_unpack(&args[1..]),
        Some("inspect" | "verify") => run_pack_inspect(&args[1..]),
        None => run_pack_create(&[]),
        Some(flag) if flag.starts_with('-') => run_pack_create(args),
        Some(other) => Err(format!(
            "unknown pack subcommand '{other}'. Run `neuroaxis-cli pack --help` for usage."
        )),
    }
}

fn print_pack_usage() {
    println!("USAGE:");
    println!("  neuroaxis-cli pack [create] [flags...]   Create a portable .tar.gz pack");
    println!("  neuroaxis-cli pack unpack <ARCHIVE>      Safely extract & verify a pack");
    println!("  neuroaxis-cli pack inspect <ARCHIVE>     List & verify a pack without extracting");
    println!();
    println!("CREATE FLAGS:");
    println!("  -o, --output <PATH>       Output archive path (default: {DEFAULT_OUTPUT_NAME})");
    println!("  --checkpoints <DIR>       Checkpoints dir (default: data/checkpoints)");
    println!("  --session <DIR>           Session dir (default: data/sessions/live)");
    println!("  --no-session              Pack checkpoints only");
    println!("  --fast                    Use faster gzip compression");
    println!();
    println!("UNPACK FLAGS:");
    println!("  --dest <DIR>              Destination root dir (default: repo root)");
    println!("  --force                   Overwrite existing files under --dest");
}

fn run_pack_create(args: &[String]) -> Result<(), String> {
    let mut output = PathBuf::from(DEFAULT_OUTPUT_NAME);
    let data_root = common::default_data_root();
    let mut checkpoints_dir = data_root.join("checkpoints");
    let mut session_dir = data_root.join("sessions").join("live");
    let mut include_session = true;
    let mut fast = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| format!("missing value after {}", args[i]))?;
                output = PathBuf::from(val);
                i += 2;
            }
            "--checkpoints" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --checkpoints".to_string())?;
                checkpoints_dir = PathBuf::from(val);
                i += 2;
            }
            "--session" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --session".to_string())?;
                session_dir = PathBuf::from(val);
                i += 2;
            }
            "--no-session" => {
                include_session = false;
                i += 1;
            }
            "--fast" => {
                fast = true;
                i += 1;
            }
            other => {
                return Err(format!(
                    "unknown flag '{other}' for `pack create`. Run `neuroaxis-cli pack --help`."
                ));
            }
        }
    }

    if !checkpoints_dir.is_dir() {
        return Err(format!(
            "checkpoints directory does not exist: {}",
            checkpoints_dir.display()
        ));
    }
    if include_session && !session_dir.is_dir() {
        return Err(format!(
            "session directory does not exist: {} (pass --no-session to pack checkpoints only)",
            session_dir.display()
        ));
    }

    let mut collected = Vec::new();
    let mut skipped = Vec::new();
    collect_files(&checkpoints_dir, &checkpoints_dir, "data/checkpoints", &mut collected, &mut skipped)?;
    if include_session {
        collect_files(&session_dir, &session_dir, "data/sessions/live", &mut collected, &mut skipped)?;
    }
    collected.sort_by(|a, b| a.archive_path.cmp(&b.archive_path));

    let mut manifest_files = Vec::with_capacity(collected.len());
    let mut total_bytes = 0u64;
    for entry in &collected {
        let (bytes, sha256) = sha256_file(&entry.source)?;
        total_bytes = total_bytes.saturating_add(bytes);
        manifest_files.push(PackFileEntry {
            path: entry.archive_path.clone(),
            bytes,
            sha256,
        });
    }

    let created_unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let manifest = PackManifest {
        format_version: PACK_FORMAT_VERSION,
        created_unix_secs,
        includes_session: include_session,
        file_count: manifest_files.len(),
        total_bytes,
        files: manifest_files,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| format!("failed to serialize pack manifest: {e}"))?;

    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| {
            format!("failed to create output directory {}: {e}", parent.display())
        })?;
    }

    let tmp_output = temp_sibling_path(&output);
    let compression = if fast {
        Compression::fast()
    } else {
        Compression::default()
    };

    let write_res = write_tar_gz(&tmp_output, &collected, &manifest_bytes, compression);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_output);
        return Err(err);
    }

    let (compressed_bytes, tarball_sha256) = match sha256_file(&tmp_output) {
        Ok(res) => res,
        Err(err) => {
            let _ = fs::remove_file(&tmp_output);
            return Err(err);
        }
    };

    if let Err(err) = fs::rename(&tmp_output, &output) {
        let _ = fs::remove_file(&tmp_output);
        return Err(format!(
            "failed to finalize archive {} -> {}: {err}",
            tmp_output.display(),
            output.display()
        ));
    }

    println!(
        "Packed {} files ({:.1} MiB raw -> {:.1} MiB compressed)",
        manifest.file_count,
        mib(total_bytes),
        mib(compressed_bytes)
    );
    if !skipped.is_empty() {
        println!(
            "Skipped {} non-regular/transient entries (e.g. {})",
            skipped.len(),
            skipped[0]
        );
    }
    println!("Output: {}", output.display());
    println!("SHA-256: {tarball_sha256}");
    println!("Unpack: neuroaxis-cli pack unpack {}", output.display());
    Ok(())
}

fn run_pack_unpack(args: &[String]) -> Result<(), String> {
    let mut archive_path: Option<PathBuf> = None;
    let mut dest = common::default_data_root()
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let mut force = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dest" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value after --dest".to_string())?;
                dest = PathBuf::from(val);
                i += 2;
            }
            "--force" => {
                force = true;
                i += 1;
            }
            flag if flag.starts_with('-') => {
                return Err(format!(
                    "unknown flag '{flag}' for `pack unpack`. Run `neuroaxis-cli pack --help`."
                ));
            }
            positional => {
                if archive_path.is_some() {
                    return Err(format!("unexpected extra argument '{positional}'"));
                }
                archive_path = Some(PathBuf::from(positional));
                i += 1;
            }
        }
    }

    let archive_path = archive_path
        .ok_or_else(|| "missing <ARCHIVE> path. Usage: neuroaxis-cli pack unpack <ARCHIVE>".to_string())?;

    // Pass 1: pre-flight scan for unsafe entries and existing file conflicts.
    let mut conflicts = Vec::new();
    {
        let file = File::open(&archive_path)
            .map_err(|e| format!("failed to open archive {}: {e}", archive_path.display()))?;
        let decoder = GzDecoder::new(BufReader::new(file));
        let mut archive = Archive::new(decoder);
        let entries = archive
            .entries()
            .map_err(|e| format!("failed to read archive entries: {e}"))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("corrupt archive entry: {e}"))?;
            let entry_type = entry.header().entry_type();
            if entry_type != EntryType::Regular && entry_type != EntryType::Directory {
                return Err(format!(
                    "refusing to unpack unsupported tar entry type: {entry_type:?}"
                ));
            }
            let raw_path = entry
                .path()
                .map_err(|e| format!("invalid archive entry path: {e}"))?;
            let safe_rel = validate_archive_rel_path(&raw_path)?;
            if entry_type == EntryType::Regular && !force {
                let target = dest.join(&safe_rel);
                if target.exists() {
                    conflicts.push(safe_rel.to_string_lossy().to_string());
                }
            }
        }
    }

    if !conflicts.is_empty() {
        let preview = conflicts.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
        let suffix = if conflicts.len() > 5 {
            format!(" (and {} more)", conflicts.len() - 5)
        } else {
            String::new()
        };
        return Err(format!(
            "refusing to overwrite existing files under {}: {preview}{suffix}. Pass --force to overwrite.",
            dest.display()
        ));
    }

    // Pass 2: extract regular files safely under dest.
    fs::create_dir_all(&dest)
        .map_err(|e| format!("failed to create destination dir {}: {e}", dest.display()))?;
    let mut extracted_files = 0usize;
    let mut extracted_bytes = 0u64;
    {
        let file = File::open(&archive_path)
            .map_err(|e| format!("failed to open archive {}: {e}", archive_path.display()))?;
        let decoder = GzDecoder::new(BufReader::new(file));
        let mut archive = Archive::new(decoder);
        let entries = archive
            .entries()
            .map_err(|e| format!("failed to read archive entries: {e}"))?;
        for entry in entries {
            let mut entry = entry.map_err(|e| format!("corrupt archive entry: {e}"))?;
            let entry_type = entry.header().entry_type();
            let raw_path = entry
                .path()
                .map_err(|e| format!("invalid archive entry path: {e}"))?;
            let safe_rel = validate_archive_rel_path(&raw_path)?;
            let target = dest.join(&safe_rel);
            if entry_type == EntryType::Directory {
                fs::create_dir_all(&target).map_err(|e| {
                    format!("failed to create directory {}: {e}", target.display())
                })?;
                continue;
            }
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("failed to create parent directory {}: {e}", parent.display())
                })?;
            }
            let mut out = File::create(&target)
                .map_err(|e| format!("failed to create {}: {e}", target.display()))?;
            let bytes = io::copy(&mut entry, &mut out)
                .map_err(|e| format!("failed to extract {}: {e}", target.display()))?;
            extracted_files += 1;
            extracted_bytes = extracted_bytes.saturating_add(bytes);
        }
    }

    // Post-extract manifest verification.
    let manifest_path = dest.join(MANIFEST_ARCHIVE_PATH);
    let verify_status = if manifest_path.is_file() {
        let manifest_raw = fs::read(&manifest_path)
            .map_err(|e| format!("failed to read {}: {e}", manifest_path.display()))?;
        let manifest: PackManifest = serde_json::from_slice(&manifest_raw)
            .map_err(|e| format!("failed to parse {}: {e}", manifest_path.display()))?;
        verify_manifest_on_disk(&dest, &manifest)?;
        format!("verified {} files (SHA-256 OK)", manifest.files.len())
    } else {
        "no manifest present (skipped SHA-256 check)".to_string()
    };

    println!(
        "Unpacked {} files ({:.1} MiB) into {}",
        extracted_files,
        mib(extracted_bytes),
        dest.display()
    );
    println!("Status: {verify_status}");
    Ok(())
}

fn run_pack_inspect(args: &[String]) -> Result<(), String> {
    let archive_path = args
        .first()
        .map(PathBuf::from)
        .ok_or_else(|| "missing <ARCHIVE> path. Usage: neuroaxis-cli pack inspect <ARCHIVE>".to_string())?;
    let file = File::open(&archive_path)
        .map_err(|e| format!("failed to open archive {}: {e}", archive_path.display()))?;
    let decoder = GzDecoder::new(BufReader::new(file));
    let mut archive = Archive::new(decoder);
    let entries = archive
        .entries()
        .map_err(|e| format!("failed to read archive entries: {e}"))?;

    let mut actual_files: BTreeMap<String, (u64, String)> = BTreeMap::new();
    let mut manifest_bytes: Option<Vec<u8>> = None;
    let mut checkpoints_count = 0usize;
    let mut session_count = 0usize;
    let mut total_bytes = 0u64;

    for entry in entries {
        let mut entry = entry.map_err(|e| format!("corrupt archive entry: {e}"))?;
        if entry.header().entry_type() != EntryType::Regular {
            continue;
        }
        let raw_path = entry
            .path()
            .map_err(|e| format!("invalid archive entry path: {e}"))?;
        let safe_rel = validate_archive_rel_path(&raw_path)?;
        let path_str = normalize_rel_path(&safe_rel);
        if path_str == MANIFEST_ARCHIVE_PATH {
            let mut buf = Vec::new();
            entry
                .read_to_end(&mut buf)
                .map_err(|e| format!("failed to read manifest from archive: {e}"))?;
            manifest_bytes = Some(buf);
            continue;
        }
        let (bytes, sha256) = sha256_reader(&mut entry)?;
        if path_str.starts_with("data/checkpoints/") {
            checkpoints_count += 1;
        } else if path_str.starts_with("data/sessions/live/") {
            session_count += 1;
        }
        total_bytes = total_bytes.saturating_add(bytes);
        actual_files.insert(path_str, (bytes, sha256));
    }

    println!("Archive: {}", archive_path.display());
    println!(
        "Files: {} total ({} checkpoints, {} session), {:.1} MiB raw",
        actual_files.len(),
        checkpoints_count,
        session_count,
        mib(total_bytes)
    );

    if let Some(raw) = manifest_bytes {
        let manifest: PackManifest = serde_json::from_slice(&raw)
            .map_err(|e| format!("failed to parse embedded pack manifest: {e}"))?;
        for expected in &manifest.files {
            match actual_files.get(&expected.path) {
                None => {
                    return Err(format!(
                        "manifest file missing from archive: {}",
                        expected.path
                    ));
                }
                Some((bytes, sha)) if *bytes != expected.bytes || sha != &expected.sha256 => {
                    return Err(format!(
                        "checksum or size mismatch for {}: expected {} bytes / {}, got {} bytes / {}",
                        expected.path, expected.bytes, expected.sha256, bytes, sha
                    ));
                }
                Some(_) => {}
            }
        }
        println!(
            "Manifest: v{} OK ({} files verified)",
            manifest.format_version,
            manifest.files.len()
        );
    } else {
        println!("Manifest: not present");
    }
    Ok(())
}

fn collect_files(
    root: &Path,
    dir: &Path,
    archive_prefix: &str,
    out: &mut Vec<CollectedFile>,
    skipped: &mut Vec<String>,
) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("failed to read dir entry in {}: {e}", dir.display()))?;
        let path = entry.path();
        let file_name = entry.file_name().to_string_lossy().to_string();
        if should_skip_name(&file_name) {
            skipped.push(path.display().to_string());
            continue;
        }
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("failed to stat {}: {e}", path.display()))?;
        let ftype = meta.file_type();
        if ftype.is_symlink() {
            skipped.push(path.display().to_string());
            continue;
        }
        if ftype.is_dir() {
            collect_files(root, &path, archive_prefix, out, skipped)?;
        } else if ftype.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| format!("failed to relativize {}: {e}", path.display()))?;
            let rel_str = normalize_rel_path(rel);
            out.push(CollectedFile {
                source: path,
                archive_path: format!("{archive_prefix}/{rel_str}"),
            });
        } else {
            // Skip Unix domain sockets, FIFOs, device nodes, etc.
            skipped.push(path.display().to_string());
        }
    }
    Ok(())
}

fn should_skip_name(name: &str) -> bool {
    name == ".DS_Store" || name.ends_with(".sock") || name.ends_with(".lock") || name.ends_with(".tmp")
}

fn normalize_rel_path(path: &Path) -> String {
    path.components()
        .filter_map(|c| match c {
            Component::Normal(os) => Some(os.to_string_lossy().to_string()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn validate_archive_rel_path(path: &Path) -> Result<PathBuf, String> {
    let mut cleaned = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => cleaned.push(seg),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("unsafe path in archive: {}", path.display()));
            }
        }
    }
    let first = cleaned.components().next();
    match first {
        Some(Component::Normal(seg)) if seg == "data" => Ok(cleaned),
        _ => Err(format!(
            "refusing to unpack path outside data/: {}",
            path.display()
        )),
    }
}

fn write_tar_gz(
    dest_path: &Path,
    files: &[CollectedFile],
    manifest_bytes: &[u8],
    compression: Compression,
) -> Result<(), String> {
    let file = File::create(dest_path)
        .map_err(|e| format!("failed to create {}: {e}", dest_path.display()))?;
    let encoder = GzEncoder::new(BufWriter::new(file), compression);
    let mut tar = Builder::new(encoder);

    // Add manifest first so streaming readers can see it right away.
    let mut header = Header::new_gnu();
    header.set_size(manifest_bytes.len() as u64);
    header.set_mode(0o644);
    header.set_cksum();
    tar.append_data(&mut header, MANIFEST_ARCHIVE_PATH, manifest_bytes)
        .map_err(|e| format!("failed to append manifest to archive: {e}"))?;

    for entry in files {
        let mut src = File::open(&entry.source)
            .map_err(|e| format!("failed to open {}: {e}", entry.source.display()))?;
        tar.append_file(&entry.archive_path, &mut src)
            .map_err(|e| format!("failed to append {}: {e}", entry.archive_path))?;
    }

    let encoder = tar
        .into_inner()
        .map_err(|e| format!("failed to finish tar stream: {e}"))?;
    let mut buf_writer = encoder
        .finish()
        .map_err(|e| format!("failed to finish gzip stream: {e}"))?;
    buf_writer
        .flush()
        .map_err(|e| format!("failed to flush {}: {e}", dest_path.display()))?;
    Ok(())
}

fn verify_manifest_on_disk(dest: &Path, manifest: &PackManifest) -> Result<(), String> {
    for entry in &manifest.files {
        let safe_rel = validate_archive_rel_path(Path::new(&entry.path))?;
        let full_path = dest.join(safe_rel);
        if !full_path.is_file() {
            return Err(format!(
                "missing extracted file listed in manifest: {}",
                full_path.display()
            ));
        }
        let (bytes, sha256) = sha256_file(&full_path)?;
        if bytes != entry.bytes || sha256 != entry.sha256 {
            return Err(format!(
                "verification failed for {}: expected {} bytes / {}, got {} bytes / {}",
                entry.path, entry.bytes, entry.sha256, bytes, sha256
            ));
        }
    }
    Ok(())
}

fn temp_sibling_path(output: &Path) -> PathBuf {
    let mut tmp = output.as_os_str().to_os_string();
    tmp.push(".tmp");
    PathBuf::from(tmp)
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn sha256_file(path: &Path) -> Result<(u64, String), String> {
    let mut file = File::open(path)
        .map_err(|e| format!("failed to open {} for hashing: {e}", path.display()))?;
    sha256_reader(&mut file)
}

fn sha256_reader<R: Read>(reader: &mut R) -> Result<(u64, String), String> {
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("failed to read stream for hashing: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
    }
    Ok((total, hasher.finalize_hex()))
}

/// Minimal pure-Rust FIPS 180-4 SHA-256 implementation.
struct Sha256 {
    state: [u32; 8],
    bit_len: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Sha256 {
    const H0: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: Self::H0,
            bit_len: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.bit_len = self.bit_len.wrapping_add((data.len() as u64).wrapping_mul(8));
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.bit_len;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write;
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (slot, chunk) in w.iter_mut().zip(block.as_chunks::<4>().0.iter()) {
            *slot = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (&k, &wi) in Self::K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("neuroaxis-pack-{label}-{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        let mut h = Sha256::new();
        h.update(b"");
        assert_eq!(
            h.finalize_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            h.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let mut h = Sha256::new();
        h.update(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            h.finalize_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn pack_create_inspect_and_unpack_roundtrip() {
        let root = temp_dir("roundtrip");
        let ckpt = root.join("checkpoints");
        let sess = root.join("session");
        let dest = root.join("dest");
        fs::create_dir_all(&ckpt).unwrap();
        fs::create_dir_all(&sess).unwrap();

        fs::write(ckpt.join("grounding_512d.bpk"), b"weights-bytes").unwrap();
        fs::write(ckpt.join("tmp.tmp"), b"skip-me").unwrap();
        fs::write(sess.join("memory.cbor"), b"session-bytes").unwrap();
        fs::write(sess.join("neuroaxis.sock"), b"skip-socket").unwrap();

        let archive = root.join("test-pack.tar.gz");
        run_pack_create(&[
            "-o".to_string(),
            archive.to_string_lossy().to_string(),
            "--checkpoints".to_string(),
            ckpt.to_string_lossy().to_string(),
            "--session".to_string(),
            sess.to_string_lossy().to_string(),
            "--fast".to_string(),
        ])
        .unwrap();

        run_pack_inspect(&[archive.to_string_lossy().to_string()]).unwrap();

        run_pack_unpack(&[
            archive.to_string_lossy().to_string(),
            "--dest".to_string(),
            dest.to_string_lossy().to_string(),
        ])
        .unwrap();

        assert_eq!(
            fs::read(dest.join("data/checkpoints/grounding_512d.bpk")).unwrap(),
            b"weights-bytes"
        );
        assert_eq!(
            fs::read(dest.join("data/sessions/live/memory.cbor")).unwrap(),
            b"session-bytes"
        );
        assert!(!dest.join("data/checkpoints/tmp.tmp").exists());
        assert!(!dest.join("data/sessions/live/neuroaxis.sock").exists());
        assert!(dest.join(MANIFEST_ARCHIVE_PATH).is_file());

        // Without --force, unpack refuses to overwrite existing files.
        let err = run_pack_unpack(&[
            archive.to_string_lossy().to_string(),
            "--dest".to_string(),
            dest.to_string_lossy().to_string(),
        ])
        .unwrap_err();
        assert!(err.contains("--force"), "unexpected error: {err}");

        // With --force, unpack overwrites and re-verifies cleanly.
        run_pack_unpack(&[
            archive.to_string_lossy().to_string(),
            "--dest".to_string(),
            dest.to_string_lossy().to_string(),
            "--force".to_string(),
        ])
        .unwrap();

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pack_unpack_rejects_path_traversal() {
        let root = temp_dir("traversal");
        let dest = root.join("dest");
        fs::create_dir_all(&dest).unwrap();
        let archive = root.join("evil.tar.gz");

        let file = File::create(&archive).unwrap();
        let mut gz = GzEncoder::new(file, Compression::fast());
        let payload = b"escape";
        let mut header = Header::new_gnu();
        let raw_name = b"../escape.txt";
        header.as_mut_bytes()[..raw_name.len()].copy_from_slice(raw_name);
        header.set_size(payload.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        gz.write_all(header.as_bytes()).unwrap();
        gz.write_all(payload).unwrap();
        let pad = (512 - (payload.len() % 512)) % 512;
        gz.write_all(&vec![0u8; pad]).unwrap();
        gz.write_all(&[0u8; 1024]).unwrap();
        gz.finish().unwrap();

        let err = run_pack_unpack(&[
            archive.to_string_lossy().to_string(),
            "--dest".to_string(),
            dest.to_string_lossy().to_string(),
        ])
        .unwrap_err();
        assert!(err.contains("unsafe path"), "unexpected error: {err}");
        assert!(!root.join("escape.txt").exists());

        let _ = fs::remove_dir_all(&root);
    }
}
