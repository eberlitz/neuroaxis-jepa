//! Resumable streaming dataset ingestors for `neuroaxis`'s Milestone 19 multimodal
//! internet curriculum across Text (SimpleWiki EN, PtWiki PT, TinyStories, Markdown tech docs),
//! Vision + Captions (COCO val2017), and Audio + Labels (ESC-50).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use neuroaxis_core::{LanguageTag, ModalityId};
use serde::{Deserialize, Serialize};

use crate::IngestError;

const DEFAULT_STUDY_PARAGRAPH_MAX_CHARS: usize = 280;
const MIN_STUDY_TEXT_CHARS: usize = 24;

/// Persistent curriculum stream specification stored inside daemon study queues.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CurriculumSourceKind {
    SimpleWikiJsonl { path: PathBuf, lang: LanguageTag },
    TinyStoriesText { path: PathBuf, lang: LanguageTag },
    TechMarkdownDocs { path: PathBuf, lang: LanguageTag },
    CocoCaptions {
        images_dir: PathBuf,
        captions_json: PathBuf,
        lang: LanguageTag,
    },
    /// Training-only Flickr30k (`split == "train"`) natural images + captions (`M65b`).
    Flickr30kCaptions {
        images_dir: PathBuf,
        captions_csv: PathBuf,
        lang: LanguageTag,
    },
    Esc50Audio {
        wav_dir: PathBuf,
        meta_csv: PathBuf,
        lang: LanguageTag,
    },
    AudioFolder {
        wav_dir: PathBuf,
        lang: LanguageTag,
    },
}

/// Top-level curriculum source descriptor produced by [`discover_curriculum_sources`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CurriculumSourceSpec {
    pub source_id: String,
    pub modality: ModalityId,
    pub kind: CurriculumSourceKind,
    pub max_items: Option<usize>,
}

/// Single normalized stimulus yielded by a resumable curriculum chunk reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CurriculumItem {
    TextParagraph {
        lang: LanguageTag,
        title: Option<String>,
        text: String,
    },
    CaptionedImage {
        image_path: PathBuf,
        caption: String,
        lang: LanguageTag,
    },
    LabeledAudio {
        wav_path: PathBuf,
        label: String,
        category: String,
        fold: u8,
        lang: LanguageTag,
    },
}

/// Resumable chunk result returned by all streaming curriculum readers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CurriculumChunk {
    pub items: Vec<CurriculumItem>,
    pub next_byte_offset: u64,
    pub next_record_index: u64,
    pub exhausted: bool,
}

#[derive(Deserialize)]
struct WikiJsonlRecord {
    title: Option<String>,
    text: Option<String>,
}

#[derive(Deserialize)]
struct CocoCaptionsMetaFile {
    images: Vec<CocoImageEntry>,
    annotations: Vec<CocoCaptionEntry>,
}

#[derive(Deserialize)]
struct CocoImageEntry {
    id: u64,
    file_name: String,
}

#[derive(Deserialize)]
struct CocoCaptionEntry {
    image_id: u64,
    caption: String,
}

/// Strips leftover wiki brackets, HTML entities, and redundant whitespace.
pub fn clean_wiki_text(raw: &str) -> String {
    let mut s = raw
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&#39;", "'")
        .replace("&apos;", "'");

    // Resolve [[target|label]] -> label and [[target]] -> target when balanced.
    let mut resolved = String::with_capacity(s.len());
    let mut rest = s.as_str();
    while let Some(open) = rest.find("[[") {
        resolved.push_str(&rest[..open]);
        let after_open = &rest[open + 2..];
        if let Some(close) = after_open.find("]]") {
            let inner = &after_open[..close];
            let chosen = inner.rsplit_once('|').map(|(_, rhs)| rhs).unwrap_or(inner);
            resolved.push_str(chosen);
            rest = &after_open[close + 2..];
        } else {
            rest = after_open;
            break;
        }
    }
    resolved.push_str(rest);
    s = resolved.replace("[[", "").replace("]]", "");

    let mut out = String::with_capacity(s.len());
    for word in s.split_whitespace() {
        let trimmed = word.trim_matches(|c| c == '[' || c == ']');
        if trimmed.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(trimmed);
    }
    out
}

fn trim_to_sentences(text: &str, max_sentences: usize, max_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut last_sentence_end = None;
    let mut sentence_count = 0usize;
    let mut char_count = 0usize;

    for (idx, &ch) in chars.iter().enumerate() {
        char_count += 1;
        if char_count > max_chars && last_sentence_end.is_some() {
            break;
        }
        let next_is_space = chars.get(idx + 1).is_none_or(|c| c.is_whitespace());
        if (ch == '.' || ch == '!' || ch == '?') && next_is_space {
            // Avoid breaking inside short single-letter abbreviations (e.g. "U.S.").
            let prev_ok = idx >= 2
                && chars
                    .get(idx.saturating_sub(1))
                    .is_some_and(|p| p.is_alphanumeric());
            if prev_ok {
                last_sentence_end = Some(idx + 1);
                sentence_count += 1;
                if sentence_count >= max_sentences {
                    break;
                }
            }
        }
        if char_count >= max_chars {
            break;
        }
    }

    if let Some(end_idx) = last_sentence_end {
        return chars[..end_idx].iter().collect::<String>().trim().to_string();
    }
    if chars.len() <= max_chars {
        return text.trim().to_string();
    }
    let truncated: String = chars[..max_chars].iter().collect();
    truncated
        .rsplit_once(' ')
        .map(|(head, _)| head.trim())
        .unwrap_or(truncated.trim())
        .to_string()
}

/// Extracts 1–3 clean study sentences (`<= max_chars`) optionally anchored with `title`.
pub fn extract_lead_study_paragraph(
    title: Option<&str>,
    raw: &str,
    max_chars: usize,
) -> Option<String> {
    let max_c = max_chars.max(64);
    let cleaned = clean_wiki_text(raw);
    if cleaned.len() < MIN_STUDY_TEXT_CHARS {
        return None;
    }
    let mut body = trim_to_sentences(&cleaned, 3, max_c);
    if body.len() < MIN_STUDY_TEXT_CHARS {
        return None;
    }

    if let Some(t) = title.map(str::trim).filter(|s| !s.is_empty()) {
        let lower_body = body.to_ascii_lowercase();
        let lower_title = t.to_ascii_lowercase();
        let starts_lower = body.chars().next().is_some_and(|c| c.is_lowercase());
        if !lower_body.contains(&lower_title) && body.len() + t.len() + 2 <= max_c {
            body = if starts_lower {
                format!("{t} {body}")
            } else {
                format!("{t}. {body}")
            };
        } else if starts_lower && body.len() + t.len() < max_c && !lower_body.starts_with(&lower_title) {
            body = format!("{t} {body}");
        }
    }
    Some(body)
}

fn strip_markdown_inline(line: &str) -> String {
    // Strip heading prefixes (#, ##, ...) and list bullets (-, *, 1.)
    let trimmed = line.trim();
    let without_heading = trimmed.trim_start_matches('#').trim_start();
    let without_bullet = without_heading
        .strip_prefix("- ")
        .or_else(|| without_heading.strip_prefix("* "))
        .or_else(|| without_heading.strip_prefix("> "))
        .unwrap_or(without_heading);

    // Replace markdown links [label](url) -> label and remove inline backticks.
    let mut out = String::with_capacity(without_bullet.len());
    let mut rest = without_bullet;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        if let Some(close_bracket) = after_open.find("](") {
            let label = &after_open[..close_bracket];
            let after_paren = &after_open[close_bracket + 2..];
            if let Some(close_paren) = after_paren.find(')') {
                out.push_str(label);
                rest = &after_paren[close_paren + 1..];
                continue;
            }
        }
        out.push('[');
        rest = after_open;
    }
    out.push_str(rest);
    out.replace('`', "").replace("**", "")
}

/// Cleans Markdown technical docs into concise study paragraphs (`28..=max_chars`), skipping
/// fenced code blocks and pipe tables while keeping architectural prose and identifier names.
pub fn clean_markdown_paragraphs(raw: &str, max_chars: usize) -> Vec<String> {
    let max_c = max_chars.max(80);
    let mut paragraphs = Vec::new();
    let mut current = String::new();
    let mut in_fence = false;

    let flush = |cur: &mut String, out: &mut Vec<String>| {
        let trimmed = cur.trim();
        if trimmed.len() >= 28 {
            let clean = trim_to_sentences(trimmed, 3, max_c);
            if clean.len() >= 28 {
                out.push(clean);
            }
        }
        cur.clear();
    };

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            flush(&mut current, &mut paragraphs);
            continue;
        }
        if in_fence {
            continue;
        }
        if trimmed.is_empty() || trimmed == "---" || trimmed.starts_with('|') {
            flush(&mut current, &mut paragraphs);
            continue;
        }
        if trimmed.starts_with('#') {
            flush(&mut current, &mut paragraphs);
            continue;
        }
        let cleaned_line = strip_markdown_inline(trimmed);
        let collapsed: String = cleaned_line.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            continue;
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(&collapsed);
        if current.len() >= max_c {
            flush(&mut current, &mut paragraphs);
        }
    }
    flush(&mut current, &mut paragraphs);
    paragraphs
}

/// Reads a resumable chunk of articles from a Wiki JSONL file (`{"title", "text"}`) sought by `byte_offset`.
pub fn read_wiki_jsonl_chunk(
    path: &Path,
    lang: &LanguageTag,
    start_byte_offset: u64,
    start_record_index: u64,
    max_items: usize,
) -> Result<CurriculumChunk, IngestError> {
    let file = File::open(path).map_err(|source| IngestError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let total_len = file
        .metadata()
        .map_err(|source| IngestError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();
    if start_byte_offset >= total_len || max_items == 0 {
        return Ok(CurriculumChunk {
            items: Vec::new(),
            next_byte_offset: start_byte_offset.min(total_len),
            next_record_index: start_record_index,
            exhausted: start_byte_offset >= total_len,
        });
    }

    let mut reader = BufReader::new(file);
    reader
        .seek(SeekFrom::Start(start_byte_offset))
        .map_err(|source| IngestError::Io {
            path: path.to_path_buf(),
            source,
        })?;

    let mut byte_offset = start_byte_offset;
    let mut record_index = start_record_index;
    let mut items = Vec::with_capacity(max_items);
    let mut line = String::new();
    let mut exhausted = false;

    while items.len() < max_items {
        line.clear();
        let read_n = reader
            .read_line(&mut line)
            .map_err(|source| IngestError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        if read_n == 0 {
            exhausted = true;
            break;
        }
        byte_offset = byte_offset.saturating_add(read_n as u64);
        record_index = record_index.saturating_add(1);

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(rec) = serde_json::from_str::<WikiJsonlRecord>(trimmed) else {
            continue;
        };
        let Some(raw_text) = rec.text.as_deref() else {
            continue;
        };
        if let Some(study) = extract_lead_study_paragraph(
            rec.title.as_deref(),
            raw_text,
            DEFAULT_STUDY_PARAGRAPH_MAX_CHARS,
        ) {
            items.push(CurriculumItem::TextParagraph {
                lang: lang.clone(),
                title: rec.title,
                text: study,
            });
        }
    }

    if !exhausted && byte_offset >= total_len {
        exhausted = true;
    }

    Ok(CurriculumChunk {
        items,
        next_byte_offset: byte_offset,
        next_record_index: record_index,
        exhausted,
    })
}

/// Reads a resumable chunk of TinyStories separated by `<|endoftext|>` markers, skipping
/// truncated leading fragments (such as initial mid-sentence validation slices).
pub fn read_tinystories_chunk(
    path: &Path,
    lang: &LanguageTag,
    start_byte_offset: u64,
    start_record_index: u64,
    max_items: usize,
) -> Result<CurriculumChunk, IngestError> {
    let file = File::open(path).map_err(|source| IngestError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let total_len = file
        .metadata()
        .map_err(|source| IngestError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();
    if start_byte_offset >= total_len || max_items == 0 {
        return Ok(CurriculumChunk {
            items: Vec::new(),
            next_byte_offset: start_byte_offset.min(total_len),
            next_record_index: start_record_index,
            exhausted: start_byte_offset >= total_len,
        });
    }

    let mut reader = BufReader::new(file);
    reader
        .seek(SeekFrom::Start(start_byte_offset))
        .map_err(|source| IngestError::Io {
            path: path.to_path_buf(),
            source,
        })?;

    let mut byte_offset = start_byte_offset;
    let mut record_index = start_record_index;
    let mut items = Vec::with_capacity(max_items);
    let mut story_buf = String::new();
    let mut line = String::new();
    let mut exhausted = false;

    while items.len() < max_items {
        line.clear();
        let read_n = reader
            .read_line(&mut line)
            .map_err(|source| IngestError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        if read_n == 0 {
            exhausted = true;
            if let Some(clean) = extract_clean_story(&story_buf) {
                record_index = record_index.saturating_add(1);
                items.push(CurriculumItem::TextParagraph {
                    lang: lang.clone(),
                    title: None,
                    text: clean,
                });
            }
            story_buf.clear();
            break;
        }
        byte_offset = byte_offset.saturating_add(read_n as u64);
        let trimmed = line.trim();
        if trimmed == "<|endoftext|>" {
            record_index = record_index.saturating_add(1);
            if let Some(clean) = extract_clean_story(&story_buf) {
                items.push(CurriculumItem::TextParagraph {
                    lang: lang.clone(),
                    title: None,
                    text: clean,
                });
            }
            story_buf.clear();
        } else if !trimmed.is_empty() {
            if !story_buf.is_empty() {
                story_buf.push(' ');
            }
            story_buf.push_str(trimmed);
        }
    }

    if !exhausted && byte_offset >= total_len {
        exhausted = true;
    }

    Ok(CurriculumChunk {
        items,
        next_byte_offset: byte_offset,
        next_record_index: record_index,
        exhausted,
    })
}

fn extract_clean_story(raw_story: &str) -> Option<String> {
    let trimmed = raw_story.trim();
    if trimmed.len() < MIN_STUDY_TEXT_CHARS {
        return None;
    }
    // Skip truncated mid-word/mid-sentence fragments at offset 0 of validation splits.
    let first = trimmed.chars().next()?;
    if first.is_lowercase() {
        return None;
    }
    extract_lead_study_paragraph(None, trimmed, DEFAULT_STUDY_PARAGRAPH_MAX_CHARS)
}

fn collect_markdown_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), IngestError> {
    if path.is_file() {
        if path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("md") || e.eq_ignore_ascii_case("txt"))
        {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    if !path.is_dir() {
        return Err(IngestError::Parse {
            context: path.display().to_string(),
            message: "tech docs path is neither file nor directory".to_string(),
        });
    }
    let entries = fs::read_dir(path).map_err(|source| IngestError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut children = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| IngestError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        children.push(entry.path());
    }
    children.sort();
    for child in children {
        let name = child.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if child.is_dir() {
            if matches!(name, "target" | ".git" | "node_modules" | "cache" | "sessions") {
                continue;
            }
            collect_markdown_files(&child, out)?;
        } else {
            collect_markdown_files(&child, out)?;
        }
    }
    Ok(())
}

/// Reads clean paragraphs from a Markdown/text file or directory deterministically by `record_index`.
pub fn read_tech_docs_chunk(
    path: &Path,
    lang: &LanguageTag,
    start_record_index: u64,
    max_items: usize,
) -> Result<CurriculumChunk, IngestError> {
    let mut files = Vec::new();
    collect_markdown_files(path, &mut files)?;
    files.sort();

    let mut all_paragraphs: Vec<(String, String)> = Vec::new();
    for file_path in files {
        let content = fs::read_to_string(&file_path).map_err(|source| IngestError::Io {
            path: file_path.clone(),
            source,
        })?;
        let title = file_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("doc")
            .to_string();
        for p in clean_markdown_paragraphs(&content, DEFAULT_STUDY_PARAGRAPH_MAX_CHARS) {
            all_paragraphs.push((title.clone(), p));
        }
    }

    let start = (start_record_index as usize).min(all_paragraphs.len());
    let end = start.saturating_add(max_items).min(all_paragraphs.len());
    let items = all_paragraphs[start..end]
        .iter()
        .map(|(title, text)| CurriculumItem::TextParagraph {
            lang: lang.clone(),
            title: Some(title.clone()),
            text: text.clone(),
        })
        .collect();

    Ok(CurriculumChunk {
        items,
        next_byte_offset: 0,
        next_record_index: end as u64,
        exhausted: end >= all_paragraphs.len(),
    })
}

#[derive(Debug, Clone)]
struct IndexedCocoItem {
    image_path: PathBuf,
    caption: String,
}

/// Held-out ESC-50 evaluation fold excluded from online curriculum ingestion so online
/// learning never contaminates Suite F (`AudioEncoder512` Fold-5 evaluation).
pub const ESC50_EVAL_FOLD: u8 = 5;

/// Returns `true` for the deterministic 20% held-out `coco2017/val2017` test indices
/// (`sorted_valid_idx % 5 == 0`, matching `CocoValDataset::load` 1-to-1) so online curriculum
/// ingestion never touches held-out Suite F / `SugarCrepe` evaluation images.
pub const fn is_coco_val_test_index(sorted_valid_idx: usize) -> bool {
    sorted_valid_idx.is_multiple_of(5)
}

/// Deterministic searchable index over COCO captioned images for resumable streaming
/// (strictly restricted to the 80% training split, excluding `is_coco_val_test_index`).
#[derive(Debug, Clone)]
pub struct CocoCurriculumIndex {
    entries: Vec<IndexedCocoItem>,
}

impl CocoCurriculumIndex {
    pub fn load(images_dir: &Path, captions_json: &Path) -> Result<Self, IngestError> {
        let raw = fs::read_to_string(captions_json).map_err(|source| IngestError::Io {
            path: captions_json.to_path_buf(),
            source,
        })?;
        let mut parsed: CocoCaptionsMetaFile =
            serde_json::from_str(&raw).map_err(|e| IngestError::Parse {
                context: captions_json.display().to_string(),
                message: e.to_string(),
            })?;
        parsed.images.sort_by_key(|m| m.id);

        let mut caps_by_id: HashMap<u64, Vec<String>> = HashMap::new();
        for ann in parsed.annotations {
            let trimmed = ann.caption.trim();
            if !trimmed.is_empty() {
                caps_by_id
                    .entry(ann.image_id)
                    .or_default()
                    .push(trimmed.to_string());
            }
        }

        let mut entries = Vec::with_capacity(parsed.images.len());
        let mut valid_idx = 0usize;
        for img in parsed.images {
            let Some(caps) = caps_by_id.remove(&img.id) else {
                continue;
            };
            let best_caption = caps
                .iter()
                .find(|c| (25..=120).contains(&c.len()))
                .or_else(|| caps.first())
                .cloned();
            let Some(caption) = best_caption else {
                continue;
            };
            let image_path = images_dir.join(&img.file_name);
            if !image_path.is_file() {
                continue;
            }
            let cur_idx = valid_idx;
            valid_idx += 1;
            if is_coco_val_test_index(cur_idx) {
                continue;
            }
            entries.push(IndexedCocoItem {
                image_path,
                caption,
            });
        }

        Ok(Self { entries })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn slice(
        &self,
        start_record_index: u64,
        max_items: usize,
        lang: &LanguageTag,
    ) -> CurriculumChunk {
        let start = (start_record_index as usize).min(self.entries.len());
        let end = start.saturating_add(max_items).min(self.entries.len());
        let items = self.entries[start..end]
            .iter()
            .map(|e| CurriculumItem::CaptionedImage {
                image_path: e.image_path.clone(),
                caption: e.caption.clone(),
                lang: lang.clone(),
            })
            .collect();
        CurriculumChunk {
            items,
            next_byte_offset: 0,
            next_record_index: end as u64,
            exhausted: end >= self.entries.len(),
        }
    }
}

/// Deterministic searchable index over Flickr30k `split == "train"` captioned images
/// (strictly zero held-out Flickr val/test or COCO images, `M65b`).
#[derive(Debug, Clone)]
pub struct Flickr30kCurriculumIndex {
    entries: Vec<IndexedCocoItem>,
}

fn parse_flickr_csv_train_row(line: &str) -> Option<(String, String)> {
    let mut fields: Vec<String> = Vec::with_capacity(5);
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.trim_end_matches(['\r', '\n']).chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"' {
            in_quotes = true;
        } else if ch == ',' {
            fields.push(std::mem::take(&mut cur));
        } else {
            cur.push(ch);
        }
    }
    fields.push(cur);
    if fields.len() < 4 {
        return None;
    }
    let split = fields[2].trim();
    if !split.eq_ignore_ascii_case("train") {
        return None;
    }
    let filename = fields[3].trim().to_string();
    if filename.is_empty() || filename.starts_with("._") {
        return None;
    }
    let captions: Vec<String> = serde_json::from_str::<Vec<String>>(fields[0].trim()).ok()?;
    let caption = captions
        .iter()
        .map(|s| s.trim())
        .find(|s| (20..=140).contains(&s.len()))
        .or_else(|| captions.first().map(|s| s.trim()))?
        .to_string();
    (!caption.is_empty()).then_some((filename, caption))
}

impl Flickr30kCurriculumIndex {
    pub fn load(images_dir: &Path, captions_csv: &Path) -> Result<Self, IngestError> {
        let file = File::open(captions_csv).map_err(|source| IngestError::Io {
            path: captions_csv.to_path_buf(),
            source,
        })?;
        let reader = BufReader::new(file);
        let mut entries = Vec::new();
        for (line_idx, line) in reader.lines().enumerate() {
            if line_idx == 0 {
                continue;
            }
            let Ok(raw) = line else {
                continue;
            };
            let Some((fname, caption)) = parse_flickr_csv_train_row(&raw) else {
                continue;
            };
            let image_path = images_dir.join(&fname);
            if !image_path.is_file() {
                continue;
            }
            entries.push(IndexedCocoItem {
                image_path,
                caption,
            });
        }
        entries.sort_by(|a, b| a.image_path.cmp(&b.image_path));
        Ok(Self { entries })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn slice(
        &self,
        start_record_index: u64,
        max_items: usize,
        lang: &LanguageTag,
    ) -> CurriculumChunk {
        let start = (start_record_index as usize).min(self.entries.len());
        let end = start.saturating_add(max_items).min(self.entries.len());
        let items = self.entries[start..end]
            .iter()
            .map(|e| CurriculumItem::CaptionedImage {
                image_path: e.image_path.clone(),
                caption: e.caption.clone(),
                lang: lang.clone(),
            })
            .collect();
        CurriculumChunk {
            items,
            next_byte_offset: 0,
            next_record_index: end as u64,
            exhausted: end >= self.entries.len(),
        }
    }
}

#[derive(Debug, Clone)]
struct IndexedEsc50Item {
    wav_path: PathBuf,
    label: String,
    category: String,
    fold: u8,
}

/// Deterministic index over ESC-50 WAV clips + CSV metadata for resumable streaming.
#[derive(Debug, Clone)]
pub struct Esc50CurriculumIndex {
    entries: Vec<IndexedEsc50Item>,
}

impl Esc50CurriculumIndex {
    pub fn load(wav_dir: &Path, meta_csv: &Path) -> Result<Self, IngestError> {
        let raw = fs::read_to_string(meta_csv).map_err(|source| IngestError::Io {
            path: meta_csv.to_path_buf(),
            source,
        })?;
        let mut entries = Vec::new();
        for (line_idx, line) in raw.lines().enumerate() {
            if line_idx == 0 || line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split(',').collect();
            if cols.len() < 4 {
                continue;
            }
            let filename = cols[0].trim();
            let fold = cols[1]
                .trim()
                .parse::<u8>()
                .map_err(|e| IngestError::Parse {
                    context: format!("{}:{}", meta_csv.display(), line_idx + 1),
                    message: format!("invalid fold: {e}"),
                })?;
            let category_raw = cols[3].trim();
            if filename.is_empty() || category_raw.is_empty() {
                continue;
            }
            let wav_path = wav_dir.join(filename);
            if !wav_path.is_file() {
                continue;
            }
            if fold == ESC50_EVAL_FOLD {
                continue;
            }
            let label = category_raw.replace('_', " ");
            entries.push(IndexedEsc50Item {
                wav_path,
                label,
                category: category_raw.to_string(),
                fold,
            });
        }
        Ok(Self { entries })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn slice(
        &self,
        start_record_index: u64,
        max_items: usize,
        lang: &LanguageTag,
    ) -> CurriculumChunk {
        let start = (start_record_index as usize).min(self.entries.len());
        let end = start.saturating_add(max_items).min(self.entries.len());
        let items = self.entries[start..end]
            .iter()
            .map(|e| CurriculumItem::LabeledAudio {
                wav_path: e.wav_path.clone(),
                label: e.label.clone(),
                category: e.category.clone(),
                fold: e.fold,
                lang: lang.clone(),
            })
            .collect();
        CurriculumChunk {
            items,
            next_byte_offset: 0,
            next_record_index: end as u64,
            exhausted: end >= self.entries.len(),
        }
    }
}

#[derive(Debug, Clone)]
struct IndexedAudioFolderItem {
    wav_path: PathBuf,
    label: String,
    category: String,
}

fn collect_wav_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), IngestError> {
    if path.is_file() {
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
        {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    if !path.is_dir() {
        return Err(IngestError::Parse {
            context: path.display().to_string(),
            message: "audio folder path is neither file nor directory".to_string(),
        });
    }
    let entries = fs::read_dir(path).map_err(|source| IngestError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut children = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| IngestError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        children.push(entry.path());
    }
    children.sort();
    for child in children {
        let name = child.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if child.is_dir() {
            if matches!(name, "target" | ".git" | "node_modules") || name.starts_with('.') {
                continue;
            }
            collect_wav_files(&child, out)?;
        } else {
            collect_wav_files(&child, out)?;
        }
    }
    Ok(())
}

/// Deterministic index over a folder of `.wav` files (with optional sibling `.txt` transcripts
/// or filename-stem labels) for resumable audio curriculum streaming.
#[derive(Debug, Clone)]
pub struct AudioFolderCurriculumIndex {
    entries: Vec<IndexedAudioFolderItem>,
}

impl AudioFolderCurriculumIndex {
    pub fn load(wav_dir: &Path) -> Result<Self, IngestError> {
        let mut files = Vec::new();
        collect_wav_files(wav_dir, &mut files)?;
        files.sort();
        let mut entries = Vec::with_capacity(files.len());
        for wav_path in files {
            let stem = wav_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("audio")
                .to_string();
            let txt_path = wav_path.with_extension("txt");
            let label = fs::read_to_string(&txt_path)
                .ok()
                .and_then(|raw| {
                    raw.lines()
                        .map(str::trim)
                        .find(|l| !l.is_empty())
                        .map(ToString::to_string)
                })
                .unwrap_or_else(|| stem.replace(['_', '-'], " ").trim().to_string());
            entries.push(IndexedAudioFolderItem {
                wav_path,
                label,
                category: stem,
            });
        }
        Ok(Self { entries })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn slice(
        &self,
        start_record_index: u64,
        max_items: usize,
        lang: &LanguageTag,
    ) -> CurriculumChunk {
        let start = (start_record_index as usize).min(self.entries.len());
        let end = start.saturating_add(max_items).min(self.entries.len());
        let items = self.entries[start..end]
            .iter()
            .map(|e| CurriculumItem::LabeledAudio {
                wav_path: e.wav_path.clone(),
                label: e.label.clone(),
                category: e.category.clone(),
                fold: 0,
                lang: lang.clone(),
            })
            .collect();
        CurriculumChunk {
            items,
            next_byte_offset: 0,
            next_record_index: end as u64,
            exhausted: end >= self.entries.len(),
        }
    }
}

/// Discovers available multimodal training datasets under `datasets_dir` (and optional
/// `tech_docs_dir`), strictly excluding held-out `coco2017`, `ESC-50` Fold 5, and `*_eval.jsonl`,
/// and dynamically discovering all `*_<lang>.jsonl` training shards (`M65b`).
pub fn discover_curriculum_sources(
    datasets_dir: &Path,
    tech_docs_dir: Option<&Path>,
    max_per_source: Option<usize>,
) -> Vec<CurriculumSourceSpec> {
    let mut specs = Vec::new();
    let en = LanguageTag::en();

    // Auto-discover all training-only `*_<lang>.jsonl` shards under `<train>/text/`.
    let text_dir = datasets_dir.join("text");
    let mut text_shards: Vec<(LanguageTag, String, PathBuf)> = Vec::new();
    if let Ok(entries) = fs::read_dir(&text_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.ends_with(".jsonl") || name.ends_with("_eval.jsonl") {
                continue;
            }
            let stem = name.trim_end_matches(".jsonl");
            let lang_code = stem.rsplit('_').next().unwrap_or("").trim();
            if (2..=8).contains(&lang_code.len())
                && lang_code.chars().all(|c| c.is_ascii_alphabetic())
            {
                text_shards.push((
                    LanguageTag::new(lang_code.to_lowercase()),
                    stem.to_string(),
                    path,
                ));
            }
        }
    }
    text_shards.sort_by(|a, b| {
        let a_en = a.0.as_str() == "en";
        let b_en = b.0.as_str() == "en";
        b_en.cmp(&a_en)
            .then_with(|| a.0.as_str().cmp(b.0.as_str()))
            .then_with(|| a.1.cmp(&b.1))
    });

    // Interleave primary EN wiki (if present) -> Flickr30k Train Vision -> additional langs -> Audio -> Stories -> Docs.
    let mut pushed_flickr = false;
    let push_flickr = |specs: &mut Vec<CurriculumSourceSpec>, datasets_dir: &Path, en: &LanguageTag| {
        let f_imgs = datasets_dir.join("flickr30k").join("images");
        let f_csv = datasets_dir
            .join("flickr30k")
            .join("flickr_annotations_30k.csv");
        if f_imgs.is_dir() && f_csv.is_file() {
            specs.push(CurriculumSourceSpec {
                source_id: "curriculum:flickr30k_train".to_string(),
                modality: ModalityId::vision(),
                kind: CurriculumSourceKind::Flickr30kCaptions {
                    images_dir: f_imgs,
                    captions_csv: f_csv,
                    lang: en.clone(),
                },
                max_items: max_per_source,
            });
        }
    };

    for (lang, stem, path) in text_shards {
        let is_en = lang.as_str() == "en";
        specs.push(CurriculumSourceSpec {
            source_id: format!("curriculum:{stem}"),
            modality: ModalityId::text(),
            kind: CurriculumSourceKind::SimpleWikiJsonl { path, lang },
            max_items: max_per_source,
        });
        if is_en && !pushed_flickr {
            push_flickr(&mut specs, datasets_dir, &en);
            pushed_flickr = true;
        }
    }
    if !pushed_flickr {
        push_flickr(&mut specs, datasets_dir, &en);
    }

    let esc_wav = datasets_dir.join("esc50").join("audio");
    let esc_csv = datasets_dir.join("esc50").join("meta").join("esc50.csv");
    if esc_wav.is_dir() && esc_csv.is_file() {
        specs.push(CurriculumSourceSpec {
            source_id: "curriculum:esc50_audio".to_string(),
            modality: ModalityId::audio(),
            kind: CurriculumSourceKind::Esc50Audio {
                wav_dir: esc_wav,
                meta_csv: esc_csv,
                lang: en.clone(),
            },
            max_items: max_per_source,
        });
    }

    let tinystories = datasets_dir.join("text").join("tinystories_valid.txt");
    if tinystories.is_file() {
        specs.push(CurriculumSourceSpec {
            source_id: "curriculum:tinystories_en".to_string(),
            modality: ModalityId::text(),
            kind: CurriculumSourceKind::TinyStoriesText {
                path: tinystories,
                lang: en.clone(),
            },
            max_items: max_per_source,
        });
    }

    if let Some(docs_path) = tech_docs_dir {
        if docs_path.exists() {
            specs.push(CurriculumSourceSpec {
                source_id: "curriculum:tech_docs".to_string(),
                modality: ModalityId::text(),
                kind: CurriculumSourceKind::TechMarkdownDocs {
                    path: docs_path.to_path_buf(),
                    lang: en,
                },
                max_items: max_per_source,
            });
        }
    }

    specs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_test_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "neuroaxis_ingest_curriculum_{name}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir temp");
        dir
    }

    #[test]
    fn wiki_jsonl_cleans_markup_and_resumes_by_byte_offset_with_zero_duplicates() {
        let dir = temp_test_dir("wiki");
        let path = dir.join("wiki.jsonl");
        let lines = concat!(
            "{\"title\": \"Solar wind\", \"text\": \"Solar wind is a stream of [[charged particle|particles]] released from the &nbsp;[[Sun]]. It travels across space.\"}\n",
            "{\"title\": \"Art\", \"text\": \"is a work of art.]] Art is a creative activity. It produces [[painting]]s.\"}\n",
            "{\"title\": \"River\", \"text\": \"A river is a natural flowing watercourse toward an ocean or lake.\"}\n"
        );
        fs::write(&path, lines).expect("write jsonl");

        let en = LanguageTag::en();
        let c1 = read_wiki_jsonl_chunk(&path, &en, 0, 0, 2).expect("chunk 1");
        assert_eq!(c1.items.len(), 2);
        assert!(!c1.exhausted);
        match &c1.items[0] {
            CurriculumItem::TextParagraph { text, .. } => {
                assert!(!text.contains("[["));
                assert!(!text.contains("]]"));
                assert!(!text.contains("&nbsp;"));
                assert!(text.contains("particles"));
                assert!(text.contains("Sun"));
            }
            other => panic!("unexpected item {other:?}"),
        }
        match &c1.items[1] {
            CurriculumItem::TextParagraph { text, .. } => {
                assert!(text.starts_with("Art is a work of art."));
                assert!(!text.contains("]]"));
            }
            other => panic!("unexpected item {other:?}"),
        }

        let c2 =
            read_wiki_jsonl_chunk(&path, &en, c1.next_byte_offset, c1.next_record_index, 4)
                .expect("chunk 2");
        assert_eq!(c2.items.len(), 1);
        assert!(c2.exhausted);
        match &c2.items[0] {
            CurriculumItem::TextParagraph { title, text, .. } => {
                assert_eq!(title.as_deref(), Some("River"));
                assert!(text.contains("natural flowing watercourse"));
            }
            other => panic!("unexpected item {other:?}"),
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tinystories_skips_truncated_lead_fragment_and_resumes_cleanly() {
        let dir = temp_test_dir("stories");
        let path = dir.join("stories.txt");
        let content = concat!(
            "truncated leading fragment without capital.\n",
            "<|endoftext|>\n",
            "Once upon a time, Mia found a lantern near the harbor. It glowed warmly in the mist.\n",
            "<|endoftext|>\n",
            "Leo climbed the oak tree to watch the clouds drift past the valley.\n",
            "<|endoftext|>\n"
        );
        fs::write(&path, content).expect("write stories");

        let en = LanguageTag::en();
        let c1 = read_tinystories_chunk(&path, &en, 0, 0, 1).expect("chunk 1");
        assert_eq!(c1.items.len(), 1);
        assert!(!c1.exhausted);
        match &c1.items[0] {
            CurriculumItem::TextParagraph { text, .. } => {
                assert!(text.starts_with("Once upon a time"));
            }
            other => panic!("unexpected item {other:?}"),
        }

        let c2 =
            read_tinystories_chunk(&path, &en, c1.next_byte_offset, c1.next_record_index, 4)
                .expect("chunk 2");
        assert_eq!(c2.items.len(), 1);
        assert!(c2.exhausted);
        match &c2.items[0] {
            CurriculumItem::TextParagraph { text, .. } => {
                assert!(text.starts_with("Leo climbed"));
            }
            other => panic!("unexpected item {other:?}"),
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn markdown_tech_docs_clean_fences_links_and_paginate() {
        let dir = temp_test_dir("techdocs");
        let md_path = dir.join("arch.md");
        let md = concat!(
            "# Memory Engine\n\n",
            "The [`CognitiveEngine`](crates/neuroaxis-workspace/src/engine.rs) runs continuous JEPA prediction.\n\n",
            "| ColA | ColB |\n|---|---|\n| 1 | 2 |\n\n",
            "```rust\nlet ignored_code = 42;\n```\n\n",
            "During sleep consolidation, replay buffers update weights under retention gates.\n"
        );
        fs::write(&md_path, md).expect("write md");

        let en = LanguageTag::en();
        let c1 = read_tech_docs_chunk(&dir, &en, 0, 1).expect("doc chunk 1");
        assert_eq!(c1.items.len(), 1);
        assert!(!c1.exhausted);
        match &c1.items[0] {
            CurriculumItem::TextParagraph { text, .. } => {
                assert!(text.contains("CognitiveEngine runs continuous JEPA prediction"));
                assert!(!text.contains("crates/neuroaxis-workspace"));
                assert!(!text.contains("ignored_code"));
            }
            other => panic!("unexpected item {other:?}"),
        }

        let c2 = read_tech_docs_chunk(&dir, &en, c1.next_record_index, 4).expect("doc chunk 2");
        assert_eq!(c2.items.len(), 1);
        assert!(c2.exhausted);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn coco_and_esc50_indices_load_sort_and_resume_without_duplicates() {
        let dir = temp_test_dir("media_idx");
        let coco_imgs = dir.join("coco/val2017");
        let esc_wavs = dir.join("esc50/audio");
        fs::create_dir_all(&coco_imgs).expect("mkdir coco");
        fs::create_dir_all(&esc_wavs).expect("mkdir esc");

        for name in ["001.jpg", "002.jpg", "003.jpg", "004.jpg", "005.jpg"] {
            fs::write(coco_imgs.join(name), b"stub").expect("jpg");
        }
        let captions_json = dir.join("captions.json");
        fs::write(
            &captions_json,
            r#"{
                "images": [
                    {"id": 50, "file_name": "005.jpg"},
                    {"id": 20, "file_name": "002.jpg"},
                    {"id": 10, "file_name": "001.jpg"},
                    {"id": 40, "file_name": "004.jpg"},
                    {"id": 30, "file_name": "003.jpg"}
                ],
                "annotations": [
                    {"image_id": 10, "caption": "Held out test image zero should be excluded."},
                    {"image_id": 20, "caption": "A bright yellow bus parked near trees."},
                    {"image_id": 30, "caption": "A wooden sailboat docked in calm blue harbor water."},
                    {"image_id": 40, "caption": "A red bicycle leaning beside a brick wall."},
                    {"image_id": 50, "caption": "A small white dog resting on green grass."}
                ]
            }"#,
        )
        .expect("write captions");

        let coco_idx = CocoCurriculumIndex::load(&coco_imgs, &captions_json).expect("coco index");
        // Image id=10 (sorted valid_idx=0) is held-out test (`0 % 5 == 0`) and excluded.
        assert_eq!(coco_idx.len(), 4);
        let en = LanguageTag::en();
        let vc1 = coco_idx.slice(0, 2, &en);
        let vc2 = coco_idx.slice(vc1.next_record_index, 4, &en);
        assert_eq!(vc1.items.len(), 2);
        assert!(!vc1.exhausted);
        assert_eq!(vc2.items.len(), 2);
        assert!(vc2.exhausted);
        match (&vc1.items[0], &vc1.items[1]) {
            (
                CurriculumItem::CaptionedImage { caption: c1, .. },
                CurriculumItem::CaptionedImage { caption: c2, .. },
            ) => {
                assert!(c1.contains("yellow bus"));
                assert!(c2.contains("wooden sailboat"));
            }
            other => panic!("unexpected coco slices {other:?}"),
        }

        fs::write(esc_wavs.join("a.wav"), b"RIFF").expect("wav a");
        fs::write(esc_wavs.join("b.wav"), b"RIFF").expect("wav b");
        fs::write(esc_wavs.join("c.wav"), b"RIFF").expect("wav c");
        let csv_path = dir.join("esc50.csv");
        fs::write(
            &csv_path,
            "filename,fold,target,category,esc10,src_file,take\na.wav,1,14,chirping_birds,False,1,A\nb.wav,5,0,dog,True,2,A\nc.wav,2,10,rain,True,3,A\n",
        )
        .expect("write csv");

        let esc_idx = Esc50CurriculumIndex::load(&esc_wavs, &csv_path).expect("esc index");
        // Fold 5 (b.wav) is held-out eval and must be excluded from online curriculum.
        assert_eq!(esc_idx.len(), 2);
        let ac1 = esc_idx.slice(0, 1, &en);
        let ac2 = esc_idx.slice(ac1.next_record_index, 4, &en);
        assert_eq!(ac1.items.len(), 1);
        assert_eq!(ac2.items.len(), 1);
        assert!(ac2.exhausted);
        match (&ac1.items[0], &ac2.items[0]) {
            (
                CurriculumItem::LabeledAudio { label: l1, fold: f1, .. },
                CurriculumItem::LabeledAudio { label: l2, fold: f2, .. },
            ) => {
                assert_eq!(l1, "chirping birds");
                assert_eq!(*f1, 1);
                assert_eq!(l2, "rain");
                assert_eq!(*f2, 2);
            }
            other => panic!("unexpected esc slices {other:?}"),
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
