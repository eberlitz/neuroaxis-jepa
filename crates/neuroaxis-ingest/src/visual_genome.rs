//! Streaming Visual Genome scene-graph parser (`relationships.json`, `attributes.json`,
//! `image_data.json`, CC BY 4.0) with strict `COCO val2017` ID + optional dHash exclusion and
//! `EvalLeakIndex` text deduplication (`M74`).
//!
//! Pure domain/ingest code: no `burn` or `image` dependencies, no `.unwrap()`/`.expect()` outside
//! tests.

use std::collections::HashSet;
use std::fmt;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use serde::Deserialize;
use serde::de::{Deserializer, SeqAccess, Visitor};

use crate::IngestError;
use crate::atomic2020::EvalLeakIndex;

/// Single Visual Genome `(subject, predicate, object)` relation triple.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VgRelationTriple {
    pub image_id: u64,
    pub subject: String,
    pub predicate: String,
    pub object: String,
}

/// Single Visual Genome `(object, attribute)` pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VgAttributePair {
    pub image_id: u64,
    pub object: String,
    pub attribute: String,
}

/// Combined `COCO val2017` exclusion set mapped onto Visual Genome `image_id`s.
#[derive(Debug, Clone, Default)]
pub struct VgCocoExcludeSet {
    pub coco_val_ids: HashSet<u64>,
    pub vg_excluded_image_ids: HashSet<u64>,
    pub coco_id_overlaps: usize,
    pub dhash_overlaps: usize,
}

/// Summary counters produced while streaming Visual Genome JSON archives.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VgStreamStats {
    pub images_seen: usize,
    pub images_excluded_coco_id: usize,
    pub images_excluded_dhash: usize,
    pub relations_seen: usize,
    pub relations_emitted: usize,
    pub attributes_seen: usize,
    pub attributes_emitted: usize,
    pub skipped_eval_overlap: usize,
    pub skipped_empty: usize,
}

fn normalize_vg_label(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_ascii_lowercase()
}

/// Parse numeric COCO image IDs from filenames in `val2017/` (e.g. `000000000139.jpg` -> `139`).
pub fn load_coco_val_image_ids(coco_val_dir: &Path) -> HashSet<u64> {
    let mut ids = HashSet::new();
    let Ok(rd) = std::fs::read_dir(coco_val_dir) else {
        return ids;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Ok(id) = stem.trim().parse::<u64>() {
            ids.insert(id);
        }
    }
    ids
}

#[derive(Deserialize)]
struct VgImageDataRow {
    image_id: u64,
    #[serde(default)]
    coco_id: Option<u64>,
}

/// Stream a top-level JSON array element-by-element without buffering the full array in memory.
fn stream_json_array<T, F>(path: &Path, on_item: F) -> Result<(), IngestError>
where
    T: for<'de> Deserialize<'de>,
    F: FnMut(T),
{
    struct ArrayStreamVisitor<T, F> {
        on_item: F,
        _marker: std::marker::PhantomData<T>,
    }

    impl<'de, T, F> Visitor<'de> for ArrayStreamVisitor<T, F>
    where
        T: for<'d> Deserialize<'d>,
        F: FnMut(T),
    {
        type Value = ();

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a top-level JSON array")
        }

        fn visit_seq<A>(mut self, mut seq: A) -> Result<(), A::Error>
        where
            A: SeqAccess<'de>,
        {
            while let Some(item) = seq.next_element::<T>()? {
                (self.on_item)(item);
            }
            Ok(())
        }
    }

    let file = File::open(path).map_err(|e| IngestError::Io {
        path: path.to_path_buf(),
        source: e,
    })?;
    let reader = BufReader::with_capacity(256 * 1024, file);
    let mut de = serde_json::Deserializer::from_reader(reader);
    let visitor = ArrayStreamVisitor::<T, F> {
        on_item,
        _marker: std::marker::PhantomData,
    };
    de.deserialize_seq(visitor).map_err(|e| {
        IngestError::Io {
            path: path.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("failed streaming JSON '{}': {e}", path.display()),
            ),
        }
    })?;
    Ok(())
}

/// Stream `image_data.json` to map `coco_id` overlaps against `coco_val_ids` onto Visual Genome
/// `image_id`s, unioning any additional dHash-excluded VG image IDs.
pub fn build_vg_coco_exclusions(
    image_data_json: &Path,
    coco_val_ids: &HashSet<u64>,
    extra_dhash_excluded_vg_ids: &HashSet<u64>,
) -> Result<VgCocoExcludeSet, IngestError> {
    let mut out = VgCocoExcludeSet {
        coco_val_ids: coco_val_ids.clone(),
        vg_excluded_image_ids: extra_dhash_excluded_vg_ids.clone(),
        coco_id_overlaps: 0,
        dhash_overlaps: extra_dhash_excluded_vg_ids.len(),
    };
    stream_json_array::<VgImageDataRow, _>(image_data_json, |row| {
        if let Some(cid) = row.coco_id {
            if out.coco_val_ids.contains(&cid) {
                out.coco_id_overlaps += 1;
                out.vg_excluded_image_ids.insert(row.image_id);
            }
        }
    })?;
    Ok(out)
}

#[derive(Deserialize, Default)]
struct VgObjectName {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    names: Vec<String>,
}

impl VgObjectName {
    fn primary(&self) -> Option<&str> {
        if let Some(first) = self.names.first() {
            let t = first.trim();
            if !t.is_empty() {
                return Some(t);
            }
        }
        self.name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }
}

#[derive(Deserialize)]
struct VgRelEntry {
    #[serde(default)]
    predicate: String,
    #[serde(default)]
    subject: VgObjectName,
    #[serde(default)]
    object: VgObjectName,
}

#[derive(Deserialize)]
struct VgImageRelationships {
    image_id: u64,
    #[serde(default)]
    relationships: Vec<VgRelEntry>,
}

/// Stream Visual Genome `relationships.json`, dropping excluded images and `EvalLeakIndex`
/// overlaps.
pub fn stream_vg_relationships(
    relationships_json: &Path,
    excluded_coco_vg_ids: &HashSet<u64>,
    excluded_dhash_vg_ids: &HashSet<u64>,
    eval_dedup: Option<&EvalLeakIndex>,
    mut on_triple: impl FnMut(VgRelationTriple),
) -> Result<VgStreamStats, IngestError> {
    let mut stats = VgStreamStats::default();
    stream_json_array::<VgImageRelationships, _>(relationships_json, |img| {
        stats.images_seen += 1;
        if excluded_coco_vg_ids.contains(&img.image_id) {
            stats.images_excluded_coco_id += 1;
            return;
        }
        if excluded_dhash_vg_ids.contains(&img.image_id) {
            stats.images_excluded_dhash += 1;
            return;
        }
        for rel in img.relationships {
            stats.relations_seen += 1;
            let (Some(raw_s), Some(raw_o)) = (rel.subject.primary(), rel.object.primary()) else {
                stats.skipped_empty += 1;
                continue;
            };
            let subject = normalize_vg_label(raw_s);
            let predicate = normalize_vg_label(&rel.predicate);
            let object = normalize_vg_label(raw_o);
            if subject.is_empty() || predicate.is_empty() || object.is_empty() || subject == object
            {
                stats.skipped_empty += 1;
                continue;
            }
            if let Some(dedup) = eval_dedup {
                let tail = format!("{predicate} {object}");
                if dedup.check_overlap(&subject, &tail).is_some() {
                    stats.skipped_eval_overlap += 1;
                    continue;
                }
            }
            stats.relations_emitted += 1;
            on_triple(VgRelationTriple {
                image_id: img.image_id,
                subject,
                predicate,
                object,
            });
        }
    })?;
    Ok(stats)
}

#[derive(Deserialize)]
struct VgAttrEntry {
    #[serde(default)]
    names: Vec<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    attributes: Vec<String>,
}

impl VgAttrEntry {
    fn primary_name(&self) -> Option<&str> {
        if let Some(first) = self.names.first() {
            let t = first.trim();
            if !t.is_empty() {
                return Some(t);
            }
        }
        self.name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }
}

#[derive(Deserialize)]
struct VgImageAttributes {
    image_id: u64,
    #[serde(default)]
    attributes: Vec<VgAttrEntry>,
}

/// Stream Visual Genome `attributes.json`, dropping excluded images and `EvalLeakIndex` overlaps.
pub fn stream_vg_attributes(
    attributes_json: &Path,
    excluded_coco_vg_ids: &HashSet<u64>,
    excluded_dhash_vg_ids: &HashSet<u64>,
    eval_dedup: Option<&EvalLeakIndex>,
    mut on_pair: impl FnMut(VgAttributePair),
) -> Result<VgStreamStats, IngestError> {
    let mut stats = VgStreamStats::default();
    stream_json_array::<VgImageAttributes, _>(attributes_json, |img| {
        stats.images_seen += 1;
        if excluded_coco_vg_ids.contains(&img.image_id) {
            stats.images_excluded_coco_id += 1;
            return;
        }
        if excluded_dhash_vg_ids.contains(&img.image_id) {
            stats.images_excluded_dhash += 1;
            return;
        }
        for entry in img.attributes {
            let Some(raw_obj) = entry.primary_name() else {
                stats.skipped_empty += entry.attributes.len().max(1);
                continue;
            };
            let object = normalize_vg_label(raw_obj);
            if object.is_empty() {
                stats.skipped_empty += entry.attributes.len().max(1);
                continue;
            }
            for raw_attr in entry.attributes {
                stats.attributes_seen += 1;
                let attribute = normalize_vg_label(&raw_attr);
                if attribute.is_empty() || attribute == object {
                    stats.skipped_empty += 1;
                    continue;
                }
                if let Some(dedup) = eval_dedup {
                    if dedup.check_overlap(&object, &attribute).is_some() {
                        stats.skipped_eval_overlap += 1;
                        continue;
                    }
                }
                stats.attributes_emitted += 1;
                on_pair(VgAttributePair {
                    image_id: img.image_id,
                    object: object.clone(),
                    attribute,
                });
            }
        }
    })?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(prefix: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = std::env::temp_dir().join(format!("{prefix}_{nanos}"));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn m74_vg_coco_id_and_dhash_exclusions_filter_relationships_and_attributes_with_zero_eval_leak()
    {
        let dir = tmp_dir("m74_vg_ingest");
        let coco_dir = dir.join("val2017");
        std::fs::create_dir_all(&coco_dir).unwrap();
        std::fs::write(coco_dir.join("000000000139.jpg"), b"").unwrap();
        std::fs::write(coco_dir.join("000000000285.jpg"), b"").unwrap();

        let coco_ids = load_coco_val_image_ids(&coco_dir);
        assert_eq!(coco_ids.len(), 2);
        assert!(coco_ids.contains(&139));
        assert!(coco_ids.contains(&285));

        let image_data = dir.join("image_data.json");
        std::fs::write(
            &image_data,
            r#"[
                {"image_id": 1, "coco_id": 139},
                {"image_id": 2, "coco_id": null},
                {"image_id": 3, "coco_id": 999999},
                {"image_id": 4, "coco_id": 285}
            ]"#,
        )
        .unwrap();

        let mut dhash_excl = HashSet::new();
        dhash_excl.insert(2u64);
        let excl = build_vg_coco_exclusions(&image_data, &coco_ids, &dhash_excl).unwrap();
        assert_eq!(excl.coco_id_overlaps, 2);
        assert_eq!(excl.dhash_overlaps, 1);
        assert!(excl.vg_excluded_image_ids.contains(&1));
        assert!(excl.vg_excluded_image_ids.contains(&2));
        assert!(excl.vg_excluded_image_ids.contains(&4));
        assert!(!excl.vg_excluded_image_ids.contains(&3));

        // Eval leak index containing a PIQA overlap phrase.
        let eval_dir = dir.join("eval");
        std::fs::create_dir_all(eval_dir.join("piqa")).unwrap();
        let mut f = std::fs::File::create(eval_dir.join("piqa/valid.jsonl")).unwrap();
        writeln!(
            f,
            r#"{{"goal":"man riding red bicycle down street","sol1":"pedal","sol2":"jump"}}"#
        )
        .unwrap();
        drop(f);
        let dedup = EvalLeakIndex::from_eval_dir(&eval_dir).unwrap();

        let rel_json = dir.join("relationships.json");
        std::fs::write(
            &rel_json,
            r#"[
                {"image_id": 1, "relationships": [{"predicate": "on", "subject": {"name": "cat"}, "object": {"name": "mat"}}]},
                {"image_id": 2, "relationships": [{"predicate": "in", "subject": {"name": "dog"}, "object": {"name": "box"}}]},
                {"image_id": 3, "relationships": [
                    {"predicate": "ON", "subject": {"names": ["  Cat "]}, "object": {"name": "Table"}},
                    {"predicate": "riding", "subject": {"name": "man"}, "object": {"name": "red bicycle"}},
                    {"predicate": "near", "subject": {"name": "cup"}, "object": {"name": "cup"}},
                    {"predicate": "", "subject": {"name": "cup"}, "object": {"name": "bowl"}}
                ]}
            ]"#,
        )
        .unwrap();

        let mut coco_only = excl.vg_excluded_image_ids.clone();
        coco_only.remove(&2);
        let mut triples = Vec::new();
        let rel_stats = stream_vg_relationships(
            &rel_json,
            &coco_only,
            &dhash_excl,
            Some(&dedup),
            |t| triples.push(t),
        )
        .unwrap();
        assert_eq!(rel_stats.images_seen, 3);
        assert_eq!(rel_stats.images_excluded_coco_id, 1);
        assert_eq!(rel_stats.images_excluded_dhash, 1);
        assert_eq!(rel_stats.skipped_empty, 2);
        assert_eq!(triples.len(), 2);
        assert_eq!(triples[0].subject, "cat");
        assert_eq!(triples[0].predicate, "on");
        assert_eq!(triples[0].object, "table");

        let attr_json = dir.join("attributes.json");
        std::fs::write(
            &attr_json,
            r#"[
                {"image_id": 1, "attributes": [{"names": ["cat"], "attributes": ["black"]}]},
                {"image_id": 3, "attributes": [{"names": ["Apple"], "attributes": ["RED", "", "apple"]}]}
            ]"#,
        )
        .unwrap();
        let mut attrs = Vec::new();
        let attr_stats = stream_vg_attributes(
            &attr_json,
            &coco_only,
            &dhash_excl,
            Some(&dedup),
            |p| attrs.push(p),
        )
        .unwrap();
        assert_eq!(attr_stats.images_excluded_coco_id, 1);
        assert_eq!(attr_stats.attributes_emitted, 1);
        assert_eq!(attrs[0].object, "apple");
        assert_eq!(attrs[0].attribute, "red");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
