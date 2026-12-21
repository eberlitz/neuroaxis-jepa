//! Streaming loader for OpenSLR-12 LibriSpeech 16 kHz mono WAV splits (`M87`, `AUDIO-3`).
//!
//! Used strictly with physical split isolation:
//! - Train: `data/train/librispeech/LibriSpeech/dev-clean` (CC BY 4.0, 40 speakers)
//! - Eval:  `data/eval/librispeech/LibriSpeech/test-clean` (CC BY 4.0, 40 disjoint speakers)

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Metadata for a single read-speech utterance paired with its 16 kHz mono WAV file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadSpeechClip {
    pub speaker_id: String,
    pub utterance_id: String,
    pub transcript: String,
    pub wav_path: PathBuf,
}

/// Walks a LibriSpeech split directory (`<root>/<speaker>/<chapter>/*.trans.txt`), matching each
/// line `<utt_id> <TRANSCRIPT>` to `<utt_id>.wav`. Filters transcripts outside `4..=120` chars.
pub fn load_librispeech_wav_clips(root: &Path, max_clips: usize) -> Vec<ReadSpeechClip> {
    let mut out = Vec::new();
    if !root.is_dir() || max_clips == 0 {
        return out;
    }

    let mut spk_dirs: Vec<PathBuf> = fs::read_dir(root)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir())
        .collect();
    spk_dirs.sort();

    for spk_dir in spk_dirs {
        let speaker_id = match spk_dir.file_name().and_then(|s| s.to_str()) {
            Some(s) if !s.is_empty() => s.to_string(),
            _ => continue,
        };
        let mut ch_dirs: Vec<PathBuf> = fs::read_dir(&spk_dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_dir())
            .collect();
        ch_dirs.sort();

        for ch_dir in ch_dirs {
            let mut entries: Vec<PathBuf> = fs::read_dir(&ch_dir)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.ends_with(".trans.txt"))
                })
                .collect();
            entries.sort();

            for trans_path in entries {
                let Ok(content) = fs::read_to_string(&trans_path) else {
                    continue;
                };
                for line in content.lines() {
                    let trimmed = line.trim();
                    let Some((utt_id, raw_text)) = trimmed.split_once(' ') else {
                        continue;
                    };
                    let transcript = raw_text.trim().to_ascii_lowercase();
                    let char_len = transcript.chars().count();
                    if !(4..=120).contains(&char_len) {
                        continue;
                    }
                    let wav_path = ch_dir.join(format!("{utt_id}.wav"));
                    if !wav_path.is_file() {
                        continue;
                    }
                    out.push(ReadSpeechClip {
                        speaker_id: speaker_id.clone(),
                        utterance_id: utt_id.to_string(),
                        transcript,
                        wav_path,
                    });
                    if out.len() >= max_clips {
                        return out;
                    }
                }
            }
        }
    }
    out
}

/// Returns the number of speaker IDs shared between `train` and `eval` (must be `0`).
pub fn verify_speaker_disjoint(train: &[ReadSpeechClip], eval: &[ReadSpeechClip]) -> usize {
    let train_spks: HashSet<&str> = train.iter().map(|c| c.speaker_id.as_str()).collect();
    let eval_spks: HashSet<&str> = eval.iter().map(|c| c.speaker_id.as_str()).collect();
    train_spks.intersection(&eval_spks).count()
}

/// Resolves LibriSpeech train (`dev-clean`) or eval (`test-clean`) directory under `data_root`.
pub fn resolve_librispeech_split_dir(data_root: &Path, split: &str) -> PathBuf {
    let is_eval = split.starts_with("test");
    let tier = if is_eval { "eval" } else { "train" };
    data_root
        .join(tier)
        .join("librispeech")
        .join("LibriSpeech")
        .join(split)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn m87_librispeech_loader_and_speaker_disjoint_check() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!("neuroaxis_m87_ls_{nanos}"));
        let ch1 = root.join("100").join("200");
        let ch2 = root.join("101").join("201");
        fs::create_dir_all(&ch1).unwrap();
        fs::create_dir_all(&ch2).unwrap();
        fs::write(ch1.join("100-200-0001.wav"), b"RIFF").unwrap();
        fs::write(ch1.join("100-200-0002.wav"), b"RIFF").unwrap();
        fs::write(
            ch1.join("100-200.trans.txt"),
            "100-200-0001 HELLO WORLD\n100-200-0002 A\n",
        )
        .unwrap();
        fs::write(ch2.join("101-201-0001.wav"), b"RIFF").unwrap();
        fs::write(ch2.join("101-201.trans.txt"), "101-201-0001 TESTING PROSODY\n").unwrap();

        let all = load_librispeech_wav_clips(&root, 10);
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].speaker_id, "100");
        assert_eq!(all[0].transcript, "hello world");
        assert_eq!(all[1].speaker_id, "101");
        assert_eq!(verify_speaker_disjoint(&all[..1], &all[1..]), 0);
        assert_eq!(verify_speaker_disjoint(&all[..1], &all[..1]), 1);
        let _ = fs::remove_dir_all(&root);
    }
}
