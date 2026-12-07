//! Energy-based Voice Activity Detection (VAD) for silence trimming.

/// Configuration for energy-based silence trimming at 16 kHz.
#[derive(Debug, Clone)]
pub struct VadConfig {
    pub sample_rate: usize,
    pub frame_ms: usize,
    /// Absolute minimum RMS energy to consider a frame voiced.
    pub min_rms_threshold: f32,
    /// Padding kept around each voiced segment in milliseconds.
    pub pad_ms: usize,
    /// Minimum voiced duration in milliseconds to treat audio as speech.
    pub min_speech_ms: usize,
    /// Silence gaps shorter than this (ms) are bridged instead of split.
    pub min_silence_ms: usize,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            frame_ms: 20,
            min_rms_threshold: 0.006,
            pad_ms: 250,
            min_speech_ms: 80,
            min_silence_ms: 600,
        }
    }
}

/// Trims leading/trailing silence and collapses long internal pauses.
///
/// Returns an empty vector if no speech activity above threshold is detected.
pub fn trim_silence(samples_16k: &[f32], cfg: &VadConfig) -> Vec<f32> {
    if samples_16k.is_empty() {
        return Vec::new();
    }

    let frame_len = (cfg.sample_rate * cfg.frame_ms / 1000).max(1);
    let rms_frames: Vec<f32> = samples_16k
        .chunks(frame_len)
        .map(|chunk| {
            let sum_sq: f32 = chunk.iter().map(|&s| s * s).sum();
            (sum_sq / chunk.len() as f32).sqrt()
        })
        .collect();

    let mut sorted = rms_frames.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p10 = sorted[sorted.len() / 10];
    let p95 = sorted[(sorted.len() * 95 / 100).min(sorted.len() - 1)];

    if p95 < cfg.min_rms_threshold {
        return Vec::new();
    }

    let adaptive = (p10 * 2.5).min(p95 * 0.35);
    let threshold = cfg.min_rms_threshold.max(adaptive);

    let voiced: Vec<bool> = rms_frames.iter().map(|&r| r >= threshold).collect();
    let pad_frames = (cfg.pad_ms + cfg.frame_ms - 1) / cfg.frame_ms;
    let min_speech_frames = (cfg.min_speech_ms / cfg.frame_ms).max(1);
    let min_silence_frames = (cfg.min_silence_ms / cfg.frame_ms).max(1);

    let active_count = voiced.iter().filter(|&&v| v).count();
    if active_count < min_speech_frames {
        return Vec::new();
    }

    // Collect contiguous voiced frame spans [start, end)
    let mut raw_spans: Vec<(usize, usize)> = Vec::new();
    let mut idx = 0;
    while idx < voiced.len() {
        if voiced[idx] {
            let start = idx;
            while idx < voiced.len() && voiced[idx] {
                idx += 1;
            }
            raw_spans.push((start, idx));
        } else {
            idx += 1;
        }
    }

    // Pad each span and merge nearby spans separated by <= min_silence_frames
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in raw_spans {
        let padded_start = s.saturating_sub(pad_frames);
        let padded_end = (e + pad_frames).min(voiced.len());
        if let Some(last) = merged.last_mut() {
            if padded_start <= last.1 + min_silence_frames {
                last.1 = last.1.max(padded_end);
                continue;
            }
        }
        merged.push((padded_start, padded_end));
    }

    let mut out = Vec::with_capacity(samples_16k.len());
    for (frame_start, frame_end) in merged {
        let sample_start = frame_start * frame_len;
        let sample_end = (frame_end * frame_len).min(samples_16k.len());
        out.extend_from_slice(&samples_16k[sample_start..sample_end]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vad_rejects_pure_silence() {
        let silence = vec![0.0_f32; 16_000];
        let trimmed = trim_silence(&silence, &VadConfig::default());
        assert!(trimmed.is_empty());
    }

    #[test]
    fn vad_trims_leading_and_trailing_silence_while_preserving_speech() {
        let mut audio = vec![0.0_f32; 16_000]; // 1s silence
        // 0.5s speech tone
        for i in 0..8_000 {
            audio.push(0.2 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin());
        }
        audio.extend(vec![0.0_f32; 16_000]); // 1s silence

        let trimmed = trim_silence(&audio, &VadConfig::default());
        // 0.5s speech + 0.25s leading pad + 0.25s trailing pad = ~1.0s (16_000 samples)
        assert!(trimmed.len() >= 12_000 && trimmed.len() <= 18_000, "got {}", trimmed.len());
    }

    #[test]
    fn vad_preserves_continuous_quiet_speech() {
        let speech: Vec<f32> = (0..16_000)
            .map(|i| 0.04 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
            .collect();
        let trimmed = trim_silence(&speech, &VadConfig::default());
        assert_eq!(trimmed.len(), speech.len());
    }
}
