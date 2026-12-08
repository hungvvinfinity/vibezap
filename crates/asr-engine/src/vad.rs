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

#[inline]
fn sanitize_sample(s: f32) -> f32 {
    if s.is_finite() {
        s
    } else {
        0.0
    }
}

/// Trims leading/trailing silence and collapses long internal pauses.
///
/// Returns an empty vector if no speech activity above threshold is detected.
pub fn trim_silence(samples_16k: &[f32], cfg: &VadConfig) -> Vec<f32> {
    if samples_16k.is_empty() {
        return Vec::new();
    }

    let frame_ms = cfg.frame_ms.max(1);
    let sample_rate = cfg.sample_rate.max(1);
    let frame_len = (sample_rate.saturating_mul(frame_ms) / 1000).max(1);

    let pad_frames = cfg.pad_ms.div_ceil(frame_ms);
    let min_speech_frames = (cfg.min_speech_ms / frame_ms).max(1);
    let min_silence_frames = (cfg.min_silence_ms / frame_ms).max(1);

    // Remove DC offset before RMS so biased silence is not misclassified as speech.
    let dc_offset = samples_16k
        .iter()
        .map(|&s| sanitize_sample(s) as f64)
        .sum::<f64>()
        / samples_16k.len() as f64;

    let rms_frames: Vec<f32> = samples_16k
        .chunks(frame_len)
        .map(|chunk| {
            let sum_sq: f64 = chunk
                .iter()
                .map(|&s| {
                    let centered = sanitize_sample(s) as f64 - dc_offset;
                    centered * centered
                })
                .sum();
            let rms = (sum_sq / chunk.len() as f64).sqrt() as f32;
            if rms.is_finite() {
                rms
            } else {
                0.0
            }
        })
        .collect();

    if rms_frames.len() < min_speech_frames {
        return Vec::new();
    }

    let mut sorted = rms_frames.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p10 = sorted[sorted.len() / 10];
    // Use the min_speech_frames-th loudest frame rather than p95 so short utterances
    // surrounded by long silence (<5% duty cycle) are still detected, while isolated
    // <min_speech_frames transients are still rejected.
    let ref_high = sorted[sorted.len() - min_speech_frames];

    let min_thresh = if cfg.min_rms_threshold.is_finite() {
        cfg.min_rms_threshold.max(0.0)
    } else {
        0.006
    };

    if ref_high < min_thresh {
        return Vec::new();
    }

    let adaptive = (p10 * 2.5).min(ref_high * 0.35);
    let threshold = min_thresh.max(adaptive);

    let voiced: Vec<bool> = rms_frames.iter().map(|&r| r >= threshold).collect();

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
        out.extend(
            samples_16k[sample_start..sample_end]
                .iter()
                .map(|&s| sanitize_sample(s)),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(len: usize, freq_hz: f32, amp: f32) -> Vec<f32> {
        (0..len)
            .map(|i| amp * (2.0 * std::f32::consts::PI * freq_hz * i as f32 / 16_000.0).sin())
            .collect()
    }

    #[test]
    fn vad_rejects_pure_silence() {
        let silence = vec![0.0_f32; 16_000];
        let trimmed = trim_silence(&silence, &VadConfig::default());
        assert!(trimmed.is_empty());
    }

    #[test]
    fn vad_trims_leading_and_trailing_silence_while_preserving_speech() {
        let mut audio = vec![0.0_f32; 16_000]; // 1s silence
        audio.extend(sine_wave(8_000, 300.0, 0.2)); // 0.5s speech tone
        audio.extend(vec![0.0_f32; 16_000]); // 1s silence

        let trimmed = trim_silence(&audio, &VadConfig::default());
        // 0.5s speech + 0.25s leading pad + 0.25s trailing pad = ~1.0s (16_000 samples)
        assert!(trimmed.len() >= 12_000 && trimmed.len() <= 18_000, "got {}", trimmed.len());
    }

    #[test]
    fn vad_preserves_continuous_quiet_speech() {
        let speech = sine_wave(16_000, 220.0, 0.04);
        let trimmed = trim_silence(&speech, &VadConfig::default());
        assert_eq!(trimmed.len(), speech.len());
    }

    #[test]
    fn vad_handles_zero_frame_ms_pad_ms_and_sample_rate_without_panic() {
        let speech = sine_wave(4_000, 300.0, 0.2);
        let cfg = VadConfig {
            frame_ms: 0,
            pad_ms: 0,
            min_speech_ms: 0,
            min_silence_ms: 0,
            sample_rate: 0,
            ..VadConfig::default()
        };
        let trimmed = trim_silence(&speech, &cfg);
        assert!(!trimmed.is_empty());

        let silence = vec![0.0_f32; 4_000];
        assert!(trim_silence(&silence, &cfg).is_empty());
    }

    #[test]
    fn vad_removes_dc_offset_before_rms() {
        // Pure constant DC offset should be rejected as silence.
        let dc_only = vec![0.25_f32; 32_000];
        assert!(trim_silence(&dc_only, &VadConfig::default()).is_empty());

        // Speech superimposed on constant DC offset should still be detected and trimmed.
        let mut dc_with_speech = vec![0.3_f32; 24_000]; // 1.5s DC silence
        dc_with_speech.extend(sine_wave(8_000, 300.0, 0.15).into_iter().map(|s| s + 0.3));
        dc_with_speech.extend(vec![0.3_f32; 24_000]); // 1.5s DC silence

        let trimmed = trim_silence(&dc_with_speech, &VadConfig::default());
        assert!(
            (12_000..=18_000).contains(&trimmed.len()),
            "expected trimmed speech ~16000 samples, got {}",
            trimmed.len()
        );
    }

    #[test]
    fn vad_preserves_short_speech_in_long_silence() {
        // 15s silence + 0.2s speech + 15s silence (~0.66% speech duty cycle, well below 5% p95)
        let mut audio = vec![0.0_f32; 15 * 16_000];
        audio.extend(sine_wave(3_200, 350.0, 0.15)); // 200ms speech
        audio.extend(vec![0.0_f32; 15 * 16_000]);

        let trimmed = trim_silence(&audio, &VadConfig::default());
        assert!(
            (8_000..=14_000).contains(&trimmed.len()),
            "expected short speech + padding (~11200 samples), got {}",
            trimmed.len()
        );
    }

    #[test]
    fn vad_rejects_single_frame_transient_click() {
        let mut audio = vec![0.0_f32; 32_000];
        // 10ms click (smaller than min_speech_ms = 80ms)
        for sample in &mut audio[16_000..16_160] {
            *sample = 0.8;
        }
        assert!(trim_silence(&audio, &VadConfig::default()).is_empty());
    }

    #[test]
    fn vad_sanitizes_nan_and_inf_inputs() {
        let mut all_bad = vec![f32::NAN; 16_000];
        all_bad[100] = f32::INFINITY;
        all_bad[200] = f32::NEG_INFINITY;
        assert!(trim_silence(&all_bad, &VadConfig::default()).is_empty());

        let mut speech_with_bad = vec![0.0_f32; 16_000];
        speech_with_bad[50] = f32::NAN;
        speech_with_bad[500] = f32::INFINITY;
        let mut tone = sine_wave(8_000, 260.0, 0.2);
        tone[100] = f32::NAN;
        tone[200] = f32::NEG_INFINITY;
        speech_with_bad.extend(tone);
        speech_with_bad.extend(vec![0.0_f32; 16_000]);

        let trimmed = trim_silence(&speech_with_bad, &VadConfig::default());
        assert!(!trimmed.is_empty());
        assert!(trimmed.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn vad_parameter_sweep_never_panics_and_keeps_expected_bounds() {
        let mut audio = vec![0.0_f32; 8_000];
        audio.extend(sine_wave(4_800, 320.0, 0.12));
        audio.extend(vec![0.0_f32; 8_000]);

        for frame_ms in [0, 1, 10, 20, 50] {
            for pad_ms in [0, 100, 250] {
                for min_speech_ms in [0, 40, 80] {
                    let cfg = VadConfig {
                        frame_ms,
                        pad_ms,
                        min_speech_ms,
                        min_silence_ms: 200,
                        ..VadConfig::default()
                    };
                    let trimmed = trim_silence(&audio, &cfg);
                    assert!(
                        !trimmed.is_empty() && trimmed.len() <= audio.len(),
                        "unexpected len {} for frame_ms={frame_ms}, pad_ms={pad_ms}, min_speech_ms={min_speech_ms}",
                        trimmed.len()
                    );
                    assert!(trimmed.iter().all(|s| s.is_finite()));
                }
            }
        }
    }
}
