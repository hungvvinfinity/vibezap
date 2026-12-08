//! Pure-Rust Kaldi-compatible 80-bin log-Mel filterbank feature extractor.

use ndarray::Array2;
use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

/// Configuration for Kaldi-compatible log-Mel filterbank extraction.
#[derive(Debug, Clone)]
pub struct FbankConfig {
    pub sample_rate: f32,
    pub num_mel_bins: usize,
    pub frame_length_ms: f32,
    pub frame_shift_ms: f32,
    pub low_freq: f32,
    /// High frequency cutoff in Hz; negative values are subtracted from Nyquist.
    pub high_freq: f32,
    pub preemph_coeff: f32,
    pub remove_dc_offset: bool,
    pub snip_edges: bool,
}

impl Default for FbankConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000.0,
            num_mel_bins: 80,
            frame_length_ms: 25.0,
            frame_shift_ms: 10.0,
            low_freq: 20.0,
            high_freq: -400.0,
            preemph_coeff: 0.97,
            remove_dc_offset: true,
            snip_edges: false,
        }
    }
}

#[derive(Debug, Clone)]
struct MelBin {
    first_fft_bin: usize,
    weights: Vec<f32>,
}

/// Computes Kaldi-compatible 80-bin log-Mel filterbank features (`[num_frames, num_mel_bins]`).
pub struct KaldiFbank {
    config: FbankConfig,
    window_size: usize,
    window_shift: usize,
    padded_size: usize,
    window: Vec<f32>,
    mel_bins: Vec<MelBin>,
    fft: Arc<dyn Fft<f32>>,
}

impl KaldiFbank {
    /// Creates a new feature extractor with precomputed Povey window, Mel filterbank, and FFT plan.
    pub fn new(config: FbankConfig) -> Self {
        let window_size = ((config.sample_rate * config.frame_length_ms) * 0.001).round() as usize;
        let window_shift = ((config.sample_rate * config.frame_shift_ms) * 0.001).round() as usize;
        assert!(window_size > 1, "window_size must be > 1");
        assert!(window_shift > 0, "window_shift must be > 0");
        assert!(config.num_mel_bins >= 3, "num_mel_bins must be >= 3");

        let padded_size = window_size.next_power_of_two();
        let window = build_povey_window(window_size);
        let mel_bins = build_mel_bins(&config, padded_size);

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(padded_size);

        Self {
            config,
            window_size,
            window_shift,
            padded_size,
            window,
            mel_bins,
            fft,
        }
    }

    /// Extracts log-Mel filterbank features with shape `(num_frames, num_mel_bins)`.
    pub fn compute(&self, samples: &[f32]) -> Array2<f32> {
        let num_bins = self.config.num_mel_bins;
        let num_frames = self.num_frames(samples.len());
        if num_frames == 0 {
            return Array2::zeros((0, num_bins));
        }

        let mut features = Array2::<f32>::zeros((num_frames, num_bins));
        let mut frame = vec![0.0_f32; self.window_size];
        let mut fft_buf = vec![Complex32::new(0.0, 0.0); self.padded_size];
        let mut scratch = vec![Complex32::new(0.0, 0.0); self.fft.get_inplace_scratch_len()];
        let num_fft_bins = self.padded_size / 2;
        let mut power = vec![0.0_f32; num_fft_bins];

        for frame_idx in 0..num_frames {
            self.extract_frame(samples, frame_idx, &mut frame);

            for (dst, &src) in fft_buf[..self.window_size].iter_mut().zip(frame.iter()) {
                *dst = Complex32::new(src, 0.0);
            }
            for dst in &mut fft_buf[self.window_size..] {
                *dst = Complex32::new(0.0, 0.0);
            }

            self.fft.process_with_scratch(&mut fft_buf, &mut scratch);

            for (p, c) in power.iter_mut().zip(fft_buf[..num_fft_bins].iter()) {
                *p = c.norm_sqr();
            }

            let mut row = features.row_mut(frame_idx);
            for (bin_idx, mel_bin) in self.mel_bins.iter().enumerate() {
                let mut energy = 0.0_f32;
                let start = mel_bin.first_fft_bin;
                for (offset, &weight) in mel_bin.weights.iter().enumerate() {
                    energy += power[start + offset] * weight;
                }
                row[bin_idx] = energy.max(f32::EPSILON).ln();
            }
        }

        features
    }

    fn num_frames(&self, num_samples: usize) -> usize {
        if num_samples == 0 {
            return 0;
        }
        if self.config.snip_edges {
            if num_samples < self.window_size {
                0
            } else {
                1 + (num_samples - self.window_size) / self.window_shift
            }
        } else {
            (num_samples + self.window_shift / 2) / self.window_shift
        }
    }

    fn first_sample_of_frame(&self, frame_idx: usize) -> isize {
        let shift = self.window_shift as isize;
        let idx = frame_idx as isize;
        if self.config.snip_edges {
            idx * shift
        } else {
            let midpoint = idx * shift + shift / 2;
            midpoint - (self.window_size as isize) / 2
        }
    }

    fn extract_frame(&self, samples: &[f32], frame_idx: usize, out: &mut [f32]) {
        let start = self.first_sample_of_frame(frame_idx);
        let len = samples.len() as isize;

        for (i, dst) in out.iter_mut().enumerate() {
            let mut idx = start + i as isize;
            while idx < 0 || idx >= len {
                if idx < 0 {
                    idx = -idx - 1;
                } else {
                    idx = 2 * len - 1 - idx;
                }
            }
            let s = samples[idx as usize];
            *dst = if s.is_finite() { s } else { 0.0 };
        }

        if self.config.remove_dc_offset {
            let mean = out.iter().sum::<f32>() / out.len() as f32;
            for v in out.iter_mut() {
                *v -= mean;
            }
        }

        let coeff = self.config.preemph_coeff;
        if coeff != 0.0 {
            for i in (1..out.len()).rev() {
                out[i] -= coeff * out[i - 1];
            }
            out[0] -= coeff * out[0];
        }

        for (v, &w) in out.iter_mut().zip(self.window.iter()) {
            *v *= w;
        }
    }
}

#[inline]
fn mel_scale(freq: f32) -> f32 {
    1127.0 * (1.0 + freq / 700.0).ln()
}

fn build_povey_window(window_size: usize) -> Vec<f32> {
    let denom = (window_size - 1) as f64;
    (0..window_size)
        .map(|i| {
            let hann = 0.5 - 0.5 * (2.0 * PI * i as f64 / denom).cos();
            hann.powf(0.85) as f32
        })
        .collect()
}

fn build_mel_bins(config: &FbankConfig, padded_size: usize) -> Vec<MelBin> {
    let num_bins = config.num_mel_bins;
    let num_fft_bins = padded_size / 2;
    let nyquist = 0.5 * config.sample_rate;
    let high_freq = if config.high_freq > 0.0 {
        config.high_freq
    } else {
        nyquist + config.high_freq
    };

    let fft_bin_width = config.sample_rate / padded_size as f32;
    let mel_low = mel_scale(config.low_freq);
    let mel_high = mel_scale(high_freq);
    let mel_delta = (mel_high - mel_low) / (num_bins + 1) as f32;

    let mut bins = Vec::with_capacity(num_bins);
    for bin in 0..num_bins {
        let left_mel = mel_low + bin as f32 * mel_delta;
        let center_mel = mel_low + (bin + 1) as f32 * mel_delta;
        let right_mel = mel_low + (bin + 2) as f32 * mel_delta;

        let mut first_idx = None;
        let mut last_idx = 0;
        let mut weights = Vec::new();

        for i in 0..num_fft_bins {
            let freq = fft_bin_width * i as f32;
            let mel = mel_scale(freq);
            if mel > left_mel && mel < right_mel {
                let w = if mel <= center_mel {
                    (mel - left_mel) / (center_mel - left_mel).max(f32::EPSILON)
                } else {
                    (right_mel - mel) / (right_mel - center_mel).max(f32::EPSILON)
                };
                if first_idx.is_none() {
                    first_idx = Some(i);
                }
                last_idx = i;
                weights.push((i, w));
            }
        }

        if let Some(first) = first_idx {
            let mut dense = vec![0.0_f32; last_idx - first + 1];
            for (idx, w) in weights {
                dense[idx - first] = w;
            }
            bins.push(MelBin {
                first_fft_bin: first,
                weights: dense,
            });
        } else {
            bins.push(MelBin {
                first_fft_bin: 0,
                weights: Vec::new(),
            });
        }
    }

    bins
}

/// Configuration for NeMo-compatible (`AudioToMelSpectrogramPreprocessor` / `OnlineNemoFbank`)
/// log-Mel filterbank extraction with optional per-feature normalization.
#[derive(Debug, Clone)]
pub struct NemoFbankConfig {
    pub sample_rate: f32,
    pub num_mel_bins: usize,
    pub frame_length_ms: f32,
    pub frame_shift_ms: f32,
    pub n_fft: usize,
    pub low_freq: f32,
    pub high_freq: f32,
    pub preemph_coeff: f32,
    pub normalize_per_feature: bool,
}

impl Default for NemoFbankConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000.0,
            num_mel_bins: 80,
            frame_length_ms: 25.0,
            frame_shift_ms: 10.0,
            n_fft: 512,
            low_freq: 0.0,
            high_freq: 8_000.0,
            preemph_coeff: 0.97,
            normalize_per_feature: true,
        }
    }
}

/// Computes NeMo-compatible 80-bin log-Mel filterbank features (`[num_frames, num_mel_bins]`)
/// using a periodic Hann window, center-padded STFT, Librosa/Slaney mel filterbank,
/// `log(energy + 2^-24)` compression, and optional per-feature mean/std normalization.
pub struct NemoFbank {
    config: NemoFbankConfig,
    window_size: usize,
    window_shift: usize,
    n_fft: usize,
    window: Vec<f32>,
    mel_bins: Vec<MelBin>,
    fft: Arc<dyn Fft<f32>>,
}

impl NemoFbank {
    /// Creates a new NeMo feature extractor with precomputed Hann window, Slaney Mel filterbank, and FFT plan.
    pub fn new(config: NemoFbankConfig) -> Self {
        let window_size = ((config.sample_rate * config.frame_length_ms) * 0.001).round() as usize;
        let window_shift = ((config.sample_rate * config.frame_shift_ms) * 0.001).round() as usize;
        let n_fft = config.n_fft;
        assert!(window_size > 1, "window_size must be > 1");
        assert!(window_shift > 0, "window_shift must be > 0");
        assert!(
            n_fft >= window_size && n_fft.is_power_of_two(),
            "n_fft must be a power of two >= window_size"
        );
        assert!(config.num_mel_bins >= 3, "num_mel_bins must be >= 3");

        let window = build_hann_window(window_size);
        let mel_bins = build_slaney_mel_bins(&config);

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n_fft);

        Self {
            config,
            window_size,
            window_shift,
            n_fft,
            window,
            mel_bins,
            fft,
        }
    }

    /// Extracts NeMo log-Mel filterbank features with shape `(num_frames, num_mel_bins)`.
    pub fn compute(&self, samples: &[f32]) -> Array2<f32> {
        let num_bins = self.config.num_mel_bins;
        if samples.is_empty() {
            return Array2::zeros((0, num_bins));
        }

        // Sanitize and apply preemphasis on audio samples before framing.
        let mut preemph = Vec::with_capacity(samples.len());
        let first = if samples[0].is_finite() {
            samples[0]
        } else {
            0.0
        };
        preemph.push(first);
        let coeff = self.config.preemph_coeff;
        let mut prev = first;
        for &raw in &samples[1..] {
            let s = if raw.is_finite() { raw } else { 0.0 };
            preemph.push(s - coeff * prev);
            prev = s;
        }

        // Center-padded STFT: pad n_fft / 2 on each side -> 1 + len / hop_length frames.
        let num_frames = 1 + preemph.len() / self.window_shift;
        let mut features = Array2::<f32>::zeros((num_frames, num_bins));

        let mut fft_buf = vec![Complex32::new(0.0, 0.0); self.n_fft];
        let mut scratch = vec![Complex32::new(0.0, 0.0); self.fft.get_inplace_scratch_len()];
        let num_fft_bins = self.n_fft / 2 + 1;
        let mut power = vec![0.0_f32; num_fft_bins];
        let half_win = (self.window_size / 2) as isize;
        let len = preemph.len() as isize;
        let log_zero_guard = (-24.0_f32).exp2();

        for frame_idx in 0..num_frames {
            let start = (frame_idx * self.window_shift) as isize - half_win;
            for (i, (&w, dst)) in self.window.iter().zip(fft_buf[..self.window_size].iter_mut()).enumerate() {
                let idx = start + i as isize;
                let s = if idx >= 0 && idx < len {
                    preemph[idx as usize]
                } else {
                    0.0
                };
                *dst = Complex32::new(s * w, 0.0);
            }
            for dst in &mut fft_buf[self.window_size..] {
                *dst = Complex32::new(0.0, 0.0);
            }

            self.fft.process_with_scratch(&mut fft_buf, &mut scratch);

            for (p, c) in power.iter_mut().zip(fft_buf[..num_fft_bins].iter()) {
                *p = c.norm_sqr();
            }

            let mut row = features.row_mut(frame_idx);
            for (bin_idx, mel_bin) in self.mel_bins.iter().enumerate() {
                let mut energy = 0.0_f32;
                let bin_start = mel_bin.first_fft_bin;
                for (offset, &weight) in mel_bin.weights.iter().enumerate() {
                    energy += power[bin_start + offset] * weight;
                }
                row[bin_idx] = (energy + log_zero_guard).ln();
            }
        }

        if self.config.normalize_per_feature {
            let t = num_frames as f64;
            let denom = (num_frames.saturating_sub(1)).max(1) as f64;
            for bin_idx in 0..num_bins {
                let mut sum = 0.0_f64;
                for frame_idx in 0..num_frames {
                    sum += features[[frame_idx, bin_idx]] as f64;
                }
                let mean = sum / t;

                let mut sq_sum = 0.0_f64;
                for frame_idx in 0..num_frames {
                    let diff = features[[frame_idx, bin_idx]] as f64 - mean;
                    sq_sum += diff * diff;
                }
                let std = (sq_sum / denom).sqrt();
                let inv_std = 1.0_f64 / (std + 1e-5_f64);

                for frame_idx in 0..num_frames {
                    let v = features[[frame_idx, bin_idx]] as f64;
                    features[[frame_idx, bin_idx]] = ((v - mean) * inv_std) as f32;
                }
            }
        }

        features
    }
}

fn build_hann_window(window_size: usize) -> Vec<f32> {
    let denom = window_size as f64;
    (0..window_size)
        .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / denom).cos()) as f32)
        .collect()
}

#[inline]
fn slaney_hz_to_mel(freq: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4_f64.ln() / 27.0;

    if freq >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HZ).ln() / logstep
    } else {
        freq / F_SP
    }
}

#[inline]
fn slaney_mel_to_hz(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4_f64.ln() / 27.0;

    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        F_SP * mel
    }
}

fn build_slaney_mel_bins(config: &NemoFbankConfig) -> Vec<MelBin> {
    let num_bins = config.num_mel_bins;
    let num_fft_bins = config.n_fft / 2 + 1;
    let fft_bin_width = config.sample_rate as f64 / config.n_fft as f64;

    let min_mel = slaney_hz_to_mel(config.low_freq as f64);
    let max_mel = slaney_hz_to_mel(config.high_freq as f64);
    let mel_points: Vec<f64> = (0..=(num_bins + 1))
        .map(|i| {
            let mel = min_mel + (i as f64) * (max_mel - min_mel) / (num_bins + 1) as f64;
            slaney_mel_to_hz(mel)
        })
        .collect();

    let mut bins = Vec::with_capacity(num_bins);
    for bin in 0..num_bins {
        let f_left = mel_points[bin];
        let f_center = mel_points[bin + 1];
        let f_right = mel_points[bin + 2];
        let enorm = 2.0 / (f_right - f_left);

        let mut first_idx = None;
        let mut last_idx = 0;
        let mut weights = Vec::new();

        for i in 0..num_fft_bins {
            let freq = fft_bin_width * i as f64;
            let lower = (freq - f_left) / (f_center - f_left);
            let upper = (f_right - freq) / (f_right - f_center);
            let w = lower.min(upper);
            if w > 0.0 {
                if first_idx.is_none() {
                    first_idx = Some(i);
                }
                last_idx = i;
                weights.push((i, (w * enorm) as f32));
            }
        }

        if let Some(first) = first_idx {
            let mut dense = vec![0.0_f32; last_idx - first + 1];
            for (idx, w) in weights {
                dense[idx - first] = w;
            }
            bins.push(MelBin {
                first_fft_bin: first,
                weights: dense,
            });
        } else {
            bins.push(MelBin {
                first_fft_bin: 0,
                weights: Vec::new(),
            });
        }
    }

    bins
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fbank_output_shape_and_finite_values() {
        let fbank = KaldiFbank::new(FbankConfig::default());
        let samples: Vec<f32> = (0..16_000)
            .map(|i| 0.1 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        let feats = fbank.compute(&samples);
        assert_eq!(feats.dim(), (100, 80));
        assert!(feats.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fbank_handles_empty_and_short_inputs() {
        let fbank = KaldiFbank::new(FbankConfig::default());
        assert_eq!(fbank.compute(&[]).dim(), (0, 80));
        // 80 samples with snip_edges=false -> (80 + 80) / 160 = 1 frame, reflection-padded cleanly.
        let short = vec![0.05_f32; 80];
        let feats = fbank.compute(&short);
        assert_eq!(feats.dim(), (1, 80));
        assert!(feats.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fbank_sanitizes_nan_and_inf_and_meets_min_frame_boundaries() {
        let fbank = KaldiFbank::new(FbankConfig::default());
        let mut dirty = vec![0.1_f32; 2080];
        dirty[0] = f32::NAN;
        dirty[100] = f32::INFINITY;
        dirty[500] = f32::NEG_INFINITY;
        let feats = fbank.compute(&dirty);
        assert_eq!(feats.nrows(), 13);
        assert_eq!(feats.ncols(), 80);
        assert!(feats.iter().all(|v| v.is_finite()));

        assert_eq!(fbank.compute(&vec![0.0_f32; 1999]).nrows(), 12);
        assert_eq!(fbank.compute(&vec![0.0_f32; 2000]).nrows(), 13);
        assert_eq!(fbank.compute(&vec![0.0_f32; 2080]).nrows(), 13);
    }

    #[test]
    fn nemo_fbank_output_shape_and_per_feature_normalization() {
        let fbank = NemoFbank::new(NemoFbankConfig::default());
        let samples: Vec<f32> = (0..16_000)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.2 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.1 * (2.0 * std::f32::consts::PI * 2200.0 * t).sin()
            })
            .collect();
        let feats = fbank.compute(&samples);
        assert_eq!(feats.dim(), (101, 80));
        assert!(feats.iter().all(|v| v.is_finite()));

        // Verify per_feature normalization: each mel bin across frames has mean ~ 0 and sample std ~ 1.
        let t = feats.nrows() as f64;
        for bin in 0..80 {
            let mean = feats.column(bin).iter().map(|&v| v as f64).sum::<f64>() / t;
            assert!(mean.abs() < 1e-5, "bin {bin} mean={mean}");
            let var = feats
                .column(bin)
                .iter()
                .map(|&v| {
                    let d = v as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                / (t - 1.0);
            let std = var.sqrt();
            // Since normalized by (orig_std + 1e-5), resulting std is <= 1.0 and close to 1.0 for non-constant bins.
            assert!(
                std <= 1.0 + 1e-5 && (std == 0.0 || std > 0.99),
                "bin {bin} std={std}"
            );
        }
    }

    #[test]
    fn nemo_fbank_handles_empty_short_and_non_finite_inputs() {
        let fbank = NemoFbank::new(NemoFbankConfig::default());
        assert_eq!(fbank.compute(&[]).dim(), (0, 80));

        // Single frame (T=1): sample std denominator max(T-1, 1)=1, so normalized output is 0.0.
        let single = vec![0.1_f32; 80];
        let feats = fbank.compute(&single);
        assert_eq!(feats.dim(), (1, 80));
        assert!(feats.iter().all(|&v| v.is_finite() && v.abs() < 1e-6));

        let mut dirty = vec![0.05_f32; 320];
        dirty[0] = f32::NAN;
        dirty[100] = f32::INFINITY;
        dirty[200] = f32::NEG_INFINITY;
        let dirty_feats = fbank.compute(&dirty);
        assert_eq!(dirty_feats.dim(), (3, 80));
        assert!(dirty_feats.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn nemo_fbank_slaney_mel_and_preemphasis_and_log_floor() {
        // Slaney mel scale roundtrip and linear/log transition at 1000 Hz.
        for &freq in &[0.0_f64, 500.0, 1000.0, 4000.0, 8000.0] {
            let mel = slaney_hz_to_mel(freq);
            let roundtrip = slaney_mel_to_hz(mel);
            assert!((roundtrip - freq).abs() < 1e-9, "freq={freq}, got={roundtrip}");
        }
        assert!((slaney_hz_to_mel(1000.0) - 15.0).abs() < 1e-12);

        // Verify Slaney filterbank has 80 bins and non-empty weights covering 0..8000 Hz.
        let cfg = NemoFbankConfig {
            normalize_per_feature: false,
            ..Default::default()
        };
        let mel_bins = build_slaney_mel_bins(&cfg);
        assert_eq!(mel_bins.len(), 80);
        assert!(mel_bins.iter().all(|b| !b.weights.is_empty()));

        // Silent audio without normalization should equal ln(2^-24) everywhere.
        let fbank_no_norm = NemoFbank::new(cfg);
        let silence = vec![0.0_f32; 1600];
        let silence_feats = fbank_no_norm.compute(&silence);
        assert_eq!(silence_feats.dim(), (11, 80));
        let expected_floor = (-24.0_f32).exp2().ln();
        assert!(silence_feats
            .iter()
            .all(|&v| (v - expected_floor).abs() < 1e-5));

        // DC signal with preemph=0.97 has much lower energy in interior frames than preemph=0.0.
        let dc = vec![1.0_f32; 1600];
        let dc_preemph = fbank_no_norm.compute(&dc);
        let fbank_no_preemph = NemoFbank::new(NemoFbankConfig {
            preemph_coeff: 0.0,
            normalize_per_feature: false,
            ..Default::default()
        });
        let dc_raw = fbank_no_preemph.compute(&dc);
        // Interior frame (index 5) at bin 0 (low freq) has much less energy with preemphasis.
        assert!(dc_preemph[[5, 0]] < dc_raw[[5, 0]] - 5.0);
    }
}
