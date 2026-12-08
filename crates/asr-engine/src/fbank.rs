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
}
