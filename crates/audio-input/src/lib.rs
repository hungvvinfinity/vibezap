use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};
use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Stateful linear resampler for converting arbitrary sample rates to 16 kHz mono f32.
#[derive(Debug, Clone)]
pub struct LinearResampler {
    src_rate: u32,
    dst_rate: u32,
    step: f64,
    pos: f64,
    buf: Vec<f32>,
}

impl LinearResampler {
    pub fn new(src_rate: u32, dst_rate: u32) -> Self {
        let src_rate = src_rate.max(1);
        let dst_rate = dst_rate.max(1);
        Self {
            src_rate,
            dst_rate,
            step: src_rate as f64 / dst_rate as f64,
            pos: 0.0,
            buf: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0.0;
        self.buf.clear();
    }

    /// Push mono `f32` samples at `src_rate` and return resampled samples at `dst_rate`.
    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if self.src_rate == self.dst_rate {
            return input.to_vec();
        }

        self.buf.extend_from_slice(input);
        let estimated_out = ((self.buf.len() as f64) / self.step).ceil() as usize + 1;
        let mut out = Vec::with_capacity(estimated_out);

        while (self.pos.floor() as usize) + 1 < self.buf.len() {
            let idx = self.pos.floor() as usize;
            let frac = (self.pos - idx as f64) as f32;
            let s0 = self.buf[idx];
            let s1 = self.buf[idx + 1];
            out.push(s0 + (s1 - s0) * frac);
            self.pos += self.step;
        }

        let consumed = (self.pos.floor() as usize).min(self.buf.len());
        if consumed > 0 {
            self.buf.drain(..consumed);
            self.pos -= consumed as f64;
        }

        out
    }
}

/// Downmix interleaved `f32` frames to mono `f32`.
pub fn downmix_f32_to_mono(data: &[f32], channels: usize) -> Vec<f32> {
    let ch = channels.max(1);
    if ch == 1 {
        return data.to_vec();
    }
    let mut mono = Vec::with_capacity(data.len() / ch);
    for frame in data.chunks_exact(ch) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push(sum / ch as f32);
    }
    mono
}

/// Downmix interleaved `i16` frames to normalized mono `f32` in `[-1.0, 1.0]`.
pub fn downmix_i16_to_mono(data: &[i16], channels: usize) -> Vec<f32> {
    let ch = channels.max(1);
    let mut mono = Vec::with_capacity(data.len() / ch);
    for frame in data.chunks_exact(ch) {
        let sum: f32 = frame.iter().map(|&s| s as f32 / 32768.0).sum();
        mono.push((sum / ch as f32).clamp(-1.0, 1.0));
    }
    mono
}

/// Downmix interleaved `u16` frames to normalized mono `f32` in `[-1.0, 1.0]`.
pub fn downmix_u16_to_mono(data: &[u16], channels: usize) -> Vec<f32> {
    let ch = channels.max(1);
    let mut mono = Vec::with_capacity(data.len() / ch);
    for frame in data.chunks_exact(ch) {
        let sum: f32 = frame.iter().map(|&s| (s as f32 / 32768.0) - 1.0).sum();
        mono.push((sum / ch as f32).clamp(-1.0, 1.0));
    }
    mono
}

/// Compute Root Mean Square (RMS) energy of a slice of audio samples.
pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

/// Synthesize a subtle, soft two-tone cue beep.
/// `start == true` plays an ascending chime (660 Hz -> 880 Hz);
/// `start == false` plays a descending chime (660 Hz -> 495 Hz).
pub fn synthesize_cue_samples(start: bool, sample_rate: u32) -> Vec<f32> {
    let sr = sample_rate.max(8_000) as f32;
    let total_dur_sec = 0.095_f32;
    let total_samples = (sr * total_dur_sec) as usize;
    let split = total_samples / 2;
    let amplitude = 0.12_f32;

    let (f1, f2) = if start {
        (660.0_f32, 880.0_f32)
    } else {
        (660.0_f32, 495.0_f32)
    };

    let mut out = Vec::with_capacity(total_samples);
    let mut phase = 0.0_f32;

    for i in 0..total_samples {
        let freq = if i < split { f1 } else { f2 };
        phase += 2.0 * PI * freq / sr;
        // Smooth raised-cosine (Hann) envelope across the whole chime
        let t = i as f32 / (total_samples.saturating_sub(1).max(1)) as f32;
        let env = 0.5 * (1.0 - (2.0 * PI * t).cos());
        out.push(phase.sin() * amplitude * env);
    }

    out
}

/// Captures 16 kHz mono `f32` audio via `cpal` with linear resampling and live RMS metering.
pub struct AudioRecorder {
    samples: Arc<Mutex<Vec<f32>>>,
    rms_bits: Arc<AtomicU32>,
    is_recording: Arc<AtomicBool>,
    stop_tx: Option<mpsc::Sender<()>>,
    worker: Option<JoinHandle<()>>,
}

impl AudioRecorder {
    pub fn new() -> Result<Self> {
        Ok(Self {
            samples: Arc::new(Mutex::new(Vec::new())),
            rms_bits: Arc::new(AtomicU32::new(0.0_f32.to_bits())),
            is_recording: Arc::new(AtomicBool::new(false)),
            stop_tx: None,
            worker: None,
        })
    }

    /// Start capturing audio from the default input device.
    pub fn start(&mut self) -> Result<()> {
        if self.is_recording.load(Ordering::SeqCst) {
            return Ok(());
        }
        if let Some(old_handle) = self.worker.take() {
            let _ = old_handle.join();
        }
        self.stop_tx = None;

        if let Ok(mut buf) = self.samples.lock() {
            buf.clear();
        }
        self.rms_bits.store(0.0_f32.to_bits(), Ordering::SeqCst);

        let samples_ref = Arc::clone(&self.samples);
        let rms_ref = Arc::clone(&self.rms_bits);
        let recording_flag = Arc::clone(&self.is_recording);

        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<()>>(1);
        let (stop_tx, stop_rx) = mpsc::channel::<()>();

        let handle = thread::Builder::new()
            .name("voxtype-audio-capture".into())
            .spawn(move || {
                if let Err(err) = run_capture_loop(samples_ref, rms_ref, &ready_tx, stop_rx) {
                    let _ = ready_tx.send(Err(err));
                }
                recording_flag.store(false, Ordering::SeqCst);
            })
            .context("failed to spawn audio capture thread")?;

        match ready_rx.recv() {
            Ok(Ok(())) => {
                self.is_recording.store(true, Ordering::SeqCst);
                self.stop_tx = Some(stop_tx);
                self.worker = Some(handle);
                Ok(())
            }
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err(anyhow!("audio capture thread exited unexpectedly during startup"))
            }
        }
    }

    /// Stop capturing and return all recorded 16 kHz mono `f32` samples.
    pub fn stop(&mut self) -> Vec<f32> {
        self.is_recording.store(false, Ordering::SeqCst);
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        self.rms_bits.store(0.0_f32.to_bits(), Ordering::SeqCst);

        match self.samples.lock() {
            Ok(mut buf) => std::mem::take(&mut *buf),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        }
    }

    /// Current RMS level of the most recently captured audio chunk.
    pub fn current_rms(&self) -> f32 {
        f32::from_bits(self.rms_bits.load(Ordering::Relaxed))
    }

    /// Play a subtle soft synthesized audio cue (`true` = start, `false` = stop).
    /// Runs asynchronously on a short-lived thread and logs (never panics) if no output device is available.
    pub fn play_cue(&self, start: bool) {
        let _ = thread::Builder::new()
            .name("voxtype-audio-cue".into())
            .spawn(move || {
                if let Err(err) = play_cue_blocking(start) {
                    log::debug!("Audio cue playback skipped: {err:#}");
                }
            });
    }
}

impl Drop for AudioRecorder {
    fn drop(&mut self) {
        if self.stop_tx.is_some() || self.worker.is_some() {
            let _ = self.stop();
        }
    }
}

fn select_input_config(device: &cpal::Device) -> Result<cpal::SupportedStreamConfig> {
    // Prefer a 16 kHz mono config if the device natively advertises it.
    if let Ok(configs) = device.supported_input_configs() {
        for range in configs {
            if range.channels() == 1
                && range.min_sample_rate().0 <= TARGET_SAMPLE_RATE
                && range.max_sample_rate().0 >= TARGET_SAMPLE_RATE
                && range.sample_format() == SampleFormat::F32
            {
                return Ok(range.with_sample_rate(cpal::SampleRate(TARGET_SAMPLE_RATE)));
            }
        }
    }

    device
        .default_input_config()
        .context("failed to query default input device configuration")
}

fn push_mono_samples(
    resampler: &Mutex<LinearResampler>,
    rms_bits: &AtomicU32,
    samples_out: &Mutex<Vec<f32>>,
    mono: Vec<f32>,
) {
    if mono.is_empty() {
        return;
    }
    let resampled = if let Ok(mut r) = resampler.lock() {
        r.process(&mono)
    } else {
        return;
    };
    if resampled.is_empty() {
        return;
    }
    let rms = compute_rms(&resampled);
    rms_bits.store(rms.to_bits(), Ordering::Relaxed);
    if let Ok(mut buf) = samples_out.lock() {
        buf.extend_from_slice(&resampled);
    }
}

fn run_capture_loop(
    samples_out: Arc<Mutex<Vec<f32>>>,
    rms_bits: Arc<AtomicU32>,
    ready_tx: &mpsc::SyncSender<Result<()>>,
    stop_rx: mpsc::Receiver<()>,
) -> Result<()> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| anyhow!("no default audio input device found"))?;

    let supported_cfg = select_input_config(&device)?;
    let sample_format = supported_cfg.sample_format();
    let stream_cfg: StreamConfig = supported_cfg.into();
    let src_rate = stream_cfg.sample_rate.0;
    let channels = stream_cfg.channels as usize;

    log::info!(
        "Starting audio capture: device={}, rate={}Hz, channels={}, format={:?}",
        device.name().unwrap_or_else(|_| "unknown".into()),
        src_rate,
        channels,
        sample_format
    );

    let resampler = Arc::new(Mutex::new(LinearResampler::new(
        src_rate,
        TARGET_SAMPLE_RATE,
    )));

    let err_fn = |err| {
        log::error!("Audio input stream error: {err}");
    };

    let stream = match sample_format {
        SampleFormat::F32 => device.build_input_stream(
            &stream_cfg,
            move |data: &[f32], _| {
                push_mono_samples(
                    &resampler,
                    &rms_bits,
                    &samples_out,
                    downmix_f32_to_mono(data, channels),
                );
            },
            err_fn,
            None,
        )?,
        SampleFormat::I16 => device.build_input_stream(
            &stream_cfg,
            move |data: &[i16], _| {
                push_mono_samples(
                    &resampler,
                    &rms_bits,
                    &samples_out,
                    downmix_i16_to_mono(data, channels),
                );
            },
            err_fn,
            None,
        )?,
        SampleFormat::U16 => device.build_input_stream(
            &stream_cfg,
            move |data: &[u16], _| {
                push_mono_samples(
                    &resampler,
                    &rms_bits,
                    &samples_out,
                    downmix_u16_to_mono(data, channels),
                );
            },
            err_fn,
            None,
        )?,
        other => {
            return Err(anyhow!("unsupported input sample format: {other:?}"));
        }
    };

    stream.play().context("failed to start audio input stream")?;
    let _ = ready_tx.send(Ok(()));

    // Wait until stop() signals us to tear down the stream.
    let _ = stop_rx.recv();
    drop(stream);
    Ok(())
}

fn play_cue_blocking(start: bool) -> Result<()> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| anyhow!("no default audio output device"))?;
    let supported_cfg = device
        .default_output_config()
        .context("failed to query default output config")?;
    let sample_format = supported_cfg.sample_format();
    let stream_cfg: StreamConfig = supported_cfg.into();
    let sample_rate = stream_cfg.sample_rate.0;
    let channels = stream_cfg.channels as usize;

    let cue_mono = synthesize_cue_samples(start, sample_rate);
    let total_frames = cue_mono.len();
    let cursor = Arc::new(AtomicUsize::new(0));
    let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);

    let err_fn = |err| {
        log::debug!("Audio cue output stream error: {err}");
    };

    let stream = match sample_format {
        SampleFormat::F32 => {
            let cursor = Arc::clone(&cursor);
            let done_tx = done_tx.clone();
            device.build_output_stream(
                &stream_cfg,
                move |out: &mut [f32], _| {
                    let mut idx = cursor.load(Ordering::Relaxed);
                    for frame in out.chunks_exact_mut(channels) {
                        let sample = if idx < total_frames {
                            let s = cue_mono[idx];
                            idx += 1;
                            s
                        } else {
                            0.0
                        };
                        frame.fill(sample);
                    }
                    cursor.store(idx, Ordering::Relaxed);
                    if idx >= total_frames {
                        let _ = done_tx.try_send(());
                    }
                },
                err_fn,
                None,
            )?
        }
        SampleFormat::I16 => {
            let cursor = Arc::clone(&cursor);
            let done_tx = done_tx.clone();
            device.build_output_stream(
                &stream_cfg,
                move |out: &mut [i16], _| {
                    let mut idx = cursor.load(Ordering::Relaxed);
                    for frame in out.chunks_exact_mut(channels) {
                        let sample = if idx < total_frames {
                            let s = (cue_mono[idx] * 32767.0).clamp(-32768.0, 32767.0) as i16;
                            idx += 1;
                            s
                        } else {
                            0
                        };
                        frame.fill(sample);
                    }
                    cursor.store(idx, Ordering::Relaxed);
                    if idx >= total_frames {
                        let _ = done_tx.try_send(());
                    }
                },
                err_fn,
                None,
            )?
        }
        SampleFormat::U16 => {
            let cursor = Arc::clone(&cursor);
            let done_tx = done_tx.clone();
            device.build_output_stream(
                &stream_cfg,
                move |out: &mut [u16], _| {
                    let mut idx = cursor.load(Ordering::Relaxed);
                    for frame in out.chunks_exact_mut(channels) {
                        let sample = if idx < total_frames {
                            let s = ((cue_mono[idx] + 1.0) * 32767.5).clamp(0.0, 65535.0) as u16;
                            idx += 1;
                            s
                        } else {
                            32768
                        };
                        frame.fill(sample);
                    }
                    cursor.store(idx, Ordering::Relaxed);
                    if idx >= total_frames {
                        let _ = done_tx.try_send(());
                    }
                },
                err_fn,
                None,
            )?
        }
        other => return Err(anyhow!("unsupported output sample format: {other:?}")),
    };

    stream.play()?;
    let _ = done_rx.recv_timeout(std::time::Duration::from_millis(250));
    thread::sleep(std::time::Duration::from_millis(20));
    drop(stream);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampler_48k_to_16k_produces_expected_length_and_continuity() {
        let mut resampler = LinearResampler::new(48_000, TARGET_SAMPLE_RATE);
        // 480 samples at 48 kHz = 10 ms -> ~160 samples at 16 kHz
        let input: Vec<f32> = (0..480).map(|i| i as f32 / 480.0).collect();
        let mut out = resampler.process(&input[..200]);
        out.extend(resampler.process(&input[200..]));
        // Last sample boundary leaves 1-sample lookahead, so 159 or 160 samples
        assert!((159..=160).contains(&out.len()), "got len {}", out.len());
        // Monotonically increasing
        for w in out.windows(2) {
            assert!(w[1] >= w[0]);
        }
    }

    #[test]
    fn resampler_passthrough_at_16k() {
        let mut resampler = LinearResampler::new(16_000, TARGET_SAMPLE_RATE);
        let input = vec![0.1, -0.2, 0.3, -0.4];
        let out = resampler.process(&input);
        assert_eq!(out, input);
    }

    #[test]
    fn downmix_stereo_to_mono() {
        let stereo = vec![0.2, 0.6, -0.4, 0.4];
        let mono = downmix_f32_to_mono(&stereo, 2);
        assert_eq!(mono.len(), 2);
        assert!((mono[0] - 0.4).abs() < 1e-6);
        assert!((mono[1] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn rms_of_silence_and_constant() {
        assert_eq!(compute_rms(&[]), 0.0);
        assert_eq!(compute_rms(&[0.0, 0.0, 0.0]), 0.0);
        assert!((compute_rms(&[0.5, -0.5, 0.5, -0.5]) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn cue_samples_are_soft_and_bounded() {
        let start_cue = synthesize_cue_samples(true, 48_000);
        let stop_cue = synthesize_cue_samples(false, 48_000);
        assert!(!start_cue.is_empty());
        assert_eq!(start_cue.len(), stop_cue.len());
        assert!(start_cue.iter().all(|&s| s.abs() <= 0.13));
        assert!(stop_cue.iter().all(|&s| s.abs() <= 0.13));
    }

    #[test]
    fn recorder_initial_state() {
        let mut rec = AudioRecorder::new().unwrap();
        assert_eq!(rec.current_rms(), 0.0);
        assert!(rec.stop().is_empty());
    }
}
