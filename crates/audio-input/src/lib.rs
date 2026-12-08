use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};
use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const TARGET_SAMPLE_RATE: u32 = 16_000;
const CAPTURE_START_TIMEOUT: Duration = Duration::from_secs(5);
const CAPTURE_STOP_TIMEOUT: Duration = Duration::from_secs(2);
const CUE_QUEUE_CAPACITY: usize = 4;

static CUE_WORKER: Mutex<Option<mpsc::SyncSender<bool>>> = Mutex::new(None);
static CUE_PLAY_LOCK: Mutex<()> = Mutex::new(());

#[inline]
fn sanitize_f32(s: f32) -> f32 {
    if s.is_finite() {
        s
    } else {
        0.0
    }
}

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
        return data.iter().copied().map(sanitize_f32).collect();
    }
    let mut mono = Vec::with_capacity(data.len() / ch);
    for frame in data.chunks_exact(ch) {
        let sum: f32 = frame.iter().copied().map(sanitize_f32).sum();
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

/// Downmix interleaved `i32` frames to normalized mono `f32` in `[-1.0, 1.0]`.
pub fn downmix_i32_to_mono(data: &[i32], channels: usize) -> Vec<f32> {
    let ch = channels.max(1);
    let mut mono = Vec::with_capacity(data.len() / ch);
    for frame in data.chunks_exact(ch) {
        let sum: f64 = frame.iter().map(|&s| s as f64 / 2_147_483_648.0).sum();
        mono.push(((sum / ch as f64) as f32).clamp(-1.0, 1.0));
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
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = sanitize_f32(s) as f64;
            v * v
        })
        .sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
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
    done_signal: Option<Arc<(Mutex<bool>, Condvar)>>,
    worker: Option<JoinHandle<()>>,
}

struct CaptureThreadGuard {
    recording_flag: Arc<AtomicBool>,
    done_signal: Arc<(Mutex<bool>, Condvar)>,
}

impl Drop for CaptureThreadGuard {
    fn drop(&mut self) {
        self.recording_flag.store(false, Ordering::SeqCst);
        self.done_signal.0.clear_poison();
        if let Ok(mut done) = self.done_signal.0.lock() {
            *done = true;
        }
        self.done_signal.1.notify_all();
    }
}

pub(crate) fn teardown_worker(
    stop_tx: Option<mpsc::Sender<()>>,
    done_signal: Option<Arc<(Mutex<bool>, Condvar)>>,
    worker: Option<JoinHandle<()>>,
    timeout: Duration,
) -> bool {
    if let Some(tx) = stop_tx {
        let _ = tx.send(());
    }
    let Some(handle) = worker else {
        return true;
    };
    if let Some(signal) = done_signal {
        signal.0.clear_poison();
        let mut guard = signal.0.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = Instant::now() + timeout;
        while !*guard {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let (next_guard, wait_res) = signal
                .1
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
            if wait_res.timed_out() {
                break;
            }
        }
        if *guard {
            drop(guard);
            let _ = handle.join();
            true
        } else {
            log::warn!(
                "Audio capture worker did not exit within {:?}; detaching",
                timeout
            );
            false
        }
    } else {
        let _ = handle.join();
        true
    }
}

impl AudioRecorder {
    pub fn new() -> Result<Self> {
        Ok(Self {
            samples: Arc::new(Mutex::new(Vec::new())),
            rms_bits: Arc::new(AtomicU32::new(0.0_f32.to_bits())),
            is_recording: Arc::new(AtomicBool::new(false)),
            stop_tx: None,
            done_signal: None,
            worker: None,
        })
    }

    /// Start capturing audio from the default input device.
    pub fn start(&mut self) -> Result<()> {
        if self.is_recording.load(Ordering::SeqCst) {
            return Ok(());
        }
        teardown_worker(
            self.stop_tx.take(),
            self.done_signal.take(),
            self.worker.take(),
            CAPTURE_STOP_TIMEOUT,
        );

        self.samples.clear_poison();
        match self.samples.lock() {
            Ok(mut buf) => buf.clear(),
            Err(poisoned) => poisoned.into_inner().clear(),
        }
        self.rms_bits.store(0.0_f32.to_bits(), Ordering::SeqCst);

        let samples_ref = Arc::clone(&self.samples);
        let rms_ref = Arc::clone(&self.rms_bits);
        let recording_flag = Arc::clone(&self.is_recording);

        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<()>>(1);
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let done_signal = Arc::new((Mutex::new(false), Condvar::new()));
        let done_signal_worker = Arc::clone(&done_signal);

        let handle = thread::Builder::new()
            .name("vibezap-audio-capture".into())
            .spawn(move || {
                let _guard = CaptureThreadGuard {
                    recording_flag,
                    done_signal: done_signal_worker,
                };
                if let Err(err) = run_capture_loop(samples_ref, rms_ref, &ready_tx, stop_rx) {
                    let _ = ready_tx.try_send(Err(err));
                }
            })
            .context("failed to spawn audio capture thread")?;

        match ready_rx.recv_timeout(CAPTURE_START_TIMEOUT) {
            Ok(Ok(())) => {
                self.is_recording.store(true, Ordering::SeqCst);
                self.stop_tx = Some(stop_tx);
                self.done_signal = Some(done_signal);
                self.worker = Some(handle);
                Ok(())
            }
            Ok(Err(err)) => {
                teardown_worker(
                    Some(stop_tx),
                    Some(done_signal),
                    Some(handle),
                    CAPTURE_STOP_TIMEOUT,
                );
                Err(err)
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                teardown_worker(
                    Some(stop_tx),
                    Some(done_signal),
                    Some(handle),
                    CAPTURE_STOP_TIMEOUT,
                );
                Err(anyhow!(
                    "timed out after {:?} waiting for audio capture stream startup",
                    CAPTURE_START_TIMEOUT
                ))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                teardown_worker(
                    Some(stop_tx),
                    Some(done_signal),
                    Some(handle),
                    CAPTURE_STOP_TIMEOUT,
                );
                Err(anyhow!("audio capture thread exited unexpectedly during startup"))
            }
        }
    }

    /// Stop capturing and return all recorded 16 kHz mono `f32` samples.
    pub fn stop(&mut self) -> Vec<f32> {
        self.is_recording.store(false, Ordering::SeqCst);
        teardown_worker(
            self.stop_tx.take(),
            self.done_signal.take(),
            self.worker.take(),
            CAPTURE_STOP_TIMEOUT,
        );
        self.rms_bits.store(0.0_f32.to_bits(), Ordering::SeqCst);

        let taken = match self.samples.lock() {
            Ok(mut buf) => std::mem::take(&mut *buf),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        };
        self.samples.clear_poison();
        taken
    }

    /// Current RMS level of the most recently captured audio chunk.
    pub fn current_rms(&self) -> f32 {
        f32::from_bits(self.rms_bits.load(Ordering::Relaxed))
    }

    /// Play a subtle soft synthesized audio cue (`true` = start, `false` = stop).
    /// Dispatches to a single serialized background worker and logs (never panics) if no output device is available.
    pub fn play_cue(&self, start: bool) {
        enqueue_cue(start);
    }
}

fn enqueue_cue(start: bool) {
    CUE_WORKER.clear_poison();
    let mut guard = CUE_WORKER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(tx) = guard.as_ref() {
        match tx.try_send(start) {
            Ok(()) => return,
            Err(mpsc::TrySendError::Full(_)) => {
                log::debug!("Audio cue queue full; dropping rapid cue");
                return;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                *guard = None;
            }
        }
    }

    let (tx, rx) = mpsc::sync_channel::<bool>(CUE_QUEUE_CAPACITY);
    match thread::Builder::new()
        .name("vibezap-audio-cue".into())
        .spawn(move || {
            while let Ok(cue_start) = rx.recv() {
                if let Err(err) = play_cue_blocking(cue_start) {
                    log::debug!("Audio cue playback skipped: {err:#}");
                }
            }
        }) {
        Ok(_) => {
            let _ = tx.try_send(start);
            *guard = Some(tx);
        }
        Err(err) => {
            log::debug!("Failed to spawn audio cue worker: {err}");
        }
    }
}

impl Drop for AudioRecorder {
    fn drop(&mut self) {
        if self.stop_tx.is_some() || self.done_signal.is_some() || self.worker.is_some() {
            let _ = self.stop();
        }
    }
}

enum SelectedInputConfig {
    Preferred16kMono(cpal::SupportedStreamConfig),
    Default(cpal::SupportedStreamConfig),
}

fn select_input_config(device: &cpal::Device) -> Result<SelectedInputConfig> {
    // Prefer a 16 kHz mono config if the device natively advertises it.
    if let Ok(configs) = device.supported_input_configs() {
        for range in configs {
            if range.channels() == 1
                && range.min_sample_rate().0 <= TARGET_SAMPLE_RATE
                && range.max_sample_rate().0 >= TARGET_SAMPLE_RATE
                && matches!(
                    range.sample_format(),
                    SampleFormat::F32 | SampleFormat::I16 | SampleFormat::I32 | SampleFormat::U16
                )
            {
                return Ok(SelectedInputConfig::Preferred16kMono(
                    range.with_sample_rate(cpal::SampleRate(TARGET_SAMPLE_RATE)),
                ));
            }
        }
    }

    let default_cfg = device
        .default_input_config()
        .context("failed to query default input device configuration")?;
    Ok(SelectedInputConfig::Default(default_cfg))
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

fn build_and_play_input_stream(
    device: &cpal::Device,
    supported_cfg: &cpal::SupportedStreamConfig,
    samples_out: &Arc<Mutex<Vec<f32>>>,
    rms_bits: &Arc<AtomicU32>,
) -> Result<cpal::Stream> {
    let sample_format = supported_cfg.sample_format();
    let stream_cfg: StreamConfig = supported_cfg.clone().into();
    let src_rate = stream_cfg.sample_rate.0.max(1);
    let channels = (stream_cfg.channels as usize).max(1);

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
    let samples_out = Arc::clone(samples_out);
    let rms_bits = Arc::clone(rms_bits);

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
        SampleFormat::I32 => device.build_input_stream(
            &stream_cfg,
            move |data: &[i32], _| {
                push_mono_samples(
                    &resampler,
                    &rms_bits,
                    &samples_out,
                    downmix_i32_to_mono(data, channels),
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
    Ok(stream)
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

    let stream = match select_input_config(&device)? {
        SelectedInputConfig::Preferred16kMono(cfg) => {
            match build_and_play_input_stream(&device, &cfg, &samples_out, &rms_bits) {
                Ok(stream) => stream,
                Err(err) => {
                    log::warn!(
                        "Preferred 16 kHz mono input config failed ({err:#}); falling back to default_input_config()"
                    );
                    let default_cfg = device
                        .default_input_config()
                        .context("failed to query default input device configuration")?;
                    build_and_play_input_stream(&device, &default_cfg, &samples_out, &rms_bits)?
                }
            }
        }
        SelectedInputConfig::Default(default_cfg) => {
            build_and_play_input_stream(&device, &default_cfg, &samples_out, &rms_bits)?
        }
    };

    let _ = ready_tx.try_send(Ok(()));

    // Wait until stop() signals us to tear down the stream.
    let _ = stop_rx.recv();
    drop(stream);
    Ok(())
}

fn build_cue_output_stream<T, F>(
    device: &cpal::Device,
    stream_cfg: &StreamConfig,
    cue_mono: Vec<f32>,
    channels: usize,
    done_tx: mpsc::SyncSender<()>,
    silence: T,
    convert: F,
) -> Result<cpal::Stream>
where
    T: cpal::SizedSample + Copy + Send + 'static,
    F: Fn(f32) -> T + Send + 'static,
{
    let total_frames = cue_mono.len();
    let cursor = Arc::new(AtomicUsize::new(0));
    let ch = channels.max(1);

    let stream = device.build_output_stream(
        stream_cfg,
        move |out: &mut [T], _| {
            let mut idx = cursor.load(Ordering::Relaxed);
            for frame in out.chunks_exact_mut(ch) {
                let sample = if idx < total_frames {
                    let s = convert(cue_mono[idx]);
                    idx += 1;
                    s
                } else {
                    silence
                };
                frame.fill(sample);
            }
            cursor.store(idx, Ordering::Relaxed);
            if idx >= total_frames {
                let _ = done_tx.try_send(());
            }
        },
        |err| {
            log::debug!("Audio cue output stream error: {err}");
        },
        None,
    )?;
    Ok(stream)
}

fn play_cue_blocking(start: bool) -> Result<()> {
    CUE_PLAY_LOCK.clear_poison();
    let _cue_guard = CUE_PLAY_LOCK.lock().unwrap_or_else(|e| e.into_inner());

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
    let channels = (stream_cfg.channels as usize).max(1);

    let cue_mono = synthesize_cue_samples(start, sample_rate);
    let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);

    let stream = match sample_format {
        SampleFormat::F32 => build_cue_output_stream(
            &device,
            &stream_cfg,
            cue_mono,
            channels,
            done_tx,
            0.0_f32,
            |s| s,
        )?,
        SampleFormat::I16 => build_cue_output_stream(
            &device,
            &stream_cfg,
            cue_mono,
            channels,
            done_tx,
            0_i16,
            |s| (s * 32767.0).clamp(-32768.0, 32767.0) as i16,
        )?,
        SampleFormat::I32 => build_cue_output_stream(
            &device,
            &stream_cfg,
            cue_mono,
            channels,
            done_tx,
            0_i32,
            |s| ((s as f64) * 2_147_483_647.0).clamp(-2_147_483_648.0, 2_147_483_647.0) as i32,
        )?,
        SampleFormat::U16 => build_cue_output_stream(
            &device,
            &stream_cfg,
            cue_mono,
            channels,
            done_tx,
            32768_u16,
            |s| ((s + 1.0) * 32767.5).clamp(0.0, 65535.0) as u16,
        )?,
        other => return Err(anyhow!("unsupported output sample format: {other:?}")),
    };

    stream.play()?;
    let _ = done_rx.recv_timeout(Duration::from_millis(250));
    thread::sleep(Duration::from_millis(20));
    drop(stream);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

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
    fn downmix_i32_and_zero_channels_and_nonfinite() {
        let i32_stereo = vec![i32::MAX, i32::MAX, i32::MIN, i32::MIN, i32::MAX, i32::MIN];
        let mono = downmix_i32_to_mono(&i32_stereo, 2);
        assert_eq!(mono.len(), 3);
        assert!((mono[0] - 1.0).abs() < 1e-6);
        assert!((mono[1] + 1.0).abs() < 1e-6);
        assert!(mono[2].abs() < 1e-6);

        // channels == 0 must not panic
        assert_eq!(downmix_i32_to_mono(&[0, i32::MAX], 0).len(), 2);
        assert_eq!(downmix_f32_to_mono(&[f32::NAN, f32::INFINITY, 0.5], 0), vec![0.0, 0.0, 0.5]);
        assert_eq!(downmix_f32_to_mono(&[f32::NAN, 0.8], 2), vec![0.4]);
    }

    #[test]
    fn rms_of_silence_and_constant() {
        assert_eq!(compute_rms(&[]), 0.0);
        assert_eq!(compute_rms(&[0.0, 0.0, 0.0]), 0.0);
        assert!((compute_rms(&[0.5, -0.5, 0.5, -0.5]) - 0.5).abs() < 1e-6);
        assert_eq!(compute_rms(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]), 0.0);
        assert!((compute_rms(&[0.5, f32::NAN]) - (0.25_f32 / 2.0).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn cue_samples_are_soft_and_bounded() {
        let start_cue = synthesize_cue_samples(true, 48_000);
        let stop_cue = synthesize_cue_samples(false, 48_000);
        let zero_sr_cue = synthesize_cue_samples(true, 0);
        assert!(!start_cue.is_empty());
        assert!(!zero_sr_cue.is_empty());
        assert_eq!(start_cue.len(), stop_cue.len());
        assert!(start_cue.iter().all(|&s| s.abs() <= 0.13 && s.is_finite()));
        assert!(stop_cue.iter().all(|&s| s.abs() <= 0.13 && s.is_finite()));
    }

    #[test]
    fn recorder_initial_state() {
        let mut rec = AudioRecorder::new().unwrap();
        assert_eq!(rec.current_rms(), 0.0);
        assert!(rec.stop().is_empty());
    }

    #[test]
    fn samples_mutex_recovers_from_poison_on_start_and_stop() {
        let mut rec = AudioRecorder::new().unwrap();
        let samples_ref = Arc::clone(&rec.samples);
        let _ = thread::spawn(move || {
            let mut guard = samples_ref.lock().unwrap();
            guard.push(0.25);
            panic!("simulated callback panic");
        })
        .join();

        assert!(rec.samples.is_poisoned());
        // stop() recovers poisoned samples and clears poison
        let taken = rec.stop();
        assert_eq!(taken, vec![0.25]);
        assert!(!rec.samples.is_poisoned());

        // Poison again and verify start() clears poison regardless of device availability
        let samples_ref = Arc::clone(&rec.samples);
        let _ = thread::spawn(move || {
            let mut guard = samples_ref.lock().unwrap();
            guard.push(0.75);
            panic!("simulated panic before start");
        })
        .join();
        assert!(rec.samples.is_poisoned());
        let _ = rec.start();
        assert!(!rec.samples.is_poisoned());
        let _ = rec.stop();
    }

    #[test]
    fn bounded_teardown_joins_clean_worker_and_detaches_hung_worker() {
        // Clean worker exits quickly
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let done_signal = Arc::new((Mutex::new(false), Condvar::new()));
        let done_signal_worker = Arc::clone(&done_signal);
        let flag = Arc::new(AtomicBool::new(true));
        let flag_clone = Arc::clone(&flag);
        let handle = thread::spawn(move || {
            let _guard = CaptureThreadGuard {
                recording_flag: flag_clone,
                done_signal: done_signal_worker,
            };
            let _ = stop_rx.recv();
        });
        let joined = teardown_worker(
            Some(stop_tx),
            Some(done_signal),
            Some(handle),
            Duration::from_millis(500),
        );
        assert!(joined);
        assert!(!flag.load(Ordering::SeqCst));

        // Hung worker ignores stop_rx and sleeps beyond timeout
        let (stop_tx, _stop_rx) = mpsc::channel::<()>();
        let done_signal = Arc::new((Mutex::new(false), Condvar::new()));
        let done_signal_worker = Arc::clone(&done_signal);
        let flag = Arc::new(AtomicBool::new(true));
        let flag_clone = Arc::clone(&flag);
        let handle = thread::spawn(move || {
            let _guard = CaptureThreadGuard {
                recording_flag: flag_clone,
                done_signal: done_signal_worker,
            };
            thread::sleep(Duration::from_millis(300));
        });
        let t0 = Instant::now();
        let joined = teardown_worker(
            Some(stop_tx),
            Some(done_signal),
            Some(handle),
            Duration::from_millis(50),
        );
        assert!(!joined);
        assert!(t0.elapsed() < Duration::from_millis(250));
    }

    #[test]
    fn recorder_repeated_start_stop_cycles_are_bounded_and_safe() {
        let mut rec = AudioRecorder::new().unwrap();
        for i in 0..10 {
            let start_res = rec.start();
            // Whether an audio device exists or not, start() must not panic or hang,
            // and stop() must cleanly reset state.
            if start_res.is_ok() {
                rec.play_cue(i % 2 == 0);
                thread::sleep(Duration::from_millis(10));
            }
            let _samples = rec.stop();
            assert_eq!(rec.current_rms(), 0.0);
            assert!(!rec.is_recording.load(Ordering::SeqCst));
        }
    }

    #[test]
    fn cue_concurrency_and_rapid_cycles_do_not_panic_or_hang() {
        let rec = Arc::new(AudioRecorder::new().unwrap());
        let mut handles = Vec::new();
        for t in 0..8 {
            let rec = Arc::clone(&rec);
            handles.push(thread::spawn(move || {
                for i in 0..15 {
                    rec.play_cue((t + i) % 2 == 0);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        // Verify CUE_PLAY_LOCK serializes direct calls too
        let active = Arc::new(AtomicUsize::new(0));
        let max_concurrent = Arc::new(AtomicUsize::new(0));
        let mut direct_handles = Vec::new();
        for i in 0..6 {
            let active = Arc::clone(&active);
            let max_concurrent = Arc::clone(&max_concurrent);
            direct_handles.push(thread::spawn(move || {
                CUE_PLAY_LOCK.clear_poison();
                let _guard = CUE_PLAY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                let prev = active.fetch_add(1, Ordering::SeqCst);
                max_concurrent.fetch_max(prev + 1, Ordering::SeqCst);
                thread::sleep(Duration::from_millis(if i % 2 == 0 { 3 } else { 2 }));
                active.fetch_sub(1, Ordering::SeqCst);
            }));
        }
        for h in direct_handles {
            h.join().unwrap();
        }
        assert_eq!(max_concurrent.load(Ordering::SeqCst), 1);
    }
}
