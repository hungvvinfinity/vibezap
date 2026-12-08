//! CPU-only, zero-CMake Rust ASR engine supporting Vietnamese and English Zipformer RNN-T models.

pub mod decoder;
pub mod fbank;
pub mod models;
pub mod vad;

use anyhow::{bail, Context, Result};
use core_types::Language;
use ort::environment::Environment;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::decoder::{TransducerModel, MIN_ENCODER_FRAMES};
use crate::fbank::{FbankConfig, KaldiFbank};
use crate::vad::{trim_silence, VadConfig};
use std::borrow::Cow;

pub(crate) const MAX_CHUNK_SAMPLES: usize = 25 * 16_000;
pub(crate) const MIN_CHUNK_SAMPLES: usize = 2_080;
pub(crate) const MIN_AUDIBLE_TAIL_SAMPLES: usize = 800;

static SHARED_ORT_ENV: OnceLock<Environment> = OnceLock::new();

fn resolve_ort_dylib_path() -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("libonnxruntime.so");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let system_candidate = PathBuf::from("/usr/lib/vibezap/libonnxruntime.so");
    if system_candidate.is_file() {
        return Some(system_candidate);
    }
    let dev_candidate = PathBuf::from("target/ort/libonnxruntime.so");
    if dev_candidate.is_file() {
        return Some(dev_candidate);
    }
    let workspace_candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/ort/libonnxruntime.so");
    if workspace_candidate.is_file() {
        return Some(workspace_candidate);
    }
    None
}

fn shared_ort_env() -> Result<Environment> {
    if let Some(env) = SHARED_ORT_ENV.get() {
        return Ok(env.clone());
    }
    let builder = if let Some(dylib_path) = resolve_ort_dylib_path() {
        ort::init_from(&dylib_path).with_context(|| {
            format!(
                "failed to load ONNX Runtime shared library from {}",
                dylib_path.display()
            )
        })?
    } else {
        ort::init()
    };
    let env = builder
        .with_name("vibezap-asr")
        .build()
        .context("failed to initialize ONNX Runtime environment")?;
    let _ = SHARED_ORT_ENV.set(env.clone());
    Ok(SHARED_ORT_ENV.get().cloned().unwrap_or(env))
}

/// CPU-only offline ASR engine backed by ONNX Runtime Zipformer RNN-T models.
pub struct AsrEngine {
    model_dir: PathBuf,
    ort_env: Environment,
    fbank: KaldiFbank,
    vad_config: VadConfig,
    vad_enabled: bool,
    intra_threads: usize,
    loaded: HashMap<Language, TransducerModel>,
}

impl AsrEngine {
    /// Creates an `AsrEngine` bound to `model_dir`.
    ///
    /// Succeeds even before models are downloaded so callers can check [`AsrEngine::models_ready`]
    /// and invoke [`AsrEngine::ensure_models`] afterward.
    pub fn new(model_dir: &Path) -> Result<Self> {
        let ort_env = shared_ort_env()?;
        let intra_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(2);

        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            ort_env,
            fbank: KaldiFbank::new(FbankConfig::default()),
            vad_config: VadConfig::default(),
            vad_enabled: true,
            intra_threads,
            loaded: HashMap::new(),
        })
    }

    /// Returns `true` when all required model files for Vietnamese and English are present.
    pub fn models_ready(&self) -> bool {
        models::all_models_ready(&self.model_dir)
    }

    /// Downloads any missing Vietnamese and English model files into `model_dir`.
    pub fn ensure_models(model_dir: &Path, on_progress: impl FnMut(&str, f32)) -> Result<()> {
        models::ensure_models(model_dir, on_progress)
    }

    /// Enables or disables energy-based VAD silence trimming before feature extraction.
    pub fn set_vad_enabled(&mut self, enabled: bool) {
        self.vad_enabled = enabled;
    }

    /// Transcribes mono 16 kHz `f32` audio samples (normalized in `[-1.0, 1.0]`) for `lang`.
    pub fn transcribe(&mut self, samples_16k: &[f32], lang: Language) -> Result<String> {
        if samples_16k.is_empty() {
            return Ok(String::new());
        }

        let trimmed;
        let audio: &[f32] = if self.vad_enabled {
            trimmed = trim_silence(samples_16k, &self.vad_config);
            if trimmed.is_empty() {
                return Ok(String::new());
            }
            &trimmed
        } else {
            samples_16k
        };

        let chunks = prepare_asr_chunks(audio);
        if chunks.is_empty() {
            return Ok(String::new());
        }

        self.ensure_loaded(lang)?;
        let mut parts: Vec<String> = Vec::new();
        for chunk in chunks {
            let features = self.fbank.compute(&chunk);
            if features.nrows() < MIN_ENCODER_FRAMES {
                continue;
            }
            let model = self
                .loaded
                .get_mut(&lang)
                .context("model should be loaded")?;
            let text = model.transcribe_features(features.view())?;
            let trimmed_part = text.trim();
            if !trimmed_part.is_empty() {
                parts.push(trimmed_part.to_string());
            }
        }
        let joined = parts.join(" ");
        if lang == Language::En {
            Ok(normalize_en_casing(&joined))
        } else {
            Ok(joined)
        }
    }

    /// Reads a WAV file via `hound` (16 kHz mono/stereo PCM or float) and transcribes it.
    pub fn transcribe_wav(&mut self, wav_path: &Path, lang: Language) -> Result<String> {
        let samples_16k = read_wav_16k_mono(wav_path)?;
        self.transcribe(&samples_16k, lang)
    }

    fn ensure_loaded(&mut self, lang: Language) -> Result<()> {
        if self.loaded.contains_key(&lang) {
            return Ok(());
        }
        if !models::language_ready(&self.model_dir, lang) {
            bail!(
                "models for {} are not ready in {}; call ensure_models first",
                lang.display_name(),
                self.model_dir.display()
            );
        }
        let paths = models::model_paths(&self.model_dir, lang);
        let model = TransducerModel::load(&self.ort_env, &paths, self.intra_threads)?;
        self.loaded.insert(lang, model);
        Ok(())
    }
}

/// Converts ALL-CAPS English ASR output into sentence-case (capitalizing the
/// first character and standalone `I` / `I'...` contractions).
pub(crate) fn normalize_en_casing(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let mut out = Vec::new();
    for (idx, word) in trimmed.split_whitespace().enumerate() {
        let lower = word.to_lowercase();
        let formatted = if idx == 0 || lower == "i" || lower.starts_with("i'") {
            let mut chars = lower.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().chain(chars).collect(),
                None => lower,
            }
        } else {
            lower
        };
        out.push(formatted);
    }
    out.join(" ")
}

/// Splits audio >25s into chunks within Zipformer's positional encoding window,
/// skipping sub-50ms tails (<800 samples) and zero-padding <2080-sample chunks so
/// every chunk produces at least `MIN_ENCODER_FRAMES` (13) fbank frames.
pub(crate) fn prepare_asr_chunks(audio: &[f32]) -> Vec<Cow<'_, [f32]>> {
    let mut chunks = Vec::new();
    for chunk in audio.chunks(MAX_CHUNK_SAMPLES) {
        if chunk.len() < MIN_AUDIBLE_TAIL_SAMPLES {
            continue;
        }
        if chunk.len() < MIN_CHUNK_SAMPLES {
            let mut padded = Vec::with_capacity(MIN_CHUNK_SAMPLES);
            padded.extend_from_slice(chunk);
            padded.resize(MIN_CHUNK_SAMPLES, 0.0);
            chunks.push(Cow::Owned(padded));
        } else {
            chunks.push(Cow::Borrowed(chunk));
        }
    }
    chunks
}

/// Convenience crate-root wrapper around [`AsrEngine::ensure_models`].
pub fn ensure_models(model_dir: &Path, on_progress: impl FnMut(&str, f32)) -> Result<()> {
    AsrEngine::ensure_models(model_dir, on_progress)
}

/// Loads a WAV file and normalizes samples to mono 16 kHz `f32` in `[-1.0, 1.0]`.
pub fn read_wav_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("failed to open WAV file {}", path.display()))?;
    let spec = reader.spec();

    if spec.sample_rate == 0 {
        bail!("invalid WAV file {}: sample_rate is 0", path.display());
    }
    if spec.channels == 0 {
        bail!("invalid WAV file {}: channels is 0", path.display());
    }
    if spec.bits_per_sample == 0 || spec.bits_per_sample >= 64 {
        bail!(
            "unsupported WAV bits_per_sample {} in {}",
            spec.bits_per_sample,
            path.display()
        );
    }

    let channels = spec.channels as usize;

    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.map(|v| if v.is_finite() { v } else { 0.0 }))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            if spec.bits_per_sample > 32 {
                bail!(
                    "unsupported integer WAV bits_per_sample {} in {}",
                    spec.bits_per_sample,
                    path.display()
                );
            }
            let max_val = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max_val))
                .collect::<std::result::Result<Vec<_>, _>>()?
        }
    };

    let mono: Vec<f32> = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(channels)
            .map(|ch| ch.iter().sum::<f32>() / channels as f32)
            .collect()
    };

    if mono.is_empty() || spec.sample_rate == 16_000 {
        return Ok(mono);
    }

    // Simple linear resampling fallback if input WAV is not 16 kHz.
    let ratio = spec.sample_rate as f64 / 16_000.0;
    let out_len = ((mono.len() as f64) / ratio).round() as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let s0 = mono.get(idx).copied().unwrap_or(0.0);
        let s1 = mono.get(idx + 1).copied().unwrap_or(s0);
        resampled.push(s0 + (s1 - s0) * frac);
    }
    Ok(resampled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("vibezap_{name}_{nanos}"))
    }

    #[test]
    fn new_succeeds_before_models_and_reports_not_ready() {
        let dir = unique_temp_dir("empty_models");
        let engine = AsrEngine::new(&dir).expect("AsrEngine::new should succeed without models");
        assert!(!engine.models_ready());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn transcribe_empty_or_silent_returns_empty_without_models() {
        let dir = unique_temp_dir("silent_models");
        let mut engine = AsrEngine::new(&dir).unwrap();
        assert_eq!(engine.transcribe(&[], Language::En).unwrap(), "");
        let silence = vec![0.0_f32; 16_000];
        assert_eq!(engine.transcribe(&silence, Language::Vi).unwrap(), "");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn models_ready_detects_all_required_files() {
        let dir = unique_temp_dir("fake_models");
        for lang in [Language::Vi, Language::En] {
            let paths = models::model_paths(&dir, lang);
            std::fs::create_dir_all(paths.encoder.parent().unwrap()).unwrap();
            for p in [&paths.encoder, &paths.decoder, &paths.joiner, &paths.tokens] {
                std::fs::write(p, b"non-empty").unwrap();
            }
        }
        let engine = AsrEngine::new(&dir).unwrap();
        assert!(engine.models_ready());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wav_roundtrip_via_hound_reads_16k_mono() {
        let dir = unique_temp_dir("wav_roundtrip");
        std::fs::create_dir_all(&dir).unwrap();
        let wav_path = dir.join("test.wav");

        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
        for i in 0..1600 {
            let val = (0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 32767.0) as i16;
            writer.write_sample(val).unwrap();
        }
        writer.finalize().unwrap();

        let samples = read_wav_16k_mono(&wav_path).unwrap();
        assert_eq!(samples.len(), 1600);
        assert!(samples.iter().all(|&s| (-1.0..=1.0).contains(&s)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn write_raw_wav(
        path: &Path,
        format_tag: u16,
        channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
        data: &[u8],
    ) {
        let block_align = channels.saturating_mul(bits_per_sample / 8).max(1);
        let byte_rate = sample_rate.saturating_mul(block_align as u32);
        let data_size = data.len() as u32;
        let riff_size = 36 + data_size;

        let mut bytes = Vec::with_capacity(44 + data.len());
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&riff_size.to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&format_tag.to_le_bytes());
        bytes.extend_from_slice(&channels.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&byte_rate.to_le_bytes());
        bytes.extend_from_slice(&block_align.to_le_bytes());
        bytes.extend_from_slice(&bits_per_sample.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_size.to_le_bytes());
        bytes.extend_from_slice(data);
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn wav_rejects_zero_sample_rate_zero_channels_and_invalid_bit_depth() {
        let dir = unique_temp_dir("wav_edge_errors");
        std::fs::create_dir_all(&dir).unwrap();

        let sr0 = dir.join("sr0.wav");
        write_raw_wav(&sr0, 1, 1, 0, 16, &[0u8; 32]);
        assert!(read_wav_16k_mono(&sr0).is_err());

        let ch0 = dir.join("ch0.wav");
        write_raw_wav(&ch0, 1, 0, 16_000, 16, &[0u8; 32]);
        assert!(read_wav_16k_mono(&ch0).is_err());

        let bps64 = dir.join("bps64.wav");
        write_raw_wav(&bps64, 1, 1, 16_000, 64, &[0u8; 32]);
        assert!(read_wav_16k_mono(&bps64).is_err());

        let bps65 = dir.join("bps65.wav");
        write_raw_wav(&bps65, 1, 1, 16_000, 65, &[0u8; 32]);
        assert!(read_wav_16k_mono(&bps65).is_err());

        let bps0 = dir.join("bps0.wav");
        write_raw_wav(&bps0, 1, 1, 16_000, 0, &[0u8; 32]);
        assert!(read_wav_16k_mono(&bps0).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wav_handles_empty_stereo_resample_and_float_nonfinite() {
        let dir = unique_temp_dir("wav_edge_valid");
        std::fs::create_dir_all(&dir).unwrap();

        // Empty 44.1 kHz WAV
        let empty_wav = dir.join("empty_44k.wav");
        let empty_spec = hound::WavSpec {
            channels: 1,
            sample_rate: 44_100,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let writer = hound::WavWriter::create(&empty_wav, empty_spec).unwrap();
        writer.finalize().unwrap();
        assert!(read_wav_16k_mono(&empty_wav).unwrap().is_empty());

        // 48 kHz stereo PCM -> 16 kHz mono
        let stereo_48k = dir.join("stereo_48k.wav");
        let spec_48k = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w48 = hound::WavWriter::create(&stereo_48k, spec_48k).unwrap();
        for _ in 0..4_800 {
            w48.write_sample(16_384_i16).unwrap();
            w48.write_sample(-16_384_i16).unwrap();
        }
        w48.finalize().unwrap();
        let resampled = read_wav_16k_mono(&stereo_48k).unwrap();
        assert_eq!(resampled.len(), 1_600);
        assert!(resampled.iter().all(|&s| s.abs() < 1e-5));

        // 32-bit float WAV with NaN / Inf
        let float_wav = dir.join("float_dirty.wav");
        let float_spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut wf = hound::WavWriter::create(&float_wav, float_spec).unwrap();
        wf.write_sample(0.5_f32).unwrap();
        wf.write_sample(f32::NAN).unwrap();
        wf.write_sample(f32::INFINITY).unwrap();
        wf.write_sample(-0.25_f32).unwrap();
        wf.finalize().unwrap();
        let cleaned = read_wav_16k_mono(&float_wav).unwrap();
        assert_eq!(cleaned, vec![0.5, 0.0, 0.0, -0.25]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunk_boundaries_always_satisfy_min_encoder_frames() {
        let fbank = KaldiFbank::new(FbankConfig::default());

        for len in [
            0,
            1,
            799,
            800,
            1_600,
            2_079,
            2_080,
            MAX_CHUNK_SAMPLES - 1,
            MAX_CHUNK_SAMPLES,
            MAX_CHUNK_SAMPLES + 1,
            MAX_CHUNK_SAMPLES + 799,
            MAX_CHUNK_SAMPLES + 800,
            MAX_CHUNK_SAMPLES + 1_600,
            MAX_CHUNK_SAMPLES + 2_079,
            MAX_CHUNK_SAMPLES + 2_080,
            2 * MAX_CHUNK_SAMPLES + 500,
            2 * MAX_CHUNK_SAMPLES + 2_080,
        ] {
            let audio = vec![0.1_f32; len];
            let chunks = prepare_asr_chunks(&audio);
            for (idx, chunk) in chunks.iter().enumerate() {
                assert!(
                    chunk.len() >= MIN_CHUNK_SAMPLES,
                    "len={len} chunk[{idx}] too short: {}",
                    chunk.len()
                );
                assert!(
                    chunk.len() <= MAX_CHUNK_SAMPLES,
                    "len={len} chunk[{idx}] too long: {}",
                    chunk.len()
                );
                let feats = fbank.compute(chunk);
                assert!(
                    feats.nrows() >= MIN_ENCODER_FRAMES,
                    "len={len} chunk[{idx}] produced {} < {MIN_ENCODER_FRAMES} frames",
                    feats.nrows()
                );
            }
        }

        // Verify expected chunk counts specifically across the >25s tail boundary
        assert_eq!(prepare_asr_chunks(&vec![0.1; MAX_CHUNK_SAMPLES + 799]).len(), 1);
        assert_eq!(prepare_asr_chunks(&vec![0.1; MAX_CHUNK_SAMPLES + 800]).len(), 2);
        assert_eq!(
            prepare_asr_chunks(&vec![0.1; MAX_CHUNK_SAMPLES + 1_200])[1].len(),
            MIN_CHUNK_SAMPLES
        );
        assert_eq!(
            prepare_asr_chunks(&vec![0.1; MAX_CHUNK_SAMPLES + 2_080])[1].len(),
            2_080
        );
    }

    #[test]
    fn transcribe_long_silence_and_tiny_non_silent_clips_return_empty_without_models() {
        let dir = unique_temp_dir("long_silent_models");
        let mut engine = AsrEngine::new(&dir).unwrap();
        let long_silence = vec![0.0_f32; MAX_CHUNK_SAMPLES + 16_000];
        assert_eq!(engine.transcribe(&long_silence, Language::En).unwrap(), "");

        engine.set_vad_enabled(false);
        let tiny_clip = vec![0.2_f32; 400];
        assert_eq!(engine.transcribe(&tiny_clip, Language::En).unwrap(), "");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn normalize_en_casing_formats_all_caps_to_sentence_case() {
        assert_eq!(normalize_en_casing(""), "");
        assert_eq!(normalize_en_casing("   "), "");
        assert_eq!(
            normalize_en_casing("HELLO WORLD"),
            "Hello world"
        );
        assert_eq!(
            normalize_en_casing("I THINK I'M READY AND I'LL DO IT"),
            "I think I'm ready and I'll do it"
        );
        assert_eq!(
            normalize_en_casing("THIS IS IN THE FILE"),
            "This is in the file"
        );
    }
}
