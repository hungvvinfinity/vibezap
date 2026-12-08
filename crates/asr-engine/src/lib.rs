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

use crate::decoder::TransducerModel;
use crate::fbank::{FbankConfig, KaldiFbank};
use crate::vad::{trim_silence, VadConfig};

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
    let system_candidate = PathBuf::from("/usr/lib/voxtype/libonnxruntime.so");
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
        .with_name("voxtype-asr")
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

        self.ensure_loaded(lang)?;
        // Split audio >25s into chunks to stay within Zipformer's exported positional encoding window.
        const MAX_CHUNK_SAMPLES: usize = 25 * 16_000;
        let mut parts: Vec<String> = Vec::new();
        for chunk in audio.chunks(MAX_CHUNK_SAMPLES) {
            if chunk.len() < 800 {
                continue;
            }
            let features = self.fbank.compute(chunk);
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
        Ok(parts.join(" "))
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

/// Convenience crate-root wrapper around [`AsrEngine::ensure_models`].
pub fn ensure_models(model_dir: &Path, on_progress: impl FnMut(&str, f32)) -> Result<()> {
    AsrEngine::ensure_models(model_dir, on_progress)
}

/// Loads a WAV file and normalizes samples to mono 16 kHz `f32` in `[-1.0, 1.0]`.
pub fn read_wav_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("failed to open WAV file {}", path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;

    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            let max_val = (1_i64 << (spec.bits_per_sample.saturating_sub(1))) as f32;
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

    if spec.sample_rate == 16_000 {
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
        std::env::temp_dir().join(format!("voxtype_{name}_{nanos}"))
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
}
