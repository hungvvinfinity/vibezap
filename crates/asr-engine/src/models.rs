//! HuggingFace model registry, readiness checks, and HTTP downloader.

use anyhow::{bail, Context, Result};
use core_types::Language;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// A single remote file to download into a language model directory.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ModelFileSpec {
    /// Filename under the HuggingFace repository root/subpath.
    pub remote_path: &'static str,
    /// Normalized local filename inside `<model_dir>/<lang>/`.
    pub local_name: &'static str,
    /// Approximate size in bytes used as fallback when `Content-Length` is missing.
    pub approx_bytes: u64,
}

/// Complete HuggingFace model specification for a language.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ModelSpec {
    pub lang: Language,
    pub subdir: &'static str,
    pub base_url: &'static str,
    pub files: &'static [ModelFileSpec],
}

/// Resolved local paths for a Zipformer RNN-T model.
#[derive(Debug, Clone)]
pub struct ModelPaths {
    pub encoder: PathBuf,
    pub decoder: PathBuf,
    pub joiner: PathBuf,
    pub tokens: PathBuf,
}

const VI_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        remote_path: "int8/encoder.int8.onnx",
        local_name: "encoder.int8.onnx",
        approx_bytes: 72_828_389,
    },
    ModelFileSpec {
        remote_path: "int8/decoder.int8.onnx",
        local_name: "decoder.int8.onnx",
        approx_bytes: 4_478_997,
    },
    ModelFileSpec {
        remote_path: "int8/joiner.int8.onnx",
        local_name: "joiner.int8.onnx",
        approx_bytes: 4_228_494,
    },
    ModelFileSpec {
        remote_path: "int8/tokens.txt",
        local_name: "tokens.txt",
        approx_bytes: 106_912,
    },
];

const EN_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        remote_path: "encoder-epoch-99-avg-1.int8.onnx",
        local_name: "encoder.int8.onnx",
        approx_bytes: 26_015_366,
    },
    ModelFileSpec {
        remote_path: "decoder-epoch-99-avg-1.int8.onnx",
        local_name: "decoder.int8.onnx",
        approx_bytes: 1_307_236,
    },
    ModelFileSpec {
        remote_path: "joiner-epoch-99-avg-1.int8.onnx",
        local_name: "joiner.int8.onnx",
        approx_bytes: 259_335,
    },
    ModelFileSpec {
        remote_path: "tokens.txt",
        local_name: "tokens.txt",
        approx_bytes: 5_048,
    },
];

const MODEL_SPECS: &[ModelSpec] = &[
    ModelSpec {
        lang: Language::Vi,
        subdir: "vi",
        base_url: "https://huggingface.co/dangvansam/viet-asr/resolve/main",
        files: VI_FILES,
    },
    ModelSpec {
        lang: Language::En,
        subdir: "en",
        base_url: "https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-small-en-2023-06-26/resolve/main",
        files: EN_FILES,
    },
];

/// Returns the model specification for the requested language.
pub(crate) fn spec_for(lang: Language) -> &'static ModelSpec {
    MODEL_SPECS
        .iter()
        .find(|s| s.lang == lang)
        .expect("all Language variants must have a ModelSpec")
}

/// Resolves the expected local model file paths for `lang` under `model_dir`.
pub fn model_paths(model_dir: &Path, lang: Language) -> ModelPaths {
    let dir = model_dir.join(spec_for(lang).subdir);
    ModelPaths {
        encoder: dir.join("encoder.int8.onnx"),
        decoder: dir.join("decoder.int8.onnx"),
        joiner: dir.join("joiner.int8.onnx"),
        tokens: dir.join("tokens.txt"),
    }
}

/// Returns `true` if all files for `lang` exist and are non-empty.
pub fn language_ready(model_dir: &Path, lang: Language) -> bool {
    let spec = spec_for(lang);
    let dir = model_dir.join(spec.subdir);
    spec.files.iter().all(|f| is_non_empty(&dir.join(f.local_name)))
}

/// Returns `true` if all files for all supported languages exist and are non-empty.
pub fn all_models_ready(model_dir: &Path) -> bool {
    MODEL_SPECS
        .iter()
        .all(|spec| language_ready(model_dir, spec.lang))
}

/// Downloads any missing model files for Vietnamese and English into `model_dir`.
pub fn ensure_models(model_dir: &Path, mut on_progress: impl FnMut(&str, f32)) -> Result<()> {
    let total_bytes: u64 = MODEL_SPECS
        .iter()
        .flat_map(|s| s.files.iter())
        .map(|f| f.approx_bytes)
        .sum();
    let mut completed_bytes: u64 = 0;

    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(600)))
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::NativeTls)
                .build(),
        )
        .build()
        .new_agent();

    for spec in MODEL_SPECS {
        let lang_dir = model_dir.join(spec.subdir);
        fs::create_dir_all(&lang_dir)
            .with_context(|| format!("failed to create model directory {}", lang_dir.display()))?;

        for file in spec.files {
            let dest = lang_dir.join(file.local_name);
            let label = format!("{}/{}", spec.subdir, file.local_name);

            if is_non_empty(&dest) {
                completed_bytes += file.approx_bytes;
                let frac = (completed_bytes as f32 / total_bytes as f32).clamp(0.0, 1.0);
                on_progress(&label, frac);
                continue;
            }

            let url = format!("{}/{}", spec.base_url, file.remote_path);
            download_file(
                &agent,
                &url,
                &dest,
                file.approx_bytes,
                |file_downloaded, file_total| {
                    let denom = file_total.max(1) as f64;
                    let file_frac = (file_downloaded as f64 / denom).clamp(0.0, 1.0);
                    let overall = (completed_bytes as f64 + file_frac * file.approx_bytes as f64)
                        / total_bytes as f64;
                    on_progress(&label, overall.clamp(0.0, 1.0) as f32);
                },
            )
            .with_context(|| format!("failed to download {label} from {url}"))?;

            completed_bytes += file.approx_bytes;
            let frac = (completed_bytes as f32 / total_bytes as f32).clamp(0.0, 1.0);
            on_progress(&label, frac);
        }
    }

    on_progress("ready", 1.0);
    Ok(())
}

fn is_non_empty(path: &Path) -> bool {
    fs::metadata(path).map(|m| m.is_file() && m.len() > 0).unwrap_or(false)
}

fn download_file(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    approx_bytes: u64,
    mut on_chunk: impl FnMut(u64, u64),
) -> Result<()> {
    let response = agent
        .get(url)
        .header("User-Agent", "voxtype-asr-engine/0.1")
        .call()
        .with_context(|| format!("HTTP GET failed for {url}"))?;

    let content_length = response
        .headers()
        .get("Content-Length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(approx_bytes);

    let part_path = dest.with_extension("part");
    let result = (|| -> Result<()> {
        let mut reader = response.into_body().into_reader();
        let mut out = File::create(&part_path)
            .with_context(|| format!("failed to create {}", part_path.display()))?;

        let mut buf = [0u8; 64 * 1024];
        let mut downloaded: u64 = 0;
        let mut last_report: u64 = 0;

        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])?;
            downloaded += n as u64;
            if downloaded - last_report >= 256 * 1024 {
                on_chunk(downloaded, content_length);
                last_report = downloaded;
            }
        }
        out.flush()?;
        if downloaded == 0 {
            bail!("downloaded 0 bytes from {url}");
        }
        on_chunk(downloaded, content_length);
        Ok(())
    })();

    if let Err(err) = result {
        let _ = fs::remove_file(&part_path);
        return Err(err);
    }

    fs::rename(&part_path, dest).with_context(|| {
        format!(
            "failed to rename {} to {}",
            part_path.display(),
            dest.display()
        )
    })?;
    Ok(())
}
