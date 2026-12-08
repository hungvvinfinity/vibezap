//! End-to-end integration test (ignored by default because it downloads ~110 MB from HuggingFace).
//! Run with: `cargo test -p asr-engine --test e2e_models -- --ignored --nocapture`

use asr_engine::{read_wav_16k_mono, AsrEngine};
use core_types::Language;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

#[test]
#[ignore = "downloads real models (~110 MB) and test wavs from HuggingFace"]
fn e2e_download_and_transcribe_en_and_vi() {
    let cache_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("vibezap_e2e_models");
    let mut last_pct = -1i32;

    AsrEngine::ensure_models(&cache_dir, |label, progress| {
        let pct = (progress * 100.0) as i32;
        if pct >= last_pct + 10 || pct == 100 {
            eprintln!("[download] {label}: {pct}%");
            last_pct = pct;
        }
    })
    .expect("ensure_models should succeed");

    let mut engine = AsrEngine::new(&cache_dir).expect("AsrEngine::new should succeed");
    assert!(engine.models_ready());

    // Download official English test WAV from sherpa-onnx-zipformer-small-en-2023-06-26
    let wav_path = cache_dir.join("en_0.wav");
    if !wav_path.exists() {
        let agent = ureq::Agent::new_with_defaults();
        let resp = agent
            .get("https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-small-en-2023-06-26/resolve/main/test_wavs/0.wav")
            .call()
            .expect("fetch 0.wav");
        let bytes = resp.into_body().read_to_vec().expect("read 0.wav body");
        let mut f = File::create(&wav_path).unwrap();
        f.write_all(&bytes).unwrap();
    }

    let en_samples = read_wav_16k_mono(&wav_path).expect("read 0.wav");
    let audio_secs = en_samples.len() as f64 / 16_000.0;

    let en_start = std::time::Instant::now();
    let en_text = engine
        .transcribe(&en_samples, Language::En)
        .expect("English transcribe should succeed");
    let en_elapsed = en_start.elapsed().as_secs_f64();
    let en_rtf = en_elapsed / audio_secs;
    eprintln!("EN transcript ({en_elapsed:.3}s, RTF {en_rtf:.3}): {en_text}");
    let en_lower = en_text.to_lowercase();
    assert!(
        en_lower.contains("nightfall") && en_lower.contains("lamps"),
        "unexpected English transcript: {en_text:?}"
    );

    // Verify Vietnamese model loads and runs cleanly on non-silent audio
    let vi_start = std::time::Instant::now();
    let vi_text = engine
        .transcribe(&en_samples, Language::Vi)
        .expect("Vietnamese transcribe should load and execute cleanly");
    let vi_elapsed = vi_start.elapsed().as_secs_f64();
    let vi_rtf = vi_elapsed / audio_secs;
    eprintln!("VI model smoke output ({vi_elapsed:.3}s, RTF {vi_rtf:.3}): {vi_text:?}");
}
