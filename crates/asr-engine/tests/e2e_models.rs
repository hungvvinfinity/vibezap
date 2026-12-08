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
        let agent = ureq::Agent::config_builder()
            .tls_config(
                ureq::tls::TlsConfig::builder()
                    .provider(ureq::tls::TlsProvider::NativeTls)
                    .build(),
            )
            .build()
            .new_agent();
        let resp = agent
            .get("https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-small-en-2023-06-26/resolve/main/test_wavs/0.wav")
            .call()
            .expect("fetch 0.wav");
        let bytes = resp.into_body().read_to_vec().expect("read 0.wav body");
        let mut f = File::create(&wav_path).unwrap();
        f.write_all(&bytes).unwrap();
    }

    let en_samples = read_wav_16k_mono(&wav_path).expect("read 0.wav");
    let en_text = engine
        .transcribe(&en_samples, Language::En)
        .expect("English transcribe should succeed");
    eprintln!("EN transcript: {en_text}");
    let en_lower = en_text.to_lowercase();
    assert!(
        en_lower.contains("nightfall") && en_lower.contains("lamps"),
        "unexpected English transcript: {en_text:?}"
    );

    // Verify Vietnamese model loads and runs cleanly on non-silent audio
    let vi_text = engine
        .transcribe(&en_samples, Language::Vi)
        .expect("Vietnamese transcribe should load and execute cleanly");
    eprintln!("VI model smoke output: {vi_text:?}");
}
