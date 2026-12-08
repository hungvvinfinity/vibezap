# VoxType

Lightweight, **CPU-only** (no GPU required), offline voice typing for **Vietnamese** (full diacritics, capitalization, and punctuation) and **English**, written in **Rust** for Linux (Wayland & X11).

## Features

- **Zero-GPU & Ultra-Lightweight:** Uses ONNX Runtime (`ort`) with INT8 Zipformer RNN-T models (~14.7× faster than real-time on CPU; `RTF ≈ 0.068`).
- **High-Accuracy Bilingual Support:**
  - **Vietnamese (`[VI]`):** [`dangvansam/viet-asr`](https://huggingface.co/dangvansam/viet-asr) (INT8 Zipformer RNN-T, ~78 MB) — outputs full diacritics, capitalization, and punctuation in a single pass.
  - **English (`[EN]`):** [`csukuangfj/sherpa-onnx-zipformer-small-en-2023-06-26`](https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-small-en-2023-06-26) (INT8 Zipformer RNN-T).
- **Minimalist Dynamic Island Pill:** Top-center floating indicator (non-focus-stealing `override_redirect` on X11/XWayland + D-Bus OSD fallback) with pulsing red mic aura, 7-bar reactive waveform, live timer, `[VI]`/`[EN]` badge, and emerald `PASTED` confirmation.
- **Fast & Ergonomic UX:**
  - **`F9`** (hold 2s): Hold-to-Talk recording — quick tap does not trigger; hold for 2 seconds to start recording and release to transcribe & paste (60s safety cap; Tap-to-Toggle also available in tray/config).
  - **`Esc`**: Cancel recording without pasting.
  - **`Ctrl + Alt + L`**: Quick switch between Vietnamese and English.
  - **Smart Paste:** Auto-detects terminal windows (`Ctrl+Shift+V`) vs GUI apps (`Ctrl+V`) and restores your previous clipboard.
  - **Audio Cue:** Subtle start/stop chime (toggleable in tray).
  - **System Tray:** English-only StatusNotifierItem menu (`Language`, `Mode`, `Audio Cue`, `Start on Login`, `Download Models`, `Quit`).

## Linux Prerequisites

Global hotkeys (`evdev`) and virtual keyboard paste (`uinput`) require membership in the `input` group (no `sudo` at runtime):

```sh
sudo usermod -aG input "$USER"
# Log out and log back in for group changes to apply
```

Optional clipboard helper on Wayland: `wl-copy` / `wl-paste` (`wl-clipboard`).

## Build & Run

```sh
git clone https://github.com/hungvvinfinity/voxtype.git
cd voxtype
cargo build --release
./target/release/voxtype
```

On first launch, VoxType automatically downloads the Vietnamese and English ONNX models to `~/.local/share/voxtype/models` (or pre-download via CLI):

```sh
./target/release/voxtype --download-models
```

### CLI Testing

```sh
./target/release/voxtype --test-wav path/to/audio.wav --lang vi
./target/release/voxtype --test-wav path/to/audio.wav --lang en
```

## Workspace Structure

- `crates/core-types` — Shared configuration (`~/.config/voxtype/config.toml`), state machine, and events.
- `crates/asr-engine` — Pure-Rust Kaldi 80-bin fbank, energy VAD, ONNX Runtime Zipformer decoder, and HuggingFace downloader.
- `crates/audio-input` — `cpal` 16 kHz mono capture, linear resampler, RMS meter, and synthesized audio cues.
- `crates/hotkey-inject` — `evdev` global hotkey listener and `uinput` + clipboard Smart Paste.
- `crates/ui-overlay` — `ksni` system tray, `tiny-skia` + `softbuffer` Dynamic Island pill, and `notify-rust` OSD fallback.

## License

MIT
