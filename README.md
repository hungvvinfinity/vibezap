<div align="center">

<a href="https://github.com/hungvvinfinity/vibezap">
  <img src="assets/hero-banner.svg" alt="VibeZap — Speak. Release. Prompted. Ultra-fast offline CPU voice-to-prompt for Vibe Coding" width="100%" />
</a>

<br />

# ⚡ VibeZap

**Speak naturally in Vietnamese or English — get instant, accurate prompts in any IDE or terminal.**  
**100% offline. CPU-only (0% GPU). ~14.7× faster than real-time.**

<p>
  <a href="https://github.com/hungvvinfinity/vibezap/releases/latest"><img src="https://img.shields.io/badge/Latest_Release-v0.2.0-38BDF8?style=for-the-badge&logo=github&logoColor=white&labelColor=0F172A" alt="Latest Release v0.2.0" /></a>
  <img src="https://img.shields.io/badge/Linux-Wayland%20%26%20X11-10B981?style=for-the-badge&logo=linux&logoColor=white&labelColor=0F172A" alt="Linux Wayland and X11" />
  <img src="https://img.shields.io/badge/CPU--Only-0%25%20GPU-818CF8?style=for-the-badge&labelColor=0F172A" alt="CPU Only" />
  <img src="https://img.shields.io/badge/Offline-100%25%20Private-34D399?style=for-the-badge&labelColor=0F172A" alt="100% Offline" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748B?style=for-the-badge&labelColor=0F172A" alt="MIT License" /></a>
</p>

<p>
  <a href="#-see-vibezap-in-action">Live Screenshots</a> •
  <a href="#-why-developers-use-vibezap">Features</a> •
  <a href="#-latest-release--quick-install">Install (v0.2.0)</a> •
  <a href="#-shortcuts--smart-paste">Shortcuts</a> •
  <a href="#-supported-platforms">Platforms</a>
</p>

</div>

---

## 🎯 Why Developers Use VibeZap

Writing detailed prompts for **Claude Code**, **Cursor**, **Codex**, or **VS Code** slows down your flow — especially when switching between **Vietnamese** and **English**. Cloud speech tools introduce lag, charge monthly fees, and send your ideas to external servers.

**VibeZap** turns your voice into ready-to-run prompts directly on your own CPU:

- 🎙️ **Speak. Release. Prompted.** — Hold `F9` for 2 seconds, speak your prompt naturally, and release. Your text appears right where your cursor is.
- 🇻🇳 **Vietnamese + 🇺🇸 English Built In** — Outputs **full Vietnamese diacritics, capitalization, and punctuation** in a single pass, or crisp English at ~14.7× real-time speed.
- 🧠 **Zero GPU Required** — Runs entirely on your CPU so 100% of your GPU VRAM stays free for local LLMs and dev workloads.
- 🔒 **100% Offline & Private** — No cloud APIs, no internet connection required after model download, and zero telemetry.
- 📋 **Smart Paste That Respects Your Clipboard** — Automatically uses `Ctrl+Shift+V` in terminals/IDEs and `Ctrl+V` in GUI apps, then restores whatever you previously copied.

---

## 🖥️ See VibeZap in Action

### Dictate Bilingual Prompts Without Leaving Your IDE
Hold `F9` while coding in Cursor, VS Code, or any terminal. A minimalist floating pill appears at the top-center of your screen **without ever stealing window focus**:

<div align="center">
  <img src="assets/screenshot-vibe-coding.png" alt="VibeZap Dynamic Island Pill floating over an IDE and AI coding terminal while dictating a Vietnamese and English prompt" width="100%" />
</div>

### Instant Confirmation & System Tray Control
Release `F9` and VibeZap transcribes on CPU in fractions of a second, flashes an emerald **`PASTED`** badge, and lets you switch languages or modes right from your desktop tray:

<div align="center">
  <img src="assets/screenshot-tray-pasted.png" alt="VibeZap emerald PASTED confirmation pill and open System Tray menu on Linux desktop" width="100%" />
</div>

---

## 🏝️ Minimalist Dynamic Island Pill

Every voice state is communicated cleanly through a sleek top-center floating pill — from pulsing recording feedback to instant `PASTED` confirmation:

<div align="center">
  <img src="assets/demo-dynamic-island.svg" alt="VibeZap Dynamic Island Pill states: Recording [VI] with pulsing red mic aura and 7-bar waveform, Transcribing, and Emerald PASTED confirmation" width="100%" />
</div>

---

## 📦 Latest Release & Quick Install

> **Latest Release:** [**`v0.2.0`**](https://github.com/hungvvinfinity/vibezap/releases/latest) — Includes Ubuntu/Debian `.deb` installer, portable `.tar.gz`, and Linux `x86_64` binary.

### Ubuntu / Debian (`.deb` Package — Recommended)

1. Download **`vibezap_0.2.0_amd64.deb`** from [**GitHub Releases (`v0.2.0`)**](https://github.com/hungvvinfinity/vibezap/releases/latest).
2. Install and launch:

```sh
sudo apt install ./vibezap_0.2.0_amd64.deb
vibezap
```

The `.deb` installer automatically sets up desktop integration, permissions, and bundled runtime libraries so you can start dictating immediately — no reboot required.

On first launch, VibeZap automatically downloads the offline Vietnamese and English voice models (~78 MB for Vietnamese + compact English model).

---

## ⌨️ Shortcuts & Smart Paste

<div align="center">
  <img src="assets/demo-shortcuts.svg" alt="VibeZap keyboard shortcuts cheat-sheet and System Tray menu" width="100%" />
</div>

| Action | Shortcut / Trigger | How It Works |
| :--- | :--- | :--- |
| **Voice Prompt (Hold-to-Talk)** | Hold **`F9`** (`2.0s`) | Quick taps are ignored. Hold for 2 seconds to start recording, then release to transcribe & paste (60s safety cap). |
| **Tap-to-Toggle Mode** | Tray → `Mode` → `Tap to Toggle` | Optional hands-free mode: tap once to start, tap again to transcribe & paste. |
| **Cancel Recording** | **`Esc`** | Cancels recording immediately without transcribing or touching your clipboard. |
| **Switch Language** | **`Ctrl + Alt + L`** | Instantly toggles between **Vietnamese `[VI]`** and **English `[EN]`**. |
| **Smart Paste** | Automatic | Uses **`Ctrl + Shift + V`** in terminals/IDEs and **`Ctrl + V`** in browsers/chat apps, then restores your previous clipboard. |
| **System Tray Menu** | Top/Bottom Panel | Switch `Language`, change `Mode`, toggle `Audio Cue` or `Start on Login`, `Download Models`, `Check for Updates`, or `Quit`. |

---

## 💻 Supported Platforms

| Platform / Environment | Status | Notes |
| :--- | :--- | :--- |
| **Linux `x86_64` — Ubuntu / Debian** | ✅ **Ready** | One-command [`.deb` package (`v0.2.0`)](https://github.com/hungvvinfinity/vibezap/releases/latest) with auto-configured permissions |
| **Linux `x86_64` — Fedora / Arch / Other** | ✅ **Supported** | Build from source with `cargo build --release` (see technical section below) |
| **Wayland & X11 / XWayland** | ✅ **Supported** | Non-focus-stealing overlay + desktop OSD notification fallback |
| **Compute Hardware** | ✅ **CPU-Only** | Quantized INT8 inference — **no GPU required** |
| **macOS & Windows** | 🚧 **Not Yet Supported** | Linux-first today; cross-platform support is not yet available |

---

<details>
<summary>🔧 <strong>Technical Architecture, Benchmarks &amp; Build from Source</strong> (click to expand)</summary>

<br />

### Offline CPU Pipeline

<div align="center">
  <img src="assets/demo-workflow.svg" alt="VibeZap technical pipeline: cpal 16kHz -> Kaldi fbank + VAD -> INT8 Zipformer ONNX on CPU -> Smart Paste with clipboard restore" width="100%" />
</div>

- **Speech Models:**
  - **Vietnamese (`[VI]`):** [`dangvansam/viet-asr`](https://huggingface.co/dangvansam/viet-asr) (INT8 Zipformer RNN-T, ~78 MB) — outputs full diacritics, capitalization, and punctuation in a single pass.
  - **English (`[EN]`):** [`csukuangfj/sherpa-onnx-zipformer-small-en-2023-06-26`](https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-small-en-2023-06-26) (INT8 Zipformer RNN-T).
- **Verified CPU Benchmarks:**
  - English (`6.62s` audio): `0.448s` CPU inference (**`RTF = 0.068`**, ~`14.7×` faster than real-time)
  - Vietnamese (`59.00s` chunked audio): `1.395s` CPU inference (**`RTF = 0.024`**)

### Build from Source (`cargo build --release`)

Global hotkeys (`evdev`) and virtual keyboard injection (`uinput`) require membership in the `input` group (no `sudo` at runtime):

```sh
sudo usermod -aG input "$USER"
# Log out and log back in for group changes to apply
```

Optional Wayland clipboard helper: install `wl-clipboard` (`wl-copy` / `wl-paste`).

```sh
git clone https://github.com/hungvvinfinity/vibezap.git
cd vibezap
./scripts/fetch-ort.sh
cargo build --release
./target/release/vibezap
```

CLI helpers:

```sh
# Pre-download models to ~/.local/share/vibezap/models
vibezap --download-models

# Test offline WAV transcription directly
vibezap --test-wav path/to/audio.wav --lang vi
vibezap --test-wav path/to/audio.wav --lang en
```

### Workspace Structure

- `src/main.rs` — Coordinator loop, CLI flags (`--download-models`, `--test-wav`), desktop launcher, and autostart toggle.
- `crates/core-types` — Shared configuration (`~/.config/vibezap/config.toml`), `AppState`, and `ControlEvent`.
- `crates/asr-engine` — Pure-Rust Kaldi 80-bin Mel fbank, energy VAD, CPU `ort` INT8 Zipformer RNN-T decoder, and HuggingFace downloader.
- `crates/audio-input` — `cpal` 16 kHz mono capture, linear resampler, lock-free `AtomicU32` RMS meter, and synthesized audio cues.
- `crates/hotkey-inject` — `evdev` global hotkey listener and `uinput` + clipboard Smart Paste.
- `crates/ui-overlay` — `ksni` StatusNotifierItem tray, `tiny-skia` + `softbuffer` Dynamic Island pill, and `notify-rust` OSD fallback.

</details>

---

## 📄 License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.
