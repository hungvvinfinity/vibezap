# VoxType — Session Context & Handoff

> **Date:** 2026-12-08
> **Repository:** https://github.com/hungvvinfinity/voxtype (`main`, latest commit `43768bd`)
> **Latest Release:** [`v0.1.5`](https://github.com/hungvvinfinity/voxtype/releases/tag/v0.1.5) (includes `voxtype-linux-x86_64` direct executable & `.tar.gz`)

---

## 1. Project Overview
**VoxType** is a lightweight, **CPU-only** (no GPU required), offline **Vietnamese & English** voice typing desktop app written in **Rust** for Linux (Wayland & X11).

### UX & Behavior
- **UI Language:** English only.
- **Default Hotkey:** `Ctrl + \`` (`Ctrl+Grave`) — **Tap-to-Toggle** (with 60s safety max-duration cap; `HoldToTalk` also selectable in tray/config).
- **Cancel Recording:** `Esc` cancels recording immediately without transcribing/pasting.
- **Switch Language:** `Ctrl + Alt + L` toggles `Vietnamese [VI]` ↔ `English [EN]`.
- **Audio Cue:** Soft ascending/descending start/stop chime (toggleable in tray).
- **Dynamic Island Floating Pill:** Top-center `256×44 px` dark pill (`tiny-skia` + `softbuffer` + X11/XWayland `override_redirect(true)` so it never steals focus, plus `notify-rust` D-Bus OSD fallback). Shows pulsing red mic aura, 7-bar gradient waveform, live timer (`0:04`), `[VI]`/`[EN]` badge, `TRANSCRIBING` dots, and emerald `PASTED` flash.
- **System Tray (`ksni`):** Displays `VoxType v0.1.5` at the top + tooltip, `Status`, `Language`, `Mode`, `Audio Cue`, `Start on Login`, `Download Models`, `Quit`.
- **Smart Paste:** Clipboard (`wl-copy` → persistent `arboard::Clipboard` → `xclip` fallback) + `uinput` (`Ctrl+Shift+V` for terminals, `Ctrl+V` for GUI apps, 12ms key-press intervals), then restores previous clipboard.

---

## 2. Workspace Structure
- `Cargo.toml` — Workspace root (`voxtype` v0.1.5)
- `src/main.rs` — Coordinator loop, CLI flags (`--download-models`, `--test-wav <FILE> --lang <vi|en>`), desktop launcher (`~/.local/share/applications/voxtype.desktop`), autostart toggle (`~/.config/autostart/voxtype.desktop`).
- `crates/core-types` — `AppConfig` (`~/.config/voxtype/config.toml`), `AppState`, `ControlEvent`, `Language`, `HotkeyMode`, `APP_VERSION`.
- `crates/asr-engine` — `ort` CPU ONNX Runtime, pure-Rust Kaldi 80-bin fbank, energy VAD, greedy RNN-T decoder, 25s audio chunking (`MAX_CHUNK_SAMPLES`), HuggingFace auto-downloader:
  - **VI:** `dangvansam/viet-asr` (INT8 Zipformer RNN-T, ~78 MB, outputs full diacritics + punctuation + capitalization).
  - **EN:** `csukuangfj/sherpa-onnx-zipformer-small-en-2023-06-26` (INT8 Zipformer RNN-T).
- `crates/audio-input` — `cpal` 16 kHz mono capture + linear resampler + lock-free `AtomicU32` RMS + lock-free `AtomicUsize` synthesized audio cues.
- `crates/hotkey-inject` — `evdev` global hotkey listener + `uinput` virtual keyboard + clipboard persistence.
- `crates/ui-overlay` — `ksni` tray + `winit`/`softbuffer`/`tiny-skia` Dynamic Island pill + deduplicated `notify-rust` OSD fallback.

---

## 3. Verified State & Test Results
- `cargo test --workspace`: **27 passed, 0 failed** (1 ignored network e2e test).
- `cargo build --release`: **PASS** (`target/release/voxtype`).
- `cargo test -p asr-engine --test e2e_models -- --ignored --nocapture`: **PASS** (downloaded & verified both VI and EN models).
- CLI benchmark:
  - EN (`6.62s` audio): `infer=0.448s`, **`RTF=0.068`**
  - VI (`59.00s` audio, chunked): `infer=1.395s`, **`RTF=0.024`**

---

## 4. `herdr-core` (`hc`) & Machines

### Multi-Agent Workflow (`hc`)
- Skill: `/home/hungvu/.gemini/config/skills/herdr-core/SKILL.md` (run `hc --skill` before using `hc`).
- Available `agy` templates (`hc templates`): `agy-h-high`, `agy-h-med`, `agy-h-low`, `agy-reviewer`, `agy-verifier`, `agy-merger`.
- Orchestration pattern used: Coordinator owns `Cargo.toml` + `crates/core-types` + `src/main.rs`; parallel `hc run --bg` agents own isolated crates; `hc wait --children all` to collect; `agy-reviewer` + `agy-verifier` for audit & QA.

### Machines (`hc machine ls`)
| Machine | Status | `hc` Version | Notes |
| :--- | :--- | :--- | :--- |
| **Local (`hungvu-pc`)** | local | `hc 0.1.23` | Ubuntu 26.04.1 LTS (Wayland `ubuntu:GNOME`), Rust `1.99.1`, user `hungvu` in `input` group, `wl-copy` installed |
| **`lap-msi`** | **connected** | `hc 0.1.23` | User `ubuntu`, Ubuntu GNOME Wayland (`DISPLAY=:0`, `WAYLAND_DISPLAY=wayland-0`, `DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus`), `input` group, `xclip`/`xsel` (no `wl-copy`/`xdotool`) |
| **`itg-be-contabo`** | connected | `hc 0.1.23` | Remote server |
| **`h3-shadeform`** | connected | `hc 0.1.22` | Remote GPU/compute server |
| `home-ubuntu-server` | unreachable | `hc 0.1.23` | `100.96.0.8` |
| `lap` | unreachable | `hc 0.1.23` | `100.96.0.7` |

### `lap-msi` Live State & Commands
- **Binary:** `/home/ubuntu/Downloads/voxtype-linux-x86_64` (`v0.1.5`)
- **Models:** `/home/ubuntu/.local/share/voxtype/models/{vi,en}`
- **Live Terminal:** `lap-msi/t6` (`lap-vox`, `--outlive-parent`) running `v0.1.5` with `RUST_LOG=debug` and GNOME D-Bus/Wayland env (tray icon registered cleanly via `ubuntu-appindicators`). Also `lap-msi/t1` (`idle`).
- **Audio Note:** Default mic (`Ryzen HD Audio Controller Digital Microphone`) was unmuted via `wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0`.
- **Quick `hc` commands for `lap-msi`:**
  ```sh
  hc read --lines 30 lap-msi/lap-vox
  hc exec --on lap-msi bash -c 'ps aux | grep voxtype | grep -v grep'
  hc kill lap-msi/lap-vox
  hc run --bg --outlive-parent --on lap-msi --name lap-vox env DISPLAY=:0 WAYLAND_DISPLAY=wayland-0 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus RUST_LOG=debug /home/ubuntu/Downloads/voxtype-linux-x86_64
  ```

---

## 5. Known Nice-to-Have Improvements for Next Session
1. **Tray startup retry (`crates/ui-overlay/src/tray.rs`):** If `voxtype` starts right after boot/unlock before GNOME Shell finishes loading `ubuntu-appindicators`, retry `tray.spawn()` a few times with 2s backoff.
2. **GNOME Wayland native terminal detection (`crates/hotkey-inject/src/lib.rs`):** On stock GNOME Wayland (`org.gnome.Shell.Eval` disabled, no `xdotool`), consider adding a config/tray paste-mode option (`Auto` / `Terminal (Ctrl+Shift+V)` / `Shift+Insert`) so native GNOME terminals (`gnome-terminal`, `ptyxis`, `kgx`) paste reliably without needing an extension.
3. **Commit `SESSION_CONTEXT.md` (optional):** Currently untracked in workspace root.
