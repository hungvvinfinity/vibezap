mod updater;

use anyhow::{Context, Result};
use asr_engine::{read_wav_16k_mono, AsrEngine};
use audio_input::AudioRecorder;
use core_types::{AppConfig, AppState, ControlEvent, HotkeyMode, Language, APP_VERSION};
use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use hotkey_inject::{HotkeyListener, HotkeyReleaseWaiter, TextInjector};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const MAX_RECORDING_DURATION: Duration = Duration::from_secs(60);
const RMS_POLL_INTERVAL: Duration = Duration::from_millis(33);
const UPDATE_CHECK_INTERVAL: Duration = Duration::from_secs(12 * 60 * 60);

#[derive(Debug)]
enum CliAction {
    RunDaemon,
    DownloadModels,
    CheckUpdate,
    TestWav { path: PathBuf, lang: Language },
}

fn parse_cli_args() -> Result<CliAction> {
    let mut args = std::env::args().skip(1);
    let mut test_wav: Option<PathBuf> = None;
    let mut lang = Language::Vi;
    let mut download_only = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "VoxType - Lightweight CPU-only Vietnamese & English Voice Input\n\n\
                     Usage:\n  \
                       voxtype                        Run tray & hotkey daemon\n  \
                       voxtype --download-models      Download VI & EN ONNX models and exit\n  \
                       voxtype --check-update         Check GitHub Releases for a newer version\n  \
                       voxtype --test-wav <FILE>      Transcribe a WAV file and print text\n  \
                       voxtype --lang <vi|en>         Language for --test-wav (default: vi)"
                );
                std::process::exit(0);
            }
            "--download-models" => download_only = true,
            "--check-update" => return Ok(CliAction::CheckUpdate),
            "--test-wav" => {
                let p = args
                    .next()
                    .context("--test-wav requires a file path argument")?;
                test_wav = Some(PathBuf::from(p));
            }
            "--lang" => {
                let l = args.next().context("--lang requires 'vi' or 'en'")?;
                lang = match l.to_ascii_lowercase().as_str() {
                    "vi" | "vietnamese" => Language::Vi,
                    "en" | "english" => Language::En,
                    other => anyhow::bail!("Unsupported language '{other}' (expected 'vi' or 'en')"),
                };
            }
            other => anyhow::bail!("Unknown argument '{other}'. Run with --help for usage."),
        }
    }

    if let Some(path) = test_wav {
        Ok(CliAction::TestWav { path, lang })
    } else if download_only {
        Ok(CliAction::DownloadModels)
    } else {
        Ok(CliAction::RunDaemon)
    }
}

fn command_exists(cmd: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(cmd);
        if let Ok(meta) = std::fs::metadata(&candidate) {
            if meta.is_file() {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    if meta.permissions().mode() & 0o111 != 0 {
                        return true;
                    }
                }
                #[cfg(not(unix))]
                {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(target_os = "linux")]
fn check_input_event_access() -> (bool, bool) {
    let mut found_event_dev = false;
    let mut readable_event_dev = false;
    if let Ok(entries) = std::fs::read_dir("/dev/input") {
        for entry in entries.flatten() {
            if entry.file_name().to_string_lossy().starts_with("event") {
                found_event_dev = true;
                if std::fs::File::open(entry.path()).is_ok() {
                    readable_event_dev = true;
                    break;
                }
            }
        }
    }
    (found_event_dev, readable_event_dev)
}

#[cfg(target_os = "linux")]
fn check_uinput_access() -> std::io::Result<()> {
    std::fs::OpenOptions::new()
        .write(true)
        .open("/dev/uinput")
        .map(|_| ())
}

#[cfg(target_os = "linux")]
fn prompt_and_grant_input_permissions() -> bool {
    let has_display =
        std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some();
    if !has_display || !command_exists("zenity") || !command_exists("pkexec") {
        return false;
    }
    let user = std::env::var("USER")
        .or_else(|_| std::env::var("LOGNAME"))
        .unwrap_or_default();
    let valid_user = !user.is_empty()
        && user != "root"
        && user
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
    if !valid_user {
        return false;
    }

    let ask = Command::new("zenity")
        .args([
            "--question",
            "--title=VoxType — System Permissions Required",
            "--width=440",
            "--ok-label=Grant Permissions",
            "--cancel-label=Later",
            "--text=VoxType needs permission to read global hotkeys (/dev/input) and inject text (/dev/uinput).\n\nGrant permissions now? (You will be asked for your password.)",
        ])
        .status();
    if !matches!(ask, Ok(s) if s.success()) {
        return false;
    }

    let script = r#"
set -e
USER_NAME="$1"
modprobe uinput 2>/dev/null || true
if [ ! -f /lib/udev/rules.d/60-voxtype-uinput.rules ]; then
  printf 'KERNEL=="uinput", GROUP="input", MODE="0660", TAG+="uaccess", OPTIONS+="static_node=uinput"\n' > /lib/udev/rules.d/60-voxtype-uinput.rules
fi
udevadm control --reload-rules 2>/dev/null || true
udevadm trigger --name-match=uinput 2>/dev/null || true
if ! id -nG "$USER_NAME" | tr ' ' '\n' | grep -qx "input"; then
  usermod -aG input "$USER_NAME"
fi
if command -v setfacl >/dev/null 2>&1; then
  setfacl -m "u:${USER_NAME}:rw" /dev/uinput /dev/input/event* 2>/dev/null || true
fi
"#;
    Command::new("pkexec")
        .args(["sh", "-c", script, "voxtype-setup", &user])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn check_system_dependencies() {
    #[cfg(target_os = "linux")]
    {
        let mut issues: Vec<String> = Vec::new();

        // 1. /dev/input/event* readability & /dev/uinput writability
        let (mut found_event_dev, mut readable_event_dev) = check_input_event_access();
        let mut uinput_res = check_uinput_access();
        if (!readable_event_dev || uinput_res.is_err()) && prompt_and_grant_input_permissions() {
            (found_event_dev, readable_event_dev) = check_input_event_access();
            uinput_res = check_uinput_access();
        }

        if !readable_event_dev {
            if found_event_dev {
                issues.push(
                    "/dev/input/event* is not readable (global hotkeys require input group). Fix: sudo usermod -aG input $USER (then re-login)".to_string(),
                );
            } else {
                issues.push(
                    "No readable /dev/input/event* devices found (global hotkeys may fail). Fix: sudo usermod -aG input $USER".to_string(),
                );
            }
        }

        if let Err(err) = uinput_res {
            issues.push(format!(
                "/dev/uinput is not writable ({err}; auto-paste Ctrl+V will fail). Fix: sudo usermod -aG input $USER and ensure uinput udev rule/module is active"
            ));
        }

        // 3. Clipboard tools (Wayland vs X11)
        let is_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some()
            || std::env::var("XDG_SESSION_TYPE")
                .map(|v| v.eq_ignore_ascii_case("wayland"))
                .unwrap_or(false);
        if is_wayland {
            if !command_exists("wl-copy") && !command_exists("xclip") && !command_exists("xsel") {
                issues.push(
                    "No clipboard tool found for Wayland (install: wl-clipboard, or xclip / xsel)".to_string(),
                );
            }
        } else if !command_exists("xclip") && !command_exists("xsel") {
            issues.push(
                "No clipboard tool found for X11 (install: xclip or xsel)".to_string(),
            );
        }

        // 4. Audio input availability (ALSA capture device or PipeWire/PulseAudio socket)
        let has_alsa_capture = std::fs::read_dir("/dev/snd")
            .map(|entries| {
                entries.flatten().any(|entry| {
                    let name = entry.file_name();
                    let s = name.to_string_lossy();
                    s.starts_with("pcm") && s.ends_with('c')
                })
            })
            .unwrap_or(false);
        let has_audio_server = std::env::var_os("XDG_RUNTIME_DIR")
            .map(|dir| {
                let base = PathBuf::from(dir);
                base.join("pipewire-0").exists() || base.join("pulse/native").exists()
            })
            .unwrap_or(false);
        if !has_alsa_capture && !has_audio_server {
            issues.push(
                "No audio input device or sound server detected (check microphone, pipewire, pulseaudio, or alsa-utils)".to_string(),
            );
        }

        if !issues.is_empty() {
            for issue in &issues {
                log::warn!("Preflight check: {issue}");
            }
            let body = issues.join("\n");
            if let Err(err) = Command::new("notify-send")
                .args([
                    "--app-name=Voxtype",
                    "--urgency=normal",
                    "Voxtype: Missing System Dependencies",
                    &body,
                ])
                .status()
            {
                log::debug!("notify-send unavailable for preflight warning: {err}");
            }
        }
    }
}

fn desktop_entry_contents(exec_path: &str) -> String {
    format!(
        "[Desktop Entry]\n\
         Type=Application\n\
         Name=VoxType\n\
         Comment=Lightweight CPU-only Vietnamese & English voice typing\n\
         Exec=\"{exec_path}\"\n\
         Icon=voxtype\n\
         Terminal=false\n\
         Categories=Utility;Audio;\n\
         StartupNotify=false\n"
    )
}

fn ensure_desktop_launcher() {
    if Path::new("/usr/share/applications/voxtype.desktop").exists() {
        return;
    }
    let Some(base) = directories::BaseDirs::new() else {
        return;
    };
    let exe = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "voxtype".to_string());
    let app_dir = base.data_local_dir().join("applications");
    if std::fs::create_dir_all(&app_dir).is_ok() {
        let _ = std::fs::write(app_dir.join("voxtype.desktop"), desktop_entry_contents(&exe));
    }
}

fn set_autostart_enabled(enabled: bool) -> Result<()> {
    let base = directories::BaseDirs::new().context("failed to resolve XDG directories")?;
    let autostart_dir = base.config_dir().join("autostart");
    let desktop_path = autostart_dir.join("voxtype.desktop");
    if enabled {
        std::fs::create_dir_all(&autostart_dir)?;
        let exe = if updater::is_installed_via_deb() {
            "/usr/bin/voxtype".to_string()
        } else {
            std::env::current_exe()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| "voxtype".to_string())
        };
        std::fs::write(desktop_path, desktop_entry_contents(&exe))?;
    } else if desktop_path.exists() {
        std::fs::remove_file(desktop_path)?;
    }
    Ok(())
}

fn spawn_model_download(
    model_dir: PathBuf,
    state_tx: Sender<AppState>,
    downloading_flag: Arc<AtomicBool>,
) {
    if downloading_flag.swap(true, Ordering::SeqCst) {
        return;
    }
    thread::Builder::new()
        .name("voxtype-model-download".into())
        .spawn(move || {
            let res = AsrEngine::ensure_models(&model_dir, |model, progress| {
                let _ = state_tx.try_send(AppState::Downloading {
                    model: model.to_string(),
                    progress,
                });
            });
            downloading_flag.store(false, Ordering::SeqCst);
            match res {
                Ok(()) => {
                    log::info!("All ASR models ready in {}", model_dir.display());
                    let _ = state_tx.send(AppState::Idle);
                }
                Err(err) => {
                    log::error!("Model download failed: {err:#}");
                    let _ = state_tx.send(AppState::Error(format!("Download failed: {err}")));
                }
            }
        })
        .ok();
}

fn send_desktop_notice(summary: &str, body: &str) {
    let _ = Command::new("notify-send")
        .args(["--app-name=Voxtype", summary, body])
        .status();
}

fn spawn_auto_update_checker(
    latest_release: Arc<Mutex<Option<updater::ReleaseInfo>>>,
    state_tx: Sender<AppState>,
) {
    thread::Builder::new()
        .name("voxtype-update-checker".into())
        .spawn(move || {
            let mut notified_version: Option<String> = None;
            thread::sleep(Duration::from_secs(5));
            loop {
                match updater::check_for_update(updater::DEFAULT_GITHUB_REPO) {
                    Ok(Some(release)) => {
                        let ver = release.version.clone();
                        if let Ok(mut guard) = latest_release.lock() {
                            *guard = Some(release);
                        }
                        let _ = state_tx.send(AppState::UpdateAvailable {
                            version: ver.clone(),
                        });
                        if notified_version.as_deref() != Some(ver.as_str()) {
                            send_desktop_notice(
                                &format!("VoxType v{ver} Available"),
                                "Click 'Update Available' in the tray menu to view release notes and update.",
                            );
                            notified_version = Some(ver);
                        }
                    }
                    Ok(None) => log::debug!("VoxType is up to date (v{APP_VERSION})"),
                    Err(err) => log::debug!("Background update check failed: {err:#}"),
                }
                thread::sleep(UPDATE_CHECK_INTERVAL);
            }
        })
        .ok();
}

fn prompt_and_apply_update(
    release: updater::ReleaseInfo,
    state_tx: Sender<AppState>,
    ctrl_tx: Sender<ControlEvent>,
    updating_flag: Arc<AtomicBool>,
    restart_after_exit: Arc<AtomicBool>,
) {
    if updating_flag.swap(true, Ordering::SeqCst) {
        return;
    }
    thread::Builder::new()
        .name("voxtype-update-apply".into())
        .spawn(move || {
            let confirmed = updater::show_release_notes_and_confirm(APP_VERSION, &release)
                .unwrap_or(false);
            if confirmed {
                if updater::is_installed_via_deb() && release.deb_url.is_some() {
                    let ver_label = format!("v{}", release.version);
                    let tx_prog = state_tx.clone();
                    match updater::download_and_install_deb(&release, |progress| {
                        let _ = tx_prog.try_send(AppState::Downloading {
                            model: ver_label.clone(),
                            progress,
                        });
                    }) {
                        Ok(updater::InstallOutcome::Installed) => {
                            let _ = state_tx.send(AppState::Idle);
                            send_desktop_notice(
                                "VoxType Updated",
                                &format!("Updated to v{}. Restarting...", release.version),
                            );
                            restart_after_exit.store(true, Ordering::SeqCst);
                            let _ = ctrl_tx.send(ControlEvent::Quit);
                        }
                        Ok(updater::InstallOutcome::Cancelled) => {
                            let _ = state_tx.send(AppState::Idle);
                        }
                        Err(err) => {
                            log::error!("Update failed: {err:#}");
                            let _ = state_tx.send(AppState::Error(format!("Update failed: {err}")));
                        }
                    }
                } else {
                    updater::open_release_page(&release);
                }
            }
            updating_flag.store(false, Ordering::SeqCst);
        })
        .ok();
}

fn spawn_manual_update_check(
    latest_release: Arc<Mutex<Option<updater::ReleaseInfo>>>,
    state_tx: Sender<AppState>,
    ctrl_tx: Sender<ControlEvent>,
    updating_flag: Arc<AtomicBool>,
    restart_after_exit: Arc<AtomicBool>,
) {
    thread::Builder::new()
        .name("voxtype-update-manual".into())
        .spawn(move || {
            match updater::check_for_update(updater::DEFAULT_GITHUB_REPO) {
                Ok(Some(release)) => {
                    let ver = release.version.clone();
                    if let Ok(mut guard) = latest_release.lock() {
                        *guard = Some(release.clone());
                    }
                    let _ = state_tx.send(AppState::UpdateAvailable { version: ver });
                    prompt_and_apply_update(
                        release,
                        state_tx,
                        ctrl_tx,
                        updating_flag,
                        restart_after_exit,
                    );
                }
                Ok(None) => {
                    send_desktop_notice(
                        "VoxType Up to Date",
                        &format!("You are running the latest version (v{APP_VERSION})."),
                    );
                }
                Err(err) => {
                    log::warn!("Manual update check failed: {err:#}");
                    send_desktop_notice("Update Check Failed", &format!("{err}"));
                }
            }
        })
        .ok();
}

fn run_coordinator_loop(
    mut cfg: AppConfig,
    ctrl_rx: Receiver<ControlEvent>,
    ctrl_tx: Sender<ControlEvent>,
    state_tx: Sender<AppState>,
    release_waiter: Option<HotkeyReleaseWaiter>,
    latest_release: Arc<Mutex<Option<updater::ReleaseInfo>>>,
    restart_after_exit: Arc<AtomicBool>,
) {
    let mut recorder = match AudioRecorder::new() {
        Ok(r) => r,
        Err(err) => {
            let _ = state_tx.send(AppState::Error(format!("Audio init failed: {err}")));
            return;
        }
    };

    let mut asr = match AsrEngine::new(&cfg.model_dir) {
        Ok(e) => e,
        Err(err) => {
            let _ = state_tx.send(AppState::Error(format!("ASR init failed: {err}")));
            return;
        }
    };

    let mut injector = match TextInjector::new() {
        Ok(mut i) => {
            if let Some(waiter) = release_waiter.clone() {
                i.set_release_waiter(waiter);
            }
            Some(i)
        }
        Err(err) => {
            log::warn!("TextInjector unavailable ({err:#}); transcription will log only");
            None
        }
    };

    let downloading_flag = Arc::new(AtomicBool::new(false));
    let updating_flag = Arc::new(AtomicBool::new(false));
    if !asr.models_ready() {
        spawn_model_download(cfg.model_dir.clone(), state_tx.clone(), Arc::clone(&downloading_flag));
    }

    let mut is_recording = false;
    let mut record_started_at: Option<Instant> = None;
    let mut done_until: Option<Instant> = None;

    let stop_and_transcribe = |recorder: &mut AudioRecorder,
                               asr: &mut AsrEngine,
                               injector: &mut Option<TextInjector>,
                               cfg: &AppConfig,
                               state_tx: &Sender<AppState>,
                               done_until: &mut Option<Instant>| {
        if cfg.audio_cue {
            recorder.play_cue(false);
        }
        let mut samples = recorder.stop();
        if let Some(wav_path) = std::env::var_os("VOXTYPE_TEST_WAV") {
            let wav_path = PathBuf::from(wav_path);
            if wav_path.exists() {
                match read_wav_16k_mono(&wav_path) {
                    Ok(wav_samples) => {
                        log::info!(
                            "VOXTYPE_TEST_WAV active: transcribing {} samples from {}",
                            wav_samples.len(),
                            wav_path.display()
                        );
                        samples = wav_samples;
                    }
                    Err(err) => {
                        log::error!(
                            "Failed to read VOXTYPE_TEST_WAV ({}): {err:#}",
                            wav_path.display()
                        );
                        let _ = state_tx.send(AppState::Error(format!("Test WAV error: {err}")));
                        return;
                    }
                }
            } else {
                log::warn!(
                    "VOXTYPE_TEST_WAV set to {}, but file does not exist; using mic samples",
                    wav_path.display()
                );
            }
        }
        if samples.len() < 1600 {
            let _ = state_tx.send(AppState::Idle);
            return;
        }
        let _ = state_tx.send(AppState::Transcribing { lang: cfg.language });
        match asr.transcribe(&samples, cfg.language) {
            Ok(text) => {
                let trimmed = text.trim();
                log::info!("Transcribed ({}): {:?}", cfg.language.as_code(), trimmed);
                if !trimmed.is_empty() {
                    if let Some(inj) = injector.as_mut() {
                        if let Err(err) = inj.inject_text(trimmed) {
                            log::error!("Failed to inject text: {err:#}");
                            let _ = state_tx.send(AppState::Error(format!("Paste failed: {err}")));
                            return;
                        }
                    }
                    let preview: String = trimmed.chars().take(24).collect();
                    let _ = state_tx.send(AppState::Done {
                        text_preview: preview,
                    });
                    *done_until = Some(Instant::now() + Duration::from_millis(450));
                } else {
                    let _ = state_tx.send(AppState::Idle);
                }
            }
            Err(err) => {
                log::error!("Transcription failed: {err:#}");
                let _ = state_tx.send(AppState::Error(format!("ASR error: {err}")));
            }
        }
    };

    loop {
        let event = if is_recording {
            match ctrl_rx.recv_timeout(RMS_POLL_INTERVAL) {
                Ok(ev) => Some(ev),
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    if let Some(started) = record_started_at {
                        if started.elapsed() >= MAX_RECORDING_DURATION {
                            log::info!("Max recording duration (60s) reached; stopping");
                            is_recording = false;
                            record_started_at = None;
                            stop_and_transcribe(
                                &mut recorder,
                                &mut asr,
                                &mut injector,
                                &cfg,
                                &state_tx,
                                &mut done_until,
                            );
                            continue;
                        }
                    }
                    let _ = state_tx.try_send(AppState::Recording {
                        lang: cfg.language,
                        rms: recorder.current_rms(),
                    });
                    None
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
            }
        } else if let Some(deadline) = done_until {
            let now = Instant::now();
            if now >= deadline {
                done_until = None;
                let _ = state_tx.send(AppState::Idle);
                continue;
            }
            match ctrl_rx.recv_timeout(deadline - now) {
                Ok(ev) => Some(ev),
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    done_until = None;
                    let _ = state_tx.send(AppState::Idle);
                    continue;
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match ctrl_rx.recv() {
                Ok(ev) => Some(ev),
                Err(_) => break,
            }
        };

        let Some(ev) = event else { continue };
        log::debug!("Received control event: {ev:?}");
        match ev {
            ControlEvent::HotkeyPressed => {
                done_until = None;
                if downloading_flag.load(Ordering::SeqCst) || !asr.models_ready() {
                    if !downloading_flag.load(Ordering::SeqCst) {
                        spawn_model_download(
                            cfg.model_dir.clone(),
                            state_tx.clone(),
                            Arc::clone(&downloading_flag),
                        );
                    }
                    continue;
                }
                match cfg.hotkey_mode {
                    HotkeyMode::Toggle => {
                        if !is_recording {
                            if let Err(err) = recorder.start() {
                                let test_wav_ready = std::env::var_os("VOXTYPE_TEST_WAV")
                                    .is_some_and(|p| Path::new(&p).exists());
                                if test_wav_ready {
                                    log::warn!(
                                        "Mic unavailable ({err}); continuing because VOXTYPE_TEST_WAV is set"
                                    );
                                } else {
                                    let _ = state_tx.send(AppState::Error(format!("Mic error: {err}")));
                                    continue;
                                }
                            }
                            if cfg.audio_cue {
                                recorder.play_cue(true);
                            }
                            is_recording = true;
                            record_started_at = Some(Instant::now());
                            let _ = state_tx.send(AppState::Recording {
                                lang: cfg.language,
                                rms: 0.0,
                            });
                        } else {
                            is_recording = false;
                            record_started_at = None;
                            stop_and_transcribe(
                                &mut recorder,
                                &mut asr,
                                &mut injector,
                                &cfg,
                                &state_tx,
                                &mut done_until,
                            );
                        }
                    }
                    HotkeyMode::HoldToTalk => {
                        if !is_recording {
                            if let Err(err) = recorder.start() {
                                let test_wav_ready = std::env::var_os("VOXTYPE_TEST_WAV")
                                    .is_some_and(|p| Path::new(&p).exists());
                                if test_wav_ready {
                                    log::warn!(
                                        "Mic unavailable ({err}); continuing because VOXTYPE_TEST_WAV is set"
                                    );
                                } else {
                                    let _ = state_tx.send(AppState::Error(format!("Mic error: {err}")));
                                    continue;
                                }
                            }
                            if cfg.audio_cue {
                                recorder.play_cue(true);
                            }
                            is_recording = true;
                            record_started_at = Some(Instant::now());
                            let _ = state_tx.send(AppState::Recording {
                                lang: cfg.language,
                                rms: 0.0,
                            });
                        }
                    }
                }
            }
            ControlEvent::HotkeyReleased => {
                if cfg.hotkey_mode == HotkeyMode::HoldToTalk && is_recording {
                    is_recording = false;
                    record_started_at = None;
                    stop_and_transcribe(
                        &mut recorder,
                        &mut asr,
                        &mut injector,
                        &cfg,
                        &state_tx,
                        &mut done_until,
                    );
                }
            }
            ControlEvent::CancelRecording => {
                if is_recording {
                    log::info!("Recording cancelled via Esc");
                    is_recording = false;
                    record_started_at = None;
                    if cfg.audio_cue {
                        recorder.play_cue(false);
                    }
                    let _ = recorder.stop();
                    let _ = state_tx.send(AppState::Idle);
                }
            }
            ControlEvent::ToggleLanguage => {
                cfg.language = cfg.language.toggle();
                let _ = cfg.save();
                if is_recording {
                    let _ = state_tx.try_send(AppState::Recording {
                        lang: cfg.language,
                        rms: recorder.current_rms(),
                    });
                } else {
                    let _ = state_tx.send(AppState::SyncLanguage(cfg.language));
                }
            }
            ControlEvent::SetLanguage(lang) => {
                cfg.language = lang;
                let _ = cfg.save();
            }
            ControlEvent::SetHotkeyMode(mode) => {
                cfg.hotkey_mode = mode;
                if let Some(waiter) = &release_waiter {
                    waiter.set_hotkey_mode(mode);
                }
                let _ = cfg.save();
            }
            ControlEvent::SetAudioCue(enabled) => {
                cfg.audio_cue = enabled;
                let _ = cfg.save();
            }
            ControlEvent::SetAutostart(enabled) => {
                if let Err(err) = set_autostart_enabled(enabled) {
                    log::warn!("Failed to update autostart: {err:#}");
                }
            }
            ControlEvent::DownloadModels => {
                spawn_model_download(
                    cfg.model_dir.clone(),
                    state_tx.clone(),
                    Arc::clone(&downloading_flag),
                );
            }
            ControlEvent::CheckForUpdates => {
                spawn_manual_update_check(
                    Arc::clone(&latest_release),
                    state_tx.clone(),
                    ctrl_tx.clone(),
                    Arc::clone(&updating_flag),
                    Arc::clone(&restart_after_exit),
                );
            }
            ControlEvent::PromptAndApplyUpdate => {
                let cached = latest_release.lock().ok().and_then(|g| g.clone());
                if let Some(release) = cached {
                    prompt_and_apply_update(
                        release,
                        state_tx.clone(),
                        ctrl_tx.clone(),
                        Arc::clone(&updating_flag),
                        Arc::clone(&restart_after_exit),
                    );
                } else {
                    spawn_manual_update_check(
                        Arc::clone(&latest_release),
                        state_tx.clone(),
                        ctrl_tx.clone(),
                        Arc::clone(&updating_flag),
                        Arc::clone(&restart_after_exit),
                    );
                }
            }
            ControlEvent::Quit => {
                if is_recording {
                    let _ = recorder.stop();
                }
                break;
            }
        }
    }
    let _ = state_tx.send(AppState::Shutdown);
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let cfg = AppConfig::load();

    match parse_cli_args()? {
        CliAction::DownloadModels => {
            AsrEngine::ensure_models(&cfg.model_dir, |model, progress| {
                let pct = (progress * 100.0).round() as u32;
                log::info!("Downloading {model}: {pct}%");
            })?;
            println!("Models ready at {}", cfg.model_dir.display());
            return Ok(());
        }
        CliAction::CheckUpdate => {
            let release = updater::fetch_latest_release(updater::DEFAULT_GITHUB_REPO)?;
            println!("Current version: v{APP_VERSION}");
            println!("Latest release:  v{}", release.version);
            if updater::is_newer_version(APP_VERSION, &release.version) {
                println!("Status: Update available ({})", release.html_url);
                if !release.notes.is_empty() {
                    println!("\nRelease Notes:\n{}", release.notes);
                }
            } else {
                println!("Status: Up to date");
            }
            return Ok(());
        }
        CliAction::TestWav { path, lang } => {
            AsrEngine::ensure_models(&cfg.model_dir, |_, _| {})?;
            let mut asr = AsrEngine::new(&cfg.model_dir)?;
            let samples = read_wav_16k_mono(&path)?;
            let t0 = Instant::now();
            let text = asr.transcribe(&samples, lang)?;
            let elapsed = t0.elapsed();
            let audio_secs = samples.len() as f64 / 16_000.0;
            let rtf = if audio_secs > 0.0 {
                elapsed.as_secs_f64() / audio_secs
            } else {
                0.0
            };
            println!("{text}");
            eprintln!(
                "[lang={}] audio={:.2}s infer={:.3}s RTF={:.3}",
                lang.as_code(),
                audio_secs,
                elapsed.as_secs_f64(),
                rtf
            );
            return Ok(());
        }
        CliAction::RunDaemon => {}
    }

    check_system_dependencies();
    ensure_desktop_launcher();

    let (ctrl_tx, ctrl_rx) = unbounded::<ControlEvent>();
    let (state_tx, state_rx) = bounded::<AppState>(64);

    let ctrl_c_tx = ctrl_tx.clone();
    let _ = ctrlc::set_handler(move || {
        let _ = ctrl_c_tx.send(ControlEvent::Quit);
    });

    let hotkey_handle = match HotkeyListener::start_with_options(
        ctrl_tx.clone(),
        &cfg.hotkey,
        &cfg.lang_hotkey,
        cfg.hotkey_mode,
        cfg.hold_activation_delay_ms,
    ) {
        Ok(h) => Some(h),
        Err(err) => {
            log::warn!("Global hotkey listener unavailable ({err:#})");
            None
        }
    };
    let release_waiter = hotkey_handle.as_ref().map(HotkeyListener::release_waiter);

    let latest_release: Arc<Mutex<Option<updater::ReleaseInfo>>> = Arc::new(Mutex::new(None));
    let restart_after_exit = Arc::new(AtomicBool::new(false));
    if cfg.auto_check_updates {
        spawn_auto_update_checker(Arc::clone(&latest_release), state_tx.clone());
    }

    let coord_cfg = cfg.clone();
    let coord_ctrl_tx = ctrl_tx.clone();
    let coord_latest = Arc::clone(&latest_release);
    let coord_restart = Arc::clone(&restart_after_exit);
    let coord_handle = thread::Builder::new()
        .name("voxtype-coordinator".into())
        .spawn(move || {
            run_coordinator_loop(
                coord_cfg,
                ctrl_rx,
                coord_ctrl_tx,
                state_tx,
                release_waiter,
                coord_latest,
                coord_restart,
            );
        })
        .context("failed to spawn coordinator thread")?;

    let ui_res = ui_overlay::run_ui_loop(state_rx, ctrl_tx.clone(), cfg);
    let _ = ctrl_tx.send(ControlEvent::Quit);
    let _ = coord_handle.join();
    if restart_after_exit.load(Ordering::SeqCst) {
        use std::os::unix::process::CommandExt;
        let err = Command::new("/usr/bin/voxtype").exec();
        log::error!("Failed to exec /usr/bin/voxtype after update: {err}");
    }
    ui_res
}
