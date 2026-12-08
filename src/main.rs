mod updater;

use anyhow::{Context, Result};
use asr_engine::{read_wav_16k_mono, AsrEngine};
use audio_input::AudioRecorder;
use core_types::{AppConfig, AppState, ControlEvent, HotkeyMode, Language, APP_VERSION};
use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use hotkey_inject::{HotkeyListener, HotkeyReleaseWaiter, TextInjector};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const MAX_RECORDING_DURATION: Duration = Duration::from_secs(60);
const RMS_POLL_INTERVAL: Duration = Duration::from_millis(33);
const DONE_DISPLAY_DURATION: Duration = Duration::from_millis(450);
const MIN_RECORDING_SAMPLES: usize = 1600;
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
                    "VibeZap - Lightweight CPU-only Vietnamese & English Voice Input\n\n\
                     Usage:\n  \
                       vibezap                        Run tray & hotkey daemon\n  \
                       vibezap --download-models      Download VI & EN ONNX models and exit\n  \
                       vibezap --check-update         Check GitHub Releases for a newer version\n  \
                       vibezap --test-wav <FILE>      Transcribe a WAV file and print text\n  \
                       vibezap --lang <vi|en>         Language for --test-wav (default: vi)"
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
            "--title=VibeZap — System Permissions Required",
            "--width=440",
            "--ok-label=Grant Permissions",
            "--cancel-label=Later",
            "--text=VibeZap needs permission to read global hotkeys (/dev/input) and inject text (/dev/uinput).\n\nGrant permissions now? (You will be asked for your password.)",
        ])
        .status();
    if !matches!(ask, Ok(s) if s.success()) {
        return false;
    }

    let script = r#"
set -e
USER_NAME="$1"
modprobe uinput 2>/dev/null || true
if [ ! -f /lib/udev/rules.d/60-vibezap-uinput.rules ]; then
  printf 'KERNEL=="uinput", GROUP="input", MODE="0660", TAG+="uaccess", OPTIONS+="static_node=uinput"\n' > /lib/udev/rules.d/60-vibezap-uinput.rules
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
        .args(["sh", "-c", script, "vibezap-setup", &user])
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
                    "--app-name=VibeZap",
                    "--urgency=normal",
                    "VibeZap: Missing System Dependencies",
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
         Name=VibeZap\n\
         Comment=Lightweight CPU-only Vietnamese & English voice typing\n\
         Exec=\"{exec_path}\"\n\
         Icon=vibezap\n\
         Terminal=false\n\
         Categories=Utility;Audio;\n\
         StartupNotify=false\n"
    )
}

fn ensure_desktop_launcher() {
    if Path::new("/usr/share/applications/vibezap.desktop").exists() {
        return;
    }
    let Some(base) = directories::BaseDirs::new() else {
        return;
    };
    let exe = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "vibezap".to_string());
    let app_dir = base.data_local_dir().join("applications");
    if std::fs::create_dir_all(&app_dir).is_ok() {
        let _ = std::fs::write(app_dir.join("vibezap.desktop"), desktop_entry_contents(&exe));
    }
}

fn set_autostart_enabled(enabled: bool) -> Result<()> {
    let base = directories::BaseDirs::new().context("failed to resolve XDG directories")?;
    let autostart_dir = base.config_dir().join("autostart");
    let desktop_path = autostart_dir.join("vibezap.desktop");
    if enabled {
        std::fs::create_dir_all(&autostart_dir)?;
        let exe = if updater::is_installed_via_deb() {
            "/usr/bin/vibezap".to_string()
        } else {
            std::env::current_exe()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| "vibezap".to_string())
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
        .name("vibezap-model-download".into())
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
        .args(["--app-name=VibeZap", summary, body])
        .status();
}

fn spawn_auto_update_checker(
    latest_release: Arc<Mutex<Option<updater::ReleaseInfo>>>,
    state_tx: Sender<AppState>,
) {
    thread::Builder::new()
        .name("vibezap-update-checker".into())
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
                                &format!("VibeZap v{ver} Available"),
                                "Click 'Update Available' in the tray menu to view release notes and update.",
                            );
                            notified_version = Some(ver);
                        }
                    }
                    Ok(None) => log::debug!("VibeZap is up to date (v{APP_VERSION})"),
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
        .name("vibezap-update-apply".into())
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
                                "VibeZap Updated",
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
        .name("vibezap-update-manual".into())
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
                        "VibeZap Up to Date",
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

trait Recorder {
    fn start(&mut self) -> Result<()>;
    fn stop(&mut self) -> Vec<f32>;
    fn current_rms(&self) -> f32;
    fn play_cue(&self, start: bool);
}

impl Recorder for AudioRecorder {
    fn start(&mut self) -> Result<()> {
        AudioRecorder::start(self)
    }

    fn stop(&mut self) -> Vec<f32> {
        AudioRecorder::stop(self)
    }

    fn current_rms(&self) -> f32 {
        AudioRecorder::current_rms(self)
    }

    fn play_cue(&self, start: bool) {
        AudioRecorder::play_cue(self, start)
    }
}

trait Transcriber {
    fn models_ready(&self) -> bool;
    fn transcribe(&mut self, samples: &[f32], lang: Language) -> Result<String>;
}

impl Transcriber for AsrEngine {
    fn models_ready(&self) -> bool {
        AsrEngine::models_ready(self)
    }

    fn transcribe(&mut self, samples: &[f32], lang: Language) -> Result<String> {
        AsrEngine::transcribe(self, samples, lang)
    }
}

trait Injector {
    fn inject_text(&mut self, text: &str) -> Result<()>;
}

impl Injector for TextInjector {
    fn inject_text(&mut self, text: &str) -> Result<()> {
        TextInjector::inject_text(self, text)
    }
}

trait ModeSync {
    fn set_hotkey_mode(&self, mode: HotkeyMode);
}

impl ModeSync for HotkeyReleaseWaiter {
    fn set_hotkey_mode(&self, mode: HotkeyMode) {
        HotkeyReleaseWaiter::set_hotkey_mode(self, mode);
    }
}

impl<T: ModeSync> ModeSync for Option<T> {
    fn set_hotkey_mode(&self, mode: HotkeyMode) {
        if let Some(inner) = self {
            inner.set_hotkey_mode(mode);
        }
    }
}

trait Clock {
    type Instant: Copy + Ord + std::fmt::Debug;

    fn now(&self) -> Self::Instant;
    fn elapsed_since(&self, earlier: Self::Instant) -> Duration;
    fn add(&self, instant: Self::Instant, duration: Duration) -> Self::Instant;
    fn saturating_duration_between(&self, earlier: Self::Instant, later: Self::Instant) -> Duration;
}

struct SystemClock;

impl Clock for SystemClock {
    type Instant = Instant;

    fn now(&self) -> Self::Instant {
        Instant::now()
    }

    fn elapsed_since(&self, earlier: Self::Instant) -> Duration {
        earlier.elapsed()
    }

    fn add(&self, instant: Self::Instant, duration: Duration) -> Self::Instant {
        instant + duration
    }

    fn saturating_duration_between(&self, earlier: Self::Instant, later: Self::Instant) -> Duration {
        later.saturating_duration_since(earlier)
    }
}

trait CoordinatorEffects {
    fn save_config(&mut self, cfg: &AppConfig);
    fn set_autostart(&mut self, enabled: bool);
    fn trigger_model_download(
        &mut self,
        model_dir: &Path,
        state_tx: &Sender<AppState>,
        downloading_flag: &Arc<AtomicBool>,
    );
    fn check_for_updates(&mut self, state_tx: &Sender<AppState>);
    fn prompt_and_apply_update(&mut self, state_tx: &Sender<AppState>);
}

struct DaemonEffects {
    ctrl_tx: Sender<ControlEvent>,
    latest_release: Arc<Mutex<Option<updater::ReleaseInfo>>>,
    updating_flag: Arc<AtomicBool>,
    restart_after_exit: Arc<AtomicBool>,
}

impl CoordinatorEffects for DaemonEffects {
    fn save_config(&mut self, cfg: &AppConfig) {
        let _ = cfg.save();
    }

    fn set_autostart(&mut self, enabled: bool) {
        if let Err(err) = set_autostart_enabled(enabled) {
            log::warn!("Failed to update autostart: {err:#}");
        }
    }

    fn trigger_model_download(
        &mut self,
        model_dir: &Path,
        state_tx: &Sender<AppState>,
        downloading_flag: &Arc<AtomicBool>,
    ) {
        spawn_model_download(
            model_dir.to_path_buf(),
            state_tx.clone(),
            Arc::clone(downloading_flag),
        );
    }

    fn check_for_updates(&mut self, state_tx: &Sender<AppState>) {
        spawn_manual_update_check(
            Arc::clone(&self.latest_release),
            state_tx.clone(),
            self.ctrl_tx.clone(),
            Arc::clone(&self.updating_flag),
            Arc::clone(&self.restart_after_exit),
        );
    }

    fn prompt_and_apply_update(&mut self, state_tx: &Sender<AppState>) {
        let cached = self.latest_release.lock().ok().and_then(|g| g.clone());
        if let Some(release) = cached {
            prompt_and_apply_update(
                release,
                state_tx.clone(),
                self.ctrl_tx.clone(),
                Arc::clone(&self.updating_flag),
                Arc::clone(&self.restart_after_exit),
            );
        } else {
            self.check_for_updates(state_tx);
        }
    }
}

struct Coordinator<R, T, I, M, C: Clock, E> {
    cfg: AppConfig,
    recorder: R,
    transcriber: T,
    injector: Option<I>,
    mode_sync: M,
    clock: C,
    effects: E,
    ctrl_rx: Receiver<ControlEvent>,
    state_tx: Sender<AppState>,
    downloading_flag: Arc<AtomicBool>,
    test_wav_path: Option<PathBuf>,
    rms_poll_interval: Duration,
    is_recording: bool,
    record_started_at: Option<C::Instant>,
    done_until: Option<C::Instant>,
    pending_events: VecDeque<ControlEvent>,
}

impl<R, T, I, M, C, E> Coordinator<R, T, I, M, C, E>
where
    R: Recorder,
    T: Transcriber,
    I: Injector,
    M: ModeSync,
    C: Clock,
    E: CoordinatorEffects,
{
    #[allow(clippy::too_many_arguments)]
    fn new(
        cfg: AppConfig,
        recorder: R,
        transcriber: T,
        injector: Option<I>,
        mode_sync: M,
        clock: C,
        effects: E,
        ctrl_rx: Receiver<ControlEvent>,
        state_tx: Sender<AppState>,
        downloading_flag: Arc<AtomicBool>,
        test_wav_path: Option<PathBuf>,
    ) -> Self {
        Self {
            cfg,
            recorder,
            transcriber,
            injector,
            mode_sync,
            clock,
            effects,
            ctrl_rx,
            state_tx,
            downloading_flag,
            test_wav_path,
            rms_poll_interval: RMS_POLL_INTERVAL,
            is_recording: false,
            record_started_at: None,
            done_until: None,
            pending_events: VecDeque::new(),
        }
    }

    fn start_recording(&mut self) {
        // Play start cue before opening capture stream to prevent cue bleed and ALSA races.
        if self.cfg.audio_cue {
            self.recorder.play_cue(true);
        }
        if let Err(err) = self.recorder.start() {
            let test_wav_ready = self.test_wav_path.as_ref().is_some_and(|p| p.exists());
            if test_wav_ready {
                log::warn!(
                    "Mic unavailable ({err}); continuing because VIBEZAP_TEST_WAV is set"
                );
            } else {
                self.done_until = None;
                let _ = self
                    .state_tx
                    .send(AppState::Error(format!("Mic error: {err}")));
                return;
            }
        }
        self.done_until = None;
        self.is_recording = true;
        self.record_started_at = Some(self.clock.now());
        let _ = self.state_tx.send(AppState::Recording {
            lang: self.cfg.language,
            rms: 0.0,
        });
    }

    fn cancel_active_recording(&mut self, reason: &str) {
        if !self.is_recording {
            return;
        }
        log::info!("{reason}");
        self.is_recording = false;
        self.record_started_at = None;
        let _ = self.recorder.stop();
        if self.cfg.audio_cue {
            self.recorder.play_cue(false);
        }
        let _ = self.state_tx.send(AppState::Idle);
    }

    fn finish_recording_and_transcribe(&mut self) {
        self.is_recording = false;
        self.record_started_at = None;
        self.stop_and_transcribe();
        self.drain_stale_hotkey_events();
    }

    fn stop_and_transcribe(&mut self) {
        // Stop capture before playing stop cue so the descending chime cannot bleed into audio.
        let mut samples = self.recorder.stop();
        if self.cfg.audio_cue {
            self.recorder.play_cue(false);
        }
        if let Some(wav_path) = self.test_wav_path.as_ref() {
            if wav_path.exists() {
                match read_wav_16k_mono(wav_path) {
                    Ok(wav_samples) => {
                        log::info!(
                            "VIBEZAP_TEST_WAV active: transcribing {} samples from {}",
                            wav_samples.len(),
                            wav_path.display()
                        );
                        samples = wav_samples;
                    }
                    Err(err) => {
                        log::error!(
                            "Failed to read VIBEZAP_TEST_WAV ({}): {err:#}",
                            wav_path.display()
                        );
                        let _ = self
                            .state_tx
                            .send(AppState::Error(format!("Test WAV error: {err}")));
                        return;
                    }
                }
            } else {
                log::warn!(
                    "VIBEZAP_TEST_WAV set to {}, but file does not exist; using mic samples",
                    wav_path.display()
                );
            }
        }
        if samples.len() < MIN_RECORDING_SAMPLES {
            log::info!(
                "Dropping short recording: {} samples (< {} min threshold, ~{:.0}ms at 16kHz); returning to Idle",
                samples.len(),
                MIN_RECORDING_SAMPLES,
                samples.len() as f64 / 16.0
            );
            let _ = self.state_tx.send(AppState::Idle);
            return;
        }
        let _ = self.state_tx.send(AppState::Transcribing {
            lang: self.cfg.language,
        });
        match self.transcriber.transcribe(&samples, self.cfg.language) {
            Ok(text) => {
                let trimmed = text.trim();
                log::info!(
                    "Transcribed ({}): {:?}",
                    self.cfg.language.as_code(),
                    trimmed
                );
                if !trimmed.is_empty() {
                    if let Some(inj) = self.injector.as_mut() {
                        if let Err(err) = inj.inject_text(trimmed) {
                            log::error!("Failed to inject text: {err:#}");
                            let _ = self
                                .state_tx
                                .send(AppState::Error(format!("Paste failed: {err}")));
                            return;
                        }
                    }
                    let preview: String = trimmed.chars().take(24).collect();
                    let _ = self.state_tx.send(AppState::Done {
                        text_preview: preview,
                    });
                    self.done_until = Some(self.clock.add(self.clock.now(), DONE_DISPLAY_DURATION));
                } else {
                    let _ = self.state_tx.send(AppState::Idle);
                }
            }
            Err(err) => {
                log::error!("Transcription failed: {err:#}");
                let _ = self
                    .state_tx
                    .send(AppState::Error(format!("ASR error: {err}")));
            }
        }
    }

    fn drain_stale_hotkey_events(&mut self) {
        while let Ok(queued) = self.ctrl_rx.try_recv() {
            match queued {
                ControlEvent::HotkeyPressed | ControlEvent::HotkeyReleased => {
                    log::debug!(
                        "Discarding stale hotkey event queued during stop_and_transcribe: {queued:?}"
                    );
                }
                other => self.pending_events.push_back(other),
            }
        }
    }

    fn check_timeouts(&mut self) -> bool {
        if self.is_recording {
            if let Some(started) = self.record_started_at {
                if self.clock.elapsed_since(started) >= MAX_RECORDING_DURATION {
                    log::info!("Max recording duration (60s) reached; stopping");
                    self.finish_recording_and_transcribe();
                    return true;
                }
            }
        } else if let Some(deadline) = self.done_until {
            if self.clock.now() >= deadline {
                self.done_until = None;
                let _ = self.state_tx.send(AppState::Idle);
                return true;
            }
        }
        false
    }

    fn handle_event(&mut self, ev: ControlEvent) -> bool {
        log::debug!("Received control event: {ev:?}");
        match ev {
            ControlEvent::HotkeyPressed => {
                if self.downloading_flag.load(Ordering::SeqCst) || !self.transcriber.models_ready()
                {
                    if !self.downloading_flag.load(Ordering::SeqCst) {
                        self.effects.trigger_model_download(
                            &self.cfg.model_dir,
                            &self.state_tx,
                            &self.downloading_flag,
                        );
                    }
                    return true;
                }
                match self.cfg.hotkey_mode {
                    HotkeyMode::Toggle => {
                        if !self.is_recording {
                            self.start_recording();
                        } else {
                            self.finish_recording_and_transcribe();
                        }
                    }
                    HotkeyMode::HoldToTalk => {
                        if !self.is_recording {
                            self.start_recording();
                        }
                    }
                }
            }
            ControlEvent::HotkeyReleased => {
                if self.cfg.hotkey_mode == HotkeyMode::HoldToTalk && self.is_recording {
                    self.finish_recording_and_transcribe();
                }
            }
            ControlEvent::CancelRecording => {
                self.cancel_active_recording("Recording cancelled via Esc");
            }
            ControlEvent::ToggleLanguage => {
                self.cfg.language = self.cfg.language.toggle();
                self.effects.save_config(&self.cfg);
                if self.is_recording {
                    let _ = self.state_tx.try_send(AppState::Recording {
                        lang: self.cfg.language,
                        rms: self.recorder.current_rms(),
                    });
                } else {
                    let _ = self
                        .state_tx
                        .send(AppState::SyncLanguage(self.cfg.language));
                }
            }
            ControlEvent::SetLanguage(lang) => {
                self.cfg.language = lang;
                self.effects.save_config(&self.cfg);
            }
            ControlEvent::SetHotkeyMode(mode) => {
                if self.is_recording && self.cfg.hotkey_mode != mode {
                    self.cancel_active_recording(&format!(
                        "Hotkey mode changed from {:?} to {:?} mid-recording; cancelling active recording",
                        self.cfg.hotkey_mode, mode
                    ));
                }
                self.cfg.hotkey_mode = mode;
                self.mode_sync.set_hotkey_mode(mode);
                self.effects.save_config(&self.cfg);
            }
            ControlEvent::SetAudioCue(enabled) => {
                self.cfg.audio_cue = enabled;
                self.effects.save_config(&self.cfg);
            }
            ControlEvent::SetAutostart(enabled) => {
                self.effects.set_autostart(enabled);
            }
            ControlEvent::DownloadModels => {
                self.effects.trigger_model_download(
                    &self.cfg.model_dir,
                    &self.state_tx,
                    &self.downloading_flag,
                );
            }
            ControlEvent::CheckForUpdates => {
                self.effects.check_for_updates(&self.state_tx);
            }
            ControlEvent::PromptAndApplyUpdate => {
                self.effects.prompt_and_apply_update(&self.state_tx);
            }
            ControlEvent::Quit => {
                if self.is_recording {
                    self.is_recording = false;
                    self.record_started_at = None;
                    let _ = self.recorder.stop();
                }
                return false;
            }
        }
        true
    }

    #[cfg(test)]
    fn process_ready(&mut self) -> bool {
        loop {
            self.check_timeouts();
            if let Some(ev) = self.pending_events.pop_front() {
                if !self.handle_event(ev) {
                    return false;
                }
                continue;
            }
            match self.ctrl_rx.try_recv() {
                Ok(ev) => {
                    if !self.handle_event(ev) {
                        return false;
                    }
                }
                Err(crossbeam_channel::TryRecvError::Empty) => return true,
                Err(crossbeam_channel::TryRecvError::Disconnected) => return false,
            }
        }
    }

    fn run(&mut self) {
        loop {
            if self.check_timeouts() {
                continue;
            }
            if let Some(ev) = self.pending_events.pop_front() {
                if !self.handle_event(ev) {
                    break;
                }
                continue;
            }

            let event = if self.is_recording {
                let wait_dur = self
                    .record_started_at
                    .map(|started| {
                        let remaining = MAX_RECORDING_DURATION
                            .saturating_sub(self.clock.elapsed_since(started));
                        self.rms_poll_interval.min(remaining)
                    })
                    .unwrap_or(self.rms_poll_interval);

                match self.ctrl_rx.recv_timeout(wait_dur) {
                    Ok(ev) => Some(ev),
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                        if !self.check_timeouts() {
                            let _ = self.state_tx.try_send(AppState::Recording {
                                lang: self.cfg.language,
                                rms: self.recorder.current_rms(),
                            });
                        }
                        None
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                }
            } else if let Some(deadline) = self.done_until {
                let remaining = self
                    .clock
                    .saturating_duration_between(self.clock.now(), deadline);
                if remaining.is_zero() {
                    self.done_until = None;
                    let _ = self.state_tx.send(AppState::Idle);
                    continue;
                }
                match self.ctrl_rx.recv_timeout(remaining) {
                    Ok(ev) => Some(ev),
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                        self.check_timeouts();
                        None
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                }
            } else {
                match self.ctrl_rx.recv() {
                    Ok(ev) => Some(ev),
                    Err(_) => break,
                }
            };

            let Some(ev) = event else { continue };
            if !self.handle_event(ev) {
                break;
            }
        }
        let _ = self.state_tx.send(AppState::Shutdown);
    }
}

fn run_coordinator_loop(
    cfg: AppConfig,
    ctrl_rx: Receiver<ControlEvent>,
    ctrl_tx: Sender<ControlEvent>,
    state_tx: Sender<AppState>,
    release_waiter: Option<HotkeyReleaseWaiter>,
    latest_release: Arc<Mutex<Option<updater::ReleaseInfo>>>,
    restart_after_exit: Arc<AtomicBool>,
) {
    let recorder = match AudioRecorder::new() {
        Ok(r) => r,
        Err(err) => {
            let _ = state_tx.send(AppState::Error(format!("Audio init failed: {err}")));
            return;
        }
    };

    let asr = match AsrEngine::new(&cfg.model_dir) {
        Ok(e) => e,
        Err(err) => {
            let _ = state_tx.send(AppState::Error(format!("ASR init failed: {err}")));
            return;
        }
    };

    let injector = match TextInjector::new() {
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
        spawn_model_download(
            cfg.model_dir.clone(),
            state_tx.clone(),
            Arc::clone(&downloading_flag),
        );
    }

    let effects = DaemonEffects {
        ctrl_tx,
        latest_release,
        updating_flag,
        restart_after_exit,
    };
    let test_wav_path = std::env::var_os("VIBEZAP_TEST_WAV").map(PathBuf::from);
    let mut coordinator = Coordinator::new(
        cfg,
        recorder,
        asr,
        injector,
        release_waiter,
        SystemClock,
        effects,
        ctrl_rx,
        state_tx,
        downloading_flag,
        test_wav_path,
    );
    coordinator.run();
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
        .name("vibezap-coordinator".into())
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
        let err = Command::new("/usr/bin/vibezap").exec();
        log::error!("Failed to exec /usr/bin/vibezap after update: {err}");
    }
    ui_res
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::anyhow;
    use crossbeam_channel::Receiver;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum RecorderCall {
        PlayCue(bool),
        Start,
        Stop,
    }

    struct FakeRecorder {
        calls: Vec<RecorderCall>,
        start_results: VecDeque<Result<()>>,
        stop_samples: VecDeque<Vec<f32>>,
        default_samples: Vec<f32>,
        rms: f32,
    }

    impl FakeRecorder {
        fn new(default_len: usize) -> Self {
            Self {
                calls: Vec::new(),
                start_results: VecDeque::new(),
                stop_samples: VecDeque::new(),
                default_samples: vec![0.1; default_len],
                rms: 0.25,
            }
        }
    }

    #[derive(Clone)]
    struct SharedRecorder {
        inner: Arc<Mutex<FakeRecorder>>,
    }

    impl SharedRecorder {
        fn new(default_len: usize) -> Self {
            Self {
                inner: Arc::new(Mutex::new(FakeRecorder::new(default_len))),
            }
        }

        fn take_calls(&self) -> Vec<RecorderCall> {
            std::mem::take(&mut self.inner.lock().unwrap().calls)
        }

        fn push_start_result(&self, res: Result<()>) {
            self.inner.lock().unwrap().start_results.push_back(res);
        }

        fn push_stop_samples(&self, samples: Vec<f32>) {
            self.inner.lock().unwrap().stop_samples.push_back(samples);
        }
    }

    impl Recorder for SharedRecorder {
        fn start(&mut self) -> Result<()> {
            let mut g = self.inner.lock().unwrap();
            g.calls.push(RecorderCall::Start);
            g.start_results.pop_front().unwrap_or(Ok(()))
        }

        fn stop(&mut self) -> Vec<f32> {
            let mut g = self.inner.lock().unwrap();
            g.calls.push(RecorderCall::Stop);
            g.stop_samples
                .pop_front()
                .unwrap_or_else(|| g.default_samples.clone())
        }

        fn current_rms(&self) -> f32 {
            self.inner.lock().unwrap().rms
        }

        fn play_cue(&self, start: bool) {
            self.inner
                .lock()
                .unwrap()
                .calls
                .push(RecorderCall::PlayCue(start));
        }
    }

    type TranscribeHook = Box<dyn FnMut(&[f32], Language) + Send>;

    struct FakeTranscriber {
        ready: Arc<AtomicBool>,
        results: VecDeque<Result<String>>,
        calls: Vec<(usize, Language)>,
        on_transcribe: Option<TranscribeHook>,
    }

    impl FakeTranscriber {
        fn new() -> Self {
            Self {
                ready: Arc::new(AtomicBool::new(true)),
                results: VecDeque::new(),
                calls: Vec::new(),
                on_transcribe: None,
            }
        }
    }

    impl Transcriber for FakeTranscriber {
        fn models_ready(&self) -> bool {
            self.ready.load(Ordering::SeqCst)
        }

        fn transcribe(&mut self, samples: &[f32], lang: Language) -> Result<String> {
            self.calls.push((samples.len(), lang));
            if let Some(hook) = self.on_transcribe.as_mut() {
                hook(samples, lang);
            }
            self.results
                .pop_front()
                .unwrap_or_else(|| Ok("xin chao".to_string()))
        }
    }

    type InjectHook = Box<dyn FnMut(&str) + Send>;

    struct FakeInjector {
        injected: Vec<String>,
        results: VecDeque<Result<()>>,
        on_inject: Option<InjectHook>,
    }

    impl FakeInjector {
        fn new() -> Self {
            Self {
                injected: Vec::new(),
                results: VecDeque::new(),
                on_inject: None,
            }
        }
    }

    impl Injector for FakeInjector {
        fn inject_text(&mut self, text: &str) -> Result<()> {
            if let Some(hook) = self.on_inject.as_mut() {
                hook(text);
            }
            if let Some(Err(err)) = self.results.pop_front() {
                return Err(err);
            }
            self.injected.push(text.to_string());
            Ok(())
        }
    }

    #[derive(Clone, Default)]
    struct FakeModeSync {
        modes: Arc<Mutex<Vec<HotkeyMode>>>,
    }

    impl FakeModeSync {
        fn recorded(&self) -> Vec<HotkeyMode> {
            self.modes.lock().unwrap().clone()
        }
    }

    impl ModeSync for FakeModeSync {
        fn set_hotkey_mode(&self, mode: HotkeyMode) {
            self.modes.lock().unwrap().push(mode);
        }
    }

    #[derive(Clone)]
    struct FakeClock {
        now: Arc<Mutex<Duration>>,
    }

    impl FakeClock {
        fn new() -> Self {
            Self {
                now: Arc::new(Mutex::new(Duration::ZERO)),
            }
        }

        fn advance(&self, delta: Duration) {
            let mut g = self.now.lock().unwrap();
            *g += delta;
        }
    }

    impl Clock for FakeClock {
        type Instant = Duration;

        fn now(&self) -> Self::Instant {
            *self.now.lock().unwrap()
        }

        fn elapsed_since(&self, earlier: Self::Instant) -> Duration {
            self.now().saturating_sub(earlier)
        }

        fn add(&self, instant: Self::Instant, duration: Duration) -> Self::Instant {
            instant + duration
        }

        fn saturating_duration_between(
            &self,
            earlier: Self::Instant,
            later: Self::Instant,
        ) -> Duration {
            later.saturating_sub(earlier)
        }
    }

    #[derive(Default)]
    struct FakeEffects {
        saved_configs: Vec<AppConfig>,
        autostart_calls: Vec<bool>,
        download_triggers: usize,
        update_checks: usize,
        update_prompts: usize,
    }

    impl CoordinatorEffects for FakeEffects {
        fn save_config(&mut self, cfg: &AppConfig) {
            self.saved_configs.push(cfg.clone());
        }

        fn set_autostart(&mut self, enabled: bool) {
            self.autostart_calls.push(enabled);
        }

        fn trigger_model_download(
            &mut self,
            _model_dir: &Path,
            _state_tx: &Sender<AppState>,
            _downloading_flag: &Arc<AtomicBool>,
        ) {
            self.download_triggers += 1;
        }

        fn check_for_updates(&mut self, _state_tx: &Sender<AppState>) {
            self.update_checks += 1;
        }

        fn prompt_and_apply_update(&mut self, _state_tx: &Sender<AppState>) {
            self.update_prompts += 1;
        }
    }

    type TestCoordinator = Coordinator<
        SharedRecorder,
        FakeTranscriber,
        FakeInjector,
        FakeModeSync,
        FakeClock,
        FakeEffects,
    >;

    struct TestHarness {
        coord: TestCoordinator,
        ctrl_tx: Sender<ControlEvent>,
        state_rx: Receiver<AppState>,
        recorder: SharedRecorder,
        mode_sync: FakeModeSync,
        clock: FakeClock,
        models_ready: Arc<AtomicBool>,
    }

    impl TestHarness {
        fn new(hotkey_mode: HotkeyMode) -> Self {
            let mut cfg = AppConfig::default();
            cfg.hotkey_mode = hotkey_mode;
            cfg.language = Language::Vi;
            cfg.audio_cue = true;

            let (ctrl_tx, ctrl_rx) = unbounded();
            let (state_tx, state_rx) = bounded(64);
            let recorder = SharedRecorder::new(3200);
            let transcriber = FakeTranscriber::new();
            let models_ready = Arc::clone(&transcriber.ready);
            let injector = FakeInjector::new();
            let mode_sync = FakeModeSync::default();
            let clock = FakeClock::new();
            let downloading_flag = Arc::new(AtomicBool::new(false));

            let coord = Coordinator::new(
                cfg,
                recorder.clone(),
                transcriber,
                Some(injector),
                mode_sync.clone(),
                clock.clone(),
                FakeEffects::default(),
                ctrl_rx,
                state_tx,
                downloading_flag,
                None,
            );

            Self {
                coord,
                ctrl_tx,
                state_rx,
                recorder,
                mode_sync,
                clock,
                models_ready,
            }
        }

        fn drain_states(&self) -> Vec<AppState> {
            let mut out = Vec::new();
            while let Ok(s) = self.state_rx.try_recv() {
                out.push(s);
            }
            out
        }
    }

    #[test]
    fn hold_to_talk_multi_cycle_cue_order_and_stale_hotkey_discard() {
        let mut h = TestHarness::new(HotkeyMode::HoldToTalk);
        let stale_tx = h.ctrl_tx.clone();
        h.coord.transcriber.on_transcribe = Some(Box::new(move |_, _| {
            // Simulate hotkey bounce/stale press+release + a non-hotkey event queued
            // while synchronous stop_and_transcribe() is blocking the coordinator thread.
            let _ = stale_tx.send(ControlEvent::HotkeyPressed);
            let _ = stale_tx.send(ControlEvent::HotkeyReleased);
            let _ = stale_tx.send(ControlEvent::SetLanguage(Language::En));
        }));
        h.coord
            .transcriber
            .results
            .push_back(Ok("cycle one".into()));
        h.coord
            .transcriber
            .results
            .push_back(Ok("cycle two".into()));

        // Cycle 1: press -> record -> release -> transcribe & inject
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        assert!(h.coord.process_ready());
        assert!(h.coord.is_recording);
        assert_eq!(
            h.recorder.take_calls(),
            vec![RecorderCall::PlayCue(true), RecorderCall::Start]
        );
        assert_eq!(
            h.drain_states(),
            vec![AppState::Recording {
                lang: Language::Vi,
                rms: 0.0,
            }]
        );

        h.ctrl_tx.send(ControlEvent::HotkeyReleased).unwrap();
        assert!(h.coord.process_ready());
        assert!(!h.coord.is_recording);
        // PlayCue(false) MUST happen AFTER Stop!
        assert_eq!(
            h.recorder.take_calls(),
            vec![RecorderCall::Stop, RecorderCall::PlayCue(false)]
        );
        // Stale HotkeyPressed/HotkeyReleased must have been discarded (no phantom cycle 2),
        // while SetLanguage(En) was preserved and applied.
        assert_eq!(h.coord.cfg.language, Language::En);
        assert_eq!(h.coord.transcriber.calls, vec![(3200, Language::Vi)]);
        assert_eq!(
            h.coord.injector.as_ref().unwrap().injected,
            vec!["cycle one"]
        );
        assert_eq!(
            h.drain_states(),
            vec![
                AppState::Transcribing { lang: Language::Vi },
                AppState::Done {
                    text_preview: "cycle one".into()
                }
            ]
        );

        // Advance clock past DONE_DISPLAY_DURATION -> returns to Idle.
        h.clock.advance(DONE_DISPLAY_DURATION);
        assert!(h.coord.process_ready());
        assert_eq!(h.drain_states(), vec![AppState::Idle]);

        // Cycle 2: disable hook so we verify clean second cycle in En.
        h.coord.transcriber.on_transcribe = None;
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        assert!(h.coord.process_ready());
        assert!(h.coord.is_recording);
        assert_eq!(
            h.recorder.take_calls(),
            vec![RecorderCall::PlayCue(true), RecorderCall::Start]
        );

        h.ctrl_tx.send(ControlEvent::HotkeyReleased).unwrap();
        assert!(h.coord.process_ready());
        assert!(!h.coord.is_recording);
        assert_eq!(
            h.recorder.take_calls(),
            vec![RecorderCall::Stop, RecorderCall::PlayCue(false)]
        );
        assert_eq!(
            h.coord.transcriber.calls,
            vec![(3200, Language::Vi), (3200, Language::En)]
        );
        assert_eq!(
            h.coord.injector.as_ref().unwrap().injected,
            vec!["cycle one", "cycle two"]
        );
        assert_eq!(
            h.drain_states(),
            vec![
                AppState::Recording {
                    lang: Language::En,
                    rms: 0.0,
                },
                AppState::Transcribing { lang: Language::En },
                AppState::Done {
                    text_preview: "cycle two".into()
                }
            ]
        );
    }

    #[test]
    fn toggle_mode_multi_cycle_short_sample_drop_and_empty_transcript() {
        let mut h = TestHarness::new(HotkeyMode::Toggle);
        h.coord
            .transcriber
            .results
            .push_back(Ok("  hello toggle  ".into()));
        h.coord
            .transcriber
            .results
            .push_back(Ok("   \n\t ".into()));

        // Cycle 1: HotkeyReleased is ignored in Toggle mode; second HotkeyPressed stops.
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        h.ctrl_tx.send(ControlEvent::HotkeyReleased).unwrap();
        assert!(h.coord.process_ready());
        assert!(h.coord.is_recording);

        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        assert!(h.coord.process_ready());
        assert!(!h.coord.is_recording);
        assert_eq!(
            h.recorder.take_calls(),
            vec![
                RecorderCall::PlayCue(true),
                RecorderCall::Start,
                RecorderCall::Stop,
                RecorderCall::PlayCue(false),
            ]
        );
        assert_eq!(
            h.coord.injector.as_ref().unwrap().injected,
            vec!["hello toggle"]
        );
        assert_eq!(
            h.drain_states(),
            vec![
                AppState::Recording {
                    lang: Language::Vi,
                    rms: 0.0,
                },
                AppState::Transcribing { lang: Language::Vi },
                AppState::Done {
                    text_preview: "hello toggle".into()
                }
            ]
        );

        // Cycle 2: < 1600 samples are dropped cleanly without transcribing.
        h.recorder.push_stop_samples(vec![0.1; 1599]);
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        assert!(h.coord.process_ready());
        assert!(!h.coord.is_recording);
        assert_eq!(h.coord.transcriber.calls.len(), 1);
        assert_eq!(
            h.drain_states(),
            vec![
                AppState::Recording {
                    lang: Language::Vi,
                    rms: 0.0,
                },
                AppState::Idle
            ]
        );

        // Cycle 3: whitespace-only transcript emits Idle and does not inject.
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        assert!(h.coord.process_ready());
        assert_eq!(h.coord.transcriber.calls.len(), 2);
        assert_eq!(
            h.coord.injector.as_ref().unwrap().injected,
            vec!["hello toggle"]
        );
        assert_eq!(
            h.drain_states(),
            vec![
                AppState::Recording {
                    lang: Language::Vi,
                    rms: 0.0,
                },
                AppState::Transcribing { lang: Language::Vi },
                AppState::Idle
            ]
        );
    }

    #[test]
    fn esc_cancel_stops_before_cue_and_allows_clean_next_cycle() {
        let mut h = TestHarness::new(HotkeyMode::HoldToTalk);

        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        assert!(h.coord.process_ready());
        assert!(h.coord.is_recording);

        h.ctrl_tx.send(ControlEvent::CancelRecording).unwrap();
        h.ctrl_tx.send(ControlEvent::HotkeyReleased).unwrap();
        assert!(h.coord.process_ready());
        assert!(!h.coord.is_recording);
        assert!(h.coord.record_started_at.is_none());
        assert!(h.coord.transcriber.calls.is_empty());
        assert!(h.coord.injector.as_ref().unwrap().injected.is_empty());
        assert_eq!(
            h.recorder.take_calls(),
            vec![
                RecorderCall::PlayCue(true),
                RecorderCall::Start,
                RecorderCall::Stop,
                RecorderCall::PlayCue(false),
            ]
        );
        assert_eq!(
            h.drain_states(),
            vec![
                AppState::Recording {
                    lang: Language::Vi,
                    rms: 0.0,
                },
                AppState::Idle
            ]
        );

        // Subsequent cycle works normally.
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        h.ctrl_tx.send(ControlEvent::HotkeyReleased).unwrap();
        assert!(h.coord.process_ready());
        assert_eq!(h.coord.transcriber.calls.len(), 1);
        assert_eq!(
            h.coord.injector.as_ref().unwrap().injected,
            vec!["xin chao"]
        );
    }

    #[test]
    fn max_recording_timeout_60s_independent_of_recv_timeout() {
        let mut h = TestHarness::new(HotkeyMode::Toggle);

        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        assert!(h.coord.process_ready());
        assert!(h.coord.is_recording);
        let _ = h.drain_states();

        // At 59s with an incoming event, recording continues.
        h.clock.advance(Duration::from_secs(59));
        h.ctrl_tx.send(ControlEvent::ToggleLanguage).unwrap();
        assert!(h.coord.process_ready());
        assert!(h.coord.is_recording);
        assert_eq!(
            h.drain_states(),
            vec![AppState::Recording {
                lang: Language::En,
                rms: 0.25,
            }]
        );

        // At 60s, even when another event is already queued in ctrl_rx (so recv_timeout
        // would NOT have returned RecvTimeoutError::Timeout), the 60s timeout fires first.
        h.clock.advance(Duration::from_secs(1));
        h.ctrl_tx.send(ControlEvent::SetAudioCue(false)).unwrap();
        assert!(h.coord.process_ready());
        assert!(!h.coord.is_recording);
        assert!(!h.coord.cfg.audio_cue);
        assert_eq!(h.coord.transcriber.calls, vec![(3200, Language::En)]);
        assert_eq!(
            h.coord.injector.as_ref().unwrap().injected,
            vec!["xin chao"]
        );
        assert_eq!(
            h.drain_states(),
            vec![
                AppState::Transcribing { lang: Language::En },
                AppState::Done {
                    text_preview: "xin chao".into()
                }
            ]
        );
    }

    #[test]
    fn max_recording_timeout_60s_in_run_loop_on_timeout_wakeup() {
        let mut h = TestHarness::new(HotkeyMode::HoldToTalk);
        h.coord.rms_poll_interval = Duration::from_millis(5);
        let clock = h.clock.clone();
        let ctrl_tx = h.ctrl_tx.clone();
        let state_rx = h.state_rx.clone();

        let mut coord = h.coord;
        let handle = thread::spawn(move || {
            coord.run();
        });

        ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        let st = state_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(
            st,
            AppState::Recording {
                lang: Language::Vi,
                rms: 0.0,
            }
        );

        clock.advance(MAX_RECORDING_DURATION);

        let mut saw_done = false;
        let deadline = Instant::now() + Duration::from_secs(1);
        while Instant::now() < deadline {
            match state_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(AppState::Done { text_preview }) => {
                    assert_eq!(text_preview, "xin chao");
                    saw_done = true;
                    break;
                }
                Ok(_) => continue,
                Err(_) => continue,
            }
        }
        assert!(saw_done, "expected 60s timeout in run() to emit Done");

        ctrl_tx.send(ControlEvent::Quit).unwrap();
        handle.join().unwrap();
    }

    #[test]
    fn set_hotkey_mode_mid_recording_cancels_cleanly_and_syncs_mode() {
        let mut h = TestHarness::new(HotkeyMode::HoldToTalk);

        // Start recording in HoldToTalk, then switch to Toggle mid-recording.
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        assert!(h.coord.process_ready());
        assert!(h.coord.is_recording);

        h.ctrl_tx
            .send(ControlEvent::SetHotkeyMode(HotkeyMode::Toggle))
            .unwrap();
        assert!(h.coord.process_ready());
        assert!(!h.coord.is_recording);
        assert!(h.coord.record_started_at.is_none());
        assert_eq!(h.coord.cfg.hotkey_mode, HotkeyMode::Toggle);
        assert_eq!(h.mode_sync.recorded(), vec![HotkeyMode::Toggle]);
        assert!(h.coord.transcriber.calls.is_empty());
        assert_eq!(
            h.recorder.take_calls(),
            vec![
                RecorderCall::PlayCue(true),
                RecorderCall::Start,
                RecorderCall::Stop,
                RecorderCall::PlayCue(false),
            ]
        );
        assert_eq!(
            h.drain_states(),
            vec![
                AppState::Recording {
                    lang: Language::Vi,
                    rms: 0.0,
                },
                AppState::Idle
            ]
        );

        // Now in Toggle mode: HotkeyPressed starts, same-mode SetHotkeyMode does NOT cancel,
        // HotkeyReleased does NOT stop, switching back to HoldToTalk mid-recording DOES cancel.
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        h.ctrl_tx
            .send(ControlEvent::SetHotkeyMode(HotkeyMode::Toggle))
            .unwrap();
        h.ctrl_tx.send(ControlEvent::HotkeyReleased).unwrap();
        assert!(h.coord.process_ready());
        assert!(h.coord.is_recording);

        h.ctrl_tx
            .send(ControlEvent::SetHotkeyMode(HotkeyMode::HoldToTalk))
            .unwrap();
        assert!(h.coord.process_ready());
        assert!(!h.coord.is_recording);
        assert_eq!(h.coord.cfg.hotkey_mode, HotkeyMode::HoldToTalk);
        assert_eq!(
            h.mode_sync.recorded(),
            vec![
                HotkeyMode::Toggle,
                HotkeyMode::Toggle,
                HotkeyMode::HoldToTalk
            ]
        );
        assert!(h.coord.transcriber.calls.is_empty());
    }

    #[test]
    fn done_until_cleared_only_when_starting_new_session_after_model_ready_check() {
        let mut h = TestHarness::new(HotkeyMode::HoldToTalk);

        // Cycle 1 completes -> done_until set to now + 450ms.
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        h.ctrl_tx.send(ControlEvent::HotkeyReleased).unwrap();
        assert!(h.coord.process_ready());
        assert!(h.coord.done_until.is_some());
        let _ = h.drain_states();

        // Models become not ready -> HotkeyPressed triggers download but MUST NOT clear done_until.
        h.models_ready.store(false, Ordering::SeqCst);
        h.clock.advance(Duration::from_millis(100));
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        assert!(h.coord.process_ready());
        assert!(!h.coord.is_recording);
        assert_eq!(h.coord.effects.download_triggers, 1);
        assert!(h.coord.done_until.is_some());

        // Remaining 350ms elapses -> Done expires to Idle normally.
        h.clock.advance(Duration::from_millis(350));
        assert!(h.coord.process_ready());
        assert!(h.coord.done_until.is_none());
        assert_eq!(h.drain_states(), vec![AppState::Idle]);

        // Models ready again -> finish Cycle 2 -> start Cycle 3 during Done window -> done_until IS cleared.
        h.models_ready.store(true, Ordering::SeqCst);
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        h.ctrl_tx.send(ControlEvent::HotkeyReleased).unwrap();
        assert!(h.coord.process_ready());
        assert!(h.coord.done_until.is_some());
        let _ = h.drain_states();

        h.clock.advance(Duration::from_millis(100));
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        assert!(h.coord.process_ready());
        assert!(h.coord.is_recording);
        assert!(h.coord.done_until.is_none());

        // Advancing past old 450ms deadline while recording does not emit Idle.
        h.clock.advance(Duration::from_millis(400));
        assert!(h.coord.process_ready());
        assert!(h.coord.is_recording);
        assert_eq!(
            h.drain_states(),
            vec![AppState::Recording {
                lang: Language::Vi,
                rms: 0.0,
            }]
        );
    }

    #[test]
    fn error_recovery_across_recorder_asr_and_injector_failures() {
        let mut h = TestHarness::new(HotkeyMode::HoldToTalk);

        // 1. Recorder::start failure -> Error state, not recording, recovers on next press.
        h.recorder
            .push_start_result(Err(anyhow!("device busy")));
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        assert!(h.coord.process_ready());
        assert!(!h.coord.is_recording);
        assert_eq!(
            h.drain_states(),
            vec![AppState::Error("Mic error: device busy".into())]
        );

        // 2. Transcriber::transcribe failure -> Error state, recovers on next cycle.
        h.coord
            .transcriber
            .results
            .push_back(Err(anyhow!("onnx failed")));
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        h.ctrl_tx.send(ControlEvent::HotkeyReleased).unwrap();
        assert!(h.coord.process_ready());
        assert!(!h.coord.is_recording);
        assert_eq!(
            h.drain_states(),
            vec![
                AppState::Recording {
                    lang: Language::Vi,
                    rms: 0.0,
                },
                AppState::Transcribing { lang: Language::Vi },
                AppState::Error("ASR error: onnx failed".into()),
            ]
        );

        // 3. Injector::inject_text failure -> Error state, recovers on next cycle.
        h.coord
            .injector
            .as_mut()
            .unwrap()
            .results
            .push_back(Err(anyhow!("uinput error")));
        h.coord
            .transcriber
            .results
            .push_back(Ok("first ok".into()));
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        h.ctrl_tx.send(ControlEvent::HotkeyReleased).unwrap();
        assert!(h.coord.process_ready());
        assert!(!h.coord.is_recording);
        assert_eq!(
            h.drain_states(),
            vec![
                AppState::Recording {
                    lang: Language::Vi,
                    rms: 0.0,
                },
                AppState::Transcribing { lang: Language::Vi },
                AppState::Error("Paste failed: uinput error".into()),
            ]
        );

        // 4. Full recovery cycle succeeds end-to-end.
        h.coord
            .transcriber
            .results
            .push_back(Ok("recovered".into()));
        h.ctrl_tx.send(ControlEvent::HotkeyPressed).unwrap();
        h.ctrl_tx.send(ControlEvent::HotkeyReleased).unwrap();
        assert!(h.coord.process_ready());
        assert_eq!(
            h.coord.injector.as_ref().unwrap().injected,
            vec!["recovered"]
        );
        assert_eq!(
            h.drain_states(),
            vec![
                AppState::Recording {
                    lang: Language::Vi,
                    rms: 0.0,
                },
                AppState::Transcribing { lang: Language::Vi },
                AppState::Done {
                    text_preview: "recovered".into()
                },
            ]
        );
    }
}
