use core_types::{AppConfig, AppState, ControlEvent, HotkeyMode, Language, APP_VERSION};
use crossbeam_channel::Sender;
use ksni::blocking::TrayMethods;
use ksni::menu::{CheckmarkItem, RadioGroup, RadioItem, StandardItem, SubMenu};
use ksni::{Icon, MenuItem, Status, ToolTip, Tray};

/// Formats the tray status label in English for the current `AppState` and `Language`.
pub fn format_status_label(state: &AppState, lang: Language) -> String {
    match state {
        AppState::Idle
        | AppState::SyncLanguage(_)
        | AppState::UpdateAvailable { .. }
        | AppState::Shutdown => {
            format!("Status: Ready ({})", lang.as_code())
        }
        AppState::Recording { lang, .. } => {
            format!("Status: Recording ({})", lang.as_code())
        }
        AppState::Transcribing { lang } => {
            format!("Status: Transcribing ({})...", lang.as_code())
        }
        AppState::Downloading { model, progress } => {
            let pct = (progress.clamp(0.0, 1.0) * 100.0).round() as u32;
            format!("Status: Downloading {} ({}%)", model, pct)
        }
        AppState::Done { .. } => format!("Status: Ready ({})", lang.as_code()),
        AppState::Error(msg) => {
            let short = if msg.chars().count() > 40 {
                let prefix: String = msg.chars().take(37).collect();
                format!("{prefix}...")
            } else {
                msg.clone()
            };
            format!("Status: Error — {short}")
        }
    }
}

/// Generates a 22x22 ARGB32 tray icon representing the current `AppState`.
pub fn render_tray_icon(state: &AppState) -> Icon {
    const SIZE: i32 = 22;
    let (r, g, b) = match state {
        AppState::Idle
        | AppState::SyncLanguage(_)
        | AppState::Done { .. }
        | AppState::UpdateAvailable { .. }
        | AppState::Shutdown => (228u8, 228u8, 231u8), // neutral light
        AppState::Recording { .. } => (239u8, 68u8, 68u8),              // red
        AppState::Transcribing { .. } => (56u8, 189u8, 248u8),          // sky blue
        AppState::Downloading { .. } => (34u8, 211u8, 238u8),           // cyan
        AppState::Error(_) => (249u8, 115u8, 22u8),                     // orange
    };

    let mut data = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    let center = (SIZE as f32 - 1.0) / 2.0;

    for y in 0..SIZE {
        for x in 0..SIZE {
            let dx = x as f32 - center;
            let dy = y as f32 - center;
            let dist = (dx * dx + dy * dy).sqrt();

            // Outer badge circle (radius 9.5) + inner microphone capsule/dot
            let alpha = if dist <= 8.5 {
                255u8
            } else if dist <= 9.5 {
                ((9.5 - dist) * 255.0).clamp(0.0, 255.0) as u8
            } else {
                0u8
            };

            // Draw dark inner mic glyph for contrast
            let in_mic_body = dx.abs() <= 2.2 && (-4.5..=1.5).contains(&dy);
            let in_mic_arc = dist >= 3.2 && dist <= 4.5 && dy >= 0.0 && dy <= 4.2;
            let in_mic_stem = dx.abs() <= 0.8 && (4.2..=6.2).contains(&dy);

            let (pr, pg, pb) = if alpha > 0 && (in_mic_body || in_mic_arc || in_mic_stem) {
                (24u8, 24u8, 27u8)
            } else {
                (r, g, b)
            };

            data.push(alpha);
            data.push(pr);
            data.push(pg);
            data.push(pb);
        }
    }

    Icon {
        width: SIZE,
        height: SIZE,
        data,
    }
}

/// Checks whether `~/.config/autostart/voxtype.desktop` currently exists.
pub fn is_autostart_enabled() -> bool {
    directories::BaseDirs::new()
        .map(|d| d.config_dir().join("autostart/voxtype.desktop").exists())
        .unwrap_or(false)
}

/// System tray implementation using `ksni` (StatusNotifierItem).
pub struct VoxtypeTray {
    pub state: AppState,
    pub language: Language,
    pub hotkey_mode: HotkeyMode,
    pub audio_cue: bool,
    pub autostart: bool,
    pub available_update_version: Option<String>,
    pub ctrl_tx: Sender<ControlEvent>,
}

impl VoxtypeTray {
    pub fn new(ctrl_tx: Sender<ControlEvent>, initial_cfg: &AppConfig) -> Self {
        Self {
            state: AppState::Idle,
            language: initial_cfg.language,
            hotkey_mode: initial_cfg.hotkey_mode,
            audio_cue: initial_cfg.audio_cue,
            autostart: is_autostart_enabled(),
            available_update_version: None,
            ctrl_tx,
        }
    }

    fn send_ctrl(&self, event: ControlEvent) {
        if let Err(err) = self.ctrl_tx.send(event) {
            log::warn!("Failed to send control event from tray: {err}");
        }
    }
}

impl Tray for VoxtypeTray {
    const MENU_ON_ACTIVATE: bool = true;

    fn id(&self) -> String {
        "voxtype".to_string()
    }

    fn title(&self) -> String {
        "Voxtype".to_string()
    }

    fn status(&self) -> Status {
        match self.state {
            AppState::Error(_) => Status::NeedsAttention,
            _ => Status::Active,
        }
    }

    fn icon_pixmap(&self) -> Vec<Icon> {
        vec![render_tray_icon(&self.state)]
    }

    fn tool_tip(&self) -> ToolTip {
        ToolTip {
            title: format!("VoxType v{APP_VERSION}"),
            description: format_status_label(&self.state, self.language),
            ..Default::default()
        }
    }

    fn menu(&self) -> Vec<MenuItem<Self>> {
        let lang_idx = match self.language {
            Language::Vi => 0,
            Language::En => 1,
        };
        let mode_idx = match self.hotkey_mode {
            HotkeyMode::Toggle => 0,
            HotkeyMode::HoldToTalk => 1,
        };

        let update_item = if let Some(ref ver) = self.available_update_version {
            StandardItem {
                label: format!("Update Available (v{ver})..."),
                activate: Box::new(|this: &mut Self| {
                    this.send_ctrl(ControlEvent::PromptAndApplyUpdate);
                }),
                ..Default::default()
            }
            .into()
        } else {
            StandardItem {
                label: "Check for Updates...".to_string(),
                activate: Box::new(|this: &mut Self| {
                    this.send_ctrl(ControlEvent::CheckForUpdates);
                }),
                ..Default::default()
            }
            .into()
        };

        vec![
            StandardItem {
                label: format!("VoxType v{APP_VERSION}"),
                enabled: false,
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: format_status_label(&self.state, self.language),
                enabled: false,
                ..Default::default()
            }
            .into(),
            MenuItem::Separator,
            SubMenu {
                label: "Language".to_string(),
                submenu: vec![RadioGroup {
                    selected: lang_idx,
                    select: Box::new(|this: &mut Self, idx: usize| {
                        let lang = if idx == 0 { Language::Vi } else { Language::En };
                        this.language = lang;
                        this.send_ctrl(ControlEvent::SetLanguage(lang));
                    }),
                    options: vec![
                        RadioItem {
                            label: Language::Vi.display_name().to_string(),
                            ..Default::default()
                        },
                        RadioItem {
                            label: Language::En.display_name().to_string(),
                            ..Default::default()
                        },
                    ],
                }
                .into()],
                ..Default::default()
            }
            .into(),
            SubMenu {
                label: "Mode".to_string(),
                submenu: vec![RadioGroup {
                    selected: mode_idx,
                    select: Box::new(|this: &mut Self, idx: usize| {
                        let mode = if idx == 0 {
                            HotkeyMode::Toggle
                        } else {
                            HotkeyMode::HoldToTalk
                        };
                        this.hotkey_mode = mode;
                        this.send_ctrl(ControlEvent::SetHotkeyMode(mode));
                    }),
                    options: vec![
                        RadioItem {
                            label: HotkeyMode::Toggle.display_name().to_string(),
                            ..Default::default()
                        },
                        RadioItem {
                            label: HotkeyMode::HoldToTalk.display_name().to_string(),
                            ..Default::default()
                        },
                    ],
                }
                .into()],
                ..Default::default()
            }
            .into(),
            CheckmarkItem {
                label: "Audio Cue".to_string(),
                checked: self.audio_cue,
                activate: Box::new(|this: &mut Self| {
                    this.audio_cue = !this.audio_cue;
                    this.send_ctrl(ControlEvent::SetAudioCue(this.audio_cue));
                }),
                ..Default::default()
            }
            .into(),
            CheckmarkItem {
                label: "Start on Login".to_string(),
                checked: self.autostart,
                activate: Box::new(|this: &mut Self| {
                    this.autostart = !this.autostart;
                    this.send_ctrl(ControlEvent::SetAutostart(this.autostart));
                }),
                ..Default::default()
            }
            .into(),
            MenuItem::Separator,
            StandardItem {
                label: "Download Models".to_string(),
                activate: Box::new(|this: &mut Self| {
                    this.send_ctrl(ControlEvent::DownloadModels);
                }),
                ..Default::default()
            }
            .into(),
            update_item,
            StandardItem {
                label: "Quit".to_string(),
                activate: Box::new(|this: &mut Self| {
                    this.send_ctrl(ControlEvent::Quit);
                }),
                ..Default::default()
            }
            .into(),
        ]
    }
}

/// Spawns the StatusNotifierItem tray service in the background.
/// Retries up to 5 times with a 2-second backoff in case the desktop
/// environment's StatusNotifierWatcher is not yet registered (e.g. right after
/// boot or screen unlock).
/// Returns `None` if no D-Bus session or StatusNotifierWatcher is available.
pub fn spawn_tray(
    ctrl_tx: Sender<ControlEvent>,
    initial_cfg: &AppConfig,
) -> Option<ksni::blocking::Handle<VoxtypeTray>> {
    const MAX_ATTEMPTS: usize = 5;
    const RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(2);

    for attempt in 1..=MAX_ATTEMPTS {
        let tray = VoxtypeTray::new(ctrl_tx.clone(), initial_cfg);
        match tray.spawn() {
            Ok(handle) => {
                if attempt > 1 {
                    log::info!("System tray registered on attempt {attempt}/{MAX_ATTEMPTS}");
                }
                return Some(handle);
            }
            Err(err) => {
                if attempt < MAX_ATTEMPTS {
                    log::info!(
                        "System tray unavailable on attempt {attempt}/{MAX_ATTEMPTS} ({err}); retrying in {}s...",
                        RETRY_DELAY.as_secs()
                    );
                    std::thread::sleep(RETRY_DELAY);
                } else {
                    log::warn!(
                        "System tray unavailable (StatusNotifierItem) after {MAX_ATTEMPTS} attempts: {err}"
                    );
                }
            }
        }
    }

    None
}
