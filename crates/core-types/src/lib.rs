use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Application version displayed in the tray menu and CLI.
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Supported speech recognition languages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    #[default]
    Vi,
    En,
}

impl Language {
    pub fn as_code(self) -> &'static str {
        match self {
            Language::Vi => "VI",
            Language::En => "EN",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Language::Vi => "Vietnamese",
            Language::En => "English",
        }
    }

    pub fn toggle(self) -> Self {
        match self {
            Language::Vi => Language::En,
            Language::En => Language::Vi,
        }
    }
}

/// How the global hotkey triggers recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum HotkeyMode {
    Toggle,
    #[default]
    HoldToTalk,
}

impl HotkeyMode {
    pub fn display_name(self) -> &'static str {
        match self {
            HotkeyMode::Toggle => "Tap to Toggle",
            HotkeyMode::HoldToTalk => "Hold to Talk",
        }
    }
}

/// Current application state broadcast to the UI overlay & tray.
#[derive(Debug, Clone, PartialEq)]
pub enum AppState {
    Idle,
    SyncLanguage(Language),
    Downloading { model: String, progress: f32 },
    Recording { lang: Language, rms: f32 },
    Transcribing { lang: Language },
    Done { text_preview: String },
    UpdateAvailable { version: String },
    Shutdown,
    Error(String),
}

/// Control events sent from hotkey listener or tray menu to the coordinator loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlEvent {
    HotkeyPressed,
    HotkeyReleased,
    CancelRecording,
    ToggleLanguage,
    SetLanguage(Language),
    SetHotkeyMode(HotkeyMode),
    SetAudioCue(bool),
    SetAutostart(bool),
    DownloadModels,
    CheckForUpdates,
    PromptAndApplyUpdate,
    Quit,
}

fn default_hold_activation_delay_ms() -> u64 {
    2000
}

fn default_auto_check_updates() -> bool {
    true
}

/// Persisted user configuration (`~/.config/vibezap/config.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub language: Language,
    pub hotkey_mode: HotkeyMode,
    pub hotkey: String,
    pub lang_hotkey: String,
    #[serde(default = "default_hold_activation_delay_ms")]
    pub hold_activation_delay_ms: u64,
    pub audio_cue: bool,
    #[serde(default = "default_auto_check_updates")]
    pub auto_check_updates: bool,
    pub model_dir: PathBuf,
}

impl Default for AppConfig {
    fn default() -> Self {
        let model_dir = directories::ProjectDirs::from("com", "vibezap", "vibezap")
            .map(|d| d.data_local_dir().join("models"))
            .unwrap_or_else(|| PathBuf::from(".vibezap/models"));

        Self {
            language: Language::Vi,
            hotkey_mode: HotkeyMode::HoldToTalk,
            hotkey: "F9".to_string(),
            lang_hotkey: "Ctrl+Alt+L".to_string(),
            hold_activation_delay_ms: default_hold_activation_delay_ms(),
            audio_cue: true,
            auto_check_updates: default_auto_check_updates(),
            model_dir,
        }
    }
}

impl AppConfig {
    pub fn config_path() -> PathBuf {
        directories::ProjectDirs::from("com", "vibezap", "vibezap")
            .map(|d| d.config_dir().join("config.toml"))
            .unwrap_or_else(|| PathBuf::from("vibezap.toml"))
    }

    pub fn load() -> Self {
        let path = Self::config_path();
        if let Ok(content) = std::fs::read_to_string(&path) {
            match toml::from_str(&content) {
                Ok(cfg) => return cfg,
                Err(err) => {
                    eprintln!("Warning: invalid config at {}: {err}; using defaults", path.display());
                }
            }
        }
        Self::default()
    }

    pub fn save(&self) -> anyhow::Result<()> {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let content = toml::to_string_pretty(self)?;
        std::fs::write(path, content)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_uses_f9_hold_to_talk_2s_and_audio_cue() {
        let cfg = AppConfig::default();
        assert_eq!(cfg.language, Language::Vi);
        assert_eq!(cfg.hotkey_mode, HotkeyMode::HoldToTalk);
        assert_eq!(cfg.hotkey, "F9");
        assert_eq!(cfg.hold_activation_delay_ms, 2000);
        assert!(cfg.audio_cue);
        assert!(cfg.auto_check_updates);
    }

    #[test]
    fn legacy_config_without_hold_delay_uses_default_2000ms() {
        let toml_str = r#"
language = "en"
hotkey_mode = "hold_to_talk"
hotkey = "F9"
"#;
        let cfg: AppConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.language, Language::En);
        assert_eq!(cfg.hotkey_mode, HotkeyMode::HoldToTalk);
        assert_eq!(cfg.hotkey, "F9");
        assert_eq!(cfg.hold_activation_delay_ms, 2000);
    }

    #[test]
    fn language_toggle_switches_vi_en() {
        assert_eq!(Language::Vi.toggle(), Language::En);
        assert_eq!(Language::En.toggle(), Language::Vi);
    }
}
