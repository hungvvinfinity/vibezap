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
    #[default]
    Toggle,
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
    Quit,
}

/// Persisted user configuration (`~/.config/voxtype/config.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub language: Language,
    pub hotkey_mode: HotkeyMode,
    pub hotkey: String,
    pub lang_hotkey: String,
    pub audio_cue: bool,
    pub model_dir: PathBuf,
}

impl Default for AppConfig {
    fn default() -> Self {
        let model_dir = directories::ProjectDirs::from("com", "voxtype", "voxtype")
            .map(|d| d.data_local_dir().join("models"))
            .unwrap_or_else(|| PathBuf::from(".voxtype/models"));

        Self {
            language: Language::Vi,
            hotkey_mode: HotkeyMode::Toggle,
            hotkey: "Ctrl+Grave".to_string(),
            lang_hotkey: "Ctrl+Alt+L".to_string(),
            audio_cue: true,
            model_dir,
        }
    }
}

impl AppConfig {
    pub fn config_path() -> PathBuf {
        directories::ProjectDirs::from("com", "voxtype", "voxtype")
            .map(|d| d.config_dir().join("config.toml"))
            .unwrap_or_else(|| PathBuf::from("voxtype.toml"))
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
    fn default_config_uses_ctrl_grave_toggle_and_audio_cue() {
        let cfg = AppConfig::default();
        assert_eq!(cfg.language, Language::Vi);
        assert_eq!(cfg.hotkey_mode, HotkeyMode::Toggle);
        assert_eq!(cfg.hotkey, "Ctrl+Grave");
        assert!(cfg.audio_cue);
    }

    #[test]
    fn language_toggle_switches_vi_en() {
        assert_eq!(Language::Vi.toggle(), Language::En);
        assert_eq!(Language::En.toggle(), Language::Vi);
    }
}
