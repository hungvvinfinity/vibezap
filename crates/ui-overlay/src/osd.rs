use core_types::AppState;
use notify_rust::{Notification, Timeout, Urgency};

/// Formats an `AppState` into an English desktop OSD `(summary, body, timeout_ms)`.
/// Returns `None` for `Idle`.
pub fn format_state_osd(state: &AppState) -> Option<(&'static str, String, u32)> {
    match state {
        AppState::Idle
        | AppState::SyncLanguage(_)
        | AppState::UpdateAvailable { .. }
        | AppState::Shutdown => None,
        AppState::Recording { lang, .. } => Some((
            "Voxtype — Recording",
            format!("Listening ({}) [{}]", lang.display_name(), lang.as_code()),
            4000,
        )),
        AppState::Transcribing { lang } => Some((
            "Voxtype — Transcribing",
            format!("Transcribing {} audio...", lang.display_name()),
            4000,
        )),
        AppState::Downloading { model, progress } => {
            let pct = (progress.clamp(0.0, 1.0) * 100.0).round() as u32;
            Some((
                "Voxtype — Downloading",
                format!("Downloading {} ({}%)", model, pct),
                5000,
            ))
        }
        AppState::Done { text_preview } => {
            if text_preview.trim().is_empty() {
                None
            } else {
                Some(("Voxtype — Inserted", text_preview.clone(), 2500))
            }
        }
        AppState::Error(msg) => Some(("Voxtype — Error", msg.clone(), 6000)),
    }
}

/// D-Bus desktop notification OSD fallback using `notify-rust`.
#[derive(Default)]
pub struct OsdNotifier {
    last_id: Option<u32>,
    last_key: Option<(String, String)>,
}

impl OsdNotifier {
    pub fn new() -> Self {
        Self {
            last_id: None,
            last_key: None,
        }
    }

    /// Shows or updates a desktop OSD notification for the given `AppState`.
    /// When `fallback_all` is `false`, only `Error` states are surfaced via OSD.
    /// When `fallback_all` is `true` (e.g. when the floating pill window is unavailable),
    /// active states (`Recording`, `Transcribing`, `Downloading`, `Error`) are shown.
    pub fn notify_state(&mut self, state: &AppState, fallback_all: bool) {
        if matches!(
            state,
            AppState::Idle | AppState::SyncLanguage(_) | AppState::UpdateAvailable { .. }
        ) {
            self.last_key = None;
            return;
        }
        if !fallback_all && !matches!(state, AppState::Error(_)) {
            return;
        }
        let Some((summary, body, timeout_ms)) = format_state_osd(state) else {
            return;
        };

        let key = (summary.to_string(), body.clone());
        if self.last_key.as_ref() == Some(&key) {
            return;
        }
        self.last_key = Some(key);

        let mut notif = Notification::new();
        notif
            .appname("Voxtype")
            .summary(summary)
            .body(&body)
            .timeout(Timeout::Milliseconds(timeout_ms));

        if matches!(state, AppState::Error(_)) {
            notif.urgency(Urgency::Critical);
        } else {
            notif.urgency(Urgency::Low);
        }

        if let Some(id) = self.last_id {
            notif.id(id);
        }

        match notif.show() {
            Ok(handle) => {
                self.last_id = Some(handle.id());
            }
            Err(err) => {
                log::debug!("D-Bus OSD notification unavailable: {err}");
            }
        }
    }
}
