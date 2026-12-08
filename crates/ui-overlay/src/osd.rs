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
            "VibeZap — Recording",
            format!("Listening ({}) [{}]", lang.display_name(), lang.as_code()),
            4000,
        )),
        AppState::Transcribing { lang } => Some((
            "VibeZap — Transcribing",
            format!("Transcribing {} audio...", lang.display_name()),
            4000,
        )),
        AppState::Downloading { model, progress } => {
            let pct = (progress.clamp(0.0, 1.0) * 100.0).round() as u32;
            Some((
                "VibeZap — Downloading",
                format!("Downloading {} ({}%)", model, pct),
                5000,
            ))
        }
        AppState::Done { text_preview } => {
            if text_preview.trim().is_empty() {
                None
            } else {
                Some(("VibeZap — Inserted", text_preview.clone(), 2500))
            }
        }
        AppState::Error(msg) => Some(("VibeZap — Error", msg.clone(), 6000)),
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
        self.notify_state_with(state, fallback_all, |last_id, summary, body, timeout_ms, is_error| {
            let mut notif = Notification::new();
            notif
                .appname("VibeZap")
                .summary(summary)
                .body(body)
                .timeout(Timeout::Milliseconds(timeout_ms));

            if is_error {
                notif.urgency(Urgency::Critical);
            } else {
                notif.urgency(Urgency::Low);
            }

            if let Some(id) = *last_id {
                notif.id(id);
            }

            match notif.show() {
                Ok(handle) => {
                    *last_id = Some(handle.id());
                }
                Err(err) => {
                    log::debug!("D-Bus OSD notification unavailable: {err}");
                }
            }
        });
    }

    fn notify_state_with<F>(&mut self, state: &AppState, fallback_all: bool, mut dispatch: F)
    where
        F: FnMut(&mut Option<u32>, &str, &str, u32, bool),
    {
        if matches!(
            state,
            AppState::Idle
                | AppState::SyncLanguage(_)
                | AppState::UpdateAvailable { .. }
                | AppState::Shutdown
        ) {
            self.last_key = None;
            return;
        }
        if !fallback_all && !matches!(state, AppState::Error(_)) {
            self.last_key = None;
            return;
        }
        let Some((summary, body, timeout_ms)) = format_state_osd(state) else {
            self.last_key = None;
            return;
        };

        let key = (summary.to_string(), body.clone());
        if self.last_key.as_ref() == Some(&key) {
            return;
        }
        self.last_key = Some(key);

        dispatch(
            &mut self.last_id,
            summary,
            &body,
            timeout_ms,
            matches!(state, AppState::Error(_)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_types::Language;

    #[test]
    fn osd_notifier_allows_identical_errors_across_cycles() {
        let mut osd = OsdNotifier::new();
        let mut dispatched: Vec<(String, String, bool)> = Vec::new();
        let record = |osd: &mut OsdNotifier,
                      out: &mut Vec<(String, String, bool)>,
                      state: &AppState,
                      fallback_all: bool| {
            osd.notify_state_with(state, fallback_all, |_, summary, body, _, is_error| {
                out.push((summary.to_string(), body.to_string(), is_error));
            });
        };

        let err = AppState::Error("Mic error: stream failed".into());

        // Cycle 1: first error shows, immediate duplicate is deduplicated.
        record(&mut osd, &mut dispatched, &err, false);
        record(&mut osd, &mut dispatched, &err, false);
        assert_eq!(dispatched.len(), 1);

        // Cycle 2 via Idle -> same error must show again.
        record(&mut osd, &mut dispatched, &AppState::Idle, false);
        record(&mut osd, &mut dispatched, &err, false);
        assert_eq!(dispatched.len(), 2);

        // Cycle 3 via Recording -> same error must show again.
        record(
            &mut osd,
            &mut dispatched,
            &AppState::Recording {
                lang: Language::Vi,
                rms: 0.3,
            },
            false,
        );
        record(&mut osd, &mut dispatched, &err, false);
        assert_eq!(dispatched.len(), 3);

        // Cycle 4 via Transcribing -> same error must show again.
        record(
            &mut osd,
            &mut dispatched,
            &AppState::Transcribing { lang: Language::Vi },
            false,
        );
        record(&mut osd, &mut dispatched, &err, false);
        assert_eq!(dispatched.len(), 4);

        // Cycle 5 via Done (both non-empty and empty) -> same error must show again.
        record(
            &mut osd,
            &mut dispatched,
            &AppState::Done {
                text_preview: "hello".into(),
            },
            false,
        );
        record(&mut osd, &mut dispatched, &err, false);
        assert_eq!(dispatched.len(), 5);

        record(
            &mut osd,
            &mut dispatched,
            &AppState::Done {
                text_preview: "".into(),
            },
            true,
        );
        record(&mut osd, &mut dispatched, &err, true);
        assert_eq!(dispatched.len(), 6);

        // Fallback mode: 30Hz Recording ticks are deduplicated, then Cycle 2 Error still fires.
        record(
            &mut osd,
            &mut dispatched,
            &AppState::Recording {
                lang: Language::En,
                rms: 0.1,
            },
            true,
        );
        record(
            &mut osd,
            &mut dispatched,
            &AppState::Recording {
                lang: Language::En,
                rms: 0.9,
            },
            true,
        );
        assert_eq!(dispatched.len(), 7);
        record(&mut osd, &mut dispatched, &err, true);
        assert_eq!(dispatched.len(), 8);
    }
}
