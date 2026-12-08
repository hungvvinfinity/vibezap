pub mod font;
pub mod osd;
pub mod pill;
pub mod tray;

use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::{Duration, Instant};

use core_types::{AppConfig, AppState, ControlEvent, Language};
use crossbeam_channel::{Receiver, Sender};
use osd::OsdNotifier;
use pill::{
    pixmap_to_argb_u32, render_pill, should_show_pill, PillVisualState, PILL_HEIGHT, PILL_WIDTH,
};
use tiny_skia::Pixmap;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalPosition, LogicalSize};
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
#[cfg(target_os = "linux")]
use winit::platform::x11::{EventLoopBuilderExtX11, WindowAttributesExtX11};
use winit::window::{Window, WindowId, WindowLevel};

const ANIMATION_INTERVAL: Duration = Duration::from_millis(33);

#[derive(Debug, Clone)]
enum UiEvent {
    StateChanged(AppState),
    Shutdown,
}

struct PillApp {
    visual: PillVisualState,
    pixmap: Pixmap,
    osd: OsdNotifier,
    window: Option<Arc<Window>>,
    _sb_context: Option<softbuffer::Context<Arc<Window>>>,
    sb_surface: Option<softbuffer::Surface<Arc<Window>, Arc<Window>>>,
    pill_failed: bool,
    last_frame: Instant,
    ctrl_tx: Sender<ControlEvent>,
}

impl PillApp {
    fn new(ctrl_tx: Sender<ControlEvent>) -> anyhow::Result<Self> {
        let pixmap = Pixmap::new(PILL_WIDTH, PILL_HEIGHT)
            .ok_or_else(|| anyhow::anyhow!("Failed to allocate pill pixmap"))?;
        Ok(Self {
            visual: PillVisualState::default(),
            pixmap,
            osd: OsdNotifier::new(),
            window: None,
            _sb_context: None,
            sb_surface: None,
            pill_failed: false,
            last_frame: Instant::now(),
            ctrl_tx,
        })
    }

    fn init_window(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() || self.pill_failed {
            return;
        }

        let mut attrs = Window::default_attributes()
            .with_title("VibeZap")
            .with_inner_size(LogicalSize::new(PILL_WIDTH as f64, PILL_HEIGHT as f64))
            .with_decorations(false)
            .with_transparent(true)
            .with_resizable(false)
            .with_visible(false)
            .with_active(false)
            .with_window_level(WindowLevel::AlwaysOnTop);

        #[cfg(target_os = "linux")]
        {
            if std::env::var_os("DISPLAY").is_some() {
                attrs = attrs.with_override_redirect(true);
            }
        }

        if let Some(monitor) = event_loop.primary_monitor() {
            let scale = monitor.scale_factor();
            let size = monitor.size().to_logical::<f64>(scale);
            let pos = monitor.position().to_logical::<f64>(scale);
            let x = pos.x + (size.width - PILL_WIDTH as f64) * 0.5;
            let y = pos.y + 42.0;
            attrs = attrs.with_position(LogicalPosition::new(x, y));
        }

        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(err) => {
                log::warn!("Floating pill window unavailable, using D-Bus OSD fallback: {err}");
                self.pill_failed = true;
                return;
            }
        };

        let context = match softbuffer::Context::new(window.clone()) {
            Ok(ctx) => ctx,
            Err(err) => {
                log::warn!("softbuffer context unavailable, using D-Bus OSD fallback: {err}");
                self.pill_failed = true;
                return;
            }
        };

        let surface = match softbuffer::Surface::new(&context, window.clone()) {
            Ok(surf) => surf,
            Err(err) => {
                log::warn!("softbuffer surface unavailable, using D-Bus OSD fallback: {err}");
                self.pill_failed = true;
                return;
            }
        };

        self.window = Some(window);
        self._sb_context = Some(context);
        self.sb_surface = Some(surface);
    }

    fn apply_state(&mut self, next: AppState) {
        let was_visible = should_show_pill(&self.visual.state);
        let entering_recording = matches!(next, AppState::Recording { .. })
            && !matches!(self.visual.state, AppState::Recording { .. });
        if (!was_visible && should_show_pill(&next)) || entering_recording {
            self.last_frame = Instant::now();
        }

        let show = should_show_pill(&next) && !self.pill_failed;
        self.osd.notify_state(&next, self.pill_failed);
        self.visual.set_state(next);

        if let Some(window) = &self.window {
            window.set_visible(show);
            if show {
                window.request_redraw();
            }
        }
    }

    fn mark_pill_failed(&mut self, stage: &str, err: impl std::fmt::Display) {
        log::warn!("softbuffer {stage} failed, falling back to D-Bus OSD: {err}");
        self.pill_failed = true;
        if let Some(window) = &self.window {
            window.set_visible(false);
        }
        self.osd.notify_state(&self.visual.state, true);
    }

    fn draw(&mut self) {
        if self.pill_failed || !should_show_pill(&self.visual.state) {
            return;
        }
        let Some(window) = self.window.as_ref() else {
            return;
        };
        if self.sb_surface.is_none() {
            return;
        }

        let phys = window.inner_size();
        let target_w = phys.width.max(1);
        let target_h = phys.height.max(1);
        let (Some(nw), Some(nh)) = (NonZeroU32::new(target_w), NonZeroU32::new(target_h)) else {
            return;
        };

        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;
        self.visual.advance(dt);

        render_pill(&mut self.pixmap, &self.visual);

        let present_res: Result<(), (&'static str, String)> = (|| {
            let surface = self.sb_surface.as_mut().expect("checked is_some above");
            if let Err(err) = surface.resize(nw, nh) {
                return Err(("resize", err.to_string()));
            }
            let mut buffer = match surface.buffer_mut() {
                Ok(buf) => buf,
                Err(err) => return Err(("buffer_mut", err.to_string())),
            };

            if target_w == PILL_WIDTH && target_h == PILL_HEIGHT {
                pixmap_to_argb_u32(&self.pixmap, &mut buffer);
            } else {
                // Nearest-neighbor scale from logical 220x44 pixmap to physical surface size
                let src = self.pixmap.pixels();
                for y in 0..target_h {
                    let sy = ((y as u64 * PILL_HEIGHT as u64) / target_h as u64) as usize;
                    for x in 0..target_w {
                        let sx = ((x as u64 * PILL_WIDTH as u64) / target_w as u64) as usize;
                        let p = src[sy * PILL_WIDTH as usize + sx];
                        let argb = ((p.alpha() as u32) << 24)
                            | ((p.red() as u32) << 16)
                            | ((p.green() as u32) << 8)
                            | (p.blue() as u32);
                        buffer[(y * target_w + x) as usize] = argb;
                    }
                }
            }

            if let Err(err) = buffer.present() {
                return Err(("present", err.to_string()));
            }
            Ok(())
        })();

        if let Err((stage, err)) = present_res {
            self.mark_pill_failed(stage, err);
        }
    }
}

impl ApplicationHandler<UiEvent> for PillApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        self.init_window(event_loop);
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: UiEvent) {
        match event {
            UiEvent::StateChanged(state) => self.apply_state(state),
            UiEvent::Shutdown => event_loop.exit(),
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => {
                let _ = self.ctrl_tx.send(ControlEvent::Quit);
                event_loop.exit();
            }
            WindowEvent::RedrawRequested => {
                self.draw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if should_show_pill(&self.visual.state) && !self.pill_failed {
            let next_frame_at = self.last_frame + ANIMATION_INTERVAL;
            if Instant::now() >= next_frame_at {
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
                event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now() + ANIMATION_INTERVAL));
            } else {
                event_loop.set_control_flow(ControlFlow::WaitUntil(next_frame_at));
            }
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TrayStateKey {
    Idle,
    SyncLanguage(Language),
    Downloading { model: String, pct: u32 },
    Recording { lang: Language },
    Transcribing { lang: Language },
    Done,
    Error(String),
}

impl TrayStateKey {
    fn from_state(state: &AppState) -> Option<Self> {
        match state {
            AppState::Idle => Some(Self::Idle),
            AppState::SyncLanguage(lang) => Some(Self::SyncLanguage(*lang)),
            AppState::Downloading { model, progress } => {
                let pct = (progress.clamp(0.0, 1.0) * 100.0).round() as u32;
                Some(Self::Downloading {
                    model: model.clone(),
                    pct,
                })
            }
            AppState::Recording { lang, .. } => Some(Self::Recording { lang: *lang }),
            AppState::Transcribing { lang } => Some(Self::Transcribing { lang: *lang }),
            AppState::Done { .. } => Some(Self::Done),
            AppState::Error(msg) => Some(Self::Error(msg.clone())),
            AppState::UpdateAvailable { .. } | AppState::Shutdown => None,
        }
    }
}

trait TraySink: Send + 'static {
    fn update(&self, f: impl FnOnce(&mut tray::VibeZapTray) + Send + 'static);
    fn shutdown(&self);
}

impl TraySink for ksni::blocking::Handle<tray::VibeZapTray> {
    fn update(&self, f: impl FnOnce(&mut tray::VibeZapTray) + Send + 'static) {
        ksni::blocking::Handle::update(self, f);
    }

    fn shutdown(&self) {
        ksni::blocking::Handle::shutdown(self);
    }
}

trait UiSink: Send + 'static {
    fn send_state(&mut self, state: AppState) -> bool;
    fn send_shutdown(&mut self) {}
}

struct EventLoopOrOsdSink {
    proxy: Option<EventLoopProxy<UiEvent>>,
    osd: OsdNotifier,
}

impl UiSink for EventLoopOrOsdSink {
    fn send_state(&mut self, state: AppState) -> bool {
        if let Some(proxy) = &self.proxy {
            proxy.send_event(UiEvent::StateChanged(state)).is_ok()
        } else {
            self.osd.notify_state(&state, true);
            true
        }
    }

    fn send_shutdown(&mut self) {
        if let Some(proxy) = &self.proxy {
            let _ = proxy.send_event(UiEvent::Shutdown);
        }
    }
}

fn spawn_state_bridge_with<T: TraySink, U: UiSink>(
    state_rx: Receiver<AppState>,
    tray_handle: Option<T>,
    mut ui_sink: U,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut last_tray_key: Option<TrayStateKey> = None;
        let mut last_update_version: Option<String> = None;

        while let Ok(state) = state_rx.recv() {
            if matches!(state, AppState::Shutdown) {
                if let Some(handle) = &tray_handle {
                    handle.shutdown();
                }
                break;
            }
            if let AppState::UpdateAvailable { version } = state {
                if last_update_version.as_ref() != Some(&version) {
                    last_update_version = Some(version.clone());
                    if let Some(handle) = &tray_handle {
                        handle.update(move |t| {
                            t.available_update_version = Some(version);
                        });
                    }
                }
                continue;
            }

            if let Some(handle) = &tray_handle {
                let next_key = TrayStateKey::from_state(&state);
                if next_key.is_some() && next_key != last_tray_key {
                    last_tray_key = next_key;
                    let state_clone = state.clone();
                    handle.update(move |t| {
                        match &state_clone {
                            AppState::Recording { lang, .. }
                            | AppState::Transcribing { lang }
                            | AppState::SyncLanguage(lang) => {
                                t.language = *lang;
                            }
                            _ => {}
                        }
                        t.state = state_clone;
                    });
                }
            }

            if !ui_sink.send_state(state) {
                break;
            }
        }

        ui_sink.send_shutdown();
    })
}

fn spawn_state_bridge(
    state_rx: Receiver<AppState>,
    tray_handle: Option<ksni::blocking::Handle<tray::VibeZapTray>>,
    proxy: Option<EventLoopProxy<UiEvent>>,
) -> std::thread::JoinHandle<()> {
    let ui_sink = EventLoopOrOsdSink {
        proxy,
        osd: OsdNotifier::new(),
    };
    spawn_state_bridge_with(state_rx, tray_handle, ui_sink)
}

/// Runs the UI overlay loop:
/// 1. Starts the `ksni` StatusNotifierItem system tray.
/// 2. Runs the `winit` + `softbuffer` + `tiny-skia` floating indicator pill (with `notify-rust` D-Bus OSD fallback).
pub fn run_ui_loop(
    state_rx: Receiver<AppState>,
    ctrl_tx: Sender<ControlEvent>,
    initial_cfg: AppConfig,
) -> anyhow::Result<()> {
    let tray_handle = tray::spawn_tray(ctrl_tx.clone(), &initial_cfg);

    #[cfg(target_os = "linux")]
    let event_loop_res = if std::env::var_os("DISPLAY").is_some() {
        let mut builder = EventLoop::<UiEvent>::with_user_event();
        builder.with_x11().build().or_else(|_| EventLoop::<UiEvent>::with_user_event().build())
    } else {
        EventLoop::<UiEvent>::with_user_event().build()
    };
    #[cfg(not(target_os = "linux"))]
    let event_loop_res = EventLoop::<UiEvent>::with_user_event().build();

    match event_loop_res {
        Ok(event_loop) => {
            let proxy = event_loop.create_proxy();
            let bridge = spawn_state_bridge(state_rx, tray_handle, Some(proxy));
            let mut app = PillApp::new(ctrl_tx)?;
            let res = event_loop.run_app(&mut app);
            let _ = bridge.join();
            res?;
            Ok(())
        }
        Err(err) => {
            log::warn!("winit event loop unavailable ({err}); running in D-Bus OSD fallback mode");
            let bridge = spawn_state_bridge(state_rx, tray_handle, None);
            let _ = bridge.join();
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_types::{HotkeyMode, Language};

    #[test]
    fn pill_visibility_matches_active_states() {
        assert!(!should_show_pill(&AppState::Idle));
        assert!(should_show_pill(&AppState::Done {
            text_preview: "hello".into()
        }));
        assert!(!should_show_pill(&AppState::Error("oops".into())));

        assert!(should_show_pill(&AppState::Recording {
            lang: Language::Vi,
            rms: 0.4
        }));
        assert!(should_show_pill(&AppState::Transcribing {
            lang: Language::En
        }));
        assert!(should_show_pill(&AppState::Downloading {
            model: "zipformer-vi".into(),
            progress: 0.5
        }));
    }

    #[test]
    fn render_pill_draws_pixels_for_active_states_and_clears_on_idle() {
        let mut pixmap = Pixmap::new(PILL_WIDTH, PILL_HEIGHT).unwrap();
        let mut visual = PillVisualState::default();

        render_pill(&mut pixmap, &visual);
        assert!(pixmap.pixels().iter().all(|p| p.alpha() == 0));

        visual.set_state(AppState::Recording {
            lang: Language::Vi,
            rms: 0.75,
        });
        visual.advance(0.05);
        render_pill(&mut pixmap, &visual);
        assert!(pixmap.pixels().iter().any(|p| p.alpha() > 0));

        let mut argb = vec![0u32; (PILL_WIDTH * PILL_HEIGHT) as usize];
        pixmap_to_argb_u32(&pixmap, &mut argb);
        assert!(argb.iter().any(|&px| px != 0));

        visual.set_state(AppState::Transcribing { lang: Language::En });
        render_pill(&mut pixmap, &visual);
        assert!(pixmap.pixels().iter().any(|p| p.alpha() > 0));

        visual.set_state(AppState::Downloading {
            model: "zipformer".into(),
            progress: 0.65,
        });
        render_pill(&mut pixmap, &visual);
        assert!(pixmap.pixels().iter().any(|p| p.alpha() > 0));
    }

    #[test]
    fn tray_labels_and_menu_are_in_english() {
        assert_eq!(
            tray::format_status_label(&AppState::Idle, Language::Vi),
            "Status: Ready (VI)"
        );
        assert_eq!(
            tray::format_status_label(
                &AppState::Recording {
                    lang: Language::En,
                    rms: 0.2
                },
                Language::En
            ),
            "Status: Recording (EN)"
        );
        assert_eq!(
            tray::format_status_label(
                &AppState::Downloading {
                    model: "vi".into(),
                    progress: 0.42
                },
                Language::Vi
            ),
            "Status: Downloading vi (42%)"
        );

        let (tx, _rx) = crossbeam_channel::unbounded();
        let cfg = AppConfig {
            language: Language::En,
            hotkey_mode: HotkeyMode::HoldToTalk,
            audio_cue: false,
            ..AppConfig::default()
        };
        let t = tray::VibeZapTray::new(tx, &cfg);
        let menu = ksni::Tray::menu(&t);
        assert_eq!(menu.len(), 11);
    }

    #[test]
    fn tray_icon_generates_expected_argb_dimensions() {
        let icon = tray::render_tray_icon(&AppState::Recording {
            lang: Language::Vi,
            rms: 0.5,
        });
        assert_eq!(icon.width, 22);
        assert_eq!(icon.height, 22);
        assert_eq!(icon.data.len(), 22 * 22 * 4);
    }

    #[test]
    fn osd_formatting_produces_english_messages() {
        assert!(osd::format_state_osd(&AppState::Idle).is_none());
        let (summary, body, _) = osd::format_state_osd(&AppState::Recording {
            lang: Language::Vi,
            rms: 0.3,
        })
        .unwrap();
        assert_eq!(summary, "VibeZap — Recording");
        assert!(body.contains("Vietnamese"));
        assert!(body.contains("[VI]"));
    }

    #[test]
    fn spawn_state_bridge_deduplicates_30hz_recording_ticks_for_tray() {
        use std::sync::{Arc, Mutex};

        struct MockTrayState {
            tray: tray::VibeZapTray,
            update_count: usize,
            shutdown_count: usize,
        }

        #[derive(Clone)]
        struct MockTraySink(Arc<Mutex<MockTrayState>>);

        impl TraySink for MockTraySink {
            fn update(&self, f: impl FnOnce(&mut tray::VibeZapTray) + Send + 'static) {
                let mut guard = self.0.lock().unwrap();
                guard.update_count += 1;
                f(&mut guard.tray);
            }

            fn shutdown(&self) {
                let mut guard = self.0.lock().unwrap();
                guard.shutdown_count += 1;
            }
        }

        struct MockUiSink {
            states: Arc<Mutex<Vec<AppState>>>,
            shutdowns: Arc<Mutex<usize>>,
        }

        impl UiSink for MockUiSink {
            fn send_state(&mut self, state: AppState) -> bool {
                self.states.lock().unwrap().push(state);
                true
            }

            fn send_shutdown(&mut self) {
                *self.shutdowns.lock().unwrap() += 1;
            }
        }

        let (ctrl_tx, _ctrl_rx) = crossbeam_channel::unbounded();
        let tray_state = Arc::new(Mutex::new(MockTrayState {
            tray: tray::VibeZapTray::new(ctrl_tx, &AppConfig::default()),
            update_count: 0,
            shutdown_count: 0,
        }));
        let ui_states = Arc::new(Mutex::new(Vec::new()));
        let ui_shutdowns = Arc::new(Mutex::new(0));

        let (state_tx, state_rx) = crossbeam_channel::unbounded();
        let bridge = spawn_state_bridge_with(
            state_rx,
            Some(MockTraySink(tray_state.clone())),
            MockUiSink {
                states: ui_states.clone(),
                shutdowns: ui_shutdowns.clone(),
            },
        );

        // 1. Initial Idle -> 1 update
        state_tx.send(AppState::Idle).unwrap();
        // Duplicate Idle -> 0 updates
        state_tx.send(AppState::Idle).unwrap();

        // 2. 60 Recording ticks (2s @ 30Hz) with varying rms -> only 1 tray update!
        for i in 0..60 {
            let rms = ((i % 10) as f32) * 0.1;
            state_tx
                .send(AppState::Recording {
                    lang: Language::Vi,
                    rms,
                })
                .unwrap();
        }

        // 3. Language change while Recording -> 1 update
        state_tx
            .send(AppState::Recording {
                lang: Language::En,
                rms: 0.25,
            })
            .unwrap();

        // 4. Transcribing -> 1 update
        state_tx
            .send(AppState::Transcribing { lang: Language::En })
            .unwrap();

        // 5. Done -> 1 update
        state_tx
            .send(AppState::Done {
                text_preview: "hello world".into(),
            })
            .unwrap();

        // 6. Downloading: 42.1% -> 1 update, 42.3% (same 42%) -> 0 updates, 43.0% -> 1 update
        state_tx
            .send(AppState::Downloading {
                model: "zipformer".into(),
                progress: 0.421,
            })
            .unwrap();
        state_tx
            .send(AppState::Downloading {
                model: "zipformer".into(),
                progress: 0.423,
            })
            .unwrap();
        state_tx
            .send(AppState::Downloading {
                model: "zipformer".into(),
                progress: 0.430,
            })
            .unwrap();

        // 7. UpdateAvailable: first -> 1 update, duplicate -> 0 updates
        state_tx
            .send(AppState::UpdateAvailable {
                version: "0.2.0".into(),
            })
            .unwrap();
        state_tx
            .send(AppState::UpdateAvailable {
                version: "0.2.0".into(),
            })
            .unwrap();

        // 8. SyncLanguage -> 1 update, duplicate -> 0 updates
        state_tx.send(AppState::SyncLanguage(Language::Vi)).unwrap();
        state_tx.send(AppState::SyncLanguage(Language::Vi)).unwrap();

        // 9. Error -> 1 update, Idle -> 1 update
        state_tx.send(AppState::Error("oops".into())).unwrap();
        state_tx.send(AppState::Idle).unwrap();

        // 10. Shutdown
        state_tx.send(AppState::Shutdown).unwrap();
        bridge.join().unwrap();

        let guard = tray_state.lock().unwrap();
        // Expected updates:
        // Idle (1) + Recording Vi (1) + Recording En (1) + Transcribing En (1) + Done (1)
        // + Downloading 42% (1) + Downloading 43% (1) + UpdateAvailable 0.2.0 (1)
        // + SyncLanguage Vi (1) + Error (1) + Idle (1) = 11 total updates!
        assert_eq!(guard.update_count, 11);
        assert_eq!(guard.shutdown_count, 1);
        assert_eq!(guard.tray.language, Language::Vi);
        assert_eq!(guard.tray.available_update_version.as_deref(), Some("0.2.0"));
        assert_eq!(guard.tray.state, AppState::Idle);

        // UI sink still received all 60 Recording ticks + other non-Update/non-Shutdown states:
        // 2 Idle + 60 Recording Vi + 1 Recording En + 1 Transcribing + 1 Done + 3 Downloading
        // + 2 SyncLanguage + 1 Error + 1 Idle = 72
        assert_eq!(ui_states.lock().unwrap().len(), 72);
        assert_eq!(*ui_shutdowns.lock().unwrap(), 1);
    }
}
