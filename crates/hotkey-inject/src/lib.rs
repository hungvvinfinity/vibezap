use anyhow::{anyhow, Context, Result};
use core_types::{ControlEvent, HotkeyMode};
use crossbeam_channel::Sender;
use evdev::uinput::{VirtualDevice, VirtualDeviceBuilder};
use evdev::{AttributeSet, EventType, InputEvent, Key};
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Parsed hotkey combination (modifiers + trigger key).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotkeyBinding {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub super_key: bool,
    pub key: Key,
}

impl HotkeyBinding {
    /// Parse a hotkey string such as `"Ctrl+Grave"` or `"Ctrl+Alt+L"`.
    pub fn parse(spec: &str) -> Result<Self> {
        let mut ctrl = false;
        let mut alt = false;
        let mut shift = false;
        let mut super_key = false;
        let mut trigger: Option<Key> = None;

        for raw_part in spec.split('+') {
            let part = raw_part.trim();
            if part.is_empty() {
                continue;
            }
            match part.to_ascii_lowercase().as_str() {
                "ctrl" | "control" => ctrl = true,
                "alt" | "meta" => alt = true,
                "shift" => shift = true,
                "super" | "win" | "logo" => super_key = true,
                other => {
                    if trigger.is_some() {
                        return Err(anyhow!("hotkey '{spec}' has multiple trigger keys"));
                    }
                    trigger = Some(parse_key_name(other)?);
                }
            }
        }

        let key = trigger.ok_or_else(|| anyhow!("hotkey '{spec}' has no trigger key"))?;
        Ok(Self {
            ctrl,
            alt,
            shift,
            super_key,
            key,
        })
    }
}

fn parse_key_name(name: &str) -> Result<Key> {
    let key = match name.to_ascii_lowercase().as_str() {
        "grave" | "backtick" | "`" => Key::KEY_GRAVE,
        "space" => Key::KEY_SPACE,
        "enter" | "return" => Key::KEY_ENTER,
        "tab" => Key::KEY_TAB,
        "esc" | "escape" => Key::KEY_ESC,
        "backspace" => Key::KEY_BACKSPACE,
        "capslock" => Key::KEY_CAPSLOCK,
        "f1" => Key::KEY_F1,
        "f2" => Key::KEY_F2,
        "f3" => Key::KEY_F3,
        "f4" => Key::KEY_F4,
        "f5" => Key::KEY_F5,
        "f6" => Key::KEY_F6,
        "f7" => Key::KEY_F7,
        "f8" => Key::KEY_F8,
        "f9" => Key::KEY_F9,
        "f10" => Key::KEY_F10,
        "f11" => Key::KEY_F11,
        "f12" => Key::KEY_F12,
        "a" => Key::KEY_A,
        "b" => Key::KEY_B,
        "c" => Key::KEY_C,
        "d" => Key::KEY_D,
        "e" => Key::KEY_E,
        "f" => Key::KEY_F,
        "g" => Key::KEY_G,
        "h" => Key::KEY_H,
        "i" => Key::KEY_I,
        "j" => Key::KEY_J,
        "k" => Key::KEY_K,
        "l" => Key::KEY_L,
        "m" => Key::KEY_M,
        "n" => Key::KEY_N,
        "o" => Key::KEY_O,
        "p" => Key::KEY_P,
        "q" => Key::KEY_Q,
        "r" => Key::KEY_R,
        "s" => Key::KEY_S,
        "t" => Key::KEY_T,
        "u" => Key::KEY_U,
        "v" => Key::KEY_V,
        "w" => Key::KEY_W,
        "x" => Key::KEY_X,
        "y" => Key::KEY_Y,
        "z" => Key::KEY_Z,
        "0" => Key::KEY_0,
        "1" => Key::KEY_1,
        "2" => Key::KEY_2,
        "3" => Key::KEY_3,
        "4" => Key::KEY_4,
        "5" => Key::KEY_5,
        "6" => Key::KEY_6,
        "7" => Key::KEY_7,
        "8" => Key::KEY_8,
        "9" => Key::KEY_9,
        _ => return Err(anyhow!("unsupported key name: '{name}'")),
    };
    Ok(key)
}

#[derive(Debug, Default, Clone, Copy)]
struct ModifierState {
    left_ctrl: bool,
    right_ctrl: bool,
    left_alt: bool,
    right_alt: bool,
    left_shift: bool,
    right_shift: bool,
    left_super: bool,
    right_super: bool,
}

impl ModifierState {
    fn ctrl(&self) -> bool {
        self.left_ctrl || self.right_ctrl
    }

    fn alt(&self) -> bool {
        self.left_alt || self.right_alt
    }

    fn shift(&self) -> bool {
        self.left_shift || self.right_shift
    }

    fn super_key(&self) -> bool {
        self.left_super || self.right_super
    }

    fn any(&self) -> bool {
        self.ctrl() || self.alt() || self.shift() || self.super_key()
    }

    fn update(&mut self, key: Key, pressed: bool) -> bool {
        match key {
            Key::KEY_LEFTCTRL => self.left_ctrl = pressed,
            Key::KEY_RIGHTCTRL => self.right_ctrl = pressed,
            Key::KEY_LEFTALT => self.left_alt = pressed,
            Key::KEY_RIGHTALT => self.right_alt = pressed,
            Key::KEY_LEFTSHIFT => self.left_shift = pressed,
            Key::KEY_RIGHTSHIFT => self.right_shift = pressed,
            Key::KEY_LEFTMETA => self.left_super = pressed,
            Key::KEY_RIGHTMETA => self.right_super = pressed,
            _ => return false,
        }
        true
    }

    fn matches(&self, binding: &HotkeyBinding) -> bool {
        (!binding.ctrl || self.ctrl())
            && (!binding.alt || self.alt())
            && (!binding.shift || self.shift())
            && (!binding.super_key || self.super_key())
            && (binding.ctrl || !self.ctrl())
            && (binding.alt || !self.alt())
            && (binding.shift || !self.shift())
            && (binding.super_key || !self.super_key())
    }
}

/// Snapshot of currently held hotkey trigger/modifier keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HeldKeyState {
    pub trigger_pressed: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub super_key: bool,
}

impl HeldKeyState {
    pub fn any(self) -> bool {
        self.trigger_pressed || self.ctrl || self.alt || self.shift || self.super_key
    }
}

/// Result of waiting for held hotkey keys to be released before pasting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReleaseWaitOutcome {
    pub all_released: bool,
    pub waited: bool,
    pub remaining: HeldKeyState,
}

/// Pure state machine mapping `evdev` key events to `ControlEvent`s.
#[derive(Debug)]
pub struct HotkeyMatcher {
    main_hotkey: HotkeyBinding,
    lang_hotkey: HotkeyBinding,
    hotkey_mode: HotkeyMode,
    hold_activation_delay: Duration,
    modifiers: ModifierState,
    main_active: bool,
    main_trigger_pressed: bool,
    pending_deadline: Option<Instant>,
}

impl HotkeyMatcher {
    pub fn new(main_hotkey: HotkeyBinding, lang_hotkey: HotkeyBinding) -> Self {
        Self::with_hold_delay(
            main_hotkey,
            lang_hotkey,
            HotkeyMode::HoldToTalk,
            Duration::ZERO,
        )
    }

    pub fn with_hold_delay(
        main_hotkey: HotkeyBinding,
        lang_hotkey: HotkeyBinding,
        hotkey_mode: HotkeyMode,
        hold_activation_delay: Duration,
    ) -> Self {
        Self {
            main_hotkey,
            lang_hotkey,
            hotkey_mode,
            hold_activation_delay,
            modifiers: ModifierState::default(),
            main_active: false,
            main_trigger_pressed: false,
            pending_deadline: None,
        }
    }

    /// Update the active hotkey mode, cancelling any pending hold activation.
    pub fn set_hotkey_mode(&mut self, mode: HotkeyMode) {
        self.hotkey_mode = mode;
        if mode != HotkeyMode::HoldToTalk {
            self.pending_deadline = None;
        }
    }

    fn effective_hold_delay(&self) -> Duration {
        if self.hotkey_mode == HotkeyMode::HoldToTalk {
            self.hold_activation_delay
        } else {
            Duration::ZERO
        }
    }

    /// Returns the deadline at which a held Hold-to-Talk hotkey should activate, if pending.
    pub fn pending_deadline(&self) -> Option<Instant> {
        self.pending_deadline
    }

    /// Check whether a pending hold-to-activate timer has reached its deadline at `now`.
    pub fn poll_activation(&mut self, now: Instant) -> Option<ControlEvent> {
        if let Some(deadline) = self.pending_deadline {
            if now >= deadline && !self.main_active {
                self.pending_deadline = None;
                self.main_active = true;
                return Some(ControlEvent::HotkeyPressed);
            }
        }
        None
    }

    /// Returns `true` if the main trigger key or any modifier key is currently held down.
    pub fn has_held_keys(&self) -> bool {
        self.main_trigger_pressed || self.modifiers.any()
    }

    /// Snapshot of currently held trigger/modifier keys.
    pub fn held_key_state(&self) -> HeldKeyState {
        HeldKeyState {
            trigger_pressed: self.main_trigger_pressed,
            ctrl: self.modifiers.ctrl(),
            alt: self.modifiers.alt(),
            shift: self.modifiers.shift(),
            super_key: self.modifiers.super_key(),
        }
    }

    /// Process a single key event (`value`: 1 = press, 0 = release, 2 = repeat).
    pub fn handle_key(&mut self, key: Key, value: i32) -> Option<ControlEvent> {
        self.handle_key_at(key, value, Instant::now())
    }

    /// Process a single key event at explicit timestamp `now` (`value`: 1 = press, 0 = release, 2 = repeat).
    pub fn handle_key_at(
        &mut self,
        key: Key,
        value: i32,
        now: Instant,
    ) -> Option<ControlEvent> {
        // Ignore autorepeat events
        if value == 2 {
            return None;
        }
        let pressed = value == 1;
        let is_modifier = self.modifiers.update(key, pressed);
        if key == self.main_hotkey.key {
            self.main_trigger_pressed = pressed;
        }

        if !pressed {
            let trigger_released = key == self.main_hotkey.key;
            let modifier_released = is_modifier && !self.modifiers.matches(&self.main_hotkey);
            if self.pending_deadline.is_some() && (trigger_released || modifier_released) {
                // Released before the hold activation threshold: cancel timer, emit nothing.
                self.pending_deadline = None;
                return None;
            }
            // Release main hotkey if trigger key or any required modifier is released
            if self.main_active && (trigger_released || modifier_released) {
                self.main_active = false;
                return Some(ControlEvent::HotkeyReleased);
            }
        }

        if pressed {
            if key == self.main_hotkey.key && self.modifiers.matches(&self.main_hotkey) {
                let delay = self.effective_hold_delay();
                if delay.is_zero() {
                    self.pending_deadline = None;
                    self.main_active = true;
                    return Some(ControlEvent::HotkeyPressed);
                }
                if !self.main_active && self.pending_deadline.is_none() {
                    self.pending_deadline = Some(now + delay);
                }
                return None;
            } else {
                if self.pending_deadline.is_some()
                    && is_modifier
                    && !self.modifiers.matches(&self.main_hotkey)
                {
                    self.pending_deadline = None;
                }
                if key == self.lang_hotkey.key && self.modifiers.matches(&self.lang_hotkey) {
                    return Some(ControlEvent::ToggleLanguage);
                } else if key == Key::KEY_ESC && !self.modifiers.ctrl() && !self.modifiers.alt() {
                    return Some(ControlEvent::CancelRecording);
                }
            }
        }

        None
    }
}

/// Shared handle allowing `TextInjector` to wait until held hotkey keys/modifiers
/// are released before emitting a paste shortcut (prevents Hold-to-Talk modifiers
/// like `Ctrl` from turning `Shift+Insert` into `Ctrl+Shift+Insert`), and allowing
/// runtime updates to `HotkeyMode`.
#[derive(Clone)]
pub struct HotkeyReleaseWaiter {
    matcher: Arc<Mutex<HotkeyMatcher>>,
    released_cv: Arc<Condvar>,
    hold_cv: Arc<Condvar>,
}

impl HotkeyReleaseWaiter {
    /// Update the active hotkey mode at runtime (e.g. from the system tray).
    pub fn set_hotkey_mode(&self, mode: HotkeyMode) {
        let mut guard = match self.matcher.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.set_hotkey_mode(mode);
        drop(guard);
        self.hold_cv.notify_all();
    }

    /// Wait up to `timeout` until no hotkey trigger key or modifier key is held.
    pub fn wait_until_released(&self, timeout: Duration) -> ReleaseWaitOutcome {
        let mut guard = match self.matcher.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };

        if !guard.has_held_keys() {
            return ReleaseWaitOutcome {
                all_released: true,
                waited: false,
                remaining: HeldKeyState::default(),
            };
        }

        let deadline = Instant::now() + timeout;
        while guard.has_held_keys() {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (next_guard, wait_res) = match self.released_cv.wait_timeout(guard, deadline - now) {
                Ok(pair) => pair,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard = next_guard;
            if wait_res.timed_out() {
                break;
            }
        }

        let remaining = guard.held_key_state();
        ReleaseWaitOutcome {
            all_released: !remaining.any(),
            waited: true,
            remaining,
        }
    }
}

enum LockedSendStatus {
    Done,
    NeedsBlockingSend(ControlEvent),
    Disconnected,
}

fn try_send_while_locked(
    tx: &Sender<ControlEvent>,
    event: Option<ControlEvent>,
) -> LockedSendStatus {
    let Some(ev) = event else {
        return LockedSendStatus::Done;
    };
    match tx.try_send(ev) {
        Ok(()) => LockedSendStatus::Done,
        Err(crossbeam_channel::TrySendError::Full(ev)) => LockedSendStatus::NeedsBlockingSend(ev),
        Err(crossbeam_channel::TrySendError::Disconnected(_)) => LockedSendStatus::Disconnected,
    }
}

fn run_hold_timer_loop(
    matcher: Arc<Mutex<HotkeyMatcher>>,
    hold_cv: Arc<Condvar>,
    tx: Sender<ControlEvent>,
    stop_flag: Arc<AtomicBool>,
) {
    let mut guard = match matcher.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };

    while !stop_flag.load(Ordering::Acquire) {
        match guard.pending_deadline() {
            None => {
                guard = match hold_cv.wait(guard) {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
            }
            Some(deadline) => {
                let now = Instant::now();
                if now >= deadline {
                    let event = guard.poll_activation(now);
                    match try_send_while_locked(&tx, event) {
                        LockedSendStatus::Done => {}
                        LockedSendStatus::NeedsBlockingSend(ctrl_ev) => {
                            drop(guard);
                            if tx.send(ctrl_ev).is_err() {
                                return;
                            }
                            guard = match matcher.lock() {
                                Ok(g) => g,
                                Err(poisoned) => poisoned.into_inner(),
                            };
                        }
                        LockedSendStatus::Disconnected => return,
                    }
                } else {
                    let (next_guard, _) = match hold_cv.wait_timeout(guard, deadline - now) {
                        Ok(pair) => pair,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    guard = next_guard;
                }
            }
        }
    }
}

/// Monitors `/dev/input/event*` keyboard devices for global hotkeys via `evdev`.
pub struct HotkeyListener {
    stop_flag: Arc<AtomicBool>,
    workers: Vec<JoinHandle<()>>,
    timer_worker: Option<JoinHandle<()>>,
    hold_cv: Arc<Condvar>,
    release_waiter: HotkeyReleaseWaiter,
}

impl HotkeyListener {
    /// Start monitoring all accessible keyboard devices in `/dev/input/event*`
    /// with immediate activation (`hold_activation_delay_ms = 0`).
    pub fn start(tx: Sender<ControlEvent>, main_hotkey: &str, lang_hotkey: &str) -> Result<Self> {
        Self::start_with_options(tx, main_hotkey, lang_hotkey, HotkeyMode::HoldToTalk, 0)
    }

    /// Start monitoring all accessible keyboard devices in `/dev/input/event*`
    /// with configurable `HotkeyMode` and hold-to-activate delay.
    pub fn start_with_options(
        tx: Sender<ControlEvent>,
        main_hotkey: &str,
        lang_hotkey: &str,
        hotkey_mode: HotkeyMode,
        hold_activation_delay_ms: u64,
    ) -> Result<Self> {
        let main_binding = HotkeyBinding::parse(main_hotkey)
            .with_context(|| format!("invalid main hotkey '{main_hotkey}'"))?;
        let lang_binding = HotkeyBinding::parse(lang_hotkey)
            .with_context(|| format!("invalid language hotkey '{lang_hotkey}'"))?;

        let matcher = Arc::new(Mutex::new(HotkeyMatcher::with_hold_delay(
            main_binding,
            lang_binding,
            hotkey_mode,
            Duration::from_millis(hold_activation_delay_ms),
        )));
        let released_cv = Arc::new(Condvar::new());
        let hold_cv = Arc::new(Condvar::new());
        let release_waiter = HotkeyReleaseWaiter {
            matcher: Arc::clone(&matcher),
            released_cv: Arc::clone(&released_cv),
            hold_cv: Arc::clone(&hold_cv),
        };
        let stop_flag = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::new();

        for (path, mut device) in evdev::enumerate() {
            if !is_keyboard_device(&device, main_binding.key, lang_binding.key) {
                continue;
            }
            let dev_name = device.name().unwrap_or("unknown").to_string();
            log::info!("Monitoring keyboard device: {} ({})", dev_name, path.display());

            let matcher_ref = Arc::clone(&matcher);
            let released_cv_ref = Arc::clone(&released_cv);
            let hold_cv_ref = Arc::clone(&hold_cv);
            let tx_ref = tx.clone();
            let stop_ref = Arc::clone(&stop_flag);

            let handle = thread::Builder::new()
                .name(format!("voxtype-evdev-{}", workers.len()))
                .spawn(move || {
                    while !stop_ref.load(Ordering::Relaxed) {
                        match device.fetch_events() {
                            Ok(events) => {
                                for ev in events {
                                    if ev.event_type() == EventType::KEY {
                                        let key = Key::new(ev.code());
                                        let (send_status, all_released) = {
                                            let mut m = match matcher_ref.lock() {
                                                Ok(m) => m,
                                                Err(poisoned) => poisoned.into_inner(),
                                            };
                                            let ctrl_ev = m.handle_key_at(
                                                key,
                                                ev.value(),
                                                Instant::now(),
                                            );
                                            let released = !m.has_held_keys();
                                            (try_send_while_locked(&tx_ref, ctrl_ev), released)
                                        };
                                        if ev.value() != 2 {
                                            hold_cv_ref.notify_all();
                                        }
                                        if ev.value() == 0 && all_released {
                                            released_cv_ref.notify_all();
                                        }
                                        match send_status {
                                            LockedSendStatus::Done => {}
                                            LockedSendStatus::NeedsBlockingSend(ctrl_ev) => {
                                                if tx_ref.send(ctrl_ev).is_err() {
                                                    return;
                                                }
                                            }
                                            LockedSendStatus::Disconnected => return,
                                        }
                                    }
                                }
                            }
                            Err(err) => {
                                log::warn!("evdev read error on {dev_name}: {err}");
                                break;
                            }
                        }
                    }
                })
                .context("failed to spawn evdev listener thread")?;

            workers.push(handle);
        }

        if workers.is_empty() {
            return Err(anyhow!(
                "no readable keyboard devices found in /dev/input/event*; ensure user is in the 'input' group"
            ));
        }

        let timer_matcher = Arc::clone(&matcher);
        let timer_cv = Arc::clone(&hold_cv);
        let timer_tx = tx;
        let timer_stop = Arc::clone(&stop_flag);
        let timer_worker = thread::Builder::new()
            .name("voxtype-hold-timer".into())
            .spawn(move || {
                run_hold_timer_loop(timer_matcher, timer_cv, timer_tx, timer_stop);
            })
            .context("failed to spawn hold activation timer thread")?;

        Ok(Self {
            stop_flag,
            workers,
            timer_worker: Some(timer_worker),
            hold_cv,
            release_waiter,
        })
    }

    /// Return a cloneable waiter that blocks until held hotkey keys/modifiers are released.
    pub fn release_waiter(&self) -> HotkeyReleaseWaiter {
        self.release_waiter.clone()
    }

    pub fn stop(&mut self) {
        {
            let _guard = match self.release_waiter.matcher.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            self.stop_flag.store(true, Ordering::Release);
        }
        self.hold_cv.notify_all();
        if let Some(handle) = self.timer_worker.take() {
            let _ = handle.join();
        }
        // Note: evdev fetch_events() is blocking until next event; threads exit on channel drop or next event.
        self.workers.clear();
    }
}

impl Drop for HotkeyListener {
    fn drop(&mut self) {
        self.stop();
    }
}

fn is_keyboard_device(device: &evdev::Device, key1: Key, key2: Key) -> bool {
    if !device.supported_events().contains(EventType::KEY) {
        return false;
    }
    let Some(keys) = device.supported_keys() else {
        return false;
    };
    // Filter out mice/power buttons: require standard keyboard keys or the configured hotkey keys
    (keys.contains(Key::KEY_ENTER) && keys.contains(Key::KEY_LEFTCTRL))
        || (keys.contains(key1) && keys.contains(key2))
}

const KEY_RELEASE_WAIT_TIMEOUT: Duration = Duration::from_millis(1200);
const POST_RELEASE_SETTLE: Duration = Duration::from_millis(20);

/// Injects transcribed text into the active window using clipboard (`wl-copy` / `xclip` / `xsel` / `arboard`)
/// + `evdev::uinput::VirtualDevice` (`Ctrl+Shift+V` for terminals, `Ctrl+V` for other GUI apps,
/// or `Shift+Insert` with both CLIPBOARD and PRIMARY on Wayland when the active window is unknown),
/// then restores the previous clipboard contents.
pub struct TextInjector {
    uinput: VirtualDevice,
    clipboard: Option<arboard::Clipboard>,
    release_waiter: Option<HotkeyReleaseWaiter>,
}

impl TextInjector {
    pub fn new() -> Result<Self> {
        let mut keys = AttributeSet::<Key>::new();
        keys.insert(Key::KEY_LEFTCTRL);
        keys.insert(Key::KEY_LEFTSHIFT);
        keys.insert(Key::KEY_V);
        keys.insert(Key::KEY_INSERT);

        let uinput = VirtualDeviceBuilder::new()
            .context("failed to open /dev/uinput (ensure uinput permissions / udev rule)")?
            .name("voxtype-virtual-keyboard")
            .with_keys(&keys)
            .context("failed to register virtual keyboard keys")?
            .build()
            .context("failed to create uinput virtual keyboard")?;

        // Give Wayland/X11 compositor a brief moment to recognize the new virtual keyboard
        thread::sleep(Duration::from_millis(120));

        let clipboard = arboard::Clipboard::new().ok();
        Ok(Self {
            uinput,
            clipboard,
            release_waiter: None,
        })
    }

    /// Attach a `HotkeyReleaseWaiter` so paste chords wait until held hotkey keys/modifiers
    /// are released (important in Hold-to-Talk mode).
    pub fn set_release_waiter(&mut self, waiter: HotkeyReleaseWaiter) {
        self.release_waiter = Some(waiter);
    }

    /// Copy `text` to clipboard, emit the appropriate paste shortcut (`Ctrl+Shift+V` for terminals,
    /// `Ctrl+V` for GUI apps, or `Shift+Insert` with CLIPBOARD + PRIMARY on Wayland when the
    /// active window class cannot be determined), and restore the previous clipboard.
    pub fn inject_text(&mut self, text: &str) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }

        let active_class = detect_active_window_class();
        let shortcut = choose_paste_shortcut(is_wayland(), active_class.as_deref());
        log::debug!(
            "Injecting text: active_window_class={:?}, shortcut={:?}",
            active_class,
            shortcut
        );

        let prev_clipboard = get_clipboard_text(self.clipboard.as_mut());

        set_clipboard_text(self.clipboard.as_mut(), text)
            .context("failed to copy text to clipboard")?;
        if shortcut == PasteShortcut::ShiftInsert {
            if let Err(err) = set_primary_clipboard(text) {
                log::debug!("Failed to set primary clipboard: {err:#}");
            }
        }
        thread::sleep(Duration::from_millis(45));

        let mut effective_shortcut = shortcut;
        if let Some(waiter) = &self.release_waiter {
            let outcome = waiter.wait_until_released(KEY_RELEASE_WAIT_TIMEOUT);
            if outcome.waited {
                if outcome.all_released {
                    log::debug!("Held hotkey keys released before paste; settling 20ms");
                    thread::sleep(POST_RELEASE_SETTLE);
                } else {
                    log::warn!(
                        "Timed out waiting for held hotkey keys before paste: {:?}",
                        outcome.remaining
                    );
                    effective_shortcut =
                        resolve_shortcut_with_held_keys(shortcut, outcome.remaining);
                }
            }
        }

        match effective_shortcut {
            PasteShortcut::CtrlShiftV => self.emit_paste(true),
            PasteShortcut::CtrlV => self.emit_paste(false),
            PasteShortcut::ShiftInsert => self.send_shift_insert(),
        }
        .context("failed to emit paste shortcut")?;

        // Allow target application time to read clipboard before restoring
        thread::sleep(Duration::from_millis(160));

        match prev_clipboard {
            Some(prev) => {
                if let Err(err) = set_clipboard_text(self.clipboard.as_mut(), &prev) {
                    log::debug!("Failed to restore previous clipboard: {err:#}");
                }
            }
            None => {
                clear_clipboard(self.clipboard.as_mut());
            }
        }

        Ok(())
    }

    fn emit_chord(&mut self, modifiers: &[Key], key: Key) -> Result<()> {
        for &m in modifiers {
            self.uinput.emit(&[InputEvent::new(EventType::KEY, m.code(), 1)])?;
        }
        thread::sleep(Duration::from_millis(12));
        self.uinput.emit(&[InputEvent::new(EventType::KEY, key.code(), 1)])?;
        thread::sleep(Duration::from_millis(12));
        self.uinput.emit(&[InputEvent::new(EventType::KEY, key.code(), 0)])?;
        thread::sleep(Duration::from_millis(12));
        for &m in modifiers.iter().rev() {
            self.uinput.emit(&[InputEvent::new(EventType::KEY, m.code(), 0)])?;
        }
        Ok(())
    }

    fn emit_paste(&mut self, is_terminal: bool) -> Result<()> {
        if is_terminal {
            self.emit_chord(&[Key::KEY_LEFTCTRL, Key::KEY_LEFTSHIFT], Key::KEY_V)
        } else {
            self.emit_chord(&[Key::KEY_LEFTCTRL], Key::KEY_V)
        }
    }

    fn send_shift_insert(&mut self) -> Result<()> {
        self.emit_chord(&[Key::KEY_LEFTSHIFT], Key::KEY_INSERT)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PasteShortcut {
    CtrlV,
    CtrlShiftV,
    ShiftInsert,
}

fn choose_paste_shortcut(wayland: bool, active_window_class: Option<&str>) -> PasteShortcut {
    match active_window_class {
        Some(cls) if is_terminal_window_class(cls) => PasteShortcut::CtrlShiftV,
        Some(_) => PasteShortcut::CtrlV,
        None if wayland => PasteShortcut::ShiftInsert,
        None => PasteShortcut::CtrlV,
    }
}

fn resolve_shortcut_with_held_keys(
    shortcut: PasteShortcut,
    held: HeldKeyState,
) -> PasteShortcut {
    // On Wayland with unknown window class, Shift+Insert while Ctrl is still physically
    // held produces Ctrl+Shift+Insert (which fails to paste). Falling back to Ctrl+V
    // when only Ctrl remains held avoids sending Ctrl+Shift+Insert in GUI apps.
    if shortcut == PasteShortcut::ShiftInsert
        && held.ctrl
        && !held.shift
        && !held.alt
        && !held.super_key
        && !held.trigger_pressed
    {
        return PasteShortcut::CtrlV;
    }
    shortcut
}

const TERMINAL_WINDOW_CLASSES: &[&str] = &[
    "gnome-terminal",
    "org.gnome.terminal",
    "kgx",
    "gnome-console",
    "org.gnome.console",
    "kitty",
    "alacritty",
    "ghostty",
    "wezterm",
    "konsole",
    "xterm",
    "uxterm",
    "tilix",
    "terminator",
    "herdr",
    "ptyxis",
    "org.gnome.ptyxis",
    "foot",
    "urxvt",
    "xfce4-terminal",
    "mate-terminal",
    "lxterminal",
    "rio",
    "tabby",
    "warp",
];

/// Returns `true` if `window_class` matches a known terminal emulator.
pub fn is_terminal_window_class(window_class: &str) -> bool {
    let lower = window_class.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    TERMINAL_WINDOW_CLASSES
        .iter()
        .any(|term| lower.contains(term))
}

fn detect_active_window_class() -> Option<String> {
    // 1. Try GNOME Shell D-Bus Eval (works when unsafe-mode or eval is enabled)
    if let Ok(out) = Command::new("gdbus")
        .args([
            "call",
            "--session",
            "--dest",
            "org.gnome.Shell",
            "--object-path",
            "/org/gnome/Shell",
            "--method",
            "org.gnome.Shell.Eval",
            "global.display.focus_window ? global.display.focus_window.get_wm_class() : ''",
        ])
        .stderr(Stdio::null())
        .output()
    {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            if let Some(parsed) = parse_gnome_eval_string(&stdout) {
                if !parsed.is_empty() {
                    return Some(parsed);
                }
            }
        }
    }

    // 2. Try Hyprland IPC if running under Hyprland
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        if let Ok(out) = Command::new("hyprctl")
            .args(["activewindow", "-j"])
            .stderr(Stdio::null())
            .output()
        {
            if out.status.success() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                if let Some(cls) = parse_json_string_field(&stdout, "class") {
                    if !cls.is_empty() {
                        return Some(cls);
                    }
                }
            }
        }
    }

    // 3. Try Sway IPC if running under Sway
    if std::env::var_os("SWAYSOCK").is_some() {
        if let Ok(out) = Command::new("swaymsg")
            .args(["-t", "get_tree"])
            .stderr(Stdio::null())
            .output()
        {
            if out.status.success() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                if let Some(cls) = parse_sway_focused_app_id(&stdout) {
                    if !cls.is_empty() {
                        return Some(cls);
                    }
                }
            }
        }
    }

    // 4. Try xdotool (works on X11 and XWayland apps)
    if let Ok(out) = Command::new("xdotool")
        .args(["getactivewindow", "getwindowclassname"])
        .stderr(Stdio::null())
        .output()
    {
        if out.status.success() {
            let cls = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !cls.is_empty() {
                return Some(cls);
            }
        }
    }

    None
}

fn parse_gnome_eval_string(output: &str) -> Option<String> {
    // Format: `(true, '"Alacritty"')`
    let trimmed = output.trim();
    if !trimmed.starts_with("(true,") {
        return None;
    }
    let start = trimmed.find('"')?;
    let end = trimmed.rfind('"')?;
    if end > start {
        Some(trimmed[start + 1..end].to_string())
    } else {
        None
    }
}

fn parse_json_string_field(json: &str, field: &str) -> Option<String> {
    let needle = format!("\"{field}\":");
    let idx = json.find(&needle)?;
    let rest = json[idx + needle.len()..].trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn parse_sway_focused_app_id(tree_json: &str) -> Option<String> {
    let focused_idx = tree_json.find("\"focused\": true")
        .or_else(|| tree_json.find("\"focused\":true"))?;
    let window_slice = &tree_json[focused_idx.saturating_sub(400)..tree_json.len().min(focused_idx + 400)];
    parse_json_string_field(window_slice, "app_id")
        .or_else(|| parse_json_string_field(window_slice, "class"))
}

fn is_wayland() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_some()
}

fn try_pipe_command(program: &str, args: &[&str], input: &str) -> bool {
    let Ok(mut child) = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(input.as_bytes());
    }
    child.wait().is_ok_and(|s| s.success())
}

fn try_read_command(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program)
        .args(args)
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if output.status.success() {
        String::from_utf8(output.stdout).ok()
    } else {
        None
    }
}

fn get_clipboard_text(cb: Option<&mut arboard::Clipboard>) -> Option<String> {
    if is_wayland() {
        if let Some(s) = try_read_command("wl-paste", &["--no-newline"]) {
            return Some(s);
        }
    }

    if let Some(cb) = cb {
        if let Ok(s) = cb.get_text() {
            return Some(s);
        }
    }

    if let Some(s) = arboard::Clipboard::new()
        .ok()
        .and_then(|mut tmp| tmp.get_text().ok())
    {
        return Some(s);
    }

    if let Some(s) = try_read_command("xclip", &["-selection", "clipboard", "-o"]) {
        return Some(s);
    }

    try_read_command("xsel", &["-b", "-o"])
}

fn set_clipboard_text(cb: Option<&mut arboard::Clipboard>, text: &str) -> Result<()> {
    if is_wayland() && try_pipe_command("wl-copy", &[], text) {
        return Ok(());
    }

    if let Some(cb) = cb {
        if cb.set_text(text.to_string()).is_ok() {
            return Ok(());
        }
    }

    if try_pipe_command("xclip", &["-selection", "clipboard"], text) {
        return Ok(());
    }

    if try_pipe_command("xsel", &["-b", "-i"], text) {
        return Ok(());
    }

    let mut tmp = arboard::Clipboard::new().context("failed to open arboard clipboard")?;
    tmp.set_text(text.to_string())
        .context("arboard set_text failed")?;
    Ok(())
}

fn set_primary_clipboard(text: &str) -> Result<()> {
    if is_wayland() && try_pipe_command("wl-copy", &["--primary"], text) {
        return Ok(());
    }

    if try_pipe_command("xclip", &["-selection", "primary"], text) {
        return Ok(());
    }

    if try_pipe_command("xsel", &["-p", "-i"], text) {
        return Ok(());
    }

    Err(anyhow!(
        "failed to set primary selection via wl-copy, xclip, or xsel"
    ))
}

fn clear_clipboard(cb: Option<&mut arboard::Clipboard>) {
    if is_wayland()
        && Command::new("wl-copy")
            .arg("--clear")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    {
        return;
    }

    if let Some(cb) = cb {
        if cb.clear().is_ok() {
            return;
        }
    } else if let Ok(mut tmp) = arboard::Clipboard::new() {
        if tmp.clear().is_ok() {
            return;
        }
    }

    if try_pipe_command("xclip", &["-selection", "clipboard"], "") {
        return;
    }

    let _ = Command::new("xsel")
        .args(["-b", "-c"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_default_hotkeys() {
        let main = HotkeyBinding::parse("Ctrl+Grave").unwrap();
        assert!(main.ctrl);
        assert!(!main.alt);
        assert!(!main.shift);
        assert!(!main.super_key);
        assert_eq!(main.key, Key::KEY_GRAVE);

        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        assert!(lang.ctrl);
        assert!(lang.alt);
        assert!(!lang.shift);
        assert_eq!(lang.key, Key::KEY_L);
    }

    #[test]
    fn matcher_emits_pressed_released_and_language_toggle() {
        let main = HotkeyBinding::parse("Ctrl+Grave").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let mut matcher = HotkeyMatcher::new(main, lang);

        // Press Ctrl + Grave -> HotkeyPressed
        assert_eq!(matcher.handle_key(Key::KEY_LEFTCTRL, 1), None);
        assert_eq!(
            matcher.handle_key(Key::KEY_GRAVE, 1),
            Some(ControlEvent::HotkeyPressed)
        );
        // Autorepeat should be ignored
        assert_eq!(matcher.handle_key(Key::KEY_GRAVE, 2), None);
        // Release Grave -> HotkeyReleased
        assert_eq!(
            matcher.handle_key(Key::KEY_GRAVE, 0),
            Some(ControlEvent::HotkeyReleased)
        );
        assert_eq!(matcher.handle_key(Key::KEY_LEFTCTRL, 0), None);

        // Press Ctrl + Grave, then release Ctrl first -> HotkeyReleased
        assert_eq!(matcher.handle_key(Key::KEY_RIGHTCTRL, 1), None);
        assert_eq!(
            matcher.handle_key(Key::KEY_GRAVE, 1),
            Some(ControlEvent::HotkeyPressed)
        );
        assert_eq!(
            matcher.handle_key(Key::KEY_RIGHTCTRL, 0),
            Some(ControlEvent::HotkeyReleased)
        );
        assert_eq!(matcher.handle_key(Key::KEY_GRAVE, 0), None);

        // Press Ctrl + Alt + L -> ToggleLanguage
        assert_eq!(matcher.handle_key(Key::KEY_LEFTCTRL, 1), None);
        assert_eq!(matcher.handle_key(Key::KEY_LEFTALT, 1), None);
        assert_eq!(
            matcher.handle_key(Key::KEY_L, 1),
            Some(ControlEvent::ToggleLanguage)
        );
    }

    #[test]
    fn matcher_requires_exact_modifiers() {
        let main = HotkeyBinding::parse("Ctrl+Grave").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let mut matcher = HotkeyMatcher::new(main, lang);

        // Ctrl+Alt+Grave should NOT trigger Ctrl+Grave
        assert_eq!(matcher.handle_key(Key::KEY_LEFTCTRL, 1), None);
        assert_eq!(matcher.handle_key(Key::KEY_LEFTALT, 1), None);
        assert_eq!(matcher.handle_key(Key::KEY_GRAVE, 1), None);
    }

    #[test]
    fn parse_and_match_f9_hold_to_talk() {
        let main = HotkeyBinding::parse("F9").unwrap();
        assert!(!main.ctrl);
        assert!(!main.alt);
        assert!(!main.shift);
        assert!(!main.super_key);
        assert_eq!(main.key, Key::KEY_F9);

        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let mut matcher = HotkeyMatcher::new(main, lang);

        // Press F9 -> HotkeyPressed
        assert_eq!(
            matcher.handle_key(Key::KEY_F9, 1),
            Some(ControlEvent::HotkeyPressed)
        );
        // Autorepeat while held -> None
        assert_eq!(matcher.handle_key(Key::KEY_F9, 2), None);
        // Release F9 -> HotkeyReleased
        assert_eq!(
            matcher.handle_key(Key::KEY_F9, 0),
            Some(ControlEvent::HotkeyReleased)
        );
        // Extra release without active press -> None
        assert_eq!(matcher.handle_key(Key::KEY_F9, 0), None);

        // Modifier + F9 should NOT trigger plain F9
        assert_eq!(matcher.handle_key(Key::KEY_LEFTCTRL, 1), None);
        assert_eq!(matcher.handle_key(Key::KEY_F9, 1), None);
        assert_eq!(matcher.handle_key(Key::KEY_F9, 0), None);
        assert_eq!(matcher.handle_key(Key::KEY_LEFTCTRL, 0), None);

        // Verify release-waiter behavior for F9
        let matcher = Arc::new(Mutex::new(HotkeyMatcher::new(main, lang)));
        let released_cv = Arc::new(Condvar::new());
        let hold_cv = Arc::new(Condvar::new());
        let waiter = HotkeyReleaseWaiter {
            matcher: Arc::clone(&matcher),
            released_cv: Arc::clone(&released_cv),
            hold_cv: Arc::clone(&hold_cv),
        };

        // Hold F9 -> waiter times out while held
        {
            let mut m = matcher.lock().unwrap();
            assert_eq!(
                m.handle_key(Key::KEY_F9, 1),
                Some(ControlEvent::HotkeyPressed)
            );
        }
        let timed_out = waiter.wait_until_released(Duration::from_millis(25));
        assert!(!timed_out.all_released);
        assert!(timed_out.waited);
        assert!(timed_out.remaining.trigger_pressed);

        // Release F9 from another thread -> waiter wakes up cleanly
        let matcher_clone = Arc::clone(&matcher);
        let cv_clone = Arc::clone(&released_cv);
        let releaser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(25));
            let mut m = matcher_clone.lock().unwrap();
            assert_eq!(
                m.handle_key(Key::KEY_F9, 0),
                Some(ControlEvent::HotkeyReleased)
            );
            cv_clone.notify_all();
        });

        let woke = waiter.wait_until_released(Duration::from_millis(500));
        releaser.join().unwrap();
        assert!(woke.all_released);
        assert!(woke.waited);
        assert_eq!(woke.remaining, HeldKeyState::default());
    }

    #[test]
    fn detects_terminal_window_classes_and_ignores_gui_apps() {
        for term in [
            "gnome-terminal",
            "org.gnome.Terminal",
            "kgx",
            "gnome-console",
            "org.gnome.Console",
            "kitty",
            "Alacritty",
            "com.mitchellh.ghostty",
            "org.wezfurlong.wezterm",
            "konsole",
            "XTerm",
            "tilix",
            "terminator",
            "herdr",
            "ptyxis",
            "rio",
            "tabby",
            "warp",
        ] {
            assert!(
                is_terminal_window_class(term),
                "expected '{term}' to be detected as terminal"
            );
        }

        for gui in [
            "",
            "firefox",
            "google-chrome",
            "code",
            "slack",
            "libreoffice-writer",
            "org.gnome.Nautilus",
        ] {
            assert!(
                !is_terminal_window_class(gui),
                "expected '{gui}' not to be detected as terminal"
            );
        }

        assert_eq!(
            parse_gnome_eval_string("(true, '\"Alacritty\"')").as_deref(),
            Some("Alacritty")
        );
        assert_eq!(parse_gnome_eval_string("(false, '')"), None);
        assert_eq!(
            parse_json_string_field(r#"{"class": "kitty", "title": "bash"}"#, "class").as_deref(),
            Some("kitty")
        );
    }

    #[test]
    fn chooses_paste_shortcut_for_wayland_and_x11() {
        assert_eq!(
            choose_paste_shortcut(true, None),
            PasteShortcut::ShiftInsert
        );
        assert_eq!(
            choose_paste_shortcut(true, Some("ptyxis")),
            PasteShortcut::CtrlShiftV
        );
        assert_eq!(
            choose_paste_shortcut(true, Some("org.gnome.TextEditor")),
            PasteShortcut::CtrlV
        );
        assert_eq!(
            choose_paste_shortcut(false, None),
            PasteShortcut::CtrlV
        );
        assert_eq!(
            choose_paste_shortcut(false, Some("Alacritty")),
            PasteShortcut::CtrlShiftV
        );
        assert_eq!(
            choose_paste_shortcut(false, Some("code")),
            PasteShortcut::CtrlV
        );
    }

    #[test]
    fn matcher_tracks_remaining_held_keys_across_partial_release() {
        let main = HotkeyBinding::parse("Ctrl+Grave").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let mut matcher = HotkeyMatcher::new(main, lang);

        assert!(!matcher.has_held_keys());

        // Hold Ctrl + Grave
        assert_eq!(matcher.handle_key(Key::KEY_LEFTCTRL, 1), None);
        assert_eq!(
            matcher.handle_key(Key::KEY_GRAVE, 1),
            Some(ControlEvent::HotkeyPressed)
        );
        assert!(matcher.has_held_keys());

        // Release Grave first: HotkeyReleased fires immediately, but Ctrl is still held
        assert_eq!(
            matcher.handle_key(Key::KEY_GRAVE, 0),
            Some(ControlEvent::HotkeyReleased)
        );
        assert!(matcher.has_held_keys());
        assert_eq!(
            matcher.held_key_state(),
            HeldKeyState {
                trigger_pressed: false,
                ctrl: true,
                alt: false,
                shift: false,
                super_key: false,
            }
        );

        // Release Ctrl -> all held keys cleared
        assert_eq!(matcher.handle_key(Key::KEY_LEFTCTRL, 0), None);
        assert!(!matcher.has_held_keys());

        // Hold Ctrl + Grave again, then release Ctrl first -> Grave is still held
        assert_eq!(matcher.handle_key(Key::KEY_LEFTCTRL, 1), None);
        assert_eq!(
            matcher.handle_key(Key::KEY_GRAVE, 1),
            Some(ControlEvent::HotkeyPressed)
        );
        assert_eq!(
            matcher.handle_key(Key::KEY_LEFTCTRL, 0),
            Some(ControlEvent::HotkeyReleased)
        );
        assert!(matcher.has_held_keys());
        assert_eq!(
            matcher.held_key_state(),
            HeldKeyState {
                trigger_pressed: true,
                ctrl: false,
                alt: false,
                shift: false,
                super_key: false,
            }
        );

        // Release Grave -> all held keys cleared
        assert_eq!(matcher.handle_key(Key::KEY_GRAVE, 0), None);
        assert!(!matcher.has_held_keys());
    }

    #[test]
    fn release_waiter_wakes_on_release_and_times_out_when_still_held() {
        let main = HotkeyBinding::parse("Ctrl+Grave").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let matcher = Arc::new(Mutex::new(HotkeyMatcher::new(main, lang)));
        let released_cv = Arc::new(Condvar::new());
        let hold_cv = Arc::new(Condvar::new());
        let waiter = HotkeyReleaseWaiter {
            matcher: Arc::clone(&matcher),
            released_cv: Arc::clone(&released_cv),
            hold_cv: Arc::clone(&hold_cv),
        };

        // Immediately returns when nothing is held
        let immediate = waiter.wait_until_released(Duration::from_millis(100));
        assert!(immediate.all_released);
        assert!(!immediate.waited);

        // Simulate Grave released while Ctrl remains held
        {
            let mut m = matcher.lock().unwrap();
            assert_eq!(m.handle_key(Key::KEY_LEFTCTRL, 1), None);
            assert_eq!(
                m.handle_key(Key::KEY_GRAVE, 1),
                Some(ControlEvent::HotkeyPressed)
            );
            assert_eq!(
                m.handle_key(Key::KEY_GRAVE, 0),
                Some(ControlEvent::HotkeyReleased)
            );
        }

        // Timeout when Ctrl stays held
        let timed_out = waiter.wait_until_released(Duration::from_millis(25));
        assert!(!timed_out.all_released);
        assert!(timed_out.waited);
        assert!(timed_out.remaining.ctrl);
        assert!(!timed_out.remaining.trigger_pressed);

        // Wake up when Ctrl is released on another thread
        let matcher_clone = Arc::clone(&matcher);
        let cv_clone = Arc::clone(&released_cv);
        let releaser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(25));
            let mut m = matcher_clone.lock().unwrap();
            m.handle_key(Key::KEY_LEFTCTRL, 0);
            cv_clone.notify_all();
        });

        let woke = waiter.wait_until_released(Duration::from_millis(500));
        releaser.join().unwrap();
        assert!(woke.all_released);
        assert!(woke.waited);
        assert_eq!(woke.remaining, HeldKeyState::default());
    }

    #[test]
    fn resolve_shortcut_avoids_ctrl_shift_insert_when_only_ctrl_still_held() {
        let only_ctrl = HeldKeyState {
            ctrl: true,
            ..Default::default()
        };
        assert_eq!(
            resolve_shortcut_with_held_keys(PasteShortcut::ShiftInsert, only_ctrl),
            PasteShortcut::CtrlV
        );
        assert_eq!(
            resolve_shortcut_with_held_keys(PasteShortcut::CtrlShiftV, only_ctrl),
            PasteShortcut::CtrlShiftV
        );

        let ctrl_and_shift = HeldKeyState {
            ctrl: true,
            shift: true,
            ..Default::default()
        };
        assert_eq!(
            resolve_shortcut_with_held_keys(PasteShortcut::ShiftInsert, ctrl_and_shift),
            PasteShortcut::ShiftInsert
        );
    }

    #[test]
    fn hold_activation_delay_ignores_quick_tap_and_activates_after_2s() {
        let main = HotkeyBinding::parse("F9").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let mut matcher = HotkeyMatcher::with_hold_delay(
            main,
            lang,
            HotkeyMode::HoldToTalk,
            Duration::from_millis(2000),
        );

        let t0 = Instant::now();

        // Quick tap (< 2000ms): press F9, autorepeat, release at 1500ms -> nothing emitted
        assert_eq!(matcher.handle_key_at(Key::KEY_F9, 1, t0), None);
        assert!(matcher.pending_deadline().is_some());
        assert_eq!(
            matcher.handle_key_at(Key::KEY_F9, 2, t0 + Duration::from_millis(500)),
            None
        );
        assert_eq!(
            matcher.poll_activation(t0 + Duration::from_millis(1499)),
            None
        );
        assert_eq!(
            matcher.handle_key_at(Key::KEY_F9, 0, t0 + Duration::from_millis(1500)),
            None
        );
        assert!(matcher.pending_deadline().is_none());
        assert_eq!(
            matcher.poll_activation(t0 + Duration::from_millis(2500)),
            None
        );

        // Hold >= 2000ms: press F9, ignore autorepeat, activate at 2000ms, release at 3200ms
        let t1 = t0 + Duration::from_secs(5);
        assert_eq!(matcher.handle_key_at(Key::KEY_F9, 1, t1), None);
        assert_eq!(
            matcher.handle_key_at(Key::KEY_F9, 2, t1 + Duration::from_millis(600)),
            None
        );
        assert_eq!(
            matcher.poll_activation(t1 + Duration::from_millis(1999)),
            None
        );
        assert_eq!(
            matcher.poll_activation(t1 + Duration::from_millis(2000)),
            Some(ControlEvent::HotkeyPressed)
        );
        assert!(matcher.pending_deadline().is_none());
        // Autorepeat while active is ignored
        assert_eq!(
            matcher.handle_key_at(Key::KEY_F9, 2, t1 + Duration::from_millis(2500)),
            None
        );
        // Releasing F9 after activation emits HotkeyReleased
        assert_eq!(
            matcher.handle_key_at(Key::KEY_F9, 0, t1 + Duration::from_millis(3200)),
            Some(ControlEvent::HotkeyReleased)
        );
    }

    #[test]
    fn toggle_mode_bypasses_hold_activation_delay() {
        let main = HotkeyBinding::parse("F9").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let mut matcher = HotkeyMatcher::with_hold_delay(
            main,
            lang,
            HotkeyMode::Toggle,
            Duration::from_millis(2000),
        );

        let t0 = Instant::now();
        assert_eq!(
            matcher.handle_key_at(Key::KEY_F9, 1, t0),
            Some(ControlEvent::HotkeyPressed)
        );
        assert!(matcher.pending_deadline().is_none());
        assert_eq!(
            matcher.handle_key_at(Key::KEY_F9, 0, t0 + Duration::from_millis(50)),
            Some(ControlEvent::HotkeyReleased)
        );
    }

    #[test]
    fn hold_timer_thread_activates_after_delay_and_cancels_on_early_release() {
        let main = HotkeyBinding::parse("F9").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let matcher = Arc::new(Mutex::new(HotkeyMatcher::with_hold_delay(
            main,
            lang,
            HotkeyMode::HoldToTalk,
            Duration::from_millis(60),
        )));
        let hold_cv = Arc::new(Condvar::new());
        let stop_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = crossbeam_channel::unbounded();

        let timer = thread::spawn({
            let matcher = Arc::clone(&matcher);
            let hold_cv = Arc::clone(&hold_cv);
            let stop_flag = Arc::clone(&stop_flag);
            move || run_hold_timer_loop(matcher, hold_cv, tx, stop_flag)
        });

        // Early release (< 60ms) emits nothing
        {
            let mut m = matcher.lock().unwrap();
            assert_eq!(m.handle_key(Key::KEY_F9, 1), None);
        }
        hold_cv.notify_all();
        thread::sleep(Duration::from_millis(20));
        {
            let mut m = matcher.lock().unwrap();
            assert_eq!(m.handle_key(Key::KEY_F9, 0), None);
        }
        hold_cv.notify_all();
        thread::sleep(Duration::from_millis(70));
        assert!(rx.try_recv().is_err());

        // Hold >= 60ms activates via timer thread
        {
            let mut m = matcher.lock().unwrap();
            assert_eq!(m.handle_key(Key::KEY_F9, 1), None);
        }
        hold_cv.notify_all();
        let ev = rx.recv_timeout(Duration::from_millis(300)).unwrap();
        assert_eq!(ev, ControlEvent::HotkeyPressed);

        {
            let mut m = matcher.lock().unwrap();
            assert_eq!(m.handle_key(Key::KEY_F9, 0), Some(ControlEvent::HotkeyReleased));
        }
        hold_cv.notify_all();

        {
            let _guard = matcher.lock().unwrap();
            stop_flag.store(true, Ordering::Release);
        }
        hold_cv.notify_all();
        timer.join().unwrap();
    }

    #[test]
    fn release_waiter_set_hotkey_mode_switches_between_hold_and_toggle() {
        let main = HotkeyBinding::parse("F9").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let matcher = Arc::new(Mutex::new(HotkeyMatcher::with_hold_delay(
            main,
            lang,
            HotkeyMode::HoldToTalk,
            Duration::from_millis(2000),
        )));
        let released_cv = Arc::new(Condvar::new());
        let hold_cv = Arc::new(Condvar::new());
        let waiter = HotkeyReleaseWaiter {
            matcher: Arc::clone(&matcher),
            released_cv,
            hold_cv,
        };

        // Press F9 in HoldToTalk mode -> enters pending state
        {
            let mut m = matcher.lock().unwrap();
            assert_eq!(m.handle_key(Key::KEY_F9, 1), None);
            assert!(m.pending_deadline().is_some());
        }

        // Switching to Toggle mid-hold cancels pending_deadline cleanly
        waiter.set_hotkey_mode(HotkeyMode::Toggle);
        {
            let mut m = matcher.lock().unwrap();
            assert!(m.pending_deadline().is_none());
            // Releasing the cancelled F9 press does not emit HotkeyReleased
            assert_eq!(m.handle_key(Key::KEY_F9, 0), None);

            // Next F9 press in Toggle mode activates immediately without 2s delay
            assert_eq!(
                m.handle_key(Key::KEY_F9, 1),
                Some(ControlEvent::HotkeyPressed)
            );
            assert!(m.pending_deadline().is_none());
            assert_eq!(
                m.handle_key(Key::KEY_F9, 0),
                Some(ControlEvent::HotkeyReleased)
            );
        }

        // Switching back to HoldToTalk re-enables the 2s pending hold timer
        waiter.set_hotkey_mode(HotkeyMode::HoldToTalk);
        {
            let mut m = matcher.lock().unwrap();
            assert_eq!(m.handle_key(Key::KEY_F9, 1), None);
            assert!(m.pending_deadline().is_some());
            assert_eq!(m.handle_key(Key::KEY_F9, 0), None);
        }
    }
}
