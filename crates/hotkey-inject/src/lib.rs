use anyhow::{anyhow, Context, Result};
use core_types::{ControlEvent, HotkeyMode};
use crossbeam_channel::Sender;
use evdev::uinput::{VirtualDevice, VirtualDeviceBuilder};
use evdev::{AttributeSet, AttributeSetRef, BusType, EventType, InputEvent, Key, Synchronization};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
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

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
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

    fn missing_required(&self, binding: &HotkeyBinding) -> bool {
        (binding.ctrl && !self.ctrl())
            || (binding.alt && !self.alt())
            || (binding.shift && !self.shift())
            || (binding.super_key && !self.super_key())
    }

    fn merge_from(&mut self, other: &Self) {
        self.left_ctrl |= other.left_ctrl;
        self.right_ctrl |= other.right_ctrl;
        self.left_alt |= other.left_alt;
        self.right_alt |= other.right_alt;
        self.left_shift |= other.left_shift;
        self.right_shift |= other.right_shift;
        self.left_super |= other.left_super;
        self.right_super |= other.right_super;
    }

    fn from_key_set(keys: &AttributeSet<Key>) -> Self {
        Self {
            left_ctrl: keys.contains(Key::KEY_LEFTCTRL),
            right_ctrl: keys.contains(Key::KEY_RIGHTCTRL),
            left_alt: keys.contains(Key::KEY_LEFTALT),
            right_alt: keys.contains(Key::KEY_RIGHTALT),
            left_shift: keys.contains(Key::KEY_LEFTSHIFT),
            right_shift: keys.contains(Key::KEY_RIGHTSHIFT),
            left_super: keys.contains(Key::KEY_LEFTMETA),
            right_super: keys.contains(Key::KEY_RIGHTMETA),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct DeviceKeyState {
    modifiers: ModifierState,
    main_trigger: bool,
}

impl DeviceKeyState {
    fn any(&self) -> bool {
        self.main_trigger || self.modifiers.any()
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
    devices: HashMap<usize, DeviceKeyState>,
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
            devices: HashMap::new(),
        }
    }

    /// Update the active hotkey mode, cancelling any pending hold activation and active state.
    pub fn set_hotkey_mode(&mut self, mode: HotkeyMode) {
        self.hotkey_mode = mode;
        self.main_active = false;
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
            if now >= deadline {
                self.pending_deadline = None;
                if !self.main_active {
                    self.main_active = true;
                    return Some(ControlEvent::HotkeyPressed);
                }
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

    fn recompute_aggregate_keys(&mut self) {
        let mut agg_mods = ModifierState::default();
        let mut agg_trigger = false;
        for dev in self.devices.values() {
            agg_mods.merge_from(&dev.modifiers);
            agg_trigger |= dev.main_trigger;
        }
        self.modifiers = agg_mods;
        self.main_trigger_pressed = agg_trigger;
    }

    /// Clear all held keys associated with `device_id` (e.g. when a keyboard disconnects).
    pub fn clear_device(&mut self, device_id: usize) -> Option<ControlEvent> {
        if self.devices.remove(&device_id).is_none() {
            return None;
        }
        self.recompute_aggregate_keys();
        self.invalidate_if_unheld()
    }

    /// Resynchronize held keys for `device_id` from an authoritative kernel `get_key_state()` snapshot.
    pub fn resync_device_keys(
        &mut self,
        device_id: usize,
        pressed_keys: &AttributeSet<Key>,
    ) -> Option<ControlEvent> {
        let state = DeviceKeyState {
            modifiers: ModifierState::from_key_set(pressed_keys),
            main_trigger: pressed_keys.contains(self.main_hotkey.key),
        };
        if state.any() {
            self.devices.insert(device_id, state);
        } else {
            self.devices.remove(&device_id);
        }
        self.recompute_aggregate_keys();
        self.invalidate_if_unheld()
    }

    fn invalidate_if_unheld(&mut self) -> Option<ControlEvent> {
        let missing_trigger_or_required =
            !self.main_trigger_pressed || self.modifiers.missing_required(&self.main_hotkey);
        if self.pending_deadline.is_some()
            && (!self.main_trigger_pressed || !self.modifiers.matches(&self.main_hotkey))
        {
            self.pending_deadline = None;
        }
        if self.main_active && missing_trigger_or_required {
            self.main_active = false;
            return Some(ControlEvent::HotkeyReleased);
        }
        None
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
        self.handle_device_key_at(0, key, value, now)
    }

    /// Process a single key event from a specific `device_id` at explicit timestamp `now`.
    pub fn handle_device_key_at(
        &mut self,
        device_id: usize,
        key: Key,
        value: i32,
        now: Instant,
    ) -> Option<ControlEvent> {
        // Ignore autorepeat and unknown event values
        if value != 0 && value != 1 {
            return None;
        }
        let pressed = value == 1;
        let mut dev_state = self.devices.get(&device_id).copied().unwrap_or_default();
        let is_modifier = dev_state.modifiers.update(key, pressed);
        if key == self.main_hotkey.key {
            dev_state.main_trigger = pressed;
        }
        if dev_state.any() {
            self.devices.insert(device_id, dev_state);
        } else {
            self.devices.remove(&device_id);
        }
        self.recompute_aggregate_keys();

        if !pressed {
            let trigger_released = key == self.main_hotkey.key && !self.main_trigger_pressed;
            let modifier_released =
                is_modifier && self.modifiers.missing_required(&self.main_hotkey);
            if self.pending_deadline.is_some() && (trigger_released || modifier_released) {
                // Released before the hold activation threshold: cancel timer, emit nothing.
                self.pending_deadline = None;
                if !self.main_active {
                    return None;
                }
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
                self.main_active = false;
                if self.pending_deadline.is_none() {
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
                    self.pending_deadline = None;
                    self.main_active = false;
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

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

struct DispatchState {
    pending: VecDeque<ControlEvent>,
    flushing: bool,
}

enum DispatchAction {
    Done,
    SendLoop(ControlEvent),
    Disconnected,
}

/// Preserves strict causal FIFO ordering of `ControlEvent`s across multiple threads
/// (evdev workers + hold timer) into a potentially-bounded `Sender`, without holding
/// the `HotkeyMatcher` mutex across blocking channel sends.
struct EventDispatcher {
    tx: Sender<ControlEvent>,
    state: Mutex<DispatchState>,
}

impl EventDispatcher {
    fn new(tx: Sender<ControlEvent>) -> Self {
        Self {
            tx,
            state: Mutex::new(DispatchState {
                pending: VecDeque::new(),
                flushing: false,
            }),
        }
    }

    fn enqueue(&self, event: Option<ControlEvent>) -> DispatchAction {
        let Some(ev) = event else {
            return DispatchAction::Done;
        };
        let mut st = lock_unpoisoned(&self.state);
        if st.flushing {
            st.pending.push_back(ev);
            return DispatchAction::Done;
        }
        if st.pending.is_empty() {
            match self.tx.try_send(ev) {
                Ok(()) => return DispatchAction::Done,
                Err(crossbeam_channel::TrySendError::Full(ev)) => {
                    st.flushing = true;
                    return DispatchAction::SendLoop(ev);
                }
                Err(crossbeam_channel::TrySendError::Disconnected(_)) => {
                    return DispatchAction::Disconnected;
                }
            }
        }
        st.pending.push_back(ev);
        st.flushing = true;
        let first = st.pending.pop_front().expect("pending non-empty");
        DispatchAction::SendLoop(first)
    }

    fn finish_send(&self, action: DispatchAction) -> bool {
        let mut current = match action {
            DispatchAction::Done => return true,
            DispatchAction::Disconnected => return false,
            DispatchAction::SendLoop(ev) => ev,
        };
        'outer: loop {
            if self.tx.send(current).is_err() {
                let mut st = lock_unpoisoned(&self.state);
                st.pending.clear();
                st.flushing = false;
                return false;
            }
            let mut st = lock_unpoisoned(&self.state);
            while let Some(queued) = st.pending.pop_front() {
                match self.tx.try_send(queued) {
                    Ok(()) => {}
                    Err(crossbeam_channel::TrySendError::Full(ev)) => {
                        current = ev;
                        continue 'outer;
                    }
                    Err(crossbeam_channel::TrySendError::Disconnected(_)) => {
                        st.pending.clear();
                        st.flushing = false;
                        return false;
                    }
                }
            }
            st.flushing = false;
            return true;
        }
    }
}

#[cfg(test)]
fn run_hold_timer_loop(
    matcher: Arc<Mutex<HotkeyMatcher>>,
    hold_cv: Arc<Condvar>,
    tx: Sender<ControlEvent>,
    stop_flag: Arc<AtomicBool>,
) {
    let dispatcher = Arc::new(EventDispatcher::new(tx));
    run_hold_timer_loop_with_dispatcher(matcher, hold_cv, dispatcher, stop_flag);
}

fn run_hold_timer_loop_with_dispatcher(
    matcher: Arc<Mutex<HotkeyMatcher>>,
    hold_cv: Arc<Condvar>,
    dispatcher: Arc<EventDispatcher>,
    stop_flag: Arc<AtomicBool>,
) {
    let mut guard = lock_unpoisoned(&matcher);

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
                    let action = dispatcher.enqueue(event);
                    match action {
                        DispatchAction::Done => {}
                        DispatchAction::SendLoop(_) => {
                            drop(guard);
                            if !dispatcher.finish_send(action) {
                                return;
                            }
                            guard = lock_unpoisoned(&matcher);
                        }
                        DispatchAction::Disconnected => return,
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

trait InputDeviceReader {
    fn next_events(&mut self) -> std::io::Result<Vec<InputEvent>>;
    fn key_state(&self) -> std::io::Result<AttributeSet<Key>>;
}

impl InputDeviceReader for evdev::raw_stream::RawDevice {
    fn next_events(&mut self) -> std::io::Result<Vec<InputEvent>> {
        Ok(self.fetch_events()?.collect())
    }

    fn key_state(&self) -> std::io::Result<AttributeSet<Key>> {
        self.get_key_state()
    }
}

#[allow(clippy::too_many_arguments)]
fn run_device_worker<D: InputDeviceReader>(
    device_id: usize,
    dev_name: &str,
    mut device: D,
    matcher_ref: &Arc<Mutex<HotkeyMatcher>>,
    dispatcher: &Arc<EventDispatcher>,
    released_cv_ref: &Arc<Condvar>,
    hold_cv_ref: &Arc<Condvar>,
    stop_ref: &Arc<AtomicBool>,
) {
    'worker: while !stop_ref.load(Ordering::Relaxed) {
        match device.next_events() {
            Ok(events) => {
                for ev in events {
                    if stop_ref.load(Ordering::Relaxed) {
                        break 'worker;
                    }
                    if ev.event_type() == EventType::SYNCHRONIZATION
                        && ev.code() == Synchronization::SYN_DROPPED.0
                    {
                        log::warn!("evdev SYN_DROPPED on {dev_name}; resyncing key state");
                        match device.key_state() {
                            Ok(key_state) => {
                                let (action, all_released) = {
                                    let mut m = lock_unpoisoned(matcher_ref);
                                    let ctrl_ev = m.resync_device_keys(device_id, &key_state);
                                    let released = !m.has_held_keys();
                                    (dispatcher.enqueue(ctrl_ev), released)
                                };
                                hold_cv_ref.notify_all();
                                if all_released {
                                    released_cv_ref.notify_all();
                                }
                                if !dispatcher.finish_send(action) {
                                    break 'worker;
                                }
                            }
                            Err(err) => {
                                log::warn!("evdev get_key_state failed on {dev_name}: {err}");
                                break 'worker;
                            }
                        }
                    } else if ev.event_type() == EventType::KEY {
                        let key = Key::new(ev.code());
                        let (action, all_released) = {
                            let mut m = lock_unpoisoned(matcher_ref);
                            let ctrl_ev = m.handle_device_key_at(
                                device_id,
                                key,
                                ev.value(),
                                Instant::now(),
                            );
                            let released = !m.has_held_keys();
                            (dispatcher.enqueue(ctrl_ev), released)
                        };
                        if ev.value() != 2 {
                            hold_cv_ref.notify_all();
                        }
                        if ev.value() == 0 && all_released {
                            released_cv_ref.notify_all();
                        }
                        if !dispatcher.finish_send(action) {
                            break 'worker;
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

    let (action, all_released) = {
        let mut m = lock_unpoisoned(matcher_ref);
        let ctrl_ev = m.clear_device(device_id);
        let released = !m.has_held_keys();
        (dispatcher.enqueue(ctrl_ev), released)
    };
    hold_cv_ref.notify_all();
    if all_released {
        released_cv_ref.notify_all();
    }
    let _ = dispatcher.finish_send(action);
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
        let dispatcher = Arc::new(EventDispatcher::new(tx));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::new();

        for (path, device) in evdev::raw_stream::enumerate() {
            if !is_keyboard_device(&device, main_binding.key, lang_binding.key) {
                continue;
            }
            let dev_name = device.name().unwrap_or("unknown").to_string();
            let device_id = workers.len();
            log::info!("Monitoring keyboard device: {} ({})", dev_name, path.display());

            let matcher_ref = Arc::clone(&matcher);
            let released_cv_ref = Arc::clone(&released_cv);
            let hold_cv_ref = Arc::clone(&hold_cv);
            let dispatcher_ref = Arc::clone(&dispatcher);
            let stop_ref = Arc::clone(&stop_flag);

            let handle = thread::Builder::new()
                .name(format!("vibezap-evdev-{device_id}"))
                .spawn(move || {
                    run_device_worker(
                        device_id,
                        &dev_name,
                        device,
                        &matcher_ref,
                        &dispatcher_ref,
                        &released_cv_ref,
                        &hold_cv_ref,
                        &stop_ref,
                    );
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
        let timer_dispatcher = Arc::clone(&dispatcher);
        let timer_stop = Arc::clone(&stop_flag);
        let timer_worker = thread::Builder::new()
            .name("vibezap-hold-timer".into())
            .spawn(move || {
                run_hold_timer_loop_with_dispatcher(
                    timer_matcher,
                    timer_cv,
                    timer_dispatcher,
                    timer_stop,
                );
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

const VIRTUAL_KEYBOARD_NAME: &str = "vibezap-virtual-keyboard";

fn is_keyboard_device(device: &evdev::raw_stream::RawDevice, key1: Key, key2: Key) -> bool {
    is_keyboard_device_attrs(
        device.name(),
        device.input_id().bus_type(),
        device.supported_events(),
        device.supported_keys(),
        key1,
        key2,
    )
}

fn is_keyboard_device_attrs(
    name: Option<&str>,
    bus_type: BusType,
    supported_events: &AttributeSetRef<EventType>,
    supported_keys: Option<&AttributeSetRef<Key>>,
    key1: Key,
    key2: Key,
) -> bool {
    if bus_type == BusType::BUS_VIRTUAL {
        return false;
    }
    if name.is_some_and(|n| n.eq_ignore_ascii_case(VIRTUAL_KEYBOARD_NAME)) {
        return false;
    }
    if !supported_events.contains(EventType::KEY) {
        return false;
    }
    let Some(keys) = supported_keys else {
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
            .name("vibezap-virtual-keyboard")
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
        let uinput = &mut self.uinput;
        emit_chord_with(modifiers, key, Duration::from_millis(12), |k, val| {
            uinput
                .emit(&[InputEvent::new(EventType::KEY, k.code(), val)])
                .map_err(Into::into)
        })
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

fn emit_chord_with<F>(
    modifiers: &[Key],
    key: Key,
    step_delay: Duration,
    mut emit: F,
) -> Result<()>
where
    F: FnMut(Key, i32) -> Result<()>,
{
    let mut pressed_count = 0usize;
    for &m in modifiers {
        if let Err(err) = emit(m, 1) {
            release_modifiers_best_effort(&modifiers[..pressed_count], &mut emit);
            return Err(err);
        }
        pressed_count += 1;
    }

    if !step_delay.is_zero() {
        thread::sleep(step_delay);
    }

    if let Err(err) = emit(key, 1) {
        release_modifiers_best_effort(&modifiers[..pressed_count], &mut emit);
        return Err(err);
    }

    if !step_delay.is_zero() {
        thread::sleep(step_delay);
    }

    if let Err(err) = emit(key, 0) {
        release_modifiers_best_effort(&modifiers[..pressed_count], &mut emit);
        return Err(err);
    }

    if !step_delay.is_zero() {
        thread::sleep(step_delay);
    }

    let mut first_release_err: Option<anyhow::Error> = None;
    for &m in modifiers[..pressed_count].iter().rev() {
        if let Err(err) = emit(m, 0) {
            if first_release_err.is_none() {
                first_release_err = Some(err);
            }
        }
    }
    if let Some(err) = first_release_err {
        return Err(err);
    }
    Ok(())
}

fn release_modifiers_best_effort<F>(modifiers: &[Key], emit: &mut F)
where
    F: FnMut(Key, i32) -> Result<()>,
{
    for &m in modifiers.iter().rev() {
        let _ = emit(m, 0);
    }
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

const WINDOW_CLASS_CMD_TIMEOUT: Duration = Duration::from_millis(500);
const CLIPBOARD_CMD_TIMEOUT: Duration = Duration::from_millis(1000);

fn wait_child_with_timeout(child: &mut Child, timeout: Duration) -> Option<ExitStatus> {
    let deadline = Instant::now() + timeout;
    let mut poll_interval = Duration::from_millis(1);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some(status),
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                thread::sleep(poll_interval.min(deadline - now));
                poll_interval = (poll_interval * 2).min(Duration::from_millis(10));
            }
            Err(_) => return None,
        }
    }
}

fn run_command_stdout_with_timeout(
    program: &str,
    args: &[&str],
    timeout: Duration,
) -> Option<String> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let stdout = child.stdout.take()?;
    let reader = thread::spawn(move || {
        let mut reader = stdout;
        let mut buf = Vec::new();
        let _ = reader.read_to_end(&mut buf);
        buf
    });
    let status = wait_child_with_timeout(&mut child, timeout)?;
    if !status.success() {
        return None;
    }
    let bytes = reader.join().ok()?;
    String::from_utf8(bytes).ok()
}

fn run_command_status_with_timeout(program: &str, args: &[&str], timeout: Duration) -> bool {
    let Ok(mut child) = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    wait_child_with_timeout(&mut child, timeout).is_some_and(|s| s.success())
}

fn detect_active_window_class() -> Option<String> {
    // 1. Try GNOME Shell D-Bus Eval (works when unsafe-mode or eval is enabled)
    if let Some(stdout) = run_command_stdout_with_timeout(
        "gdbus",
        &[
            "call",
            "--session",
            "--dest",
            "org.gnome.Shell",
            "--object-path",
            "/org/gnome/Shell",
            "--method",
            "org.gnome.Shell.Eval",
            "global.display.focus_window ? global.display.focus_window.get_wm_class() : ''",
        ],
        WINDOW_CLASS_CMD_TIMEOUT,
    ) {
        if let Some(parsed) = parse_gnome_eval_string(&stdout) {
            if !parsed.is_empty() {
                return Some(parsed);
            }
        }
    }

    // 2. Try Hyprland IPC if running under Hyprland
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        if let Some(stdout) = run_command_stdout_with_timeout(
            "hyprctl",
            &["activewindow", "-j"],
            WINDOW_CLASS_CMD_TIMEOUT,
        ) {
            if let Some(cls) = parse_json_string_field(&stdout, "class") {
                if !cls.is_empty() {
                    return Some(cls);
                }
            }
        }
    }

    // 3. Try Sway IPC if running under Sway
    if std::env::var_os("SWAYSOCK").is_some() {
        if let Some(stdout) = run_command_stdout_with_timeout(
            "swaymsg",
            &["-t", "get_tree"],
            WINDOW_CLASS_CMD_TIMEOUT,
        ) {
            if let Some(cls) = parse_sway_focused_app_id(&stdout) {
                if !cls.is_empty() {
                    return Some(cls);
                }
            }
        }
    }

    // 4. Try xdotool (works on X11 and XWayland apps)
    if let Some(stdout) = run_command_stdout_with_timeout(
        "xdotool",
        &["getactivewindow", "getwindowclassname"],
        WINDOW_CLASS_CMD_TIMEOUT,
    ) {
        let cls = stdout.trim().to_string();
        if !cls.is_empty() {
            return Some(cls);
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

fn try_pipe_command_with_timeout(
    program: &str,
    args: &[&str],
    input: &str,
    timeout: Duration,
) -> bool {
    let Ok(mut child) = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    let writer = child.stdin.take().map(|mut stdin| {
        let data = input.as_bytes().to_vec();
        thread::spawn(move || {
            let _ = stdin.write_all(&data);
        })
    });
    let Some(status) = wait_child_with_timeout(&mut child, timeout) else {
        return false;
    };
    if let Some(handle) = writer {
        let _ = handle.join();
    }
    status.success()
}

fn try_pipe_command(program: &str, args: &[&str], input: &str) -> bool {
    try_pipe_command_with_timeout(program, args, input, CLIPBOARD_CMD_TIMEOUT)
}

fn try_read_command(program: &str, args: &[&str]) -> Option<String> {
    run_command_stdout_with_timeout(program, args, CLIPBOARD_CMD_TIMEOUT)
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
        && run_command_status_with_timeout("wl-copy", &["--clear"], CLIPBOARD_CMD_TIMEOUT)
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

    let _ = run_command_status_with_timeout("xsel", &["-b", "-c"], CLIPBOARD_CMD_TIMEOUT);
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

    #[test]
    fn hold_to_talk_multi_cycle_and_sticky_main_active_recovery() {
        let main = HotkeyBinding::parse("F9").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let delay = Duration::from_millis(500);
        let mut matcher = HotkeyMatcher::with_hold_delay(main, lang, HotkeyMode::HoldToTalk, delay);
        let mut t = Instant::now();

        for _cycle in 0..4 {
            // Quick tap cancelled before delay
            assert_eq!(matcher.handle_key_at(Key::KEY_F9, 1, t), None);
            assert!(matcher.pending_deadline().is_some());
            assert_eq!(
                matcher.handle_key_at(Key::KEY_F9, 0, t + Duration::from_millis(200)),
                None
            );
            assert!(matcher.pending_deadline().is_none());

            // Full hold past delay
            t += Duration::from_secs(1);
            assert_eq!(matcher.handle_key_at(Key::KEY_F9, 1, t), None);
            assert_eq!(
                matcher.poll_activation(t + delay),
                Some(ControlEvent::HotkeyPressed)
            );
            assert!(matcher.main_active);
            assert_eq!(
                matcher.handle_key_at(Key::KEY_F9, 0, t + delay + Duration::from_millis(100)),
                Some(ControlEvent::HotkeyReleased)
            );
            assert!(!matcher.main_active);
            t += Duration::from_secs(1);
        }

        // Simulate sticky main_active == true in HoldToTalk delay>0:
        // a new key press must clear sticky main_active and re-arm pending_deadline.
        matcher.main_active = true;
        assert_eq!(matcher.handle_key_at(Key::KEY_F9, 1, t), None);
        assert!(!matcher.main_active);
        assert_eq!(matcher.pending_deadline(), Some(t + delay));
        assert_eq!(
            matcher.poll_activation(t + delay),
            Some(ControlEvent::HotkeyPressed)
        );
        assert!(matcher.main_active);
        assert_eq!(
            matcher.handle_key_at(Key::KEY_F9, 0, t + delay + Duration::from_millis(50)),
            Some(ControlEvent::HotkeyReleased)
        );
    }

    #[test]
    fn poll_activation_clears_pending_deadline_when_main_active_true_no_busy_spin() {
        let main = HotkeyBinding::parse("F9").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let mut matcher = HotkeyMatcher::with_hold_delay(
            main,
            lang,
            HotkeyMode::HoldToTalk,
            Duration::from_millis(100),
        );
        let t0 = Instant::now();
        matcher.main_active = true;
        matcher.pending_deadline = Some(t0);

        // Must clear pending_deadline even though main_active == true
        assert_eq!(matcher.poll_activation(t0), None);
        assert!(matcher.pending_deadline().is_none());

        // Verify run_hold_timer_loop also clears pending_deadline without busy-spinning
        let matcher = Arc::new(Mutex::new(matcher));
        {
            let mut m = matcher.lock().unwrap();
            m.main_active = true;
            m.pending_deadline = Some(Instant::now() + Duration::from_millis(10));
        }
        let hold_cv = Arc::new(Condvar::new());
        let stop_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = crossbeam_channel::unbounded();

        let timer = thread::spawn({
            let matcher = Arc::clone(&matcher);
            let hold_cv = Arc::clone(&hold_cv);
            let stop_flag = Arc::clone(&stop_flag);
            move || run_hold_timer_loop(matcher, hold_cv, tx, stop_flag)
        });

        thread::sleep(Duration::from_millis(40));
        {
            let m = matcher.lock().unwrap();
            assert!(m.pending_deadline().is_none());
        }
        assert!(rx.try_recv().is_err());

        {
            let _guard = matcher.lock().unwrap();
            stop_flag.store(true, Ordering::Release);
        }
        hold_cv.notify_all();
        timer.join().unwrap();
    }

    #[test]
    fn esc_clears_pending_deadline_and_main_active() {
        let main = HotkeyBinding::parse("F9").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let delay = Duration::from_millis(500);
        let mut matcher = HotkeyMatcher::with_hold_delay(main, lang, HotkeyMode::HoldToTalk, delay);
        let t0 = Instant::now();

        // Case A: Esc while pending_deadline is armed
        assert_eq!(matcher.handle_key_at(Key::KEY_F9, 1, t0), None);
        assert!(matcher.pending_deadline().is_some());
        assert_eq!(
            matcher.handle_key_at(Key::KEY_ESC, 1, t0 + Duration::from_millis(100)),
            Some(ControlEvent::CancelRecording)
        );
        assert!(matcher.pending_deadline().is_none());
        assert!(!matcher.main_active);
        assert_eq!(matcher.poll_activation(t0 + Duration::from_secs(2)), None);
        assert_eq!(matcher.handle_key_at(Key::KEY_F9, 0, t0 + Duration::from_secs(2)), None);

        // Case B: Esc while main_active == true
        let t1 = t0 + Duration::from_secs(3);
        assert_eq!(matcher.handle_key_at(Key::KEY_F9, 1, t1), None);
        assert_eq!(
            matcher.poll_activation(t1 + delay),
            Some(ControlEvent::HotkeyPressed)
        );
        assert!(matcher.main_active);
        assert_eq!(
            matcher.handle_key_at(Key::KEY_ESC, 1, t1 + delay + Duration::from_millis(50)),
            Some(ControlEvent::CancelRecording)
        );
        assert!(!matcher.main_active);
        assert!(matcher.pending_deadline().is_none());
        // Releasing F9 after CancelRecording emits nothing
        assert_eq!(
            matcher.handle_key_at(Key::KEY_F9, 0, t1 + delay + Duration::from_millis(100)),
            None
        );

        // Ctrl+Esc does NOT trigger CancelRecording or clear main_active
        let t2 = t1 + Duration::from_secs(2);
        assert_eq!(matcher.handle_key_at(Key::KEY_LEFTCTRL, 1, t2), None);
        assert_eq!(matcher.handle_key_at(Key::KEY_ESC, 1, t2), None);
        assert_eq!(matcher.handle_key_at(Key::KEY_ESC, 0, t2), None);
        assert_eq!(matcher.handle_key_at(Key::KEY_LEFTCTRL, 0, t2), None);
    }

    #[test]
    fn set_hotkey_mode_resets_main_active() {
        let main = HotkeyBinding::parse("F9").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let delay = Duration::from_millis(200);
        let mut matcher = HotkeyMatcher::with_hold_delay(main, lang, HotkeyMode::HoldToTalk, delay);
        let t0 = Instant::now();

        // Active in HoldToTalk -> switch to Toggle resets main_active
        assert_eq!(matcher.handle_key_at(Key::KEY_F9, 1, t0), None);
        assert_eq!(
            matcher.poll_activation(t0 + delay),
            Some(ControlEvent::HotkeyPressed)
        );
        assert!(matcher.main_active);
        matcher.set_hotkey_mode(HotkeyMode::Toggle);
        assert!(!matcher.main_active);
        assert!(matcher.pending_deadline().is_none());
        assert_eq!(matcher.handle_key_at(Key::KEY_F9, 0, t0 + delay), None);

        // Active in Toggle -> switch to HoldToTalk resets main_active
        assert_eq!(
            matcher.handle_key_at(Key::KEY_F9, 1, t0 + Duration::from_secs(1)),
            Some(ControlEvent::HotkeyPressed)
        );
        assert!(matcher.main_active);
        matcher.set_hotkey_mode(HotkeyMode::HoldToTalk);
        assert!(!matcher.main_active);
        assert_eq!(
            matcher.handle_key_at(Key::KEY_F9, 0, t0 + Duration::from_secs(1)),
            None
        );

        // Active in HoldToTalk -> set_hotkey_mode(HoldToTalk) also resets main_active
        let t1 = t0 + Duration::from_secs(2);
        assert_eq!(matcher.handle_key_at(Key::KEY_F9, 1, t1), None);
        assert_eq!(
            matcher.poll_activation(t1 + delay),
            Some(ControlEvent::HotkeyPressed)
        );
        matcher.set_hotkey_mode(HotkeyMode::HoldToTalk);
        assert!(!matcher.main_active);
    }

    #[test]
    fn modifier_released_only_stops_when_required_modifier_released() {
        // Case 1: Ctrl+Grave -> releasing extra Shift/Alt must NOT stop main_active
        let main = HotkeyBinding::parse("Ctrl+Grave").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let mut matcher = HotkeyMatcher::new(main, lang);

        assert_eq!(matcher.handle_key(Key::KEY_LEFTCTRL, 1), None);
        assert_eq!(
            matcher.handle_key(Key::KEY_GRAVE, 1),
            Some(ControlEvent::HotkeyPressed)
        );
        // Press & release extra non-required modifiers while Ctrl+Grave is active
        assert_eq!(matcher.handle_key(Key::KEY_LEFTSHIFT, 1), None);
        assert_eq!(matcher.handle_key(Key::KEY_LEFTALT, 1), None);
        assert_eq!(matcher.handle_key(Key::KEY_LEFTSHIFT, 0), None);
        assert!(matcher.main_active);
        assert_eq!(matcher.handle_key(Key::KEY_LEFTALT, 0), None);
        assert!(matcher.main_active);

        // Also pressing RightCtrl and releasing LeftCtrl keeps Ctrl satisfied
        assert_eq!(matcher.handle_key(Key::KEY_RIGHTCTRL, 1), None);
        assert_eq!(matcher.handle_key(Key::KEY_LEFTCTRL, 0), None);
        assert!(matcher.main_active);

        // Releasing the last required Ctrl stops main_active
        assert_eq!(
            matcher.handle_key(Key::KEY_RIGHTCTRL, 0),
            Some(ControlEvent::HotkeyReleased)
        );
        assert!(!matcher.main_active);
        assert_eq!(matcher.handle_key(Key::KEY_GRAVE, 0), None);

        // Case 2: F9 (no required modifiers) -> pressing & releasing any modifier does not stop F9
        let mut f9_matcher = HotkeyMatcher::new(HotkeyBinding::parse("F9").unwrap(), lang);
        assert_eq!(
            f9_matcher.handle_key(Key::KEY_F9, 1),
            Some(ControlEvent::HotkeyPressed)
        );
        assert_eq!(f9_matcher.handle_key(Key::KEY_LEFTCTRL, 1), None);
        assert_eq!(f9_matcher.handle_key(Key::KEY_LEFTALT, 1), None);
        assert_eq!(f9_matcher.handle_key(Key::KEY_LEFTCTRL, 0), None);
        assert!(f9_matcher.main_active);
        assert_eq!(f9_matcher.handle_key(Key::KEY_LEFTALT, 0), None);
        assert!(f9_matcher.main_active);
        assert_eq!(
            f9_matcher.handle_key(Key::KEY_F9, 0),
            Some(ControlEvent::HotkeyReleased)
        );
    }

    #[test]
    fn toggle_mode_multi_cycle_with_modifiers_and_esc() {
        let main = HotkeyBinding::parse("Ctrl+Grave").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let mut matcher = HotkeyMatcher::with_hold_delay(
            main,
            lang,
            HotkeyMode::Toggle,
            Duration::from_millis(2000),
        );
        let t0 = Instant::now();

        for i in 0..3 {
            let t = t0 + Duration::from_secs(i);
            assert_eq!(matcher.handle_key_at(Key::KEY_LEFTCTRL, 1, t), None);
            assert_eq!(
                matcher.handle_key_at(Key::KEY_GRAVE, 1, t),
                Some(ControlEvent::HotkeyPressed)
            );
            assert_eq!(
                matcher.handle_key_at(Key::KEY_GRAVE, 0, t),
                Some(ControlEvent::HotkeyReleased)
            );
            assert_eq!(matcher.handle_key_at(Key::KEY_LEFTCTRL, 0, t), None);
        }
        assert_eq!(matcher.handle_key_at(Key::KEY_ESC, 1, t0), Some(ControlEvent::CancelRecording));
        assert!(!matcher.has_held_keys());
    }

    #[test]
    fn is_keyboard_device_excludes_virtual_keyboard_and_bus_virtual() {
        let mut events = AttributeSet::<EventType>::new();
        events.insert(EventType::KEY);

        let mut keys = AttributeSet::<Key>::new();
        keys.insert(Key::KEY_ENTER);
        keys.insert(Key::KEY_LEFTCTRL);
        keys.insert(Key::KEY_GRAVE);
        keys.insert(Key::KEY_L);

        assert!(is_keyboard_device_attrs(
            Some("AT Translated Set 2 keyboard"),
            BusType::BUS_I8042,
            &events,
            Some(&keys),
            Key::KEY_GRAVE,
            Key::KEY_L,
        ));
        assert!(!is_keyboard_device_attrs(
            Some("vibezap-virtual-keyboard"),
            BusType::BUS_USB,
            &events,
            Some(&keys),
            Key::KEY_GRAVE,
            Key::KEY_L,
        ));
        assert!(!is_keyboard_device_attrs(
            Some("VibeZap-Virtual-Keyboard"),
            BusType::BUS_USB,
            &events,
            Some(&keys),
            Key::KEY_GRAVE,
            Key::KEY_L,
        ));
        assert!(!is_keyboard_device_attrs(
            Some("Some Virtual Input"),
            BusType::BUS_VIRTUAL,
            &events,
            Some(&keys),
            Key::KEY_GRAVE,
            Key::KEY_L,
        ));

        let mut mouse_keys = AttributeSet::<Key>::new();
        mouse_keys.insert(Key::BTN_LEFT);
        assert!(!is_keyboard_device_attrs(
            Some("USB Optical Mouse"),
            BusType::BUS_USB,
            &events,
            Some(&mouse_keys),
            Key::KEY_GRAVE,
            Key::KEY_L,
        ));
    }

    #[test]
    fn emit_chord_releases_modifiers_on_error_and_emits_in_order() {
        let mods = [Key::KEY_LEFTCTRL, Key::KEY_LEFTSHIFT];
        let trigger = Key::KEY_V;

        // Success path
        let mut log = Vec::new();
        emit_chord_with(&mods, trigger, Duration::ZERO, |k, v| {
            log.push((k, v));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            log,
            vec![
                (Key::KEY_LEFTCTRL, 1),
                (Key::KEY_LEFTSHIFT, 1),
                (Key::KEY_V, 1),
                (Key::KEY_V, 0),
                (Key::KEY_LEFTSHIFT, 0),
                (Key::KEY_LEFTCTRL, 0),
            ]
        );

        // Failure at every step 0..=5 must attempt release of all already-pressed modifiers
        for fail_step in 0..6 {
            let mut step = 0usize;
            let mut events = Vec::new();
            let mut active_mods = Vec::new();
            let res = emit_chord_with(&mods, trigger, Duration::ZERO, |k, v| {
                events.push((k, v));
                let current = step;
                step += 1;
                if current == fail_step {
                    return Err(anyhow!("injected uinput failure at step {current}"));
                }
                if k != trigger {
                    if v == 1 {
                        active_mods.push(k);
                    } else if let Some(pos) = active_mods.iter().rposition(|&m| m == k) {
                        active_mods.remove(pos);
                    }
                }
                Ok(())
            });
            assert!(res.is_err(), "expected error at fail_step={fail_step}");
            match fail_step {
                4 => {
                    // Step 4 is LEFTSHIFT release failing: release of LEFTSHIFT was attempted,
                    // AND cleanup continued to release LEFTCTRL as well.
                    assert!(events.contains(&(Key::KEY_LEFTSHIFT, 0)));
                    assert!(events.contains(&(Key::KEY_LEFTCTRL, 0)));
                    assert_eq!(active_mods, vec![Key::KEY_LEFTSHIFT]);
                }
                5 => {
                    // Step 5 is LEFTCTRL release failing: release of LEFTCTRL was attempted.
                    assert!(events.contains(&(Key::KEY_LEFTCTRL, 0)));
                    assert_eq!(active_mods, vec![Key::KEY_LEFTCTRL]);
                }
                _ => {
                    assert!(
                        active_mods.is_empty(),
                        "modifiers remained pressed at fail_step={fail_step}: {active_mods:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn subprocess_helpers_enforce_timeouts_and_capture_output() {
        assert_eq!(
            run_command_stdout_with_timeout(
                "sh",
                &["-c", "printf 'Alacritty'"],
                Duration::from_millis(500),
            )
            .as_deref(),
            Some("Alacritty")
        );
        assert!(run_command_status_with_timeout(
            "sh",
            &["-c", "true"],
            Duration::from_millis(500),
        ));
        assert!(try_pipe_command_with_timeout(
            "sh",
            &["-c", "cat >/dev/null"],
            "hello clipboard",
            Duration::from_millis(500),
        ));

        let start = Instant::now();
        assert_eq!(
            run_command_stdout_with_timeout("sh", &["-c", "sleep 5"], Duration::from_millis(40)),
            None
        );
        assert!(start.elapsed() < Duration::from_millis(400));

        let start = Instant::now();
        assert!(!run_command_status_with_timeout(
            "sh",
            &["-c", "sleep 5"],
            Duration::from_millis(40),
        ));
        assert!(start.elapsed() < Duration::from_millis(400));

        let start = Instant::now();
        assert!(!try_pipe_command_with_timeout(
            "sh",
            &["-c", "sleep 5"],
            "payload",
            Duration::from_millis(40),
        ));
        assert!(start.elapsed() < Duration::from_millis(400));
    }

    enum MockStep {
        Events(Vec<InputEvent>),
        Err(std::io::ErrorKind, &'static str),
        WaitSignal(Arc<(Mutex<bool>, Condvar)>),
    }

    struct MockDeviceSync {
        steps: VecDeque<MockStep>,
        key_states: Mutex<VecDeque<std::io::Result<AttributeSet<Key>>>>,
    }

    impl InputDeviceReader for MockDeviceSync {
        fn next_events(&mut self) -> std::io::Result<Vec<InputEvent>> {
            match self.steps.pop_front() {
                Some(MockStep::Events(evs)) => Ok(evs),
                Some(MockStep::Err(kind, msg)) => Err(std::io::Error::new(kind, msg)),
                Some(MockStep::WaitSignal(sig)) => {
                    let (lock, cv) = &*sig;
                    let mut done = lock.lock().unwrap();
                    while !*done {
                        done = cv.wait(done).unwrap();
                    }
                    Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "done"))
                }
                None => Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "eof")),
            }
        }

        fn key_state(&self) -> std::io::Result<AttributeSet<Key>> {
            self.key_states
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| Ok(AttributeSet::new()))
        }
    }

    #[test]
    fn multi_device_held_keys_syn_dropped_and_worker_disconnect_cleanup() {
        let main = HotkeyBinding::parse("Ctrl+Grave").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let t0 = Instant::now();

        // Pure multi-device tracking:
        // Device 0 holds LeftCtrl, Device 1 presses Grave -> HotkeyPressed
        let mut matcher = HotkeyMatcher::new(main, lang);
        assert_eq!(matcher.handle_device_key_at(0, Key::KEY_LEFTCTRL, 1, t0), None);
        assert_eq!(
            matcher.handle_device_key_at(1, Key::KEY_GRAVE, 1, t0),
            Some(ControlEvent::HotkeyPressed)
        );
        // Device 1 also presses LeftCtrl, then releases LeftCtrl -> Device 0 still holds it
        assert_eq!(matcher.handle_device_key_at(1, Key::KEY_LEFTCTRL, 1, t0), None);
        assert_eq!(matcher.handle_device_key_at(1, Key::KEY_LEFTCTRL, 0, t0), None);
        assert!(matcher.main_active);
        // Device 0 disconnects -> LeftCtrl released -> HotkeyReleased, Grave still held on Device 1
        assert_eq!(matcher.clear_device(0), Some(ControlEvent::HotkeyReleased));
        assert!(matcher.has_held_keys());
        assert_eq!(matcher.clear_device(1), None);
        assert!(!matcher.has_held_keys());

        // Worker loop: SYN_DROPPED resync via get_key_state() + disconnect cleanup
        let matcher = Arc::new(Mutex::new(HotkeyMatcher::new(main, lang)));
        let released_cv = Arc::new(Condvar::new());
        let hold_cv = Arc::new(Condvar::new());
        let stop_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = crossbeam_channel::unbounded();
        let dispatcher = Arc::new(EventDispatcher::new(tx));
        let waiter = HotkeyReleaseWaiter {
            matcher: Arc::clone(&matcher),
            released_cv: Arc::clone(&released_cv),
            hold_cv: Arc::clone(&hold_cv),
        };

        let mut after_drop_1 = AttributeSet::<Key>::new();
        after_drop_1.insert(Key::KEY_LEFTCTRL);
        let dev0_sig = Arc::new((Mutex::new(false), Condvar::new()));

        let dev0 = MockDeviceSync {
            steps: VecDeque::from(vec![
                MockStep::Events(vec![
                    InputEvent::new(EventType::KEY, Key::KEY_LEFTCTRL.code(), 1),
                    InputEvent::new(EventType::KEY, Key::KEY_GRAVE.code(), 1),
                ]),
                // First SYN_DROPPED: Grave was released, LeftCtrl still held
                MockStep::Events(vec![InputEvent::new(
                    EventType::SYNCHRONIZATION,
                    Synchronization::SYN_DROPPED.0,
                    0,
                )]),
                MockStep::WaitSignal(Arc::clone(&dev0_sig)),
            ]),
            key_states: Mutex::new(VecDeque::from(vec![Ok(after_drop_1)])),
        };

        let worker = thread::spawn({
            let matcher = Arc::clone(&matcher);
            let dispatcher = Arc::clone(&dispatcher);
            let released_cv = Arc::clone(&released_cv);
            let hold_cv = Arc::clone(&hold_cv);
            let stop_flag = Arc::clone(&stop_flag);
            move || {
                run_device_worker(
                    0,
                    "mock-kbd-0",
                    dev0,
                    &matcher,
                    &dispatcher,
                    &released_cv,
                    &hold_cv,
                    &stop_flag,
                )
            }
        });

        assert_eq!(
            rx.recv_timeout(Duration::from_millis(500)).unwrap(),
            ControlEvent::HotkeyPressed
        );
        assert_eq!(
            rx.recv_timeout(Duration::from_millis(500)).unwrap(),
            ControlEvent::HotkeyReleased
        );

        // LeftCtrl is still held, so waiter times out until dev0 disconnects
        let timed_out = waiter.wait_until_released(Duration::from_millis(25));
        assert!(!timed_out.all_released);
        assert!(timed_out.remaining.ctrl);

        // Trigger dev0 disconnect (Err) -> cleanup releases LeftCtrl and wakes waiter
        let releaser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            let (lock, cv) = &*dev0_sig;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        });

        let woke = waiter.wait_until_released(Duration::from_millis(500));
        releaser.join().unwrap();
        worker.join().unwrap();
        assert!(woke.all_released);
        assert_eq!(woke.remaining, HeldKeyState::default());

        // Worker disconnect while main_active == true must emit HotkeyReleased
        let matcher2 = Arc::new(Mutex::new(HotkeyMatcher::new(main, lang)));
        let (tx2, rx2) = crossbeam_channel::unbounded();
        let dispatcher2 = Arc::new(EventDispatcher::new(tx2));
        let dev_err = MockDeviceSync {
            steps: VecDeque::from(vec![
                MockStep::Events(vec![
                    InputEvent::new(EventType::KEY, Key::KEY_LEFTCTRL.code(), 1),
                    InputEvent::new(EventType::KEY, Key::KEY_GRAVE.code(), 1),
                ]),
                MockStep::Err(std::io::ErrorKind::BrokenPipe, "unplugged"),
            ]),
            key_states: Mutex::new(VecDeque::new()),
        };
        run_device_worker(
            0,
            "mock-unplug",
            dev_err,
            &matcher2,
            &dispatcher2,
            &released_cv,
            &hold_cv,
            &stop_flag,
        );
        assert_eq!(rx2.try_recv().unwrap(), ControlEvent::HotkeyPressed);
        assert_eq!(rx2.try_recv().unwrap(), ControlEvent::HotkeyReleased);
        assert!(!matcher2.lock().unwrap().has_held_keys());
    }

    #[test]
    fn bounded_channel_preserves_causal_ordering_under_contention() {
        // 1. Deterministic bounded(1) handoff test:
        // Channel is pre-filled with Quit so Thread A's HotkeyPressed returns SendLoop.
        // Thread B enqueues HotkeyReleased while Thread A hasn't completed tx.send yet.
        // Consumer must receive [Quit, HotkeyPressed, HotkeyReleased], never inverted.
        let (tx, rx) = crossbeam_channel::bounded::<ControlEvent>(1);
        tx.send(ControlEvent::Quit).unwrap();
        let dispatcher = Arc::new(EventDispatcher::new(tx));

        let main = HotkeyBinding::parse("F9").unwrap();
        let lang = HotkeyBinding::parse("Ctrl+Alt+L").unwrap();
        let matcher = Arc::new(Mutex::new(HotkeyMatcher::new(main, lang)));

        let action_a = {
            let mut m = matcher.lock().unwrap();
            let ev = m.handle_device_key_at(0, Key::KEY_F9, 1, Instant::now());
            dispatcher.enqueue(ev)
        };
        assert!(matches!(action_a, DispatchAction::SendLoop(ControlEvent::HotkeyPressed)));

        let thread_a = thread::spawn({
            let dispatcher = Arc::clone(&dispatcher);
            move || {
                thread::sleep(Duration::from_millis(20));
                assert!(dispatcher.finish_send(action_a));
            }
        });

        // Thread B runs BEFORE Thread A completes tx.send, and after a slot opens when rx pops Quit
        assert_eq!(rx.recv_timeout(Duration::from_millis(200)).unwrap(), ControlEvent::Quit);
        let action_b = {
            let mut m = matcher.lock().unwrap();
            let ev = m.handle_device_key_at(0, Key::KEY_F9, 0, Instant::now());
            dispatcher.enqueue(ev)
        };
        assert!(dispatcher.finish_send(action_b));

        let first = rx.recv_timeout(Duration::from_millis(200)).unwrap();
        let second = rx.recv_timeout(Duration::from_millis(200)).unwrap();
        thread_a.join().unwrap();
        assert_eq!(
            (first, second),
            (ControlEvent::HotkeyPressed, ControlEvent::HotkeyReleased)
        );

        // 2. Concurrent multi-producer stress test on bounded(1) channel
        let (tx, rx) = crossbeam_channel::bounded::<ControlEvent>(1);
        let dispatcher = Arc::new(EventDispatcher::new(tx));
        let matcher = Arc::new(Mutex::new(HotkeyMatcher::with_hold_delay(
            main,
            lang,
            HotkeyMode::HoldToTalk,
            Duration::from_millis(2),
        )));
        let hold_cv = Arc::new(Condvar::new());
        let stop_flag = Arc::new(AtomicBool::new(false));

        let timer = thread::spawn({
            let matcher = Arc::clone(&matcher);
            let hold_cv = Arc::clone(&hold_cv);
            let dispatcher = Arc::clone(&dispatcher);
            let stop_flag = Arc::clone(&stop_flag);
            move || run_hold_timer_loop_with_dispatcher(matcher, hold_cv, dispatcher, stop_flag)
        });

        let producer = thread::spawn({
            let matcher = Arc::clone(&matcher);
            let hold_cv = Arc::clone(&hold_cv);
            let dispatcher = Arc::clone(&dispatcher);
            move || {
                for _ in 0..40 {
                    let act = {
                        let mut m = matcher.lock().unwrap();
                        let ev = m.handle_device_key_at(0, Key::KEY_F9, 1, Instant::now());
                        dispatcher.enqueue(ev)
                    };
                    hold_cv.notify_all();
                    assert!(dispatcher.finish_send(act));

                    thread::sleep(Duration::from_millis(4));

                    let act = {
                        let mut m = matcher.lock().unwrap();
                        let ev = m.handle_device_key_at(0, Key::KEY_F9, 0, Instant::now());
                        dispatcher.enqueue(ev)
                    };
                    hold_cv.notify_all();
                    assert!(dispatcher.finish_send(act));
                }
            }
        });

        let consumer = thread::spawn(move || {
            let mut collected = Vec::new();
            while let Ok(ev) = rx.recv() {
                collected.push(ev);
                thread::sleep(Duration::from_millis(1));
            }
            collected
        });

        producer.join().unwrap();
        {
            let _g = matcher.lock().unwrap();
            stop_flag.store(true, Ordering::Release);
        }
        hold_cv.notify_all();
        timer.join().unwrap();
        drop(dispatcher);

        let received = consumer.join().unwrap();
        assert!(!received.is_empty());
        // Every HotkeyPressed must be matched immediately by HotkeyReleased in strict alternating order
        assert_eq!(received.len() % 2, 0, "unpaired events: {received:?}");
        for pair in received.chunks_exact(2) {
            assert_eq!(
                pair,
                &[ControlEvent::HotkeyPressed, ControlEvent::HotkeyReleased]
            );
        }
    }

    #[test]
    fn concurrent_multi_device_modifier_waiter_unblocks_only_when_all_devices_release() {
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

        {
            let mut m = matcher.lock().unwrap();
            assert_eq!(m.handle_device_key_at(0, Key::KEY_LEFTCTRL, 1, Instant::now()), None);
            assert_eq!(m.handle_device_key_at(1, Key::KEY_LEFTCTRL, 1, Instant::now()), None);
            assert_eq!(
                m.handle_device_key_at(0, Key::KEY_GRAVE, 1, Instant::now()),
                Some(ControlEvent::HotkeyPressed)
            );
            assert_eq!(
                m.handle_device_key_at(0, Key::KEY_GRAVE, 0, Instant::now()),
                Some(ControlEvent::HotkeyReleased)
            );
        }

        // Device 0 releases Ctrl, but Device 1 still holds Ctrl -> waiter must keep waiting
        {
            let mut m = matcher.lock().unwrap();
            assert_eq!(m.handle_device_key_at(0, Key::KEY_LEFTCTRL, 0, Instant::now()), None);
            assert!(m.has_held_keys());
        }
        let timed_out = waiter.wait_until_released(Duration::from_millis(25));
        assert!(!timed_out.all_released);
        assert!(timed_out.remaining.ctrl);

        // Device 1 releases Ctrl -> waiter wakes up
        let t = thread::spawn({
            let matcher = Arc::clone(&matcher);
            let released_cv = Arc::clone(&released_cv);
            move || {
                thread::sleep(Duration::from_millis(20));
                let mut m = matcher.lock().unwrap();
                m.handle_device_key_at(1, Key::KEY_LEFTCTRL, 0, Instant::now());
                if !m.has_held_keys() {
                    released_cv.notify_all();
                }
            }
        });
        let woke = waiter.wait_until_released(Duration::from_millis(500));
        t.join().unwrap();
        assert!(woke.all_released);
    }
}
