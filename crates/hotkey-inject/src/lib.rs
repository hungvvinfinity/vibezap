use anyhow::{anyhow, Context, Result};
use core_types::ControlEvent;
use crossbeam_channel::Sender;
use evdev::uinput::{VirtualDevice, VirtualDeviceBuilder};
use evdev::{AttributeSet, EventType, InputEvent, Key};
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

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

/// Pure state machine mapping `evdev` key events to `ControlEvent`s.
#[derive(Debug)]
pub struct HotkeyMatcher {
    main_hotkey: HotkeyBinding,
    lang_hotkey: HotkeyBinding,
    modifiers: ModifierState,
    main_active: bool,
}

impl HotkeyMatcher {
    pub fn new(main_hotkey: HotkeyBinding, lang_hotkey: HotkeyBinding) -> Self {
        Self {
            main_hotkey,
            lang_hotkey,
            modifiers: ModifierState::default(),
            main_active: false,
        }
    }

    /// Process a single key event (`value`: 1 = press, 0 = release, 2 = repeat).
    pub fn handle_key(&mut self, key: Key, value: i32) -> Option<ControlEvent> {
        // Ignore autorepeat events
        if value == 2 {
            return None;
        }
        let pressed = value == 1;
        let is_modifier = self.modifiers.update(key, pressed);

        // Release main hotkey if trigger key or any required modifier is released
        if self.main_active && !pressed {
            let trigger_released = key == self.main_hotkey.key;
            let modifier_released = is_modifier && !self.modifiers.matches(&self.main_hotkey);
            if trigger_released || modifier_released {
                self.main_active = false;
                return Some(ControlEvent::HotkeyReleased);
            }
        }

        if pressed {
            if key == self.main_hotkey.key && self.modifiers.matches(&self.main_hotkey) {
                self.main_active = true;
                return Some(ControlEvent::HotkeyPressed);
            } else if key == self.lang_hotkey.key && self.modifiers.matches(&self.lang_hotkey) {
                return Some(ControlEvent::ToggleLanguage);
            } else if key == Key::KEY_ESC && !self.modifiers.ctrl() && !self.modifiers.alt() {
                return Some(ControlEvent::CancelRecording);
            }
        }

        None
    }
}

/// Monitors `/dev/input/event*` keyboard devices for global hotkeys via `evdev`.
pub struct HotkeyListener {
    stop_flag: Arc<AtomicBool>,
    workers: Vec<JoinHandle<()>>,
}

impl HotkeyListener {
    /// Start monitoring all accessible keyboard devices in `/dev/input/event*`.
    pub fn start(tx: Sender<ControlEvent>, main_hotkey: &str, lang_hotkey: &str) -> Result<Self> {
        let main_binding = HotkeyBinding::parse(main_hotkey)
            .with_context(|| format!("invalid main hotkey '{main_hotkey}'"))?;
        let lang_binding = HotkeyBinding::parse(lang_hotkey)
            .with_context(|| format!("invalid language hotkey '{lang_hotkey}'"))?;

        let matcher = Arc::new(Mutex::new(HotkeyMatcher::new(main_binding, lang_binding)));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::new();

        for (path, mut device) in evdev::enumerate() {
            if !is_keyboard_device(&device, main_binding.key, lang_binding.key) {
                continue;
            }
            let dev_name = device.name().unwrap_or("unknown").to_string();
            log::info!("Monitoring keyboard device: {} ({})", dev_name, path.display());

            let matcher_ref = Arc::clone(&matcher);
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
                                        let event = if let Ok(mut m) = matcher_ref.lock() {
                                            m.handle_key(key, ev.value())
                                        } else {
                                            None
                                        };
                                        if let Some(ctrl_ev) = event {
                                            if tx_ref.send(ctrl_ev).is_err() {
                                                return;
                                            }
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

        Ok(Self { stop_flag, workers })
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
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

/// Injects transcribed text into the active window using clipboard (`wl-copy` / `xclip` / `xsel` / `arboard`)
/// + `evdev::uinput::VirtualDevice` (`Ctrl+Shift+V` for terminals, `Ctrl+V` for other GUI apps,
/// or `Shift+Insert` with both CLIPBOARD and PRIMARY on Wayland when the active window is unknown),
/// then restores the previous clipboard contents.
pub struct TextInjector {
    uinput: VirtualDevice,
    clipboard: Option<arboard::Clipboard>,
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
        Ok(Self { uinput, clipboard })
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

        match shortcut {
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
}
