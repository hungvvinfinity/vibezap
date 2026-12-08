#!/usr/bin/env bash
set -euo pipefail

# Automated E2E self-test v2 for VibeZap on lap-msi via hc.
# Usage:
#   scripts/test-lap-msi.sh [--skip-build]

SKIP_BUILD=false
for arg in "$@"; do
  case "$arg" in
    --skip-build)
      SKIP_BUILD=true
      ;;
    -h|--help)
      echo "Usage: $0 [--skip-build]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOCAL_BIN="$REPO_ROOT/target/release/vibezap"
REMOTE_HOST="lap-msi"
REMOTE_BIN="/home/ubuntu/Downloads/vibezap-linux-x86_64"
REMOTE_WAV="/tmp/vibezap_test_en.wav"
REMOTE_WAV_URL="https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-small-en-2023-06-26/resolve/main/test_wavs/0.wav"

REMOTE_ENV="DISPLAY=:0 WAYLAND_DISPLAY=wayland-0 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus XDG_RUNTIME_DIR=/run/user/1000"
REMOTE_XDG_BASE="/tmp/vox_e2e_xdg"
REMOTE_UINPUT_PY="/tmp/vox_uinput_helper.py"
REMOTE_UINPUT_FIFO="/tmp/vox_uinput_fifo"
REMOTE_UINPUT_PID="/tmp/vox_uinput.pid"
REMOTE_VOX_PID="/tmp/vox_e2e.pid"
REMOTE_DBUS_PID="/tmp/vox_e2e_dbus.pid"
REMOTE_PW_PID="/tmp/vox_e2e_pw.pid"
REMOTE_PW_LOG="/tmp/vox_e2e_pw.log"

TERM_OUT="/tmp/vox_e2e_term.txt"
EDITOR_OUT="/tmp/vox_e2e_editor.txt"
PW_EDITOR_OUT="/tmp/vox_e2e_pw_editor.txt"
VSCODE_OUT="/tmp/vox_e2e_vscode.txt"
VSCODE_DATA_DIR="/tmp/vox_e2e_vscode_data"

PASS_COUNT=0
FAIL_COUNT=0
SUMMARY_LINES=()
BG_HC_IDS=()
VSCODE_OPEN=false
CURRENT_LOG=""
CURRENT_DBUS_LOG=""
ORIG_PW_SOURCE=""

remote_bg() {
  local id
  id="$(hc run --bg --on "$REMOTE_HOST" --no-notify --rm "$1" | awk '{print $1}')"
  if [[ -n "$id" ]]; then
    BG_HC_IDS+=("$id")
  fi
}

record_pass() {
  local name="$1"
  local detail="${2:-}"
  PASS_COUNT=$((PASS_COUNT + 1))
  if [[ -n "$detail" ]]; then
    SUMMARY_LINES+=("PASS: $name ($detail)")
    echo "[PASS] $name - $detail"
  else
    SUMMARY_LINES+=("PASS: $name")
    echo "[PASS] $name"
  fi
}

record_fail() {
  local name="$1"
  local detail="${2:-}"
  FAIL_COUNT=$((FAIL_COUNT + 1))
  if [[ -n "$detail" ]]; then
    SUMMARY_LINES+=("FAIL: $name ($detail)")
    echo "[FAIL] $name - $detail" >&2
  else
    SUMMARY_LINES+=("FAIL: $name")
    echo "[FAIL] $name" >&2
  fi
}

remote_exec() {
  hc exec --on "$REMOTE_HOST" "$1"
}

cleanup_remote() {
  if [[ -n "${CHUNK_DIR:-}" && -d "${CHUNK_DIR:-}" ]]; then
    rm -rf "$CHUNK_DIR"
  fi
  echo "[cleanup] Stopping test processes and removing temp files on $REMOTE_HOST..."
  if [[ "$VSCODE_OPEN" == "true" ]]; then
    remote_exec "
      if [ -p '$REMOTE_UINPUT_FIFO' ] && [ -f '$REMOTE_UINPUT_PID' ] && kill -0 \"\$(cat '$REMOTE_UINPUT_PID')\" 2>/dev/null; then
        printf 'ctrl_w\n' > '$REMOTE_UINPUT_FIFO'
        sleep 0.5
      fi
    " >/dev/null 2>&1 || true
    VSCODE_OPEN=false
  fi
  for id in "${BG_HC_IDS[@]}"; do
    hc kill "$id" >/dev/null 2>&1 || true
  done
  remote_exec "
    if [ -n '$ORIG_PW_SOURCE' ]; then
      env $REMOTE_ENV wpctl set-default '$ORIG_PW_SOURCE' >/dev/null 2>&1 || true
    fi
    if [ -f '$REMOTE_VOX_PID' ]; then
      kill -INT \"\$(cat '$REMOTE_VOX_PID')\" 2>/dev/null || true
      sleep 0.3
      kill \"\$(cat '$REMOTE_VOX_PID')\" 2>/dev/null || true
    fi
    pkill -f '${REMOTE_BIN/vibezap/[v]oxtype}' 2>/dev/null || true
    if [ -f '$REMOTE_DBUS_PID' ]; then
      kill \"\$(cat '$REMOTE_DBUS_PID')\" 2>/dev/null || true
    fi
    if [ -f '$REMOTE_PW_PID' ]; then
      kill \"\$(cat '$REMOTE_PW_PID')\" 2>/dev/null || true
    fi
    pkill -f '[p]w-loopback.*vibezap-e2e' 2>/dev/null || true
    if [ -f '$REMOTE_UINPUT_PID' ]; then
      kill \"\$(cat '$REMOTE_UINPUT_PID')\" 2>/dev/null || true
    fi
    pkill -f '[v]ox_e2e_term.txt' 2>/dev/null || true
    pkill -f '[g]nome-text-editor.*vox_e2e_.*editor.txt' 2>/dev/null || true
    pkill -f '[v]ox_e2e_vscode.txt' 2>/dev/null || true
    pkill -f '[v]ox_e2e_vscode_data' 2>/dev/null || true
    rm -rf '$VSCODE_DATA_DIR' '$REMOTE_XDG_BASE'
    rm -f '$REMOTE_VOX_PID' '$REMOTE_DBUS_PID' '$REMOTE_PW_PID' '$REMOTE_PW_LOG' \
          '$REMOTE_UINPUT_PID' '$REMOTE_UINPUT_FIFO' '$REMOTE_UINPUT_PY' \
          '$TERM_OUT' '$EDITOR_OUT' '$PW_EDITOR_OUT' '$VSCODE_OUT' \
          /tmp/vox_e2e_uinput.log /tmp/vox_e2e_daemon_*.log /tmp/vox_e2e_dbus_*.log \
          /tmp/vox_e2e_ptyxis.log /tmp/vox_e2e_editor.log /tmp/vox_e2e_pw_editor.log /tmp/vox_e2e_vscode.log
  " >/dev/null 2>&1 || true
}

trap cleanup_remote EXIT

# ---------------------------------------------------------------------------
# Remote helper functions
# ---------------------------------------------------------------------------
send_key() {
  local cmd="$1"
  remote_exec "printf '%s\n' '$cmd' > '$REMOTE_UINPUT_FIFO'"
}

get_transcript_count() {
  local log_file="${1:-$CURRENT_LOG}"
  hc exec --on "$REMOTE_HOST" -i "python3 - '$log_file'" <<'PYEOF'
import re, sys
path = sys.argv[1]
try:
    with open(path, "r", errors="replace") as f:
        text = f.read()
except FileNotFoundError:
    print(0)
    sys.exit(0)
text = re.sub(r"\x1b\[[0-9;]*m", "", text)
matches = re.findall(r'Transcribed \([^)]+\): ("(?:\\.|[^"\\])*")', text)
print(len(matches))
PYEOF
}

get_transcript_at() {
  local index="$1"
  local log_file="${2:-$CURRENT_LOG}"
  hc exec --on "$REMOTE_HOST" -i "python3 - '$log_file' '$index'" <<'PYEOF'
import ast, re, sys
path, idx = sys.argv[1], int(sys.argv[2])
try:
    with open(path, "r", errors="replace") as f:
        text = f.read()
except FileNotFoundError:
    print("")
    sys.exit(0)
text = re.sub(r"\x1b\[[0-9;]*m", "", text)
matches = re.findall(r'Transcribed \([^)]+\): ("(?:\\.|[^"\\])*")', text)
if 0 <= idx < len(matches):
    raw = matches[idx]
    try:
        print(ast.literal_eval(raw))
    except Exception:
        print(raw.strip('"'))
else:
    print("")
PYEOF
}

wait_for_transcript_count() {
  local expected="$1"
  local timeout_s="${2:-15}"
  local log_file="${3:-$CURRENT_LOG}"
  local deadline=$((SECONDS + timeout_s))
  local count=0
  while (( SECONDS < deadline )); do
    count="$(get_transcript_count "$log_file")"
    if [[ "$count" -ge "$expected" ]]; then
      echo "$count"
      return 0
    fi
    sleep 0.25
  done
  echo "$count"
  return 1
}

write_profile_config() {
  local profile="$1"
  local hotkey="$2"
  local mode="$3"
  local hold_delay_ms="$4"
  local lang="${5:-en}"
  local xdg_dir="$REMOTE_XDG_BASE/$profile"
  remote_exec "
    mkdir -p '$xdg_dir/vibezap'
    cat > '$xdg_dir/vibezap/config.toml' <<'TOML'
language = \"$lang\"
hotkey_mode = \"$mode\"
hotkey = \"$hotkey\"
lang_hotkey = \"Ctrl+Alt+L\"
hold_activation_delay_ms = $hold_delay_ms
audio_cue = false
auto_check_updates = false
TOML
  "
}

stop_daemon_process() {
  remote_exec "
    if [ -f '$REMOTE_VOX_PID' ]; then
      pid=\"\$(cat '$REMOTE_VOX_PID')\"
      kill -INT \"\$pid\" 2>/dev/null || true
      for _ in \$(seq 1 25); do
        kill -0 \"\$pid\" 2>/dev/null || break
        sleep 0.2
      done
      kill \"\$pid\" 2>/dev/null || true
    fi
    pkill -f '${REMOTE_BIN/vibezap/[v]oxtype}' 2>/dev/null || true
    pkill -x vibezap 2>/dev/null || true
    if [ -f '$REMOTE_DBUS_PID' ]; then
      kill \"\$(cat '$REMOTE_DBUS_PID')\" 2>/dev/null || true
    fi
    rm -f '$REMOTE_VOX_PID' '$REMOTE_DBUS_PID'
  " >/dev/null 2>&1 || true
}

start_daemon_profile() {
  local profile="$1"
  local use_test_wav="${2:-true}"
  local xdg_dir="$REMOTE_XDG_BASE/$profile"
  CURRENT_LOG="/tmp/vox_e2e_daemon_${profile}.log"
  CURRENT_DBUS_LOG="/tmp/vox_e2e_dbus_${profile}.log"

  stop_daemon_process
  remote_exec "rm -f '$CURRENT_LOG' '$CURRENT_DBUS_LOG'"

  remote_bg "echo \$\$ > '$REMOTE_DBUS_PID'; exec env $REMOTE_ENV dbus-monitor --session \"type='signal'\" >'$CURRENT_DBUS_LOG' 2>&1"
  sleep 0.3

  if [[ "$use_test_wav" == "true" ]]; then
    remote_bg "echo \$\$ > '$REMOTE_VOX_PID'; exec env $REMOTE_ENV XDG_CONFIG_HOME='$xdg_dir' VIBEZAP_TEST_WAV='$REMOTE_WAV' RUST_LOG=debug '$REMOTE_BIN' >'$CURRENT_LOG' 2>&1"
  else
    remote_bg "echo \$\$ > '$REMOTE_VOX_PID'; exec env -u VIBEZAP_TEST_WAV $REMOTE_ENV XDG_CONFIG_HOME='$xdg_dir' RUST_LOG=debug '$REMOTE_BIN' >'$CURRENT_LOG' 2>&1"
  fi

  local init_ok=false
  for _ in $(seq 1 30); do
    if remote_exec "grep -q 'Monitoring keyboard device:' '$CURRENT_LOG' 2>/dev/null"; then
      init_ok=true
      break
    fi
    sleep 0.5
  done
  sleep 1.2

  local init_status
  init_status="$(remote_exec "
    alive=no
    if [ -f '$REMOTE_VOX_PID' ] && kill -0 \"\$(cat '$REMOTE_VOX_PID')\" 2>/dev/null; then
      alive=yes
    fi
    hotkey=no
    grep -q 'Monitoring keyboard device:' '$CURRENT_LOG' 2>/dev/null && hotkey=yes
    uinput_err=no
    grep -qE 'TextInjector unavailable|/dev/uinput is not writable' '$CURRENT_LOG' 2>/dev/null && uinput_err=yes
    asr_err=no
    grep -qE 'ASR init failed|Model download failed' '$CURRENT_LOG' 2>/dev/null && asr_err=yes
    tray_err=no
    grep -q 'System tray unavailable' '$CURRENT_LOG' 2>/dev/null && tray_err=yes
    echo \"alive=\$alive hotkey=\$hotkey uinput_err=\$uinput_err asr_err=\$asr_err tray_err=\$tray_err\"
  ")"

  if [[ "$init_ok" == "true" && "$init_status" == *"alive=yes"* && "$init_status" == *"hotkey=yes"* && "$init_status" == *"uinput_err=no"* && "$init_status" == *"asr_err=no"* && "$init_status" == *"tray_err=no"* ]]; then
    record_pass "Daemon init ($profile)" "$init_status"
  else
    record_fail "Daemon init ($profile)" "$init_status"
    remote_exec "tail -n 40 '$CURRENT_LOG' 2>/dev/null || true"
    return 1
  fi
}

check_idle_cpu_gate() {
  local profile="$1"
  local max_cpu="${2:-5.0}"
  sleep 1.5
  local result
  result="$(hc exec --on "$REMOTE_HOST" -i "python3 - '$REMOTE_VOX_PID' '$max_cpu'" <<'PYEOF'
import os, sys, time
pid_file, max_cpu = sys.argv[1], float(sys.argv[2])
try:
    pid = int(open(pid_file).read().strip())
except Exception as e:
    print(f"FAIL pid_read_err={e}")
    sys.exit(0)

def read_ticks(p):
    s = open(f"/proc/{p}/stat").read()
    parts = s.rsplit(") ", 1)[1].split()
    return int(parts[11]) + int(parts[12])

try:
    t0 = time.monotonic()
    c0 = read_ticks(pid)
    time.sleep(3.0)
    t1 = time.monotonic()
    c1 = read_ticks(pid)
    hz = os.sysconf("SC_CLK_TCK")
    cpu_pct = ((c1 - c0) / hz) / max(t1 - t0, 0.001) * 100.0
    status = "PASS" if cpu_pct <= max_cpu else "FAIL"
    print(f"{status} idle_cpu={cpu_pct:.2f}% (limit={max_cpu:.1f}%)")
except Exception as e:
    print(f"FAIL stat_err={e}")
PYEOF
)"
  if [[ "$result" == PASS* ]]; then
    record_pass "Idle CPU gate ($profile)" "${result#PASS }"
  else
    record_fail "Idle CPU gate ($profile)" "${result#FAIL }"
  fi
}

check_dbus_rate_gate() {
  local profile="$1"
  local max_rate="${2:-5.0}"
  local log_file="${3:-$CURRENT_DBUS_LOG}"
  local result
  result="$(hc exec --on "$REMOTE_HOST" -i "python3 - '$log_file' '$max_rate'" <<'PYEOF'
import re, sys
path, max_rate = sys.argv[1], float(sys.argv[2])
try:
    with open(path, "r", errors="replace") as f:
        lines = f.readlines()
except FileNotFoundError:
    print("FAIL dbus_log_missing")
    sys.exit(0)

sig_re = re.compile(r"^signal time=([0-9]+\.[0-9]+)\s+sender=(\S+).*?path=(\S+);\s+interface=(\S+);\s+member=(\S+)")
all_times = []
vox_times = []
vox_senders = set()
parsed = []

for line in lines:
    m = sig_re.match(line.strip())
    if not m:
        continue
    ts = float(m.group(1))
    sender, path_val, iface, member = m.group(2), m.group(3), m.group(4), m.group(5)
    all_times.append(ts)
    parsed.append((ts, sender, path_val, iface, member))
    if ("StatusNotifierItem" in path_val or "StatusNotifierItem" in iface
            or "/MenuBar" in path_val or "com.canonical.dbusmenu" in iface):
        vox_senders.add(sender)

for ts, sender, path_val, iface, member in parsed:
    if sender in vox_senders or "StatusNotifierItem" in path_val or "StatusNotifierItem" in iface or "/MenuBar" in path_val or "com.canonical.dbusmenu" in iface:
        vox_times.append(ts)

if len(all_times) >= 2:
    dur = max(all_times[-1] - all_times[0], 1.0)
elif len(vox_times) >= 2:
    dur = max(vox_times[-1] - vox_times[0], 1.0)
else:
    dur = 1.0

avg_rate = len(vox_times) / dur
# Measure sliding 2s window peak rate (smooths single state-transition bursts while catching 30Hz polling floods)
peak_2s_rate = 0.0
j = 0
for i, t in enumerate(vox_times):
    while j < len(vox_times) and vox_times[j] - t <= 2.0:
        j += 1
    peak_2s_rate = max(peak_2s_rate, (j - i) / 2.0)

ok = avg_rate <= max_rate and peak_2s_rate <= max_rate
tag = "PASS" if ok else "FAIL"
print(f"{tag} vox_signals={len(vox_times)} dur={dur:.1f}s avg={avg_rate:.2f}/s peak_2s={peak_2s_rate:.2f}/s (limit={max_rate:.1f}/s)")
PYEOF
)"
  if [[ "$result" == PASS* ]]; then
    record_pass "D-Bus signal rate gate ($profile)" "${result#PASS }"
  else
    record_fail "D-Bus signal rate gate ($profile)" "${result#FAIL }"
  fi
}

check_log_hygiene_gate() {
  local profile="$1"
  local log_file="${2:-$CURRENT_LOG}"
  local result
  result="$(hc exec --on "$REMOTE_HOST" -i "python3 - '$log_file'" <<'PYEOF'
import re, sys
path = sys.argv[1]
try:
    with open(path, "r", errors="replace") as f:
        lines = f.readlines()
except FileNotFoundError:
    print("FAIL log_missing")
    sys.exit(0)

ansi_re = re.compile(r"\x1b\[[0-9;]*m")
hdr_re = re.compile(r"^\[[^\]]*\s(ERROR|WARN)\s")
bad = []
for raw in lines:
    clean = ansi_re.sub("", raw).rstrip("\n")
    if hdr_re.match(clean) or "panicked at" in clean:
        bad.append(clean)

if not bad:
    print(f"PASS lines={len(lines)} errors_or_warns=0")
else:
    preview = " | ".join(bad[:3])
    print(f"FAIL count={len(bad)} sample={preview}")
PYEOF
)"
  if [[ "$result" == PASS* ]]; then
    record_pass "Log hygiene gate ($profile)" "${result#PASS }"
  else
    record_fail "Log hygiene gate ($profile)" "${result#FAIL }"
  fi
}

echo "=== VibeZap E2E Self-Test v2 on $REMOTE_HOST ==="

# ---------------------------------------------------------------------------
# Step 1: Build locally (unless --skip-build) and deploy to lap-msi
# ---------------------------------------------------------------------------
if [[ "$SKIP_BUILD" == "false" ]]; then
  echo "[1/7] Building release binary locally..."
  (cd "$REPO_ROOT" && cargo build --release)
else
  echo "[1/7] Skipping local build (--skip-build)."
fi

if [[ ! -x "$LOCAL_BIN" ]]; then
  echo "ERROR: Release binary not found or not executable at $LOCAL_BIN" >&2
  exit 1
fi

echo "[1/7] Copying $LOCAL_BIN -> $REMOTE_HOST:$REMOTE_BIN..."
LOCAL_SHA256="$(sha256sum "$LOCAL_BIN" | awk '{print $1}')"
REMOTE_SHA256="$(remote_exec "sha256sum '$REMOTE_BIN' 2>/dev/null | awk '{print \$1}'" || true)"
if [[ -n "$REMOTE_SHA256" && "$LOCAL_SHA256" == "$REMOTE_SHA256" ]]; then
  echo "[1/7] Remote binary already matches sha256 ($LOCAL_SHA256), skipping upload."
else
  CHUNK_DIR="$(mktemp -d)"
  split -b 4194304 "$LOCAL_BIN" "$CHUNK_DIR/chunk_"
  remote_exec "mkdir -p '$(dirname "$REMOTE_BIN")' && rm -f '${REMOTE_BIN}.tmp'"
  for chunk in "$CHUNK_DIR"/chunk_*; do
    base64 -w0 "$chunk" | hc exec --on "$REMOTE_HOST" -i "base64 -d >> '${REMOTE_BIN}.tmp'"
  done
  rm -rf "$CHUNK_DIR"
  CHUNK_DIR=""
  remote_exec "chmod +x '${REMOTE_BIN}.tmp' && mv -f '${REMOTE_BIN}.tmp' '${REMOTE_BIN}'"
  REMOTE_SHA256="$(remote_exec "sha256sum '$REMOTE_BIN' | awk '{print \$1}'")"
  if [[ "$LOCAL_SHA256" != "$REMOTE_SHA256" ]]; then
    record_fail "Build & deploy binary" "sha256 mismatch: local=$LOCAL_SHA256 remote=$REMOTE_SHA256"
    exit 1
  fi
fi
record_pass "Build & deploy binary" "$REMOTE_BIN"

# ---------------------------------------------------------------------------
# Step 1b: Ensure test WAV exists on lap-msi
# ---------------------------------------------------------------------------
echo "[1b/7] Checking test WAV ($REMOTE_WAV) on $REMOTE_HOST..."
if ! remote_exec "test -s '$REMOTE_WAV'" >/dev/null 2>&1; then
  echo "[1b/7] Downloading sample 16kHz mono WAV to $REMOTE_WAV on $REMOTE_HOST..."
  remote_exec "curl -fsSL '$REMOTE_WAV_URL' -o '${REMOTE_WAV}.tmp' && mv -f '${REMOTE_WAV}.tmp' '$REMOTE_WAV'"
fi
WAV_SIZE="$(remote_exec "stat -c%s '$REMOTE_WAV'")"
if [[ -z "$WAV_SIZE" || "$WAV_SIZE" -lt 1000 ]]; then
  record_fail "Prepare test WAV" "invalid size: ${WAV_SIZE:-0}"
  exit 1
fi
record_pass "Prepare test WAV" "${REMOTE_WAV} (${WAV_SIZE} bytes)"

# ---------------------------------------------------------------------------
# Step 2: Install upgraded uinput helper & unlock GNOME ScreenSaver
# ---------------------------------------------------------------------------
echo "[2/7] Installing upgraded vox_uinput_helper.py on $REMOTE_HOST..."
hc exec --on "$REMOTE_HOST" -i "cat > '$REMOTE_UINPUT_PY'" <<'PYEOF'
#!/usr/bin/env python3
"""Persistent pure-stdlib /dev/uinput virtual keyboard for E2E key injection.

Supported FIFO commands:
  f9 | esc | ctrl_grave | ctrl_alt_l | enter | ctrl_s | ctrl_w
  down <key_or_combo>
  up <key_or_combo>
  hold <key_or_combo> <ms> [repeat_ms]
  hold <ms> [repeat_ms]                  (defaults to f9)
  quit
"""
import fcntl
import os
import struct
import sys
import time

# Linux input/uinput constants (x86_64)
EV_SYN = 0x00
EV_KEY = 0x01
SYN_REPORT = 0

KEY_ESC = 1
KEY_W = 17
KEY_ENTER = 28
KEY_LEFTCTRL = 29
KEY_S = 31
KEY_L = 38
KEY_GRAVE = 41
KEY_LEFTSHIFT = 42
KEY_V = 47
KEY_LEFTALT = 56
KEY_F9 = 67

ALL_KEYS = (
    KEY_ESC,
    KEY_W,
    KEY_ENTER,
    KEY_LEFTCTRL,
    KEY_S,
    KEY_L,
    KEY_GRAVE,
    KEY_LEFTSHIFT,
    KEY_V,
    KEY_LEFTALT,
    KEY_F9,
)

KEY_MAP = {
    "esc": KEY_ESC,
    "escape": KEY_ESC,
    "w": KEY_W,
    "enter": KEY_ENTER,
    "return": KEY_ENTER,
    "ctrl": KEY_LEFTCTRL,
    "leftctrl": KEY_LEFTCTRL,
    "s": KEY_S,
    "l": KEY_L,
    "grave": KEY_GRAVE,
    "backtick": KEY_GRAVE,
    "shift": KEY_LEFTSHIFT,
    "leftshift": KEY_LEFTSHIFT,
    "v": KEY_V,
    "alt": KEY_LEFTALT,
    "leftalt": KEY_LEFTALT,
    "f9": KEY_F9,
}

COMBO_MAP = {
    "f9": [KEY_F9],
    "esc": [KEY_ESC],
    "enter": [KEY_ENTER],
    "ctrl_grave": [KEY_LEFTCTRL, KEY_GRAVE],
    "ctrl_alt_l": [KEY_LEFTCTRL, KEY_LEFTALT, KEY_L],
    "ctrl_s": [KEY_LEFTCTRL, KEY_S],
    "ctrl_w": [KEY_LEFTCTRL, KEY_W],
}

UI_DEV_CREATE = 0x5501
UI_DEV_DESTROY = 0x5502
UI_SET_EVBIT = 0x40045564
UI_SET_KEYBIT = 0x40045565

# struct uinput_user_dev: char name[80], input_id (4x uint16), ff_effects_max (uint32),
# absmax[64], absmin[64], absfuzz[64], absflat[64] (4 * 64 * int32)
UINPUT_USER_DEV_FMT = "80sHHHHI" + ("i" * 64 * 4)
INPUT_EVENT_FMT = "llHHi"

held_keys: set[int] = set()


def emit(fd: int, ev_type: int, code: int, value: int) -> None:
    now = time.time()
    sec = int(now)
    usec = int((now % 1) * 1_000_000)
    os.write(fd, struct.pack(INPUT_EVENT_FMT, sec, usec, ev_type, code, value))


def syn(fd: int) -> None:
    emit(fd, EV_SYN, SYN_REPORT, 0)


def resolve_keys(spec: str) -> list[int]:
    norm = spec.strip().lower()
    if norm in COMBO_MAP:
        return list(COMBO_MAP[norm])
    parts = [p.strip() for p in norm.replace("+", "_").split("_") if p.strip()]
    keys = []
    for p in parts:
        if p in KEY_MAP:
            keys.append(KEY_MAP[p])
        else:
            raise ValueError(f"unknown key '{p}' in '{spec}'")
    if not keys:
        raise ValueError(f"empty key spec '{spec}'")
    return keys


def press_keys(fd: int, keys: list[int]) -> None:
    for k in keys:
        emit(fd, EV_KEY, k, 1)
        syn(fd)
        held_keys.add(k)
        time.sleep(0.015)


def release_keys(fd: int, keys: list[int]) -> None:
    for k in reversed(keys):
        emit(fd, EV_KEY, k, 0)
        syn(fd)
        held_keys.discard(k)
        time.sleep(0.015)


def send_combo(fd: int, keys: list[int]) -> None:
    press_keys(fd, keys)
    time.sleep(0.05)
    release_keys(fd, keys)


def hold_combo(fd: int, keys: list[int], duration_ms: int, repeat_ms: int = 0) -> None:
    press_keys(fd, keys)
    deadline = time.monotonic() + max(0, duration_ms) / 1000.0
    trigger_key = keys[-1]
    if repeat_ms > 0:
        step = max(10, repeat_ms) / 1000.0
        # Initial repeat delay
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(step, remaining))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            emit(fd, EV_KEY, trigger_key, 2)
            syn(fd)
            time.sleep(min(step, max(0.0, deadline - time.monotonic())))
    else:
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
    release_keys(fd, keys)


def parse_hold_args(args: list[str]) -> tuple[list[int], int, int]:
    if not args:
        raise ValueError("hold requires duration_ms")
    if args[0].isdigit():
        ms = int(args[0])
        if len(args) == 1:
            return [KEY_F9], ms, 0
        if args[1].isdigit():
            return [KEY_F9], ms, int(args[1])
        keys = resolve_keys(args[1])
        repeat_ms = int(args[2]) if len(args) >= 3 else 0
        return keys, ms, repeat_ms
    if len(args) < 2 or not args[1].isdigit():
        raise ValueError(f"invalid hold arguments: {args}")
    keys = resolve_keys(args[0])
    ms = int(args[1])
    repeat_ms = int(args[2]) if len(args) >= 3 else 0
    return keys, ms, repeat_ms


def main() -> int:
    fifo_path = sys.argv[1]
    if os.path.exists(fifo_path):
        os.unlink(fifo_path)
    os.mkfifo(fifo_path)

    fd = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
    try:
        fcntl.ioctl(fd, UI_SET_EVBIT, EV_KEY)
        for key in ALL_KEYS:
            fcntl.ioctl(fd, UI_SET_KEYBIT, key)

        dev_buf = struct.pack(
            UINPUT_USER_DEV_FMT,
            b"vibezap-e2e-kbd",
            0x03,  # BUS_USB
            0x1234,
            0x5678,
            1,
            0,
            *([0] * (64 * 4)),
        )
        os.write(fd, dev_buf)
        fcntl.ioctl(fd, UI_DEV_CREATE)
        time.sleep(0.5)

        # Open FIFO read-write so writers closing doesn't send EOF repeatedly.
        fifo_fd = os.open(fifo_path, os.O_RDWR)
        with os.fdopen(fifo_fd, "r", buffering=1) as fifo:
            for line in fifo:
                raw = line.strip()
                if not raw:
                    continue
                parts = raw.split()
                cmd = parts[0].lower()
                if cmd == "quit":
                    break
                try:
                    if cmd == "down" and len(parts) >= 2:
                        press_keys(fd, resolve_keys(parts[1]))
                    elif cmd == "up" and len(parts) >= 2:
                        release_keys(fd, resolve_keys(parts[1]))
                    elif cmd == "hold":
                        keys, ms, repeat_ms = parse_hold_args(parts[1:])
                        hold_combo(fd, keys, ms, repeat_ms)
                    else:
                        send_combo(fd, resolve_keys(cmd))
                except Exception as exc:
                    print(f"[uinput] command error ({raw}): {exc}", file=sys.stderr, flush=True)
    finally:
        for k in list(held_keys):
            try:
                emit(fd, EV_KEY, k, 0)
                syn(fd)
            except OSError:
                pass
        try:
            fcntl.ioctl(fd, UI_DEV_DESTROY)
        except OSError:
            pass
        os.close(fd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF

echo "[2/7] Checking GNOME ScreenSaver state on $REMOTE_HOST..."
if remote_exec "env $REMOTE_ENV gdbus call --session --dest org.gnome.ScreenSaver --object-path /org/gnome/ScreenSaver --method org.gnome.ScreenSaver.GetActive 2>/dev/null | grep -q true"; then
  echo "[2/7] GNOME ScreenSaver is active on $REMOTE_HOST; unlocking session..."
  remote_exec "
    loginctl unlock-session 2>/dev/null || loginctl unlock-sessions 2>/dev/null || true
    env $REMOTE_ENV gdbus call --session --dest org.gnome.ScreenSaver --object-path /org/gnome/ScreenSaver --method org.gnome.ScreenSaver.SetActive false >/dev/null 2>&1 || true
    for _ in \$(seq 1 50); do
      if env $REMOTE_ENV gdbus call --session --dest org.gnome.ScreenSaver --object-path /org/gnome/ScreenSaver --method org.gnome.ScreenSaver.GetActive 2>/dev/null | grep -q false; then
        break
      fi
      sleep 0.1
    done
  "
fi

echo "[2/7] Starting virtual keyboard helper on $REMOTE_HOST..."
remote_exec "
  pkill -f '${REMOTE_BIN/vibezap/[v]oxtype}' 2>/dev/null || true
  pkill -x vibezap 2>/dev/null || true
  if [ -f '$REMOTE_UINPUT_PID' ]; then
    kill \"\$(cat '$REMOTE_UINPUT_PID')\" 2>/dev/null || true
  fi
  rm -rf '$REMOTE_XDG_BASE'
  rm -f '$REMOTE_UINPUT_FIFO' '$REMOTE_UINPUT_PID' '$REMOTE_VOX_PID' '$REMOTE_DBUS_PID' '$REMOTE_PW_PID'
"
remote_bg "echo \$\$ > '$REMOTE_UINPUT_PID'; exec python3 '$REMOTE_UINPUT_PY' '$REMOTE_UINPUT_FIFO' >/tmp/vox_e2e_uinput.log 2>&1"
remote_exec "
  for _ in \$(seq 1 30); do
    [ -p '$REMOTE_UINPUT_FIFO' ] && break
    sleep 0.1
  done
"
sleep 0.5

# ---------------------------------------------------------------------------
# Step 3: Test --test-wav CLI mode on lap-msi
# ---------------------------------------------------------------------------
echo "[3/7] Testing --test-wav CLI mode on $REMOTE_HOST..."
CLI_OUT="$(remote_exec "env -u VIBEZAP_TEST_WAV '$REMOTE_BIN' --test-wav '$REMOTE_WAV' --lang en" 2>&1 || true)"
CLI_TEXT="$(printf '%s\n' "$CLI_OUT" | grep -v '^\[lang=' | sed '/^[[:space:]]*$/d' | tail -n 1)"
if [[ -n "$CLI_TEXT" ]]; then
  record_pass "CLI --test-wav mode" "$CLI_TEXT"
else
  record_fail "CLI --test-wav mode" "empty output: $CLI_OUT"
fi

# ---------------------------------------------------------------------------
# Step 4: Profile 1 — F9 2s hold_to_talk (isolated XDG_CONFIG_HOME)
# ---------------------------------------------------------------------------
echo "[4/7] Profile 1: F9 2s hold_to_talk (isolated XDG_CONFIG_HOME)..."
write_profile_config "f9_hold_2s" "F9" "hold_to_talk" "2000" "en"
if start_daemon_profile "f9_hold_2s" "true"; then
  check_idle_cpu_gate "f9_hold_2s" "5.0"

  # 4a: Short tap (< 2000ms) must NOT trigger recording/transcription
  C0="$(get_transcript_count)"
  send_key "hold f9 500 50"
  sleep 1.5
  C1="$(get_transcript_count)"
  if [[ "$C1" -eq "$C0" ]]; then
    record_pass "F9 2s short-tap guard (500ms)" "count remained $C1"
  else
    record_fail "F9 2s short-tap guard (500ms)" "expected count=$C0 got=$C1"
  fi

  # 4b: Hold past 2s then cancel with Esc (must not transcribe)
  C0="$(get_transcript_count)"
  send_key "down f9"
  sleep 2.5
  send_key "esc"
  sleep 0.2
  send_key "up f9"
  sleep 0.8
  C1="$(get_transcript_count)"
  if [[ "$C1" -eq "$C0" ]] && remote_exec "grep -q 'Recording cancelled via Esc' '$CURRENT_LOG'"; then
    record_pass "F9 2s hold + Esc cancel" "cancelled cleanly, count=$C1"
  else
    record_fail "F9 2s hold + Esc cancel" "count=$C1 (expected $C0)"
  fi

  # 4c: Ctrl+Alt+L language toggle updates isolated config without touching ~/.config
  send_key "ctrl_alt_l"
  sleep 0.5
  LANG_AFTER_1="$(remote_exec "grep -E '^language[[:space:]]*=' '$REMOTE_XDG_BASE/f9_hold_2s/vibezap/config.toml' | awk -F'\"' '{print \$2}'")"
  send_key "ctrl_alt_l"
  sleep 0.5
  LANG_AFTER_2="$(remote_exec "grep -E '^language[[:space:]]*=' '$REMOTE_XDG_BASE/f9_hold_2s/vibezap/config.toml' | awk -F'\"' '{print \$2}'")"
  if [[ "$LANG_AFTER_1" == "vi" && "$LANG_AFTER_2" == "en" ]]; then
    record_pass "Ctrl+Alt+L language toggle" "en -> $LANG_AFTER_1 -> $LANG_AFTER_2"
  else
    record_fail "Ctrl+Alt+L language toggle" "got $LANG_AFTER_1 -> $LANG_AFTER_2 (expected vi -> en)"
  fi

  # 4d: Real F9 2s+ hold -> ASR -> paste into ptyxis
  remote_exec "rm -f '$TERM_OUT'"
  remote_bg "exec env $REMOTE_ENV ptyxis -- bash -c 'IFS= read -r line && printf %s \"\$line\" > $TERM_OUT; sleep 1' >/tmp/vox_e2e_ptyxis.log 2>&1"
  sleep 2.5
  C0="$(get_transcript_count)"
  send_key "hold f9 2800 50"
  C1="$(wait_for_transcript_count $((C0 + 1)) 15 || true)"
  sleep 0.6
  send_key "enter"
  sleep 1.2
  TERM_TEXT="$(remote_exec "cat '$TERM_OUT' 2>/dev/null || true")"
  EXPECTED_TEXT="$(get_transcript_at "$C0")"
  if [[ "$C1" -eq $((C0 + 1)) && -n "$TERM_TEXT" && -n "$EXPECTED_TEXT" && "$TERM_TEXT" == *"$EXPECTED_TEXT"* ]]; then
    record_pass "F9 2s hold_to_talk paste (ptyxis)" "$TERM_TEXT"
  else
    record_fail "F9 2s hold_to_talk paste (ptyxis)" "count=$C1 (exp $((C0 + 1))) got='$TERM_TEXT' exp='$EXPECTED_TEXT'"
  fi
  remote_exec "pkill -f '[v]ox_e2e_term.txt' 2>/dev/null || true" || true

  stop_daemon_process
  check_dbus_rate_gate "f9_hold_2s" "5.0"
  check_log_hygiene_gate "f9_hold_2s"
fi

# ---------------------------------------------------------------------------
# Step 5: Profile 2 — Ctrl+Grave 0ms hold_to_talk (3 consecutive cycles + VS Code)
# ---------------------------------------------------------------------------
echo "[5/7] Profile 2: Ctrl+Grave 0ms hold_to_talk (3 consecutive cycles + focus retention)..."
write_profile_config "ctrl_grave_hold_0ms" "Ctrl+Grave" "hold_to_talk" "0" "en"
if start_daemon_profile "ctrl_grave_hold_0ms" "true"; then
  # 5a: 3 consecutive cycles in the SAME gnome-text-editor window without refocusing
  remote_exec ": > '$EDITOR_OUT'"
  remote_bg "exec env $REMOTE_ENV gnome-text-editor '$EDITOR_OUT' >/tmp/vox_e2e_editor.log 2>&1"
  sleep 2.5

  BASE_COUNT="$(get_transcript_count)"
  CYCLES_OK=true
  CYCLE_DETAIL=""
  for cycle in 1 2 3; do
    TARGET_COUNT=$((BASE_COUNT + cycle))
    send_key "hold ctrl_grave 1000 50"
    GOT_COUNT="$(wait_for_transcript_count "$TARGET_COUNT" 15 || true)"
    sleep 0.6
    send_key "enter"
    sleep 0.3
    send_key "ctrl_s"
    sleep 1.0

    EXPECTED_CYCLE="$(get_transcript_at $((TARGET_COUNT - 1)))"
    ACTUAL_LINE="$(hc exec --on "$REMOTE_HOST" -i "python3 - '$EDITOR_OUT' '$cycle'" <<'PYEOF'
import sys
path, idx = sys.argv[1], int(sys.argv[2])
try:
    lines = [l.rstrip("\r\n") for l in open(path, "r", errors="replace").readlines()]
except FileNotFoundError:
    lines = []
non_empty = [l for l in lines if l]
print(non_empty[idx - 1] if len(non_empty) >= idx else f"__MISSING_LINE_{idx}_TOTAL_{len(non_empty)}__")
PYEOF
)"
    if [[ "$GOT_COUNT" -eq "$TARGET_COUNT" && -n "$EXPECTED_CYCLE" && "$ACTUAL_LINE" == "$EXPECTED_CYCLE" ]]; then
      record_pass "0ms hold cycle $cycle/3 (gnome-text-editor)" "count=$GOT_COUNT text='$ACTUAL_LINE'"
      CYCLE_DETAIL="3/3 matched"
    else
      record_fail "0ms hold cycle $cycle/3 (gnome-text-editor)" "count=$GOT_COUNT (exp $TARGET_COUNT) got='$ACTUAL_LINE' exp='$EXPECTED_CYCLE'"
      CYCLES_OK=false
    fi
  done

  if [[ "$CYCLES_OK" == "true" ]]; then
    record_pass "Focus retention (3 consecutive cycles in same window)" "$CYCLE_DETAIL"
  else
    record_fail "Focus retention (3 consecutive cycles in same window)" "one or more consecutive cycles missed target window"
  fi
  remote_exec "pkill -f '[g]nome-text-editor.*vox_e2e_editor.txt' 2>/dev/null || true" || true

  # 5b: App paste in VS Code (Wayland)
  echo "[5b/7] Testing Ctrl+Grave 0ms hold_to_talk in VS Code..."
  remote_exec "
    rm -rf '$VSCODE_DATA_DIR'
    mkdir -p '$VSCODE_DATA_DIR/User'
    cat > '$VSCODE_DATA_DIR/User/settings.json' <<'JSON'
{
  \"workbench.startupEditor\": \"none\",
  \"security.workspace.trust.enabled\": false,
  \"telemetry.telemetryLevel\": \"off\",
  \"chat.disableAIFeatures\": true
}
JSON
    : > '$VSCODE_OUT'
  "
  remote_bg "exec env $REMOTE_ENV code --user-data-dir '$VSCODE_DATA_DIR' --disable-extensions --ozone-platform=wayland --new-window '$VSCODE_OUT' >/tmp/vox_e2e_vscode.log 2>&1"
  VSCODE_OPEN=true
  sleep 8.5
  C0="$(get_transcript_count)"
  send_key "hold ctrl_grave 1000 50"
  C1="$(wait_for_transcript_count $((C0 + 1)) 15 || true)"
  sleep 0.6
  send_key "ctrl_s"
  sleep 1.5

  VSCODE_TEXT="$(remote_exec "cat '$VSCODE_OUT' 2>/dev/null || true")"
  EXPECTED_TEXT="$(get_transcript_at "$C0")"
  if [[ "$C1" -eq $((C0 + 1)) && -n "$VSCODE_TEXT" && -n "$EXPECTED_TEXT" && "$VSCODE_TEXT" == *"$EXPECTED_TEXT"* ]]; then
    record_pass "App paste: VS Code (0ms hold)" "$VSCODE_TEXT"
  else
    record_fail "App paste: VS Code (0ms hold)" "count=$C1 (exp $((C0 + 1))) got='$VSCODE_TEXT' exp='$EXPECTED_TEXT'"
  fi
  send_key "ctrl_w"
  sleep 0.5
  VSCODE_OPEN=false
  remote_exec "pkill -f '[v]ox_e2e_vscode' 2>/dev/null || true" || true

  stop_daemon_process
  check_dbus_rate_gate "ctrl_grave_hold_0ms" "5.0"
  check_log_hygiene_gate "ctrl_grave_hold_0ms"
fi

# ---------------------------------------------------------------------------
# Step 6: Profile 3 — Toggle mode (isolated XDG_CONFIG_HOME)
# ---------------------------------------------------------------------------
echo "[6/7] Profile 3: Toggle mode (3 consecutive cycles in ptyxis)..."
write_profile_config "toggle" "Ctrl+Grave" "toggle" "0" "en"
if start_daemon_profile "toggle" "true"; then
  remote_exec "rm -f '$TERM_OUT'"
  remote_bg "exec env $REMOTE_ENV ptyxis -- bash -c 'for i in 1 2 3; do IFS= read -r line && printf \"%s\\n\" \"\$line\" >> $TERM_OUT; done; sleep 1' >/tmp/vox_e2e_ptyxis.log 2>&1"
  sleep 2.5

  BASE_COUNT="$(get_transcript_count)"
  for cycle in 1 2 3; do
    TARGET_COUNT=$((BASE_COUNT + cycle))
    send_key "ctrl_grave"
    sleep 1.0
    send_key "ctrl_grave"
    GOT_COUNT="$(wait_for_transcript_count "$TARGET_COUNT" 15 || true)"
    sleep 0.6
    send_key "enter"
    sleep 0.8

    EXPECTED_CYCLE="$(get_transcript_at $((TARGET_COUNT - 1)))"
    ACTUAL_LINE="$(hc exec --on "$REMOTE_HOST" -i "python3 - '$TERM_OUT' '$cycle'" <<'PYEOF'
import sys
path, idx = sys.argv[1], int(sys.argv[2])
try:
    lines = [l.rstrip("\r\n") for l in open(path, "r", errors="replace").readlines()]
except FileNotFoundError:
    lines = []
non_empty = [l for l in lines if l]
print(non_empty[idx - 1] if len(non_empty) >= idx else f"__MISSING_LINE_{idx}_TOTAL_{len(non_empty)}__")
PYEOF
)"
    if [[ "$GOT_COUNT" -eq "$TARGET_COUNT" && -n "$EXPECTED_CYCLE" && "$ACTUAL_LINE" == "$EXPECTED_CYCLE" ]]; then
      record_pass "Toggle mode cycle $cycle/3 (ptyxis)" "count=$GOT_COUNT text='$ACTUAL_LINE'"
    else
      record_fail "Toggle mode cycle $cycle/3 (ptyxis)" "count=$GOT_COUNT (exp $TARGET_COUNT) got='$ACTUAL_LINE' exp='$EXPECTED_CYCLE'"
    fi
  done
  remote_exec "pkill -f '[v]ox_e2e_term.txt' 2>/dev/null || true" || true

  stop_daemon_process
  check_dbus_rate_gate "toggle" "5.0"
  check_log_hygiene_gate "toggle"
fi

# ---------------------------------------------------------------------------
# Step 7: PipeWire virtual mic pass WITHOUT VIBEZAP_TEST_WAV
# ---------------------------------------------------------------------------
echo "[7/7] PipeWire virtual mic pass WITHOUT VIBEZAP_TEST_WAV..."
ORIG_PW_SOURCE="$(remote_exec "env $REMOTE_ENV wpctl inspect @DEFAULT_AUDIO_SOURCE@ 2>/dev/null | awk 'NR==1{print \$2}' | tr -d ','" || true)"
remote_exec "pkill -f '[p]w-loopback.*vibezap-e2e' 2>/dev/null || true; rm -f '$REMOTE_PW_PID' '$REMOTE_PW_LOG' '$PW_EDITOR_OUT'"

remote_bg "echo \$\$ > '$REMOTE_PW_PID'; exec env $REMOTE_ENV pw-loopback -c 1 -m '[ MONO ]' --capture-props='media.class=Audio/Sink node.name=vibezap-e2e-sink node.description=\"VibeZap E2E Sink\"' --playback-props='media.class=Audio/Source node.name=vibezap-e2e-mic node.description=\"VibeZap E2E Virtual Mic\"' >'$REMOTE_PW_LOG' 2>&1"

VIRTUAL_MIC_ID=""
for _ in $(seq 1 25); do
  VIRTUAL_MIC_ID="$(hc exec --on "$REMOTE_HOST" -i "env $REMOTE_ENV python3 -" <<'PYEOF'
import json, subprocess
try:
    out = subprocess.check_output(["pw-dump"], text=True, stderr=subprocess.DEVNULL)
    data = json.loads(out)
    for obj in data:
        if obj.get("type") == "PipeWire:Interface:Node":
            props = obj.get("info", {}).get("props", {})
            if props.get("node.name") == "vibezap-e2e-mic":
                print(obj["id"])
                break
except Exception:
    pass
PYEOF
)"
  if [[ -n "$VIRTUAL_MIC_ID" ]]; then
    break
  fi
  sleep 0.2
done

if [[ -z "$VIRTUAL_MIC_ID" ]]; then
  record_fail "PipeWire virtual mic setup" "vibezap-e2e-mic node did not appear in pw-dump"
else
  remote_exec "
    env $REMOTE_ENV wpctl set-default '$VIRTUAL_MIC_ID'
    env $REMOTE_ENV wpctl set-mute '$VIRTUAL_MIC_ID' 0
    env $REMOTE_ENV wpctl set-volume '$VIRTUAL_MIC_ID' 1.0
  "
  write_profile_config "pw_mic" "Ctrl+Grave" "toggle" "0" "en"
  if start_daemon_profile "pw_mic" "false"; then
    remote_exec ": > '$PW_EDITOR_OUT'"
    remote_bg "exec env $REMOTE_ENV gnome-text-editor '$PW_EDITOR_OUT' >/tmp/vox_e2e_pw_editor.log 2>&1"
    sleep 2.5

    C0="$(get_transcript_count)"
    send_key "ctrl_grave"
    sleep 0.4
    remote_exec "env $REMOTE_ENV pw-play --target=vibezap-e2e-sink '$REMOTE_WAV'"
    sleep 0.4
    send_key "ctrl_grave"

    C1="$(wait_for_transcript_count $((C0 + 1)) 20 || true)"
    sleep 0.8
    send_key "enter"
    sleep 0.3
    send_key "ctrl_s"
    sleep 1.0

    PW_TEXT="$(remote_exec "cat '$PW_EDITOR_OUT' 2>/dev/null || true" | tr -d '\r\n')"
    EXPECTED_PW="$(get_transcript_at "$C0")"
    USED_TEST_WAV="no"
    if remote_exec "grep -q 'VIBEZAP_TEST_WAV active' '$CURRENT_LOG'"; then
      USED_TEST_WAV="yes"
    fi
    CAPTURED_MIC="no"
    if remote_exec "grep -q 'Starting audio capture:' '$CURRENT_LOG'"; then
      CAPTURED_MIC="yes"
    fi

    if [[ "$C1" -eq $((C0 + 1)) && "$USED_TEST_WAV" == "no" && "$CAPTURED_MIC" == "yes" && -n "$EXPECTED_PW" && "$PW_TEXT" == *"$EXPECTED_PW"* ]]; then
      record_pass "PipeWire virtual mic pass (no VIBEZAP_TEST_WAV)" "$PW_TEXT"
    else
      record_fail "PipeWire virtual mic pass (no VIBEZAP_TEST_WAV)" "count=$C1 used_test_wav=$USED_TEST_WAV captured_mic=$CAPTURED_MIC got='$PW_TEXT' exp='$EXPECTED_PW'"
    fi

    remote_exec "pkill -f '[g]nome-text-editor.*vox_e2e_pw_editor.txt' 2>/dev/null || true" || true
    stop_daemon_process
    check_dbus_rate_gate "pw_mic" "5.0"
    check_log_hygiene_gate "pw_mic"
  fi
fi

# Restore original PipeWire default source and stop pw-loopback
remote_exec "
  if [ -n '$ORIG_PW_SOURCE' ]; then
    env $REMOTE_ENV wpctl set-default '$ORIG_PW_SOURCE' >/dev/null 2>&1 || true
  fi
  if [ -f '$REMOTE_PW_PID' ]; then
    kill \"\$(cat '$REMOTE_PW_PID')\" 2>/dev/null || true
  fi
  pkill -f '[p]w-loopback.*vibezap-e2e' 2>/dev/null || true
  rm -f '$REMOTE_PW_PID'
" >/dev/null 2>&1 || true
ORIG_PW_SOURCE=""

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo "=== E2E Test v2 Summary ($PASS_COUNT passed, $FAIL_COUNT failed) ==="
for line in "${SUMMARY_LINES[@]}"; do
  echo "  $line"
done

if [[ "$FAIL_COUNT" -gt 0 ]]; then
  exit 1
fi
exit 0
