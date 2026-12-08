#!/usr/bin/env bash
set -euo pipefail

# Automated E2E self-test for VoxType on lap-msi via hc.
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
LOCAL_BIN="$REPO_ROOT/target/release/voxtype"
REMOTE_HOST="lap-msi"
REMOTE_BIN="/home/ubuntu/Downloads/voxtype-linux-x86_64"
REMOTE_WAV="/tmp/voxtype_test_en.wav"
REMOTE_WAV_URL="https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-small-en-2023-06-26/resolve/main/test_wavs/0.wav"

REMOTE_ENV="DISPLAY=:0 WAYLAND_DISPLAY=wayland-0 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus"
REMOTE_LOG="/tmp/vox_e2e_daemon.log"
REMOTE_UINPUT_PY="/tmp/vox_uinput_helper.py"
REMOTE_UINPUT_FIFO="/tmp/vox_uinput_fifo"
REMOTE_UINPUT_PID="/tmp/vox_uinput.pid"
REMOTE_VOX_PID="/tmp/vox_e2e.pid"

TERM_OUT="/tmp/vox_e2e_term.txt"
EDITOR_OUT="/tmp/vox_e2e_editor.txt"
VSCODE_OUT="/tmp/vox_e2e_vscode.txt"
VSCODE_DATA_DIR="/tmp/vox_e2e_vscode_data"

PASS_COUNT=0
FAIL_COUNT=0
SUMMARY_LINES=()
BG_HC_IDS=()
VSCODE_OPEN=false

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
    if [ -f '$REMOTE_VOX_PID' ]; then
      kill \"\$(cat '$REMOTE_VOX_PID')\" 2>/dev/null || true
    fi
    pkill -f '${REMOTE_BIN/voxtype/[v]oxtype}' 2>/dev/null || true
    if [ -f '$REMOTE_UINPUT_PID' ]; then
      kill \"\$(cat '$REMOTE_UINPUT_PID')\" 2>/dev/null || true
    fi
    pkill -f '[v]ox_e2e_term.txt' 2>/dev/null || true
    pkill -f '[g]nome-text-editor.*vox_e2e_editor.txt' 2>/dev/null || true
    pkill -f '[v]ox_e2e_vscode.txt' 2>/dev/null || true
    pkill -f '[v]ox_e2e_vscode_data' 2>/dev/null || true
    rm -rf '$VSCODE_DATA_DIR'
    rm -f '$REMOTE_VOX_PID' '$REMOTE_UINPUT_PID' '$REMOTE_UINPUT_FIFO' '$REMOTE_UINPUT_PY' \
          '$TERM_OUT' '$EDITOR_OUT' '$VSCODE_OUT' /tmp/vox_e2e_uinput.log
  " >/dev/null 2>&1 || true
}

trap cleanup_remote EXIT

echo "=== VoxType E2E Self-Test on $REMOTE_HOST ==="

# ---------------------------------------------------------------------------
# Step 1: Build locally (unless --skip-build) and deploy to lap-msi
# ---------------------------------------------------------------------------
if [[ "$SKIP_BUILD" == "false" ]]; then
  echo "[1/5] Building release binary locally..."
  (cd "$REPO_ROOT" && cargo build --release)
else
  echo "[1/5] Skipping local build (--skip-build)."
fi

if [[ ! -x "$LOCAL_BIN" ]]; then
  echo "ERROR: Release binary not found or not executable at $LOCAL_BIN" >&2
  exit 1
fi

echo "[1/5] Copying $LOCAL_BIN -> $REMOTE_HOST:$REMOTE_BIN..."
LOCAL_SHA256="$(sha256sum "$LOCAL_BIN" | awk '{print $1}')"
REMOTE_SHA256="$(remote_exec "sha256sum '$REMOTE_BIN' 2>/dev/null | awk '{print \$1}'" || true)"
if [[ -n "$REMOTE_SHA256" && "$LOCAL_SHA256" == "$REMOTE_SHA256" ]]; then
  echo "[1/5] Remote binary already matches sha256 ($LOCAL_SHA256), skipping upload."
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
echo "[1b/5] Checking test WAV ($REMOTE_WAV) on $REMOTE_HOST..."
if ! remote_exec "test -s '$REMOTE_WAV'" >/dev/null 2>&1; then
  echo "[1b/5] Downloading sample 16kHz mono WAV to $REMOTE_WAV on $REMOTE_HOST..."
  remote_exec "curl -fsSL '$REMOTE_WAV_URL' -o '${REMOTE_WAV}.tmp' && mv -f '${REMOTE_WAV}.tmp' '$REMOTE_WAV'"
fi
WAV_SIZE="$(remote_exec "stat -c%s '$REMOTE_WAV'")"
if [[ -z "$WAV_SIZE" || "$WAV_SIZE" -lt 1000 ]]; then
  record_fail "Prepare test WAV" "invalid size: ${WAV_SIZE:-0}"
  exit 1
fi
record_pass "Prepare test WAV" "${REMOTE_WAV} (${WAV_SIZE} bytes)"

# ---------------------------------------------------------------------------
# Step 2: Install pure-Python3 uinput helper, start voxtype daemon, check init
# ---------------------------------------------------------------------------
echo "[2/5] Installing pure-Python3 uinput virtual keyboard helper on $REMOTE_HOST..."
hc exec --on "$REMOTE_HOST" -i "cat > '$REMOTE_UINPUT_PY'" <<'PYEOF'
#!/usr/bin/env python3
"""Persistent pure-stdlib /dev/uinput virtual keyboard for E2E key injection."""
import fcntl
import os
import struct
import sys
import time

# Linux input/uinput constants (x86_64)
EV_SYN = 0x00
EV_KEY = 0x01
SYN_REPORT = 0

KEY_W = 17
KEY_ENTER = 28
KEY_LEFTCTRL = 29
KEY_S = 31
KEY_GRAVE = 41

UI_DEV_CREATE = 0x5501
UI_DEV_DESTROY = 0x5502
UI_SET_EVBIT = 0x40045564
UI_SET_KEYBIT = 0x40045565

# struct uinput_user_dev: char name[80], input_id (4x uint16), ff_effects_max (uint32),
# absmax[64], absmin[64], absfuzz[64], absflat[64] (4 * 64 * int32)
UINPUT_USER_DEV_FMT = "80sHHHHI" + ("i" * 64 * 4)
INPUT_EVENT_FMT = "llHHi"


def emit(fd: int, ev_type: int, code: int, value: int) -> None:
    sec = int(time.time())
    usec = int((time.time() % 1) * 1_000_000)
    os.write(fd, struct.pack(INPUT_EVENT_FMT, sec, usec, ev_type, code, value))


def syn(fd: int) -> None:
    emit(fd, EV_SYN, SYN_REPORT, 0)


def send_combo(fd: int, keys: list[int]) -> None:
    for k in keys:
        emit(fd, EV_KEY, k, 1)
        syn(fd)
        time.sleep(0.02)
    time.sleep(0.05)
    for k in reversed(keys):
        emit(fd, EV_KEY, k, 0)
        syn(fd)
        time.sleep(0.02)


def main() -> int:
    fifo_path = sys.argv[1]
    if os.path.exists(fifo_path):
        os.unlink(fifo_path)
    os.mkfifo(fifo_path)

    fd = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
    try:
        fcntl.ioctl(fd, UI_SET_EVBIT, EV_KEY)
        for key in (KEY_LEFTCTRL, KEY_GRAVE, KEY_ENTER, KEY_S, KEY_W):
            fcntl.ioctl(fd, UI_SET_KEYBIT, key)

        dev_buf = struct.pack(
            UINPUT_USER_DEV_FMT,
            b"voxtype-e2e-kbd",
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
                cmd = line.strip()
                if cmd == "ctrl_grave":
                    send_combo(fd, [KEY_LEFTCTRL, KEY_GRAVE])
                elif cmd == "enter":
                    send_combo(fd, [KEY_ENTER])
                elif cmd == "ctrl_s":
                    send_combo(fd, [KEY_LEFTCTRL, KEY_S])
                elif cmd == "ctrl_w":
                    send_combo(fd, [KEY_LEFTCTRL, KEY_W])
                elif cmd == "quit":
                    break
    finally:
        try:
            fcntl.ioctl(fd, UI_DEV_DESTROY)
        except OSError:
            pass
        os.close(fd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF

echo "[2/5] Checking GNOME ScreenSaver state on $REMOTE_HOST..."
if remote_exec "env $REMOTE_ENV gdbus call --session --dest org.gnome.ScreenSaver --object-path /org/gnome/ScreenSaver --method org.gnome.ScreenSaver.GetActive 2>/dev/null | grep -q true"; then
  echo "[2/5] GNOME ScreenSaver is active on $REMOTE_HOST; unlocking session..."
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

echo "[2/5] Stopping old voxtype and starting uinput helper + new voxtype on $REMOTE_HOST..."
remote_exec "
  pkill -f '${REMOTE_BIN/voxtype/[v]oxtype}' 2>/dev/null || true
  pkill -x voxtype 2>/dev/null || true
  if [ -f '$REMOTE_UINPUT_PID' ]; then
    kill \"\$(cat '$REMOTE_UINPUT_PID')\" 2>/dev/null || true
  fi
  rm -f '$REMOTE_LOG' '$REMOTE_UINPUT_FIFO' '$REMOTE_UINPUT_PID' '$REMOTE_VOX_PID'
"
remote_bg "echo \$\$ > '$REMOTE_UINPUT_PID'; exec python3 '$REMOTE_UINPUT_PY' '$REMOTE_UINPUT_FIFO' >/tmp/vox_e2e_uinput.log 2>&1"

# Wait until FIFO exists (virtual keyboard created before voxtype enumerates /dev/input)
remote_exec "
  for _ in \$(seq 1 30); do
    [ -p '$REMOTE_UINPUT_FIFO' ] && break
    sleep 0.1
  done
"
sleep 0.5

remote_bg "echo \$\$ > '$REMOTE_VOX_PID'; exec env $REMOTE_ENV VOXTYPE_TEST_WAV='$REMOTE_WAV' RUST_LOG=debug '$REMOTE_BIN' >'$REMOTE_LOG' 2>&1"

echo "[2/5] Waiting for voxtype daemon initialization..."
INIT_OK=false
for _ in $(seq 1 30); do
  if remote_exec "grep -q 'Monitoring keyboard device:' '$REMOTE_LOG' 2>/dev/null"; then
    INIT_OK=true
    break
  fi
  sleep 0.5
done
sleep 1.5

INIT_STATUS="$(remote_exec "
  alive=no
  if [ -f '$REMOTE_VOX_PID' ] && kill -0 \"\$(cat '$REMOTE_VOX_PID')\" 2>/dev/null; then
    alive=yes
  fi
  hotkey=no
  grep -q 'Monitoring keyboard device:' '$REMOTE_LOG' 2>/dev/null && hotkey=yes
  uinput_err=no
  grep -qE 'TextInjector unavailable|/dev/uinput is not writable' '$REMOTE_LOG' 2>/dev/null && uinput_err=yes
  asr_err=no
  grep -qE 'ASR init failed|Model download failed' '$REMOTE_LOG' 2>/dev/null && asr_err=yes
  tray_err=no
  grep -q 'System tray unavailable' '$REMOTE_LOG' 2>/dev/null && tray_err=yes
  echo \"alive=\$alive hotkey=\$hotkey uinput_err=\$uinput_err asr_err=\$asr_err tray_err=\$tray_err\"
")"

if [[ "$INIT_OK" == "true" && "$INIT_STATUS" == *"alive=yes"* && "$INIT_STATUS" == *"hotkey=yes"* && "$INIT_STATUS" == *"uinput_err=no"* && "$INIT_STATUS" == *"asr_err=no"* && "$INIT_STATUS" == *"tray_err=no"* ]]; then
  record_pass "Daemon initialization" "$INIT_STATUS"
else
  record_fail "Daemon initialization" "$INIT_STATUS"
  remote_exec "tail -n 40 '$REMOTE_LOG' 2>/dev/null || true"
fi

# ---------------------------------------------------------------------------
# Step 3: Test --test-wav CLI mode on lap-msi
# ---------------------------------------------------------------------------
echo "[3/5] Testing --test-wav CLI mode on $REMOTE_HOST..."
CLI_OUT="$(remote_exec "env -u VOXTYPE_TEST_WAV '$REMOTE_BIN' --test-wav '$REMOTE_WAV' --lang en" 2>&1 || true)"
CLI_TEXT="$(printf '%s\n' "$CLI_OUT" | grep -v '^\[lang=' | sed '/^[[:space:]]*$/d' | tail -n 1)"
if [[ -n "$CLI_TEXT" ]]; then
  record_pass "CLI --test-wav mode" "$CLI_TEXT"
else
  record_fail "CLI --test-wav mode" "empty output: $CLI_OUT"
fi

# Helper to trigger uinput key command on lap-msi
send_key() {
  local cmd="$1"
  remote_exec "printf '%s\n' '$cmd' > '$REMOTE_UINPUT_FIFO'"
}

# Helper to extract the most recent transcribed line from daemon log
latest_daemon_transcript() {
  remote_exec "
    python3 -c \"
import re
with open('$REMOTE_LOG', 'r', errors='replace') as f:
    lines = f.readlines()
matches = [re.search(r'Transcribed \\([^)]+\\): \\\"(.*)\\\"', l) for l in lines]
matches = [m.group(1) for m in matches if m]
print(matches[-1] if matches else '')
\"
  "
}

# ---------------------------------------------------------------------------
# Step 4a: Real hotkey + ASR + paste in Terminal (ptyxis)
# ---------------------------------------------------------------------------
echo "[4a/5] Testing Ctrl+Grave + paste in ptyxis..."
remote_exec "rm -f '$TERM_OUT'"
remote_bg "exec env $REMOTE_ENV ptyxis -- bash -c 'IFS= read -r line && printf %s \"\$line\" > $TERM_OUT; sleep 1' >/tmp/vox_e2e_ptyxis.log 2>&1"
sleep 2.5
send_key "ctrl_grave"
sleep 1.0
send_key "ctrl_grave"
sleep 3.0
send_key "enter"
sleep 1.5

TERM_TEXT="$(remote_exec "cat '$TERM_OUT' 2>/dev/null || true")"
DAEMON_TEXT="$(latest_daemon_transcript)"
if [[ -n "$TERM_TEXT" && -n "$DAEMON_TEXT" && "$TERM_TEXT" == *"$DAEMON_TEXT"* ]]; then
  record_pass "App paste: ptyxis" "$TERM_TEXT"
else
  record_fail "App paste: ptyxis" "got='$TERM_TEXT' expected='$DAEMON_TEXT'"
fi

# ---------------------------------------------------------------------------
# Step 4b: Real hotkey + ASR + paste in Text Editor (gnome-text-editor)
# ---------------------------------------------------------------------------
echo "[4b/5] Testing Ctrl+Grave + paste in gnome-text-editor..."
remote_exec ": > '$EDITOR_OUT'"
remote_bg "exec env $REMOTE_ENV gnome-text-editor '$EDITOR_OUT' >/tmp/vox_e2e_editor.log 2>&1"
sleep 2.5
send_key "ctrl_grave"
sleep 1.0
send_key "ctrl_grave"
sleep 3.0
send_key "ctrl_s"
sleep 1.5

EDITOR_TEXT="$(remote_exec "cat '$EDITOR_OUT' 2>/dev/null || true")"
DAEMON_TEXT="$(latest_daemon_transcript)"
if [[ -n "$EDITOR_TEXT" && -n "$DAEMON_TEXT" && "$EDITOR_TEXT" == *"$DAEMON_TEXT"* ]]; then
  record_pass "App paste: gnome-text-editor" "$EDITOR_TEXT"
else
  record_fail "App paste: gnome-text-editor" "got='$EDITOR_TEXT' expected='$DAEMON_TEXT'"
fi
remote_exec "pkill -f '[g]nome-text-editor.*vox_e2e_editor.txt' 2>/dev/null || true" || true

# ---------------------------------------------------------------------------
# Step 4c: Real hotkey + ASR + paste in VS Code
# ---------------------------------------------------------------------------
echo "[4c/5] Testing Ctrl+Grave + paste in VS Code..."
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
send_key "ctrl_grave"
sleep 1.0
send_key "ctrl_grave"
sleep 3.0
send_key "ctrl_s"
sleep 2.0

VSCODE_TEXT="$(remote_exec "cat '$VSCODE_OUT' 2>/dev/null || true")"
DAEMON_TEXT="$(latest_daemon_transcript)"
if [[ -n "$VSCODE_TEXT" && -n "$DAEMON_TEXT" && "$VSCODE_TEXT" == *"$DAEMON_TEXT"* ]]; then
  record_pass "App paste: VS Code" "$VSCODE_TEXT"
else
  record_fail "App paste: VS Code" "got='$VSCODE_TEXT' expected='$DAEMON_TEXT'"
fi
send_key "ctrl_w"
sleep 0.5
VSCODE_OPEN=false

# ---------------------------------------------------------------------------
# Step 5: Summary
# ---------------------------------------------------------------------------
echo ""
echo "=== E2E Test Summary ($PASS_COUNT passed, $FAIL_COUNT failed) ==="
for line in "${SUMMARY_LINES[@]}"; do
  echo "  $line"
done

if [[ "$FAIL_COUNT" -gt 0 ]]; then
  exit 1
fi
exit 0
