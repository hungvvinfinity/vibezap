#!/usr/bin/env bash
set -euo pipefail

# CI & headless verification script for VibeZap:
#   1. Ensure ONNX Runtime shared library is present (via scripts/fetch-ort.sh)
#   2. cargo test --workspace --locked
#   3. cargo clippy --workspace --all-targets
#   4. Optional dbus-run-session + Xvfb headless daemon smoke check when available

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

SMOKE_DIR=""
XVFB_PID=""

cleanup() {
  if [[ -n "$XVFB_PID" ]] && kill -0 "$XVFB_PID" 2>/dev/null; then
    kill "$XVFB_PID" 2>/dev/null || true
    wait "$XVFB_PID" 2>/dev/null || true
  fi
  if [[ -n "$SMOKE_DIR" && -d "$SMOKE_DIR" ]]; then
    rm -rf "$SMOKE_DIR"
  fi
}
trap cleanup EXIT

echo "=== [1/3] Ensuring ONNX Runtime is available ==="
if [[ ! -f "$REPO_ROOT/target/ort/libonnxruntime.so" ]]; then
  "$REPO_ROOT/scripts/fetch-ort.sh"
fi

echo "=== [2/3] Running cargo test --workspace --locked ==="
cargo test --workspace --locked

echo "=== [3/3] Running cargo clippy --workspace --all-targets ==="
cargo clippy --workspace --all-targets

echo "=== [Optional] Headless dbus-run-session + Xvfb smoke check ==="
if ! command -v dbus-run-session >/dev/null 2>&1 || ! command -v Xvfb >/dev/null 2>&1; then
  echo "[SKIP] dbus-run-session or Xvfb not available; skipping headless smoke check."
  exit 0
fi

cargo build --locked --bin vibezap
BIN="$REPO_ROOT/target/debug/vibezap"
"$BIN" --help >/dev/null

SMOKE_DIR="$(mktemp -d)"
export XDG_CONFIG_HOME="$SMOKE_DIR/config"
export XDG_DATA_HOME="$SMOKE_DIR/data"
export XDG_RUNTIME_DIR="$SMOKE_DIR/runtime"
mkdir -p "$XDG_CONFIG_HOME/vibezap" "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"

cat > "$XDG_CONFIG_HOME/vibezap/config.toml" <<'TOML'
language = "en"
hotkey_mode = "hold_to_talk"
hotkey = "F9"
lang_hotkey = "Ctrl+Alt+L"
hold_activation_delay_ms = 2000
audio_cue = false
auto_check_updates = false
TOML

# Populate placeholder model files so models_ready() returns true and daemon
# startup stays completely offline during CI smoke checks.
for lang in vi en; do
  mkdir -p "$XDG_DATA_HOME/vibezap/models/$lang"
  for f in encoder.int8.onnx decoder.int8.onnx joiner.int8.onnx tokens.txt; do
    printf 'ci-placeholder\n' > "$XDG_DATA_HOME/vibezap/models/$lang/$f"
  done
done

DISP_NUM=""
for n in $(seq 99 130); do
  if [[ ! -e "/tmp/.X${n}-lock" && ! -e "/tmp/.X11-unix/X${n}" ]]; then
    DISP_NUM="$n"
    break
  fi
done
if [[ -z "$DISP_NUM" ]]; then
  echo "ERROR: Could not find a free Xvfb display number" >&2
  exit 1
fi

Xvfb ":${DISP_NUM}" -screen 0 1280x720x24 -nolisten tcp >"$SMOKE_DIR/xvfb.log" 2>&1 &
XVFB_PID=$!

for _ in $(seq 1 50); do
  if [[ -S "/tmp/.X11-unix/X${DISP_NUM}" ]]; then
    break
  fi
  if ! kill -0 "$XVFB_PID" 2>/dev/null; then
    echo "ERROR: Xvfb exited prematurely" >&2
    cat "$SMOKE_DIR/xvfb.log" >&2 || true
    exit 1
  fi
  sleep 0.1
done

if [[ ! -S "/tmp/.X11-unix/X${DISP_NUM}" ]]; then
  echo "ERROR: Xvfb socket :${DISP_NUM} did not appear in time" >&2
  cat "$SMOKE_DIR/xvfb.log" >&2 || true
  exit 1
fi

SMOKE_LOG="$SMOKE_DIR/vibezap.log"
env -u WAYLAND_DISPLAY -u VIBEZAP_TEST_WAV \
  DISPLAY=":${DISP_NUM}" \
  ORT_DYLIB_PATH="$REPO_ROOT/target/ort/libonnxruntime.so" \
  dbus-run-session -- bash -c '
    set -euo pipefail
    bin="$1"
    log="$2"
    RUST_LOG=info "$bin" >"$log" 2>&1 &
    pid=$!

    # Wait up to 12s so tray startup retry (5x2s) completes and winit enters the Xvfb event loop
    for i in $(seq 1 24); do
      if ! kill -0 "$pid" 2>/dev/null; then
        echo "ERROR: vibezap daemon exited prematurely during headless smoke check" >&2
        cat "$log" >&2 || true
        exit 1
      fi
      if [[ "$i" -ge 16 ]] && grep -qE "System tray unavailable|winit event loop unavailable" "$log" 2>/dev/null; then
        sleep 1
        break
      fi
      sleep 0.5
    done

    if ! kill -0 "$pid" 2>/dev/null; then
      echo "ERROR: vibezap daemon is not alive after startup" >&2
      cat "$log" >&2 || true
      exit 1
    fi

    kill -INT "$pid"
    rc=0
    for _ in $(seq 1 25); do
      if ! kill -0 "$pid" 2>/dev/null; then
        wait "$pid" || rc=$?
        break
      fi
      sleep 0.2
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
      echo "ERROR: vibezap daemon did not exit cleanly on SIGINT" >&2
      cat "$log" >&2 || true
      exit 1
    fi
    if [[ "$rc" -ne 0 ]]; then
      echo "ERROR: vibezap daemon exited with status $rc" >&2
      cat "$log" >&2 || true
      exit 1
    fi
    if grep -qE "panicked at|ASR init failed" "$log" 2>/dev/null; then
      echo "ERROR: Fatal error detected in headless smoke log" >&2
      cat "$log" >&2 || true
      exit 1
    fi
  ' _ "$BIN" "$SMOKE_LOG"

echo "[PASS] Headless dbus-run-session + Xvfb smoke check passed."
