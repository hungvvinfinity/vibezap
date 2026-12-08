#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

VERSION="$(awk -F'"' '/^version[[:space:]]*=/ { print $2; exit }' Cargo.toml)"
if [[ -z "$VERSION" ]]; then
  echo "Error: Could not read package version from Cargo.toml" >&2
  exit 1
fi

"$ROOT_DIR/scripts/fetch-ort.sh"

echo "Building voxtype v${VERSION} (release)..."
cargo build --release --locked

STAGING_DIR="target/deb-staging"
DEB_PATH="target/voxtype_${VERSION}_amd64.deb"

rm -rf "$STAGING_DIR"
mkdir -p \
  "$STAGING_DIR/DEBIAN" \
  "$STAGING_DIR/usr/bin" \
  "$STAGING_DIR/usr/lib/voxtype" \
  "$STAGING_DIR/usr/share/applications" \
  "$STAGING_DIR/usr/share/icons/hicolor/scalable/apps" \
  "$STAGING_DIR/lib/udev/rules.d"

install -m 0755 "target/release/voxtype" "$STAGING_DIR/usr/bin/voxtype"
install -m 0755 "target/ort/libonnxruntime.so" "$STAGING_DIR/usr/lib/voxtype/libonnxruntime.so"
install -m 0644 "packaging/deb/voxtype.desktop" "$STAGING_DIR/usr/share/applications/voxtype.desktop"
install -m 0644 "packaging/deb/voxtype.svg" "$STAGING_DIR/usr/share/icons/hicolor/scalable/apps/voxtype.svg"
install -m 0644 "packaging/deb/60-voxtype-uinput.rules" "$STAGING_DIR/lib/udev/rules.d/60-voxtype-uinput.rules"
install -m 0755 "packaging/deb/postinst" "$STAGING_DIR/DEBIAN/postinst"
install -m 0755 "packaging/deb/postrm" "$STAGING_DIR/DEBIAN/postrm"
find "$STAGING_DIR" -type d -exec chmod 0755 {} +

INSTALLED_SIZE="$(du -sk "$STAGING_DIR" | awk '{print $1}')"

cat > "$STAGING_DIR/DEBIAN/control" <<EOF
Package: voxtype
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: amd64
Maintainer: VoxType Contributors <noreply@github.com>
Installed-Size: ${INSTALLED_SIZE}
Depends: libc6, libgcc-s1, libstdc++6, libasound2t64 | libasound2, libnotify-bin, zenity, pkexec | policykit-1, xdg-utils, acl
Recommends: wl-clipboard, xclip, xdotool, pipewire-pulse | pulseaudio
Description: Lightweight CPU-only Vietnamese & English voice typing app for Linux
 VoxType provides fast, offline CPU-only Vietnamese and English speech-to-text
 voice typing with global hotkey support and uinput text injection.
EOF

dpkg-deb -Zxz --build --root-owner-group "$STAGING_DIR" "$DEB_PATH"
echo "Built $DEB_PATH"
