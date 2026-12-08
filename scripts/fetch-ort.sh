#!/usr/bin/env bash
set -euo pipefail

ORT_VERSION="1.22.0"
ORT_ARCHIVE="onnxruntime-linux-x64-${ORT_VERSION}.tgz"
ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_ARCHIVE}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ORT_DIR="$ROOT_DIR/target/ort"
ORT_SO="$ORT_DIR/libonnxruntime.so"

if [[ -f "$ORT_SO" ]]; then
  exit 0
fi

mkdir -p "$ORT_DIR"
TMP_TGZ="$(mktemp "/tmp/ort-${ORT_VERSION}-XXXXXX.tgz")"
trap 'rm -f "$TMP_TGZ"' EXIT

echo "Downloading Microsoft ONNX Runtime v${ORT_VERSION} (manylinux_2_28)..."
curl -fL --retry 3 --connect-timeout 20 -o "$TMP_TGZ" "$ORT_URL"
tar -xzf "$TMP_TGZ" -C "$ORT_DIR" --strip-components=2 "onnxruntime-linux-x64-${ORT_VERSION}/lib/libonnxruntime.so.${ORT_VERSION}"
mv "$ORT_DIR/libonnxruntime.so.${ORT_VERSION}" "$ORT_SO"
chmod 0755 "$ORT_SO"
echo "Ready: $ORT_SO"
