#!/usr/bin/env sh
# Zero-Toolchain One-Line Installer for bitnet-tryte (Linux x86_64/aarch64 & macOS Apple Silicon)
# Usage: curl -fsSL https://raw.githubusercontent.com/Blobicue/bitnet-tryte/main/install.sh | sh
set -eu

OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS" in
  Linux)  OS_TAG="linux" ;;
  Darwin) OS_TAG="macos" ;;
  *) echo "Unsupported OS: $OS (use install.ps1 on Windows)" >&2; exit 1 ;;
esac
case "$ARCH" in
  x86_64|amd64) ARCH_TAG="x86_64" ;;
  arm64|aarch64) ARCH_TAG="aarch64" ;;
  *) echo "Unsupported CPU architecture: $ARCH" >&2; exit 1 ;;
esac

echo "=== bitnet-tryte Installer ($OS_TAG-$ARCH_TAG) ==="
TAG="$(curl -fsSL https://api.github.com/repos/Blobicue/bitnet-tryte/releases/latest | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n 1)"
if [ -z "$TAG" ]; then
  echo "Failed to resolve latest release tag from GitHub." >&2
  exit 1
fi

ASSET="bitnet-tryte-${TAG}-${OS_TAG}-${ARCH_TAG}.tar.gz"
URL="https://github.com/Blobicue/bitnet-tryte/releases/download/${TAG}/${ASSET}"
INSTALL_DIR="${HOME}/.local/bin"
mkdir -p "$INSTALL_DIR"

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT
echo "Downloading ${ASSET}..."
curl -fsSL "$URL" -o "${TMPDIR}/${ASSET}"
tar -xzf "${TMPDIR}/${ASSET}" -C "$TMPDIR"
BIN="$(find "$TMPDIR" -name bitnet-tryte -type f | head -n 1)"
if [ -z "$BIN" ]; then
  echo "bitnet-tryte binary not found inside ${ASSET}" >&2
  exit 1
fi
chmod +x "$BIN"
mv "$BIN" "${INSTALL_DIR}/bitnet-tryte"

echo ""
echo "Installed bitnet-tryte ${TAG} -> ${INSTALL_DIR}/bitnet-tryte"
case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *) echo "Add to PATH: export PATH=\"\$HOME/.local/bin:\$PATH\"" ;;
esac
echo ""
"${INSTALL_DIR}/bitnet-tryte" doctor
