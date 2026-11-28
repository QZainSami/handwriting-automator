#!/usr/bin/env bash
set -euo pipefail

# Cross-distro Linux launcher for Handwriting Automator (Fedora, Arch, Ubuntu, Debian, openSUSE)
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

# Prefer Wayland when available, seamlessly falling back to X11/XCB
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-wayland;xcb}"

if [[ -x "$DIR/.venv/bin/python" ]]; then
  exec "$DIR/.venv/bin/python" "$DIR/app.py" "$@"
elif command -v python3 >/dev/null 2>&1; then
  exec python3 "$DIR/app.py" "$@"
else
  echo "[Error] Python 3 not found. Download the AppImage or tar.gz release from GitHub Releases."
  exit 1
fi
