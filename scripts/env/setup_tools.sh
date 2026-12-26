#!/usr/bin/env bash
# Install host build tools into ~/.local/openhex-tools without root privileges.
# This is the exact bootstrap used to prepare this Ubuntu 22.04 VM.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TOOLS="${OPENHEX_TOOLS_HOME:-$HOME/.local/openhex-tools}"
CACHE="${OPENHEX_TOOLS_CACHE:-/tmp/opencode/apt}"
mkdir -p "$TOOLS/bin" "$CACHE"

export PATH="$TOOLS/bin:$PATH"

if ! command -v git >/dev/null 2>&1; then
  echo "==> Downloading Ubuntu .deb packages (no sudo required)"
  (cd "$CACHE" && apt-get download git cmake cmake-data libjsoncpp25 librhash0 libuv1 ninja-build)
  for f in "$CACHE"/*.deb; do
    dpkg -x "$f" "$TOOLS"
  done
  for b in git cmake ctest cpack ninja; do
    ln -sf "$TOOLS/usr/bin/$b" "$TOOLS/bin/$b"
  done
  ln -sfn "$TOOLS/usr/share/cmake" "$TOOLS/usr/share/cmake-3.22"
fi

echo "==> Installing Google platform-tools (adb)"
curl_available=0
if command -v curl >/dev/null 2>&1; then curl_available=1; fi
if [ "$curl_available" -eq 1 ]; then
  curl -fsSL https://dl.google.com/android/repository/platform-tools-latest-linux.zip -o /tmp/opencode/platform-tools.zip
else
  python3 -c "import urllib.request; urllib.request.urlretrieve('https://dl.google.com/android/repository/platform-tools-latest-linux.zip','/tmp/opencode/platform-tools.zip')"
fi
unzip -q -o /tmp/opencode/platform-tools.zip -d "$TOOLS/android-sdk"
ln -sf "$TOOLS/android-sdk/platform-tools/adb" "$TOOLS/bin/adb"

if [[ "${1:-}" == "--with-hexagon-sdk" ]]; then
  SDK_VER="6.7.0.0"
  SDK_TAR="/tmp/opencode/hexagon-sdk-v${SDK_VER}-amd64-lnx.tar.xz"
  SDK_URL="https://github.com/snapdragon-toolchain/hexagon-sdk/releases/download/v${SDK_VER}/hexagon-sdk-v${SDK_VER}-amd64-lnx.tar.xz"
  if [ ! -d "$TOOLS/hexagon/$SDK_VER" ]; then
    echo "==> Downloading repackaged Hexagon SDK $SDK_VER (~707 MB)"
    python3 "$ROOT/scripts/env/parallel_download.py" "$SDK_URL" "$SDK_TAR" --connections 16 --chunk-mb 4
    mkdir -p "$TOOLS/hexagon"
    tar -xJf "$SDK_TAR" -C "$TOOLS/hexagon"
  fi
fi

echo "==> Installed tools in $TOOLS/bin"
echo "    Add to your shell rc: export PATH=\"$TOOLS/bin:\$PATH\""
echo "    Source env: source scripts/env/openhex_env.sh"
