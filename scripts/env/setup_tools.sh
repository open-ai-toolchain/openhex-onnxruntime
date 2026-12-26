#!/usr/bin/env bash
# Install host build tools into ~/.local/openhex-tools without root privileges.
# This is the exact bootstrap used to prepare this Ubuntu 22.04 VM.
set -euo pipefail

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

echo "==> Installed tools in $TOOLS/bin"
echo "    Add to your shell rc: export PATH=\"$TOOLS/bin:\$PATH\""
echo "    Source env: source scripts/env/openhex_env.sh"
