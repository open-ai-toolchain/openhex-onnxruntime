#!/usr/bin/env bash
# Source this file to activate user-local OpenHex toolchain.
TOOLS="${OPENHEX_TOOLS_HOME:-$HOME/.local/openhex-tools}"
export PATH="$TOOLS/bin:$PATH"
export LD_LIBRARY_PATH="$TOOLS/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export CMAKE_ROOT="$TOOLS/usr/share/cmake-3.22"
export GIT_EXEC_PATH="$TOOLS/usr/lib/git-core"
export GIT_TEMPLATE_DIR="$TOOLS/usr/share/git-core/templates"
export ANDROID_NDK="${ANDROID_NDK:-$TOOLS/android-ndk-r27c}"
export ANDROID_SDK_ROOT="${ANDROID_SDK_ROOT:-$TOOLS/android-sdk}"
# User must provide local Qualcomm Hexagon SDK path (not vendored):
# export HEXAGON_SDK_ROOT=/path/to/HexagonSDK
