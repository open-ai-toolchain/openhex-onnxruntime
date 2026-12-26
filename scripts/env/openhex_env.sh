#!/usr/bin/env bash
# Source this file to activate user-local OpenHex toolchain.
TOOLS="${OPENHEX_TOOLS_HOME:-$HOME/.local/openhex-tools}"
export PATH="$HOME/.local/bin:$TOOLS/bin:$PATH"   # ~/.local/bin: cmake 3.30.5 (ORT requires >=3.26)
export LD_LIBRARY_PATH="$TOOLS/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export CMAKE_ROOT="$TOOLS/usr/share/cmake-3.22"
export GIT_EXEC_PATH="$TOOLS/usr/lib/git-core"
export GIT_TEMPLATE_DIR="$TOOLS/usr/share/git-core/templates"
export ANDROID_NDK="${ANDROID_NDK:-$TOOLS/android-ndk-r27c}"
export ANDROID_SDK_ROOT="${ANDROID_SDK_ROOT:-$TOOLS/android-sdk}"
# Hexagon SDK from snapdragon-toolchain/hexagon-sdk v6.7.0.0 (no Qualcomm login):
export HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$TOOLS/hexagon/6.7.0.0}"
export HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
# Qualcomm AI Runtime (QAIRT/QNN) SDK 2.53.0 for comparison columns A (native) and B (ORT+QNN EP).
# Auto-detect an existing extraction (fresh install first, legacy /home/qairt second).
if [ -z "${QNN_SDK_ROOT:-}" ]; then
  for _qnn in "$TOOLS/qairt/2.53.0.261127" \
              "$HOME/qairt/2.53.0.261127" \
              "/home/qairt/qairt/2.53.0.261127" \
              "/home/qairt/2.53.0.261127"; do
    if [ -d "$_qnn" ]; then QNN_SDK_ROOT="$_qnn"; break; fi
  done
  unset _qnn
fi
if [ -n "${QNN_SDK_ROOT:-}" ]; then
  export QNN_SDK_ROOT
  export QAIRT_SDK_ROOT="${QAIRT_SDK_ROOT:-$QNN_SDK_ROOT}"
  export ANDROID_NDK_ROOT="${ANDROID_NDK_ROOT:-$ANDROID_NDK}"
  if [ -d "$QNN_SDK_ROOT/bin/x86_64-linux-clang" ]; then
    case ":$PATH:" in *":$QNN_SDK_ROOT/bin/x86_64-linux-clang:"*) ;; *) export PATH="$QNN_SDK_ROOT/bin/x86_64-linux-clang:$PATH" ;; esac
    export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang:${LD_LIBRARY_PATH:-}"
    export PYTHONPATH="$QNN_SDK_ROOT/lib/python:$QNN_SDK_ROOT/benchmarks/QNN:${PYTHONPATH:-}"
  fi
fi
