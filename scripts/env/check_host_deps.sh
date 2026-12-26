#!/usr/bin/env bash
# Check host prerequisites for OpenHex v0.1 development.
set -uo pipefail

fail=0
need() {
  if command -v "$1" >/dev/null 2>&1; then
    printf "OK   %-18s %s\n" "$1" "$(command -v "$1")"
  else
    printf "MISS %-18s (run scripts/env/setup_tools.sh)\n" "$1"
    fail=1
  fi
}

for tool in git cmake ninja python3 adb; do need "$tool"; done

for var in ANDROID_NDK HEXAGON_SDK_ROOT QNN_SDK_ROOT ORT_ROOT; do
  val="${!var:-}"
  if [ -n "$val" ] && [ -d "$val" ]; then
    printf "OK   %-18s %s\n" "$var" "$val"
  else
    printf "MISS %-18s (set in environment)\n" "$var"
    fail=1
  fi
done

if command -v adb >/dev/null 2>&1; then
  printf "INFO adb devices:\n"
  adb devices | tail -n +2 || true
fi

exit "$fail"
