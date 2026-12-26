#!/usr/bin/env bash
# Package an Android arm64 ORT shared-library build (B: QNN EP, C: OpenHex EP, D: CPU)
# into a self-contained dist folder, and optionally cross-build OpenHex CLI runners against it.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env/openhex_env.sh"

MODE="qnn"; BUILD_DIR=""; OUT=""; BUILD_RUNNERS=1; API=31
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --ort-build-dir) BUILD_DIR="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --no-runners) BUILD_RUNNERS=0; shift ;;
    --api) API="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done
case "$MODE" in
  qnn) SRC="$HOME/openhex-src/onnxruntime"; BUILD_DIR="${BUILD_DIR:-$HOME/openhex-src/builds/ort-qnn-android}" ;;
  openhex) SRC="$HOME/openhex-src/onnxruntime-openhex"; BUILD_DIR="${BUILD_DIR:-$HOME/openhex-src/builds/ort-openhex-android}" ;;
  cpu) SRC="$HOME/openhex-src/onnxruntime"; BUILD_DIR="${BUILD_DIR:-$HOME/openhex-src/builds/ort-cpu-android}" ;;
  *) echo "--mode must be qnn|openhex|cpu" >&2; exit 2 ;;
esac
OUT="${OUT:-$ROOT/dist/ort-${MODE}-android-arm64}"
rm -rf "$OUT"
mkdir -p "$OUT/bin" "$OUT/lib" "$OUT/include" "$OUT/configs" "$OUT/scripts"

LIB="$(find "$BUILD_DIR" -maxdepth 3 -name 'libonnxruntime.so*' \( -type f -o -type l \) | sort | head -1 || true)"
[[ -n "$LIB" ]] || { echo "libonnxruntime.so not found under $BUILD_DIR (build first)" >&2; exit 1; }
cp -L "$LIB" "$OUT/lib/libonnxruntime.so"
cp -f "$SRC"/include/onnxruntime/core/session/*.h "$OUT/include/" 2>/dev/null || true
cp -f "$ROOT"/benchmarks/configs/*.yaml "$OUT/configs/"
cp -f "$ROOT"/scripts/eval/*.sh "$ROOT"/scripts/eval/*.py "$OUT/scripts/" 2>/dev/null || true
# Runners link openhex_ep which links the Hexagon fastrpc client library.
# Do NOT ship the Hexagon SDK's host/stub libcdsprpc.so in lib/ (it shadows the device's
# /vendor/lib64/libcdsprpc.so and breaks QNN HTP unsigned-PD creation). Keep it only for
# reference under hexagon/; device runtime resolves the system library.
if [[ -f "$HEXAGON_SDK_ROOT/ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so" ]]; then
  mkdir -p "$OUT/hexagon"
  cp -f "$HEXAGON_SDK_ROOT/ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so" "$OUT/hexagon/libcdsprpc.so"
fi

if [[ "$MODE" == "openhex" ]]; then
  HTP_LIB="${OPENHEX_HTP_LIB:-$ROOT/build/htp/libopenhex-htp-v73.so}"
  if [[ ! -f "$HTP_LIB" ]]; then
    "$ROOT/scripts/build/build_htp_dsp.sh"
  fi
  mkdir -p "$OUT/htp"
  cp -f "$HTP_LIB" "$OUT/htp/libopenhex-htp-v73.so"
fi

if [[ "$MODE" == "qnn" ]]; then
  : "${QNN_SDK_ROOT:?QAIRT SDK not configured}"
  mkdir -p "$OUT/qnn/lib" "$OUT/qnn/skel"
  for f in libQnnHtp.so libQnnHtpPrepare.so libQnnHtpV73Stub.so libQnnHtpBackendExtensions.so \
           libQnnSystem.so libQnnCpu.so libQairtHtp.so libQairtHtpPrepare.so libQairtHtpV73Stub.so \
           libQairtHtpBackendExtensions.so libQairtSystem.so libQairtCpu.so; do
    [[ -f "$QNN_SDK_ROOT/lib/aarch64-android/$f" ]] && cp -f "$QNN_SDK_ROOT/lib/aarch64-android/$f" "$OUT/qnn/lib/"
  done
  for f in libQnnHtpV73Skel.so libqnnhtpv73.cat libQnnHtpV73.so libQnnHtpNetRunExtensions.so \
           libQnnSystem.so libQairtHtpV73Skel.so libqairthtpv73.cat libQairtHtpV73.so; do
    [[ -f "$QNN_SDK_ROOT/lib/hexagon-v73/unsigned/$f" ]] && cp -f "$QNN_SDK_ROOT/lib/hexagon-v73/unsigned/$f" "$OUT/qnn/skel/"
  done
fi

if [[ "$BUILD_RUNNERS" == "1" && -f "$ANDROID_NDK/build/cmake/android.toolchain.cmake" ]]; then
  RB="$ROOT/build/android-ort-${MODE}-runner"
  cmake -S "$ROOT" -B "$RB" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-${API} -DANDROID_API_LEVEL=${API} \
    -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" -DORT_ROOT="$OUT" \
    -DOPENHEX_BUILD_RUNNER=ON -DOPENHEX_BUILD_TESTS=OFF -DOPENHEX_WITH_ORT_INTERNAL=OFF \
    -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "$RB" -j 6
  cp -f "$RB"/openhex_run "$RB"/openhex_bench "$OUT/bin/"
fi

chmod 755 "$OUT"/bin/* "$OUT"/lib/* 2>/dev/null || true
cat > "$OUT/README.md" <<EOF
# OpenHex ONNX Runtime — Android arm64 dist (${MODE})

- \`lib/libonnxruntime.so\` — ONNX Runtime shared library (${MODE} EP build)
- \`include/\` — public ORT C/C++ headers
- \`bin/openhex_run\`, \`bin/openhex_bench\` — command-line runners
- \`configs/\` — model configs; \`scripts/\` — host eval scripts
$([[ "$MODE" == "qnn" ]] && echo '- `qnn/lib/`, `qnn/skel/` — QAIRT runtime libraries and HTP v73 skel (push to device; set LD_LIBRARY_PATH/ADSP_LIBRARY_PATH)')
$([[ "$MODE" == "openhex" ]] && echo '- `htp/libopenhex-htp-v73.so` — direct-HTP FastRPC DSP library; push to `/data/local/tmp/openhex/ort-openhex/htp/`')
EOF
echo "Packaged $MODE -> $OUT"
ls -lh "$OUT/lib" "$OUT/bin" 2>/dev/null || true
