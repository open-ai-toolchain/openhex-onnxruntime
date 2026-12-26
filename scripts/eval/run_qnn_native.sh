#!/usr/bin/env bash
# Column A (QNN native / QAIRT SDK direct run).
# Modes:
#   host   : qairt-net-run --use_cpu + qairt-throughput-net-run --backend cpu (conversion validation)
#   device : push QAIRT Android runtime + DLC to an adb device (SM8550/HTP v73) and run --use_htp
# Emits <name>_a-qnn-native.json (perf) and raw output tensors for accuracy.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env/openhex_env.sh"

NAME=""; SHAPE=""; DLC=""; MODE="host"; OUT_DIR="$ROOT/artifacts/local"
WARMUP=20; RUNS=200; DURATION=5; PERF_PROFILE="balanced"; SERIAL=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) NAME="$2"; shift 2 ;;
    --shape) SHAPE="$2"; shift 2 ;;
    --dlc) DLC="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --duration) DURATION="$2"; shift 2 ;;
    --perf-profile) PERF_PROFILE="$2"; shift 2 ;;
    --serial) SERIAL="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done
: "${NAME:?--name required}"; : "${SHAPE:?--shape required}"
DLC="${DLC:-$ROOT/artifacts/qnn_models/$NAME.dlc}"
[[ -f "$DLC" ]] || { echo "DLC not found: $DLC (run convert_qnn_models.sh)" >&2; exit 1; }
: "${QNN_SDK_ROOT:?QAIRT SDK not configured; source scripts/env/openhex_env.sh}"
mkdir -p "$OUT_DIR"
# QAIRT input_list is space-separated: host runtime files must live in a path without spaces.
HOST_WORK="/tmp/opencode/openhex_qnn_host/$NAME"
mkdir -p "$HOST_WORK"
RAW_PATH="$HOST_WORK/input0.raw"
LIST_PATH="$HOST_WORK/input_list.txt"

# Deterministic raw input, identical to openhex_runner::MakeDeterministicInput.
python3 - "$SHAPE" "$RAW_PATH" "$LIST_PATH" <<'PY'
import struct, sys
shape = [int(x) for x in sys.argv[1].replace('x', ',').split(',') if x]
raw_path, list_path = sys.argv[2], sys.argv[3]
n = 1
for d in shape: n *= d
data = [((i * 1103515245 + 12345) & 0x7fffffff) / 2147483648.0 for i in range(n)]
with open(raw_path, 'wb') as f:
    f.write(struct.pack(f'<{n}f', *data))
with open(list_path, 'w') as f:
    f.write(raw_path + '\n')
print(f"input {shape} -> {raw_path} ({n} floats)")
PY
cp "$RAW_PATH" "$OUT_DIR/${NAME}_input0.raw"

if [[ "$MODE" == "host" ]]; then
  QNN_OUT="$HOST_WORK/qnn_out"
  rm -rf "$QNN_OUT"
  qairt-net-run --input_dlc "$DLC" --use_cpu --input_list "$LIST_PATH" \
    --output_dir "$QNN_OUT" > "$OUT_DIR/${NAME}_a-qnn-native.log" 2>&1
  # Copy first raw output tensor for accuracy comparisons.
  first_out="$(find "$QNN_OUT" -name '*.raw' | sort | head -1 || true)"
  [[ -n "$first_out" ]] && cp "$first_out" "$OUT_DIR/${NAME}_a-qnn-native.bin"
  TNR_OUT="$HOST_WORK/throughput"
  rm -rf "$TNR_OUT"
  qairt-throughput-net-run --input_dlc "$DLC" --backend cpu \
    --perf_profile "$PERF_PROFILE" --duration_sec "$DURATION" --warmup "$WARMUP" \
    --input_list "$LIST_PATH" --output_dir "$TNR_OUT" \
    > "$OUT_DIR/${NAME}_a-qnn-native_throughput.log" 2>&1
  REPORT="$TNR_OUT/qairt_tnr_report.json"

  python3 - "$REPORT" "$OUT_DIR/${NAME}_a-qnn-native.json" "$NAME" "$WARMUP" "$RUNS" "qnn-cpu-host" <<'PY'
import json, sys
rep, out, name, warmup, runs, backend = sys.argv[1:7]
d = json.load(open(rep))
inst = d['instances'][0]
lat = inst.get('execution_latency_ms', {})
row = {
    "ep": "a-qnn-native", "backend": backend, "model": name,
    "warmup_runs": int(warmup), "measured_runs": int(inst.get('iterations', 0)),
    "load_ms": round(inst.get('timers_sec', {}).get('build', 0) * 1000.0, 3),
    "latency_mean_ms": lat.get('mean', ""),
    "latency_min_ms": lat.get('min', ""),
    "latency_max_ms": lat.get('max', ""),
    "latency_p50_ms": "", "latency_p90_ms": "", "latency_p95_ms": "", "latency_p99_ms": "",
    "throughput_fps": inst.get('infps', ""),
    "notes": "A=QAIRT qairt-throughput-net-run; only min/mean/max latency exposed by tool",
    "raw_report": rep,
}
json.dump(row, open(out, 'w'), indent=2)
print(json.dumps(row, indent=2))
PY
  echo "A (host CPU) done: $OUT_DIR/${NAME}_a-qnn-native.json"
  exit 0
fi

# ---------------- device mode (SM8550 / HTP v73) ----------------
[[ "$MODE" == "device" ]] || { echo "Unknown --mode $MODE (host|device)" >&2; exit 2; }
ADB_ARGS=()
[[ -n "$SERIAL" ]] && ADB_ARGS=(-s "$SERIAL")
adb "${ADB_ARGS[@]}" get-state >/dev/null 2>&1 || { echo "No adb device connected" >&2; exit 1; }
DEV=/data/local/tmp/openhex/qnn
DEV_LIB="$DEV/lib"; DEV_SKEL="$DEV/skel"; DEV_RUN="$DEV/runs/$NAME"
adb "${ADB_ARGS[@]}" shell "rm -rf $DEV_RUN; mkdir -p $DEV_LIB $DEV_SKEL $DEV_RUN"

# Runtime (only re-pushed if missing).
if ! adb "${ADB_ARGS[@]}" shell "[ -f $DEV/qairt-net-run ]" ; then
  adb "${ADB_ARGS[@]}" push "$QNN_SDK_ROOT/bin/aarch64-android/qairt-net-run" "$DEV/qairt-net-run" >/dev/null
  adb "${ADB_ARGS[@]}" push "$QNN_SDK_ROOT/bin/aarch64-android/qairt-throughput-net-run" "$DEV/qairt-throughput-net-run" >/dev/null
  for f in libQairtHtp.so libQairtHtpPrepare.so libQairtHtpV73Stub.so libQairtHtpBackendExtensions.so \
           libQairtSystem.so libQairtCpu.so libQairtCpuBackendExtensions.so; do
    [[ -f "$QNN_SDK_ROOT/lib/aarch64-android/$f" ]] && adb "${ADB_ARGS[@]}" push "$QNN_SDK_ROOT/lib/aarch64-android/$f" "$DEV_LIB/" >/dev/null
  done
  for f in libQairtHtpV73Skel.so libQairtHtpV73.so libQairtHtpBackendExtensions.so libqairthtpv73.cat \
           libQairtNetRunDirectV73Skel.so libQairtSystem.so; do
    [[ -f "$QNN_SDK_ROOT/lib/hexagon-v73/unsigned/$f" ]] && adb "${ADB_ARGS[@]}" push "$QNN_SDK_ROOT/lib/hexagon-v73/unsigned/$f" "$DEV_SKEL/" >/dev/null
  done
fi

adb "${ADB_ARGS[@]}" push "$DLC" "$DEV_RUN/model.dlc" >/dev/null
adb "${ADB_ARGS[@]}" push "$RAW_PATH" "$DEV_RUN/input0.raw" >/dev/null
echo "$DEV_RUN/input0.raw" > "$OUT_DIR/${NAME}_input_list_device.txt"
adb "${ADB_ARGS[@]}" push "$OUT_DIR/${NAME}_input_list_device.txt" "$DEV_RUN/input_list.txt" >/dev/null

RUN_ENV="LD_LIBRARY_PATH=$DEV_LIB ADSP_LIBRARY_PATH=\"$DEV_SKEL;$DEV_LIB;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp\""
adb "${ADB_ARGS[@]}" shell "cd $DEV_RUN && $RUN_ENV $DEV/qairt-net-run --input_dlc $DEV_RUN/model.dlc --use_htp --perf_profile $PERF_PROFILE --input_list $DEV_RUN/input_list.txt --output_dir $DEV_RUN/out > $DEV_RUN/run.log 2>&1"
adb "${ADB_ARGS[@]}" shell "cd $DEV_RUN && $RUN_ENV $DEV/qairt-throughput-net-run --input_dlc $DEV_RUN/model.dlc --backend htp --perf_profile $PERF_PROFILE --duration_sec $DURATION --warmup $WARMUP --input_list $DEV_RUN/input_list.txt --output_dir $DEV_RUN/tnr > $DEV_RUN/tnr.log 2>&1"
adb "${ADB_ARGS[@]}" pull "$DEV_RUN/out" "$OUT_DIR/qnn_${NAME}_device_out" >/dev/null
adb "${ADB_ARGS[@]}" pull "$DEV_RUN/tnr/qairt_tnr_report.json" "$OUT_DIR/${NAME}_a-qnn-native_device_report.json" >/dev/null
adb "${ADB_ARGS[@]}" pull "$DEV_RUN/run.log" "$OUT_DIR/${NAME}_a-qnn-native.log" >/dev/null
python3 - "$OUT_DIR/${NAME}_a-qnn-native_device_report.json" "$OUT_DIR/${NAME}_a-qnn-native.json" "$NAME" "$WARMUP" "$RUNS" <<'PY'
import json, sys
rep, out, name, warmup, runs = sys.argv[1:6]
d = json.load(open(rep)); inst = d['instances'][0]; lat = inst.get('execution_latency_ms', {})
row = {"ep": "a-qnn-native", "backend": "qnn-htp-device", "model": name,
       "warmup_runs": int(warmup), "measured_runs": int(inst.get('iterations', 0)),
       "load_ms": round(inst.get('timers_sec', {}).get('build', 0) * 1000.0, 3),
       "latency_mean_ms": lat.get('mean', ""), "latency_min_ms": lat.get('min', ""),
       "latency_max_ms": lat.get('max', ""), "throughput_fps": inst.get('infps', ""),
       "latency_p50_ms": "", "latency_p90_ms": "", "latency_p95_ms": "", "latency_p99_ms": "",
       "notes": "A=QAIRT qairt-throughput-net-run on device HTP v73",
       "raw_report": rep}
json.dump(row, open(out, 'w'), indent=2); print(json.dumps(row, indent=2))
PY
echo "A (device HTP) done: $OUT_DIR/${NAME}_a-qnn-native.json"
