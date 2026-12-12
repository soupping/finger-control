#!/usr/bin/env bash
# Stream an ADB-connected Android phone camera into a v4l2loopback device
# (/dev/video2 by default) using scrcpy, and optionally launch hand_tracking.py.
#
# Usage:
#   ./tools/phone_cam.sh                         # keep /dev/video2 streaming (Ctrl-C to stop)
#   ./tools/phone_cam.sh --track                 # stream + run hand_tracking.py preview
#   ./tools/phone_cam.sh --track --simulate      # stream + run hand_tracking.py + MuJoCo viewer
#
# Environment overrides:
#   VIDEO_DEV=/dev/video2  CAMERA_ID=0  CAMERA_SIZE=1280x720  CAMERA_FPS=30
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VIDEO_DEV="${VIDEO_DEV:-/dev/video2}"
CAMERA_ID="${CAMERA_ID:-0}"
CAMERA_SIZE="${CAMERA_SIZE:-1280x720}"
CAMERA_FPS="${CAMERA_FPS:-30}"
VENV_PY="$ROOT/simulation/hand/.venv/bin/python"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
fi

for cmd in adb scrcpy; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "ERROR: '$cmd' not found. Install: sudo pacman -S scrcpy android-tools v4l2loopback-dkms linux-headers" >&2
        exit 1
    fi
done

if [[ ! -e "$VIDEO_DEV" ]]; then
    DEV_NR="${VIDEO_DEV#/dev/video}"
    echo "ERROR: $VIDEO_DEV does not exist." >&2
    echo "Load v4l2loopback first:" >&2
    echo "  sudo modprobe v4l2loopback video_nr=${DEV_NR} card_label=\"PhoneCam\" exclusive_caps=1" >&2
    exit 1
fi

if ! adb get-state >/dev/null 2>&1; then
    echo "ERROR: No authorized ADB device found. Check USB cable / USB debugging." >&2
    adb devices -l >&2 || true
    exit 1
fi

SCRCPY_CMD=(
    scrcpy
    --video-source=camera
    "--camera-id=${CAMERA_ID}"
    "--camera-size=${CAMERA_SIZE}"
    "--camera-fps=${CAMERA_FPS}"
    --no-audio
    --no-playback
    "--v4l2-sink=${VIDEO_DEV}"
)

if [[ "${1:-}" != "--track" ]]; then
    echo "Streaming phone camera ${CAMERA_ID} (${CAMERA_SIZE}@${CAMERA_FPS}) -> ${VIDEO_DEV} (Ctrl-C to stop)"
    exec "${SCRCPY_CMD[@]}" "$@"
fi

shift
if [[ ! -x "$VENV_PY" ]]; then
    echo "ERROR: $VENV_PY not found. Run ./tools/setup_hand.sh first." >&2
    exit 1
fi

LOG_FILE="$(mktemp -t phone_cam_scrcpy.XXXXXX.log)"
"${SCRCPY_CMD[@]}" >"$LOG_FILE" 2>&1 &
SCRCPY_PID=$!

cleanup() {
    kill "$SCRCPY_PID" 2>/dev/null || true
    wait "$SCRCPY_PID" 2>/dev/null || true
    rm -f "$LOG_FILE"
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 40); do
    if ! kill -0 "$SCRCPY_PID" 2>/dev/null; then
        echo "ERROR: scrcpy exited early:" >&2
        cat "$LOG_FILE" >&2
        exit 1
    fi
    if grep -q "Using camera" "$LOG_FILE" 2>/dev/null; then
        sleep 0.5
        break
    fi
    sleep 0.2
done

echo "Phone camera ready on ${VIDEO_DEV} -> launching hand_tracking.py"
"$VENV_PY" "$ROOT/hand_tracking.py" --source "$VIDEO_DEV" "$@"
