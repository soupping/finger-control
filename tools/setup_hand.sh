#!/usr/bin/env bash
# Prepare the Linux MediaPipe single-finger tracking environment using uv.
# Downloads the official hand_landmarker.task (SHA-256 verified) and installs
# MediaPipe + OpenCV GUI into simulation/hand/.venv without altering system Python.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="$ROOT/hand_landmarker.task"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_SHA256="fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
VENV="$ROOT/simulation/hand/.venv"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required on Linux; install uv first." >&2
    exit 1
fi

verify_sha256() {
    local actual
    actual="$(sha256sum "$1" | awk '{print $1}')"
    [ "$actual" = "$2" ]
}

if [ -f "$MODEL" ]; then
    if ! verify_sha256 "$MODEL" "$MODEL_SHA256"; then
        echo "Checksum mismatch; existing model was not replaced: $MODEL" >&2
        exit 1
    fi
else
    tmp="$(mktemp "$ROOT/hand_landmarker.task.XXXXXX")"
    trap 'rm -f "$tmp"' EXIT
    curl --fail --location --output "$tmp" "$MODEL_URL"
    if ! verify_sha256 "$tmp" "$MODEL_SHA256"; then
        echo "Downloaded model checksum mismatch: $MODEL_URL" >&2
        exit 1
    fi
    mv "$tmp" "$MODEL"
    trap - EXIT
fi

uv venv --python 3.12 --clear "$VENV"
uv pip install --python "$VENV/bin/python" \
    "mediapipe==0.10.35" \
    "opencv-contrib-python>=4.11,<5" \
    "PySide6>=6.7,<7" \
    "mujoco==3.17.0" \
    "pin>=3,<5" \
    "numpy>=2,<3" \
    "scipy>=1.14,<2" \
    "trimesh>=4.6,<5"

echo "Ready. Example usage:"
echo "  $VENV/bin/python hand_tracking.py --source /dev/video0"
echo "  $VENV/bin/python hand_tracking.py --source /dev/video2 --simulate"
