"""Select one finger by three left-right cycles; optionally drive MuJoCo."""

import argparse
from contextlib import ExitStack
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import monotonic_ns

from finger_selection import FingerSelector, HandObservation
from hand_simulation import FINGER_JOINTS, FingerMapper, TargetCommands


DEFAULT_SOURCE = "0"  # Change to "1", a video path, or a stream URL.
DEFAULT_MODEL = Path(__file__).with_name("hand_landmarker.task")
WINDOW_NAME = "MediaPipe Single Finger - R reselect / Q quit"
SIMULATION_DIR = Path(__file__).resolve().parent / "simulation"


def _sim_python():
    """Use the current interpreter when pinocchio is present, else Linux pixi."""
    if importlib.util.find_spec("pinocchio") is None:
        linux_pixi = SIMULATION_DIR / ".pixi/envs/default/bin/python"
        if linux_pixi.is_file():
            return str(linux_pixi)
    return sys.executable


class SimulationBridge:
    """Drain child output continuously; send only fresh, low-rate observations.

    No targets are buffered during simulator startup. The child retains its
    existing closed-loop controller; this bridge only uses its stdin protocol.
    """

    def __init__(self):
        self.ready = Event()
        self.commands = TargetCommands(hz=10.0)
        environment = dict(os.environ, PYTHONIOENCODING="utf-8")
        self.process = subprocess.Popen(
            [_sim_python(), "-u", "-m", "finger_sim.run", "--viewer",
             "--interactive", "--target-deg", "0", "0", "0", "0"],
            cwd=SIMULATION_DIR, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            bufsize=1, env=environment,
        )
        self.reader = Thread(target=self._drain_output, daemon=True)
        self.reader.start()
        # Queue a stop before the viewer's first control tick. Selection is
        # required even when the initial zero pose has estimator noise.
        self._send("stop")

    def _drain_output(self):
        for line in self.process.stdout:
            if line.strip() == "LOOP_READY":
                self.ready.set()
            # Keep draining even if a redirected console cannot display a line.
            try:
                print(line, end="", flush=True)
            except (OSError, UnicodeError):
                pass

    def _send(self, command):
        try:
            self.process.stdin.write(command + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError("Simulator input closed; see its diagnostics above.") from exc

    def update(self, target, now):
        status = self.process.poll()
        if status is not None:
            raise RuntimeError(f"Simulator exited (code {status}); see its diagnostics above.")
        if self.ready.is_set():
            command = self.commands.update(target, now)
            if command is not None:
                self._send(command)

    def close(self):
        try:
            if self.process.poll() is None:
                try:
                    self._send("stop\nquit")
                except RuntimeError:
                    pass
        finally:
            try:
                self.process.stdin.close()
            except OSError:
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.reader.join()
            self.process.stdout.close()


def hand_observations(result):
    """Keep full MediaPipe geometry internal to selection and palm coordinates."""
    observations = []
    for image_points, world_points, categories in zip(
        result.hand_landmarks, result.hand_world_landmarks, result.handedness
    ):
        if categories:
            observations.append(HandObservation(
                handedness=categories[0].category_name,
                image_landmarks=tuple((p.x, p.y, p.z) for p in image_points),
                world_landmarks=tuple((p.x, p.y, p.z) for p in world_points),
            ))
    return observations


def simulation_target(selection, mapper):
    """Only a locked, currently observed finger can produce motion targets."""
    if selection.state != "locked" or selection.observation is None:
        return None
    try:
        return mapper.from_landmarks(selection.observation.world_landmarks,
                                     selection.finger)
    except ValueError:
        return None


def write_selection(output, selection, timestamp_ms, target):
    """Export four selected/candidate points, never every hand in the image."""
    image_points = world_points = None
    if selection.observation is not None and selection.finger is not None:
        indices = FINGER_JOINTS[selection.finger]
        image_points = [selection.observation.image_landmarks[i] for i in indices]
        world_points = [selection.observation.world_landmarks[i] for i in indices]
    output.write(json.dumps({
        "schema": "single-finger-1",
        "timestamp_ms": timestamp_ms,
        "state": selection.state,
        "handedness": selection.handedness,
        "finger": selection.finger,
        "cycles": selection.cycles,
        "image_landmarks": image_points,
        "world_landmarks_m": world_points,
        "target_deg": target,
    }) + "\n")


def draw_selection(cv2, frame, selection, target):
    height, width = frame.shape[:2]
    tracked = selection.state == "locked" and target is not None
    color = (60, 210, 100) if tracked else (0, 210, 255)
    if selection.observation is not None and selection.finger is not None:
        landmarks = selection.observation.image_landmarks
        points = [(round(landmarks[i][0] * (width - 1)),
                   round(landmarks[i][1] * (height - 1)))
                  for i in FINGER_JOINTS[selection.finger]]
        for a, b in zip(points, points[1:]):
            cv2.line(frame, a, b, color, 3, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 5, color, -1, cv2.LINE_AA)
    if selection.state == "searching":
        text = "Extend ONE finger; wave left-right-left 3 times"
    elif selection.state == "waving":
        text = (f"SELECT {selection.handedness} {selection.finger}: "
                f"{selection.cycles}/3 full cycles")
    elif tracked:
        text = f"LOCKED {selection.handedness} {selection.finger}"
    else:
        text = "STOPPED: selected finger lost or invalid"
    panel_height = 90 if tracked else 64
    cv2.rectangle(frame, (0, 0), (width - 1, min(height - 1, panel_height)),
                  (24, 24, 24), -1)
    cv2.putText(frame, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.57, color, 2, cv2.LINE_AA)
    cv2.putText(frame, "R: reselect | Q/Esc: quit", (12, 53),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if tracked:
        cv2.putText(frame, "J1..J4 deg: " + " ".join(f"{v:.1f}" for v in target),
                    (12, 77), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE,
                        help="Camera index, local video path, or stream URL (default: %(default)s)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--jsonl", type=Path, help="New file for selected-finger data and selection state")
    parser.add_argument("--no-preview", action="store_true", help="Run without a preview window")
    parser.add_argument("--simulate", action="store_true",
                        help="Drive the MuJoCo viewer via stdin; simulation only, no serial")
    parser.add_argument("--hand", choices=("Left", "Right"), default=None,
                        help="Optional hand-side filter; otherwise choose either hand by waving")
    parser.add_argument("--max-frames", type=int,
                        help="Exit after this many input frames (positive integer)")
    parser.add_argument("--seconds", type=float,
                        help="Exit after this many wall-clock seconds (positive)")
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be positive and finite")
    if not args.model.is_file():
        parser.exit(1, f"Model file not found: {args.model}\n"
                    "Download the MediaPipe Hand Landmarker model bundle from\n"
                    "https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker#models\n"
                    "and save it as hand_landmarker.task beside this script, or pass --model PATH.\n")
    try:
        mapper = FingerMapper.from_scene(SIMULATION_DIR / "scene_config.json")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Cannot load simulation joint roles/bounds: {exc}\n")
    selector = FingerSelector(hand=args.hand)

    import cv2
    import mediapipe as mp

    source = int(args.source) if args.source.isdecimal() else args.source
    is_video_file = (isinstance(source, str) and "://" not in source
                     and not source.startswith("/dev/video")
                     and Path(source).is_file())
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=args.model.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )

    with ExitStack() as stack:
        backend = (cv2.CAP_DSHOW if sys.platform == "win32" and isinstance(source, int)
                   else cv2.CAP_ANY)
        capture = cv2.VideoCapture(source, backend)
        stack.callback(capture.release)
        if not capture.isOpened():
            parser.exit(1, f"Cannot open video source: {source}\n")
        landmarker = stack.enter_context(vision.HandLandmarker.create_from_options(options))
        output = stack.enter_context(args.jsonl.open("x", encoding="utf-8")) if args.jsonl else None
        bridge = SimulationBridge() if args.simulate else None
        if bridge is not None:
            stack.callback(bridge.close)
            print("Simulation only: extend ONE finger and wave left-right-left 3 times "
                  "to select; no motion before selection; tracking loss sends stop.",
                  flush=True)
        if not args.no_preview:
            stack.callback(cv2.destroyAllWindows)
        last_selection = None
        fps = capture.get(cv2.CAP_PROP_FPS) if is_video_file else 0.0
        frame_period_ms = 1000 / fps if math.isfinite(fps) and fps > 0 else 1000 / 30
        started_ns = monotonic_ns()
        frame_index = 0
        last_timestamp_ms = -1

        while True:
            if args.max_frames is not None and frame_index >= args.max_frames:
                break
            if args.seconds is not None and (monotonic_ns() - started_ns) / 1e9 >= args.seconds:
                break
            ok, frame = capture.read()
            if not ok:
                if frame_index == 0 or not is_video_file:
                    parser.exit(1, "Cannot read a frame from the video source.\n")
                break

            if is_video_file:
                video_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                if not math.isfinite(video_ms) or video_ms <= last_timestamp_ms:
                    video_ms = frame_index * frame_period_ms
                timestamp_ms = round(video_ms)
            else:
                timestamp_ms = (monotonic_ns() - started_ns) // 1_000_000
            timestamp_ms = max(last_timestamp_ms + 1, timestamp_ms)
            last_timestamp_ms = timestamp_ms
            frame_index += 1

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, timestamp_ms)
            selection = selector.update(hand_observations(result), timestamp_ms / 1000.0)
            target = simulation_target(selection, mapper)
            signature = (selection.state, selection.handedness, selection.finger,
                         selection.cycles)
            if signature != last_selection:
                print("FINGER_SELECTION " + json.dumps({
                    "state": selection.state, "handedness": selection.handedness,
                    "finger": selection.finger, "cycles": selection.cycles,
                }), flush=True)
                last_selection = signature
            if output is not None:
                write_selection(output, selection, timestamp_ms, target)
            if bridge is not None:
                bridge.update(target, monotonic_ns() / 1e9)

            if not args.no_preview:
                draw_selection(cv2, frame, selection, target)
                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("r"), ord("R")):
                    selector.reset()
                    if bridge is not None:
                        bridge.update(None, monotonic_ns() / 1e9)
                    last_selection = None
                if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError) as exc:
        raise SystemExit(f"Hand tracking failed: {exc}") from exc
