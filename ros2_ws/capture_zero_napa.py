#!/usr/bin/env python3
"""Capture a stationary four-joint zero with the NAPA detector and install it.

This is the NAPA counterpart of capture_j2_zero.py. It captures all five tags
and all four IMUs, solves each tag pose from the same camera intrinsics used by
the controllers, and writes the four zero.json files plus the manifest source
metadata. The old files are copied to <out>/backup first.

Run with --apply only while the finger is stationary and the motors are
disarmed. Without --apply it captures and reports, but does not write.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import rclpy

import capture_j2_zero as capture

IDS = range(5)
CHANNELS = {f"link{i}": i for i in range(1, 5)}


def load(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", type=Path,
                        default=Path("calibration/2026-11-30"),
                        help="calibration directory to update")
    parser.add_argument("--out", type=Path, required=True,
                        help="new result directory; must not exist")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--apply", action="store_true",
                        help="write zero.json files and manifest")
    args = parser.parse_args()
    ref = args.ref
    if args.out.exists():
        parser.error(f"--out already exists: {args.out}")

    old = {j: load(ref / f"j{j}" / "zero.json") for j in range(1, 5)}
    manifest = load(ref / "manifest.json")
    sizes = {}
    for j in (1, 3, 4):
        for tag, row in old[j]["tags"].items():
            sizes[int(tag)] = float(row["black_side_m"])
    for tag, value in old[2]["vision"]["black_side_m"].items():
        sizes[int(tag)] = float(value)
    if set(sizes) != set(IDS):
        raise SystemExit(f"tag sizes are incomplete: {sorted(sizes)}")

    capture.IDS = IDS
    capture.CHANNELS = CHANNELS
    rclpy.init(args=[])
    node = capture.Capture(old[1]["camera"])
    try:
        end = time.monotonic() + args.seconds
        while time.monotonic() < end and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.05)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

    if not node.armed or any(node.armed) or not node.fault or any(node.fault):
        raise SystemExit("motor disarm/fault-free status was not confirmed throughout capture")
    stamps = sorted(node.frames.keys() & node.infos)
    if stamps:
        cutoff = stamps[-1] - 2_500_000_000
        stamps = [stamp for stamp in stamps if stamp >= cutoff]
    if (len(stamps) < 12 or stamps[-1] - stamps[0] < 1_500_000_000
            or time.time_ns() - stamps[-1] > 650_000_000):
        raise SystemExit("need a current, sustained window of paired tag frames")

    frames = [dict(stamp_ns=stamp, tags=node.frames[stamp]) for stamp in stamps]
    k = np.asarray(old[1]["camera"]["p"], dtype=float).reshape(3, 4)[:, :3].copy()
    pixels = {i: np.asarray([frame["tags"][i]["corners_px"] for frame in frames])
              for i in IDS}
    med = {i: np.median(pixels[i], axis=0) for i in IDS}
    noise = {i: float(np.quantile(np.linalg.norm(pixels[i] - med[i], axis=-1), .95))
             for i in IDS}
    if max(noise.values()) > 2.0:
        raise SystemExit(f"tags moved or were unstable: corner p95 {noise!r}")
    solutions = {i: capture.poses(med[i], sizes[i], k) for i in IDS}
    if not all(solutions.values()):
        raise SystemExit("could not solve a positive-depth pose for every tag")
    transforms = {i: solutions[i][0][1] for i in IDS}
    errors = {i: solutions[i][0][0] for i in IDS}
    relative = {i: np.linalg.solve(transforms[0], transforms[i]) for i in IDS}
    j2_relative = np.linalg.solve(transforms[1], transforms[2])

    imu = {}
    for link, channel in sorted(CHANNELS.items()):
        rows = [row for stamp, row in sorted(node.imu[link].items())
                if stamps[0] <= row["receipt_ns"] <= stamps[-1]]
        if len(rows) < 100:
            raise SystemExit(f"not enough {link} IMU samples")
        vectors = np.asarray([(row["gyro_rad_s"], row["accel_m_s2"]) for row in rows])
        bias, gravity = np.median(vectors, axis=0)
        gyro_noise, accel_noise = np.quantile(
            np.linalg.norm(vectors - [bias, gravity], axis=-1), .95, axis=0)
        if (not np.isfinite(vectors).all() or gyro_noise > .035
                or np.linalg.norm(bias) > .12 or accel_noise > .60
                or not 8. <= np.linalg.norm(gravity) <= 11.5):
            raise SystemExit(f"{link} IMU is not stationary or plausible")
        imu[link] = dict(channel=channel, bias=bias, gravity=gravity,
                         gyro_noise=float(gyro_noise),
                         accel_noise=float(accel_noise), samples=len(rows))

    args.out.mkdir(parents=True, exist_ok=False)
    raw_path = args.out / "raw.json"
    raw = {
        "schema": "finger-napa-synchronized-stationary-capture/1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "detector": "napa 0.6.2 min_tag_px=20 threads=4",
        "frames": frames,
        "imu": {link: {str(stamp): row for stamp, row in node.imu[link].items()
                       if stamps[0] <= row["receipt_ns"] <= stamps[-1]}
                for link in CHANNELS},
        "armed": node.armed,
        "fault": node.fault,
        "computed": {
            "median_corners_px": {str(i): med[i].tolist() for i in IDS},
            "corner_residual_p95_px": {str(i): noise[i] for i in IDS},
            "reprojection_rmse_px": {str(i): errors[i] for i in IDS},
            "T_camera_from_tag": {str(i): transforms[i].tolist() for i in IDS},
            "T_id0_from_tag": {str(i): relative[i].tolist() for i in IDS},
            "T_ID1_from_ID2": j2_relative.tolist(),
        },
    }
    raw_path.write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n")
    digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    try:
        source_path = str(raw_path.relative_to("/ws"))
    except ValueError:
        source_path = str(raw_path)
    source = {
        "path": source_path,
        "sha256": digest,
        "schema": raw["schema"],
        "created_utc": raw["created_utc"],
        "detector": raw["detector"],
    }

    backup = args.out / "backup"
    backup.mkdir()
    shutil.copy2(ref / "manifest.json", backup / "manifest.json")
    for j in range(1, 5):
        shutil.copy2(ref / f"j{j}" / "zero.json", backup / f"j{j}-zero.json")

    if not args.apply:
        print(json.dumps({"captured": str(raw_path), "sha256": digest,
                          "corner_p95_px": noise, "reprojection_rmse_px": errors},
                         indent=2))
        print("dry run: pass --apply to replace the zero files")
        return 0

    new = {}
    for j in range(1, 5):
        zero = old[j]
        zero["source"] = source
        links = (1,) if j == 1 else (j - 1, j)
        for link in links:
            key = f"link{link}"
            if j == 2:
                zero["imu"][key]["gyro_bias_rad_s"] = imu[key]["bias"].tolist()
                zero["imu"][key]["gravity_m_s2"] = imu[key]["gravity"].tolist()
            else:
                zero["imu"][key]["gyro_bias_sensor_rad_s"] = imu[key]["bias"].tolist()
                zero["imu"][key]["gravity_sensor_m_s2"] = imu[key]["gravity"].tolist()
        if j == 2:
            zero["vision"] = {
                "black_side_m": {str(i): sizes[i] for i in (1, 2)},
                "pose_hypotheses_by_reprojection": [{
                    "T_ID1_from_ID2": j2_relative.tolist(),
                    "reprojection_rmse_px_id1_id2": [errors[1], errors[2]],
                    "center_distance_m": float(np.linalg.norm(j2_relative[:3, 3])),
                    "tag_normal_angle_deg": capture.normal_angle(j2_relative[:3, :3]),
                }],
            }
        else:
            for i in (j - 1, j):
                zero["tags"][str(i)] = {
                    "black_side_m": sizes[i],
                    "T_id0_from_tag": relative[i].tolist(),
                }
        new[j] = zero

    for j in range(1, 5):
        (ref / f"j{j}" / "zero.json").write_text(
            json.dumps(new[j], indent=2, allow_nan=False) + "\n")
    for j in range(1, 5):
        manifest["joints"][str(j)]["zero"]["source"] = source
    (ref / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    from finger_joints.single_joint_fusion import Calibration
    for j in range(1, 5):
        trials = [load(path) for path in sorted((ref / f"j{j}").glob("pulse*.json"))]
        Calibration(load(ref / f"j{j}" / "zero.json"), trials, j)
    print(json.dumps({
        "applied": str(ref),
        "raw": str(raw_path),
        "sha256": digest,
        "corner_p95_px": noise,
        "reprojection_rmse_px": errors,
        "imu_bias_rad_s": {link: imu[link]["bias"].tolist() for link in CHANNELS},
        "imu_gravity_m_s2": {link: imu[link]["gravity"].tolist() for link in CHANNELS},
        "validated_joints": [1, 2, 3, 4],
    }, indent=2))
    print("restart control.launch.py to load the new zeros")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
