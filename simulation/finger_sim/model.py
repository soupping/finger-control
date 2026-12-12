"""Build the real-CAD single-finger model: MuJoCo MJCF + URDF + manifest.

`build_model(output_dir=None) -> dict` generates into ``simulation/models``:

- 24 CAD visual meshes (analysis/step_geometry.json, CAD world coords, mm->m,
  re-expressed per rigid body so q=0 reproduces the CAD export pose exactly),
- ``finger.xml``  : MuJoCo MJCF, 5 rigid bodies, 4 revolute joints J1..J4,
  motor actuators (fixed reference drive torque, signed ctrl; no position or
  velocity servo), one gyro+accelerometer pair per joint on
  ``imu_j1..imu_j4`` (each on its joint's downstream link), fixed camera
  ``phone_oblique``, ArUco marker textures,
  gravcomp=1 reference gravity compensation (gravity stays [0,0,-9.81]),
- ``finger.urdf`` : same kinematic structure for the shared Pinocchio runtime
  (world -> base fixed joint carries world_from_cad; each IMU is a fixed
  link ``imu_jN`` attached to ``linkN``),
- ``markers/marker_*.png`` : real DICT_4X4_50 ArUco textures / printable boards,
- ``manifest.json`` : shared contract (joints, bodies, camera, markers, imus,
  tcp, reference dynamics, source hashes, assumptions).

Run: ``python -m finger_sim.model`` (pixi task ``build-model``).
"""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

_PKG_DIR = Path(__file__).resolve().parent          # .../simulation/finger_sim
_SIM_DIR = _PKG_DIR.parent                          # .../simulation
_DEFAULT_OUT_DIR = _SIM_DIR / "models"

MANIFEST_SCHEMA = "finger-model-1"

# Marker tab faces (CAD planar faces), selected from step_geometry.json:
# large outward-facing side faces on the +X / camera side, clear of joint
# rotation zones. The recorded FreeCAD normal sign ignores Face.Orientation,
# so the outward direction is re-resolved at build time by a camera-facing
# check (see build_model).
_MARKER_FACE_SRC = {
    1: {"part": "Part__Feature005", "face_index": 14},   # 关节基座,        area 324.9 mm^2
    2: {"part": "Part__Feature009", "face_index": 40},   # 前后弯曲关节基座, area 1000  mm^2
    3: {"part": "Part__Feature016", "face_index": 16},   # 很扫关节基座,     area 408.9 mm^2
    4: {"part": "Part__Feature011", "face_index": 37},   # 手指末端关节基座, area 456   mm^2
}

# Fixed calibration board (ID 0) stand, CAD-frame constants in mm.
# Non-CAD fixture beside the base on the CAD resting plane (CAD y = 0),
# tilted to face the camera. Position chosen clear of the CAD bboxes
# (board x >= 19.9 mm vs link1 x_max 18.5 mm; board corner y <= 36.4 mm vs
# link2 y_min 38.7 mm) and inside the camera FOV (~ +7 deg horizontal,
# ~ -10 deg vertical at ~0.40 m).
_CALIB_BOARD_CAD_MM = np.array([38.0, 20.0, -30.0])
_CALIB_BOARD_PLATE_T_MM = 3.0                 # backing plate thickness
_CALIB_POST_CENTER_MM = np.array([30.0, 10.0, -35.0])  # behind the tilted board, not through its pattern
_CALIB_POST_HALF_MM = (2.0, 10.0, 2.0)        # CAD x, y(up), z half-extents

_MARKER_TAB_GAP_MM = 0.2      # air gap between carrier face and tab back
_MARKER_TAB_T_MM = 1.5        # marker tab plate thickness
_PLANE_PROUD_MM = 0.2         # textured plane sits 0.2 mm proud of plate front (rendering offset)
_PX_PER_MM = 24               # ~610 dpi; keeps integer ArUco cell sizes on both boards

_BODY_RGBA = {
    "base": "0.30 0.32 0.36 1",
    "link1": "0.72 0.74 0.78 1",
    "link2": "0.66 0.70 0.75 1",
    "link3": "0.60 0.66 0.72 1",
    "link4": "0.55 0.62 0.70 1",
}

_ADJACENT_PAIRS = (("base", "link1"), ("link1", "link2"),
                   ("link2", "link3"), ("link3", "link4"))


# ---------------------------------------------------------------- small utils

def _mat(R: np.ndarray, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(p, dtype=float)
    return T


def _mat2quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion [w, x, y, z] (MuJoCo order), via scipy."""
    return Rotation.from_matrix(R).as_quat(scalar_first=True)


def _mat2rpy(R: np.ndarray) -> np.ndarray:
    """URDF fixed-axis roll/pitch/yaw, including singular orientations."""
    return pin.rpy.matrixToRpy(R)


def _n(x) -> np.ndarray:
    v = np.asarray(x, dtype=float)
    return v / np.linalg.norm(v)


def _axes_from_normal(n: np.ndarray):
    """Marker frame axes (x right, y up, z front normal) expressed in CAD frame.

    Marker +y is the world-up (CAD +Y == world +Z) projection onto the face;
    x = y x n keeps the frame right-handed (x cross y = n)."""
    up = np.array([0.0, 1.0, 0.0])
    if abs(float(np.dot(up, n))) > 0.95:
        up = np.array([1.0, 0.0, 0.0])
    y = up - float(np.dot(up, n)) * n
    y = _n(y)
    x = _n(np.cross(y, n))
    return x, y, n


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _f(x) -> str:
    """Compact deterministic float formatting for XML attributes."""
    return format(float(x), ".12g")


def _vecstr(v) -> str:
    return " ".join(_f(x) for x in np.asarray(v, dtype=float).ravel())


def _write_stl(path: Path, verts_m: np.ndarray, faces) -> None:
    """Binary STL export (triangles, meters) via trimesh; vertex order preserved."""
    try:
        import trimesh
    except ImportError as exc:  # pragma: no cover
        raise ImportError("build_model needs trimesh for STL export; "
                          "install it via the pixi environment") from exc
    mesh = trimesh.Trimesh(vertices=np.asarray(verts_m, dtype=np.float64),
                           faces=np.asarray(faces, dtype=np.int64),
                           process=False, validate=False)
    mesh.export(str(path), file_type="stl")


def load_mujoco_model(path):
    """Load a generated MJCF/URDF and its relative assets via Unicode-safe I/O."""
    import mujoco

    path = Path(path)
    xml = path.read_text(encoding="utf-8")
    assets = {}
    for element in ET.fromstring(xml).iter():
        filename = element.get("file") or element.get("filename")
        if filename and filename not in assets:
            assets[filename] = (path.parent / filename).read_bytes()
    return mujoco.MjModel.from_xml_string(xml, assets=assets)


def _load_inputs():
    cfg = json.loads((_SIM_DIR / "scene_config.json").read_text())
    geom = json.loads((_SIM_DIR / cfg["geometry"]).read_text())
    dh = json.loads((_SIM_DIR / cfg["kinematics"]).read_text())
    return cfg, geom, dh


# ---------------------------------------------------------------- aruco

def _make_marker_png(cv2, path: Path, dict_name: str, marker_id: int,
                     pattern_mm: float, total_mm: float) -> dict:
    """Real DICT_4X4_50 texture with white quiet zone.

    OpenCV `generateImageMarker` emits (bits + 2*borderBits) cells where the
    outer borderBits ring is BLACK, i.e. the square cv2 detects equals the
    whole generated image. `pattern_mm` is that side; the quiet zone is extra
    white margin on the tab/board around it.
    """
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    pattern_px = int(round(pattern_mm * _PX_PER_MM))
    total_px = int(round(total_mm * _PX_PER_MM))
    assert pattern_px % 6 == 0, "pattern px must hold 6 integer cells"
    m = cv2.aruco.generateImageMarker(dic, marker_id, pattern_px)  # borderBits=1 -> black ring
    assert m.shape == (pattern_px, pattern_px) and int(m[0, 0]) == 0
    canvas = np.full((total_px, total_px, 3), 255, dtype=np.uint8)
    o = (total_px - pattern_px) // 2
    canvas[o:o + pattern_px, o:o + pattern_px] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    if not cv2.imwrite(str(path), canvas):
        raise RuntimeError(f"failed to write {path}")
    return {
        "png": f"markers/{path.name}",
        "pattern_px": pattern_px,
        "total_px": total_px,
        "quiet_px_per_side": (total_px - pattern_px) // 2,
        "cell_px": pattern_px // 6,
        "px_per_mm": _PX_PER_MM,
    }


# ---------------------------------------------------------------- build

def build_model(output_dir=None) -> dict:
    try:
        import cv2  # opencv-contrib-python-headless (ArUco)
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "build_model needs opencv-contrib-python-headless (cv2.aruco) for "
            "marker textures; install it via the pixi environment") from exc

    out_dir = Path(output_dir).resolve() if output_dir else _DEFAULT_OUT_DIR
    mesh_dir = out_dir / "meshes"
    marker_dir = out_dir / "markers"
    for d in (out_dir, mesh_dir, marker_dir):
        d.mkdir(parents=True, exist_ok=True)

    cfg, geom, dh = _load_inputs()

    R_wc = np.array(cfg["world_from_cad"]["rotation"], dtype=float)
    t_wc = np.array(cfg["world_from_cad"]["translation_m"], dtype=float)
    T_world_cad = _mat(R_wc, t_wc)

    groups = cfg["rigid_groups"]
    body_names = ["base", "link1", "link2", "link3", "link4"]
    assert set(groups) == set(body_names)
    all_parts = [p for b in body_names for p in groups[b]]
    assert len(all_parts) == 24 and len(set(all_parts)) == 24

    leaves = {leaf["key"]: leaf for leaf in geom["leaves"]}
    assert set(leaves) >= set(all_parts)

    # Joint axes/points from the offline CAD analysis (mm, CAD world frame).
    axes = sorted(dh["axes_world"], key=lambda a: a["joint"])
    assert [a["joint"] for a in axes] == [1, 2, 3, 4]
    P = [np.zeros(3)] + [np.array(a["point"], dtype=float) for a in axes]   # P[i] mm; P[0] = CAD origin
    U = [None] + [_n(a["direction"]) for a in axes]
    joint_names = list(cfg["joint_names"])
    ranges_rad = [np.asarray(r, dtype=float) for r in
                  np.radians(np.array(cfg["exploration_ranges_deg"], dtype=float))]

    ref = cfg["reference_dynamics"]
    density = float(ref["density_kg_m3"])

    # ---------------- bodies: meshes, reference mass/inertia, collision proxy
    bodies_manifest = {}
    body_geom = {}
    mesh_files = {}
    for bi, bname in enumerate(body_names):
        origin_mm = P[bi]                            # base origin = CAD origin
        parts = groups[bname]
        vol_mm3 = 0.0
        bmin = bmax = None
        for key in parts:
            leaf = leaves[key]
            mesh = geom["meshes"][key]
            assert mesh["global_coords"] is True
            verts_m = (np.asarray(mesh["vertices"], dtype=float) - origin_mm) * 1e-3
            rel = f"meshes/{key}.stl"
            _write_stl(out_dir / rel, verts_m, mesh["faces"])
            mesh_files[key] = rel
            vol_mm3 += float(leaf["volume_mm3"])
            pmin, pmax = verts_m.min(axis=0), verts_m.max(axis=0)
            bmin = pmin if bmin is None else np.minimum(bmin, pmin)
            bmax = pmax if bmax is None else np.maximum(bmax, pmax)

        mass = float(vol_mm3 * 1e-9 * density)       # reference, unidentified
        size = np.maximum(bmax - bmin, 2e-4)
        half = size / 2.0
        center = (bmin + bmax) / 2.0
        # bbox box inertia about the bbox center (positive; triangle inequality
        # holds for boxes by construction) -- numerical reference, NOT identified.
        inertia = [float(mass / 12.0 * (size[1] ** 2 + size[2] ** 2)),
                   float(mass / 12.0 * (size[0] ** 2 + size[2] ** 2)),
                   float(mass / 12.0 * (size[0] ** 2 + size[1] ** 2))]

        entry = {
            "parent": "world" if bi == 0 else body_names[bi - 1],
            "origin_cad_m": P[bi].tolist(),
            "origin_cad_note": "m in CAD world frame; base origin = CAD origin; link_i origin = joint axis point P_i",
            "rest_orientation": "identity in CAD frame",
            "parts": list(parts),
            "mass_kg": mass,
            "mass_note": f"reference: CAD solid volume x {density:.0f} kg/m^3, UNIDENTIFIED",
            "inertia_diag_kg_m2": inertia,
            "inertia_note": "bbox box approximation about bbox center, UNIDENTIFIED",
            "collision_proxy": {
                "type": "box",
                "center_body_m": center.tolist(),
                "half_extents_m": half.tolist(),
                "note": "coarse bbox proxy; NOT exact convex/concave contact geometry",
            },
            "gravcomp": 1,
        }
        if bi > 0:
            entry["pos_in_parent_m"] = ((P[bi] - P[bi - 1]) * 1e-3).tolist()
        bodies_manifest[bname] = entry
        body_geom[bname] = {"center": center, "half": half,
                            "inertial": (center, mass, inertia)}

    # ---------------- joints manifest
    joints_manifest = []
    for i, jname in enumerate(joint_names):
        joints_manifest.append({
            "name": jname,
            "body": f"link{i + 1}",
            "type": "hinge",
            "axis_point_cad_m": (P[i + 1] * 1e-3).tolist(),
            "axis_direction_cad": U[i + 1].tolist(),
            "range_rad": ranges_rad[i].tolist(),
            "range_note": cfg.get("range_note",
                                  "Software exploration bounds, NOT measured mechanical limits."),
            "role": cfg["joint_roles"][i],
        })

    # ---------------- camera
    cam = cfg["camera"]
    w, h = int(cam["width"]), int(cam["height"])
    pos = np.array(cam["position_world_m"], dtype=float)
    lookat = np.array(cam["lookat_world_m"], dtype=float)
    up_w = np.array(cam["up_world"], dtype=float)
    fwd = _n(lookat - pos)
    right = _n(np.cross(fwd, up_w))
    upv = np.cross(right, fwd)
    R_mjc = np.column_stack([right, upv, -fwd])   # MuJoCo cam: +x right, +y up, -z forward
    R_cv = np.column_stack([right, -upv, fwd])    # OpenCV cam: +x right, +y down, +z forward
    fovy = math.radians(float(cam["fovy_deg"]))
    focal = (h / 2.0) / math.tan(fovy / 2.0)
    camera_manifest = {
        "name": cam["name"],
        "width": w,
        "height": h,
        "fovy_deg": cam["fovy_deg"],
        "K": np.array([[focal, 0.0, w / 2.0],
                       [0.0, focal, h / 2.0],
                       [0.0, 0.0, 1.0]]).tolist(),
        "distortion": [float(d) for d in cam["distortion"]],
        "world_from_camera_cv": _mat(R_cv, pos).tolist(),
        "mujoco": {"pos": pos.tolist(), "quat": _mat2quat(R_mjc).tolist()},
        "note": ("world_from_camera_cv is GROUND TRUTH FOR EVALUATION ONLY. The estimator must "
                 "obtain extrinsics by PnP on fixed ID0 and must never read this field as a "
                 "calibration result. Intrinsics K are the known calibration input (pinhole, "
                 "square pixels, fy=(h/2)/tan(fovy/2), matching MuJoCo rendering)."),
    }
    cam_cad_mm = (R_wc.T @ (pos - t_wc)) * 1e3    # camera position in CAD frame, mm

    # ---------------- markers
    dict_name = cfg["marker_dictionary"]
    cfg_marker_by_id = {m["id"]: m for m in cfg["markers"]}
    markers_manifest = []

    def _marker_entry(mid, body, pattern_mm, total_mm, T_body_marker, extra):
        hh = float(pattern_mm) * 1e-3 / 2.0
        png = _make_marker_png(cv2, marker_dir / f"marker_{mid}.png",
                               dict_name, mid, pattern_mm, total_mm)
        entry = {
            "id": mid,
            "body": body,
            "kind": cfg_marker_by_id[mid]["kind"],
            "marker_size_m": float(pattern_mm) * 1e-3,
            "marker_size_note": ("side of the black pattern incl. its black border ring; "
                                 "equals the square cv2 detects"),
            "board_total_m": float(total_mm) * 1e-3,
            "quiet_zone_m": float(total_mm - pattern_mm) * 1e-3 / 2.0,
            "T_body_marker": T_body_marker.tolist(),
            "corners_marker_m": [[-hh, hh, 0.0], [hh, hh, 0.0],
                                 [hh, -hh, 0.0], [-hh, -hh, 0.0]],
            "corners_note": ("ArUco detection order in marker frame: TL[-h,+h,0], TR[+h,+h,0], "
                             "BR[+h,-h,0], BL[-h,-h,0]; +x right, +y up, +z front normal; "
                             "h = half black-pattern side"),
            "dictionary": dict_name,
            "print": {"board_mm": float(total_mm), "pattern_mm": float(pattern_mm),
                      "quiet_zone_mm_per_side": float(total_mm - pattern_mm) / 2.0,
                      "px_per_mm": _PX_PER_MM,
                      "instruction": "print at 100% scale on a rigid flat tab"},
            "texture": png,
        }
        entry.update(extra)
        markers_manifest.append(entry)

    # active side tabs (IDs 1..4)
    for mid in (1, 2, 3, 4):
        body = f"link{mid}"
        src = _MARKER_FACE_SRC[mid]
        face_cands = [p for p in leaves[src["part"]]["planes"]
                      if p["face_index"] == src["face_index"]]
        if len(face_cands) != 1:
            raise ValueError(f"marker {mid}: face {src['face_index']} not found on {src['part']}")
        face = face_cands[0]
        face_center_mm = np.array(face["center_global_mm"], dtype=float)
        offset_mm = np.array(cfg_marker_by_id[mid]["offset_cad_mm"], dtype=float)
        c_mm = face_center_mm + offset_mm
        n_rec = _n(face["normal_global"])
        vis_cos_mm = float(np.dot(n_rec, cam_cad_mm - c_mm))
        flipped = vis_cos_mm < 0.0
        n = -n_rec if flipped else n_rec
        vis_mm = abs(vis_cos_mm)
        if vis_mm <= 1.0:
            raise ValueError(f"marker {mid}: face not camera-facing (dot={vis_mm:.2f} mm)")

        pattern_mm = float(cfg_marker_by_id[mid]["marker_size_m"]) * 1e3
        total_mm = pattern_mm * 1.25
        need_mm2 = total_mm * total_mm
        area = float(face["area_mm2"])
        x_m, y_m, n_ = _axes_from_normal(n)
        T_bm = _mat(np.column_stack([x_m, y_m, n_]),
                    (c_mm - P[mid] + n_ * (_MARKER_TAB_GAP_MM + _MARKER_TAB_T_MM + _PLANE_PROUD_MM)) * 1e-3)
        tab_center_mm = c_mm - P[mid] + n_ * (_MARKER_TAB_GAP_MM + _MARKER_TAB_T_MM / 2.0)
        overhang = need_mm2 > area
        _marker_entry(mid, body, pattern_mm, total_mm, T_bm, {
            "carrier": src["part"],
            "carrier_face": {
                "face_index": src["face_index"],
                "area_mm2": area,
                "center_cad_mm": face_center_mm.tolist(),
                "recorded_normal_global": n_rec.tolist(),
                "outward_normal_resolved_by_camera_check": True,
                "flipped_vs_recorded": flipped,
                "camera_visibility_mm": vis_mm,
                "provenance": "step_geometry.json planes (FreeCAD Surface.Axis ignores Face.Orientation)",
            },
            "mounting": {
                "type": "side_tab",
                "tab_plate_mm": [total_mm, total_mm, _MARKER_TAB_T_MM],
                "air_gap_mm": _MARKER_TAB_GAP_MM,
                "offset_cad_mm": offset_mm.tolist(),
                "texture_standoff_mm": _MARKER_TAB_GAP_MM + _MARKER_TAB_T_MM + _PLANE_PROUD_MM,
                "tab_center_body_m": (tab_center_mm * 1e-3).tolist(),
                "note": ("non-CAD rigid clamp-on tab; keep clear of the joint rotation zone and "
                         "screws; verify fit on the physical part before bonding"
                         + (f"; face area {area:.1f} mm^2 < board footprint {need_mm2:.1f} mm^2, "
                            "slight overhang expected" if overhang else "")),
            },
            **({"face_fit_warning": f"tab may overhang the face ({area:.1f} mm^2 vs "
                                    f"{need_mm2:.1f} mm^2); clamp-plate mounting recommended"}
               if overhang else {}),
        })

    # fixed calibration board (ID 0) on a small stand beside the base (non-CAD)
    C_mm = _CALIB_BOARD_CAD_MM
    n0 = _n(cam_cad_mm - C_mm)
    x0, y0, n0_ = _axes_from_normal(n0)
    R_board = np.column_stack([x0, y0, n0_]) @ Rotation.from_euler(
        "xyz", cfg_marker_by_id[0]["tilt_deg"], degrees=True).as_matrix()
    n0_ = R_board[:, 2]
    plane_off0 = _CALIB_BOARD_PLATE_T_MM / 2.0 + _PLANE_PROUD_MM
    T_b0 = _mat(R_board, (C_mm + n0_ * plane_off0) * 1e-3)
    pattern0, total0 = 30.0, 37.5
    _marker_entry(0, "base", pattern0, total0, T_b0, {
        "carrier": None,
        "mounting": {
            "type": "fixed_stand",
            "plate_center_cad_mm": C_mm.tolist(),
            "plate_thickness_mm": _CALIB_BOARD_PLATE_T_MM,
            "texture_standoff_mm": plane_off0,
            "post_center_cad_mm": _CALIB_POST_CENTER_MM.tolist(),
            "post_half_extents_mm": list(_CALIB_POST_HALF_MM),
            "note": ("non-CAD fixture: small stand beside the base, NOT a CAD part; plate faces "
                     "the camera; collision disabled everywhere"),
        },
    })
    markers_manifest.sort(key=lambda m: m["id"])

    # ---------------- IMUs (one per joint, on the joint's downstream link;
    # MuJoCo site sensors only; no framequat/qpos feed)
    joint_by_body = {f"link{i}": jn for i, jn in enumerate(joint_names, start=1)}
    imus_manifest = []
    for i, imu in enumerate(cfg["imus"]):
        name = str(imu["name"])
        body = str(imu["body"])
        joint = str(imu["joint"])
        site_name = str(imu["site_name"])
        if name != f"imu_j{i + 1}" or site_name != name:
            raise ValueError(f"imus[{i}]: name/site_name must be imu_j{i + 1}, "
                             f"got {name!r}/{site_name!r}")
        if joint_by_body.get(body) != joint:
            raise ValueError(f"imus[{i}] ({name}): body {body!r} is not the "
                             f"downstream link of joint {joint!r}")
        if body == "base":
            raise ValueError(f"imus[{i}] ({name}): the base must not carry an IMU")
        if "carrier" in imu:
            T_car = np.array(leaves[imu["carrier"]]["placement_global_4x4"], dtype=float)
            R_car, t_car = T_car[:3, :3], T_car[:3, 3]
            p_sens_mm = t_car + R_car @ np.array(imu["position_carrier_mm"], dtype=float)
            R_sens = R_car @ np.array(imu["rotation_carrier_from_sensor"], dtype=float)
            T_body_sensor = _mat(R_sens, (p_sens_mm - P[body_names.index(body)]) * 1e-3)
            provenance = "carrier_relative_proposal"
            carrier = imu["carrier"]
        else:
            T_body_sensor = np.array(imu["T_body_sensor"], dtype=float).reshape(4, 4)
            provenance = "assumed_body_frame"
            carrier = None
        imus_manifest.append({
            "name": name,
            "joint": joint,
            "body": body,
            "site_name": site_name,
            "sensor_names": {"gyro": f"{name}_gyro", "accel": f"{name}_accel"},
            "T_body_sensor": T_body_sensor.tolist(),
            "gyro_noise_std_rad_s": float(imu["gyro_noise_std_rad_s"]),
            "accel_noise_std_m_s2": float(imu["accel_noise_std_m_s2"]),
            "noise_seed": 20261026,
            "carrier": carrier,
            "mounting_provenance": provenance,
            "note": imu["note"],
            "T_units": "m; body<-sensor, matching scene_config mounting spec",
        })

    # link4 has CAD-aligned rest axes, not the rotated DH frame4 axes.
    R_tool = np.array(dh["toolframe"]["world_pose_at_q0"], dtype=float)[:3, :3]
    tcp_mm = np.array(dh["toolframe"]["tcp_world_at_q0"], dtype=float)
    T_link4_tcp = _mat(R_tool, (tcp_mm - P[4]) * 1e-3)
    tcp_manifest = {
        "site_name": "tip_tcp",
        "T_link4_tcp": T_link4_tcp.tolist(),
        "note": ("orientation is the CAD-world TCP orientation at q=0, expressed in "
                 "the CAD-aligned link4 frame; TCP is a geometric end-face center, "
                 "not a measured contact point"),
    }

    # ---------------- write models
    mjcf_path = out_dir / "finger.xml"
    urdf_path = out_dir / "finger.urdf"
    _write_mjcf(mjcf_path, cfg, T_world_cad, bodies_manifest, body_geom,
                mesh_files, joints_manifest, ranges_rad, ref, imus_manifest,
                tcp_manifest, markers_manifest, camera_manifest)
    _write_urdf(urdf_path, T_world_cad, bodies_manifest, body_geom, mesh_files,
                joints_manifest, ranges_rad, ref, imus_manifest, tcp_manifest,
                markers_manifest)

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "units": "SI: m, kg, s, rad (meshes in m; CAD analysis sources in mm)",
        "mjcf_path": str(mjcf_path),
        "urdf_path": str(urdf_path),
        "manifest_path": str(out_dir / "manifest.json"),
        "world_from_cad": T_world_cad.tolist(),
        "joints": joints_manifest,
        "bodies": bodies_manifest,
        "parts": {
            k: {"label": leaves[k]["label"],
                "volume_mm3": leaves[k]["volume_mm3"],
                "mesh": mesh_files[k]}
            for k in all_parts
        },
        "mesh_files": mesh_files,
        "marker_dictionary": dict_name,
        "camera": camera_manifest,
        "markers": markers_manifest,
        "imus": imus_manifest,
        "tcp": tcp_manifest,
        "reference_dynamics": {
            **ref,
            "identified": False,
            "statement": ("ALL dynamics numbers (density-derived mass, bbox inertia, "
                          "drive torque, joint damping) are numerical reference values for "
                          "kinematics/control/perception development. Worm-drive dynamics NOT "
                          "identified; virtual pulse counts/durations do NOT map 1:1 to "
                          "hardware PWM/ms."),
        },
        "kinematics_runtime": {
            "backend": "pinocchio",
            "urdf_root_link": "world",
            "fixed_joints": ["world_to_base"],
            "actuated_joint_order": joint_names,
            "body_frames": body_names,
            "fixed_frames": (["tip_tcp"]
                             + [m["site_name"] for m in imus_manifest]
                             + [f"marker_{m['id']}" for m in markers_manifest]),
            "note": ("Runtime FK/frames/Jacobians: pinocchio on the generated URDF. "
                     "hand_dh.json DH rows are an offline CAD-analysis reference only, "
                     "never a runtime FK path."),
        },
        "collision": {
            "proxies": "one bbox box per body",
            "excluded_adjacent_pairs": [list(p) for p in _ADJACENT_PAIRS],
            "visual_contype": 0,
            "marker_collision": False,
            "note": "coarse reference proxies; NOT exact convex/concave contact geometry",
        },
        "scene": {
            "gravity_m_s2": ref["gravity_m_s2"],
            "gravity_compensation": ("gravcomp=1 on all bodies (numerical reference); gravity "
                                     "kept so the virtual accelerometer reads specific force "
                                     "at rest"),
            "timestep_s": ref["timestep_s"],
            "ground": "world plane at z=0.0299 m (0.1 mm below the CAD y=0 resting plane)",
        },
        "markers_note": ("OpenCV DICT_4X4_50 textures on thin box faces; all five IDs "
                         "and corner order are checked against actual MuJoCo-rendered pixels. "
                         "The URDF carries untextured tab visuals; marker textures are MJCF-only."),
        "no_serial": "this model builder performs no serial/hardware access",
        "sourcehash": {
            "step_input_sha256": dh["source"]["step_input_sha256"],
            "geometry_sha256": dh["source"]["geometry_sha256"],
            "geometry_file": cfg["geometry"],
            "kinematics_file": cfg["kinematics"],
            "scene_config_sha256": _sha256(_SIM_DIR / "scene_config.json"),
        },
        "assumptions": [
            "Base calibration board (ID0) and the four marker tabs are non-CAD added fixtures "
            "(proposed mounting); they are visual-only with collision disabled and must be clamped or "
            "bonded on the physical part without covering joint rotation zones or screws.",
            "Marker tab faces chosen from CAD planar faces (face_index recorded per marker); "
            "outward normals re-resolved by a camera-facing check because the recorded FreeCAD "
            "Surface.Axis sign ignores Face.Orientation (flips recorded in carrier_face).",
            "link1 carrier face area 324.9 mm^2 is only slightly above the 17.5 mm board "
            "footprint (306.25 mm^2): expect slight overhang; rigid clamp-plate mounting is the "
            "recommended physical mounting for IDs 1-4.",
            "Reference dynamics are UNIDENTIFIED (mass = volume x 1000 kg/m^3 plastic placeholder, "
            "bbox box inertia, motor drive torque 0.03 Nm with gear as the physical motor "
            "direction sign, joint damping 0.1): suitable for kinematics/perception "
            "development only, not sim2real transfer.",
            "IMU mounts are SIMULATION ASSUMPTIONS, not measured MPU6500 transforms and not "
            "circuit-derivable truth: imu_j4 keeps the former single tip_imu back-side proposal "
            "(carrier Part__Feature011), while imu_j1..imu_j3 coincide with the link rigid-body "
            "frames (joint axis points). All four mounts must be physically calibrated before "
            "sim2real use.",
            "Joint ranges are software exploration bounds around the CAD pose, not mechanical limits.",
            "Collision uses one bbox box per body with adjacent-pair exclusion; not exact geometry.",
            "gravity stays [0,0,-9.81]; gravcomp=1 provides the numerical reference compensation.",
            "Camera extrinsics in this manifest are evaluation-only ground truth; estimation must "
            "calibrate extrinsics via PnP on fixed ID0.",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


# ---------------------------------------------------------------- MJCF writer

def _write_mjcf(path, cfg, T_world_cad, bodies, body_geom, mesh_files,
                joints, ranges_rad, ref, imus, tcp, markers, camera):
    t_wc = T_world_cad[:3, 3]
    q_base = _mat2quat(T_world_cad[:3, :3])
    joint_names = cfg["joint_names"]
    imu_by_body = {m["body"]: m for m in imus}

    root = ET.Element("mujoco", model="finger_4dof_real_cad")
    root.append(ET.Comment(" Kinematics identical to finger.urdf (Pinocchio runtime). "
                           "Dynamics numbers are UNIDENTIFIED reference values. "))
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep=_f(ref["timestep_s"]),
                  gravity=_vecstr(ref["gravity_m_s2"]), integrator=ref["integrator"])
    vis_el = ET.SubElement(root, "visual")
    ET.SubElement(vis_el, "global",
                  offwidth=str(int(camera["width"])),
                  offheight=str(int(camera["height"])))

    default = ET.SubElement(root, "default")
    d_vis = ET.SubElement(default, "default", {"class": "visual"})
    ET.SubElement(d_vis, "geom", contype="0", conaffinity="0", group="2")
    d_col = ET.SubElement(default, "default", {"class": "collision"})
    ET.SubElement(d_col, "geom", group="3", rgba="0.9 0.55 0.2 0.25", condim="3")
    d_mk = ET.SubElement(default, "default", {"class": "marker"})
    ET.SubElement(d_mk, "geom", contype="0", conaffinity="0", group="1")
    d_fs = ET.SubElement(default, "default", {"class": "framesite"})
    ET.SubElement(d_fs, "site", size="0.002", rgba="0.9 0.1 0.1 0.6", group="5")

    asset = ET.SubElement(root, "asset")
    for key, rel in mesh_files.items():
        ET.SubElement(asset, "mesh", name=key, file=rel)
    for m in markers:
        ET.SubElement(asset, "texture", name=f"tex_marker_{m['id']}", type="2d",
                      file=m["texture"]["png"])
        ET.SubElement(asset, "material", name=f"marker_{m['id']}",
                      texture=f"tex_marker_{m['id']}", texuniform="false",
                      texrepeat="1 1", specular="0", shininess="0.1",
                      rgba="1 1 1 1")
    for bname, rgba in _BODY_RGBA.items():
        ET.SubElement(asset, "material", name=f"mat_{bname}", rgba=rgba,
                      specular="0.3", shininess="0.4")
    ET.SubElement(asset, "material", name="mat_tab",
                  rgba="0.95 0.95 0.95 1", specular="0.1", shininess="0.2")

    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(wb, "geom", name="ground", type="plane", size="0.8 0.8 0.05",
                  pos="0 0 0.0299", rgba="0.35 0.37 0.4 1", condim="3")
    ET.SubElement(wb, "light", name="key_light", directional="true",
                  pos="0.6 -0.5 0.9", dir="-0.55 0.45 -0.7",
                  diffuse="0.9 0.9 0.9", specular="0.2 0.2 0.2")
    ET.SubElement(wb, "camera", name=camera["name"], mode="fixed",
                  pos=_vecstr(camera["mujoco"]["pos"]),
                  quat=_vecstr(camera["mujoco"]["quat"]),
                  fovy=_f(camera["fovy_deg"]))

    def add_marker_geoms(parent_el, m):
        """Tab/plate backing + textured front plane + frame site. No collision."""
        mnt = m["mounting"]
        T = np.array(m["T_body_marker"])
        quat = _vecstr(_mat2quat(T[:3, :3]))
        half_xy = m["marker_size_m"] / 2.0 + m["quiet_zone_m"]   # board half-side
        if mnt["type"] == "side_tab":
            plate_center = np.array(mnt["tab_center_body_m"], dtype=float)
            plate_t = mnt["tab_plate_mm"][2] * 1e-3
            ET.SubElement(parent_el, "geom", {"class": "marker"}, name=f"tab_{m['id']}",
                          type="box", size=_vecstr([half_xy, half_xy, plate_t / 2.0]),
                          pos=_vecstr(plate_center), quat=quat, material="mat_tab")
        else:
            plate_center = np.array(mnt["plate_center_cad_mm"], dtype=float) * 1e-3
            plate_t = mnt["plate_thickness_mm"] * 1e-3
            ET.SubElement(parent_el, "geom", {"class": "marker"}, name="calib_plate",
                          type="box", size=_vecstr([half_xy, half_xy, plate_t / 2.0]),
                          pos=_vecstr(plate_center), quat=quat, rgba="0.95 0.95 0.95 1")
            ET.SubElement(parent_el, "geom", {"class": "marker"}, name="calib_post",
                          type="box",
                          size=_vecstr(np.array(mnt["post_half_extents_mm"]) * 1e-3),
                          pos=_vecstr(np.array(mnt["post_center_cad_mm"]) * 1e-3),
                          rgba="0.85 0.85 0.85 1")
        # A thin textured box is valid on moving bodies; MuJoCo planes are static-only.
        # Its front face coincides with the marker frame used for reprojection.
        plane_center = plate_center + T[:3, 2] * (plate_t / 2.0 + _PLANE_PROUD_MM * 1e-3)
        ET.SubElement(parent_el, "geom", {"class": "marker"}, name=f"marker_{m['id']}",
                      type="box", size=_vecstr([half_xy, half_xy, 0.00001]),
                      pos=_vecstr(plane_center - T[:3, 2] * 0.00001), quat=quat,
                      material=f"marker_{m['id']}")
        ET.SubElement(parent_el, "site", {"class": "framesite"},
                      name=f"marker_{m['id']}", type="box",
                      size=_vecstr([half_xy, half_xy, 0.0004]),
                      pos=_vecstr(plane_center), quat=quat, rgba="0.2 0.9 0.2 0.15")

    bbase = ET.SubElement(wb, "body", name="base", pos=_vecstr(t_wc),
                          quat=_vecstr(q_base), gravcomp="1")
    bg = body_geom["base"]
    ET.SubElement(bbase, "inertial", pos=_vecstr(bg["inertial"][0]),
                  mass=_f(bg["inertial"][1]), diaginertia=_vecstr(bg["inertial"][2]))
    for key in bodies["base"]["parts"]:
        ET.SubElement(bbase, "geom", {"class": "visual"}, name=f"vis_{key}",
                      type="mesh", mesh=key, material="mat_base")
    ET.SubElement(bbase, "geom", {"class": "collision"}, name="col_base",
                  type="box", pos=_vecstr(bg["center"]), size=_vecstr(bg["half"]))
    add_marker_geoms(bbase, markers[0])

    parent_el = bbase
    for i in range(1, 5):
        bname = f"link{i}"
        ent, bg = bodies[bname], body_geom[bname]
        bel = ET.SubElement(parent_el, "body", name=bname,
                            pos=_vecstr(ent["pos_in_parent_m"]), gravcomp="1")
        j = joints[i - 1]
        ET.SubElement(bel, "joint", name=j["name"], type="hinge", pos="0 0 0",
                      axis=_vecstr(j["axis_direction_cad"]),
                      range=f"{_f(ranges_rad[i - 1][0])} {_f(ranges_rad[i - 1][1])}",
                      damping=_f(ref["joint_damping_Nms"]))
        ET.SubElement(bel, "inertial", pos=_vecstr(bg["inertial"][0]),
                      mass=_f(bg["inertial"][1]), diaginertia=_vecstr(bg["inertial"][2]))
        for key in ent["parts"]:
            ET.SubElement(bel, "geom", {"class": "visual"}, name=f"vis_{key}",
                          type="mesh", mesh=key, material=f"mat_{bname}")
        ET.SubElement(bel, "geom", {"class": "collision"}, name=f"col_{bname}",
                      type="box", pos=_vecstr(bg["center"]), size=_vecstr(bg["half"]))
        if bname == "link4":
            Tt = np.array(tcp["T_link4_tcp"])
            ET.SubElement(bel, "site", {"class": "framesite"}, name=tcp["site_name"],
                          type="sphere", pos=_vecstr(Tt[:3, 3]),
                          quat=_vecstr(_mat2quat(Tt[:3, :3])))
        if bname in imu_by_body:
            m = imu_by_body[bname]
            Ts = np.array(m["T_body_sensor"])
            ET.SubElement(bel, "site", {"class": "framesite"}, name=m["site_name"],
                          type="box", size="0.006 0.004 0.001", pos=_vecstr(Ts[:3, 3]),
                          quat=_vecstr(_mat2quat(Ts[:3, :3])), rgba="0.1 0.3 0.9 0.6")
        add_marker_geoms(bel, markers[i])
        parent_el = bel

    contact = ET.SubElement(root, "contact")
    for b1, b2 in _ADJACENT_PAIRS:
        ET.SubElement(contact, "exclude", body1=b1, body2=b2)

    act = ET.SubElement(root, "actuator")
    # Timed-pulse plant: one fixed-reference-torque motor per joint (NOT a
    # position/velocity servo).  Runtime writes ctrl = electrical direction
    # (+/-1) * drive_torque_Nm; gear carries the physical motor direction
    # sign so positive ctrl with gear=-1 still drives the joint negatively.
    drive_torque = np.asarray(ref["drive_torque_Nm"], dtype=float)
    motor_signs = np.asarray(ref["motor_direction_signs"], dtype=float)
    if drive_torque.shape != (len(joint_names),) or motor_signs.shape != (len(joint_names),):
        raise ValueError("drive_torque_Nm and motor_direction_signs need one entry per joint")
    for i, jn in enumerate(joint_names):
        ET.SubElement(act, "motor", name=f"ACT_{jn}", joint=jn,
                      gear=_f(motor_signs[i]),
                      ctrlrange=f"-{_f(drive_torque[i])} {_f(drive_torque[i])}")

    sen = ET.SubElement(root, "sensor")
    for m in imus:
        ET.SubElement(sen, "gyro", name=m["sensor_names"]["gyro"], site=m["site_name"])
        ET.SubElement(sen, "accelerometer", name=m["sensor_names"]["accel"],
                      site=m["site_name"])

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="unicode")
    with open(path, "a") as fh:
        fh.write("\n")


# ---------------------------------------------------------------- URDF writer

def _write_urdf(path, T_world_cad, bodies, body_geom, mesh_files,
                joints, ranges_rad, ref, imus, tcp, markers):
    R_wc = T_world_cad[:3, :3]
    t_wc = T_world_cad[:3, 3]
    rpy_wc = _mat2rpy(R_wc)
    body_names = ["base", "link1", "link2", "link3", "link4"]

    def rpy_of(R):
        return _mat2rpy(R)

    root = ET.Element("robot", name="finger_4dof_real_cad")
    root.append(ET.Comment(" Kinematics identical to finger.xml (MJCF). World->base fixed "
                           "joint carries world_from_cad. Dynamics numbers are UNIDENTIFIED "
                           "reference values (bbox inertia, volume*density=1000 kg/m^3); "
                           "effort/velocity limits are software reference bounds, not "
                           "measured worm-drive limits. "))
    for name, rgba in ([(f"mat_{b}", _BODY_RGBA[b]) for b in body_names]
                       + [("mat_marker_tab", "0.95 0.95 0.95 1")]):
        m_el = ET.SubElement(root, "material", name=name)
        ET.SubElement(m_el, "color", rgba=rgba)

    def add_link(name, parts, bg, mat, extra_visuals=()):
        l_el = ET.SubElement(root, "link", name=name)
        center, half, (ixx, iyy, izz) = bg["center"], bg["half"], bg["inertial"][2]
        mass = bg["inertial"][1]
        inert = ET.SubElement(l_el, "inertial")
        ET.SubElement(inert, "origin", xyz=_vecstr(center))
        ET.SubElement(inert, "mass", value=_f(mass))
        ET.SubElement(inert, "inertia", ixx=_f(ixx), ixy="0", ixz="0",
                      iyy=_f(iyy), iyz="0", izz=_f(izz))
        for key in parts:
            v = ET.SubElement(l_el, "visual")
            ET.SubElement(v, "origin", xyz="0 0 0", rpy="0 0 0")
            g = ET.SubElement(v, "geometry")
            ET.SubElement(g, "mesh", filename=mesh_files[key])
            ET.SubElement(v, "material", name=mat)
        for (size, pos, rpy, mtl) in extra_visuals:
            v = ET.SubElement(l_el, "visual")
            ET.SubElement(v, "origin", xyz=_vecstr(pos), rpy=_vecstr(rpy))
            g = ET.SubElement(v, "geometry")
            ET.SubElement(g, "box", size=_vecstr(size))
            ET.SubElement(v, "material", name=mtl)
        c = ET.SubElement(l_el, "collision")
        ET.SubElement(c, "origin", xyz=_vecstr(center))
        g = ET.SubElement(c, "geometry")
        ET.SubElement(g, "box", size=_vecstr(half * 2.0))

    marker_visuals = {b: [] for b in body_names}
    for m in markers:
        T = np.array(m["T_body_marker"])
        mnt = m["mounting"]
        half_xy = m["marker_size_m"] / 2.0 + m["quiet_zone_m"]
        if mnt["type"] == "side_tab":
            size = np.array([half_xy * 2, half_xy * 2, mnt["tab_plate_mm"][2] * 1e-3])
            xyz = np.array(mnt["tab_center_body_m"], dtype=float)
        else:
            size = np.array([half_xy * 2, half_xy * 2, mnt["plate_thickness_mm"] * 1e-3])
            xyz = np.array(mnt["plate_center_cad_mm"], dtype=float) * 1e-3
        marker_visuals[m["body"]].append(
            (size, xyz, rpy_of(T[:3, :3]), "mat_marker_tab"))

    ET.SubElement(root, "link", name="world")
    add_link("base", bodies["base"]["parts"], body_geom["base"], "mat_base",
             extra_visuals=marker_visuals["base"])
    j_tb = ET.SubElement(root, "joint", name="world_to_base", type="fixed")
    ET.SubElement(j_tb, "origin", xyz=_vecstr(t_wc), rpy=_vecstr(rpy_wc))
    ET.SubElement(j_tb, "parent", link="world")
    ET.SubElement(j_tb, "child", link="base")

    for i in range(1, 5):
        bname = f"link{i}"
        add_link(bname, bodies[bname]["parts"], body_geom[bname], f"mat_{bname}",
                 extra_visuals=marker_visuals[bname])
        j = joints[i - 1]
        j_el = ET.SubElement(root, "joint", name=j["name"], type="revolute")
        ET.SubElement(j_el, "origin", xyz=_vecstr(bodies[bname]["pos_in_parent_m"]),
                      rpy="0 0 0")
        ET.SubElement(j_el, "parent", link=body_names[i - 1])
        ET.SubElement(j_el, "child", link=bname)
        ET.SubElement(j_el, "axis", xyz=_vecstr(j["axis_direction_cad"]))
        ET.SubElement(j_el, "limit", lower=_f(ranges_rad[i - 1][0]),
                      upper=_f(ranges_rad[i - 1][1]),
                      effort=_f(ref["drive_torque_Nm"][i - 1]), velocity="3.0")
        ET.SubElement(j_el, "dynamics", damping=_f(ref["joint_damping_Nms"]),
                      friction="0")

    def add_fixed_frame(parent_link, name, T, visual=None):
        l_el = ET.SubElement(root, "link", name=name)
        inert = ET.SubElement(l_el, "inertial")
        # link frame sits at the frame pose, so its (negligible) mass is at the
        # link origin by definition
        ET.SubElement(inert, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(inert, "mass", value="1e-09")
        ET.SubElement(inert, "inertia", ixx="1e-12", ixy="0", ixz="0",
                      iyy="1e-12", iyz="0", izz="1e-12")
        if visual is not None:
            radius, rgba = visual
            v = ET.SubElement(l_el, "visual")
            ET.SubElement(v, "origin", xyz="0 0 0", rpy="0 0 0")
            g = ET.SubElement(v, "geometry")
            ET.SubElement(g, "sphere", radius=_f(radius))
            m_el = ET.SubElement(v, "material", name=f"mat_{name}")
            ET.SubElement(m_el, "color", rgba=rgba)
        j_el = ET.SubElement(root, "joint", name=f"{name}_joint", type="fixed")
        ET.SubElement(j_el, "origin", xyz=_vecstr(T[:3, 3]), rpy=_vecstr(rpy_of(T[:3, :3])))
        ET.SubElement(j_el, "parent", link=parent_link)
        ET.SubElement(j_el, "child", link=name)

    add_fixed_frame("link4", tcp["site_name"], np.array(tcp["T_link4_tcp"]),
                    visual=(0.002, "0.9 0.1 0.1 1"))
    for m in imus:
        add_fixed_frame(m["body"], m["site_name"], np.array(m["T_body_sensor"]),
                        visual=(0.004, "0.1 0.3 0.9 1"))
    for m in markers:
        add_fixed_frame(m["body"], f"marker_{m['id']}", np.array(m["T_body_marker"]))

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="unicode")
    with open(path, "a") as fh:
        fh.write("\n")


# ---------------------------------------------------------------- entry point

def main() -> None:
    manifest = build_model()
    print("build_model OK")
    print(f"mjcf_path:     {manifest['mjcf_path']}")
    print(f"urdf_path:     {manifest['urdf_path']}")
    print(f"manifest_path: {manifest['manifest_path']}")
    print(f"meshes:        {len(manifest['mesh_files'])} STL files")
    print("markers:       " + ", ".join(
        f"ID{m['id']}:{m['body']}/{m['mounting']['type']}" for m in manifest["markers"]))
    print("imus:          " + ", ".join(
        f"{m['name']}:{m['body']}/{m['mounting_provenance']}" for m in manifest["imus"]))
    print(f"joints:        {', '.join(j['name'] for j in manifest['joints'])}")


if __name__ == "__main__":
    main()
