# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""The GaP package's twin geometry and frames, without RoboSimStudio.

The graph scripts of the GaP package (``kassow_sort_steckinlay/gap``) import
``kassow_task``, which builds the whole simulator scene. On the real cell they
only need a few fixed numbers from it: the table height, the crate's pose, the
tray walls that can hide the carton, the carton's resting pose for a tilt, and
the demonstrated start tilt. :func:`kassow_task_module` provides exactly those
under the same names, so the package's scripts run unchanged.

The numbers are copied from ``scene.py`` and ``gap/kassow_task.py`` of the
package version this was written against (2026-11-25). :func:`changed_sources`
reports when the package's files differ from that version.

Frames: ``world`` is the twin's world, the table's work surface lifted by the
table height. ``base`` is the Kassow base, as the controller reports poses.
The controller's TCP is the flange; the twin's TCP is further out along the
flange's z axis, between the finger pads (``Frames.tcp_offset_m``).
"""

from __future__ import annotations

import hashlib
import json
import os
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from rio.apps.kassow import gripper as mounted
from rio.apps.kassow.gripper import PolicyGripper

DEFAULT_PACKAGE = Path(__file__).resolve().parents[4] / "policies" / "kassow_gap_policy_v5" / "kassow_sort_steckinlay"
"""The repo copy of the package's twin folder, used unless ``--package`` or ``$RIO_GAP_TWIN`` says otherwise."""

TCP_OFFSET_M = 0.242
"""TCP of the AG95 packages (v4, v5) along the flange's z axis. They model an AG95 (0.19 m) on a 22 mm spacer
with 30 mm longer fingers to match the fingertips measured at 245 mm (2026-11-25); the gripper is in fact an
AG-105-145 on the same 22 mm stack, fingertips 257 mm out when shut (2026-12-18). An AG-105 package brings its own TCP
(``kin.TCP_OFFSET``), checked by :func:`check_tcp_offset`."""


AG95_PACKAGE = PolicyGripper.from_model(None)
"""The widths of a package that declares no gripper (all packages before 2026-12-18)."""


def check_tcp_offset(tcp_offset_m: float, gripper: PolicyGripper) -> float:
    """The package's TCP distance from the flange, if it fits the gripper it declares.

    Raises:
        ValueError: An AG95 package's TCP differs from :data:`TCP_OFFSET_M`, or an AG-105 package's TCP is not
            on the finger pads of the mounted gripper when shut.
    """
    tcp = float(tcp_offset_m)
    if gripper.legacy_ag95:
        if not np.isclose(tcp, TCP_OFFSET_M):
            raise ValueError(f"AG95 package TCP {tcp} m, the cell's is {TCP_OFFSET_M} m")
        return tcp
    tip = mounted.FINGERTIP_FROM_FLANGE_M[0]
    if not tip - mounted.PAD_LENGTH_M <= tcp <= tip:
        raise ValueError(
            f"{gripper.model} package TCP {tcp} m is not on the pads ({tip - mounted.PAD_LENGTH_M:.4f}..{tip} m "
            f"from the flange, {mounted.MODEL} on its {1000 * mounted.ADAPTER_PLATE_M:.0f} mm stack)"
        )
    return tcp


START_TILT_DEG = 23.0
"""The demonstrated carton tilt from vertical (``scene.START_TILT_DEG``)."""

# The tray (``scene.py``, measured at the cell 2026-11-24/25): outer edges and heights, work-surface frame (m).
_TRAY_X0, _TRAY_X1, _TRAY_Y0, _TRAY_Y1 = 0.1778, 0.4159, -0.0635, 0.2921
_TRAY_WALL_TOP, _DIVIDER_TOP, _TRAY_FLOOR_Z = 0.108, 0.102, 0.025
_FRONT_RIM_T = 0.01905
"""The tray's front end: one solid rim, 3/4 in thick; the carton leans on its inner top edge."""
_TRAY_X, _TRAY_Y = (_TRAY_X0 + _TRAY_X1) / 2, (_TRAY_Y0 + _TRAY_Y1) / 2
_TRAY_HX, _TRAY_HY = (_TRAY_X1 - _TRAY_X0) / 2, (_TRAY_Y1 - _TRAY_Y0) / 2
_TRAY_WALLS = (
    *(
        (
            f"tray_side_{s}",
            (0.003, _TRAY_HY, _TRAY_WALL_TOP / 2),
            (_TRAY_X + s * (_TRAY_HX - 0.003), _TRAY_Y, _TRAY_WALL_TOP / 2),
        )
        for s in (-1, 1)
    ),
    (
        "tray_end_-1",
        (_TRAY_HX - 0.006, _FRONT_RIM_T / 2, _TRAY_WALL_TOP / 2),
        (_TRAY_X, _TRAY_Y0 + _FRONT_RIM_T / 2, _TRAY_WALL_TOP / 2),
    ),
    ("tray_end_1", (_TRAY_HX - 0.006, 0.007, _TRAY_WALL_TOP / 2), (_TRAY_X, _TRAY_Y1 - 0.007, _TRAY_WALL_TOP / 2)),
    ("pocket_divider", (_TRAY_HX - 0.006, 0.006, _DIVIDER_TOP / 2), (_TRAY_X, _TRAY_Y0 + 0.197, _DIVIDER_TOP / 2)),
)

# The crate (``scene.py``): origin in the work-surface frame and its tilt about x.
_CRATE_ORIGIN = (-0.1968, -0.1143, 0.010)
"""The crate frame's origin: centre of its front bottom edge (the frame's y = 0 is the front wall's outside)."""
_CRATE_TILT_DEG = 16.4
"""asin(0.105 / 0.3715): the crate's back edge on its 10.5 cm support."""

# How the carton rests in the front pocket (``scene.carton_rest``): front face on the rim's inner top edge,
# bottom edge on the pocket floor, the foam stopper behind it.
_RIM_Z = _TRAY_WALL_TOP
_RIM_Y = _TRAY_Y0 + _FRONT_RIM_T
_CARTON_X = _TRAY_X - 0.0024
_CARTON_HALF = (0.1016, 0.012, 0.0762)
_CARTON_YAW_DEG = -1.45

KNOWN_SOURCES = {
    "scene.py": "a4cb32ec1cb394c2",
    "gap/kassow_task.py": "e621508c98a34b68",
    "gap/calib.py": "9fa292b65d321ece",
    "assets/scene.json": "410f25c2bfbc6287",
}
"""First 16 hex digits of the SHA-256 of the package files the numbers above come from."""


def package_dir(path: Path | None = None) -> Path:
    """The twin folder of the GaP package: ``path``, else ``$RIO_GAP_TWIN``, else :data:`DEFAULT_PACKAGE`.

    Raises:
        FileNotFoundError: The folder has no ``gap/`` or ``assets/scene.json``.
    """
    folder = Path(path or os.environ.get("RIO_GAP_TWIN") or DEFAULT_PACKAGE).expanduser().resolve()
    for need in ("gap", "assets/scene.json"):
        if not (folder / need).exists():
            raise FileNotFoundError(f"{folder} is not the GaP twin folder (no {need})")
    return folder


def changed_sources(folder: Path) -> list[str]:
    """Package files that differ from the version the numbers in this module were copied from."""
    changed = []
    for name, digest in KNOWN_SOURCES.items():
        path = folder / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()[:16] != digest:
            changed.append(name)
    return changed


def scene_data(folder: Path) -> dict:
    """The package's ``assets/scene.json``."""
    return json.loads((folder / "assets" / "scene.json").read_text())


@dataclass(frozen=True)
class Frames:
    """Transforms between the twin's world and the Kassow base.

    Attributes:
        table_height_m: Work surface above the world origin (the floor).
        world_from_base: ``4 x 4`` pose of the Kassow base in the world.
        tcp_offset_m: The package's TCP (between the pads) along the flange's z axis.
        gripper: How the package's jaw widths map to the mounted gripper's opening.
    """

    table_height_m: float
    world_from_base: np.ndarray
    tcp_offset_m: float = TCP_OFFSET_M
    gripper: PolicyGripper = AG95_PACKAGE

    @classmethod
    def from_scene(cls, scene: dict, tcp_offset_m: float = TCP_OFFSET_M) -> Frames:
        """Frames from ``scene.json``: the measured base mount on the work surface plus the table height, and the
        gripper the package declares (``gripper.model``; none: AG95)."""
        height = float(scene["table"]["height_above_floor_m"])
        mount = np.asarray(scene["robot"]["base_pose_work_surface"], dtype=float)
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(mount[3:7]).as_matrix()
        pose[:3, 3] = mount[:3] + np.array([0.0, 0.0, height])
        model = scene.get("gripper", {}).get("model")
        return cls(table_height_m=height, world_from_base=pose, tcp_offset_m=tcp_offset_m,
                   gripper=PolicyGripper.from_model(model))  # fmt: skip

    def world_from_flange(self, eef_pose: np.ndarray) -> np.ndarray:
        """``4 x 4`` flange pose in the world from the controller's pose6 (xyz, rotation vector) in the base."""
        pose = np.asarray(eef_pose, dtype=float).reshape(-1)[:6]
        base_from_flange = np.eye(4)
        base_from_flange[:3, :3] = Rotation.from_rotvec(pose[3:6]).as_matrix()
        base_from_flange[:3, 3] = pose[:3]
        return self.world_from_base @ base_from_flange

    def world_tcp(self, eef_pose: np.ndarray) -> np.ndarray:
        """``4 x 4`` TCP pose (between the pads) in the world from the controller's flange pose6."""
        flange = self.world_from_flange(eef_pose)
        tcp = flange.copy()
        tcp[:3, 3] = flange[:3, 3] + flange[:3, :3] @ [0.0, 0.0, self.tcp_offset_m]
        return tcp

    def to_world(self, base_from_x: np.ndarray) -> np.ndarray:
        """``4 x 4`` pose in the world from one in the base."""
        return self.world_from_base @ np.asarray(base_from_x, dtype=float)


def se3(pose: np.ndarray) -> dict:
    """``4 x 4`` pose as the GaP ``Se3`` dict (position, rotation as w, x, y, z)."""
    x, y, z, w = Rotation.from_matrix(pose[:3, :3]).as_quat()
    p = pose[:3, 3]
    return {
        "position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
        "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)},
    }


def from_se3(pose: dict) -> np.ndarray:
    """GaP ``Se3`` dict as a ``4 x 4`` pose."""
    p, q = pose["position"], pose["rotation"]
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    out[:3, 3] = [p["x"], p["y"], p["z"]]
    return out


def yaw_slack(yaw_deg: float) -> float:
    """How far a carton turned by ``yaw_deg`` stands back from the rim so its nearer end just touches it."""
    return _CARTON_HALF[0] * abs(np.sin(np.radians(yaw_deg)))


def carton_xform(tilt_deg: float, yaw_deg: float = _CARTON_YAW_DEG, dx: float = 0.0, dy: float = 0.0) -> tuple:
    """The carton resting in the tray at ``tilt_deg`` from vertical, work-surface frame (x, y, z, qx, qy, qz, qw).

    Same construction as ``scene.carton_rest``: the front face on the rim's inner top edge, the bottom edge on
    the pocket floor; ``dx`` and ``dy`` shift it as ``kassow_task.carton_xform`` does.
    """
    rot = Rotation.from_euler("xz", [tilt_deg, yaw_deg], degrees=True)  # about x, then about the fixed z
    edge = np.array(
        [
            _CARTON_X + dx,
            _RIM_Y + yaw_slack(yaw_deg) + (_RIM_Z - _TRAY_FLOOR_Z) * np.tan(np.radians(tilt_deg)) + dy,
            _TRAY_FLOOR_Z,
        ]
    )
    center = edge - rot.apply([0.0, -_CARTON_HALF[1], -_CARTON_HALF[2]])
    return (*center.tolist(), *rot.as_quat().tolist())


def kassow_task_module(folder: Path) -> types.ModuleType:
    """A stand-in for the package's ``kassow_task`` with what ``gap/calib.py`` reads from it.

    ``calib`` uses ``twin.height``, ``twin.crate_origin``, ``twin.crate_rotation``,
    ``twin.START_TILT_DEG``, ``twin.scene._specs`` (the tray walls, as ``StaticSpec``
    objects with ``name``, ``xform`` and ``shape.half_extents``) and ``carton_xform``.

    Args:
        folder: The package's twin folder.
    """

    class StaticSpec:  # calib.tray_walls() selects specs by this class name
        def __init__(self, name: str, half: tuple, at: tuple) -> None:
            self.name = name
            self.xform = (*at, 0.0, 0.0, 0.0, 1.0)
            self.shape = types.SimpleNamespace(half_extents=half)

    height = float(scene_data(folder)["table"]["height_above_floor_m"])
    twin = types.SimpleNamespace(
        height=height,
        crate_origin=np.array(_CRATE_ORIGIN),
        crate_rotation=Rotation.from_euler("x", _CRATE_TILT_DEG, degrees=True),
        START_TILT_DEG=START_TILT_DEG,
        scene=types.SimpleNamespace(_specs=[StaticSpec(n, h, a) for n, h, a in _TRAY_WALLS]),
    )
    module = types.ModuleType("kassow_task")
    module.__doc__ = "rio.apps.kassow.gap.twin: the GaP twin's fixed geometry for the real cell"
    module.twin = twin  # ty: ignore[unresolved-attribute]
    module.carton_xform = carton_xform  # ty: ignore[unresolved-attribute]
    module.SPACE = 1  # ty: ignore[unresolved-attribute]
    return module
