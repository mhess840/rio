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
package version this was written against (2026-11-24). :func:`changed_sources`
reports when the package's files differ from that version.

Frames: ``world`` is the twin's world, the table's work surface lifted by the
table height. ``base`` is the Kassow base, as the controller reports poses.
The controller's TCP is the flange; the twin's TCP is 0.19 m further out along
the flange's z axis (between the AG95 finger pads).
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

DEFAULT_PACKAGE = Path.home() / "gap_package" / "kassow_gap_package" / "kassow_sort_steckinlay"
"""Where the extracted package's twin folder lives unless ``--package`` or ``$RIO_GAP_TWIN`` says otherwise."""

TCP_OFFSET_M = 0.19
"""Twin TCP (AG95 pads) along the flange's z axis, ``GripperSpec(tcp_offset=(0, 0, .19))`` in ``scene.py``."""

JAW_STROKE_M = 0.095
"""AG95 jaw distance at opening 1.0; the twin's gripper ``span``."""

START_TILT_DEG = 23.0
"""The demonstrated carton tilt from vertical (``scene.START_TILT_DEG``)."""

# The tray (``scene.py``): centre in the work-surface frame and its wall slabs as (name, half extents, centre).
_TRAY_X, _TRAY_Y = 0.298, 0.058
_TRAY_HALF = (0.1105, 0.17655)  # the tray floor slab: the tray's outline
_TRAY_WALLS = (
    *((f"tray_side_{s}", (0.003, 0.17655, 0.045), (_TRAY_X + s * 0.1075, _TRAY_Y, 0.109)) for s in (-1, 1)),
    *((f"tray_end_{s}", (0.1045, 0.007, 0.045), (_TRAY_X, _TRAY_Y + s * 0.16955, 0.109)) for s in (-1, 1)),
    ("pocket_divider", (0.1045, 0.006, 0.043), (_TRAY_X, _TRAY_Y, 0.107)),
)

# The crate (``scene.py``): origin in the work-surface frame and its tilt about x.
_CRATE_ORIGIN = (-0.1968, -0.23, 0.010)
"""The crate frame's origin: centre of its front bottom edge (the frame's y = 0 is the front wall's outside)."""
_CRATE_HALF_X = 0.29845
CRATE_SUPPORT_M = 0.105
"""Height of the support under the crate's back edge, measured 2026-11-24 (``scene.json`` says 4.5 in)."""
CRATE_DEPTH_M = 0.3715
"""The crate's depth (14 5/8 in, tape measure): the slanted side from the table to the support."""
_CRATE_TILT_DEG = 17.1

# How the carton rests in the tray (``gap/kassow_task.py``).
_TRAY_FLOOR_Z = 0.064
_RIM_Z = 0.154
_RIM_Y = -0.0746
_CARTON_X = 0.2956
_CARTON_HALF = (0.1016, 0.012, 0.0762)
_CARTON_YAW_DEG = -1.45

KNOWN_SOURCES = {
    "scene.py": "997165621a36dc0d",
    "gap/kassow_task.py": "c1ad80e86142ac3e",
    "gap/calib.py": "9fa292b65d321ece",
    "assets/scene.json": "64368999cea6b72f",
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
    """

    table_height_m: float
    world_from_base: np.ndarray

    @classmethod
    def from_scene(cls, scene: dict) -> Frames:
        """Frames from ``scene.json``: the measured base mount on the work surface plus the table height."""
        height = float(scene["table"]["height_above_floor_m"])
        mount = np.asarray(scene["robot"]["base_pose_work_surface"], dtype=float)
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(mount[3:7]).as_matrix()
        pose[:3, 3] = mount[:3] + np.array([0.0, 0.0, height])
        return cls(table_height_m=height, world_from_base=pose)

    def world_from_flange(self, eef_pose: np.ndarray) -> np.ndarray:
        """``4 x 4`` flange pose in the world from the controller's pose6 (xyz, rotation vector) in the base."""
        pose = np.asarray(eef_pose, dtype=float).reshape(-1)[:6]
        base_from_flange = np.eye(4)
        base_from_flange[:3, :3] = Rotation.from_rotvec(pose[3:6]).as_matrix()
        base_from_flange[:3, 3] = pose[:3]
        return self.world_from_base @ base_from_flange

    def world_tcp(self, eef_pose: np.ndarray) -> np.ndarray:
        """``4 x 4`` twin TCP pose in the world from the controller's flange pose6."""
        flange = self.world_from_flange(eef_pose)
        tcp = flange.copy()
        tcp[:3, 3] = flange[:3, 3] + flange[:3, :3] @ [0.0, 0.0, TCP_OFFSET_M]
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


def carton_xform(tilt_deg: float, yaw_deg: float = _CARTON_YAW_DEG, dx: float = 0.0, dy: float = 0.0) -> tuple:
    """The carton resting in the tray at ``tilt_deg`` from vertical, work-surface frame (x, y, z, qx, qy, qz, qw).

    Same construction as ``kassow_task.carton_xform``: the back face through the tray rim, the bottom-back
    edge on the tray floor.
    """
    rot = Rotation.from_euler("xz", [tilt_deg, yaw_deg], degrees=True)  # about x, then about the fixed z
    edge = np.array([_CARTON_X + dx, _RIM_Y + (_RIM_Z - _TRAY_FLOOR_Z) * np.tan(np.radians(tilt_deg)) + dy, _TRAY_FLOOR_Z])
    center = edge - rot.apply([0.0, -_CARTON_HALF[1], -_CARTON_HALF[2]])
    return (*center.tolist(), *rot.as_quat().tolist())


@dataclass(frozen=True)
class FixtureShift:
    """How far the real crate and tray stand from where ``scene.py`` puts them (work-surface frame, m).

    ``scene.py`` registered the crate and tray to the recorded grasp and release poses. The cell's
    own tape measures (``scene.json`` ``objects``, 2026-11-23, checked against depth within about
    1 in) put the crate 0.116 m and the tray 0.055 m further from the robot; the camera images of
    2026-11-24 agree with the tape measures. The crate's tilt follows from its 10.5 cm support: 16.4 deg.
    """

    crate: tuple[float, float] = (0.0, 0.0)
    tray: tuple[float, float] = (0.0, 0.0)
    crate_tilt_deg: float = _CRATE_TILT_DEG

    @classmethod
    def measured(cls, scene: dict) -> FixtureShift:
        """Shift from ``scene.py`` to the tape-measured front-left corners of crate and tray."""
        half_x, half_y = (0.5 * v for v in scene["table"]["size_in"])
        objects = {o["name"]: o["table_in"] for o in scene["objects"]}

        def corner(name: str) -> np.ndarray:
            box = objects[name]
            return np.array([box["x_from"] - half_x, box["y_from"] - half_y]) * 0.0254

        crate = corner("crate") - [_CRATE_ORIGIN[0] - _CRATE_HALF_X, _CRATE_ORIGIN[1]]
        tray = corner("pickup_tray") - [_TRAY_X - _TRAY_HALF[0], _TRAY_Y - _TRAY_HALF[1]]
        return cls(
            crate=(float(crate[0]), float(crate[1])),
            tray=(float(tray[0]), float(tray[1])),
            crate_tilt_deg=float(np.degrees(np.arcsin(CRATE_SUPPORT_M / CRATE_DEPTH_M))),
        )


def kassow_task_module(folder: Path, shift: FixtureShift | None = None) -> types.ModuleType:
    """A stand-in for the package's ``kassow_task`` with what ``gap/calib.py`` reads from it.

    ``calib`` uses ``twin.height``, ``twin.crate_origin``, ``twin.crate_rotation``,
    ``twin.START_TILT_DEG``, ``twin.scene._specs`` (the tray walls, as ``StaticSpec``
    objects with ``name``, ``xform`` and ``shape.half_extents``) and ``carton_xform``.

    Args:
        folder: The package's twin folder.
        shift: Where the real crate and tray stand relative to ``scene.py``; None keeps ``scene.py``.
    """
    shift = shift or FixtureShift()
    tray_dx, tray_dy = shift.tray

    class StaticSpec:  # calib.tray_walls() selects specs by this class name
        def __init__(self, name: str, half: tuple, at: tuple) -> None:
            self.name = name
            self.xform = (at[0] + tray_dx, at[1] + tray_dy, at[2], 0.0, 0.0, 0.0, 1.0)
            self.shape = types.SimpleNamespace(half_extents=half)

    def shifted_carton(tilt_deg: float, yaw_deg: float = _CARTON_YAW_DEG, dx: float = 0.0, dy: float = 0.0) -> tuple:
        return carton_xform(tilt_deg, yaw_deg, dx + tray_dx, dy + tray_dy)

    height = float(scene_data(folder)["table"]["height_above_floor_m"])
    twin = types.SimpleNamespace(
        height=height,
        crate_origin=np.array(_CRATE_ORIGIN) + np.array([*shift.crate, 0.0]),
        crate_rotation=Rotation.from_euler("x", shift.crate_tilt_deg, degrees=True),
        START_TILT_DEG=START_TILT_DEG,
        scene=types.SimpleNamespace(_specs=[StaticSpec(n, h, a) for n, h, a in _TRAY_WALLS]),
    )
    module = types.ModuleType("kassow_task")
    module.__doc__ = "rio.apps.kassow.gap.twin: the GaP twin's fixed geometry for the real cell"
    module.twin = twin  # ty: ignore[unresolved-attribute]
    module.carton_xform = shifted_carton  # ty: ignore[unresolved-attribute]
    module.SPACE = 1  # ty: ignore[unresolved-attribute]
    return module
