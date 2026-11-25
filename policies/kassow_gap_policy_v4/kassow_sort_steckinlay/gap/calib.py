"""What the real cell knows without looking: calibration, fixture geometry, sizes, and the task's start pose.

None of it is simulator state. The crate is fixed and calibrated (scene.py), the tray is a fixed fixture,
the carton's size is its datasheet's, and its start pose is the task's (fixed by agreement, 2026-11-24).
World frame = the robosim world: the work-surface frame lifted by the table height.
"""
import numpy as np

import kassow_task as kt

H = float(kt.twin.height)
CRATE_P = np.asarray(kt.twin.crate_origin, float) + [0.0, 0.0, H]
CRATE_R = kt.twin.crate_rotation
CRATE_NORMAL = CRATE_R.apply([0.0, 0.0, 1.0])


TILT_RANGE = (kt.twin.START_TILT_DEG - 10.0, kt.twin.START_TILT_DEG + 10.0)
"""The tilt the carton can stand at in the tray (task spec for the paper: 23 +- 10 deg)."""


def carton_pose(tilt_deg: float) -> np.ndarray:
    """Where a carton leaning at ``tilt_deg`` sits in the tray (rim + floor + foam stopper), world frame."""
    x = np.array(kt.carton_xform(tilt_deg), float)
    x[2] += H
    return x


def carton_prior() -> np.ndarray:
    """The middle of the range, the anchor of the fit."""
    return carton_pose(kt.twin.START_TILT_DEG)


def carton_starts(n: int = 5) -> list:
    """Starting guesses across the tilt range, so the fit does not settle near the middle by default."""
    return [carton_pose(t) for t in np.linspace(*TILT_RANGE, n)]


FIT_SIGMA = (0.02, np.radians(15.0))  # the anchor's spread: 2 cm, 15 deg, wide enough for +-10 deg of tilt


def tray_walls() -> list:
    """The tray's walls and divider as (world xform, half extents): the fixtures that can hide the carton."""
    return [((s.xform[0], s.xform[1], s.xform[2] + H, *s.xform[3:]), tuple(s.shape.half_extents))
            for s in kt.twin.scene._specs
            if type(s).__name__ == "StaticSpec" and s.name.startswith(("tray_side", "tray_end", "pocket_divider"))]
