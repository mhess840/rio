# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""Calibrated RealSense cameras of the Kassow cell, versioned with the code.

The hand-eye fits (``graph.handeye`` for fixed cameras, ``graph.wristeye`` for the
wrist camera, branch ``graph-handeye``) write their results to the git-ignored
``experiments/graph/calibration/handeye/<role>.json``. The reviewed copies live in
``rio/apps/kassow/calibration/`` so every experiment and every checkout sees the same
values. After a new calibration, copy the new JSON over the packaged one.

Frames: ``base`` is the Kassow base (URDF root), ``tcp`` the TCP the controller reports
(the flange). Camera frames follow OpenCV: x right, y down, z along the optical axis.

    from rio.apps.kassow.camera_calibration import camera_calibration

    cal = camera_calibration("261222078043")
    base_from_camera = cal.base_from_camera_at()          # fixed camera
    wrist = camera_calibration("112322070077")
    base_from_wrist = wrist.base_from_camera_at(eef_pose)  # needs the TCP pose
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PACKAGED_CALIBRATION_DIR = Path(__file__).resolve().parent / "calibration"


@dataclass(frozen=True)
class CameraCalibration:
    """Intrinsics and mount of one camera.

    Attributes:
        role: ``wrist``, ``overview`` or ``jev`` (the file name it came from).
        serial: RealSense serial number.
        fitted: ISO time of the hand-eye fit.
        width: Image width in pixels.
        height: Image height in pixels.
        camera_matrix: ``3 x 3`` pinhole matrix.
        dist: OpenCV distortion coefficients.
        base_from_camera: ``4 x 4`` camera pose in the base frame; None for the wrist camera.
        tcp_from_camera: ``4 x 4`` camera pose in the TCP frame; None for fixed cameras.
        loo_rms_mm: Leave-one-out error of the fit, rms.
        loo_max_mm: Leave-one-out error of the fit, worst sample.
    """

    role: str
    serial: str
    fitted: str
    width: int
    height: int
    camera_matrix: np.ndarray
    dist: np.ndarray
    base_from_camera: np.ndarray | None
    tcp_from_camera: np.ndarray | None
    loo_rms_mm: float
    loo_max_mm: float

    @property
    def is_wrist(self) -> bool:
        """True when the camera rides on the TCP."""
        return self.tcp_from_camera is not None

    def base_from_camera_at(self, eef_pose: np.ndarray | None = None) -> np.ndarray:
        """Camera pose in the base frame.

        Args:
            eef_pose: TCP pose6 (xyz in metres, rotation vector) the arm stood at when the
                image was taken; required for the wrist camera, ignored for fixed cameras.

        Raises:
            ValueError: If the wrist camera is asked without ``eef_pose``.
        """
        if self.tcp_from_camera is None:
            assert self.base_from_camera is not None
            return self.base_from_camera.copy()
        if eef_pose is None:
            raise ValueError(f"camera {self.serial} rides on the TCP; pass the eef_pose of the image")
        pose = np.asarray(eef_pose, dtype=float).reshape(-1)[:6]
        base_from_tcp = np.eye(4)
        base_from_tcp[:3, :3] = Rotation.from_rotvec(pose[3:6]).as_matrix()
        base_from_tcp[:3, 3] = pose[:3]
        return base_from_tcp @ self.tcp_from_camera

    @classmethod
    def from_json(cls, path: Path) -> CameraCalibration:
        """Read a hand-eye result file as ``handeye`` / ``wristeye`` write it."""
        data = json.loads(Path(path).read_text())
        intr = data["intrinsics"]
        stats = data.get("stats", {})
        matrix = np.array([[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]])

        def pose(key: str) -> np.ndarray | None:
            return np.array(data[key], dtype=float) if key in data else None

        return cls(
            role=Path(path).stem,
            serial=str(data["camera_serial"]),
            fitted=str(stats.get("fitted", "")),
            width=int(intr["width"]),
            height=int(intr["height"]),
            camera_matrix=matrix,
            dist=np.asarray(intr.get("dist", [0.0] * 5), dtype=float),
            base_from_camera=pose("base_from_camera"),
            tcp_from_camera=pose("tcp_from_camera"),
            loo_rms_mm=float(stats.get("loo_rms_mm", float("nan"))),
            loo_max_mm=float(stats.get("loo_max_mm", float("nan"))),
        )


@cache
def load_camera_calibrations(directory: Path = PACKAGED_CALIBRATION_DIR) -> dict[str, CameraCalibration]:
    """Every calibration in ``directory``, keyed by camera serial.

    Raises:
        ValueError: If two files calibrate the same camera.
    """
    out: dict[str, CameraCalibration] = {}
    for path in sorted(Path(directory).glob("*.json")):
        cal = CameraCalibration.from_json(path)
        if cal.serial in out:
            raise ValueError(f"camera {cal.serial} is calibrated twice: {out[cal.serial].role} and {cal.role}")
        out[cal.serial] = cal
    return out


def camera_calibration(serial: str) -> CameraCalibration | None:
    """The packaged calibration of camera ``serial``, or None when it has none."""
    return load_camera_calibrations().get(str(serial))
