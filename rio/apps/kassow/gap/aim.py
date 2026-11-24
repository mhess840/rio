# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""Guide turning the jev camera to the GaP twin's view: its calibrated pose turned about the optical x axis.

The twin (``kassow_task.JEV_TILT_DEG``, -10 deg) looks further down than the camera calibrated on
2026-11-23, so that both walls of bay 1 are in the image. This shows the live jev image with

- green: where the fixed ArUco marker 3, the bay walls and the carton must appear after the turn,
- grey: where they appear with the current calibration (a check before anything is turned),
- the detected marker 3, and the camera rotation still missing, in words.

The missing rotation is the pure camera rotation that maps the detected marker corners onto the
green ones. It ignores the few millimetres the camera centre moves on its mount, so aim for
about 1 deg and recalibrate the camera afterwards (``graph.handeye``, branch ``graph-handeye``).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from rio.apps.kassow.camera_calibration import CameraCalibration

MARKER_ID = 3
MARKER_SIZE_M = 0.050
DONE_DEG = 1.0
"""Each missing angle below this counts as aimed."""


def detect_marker(rgb: np.ndarray, marker_id: int = MARKER_ID) -> np.ndarray | None:
    """Corners (4 x 2, ArUco order) of a ``DICT_4X4_50`` marker in an RGB image, or None."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY))
    if ids is None:
        return None
    for c, i in zip(corners, ids.ravel(), strict=True):
        if int(i) == marker_id:
            return np.asarray(c, dtype=float).reshape(4, 2)
    return None


def marker_corners_base(base_from_marker: np.ndarray, size: float = MARKER_SIZE_M) -> np.ndarray:
    """Marker corners in the base frame, in OpenCV's ArUco order (top-left, top-right, bottom-right, bottom-left)."""
    h = size / 2
    local = np.array([[-h, h, 0.0, 1.0], [h, h, 0.0, 1.0], [h, -h, 0.0, 1.0], [-h, -h, 0.0, 1.0]])
    return (np.asarray(base_from_marker) @ local.T).T[:, :3]


def project(points: np.ndarray, world_from_camera: np.ndarray, k: np.ndarray) -> np.ndarray:
    """World points to pixels for a camera pose (OpenCV axes)."""
    local = (np.atleast_2d(points) - world_from_camera[:3, 3]) @ world_from_camera[:3, :3]
    z = np.maximum(local[:, 2], 1e-6)
    return np.c_[k[0, 0] * local[:, 0] / z + k[0, 2], k[1, 1] * local[:, 1] / z + k[1, 2]]


def missing_rotation(detected: np.ndarray, target: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Rotation vector (camera frame: x right, y down, z forward) that turns ``detected`` pixels onto ``target``.

    A camera turned by ``R`` sees a point at camera coordinates ``p`` at ``R^T p``.
    """
    rays = np.c_[(detected - k[:2, 2]) / [k[0, 0], k[1, 1]], np.ones(len(detected))]

    def residual(rv: np.ndarray) -> np.ndarray:
        turned = rays @ Rotation.from_rotvec(rv).as_matrix()  # rows: R^T p
        px = np.c_[k[0, 0] * turned[:, 0] / turned[:, 2] + k[0, 2], k[1, 1] * turned[:, 1] / turned[:, 2] + k[1, 2]]
        return (px - target).ravel()

    return least_squares(residual, np.zeros(3)).x


def advice(rotvec: np.ndarray) -> list[str]:
    """The missing rotation as instructions for the person at the camera (German, as on the cell)."""
    rx, ry, rz = np.degrees(rotvec)
    lines = []
    if abs(rx) >= DONE_DEG / 2:
        lines.append(f"{'nach UNTEN neigen' if rx < 0 else 'nach OBEN neigen'}: {abs(rx):.1f} deg")
    if abs(ry) >= DONE_DEG / 2:
        lines.append(f"nach {'RECHTS' if ry > 0 else 'LINKS'} schwenken: {abs(ry):.1f} deg")
    if abs(rz) >= DONE_DEG / 2:
        lines.append(f"um die Blickachse {'IM' if rz > 0 else 'GEGEN DEN'} Uhrzeigersinn drehen: {abs(rz):.1f} deg")
    if max(abs(rx), abs(ry), abs(rz)) < DONE_DEG:
        lines.append("PASST (alle Winkel < 1 deg)")
    return lines


def aim(
    photo: Callable[[], np.ndarray],
    cal: CameraCalibration,
    world_from_base: np.ndarray,
    outlines: list[tuple[str, np.ndarray]],
    tilt_deg: float,
    base_from_marker: np.ndarray,
    out_dir: Path,
    show: bool = True,
) -> None:
    """Loop: grab, detect marker 3, draw, print the missing rotation. Stops on ``q`` in the window or Ctrl-C.

    Args:
        photo: Fresh RGB frame of the jev camera.
        cal: The jev camera's current calibration.
        world_from_base: Twin world from Kassow base.
        outlines: World points to draw as closed polygons (bay walls, carton), with a label.
        tilt_deg: The twin's turn about the camera's optical x axis.
        base_from_marker: Pose of the glued ArUco marker 3 in the base.
        out_dir: Where the latest overlay is written as ``aim.png`` once a second.
        show: Open a window (needs a display).
    """
    assert cal.base_from_camera is not None
    now_pose = world_from_base @ cal.base_from_camera
    goal_pose = now_pose.copy()
    goal_pose[:3, :3] = now_pose[:3, :3] @ Rotation.from_euler("x", tilt_deg, degrees=True).as_matrix()
    k = cal.camera_matrix
    corners_world = (world_from_base @ np.c_[marker_corners_base(base_from_marker), np.ones(4)].T).T[:, :3]
    goal_marker, now_marker = project(corners_world, goal_pose, k), project(corners_world, now_pose, k)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_save = 0.0
    print(
        f"marker 3 target centre px {goal_marker.mean(0).round(0).tolist()}, now (calibration) "
        f"{now_marker.mean(0).round(0).tolist()}",
        flush=True,
    )
    while True:
        rgb = photo()
        img = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
        for label, pts in outlines:
            for pose, color in ((now_pose, (150, 150, 150)), (goal_pose, (0, 220, 0))):
                px = project(pts, pose, k).round().astype(np.int32)
                cv2.polylines(img, [cv2.convexHull(px)], True, color, 1)
            anchor = project(pts, goal_pose, k).mean(0).astype(int)
            cv2.putText(img, label, tuple(anchor), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 220, 0), 1)
        cv2.polylines(img, [now_marker.round().astype(np.int32)], True, (150, 150, 150), 1)
        cv2.polylines(img, [goal_marker.round().astype(np.int32)], True, (0, 220, 0), 2)
        found = detect_marker(rgb, MARKER_ID)
        if found is None:
            lines = ["Marker 3 nicht gefunden (verdeckt oder ausserhalb des Bildes)"]
        else:
            cv2.polylines(img, [found.round().astype(np.int32)], True, (0, 0, 255), 2)
            cv2.arrowedLine(img, tuple(found.mean(0).astype(int)), tuple(goal_marker.mean(0).astype(int)), (0, 0, 255), 1)
            rv = missing_rotation(found, goal_marker, k)
            off = np.linalg.norm(found.mean(0) - now_marker.mean(0))
            lines = [*advice(rv), f"(Marker zur alten Kalibrierung: {off:.1f} px)"]
        for i, text in enumerate(lines):
            cv2.putText(img, text, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(img, text, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        if time.monotonic() - last_save > 1.0:
            cv2.imwrite(str(out_dir / "aim.png"), img)
            print(" | ".join(lines), flush=True)
            last_save = time.monotonic()
        if show:
            cv2.imshow("jev ausrichten (q = fertig)", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cv2.imwrite(str(out_dir / "aim.png"), img)
    if show:
        cv2.destroyAllWindows()
