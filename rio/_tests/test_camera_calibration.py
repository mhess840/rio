# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""Packaged camera calibrations of the Kassow cell and their use by the experiments."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rio.apps.kassow.camera_calibration import (
    PACKAGED_CALIBRATION_DIR,
    CameraCalibration,
    camera_calibration,
    load_camera_calibrations,
)
from rio.apps.kassow.experiments import EXPERIMENTS, JEV_SERIAL, WRIST_SERIAL

pytestmark = pytest.mark.unit

# The acceptance limits of graph.handeye: a rejected fit must never be packaged.
MAX_LOO_RMS_MM = 3.0
MAX_LOO_MAX_MM = 6.0


def test_every_station_camera_has_one_accepted_calibration():
    cals = load_camera_calibrations()
    assert {cal.role for cal in cals.values()} == {"wrist", "overview", "jev"}
    assert cals[WRIST_SERIAL].is_wrist and cals[WRIST_SERIAL].base_from_camera is None
    assert not cals[JEV_SERIAL].is_wrist
    for cal in cals.values():
        pose = cal.tcp_from_camera if cal.is_wrist else cal.base_from_camera
        assert pose is not None
        np.testing.assert_allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-6)
        assert cal.loo_rms_mm <= MAX_LOO_RMS_MM and cal.loo_max_mm <= MAX_LOO_MAX_MM
        assert (cal.width, cal.height) == (640, 480)


def test_fixed_cameras_look_down_at_the_table():
    for serial, cal in load_camera_calibrations().items():
        if cal.is_wrist:
            continue
        pose = cal.base_from_camera_at()
        assert pose[2, 3] > 0.3, serial  # above the table
        assert pose[2, 2] < -0.3, serial  # optical axis points down


def test_wrist_camera_follows_the_tcp():
    cal = camera_calibration(WRIST_SERIAL)
    assert cal is not None
    with pytest.raises(ValueError, match="eef_pose"):
        cal.base_from_camera_at()
    eef = np.array([-0.3, 0.45, 0.4, *Rotation.from_euler("x", 180, degrees=True).as_rotvec()])
    pose = cal.base_from_camera_at(eef)
    assert cal.tcp_from_camera is not None
    np.testing.assert_allclose(np.linalg.norm(pose[:3, 3] - eef[:3]), np.linalg.norm(cal.tcp_from_camera[:3, 3]))
    # The wrist camera looks along the gripper: down when the TCP points down.
    assert pose[2, 2] < -0.9


def test_experiments_expose_their_camera_calibrations():
    for name in ("sort", "organize", "open"):
        cals = EXPERIMENTS[name].calibrations()
        assert all(cal is not None for cal in cals.values()), name
        overview = cals["overview"]
        assert overview is not None and overview.serial == EXPERIMENTS[name].overview_serial
    # pick ran with another overview camera that was never calibrated.
    assert EXPERIMENTS["pick"].calibrations()["overview"] is None
    assert EXPERIMENTS["pick"].calibrations(overview_serial="261222078043")["overview"] is not None


def test_a_camera_calibrated_twice_is_refused(tmp_path):
    source = json.loads((PACKAGED_CALIBRATION_DIR / "jev.json").read_text())
    for name in ("a", "b"):
        (tmp_path / f"{name}.json").write_text(json.dumps(source))
    with pytest.raises(ValueError, match="calibrated twice"):
        load_camera_calibrations(tmp_path)
    assert CameraCalibration.from_json(tmp_path / "a.json").role == "a"
