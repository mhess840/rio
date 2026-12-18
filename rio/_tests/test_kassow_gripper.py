# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from rio.apps.kassow import gripper
from rio.apps.kassow.gap.cell import FINGER_POINTS
from rio.apps.kassow.gap.twin import TCP_OFFSET_M, Frames, check_tcp_offset
from rio.apps.kassow.gripper import PolicyGripper


def test_the_mounted_gripper_matches_the_caliper():
    assert gripper.width_m(0.0) == 0.0
    assert gripper.width_m(0.148) == pytest.approx(0.026)
    assert gripper.width_m(0.421) == pytest.approx(0.069)
    assert gripper.width_m(0.705) == pytest.approx(0.110)
    assert gripper.width_m(1.0) == pytest.approx(0.1455)
    for opening in (0.0, 0.3, 0.705, 0.9, 1.0):
        assert gripper.opening_for_width(gripper.width_m(opening)) == pytest.approx(opening)


def test_old_packages_keep_their_widths_and_new_ones_get_real_metres():
    old = PolicyGripper.from_model(None)
    assert old.legacy_ag95 and PolicyGripper.from_model('DH Robotics AG-160-95 ("AG95")').legacy_ag95
    assert old.opening(0.067) == pytest.approx(0.067 / 0.095)
    assert old.width(0.705) == pytest.approx(0.705 * 0.095)
    new = PolicyGripper.from_model("DH Robotics AG-105-145")
    assert not new.legacy_ag95
    assert new.opening(0.110) == pytest.approx(0.705)
    assert new.width(1.0) == pytest.approx(0.1455) and new.full_open_m == pytest.approx(0.1455)
    with pytest.raises(ValueError):
        PolicyGripper.from_model("Robotiq 2F-85")


def test_gap_reads_the_gripper_and_checks_the_tcp_from_the_package():
    scene = {"table": {"height_above_floor_m": 0.8}, "robot": {"base_pose_work_surface": [0, 0, 0, 0, 0, 0, 1]}}
    assert Frames.from_scene(scene).gripper.legacy_ag95
    frames = Frames.from_scene(scene | {"gripper": {"model": "AG-105-145"}}, 0.23)
    assert not frames.gripper.legacy_ag95 and frames.tcp_offset_m == 0.23
    tcp = frames.world_tcp(np.zeros(6))
    assert tcp[2, 3] == pytest.approx(0.8 + 0.23)
    assert check_tcp_offset(TCP_OFFSET_M, Frames.from_scene(scene).gripper) == TCP_OFFSET_M
    with pytest.raises(ValueError):
        check_tcp_offset(0.23, Frames.from_scene(scene).gripper)  # an AG95 package must keep the old TCP
    assert check_tcp_offset(0.23, frames.gripper) == 0.23
    with pytest.raises(ValueError):
        check_tcp_offset(0.19, frames.gripper)  # an AG95-style TCP is above the AG-105's pads


def test_the_finger_check_uses_the_real_jaw_distance():
    pads = FINGER_POINTS(0.705)
    assert np.abs(pads[:, 1]).min() == pytest.approx(0.055)
