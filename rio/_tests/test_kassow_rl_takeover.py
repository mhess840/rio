# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""Operator takeover of the RL runner: keys, clutch, IK target, handback and the student's state."""

from types import SimpleNamespace

import numpy as np
import pytest
from rio_hw.interfaces.vive_retarget import AXIS_MAP_STEAMVR_TO_ROBOT

from rio.apps.kassow.rl.run import HOME_Q, STEP_S
from rio.apps.kassow.rl.takeover import RlTakeover, sync_policy
from rio.data.dagger import ControlSource

kassow_kinematics = pytest.importorskip("rio_hw.robots.kassow_kinematics")


class Keys:
    """Keyboard node stand-in: ``hold(...)`` sets the keys held from now on."""

    def __init__(self):
        self.held: tuple[str, ...] = ()

    def hold(self, *keys: str) -> None:
        self.held = keys

    def get_state(self) -> dict:
        alnum = np.zeros(6, dtype=np.int64)
        special = np.zeros(6, dtype=np.int64)
        codes = {" ": 0x2C, "pagedown": 0x4E, "pageup": 0x4B}
        chars = [ord(k) for k in self.held if k not in codes]
        specials = [codes[k] for k in self.held if k in codes]
        alnum[: len(chars)] = chars
        special[: len(specials)] = specials
        return {"alphanumeric_state": alnum, "special_state": special}


class Tracker:
    """Vive tracker stand-in at a settable position (SteamVR frame)."""

    def __init__(self):
        self.position = np.array([0.1, 1.2, -0.3])
        self.valid = True

    def get_state(self) -> dict:
        pose = np.concatenate([self.position, [0.0, 0.0, 0.0, 1.0]])
        return {"tracker_pose": pose, "pose_valid": float(self.valid)}


@pytest.fixture(scope="module")
def kin():
    return kassow_kinematics.KassowKinematics()


@pytest.fixture
def rig(kin):
    keys, tracker = Keys(), Tracker()
    takeover = RlTakeover(tracker, [keys], kin, yaw_deg=0.0, open_width_m=0.067, close_width_m=0.0)
    return SimpleNamespace(keys=keys, tracker=tracker, takeover=takeover, kin=kin, t=[0.0])


def press(rig, *keys: str, q=HOME_Q, width=0.067):
    """Hold the keys for one step, release them for the next; returns the event of the press."""
    rig.keys.hold(*keys)
    rig.t[0] += STEP_S
    event = rig.takeover.poll(q, width, rig.t[0])
    rig.keys.hold()
    rig.takeover.poll(q, width, rig.t[0] + 1e-3)
    return event


def follow(rig, q, steps: int) -> np.ndarray:
    """Drive an ideal arm onto each operator target."""
    for _ in range(steps):
        rig.t[0] += STEP_S
        q, _ = rig.takeover.command(q, STEP_S, rig.t[0])
    return q


@pytest.mark.unit
def test_takeover_holds_the_arm_until_the_hand_moves(rig):
    assert press(rig, "c") == "takeover"
    assert rig.takeover.mode is ControlSource.HUMAN and rig.takeover.retargeter.engaged
    q = follow(rig, HOME_Q.copy(), 10)
    np.testing.assert_allclose(q, HOME_Q, atol=1e-3)


@pytest.mark.unit
def test_hand_motion_moves_the_tcp_the_same_way_at_the_speed_limit(rig):
    press(rig, "c")
    start = rig.kin.fk(HOME_Q)[:3]
    hand = np.array([0.0, 0.0, -0.05])  # SteamVR -z
    rig.tracker.position = rig.tracker.position + hand
    q = follow(rig, HOME_Q.copy(), 2)
    moved = rig.kin.fk(q)[:3] - start
    expected = AXIS_MAP_STEAMVR_TO_ROBOT @ hand
    assert np.linalg.norm(moved) == pytest.approx(2 * STEP_S * 0.15, rel=0.05)  # clutch speed limit
    assert np.dot(moved, expected) / (np.linalg.norm(moved) * np.linalg.norm(expected)) > 0.99
    q = follow(rig, q, 20)
    np.testing.assert_allclose(rig.kin.fk(q)[:3] - start, expected, atol=2e-3)


@pytest.mark.unit
def test_lost_tracking_holds_and_releases_the_clutch(rig):
    press(rig, "c")
    rig.tracker.valid = False
    q = follow(rig, HOME_Q.copy(), 10)
    assert not rig.takeover.retargeter.engaged
    np.testing.assert_allclose(q, HOME_Q, atol=1e-3)


@pytest.mark.unit
def test_no_tracker_at_takeover_still_stops_the_student(rig):
    rig.tracker.valid = False
    assert press(rig, "c") == "takeover"
    assert rig.takeover.operator_driving and not rig.takeover.retargeter.engaged
    np.testing.assert_allclose(follow(rig, HOME_Q.copy(), 5), HOME_Q, atol=1e-3)


@pytest.mark.unit
def test_handback_needs_the_clutch_released(rig):
    press(rig, "c")
    assert press(rig, "r") is None and rig.takeover.operator_driving
    press(rig, "c")  # release
    assert not rig.takeover.retargeter.engaged
    assert press(rig, "s") == "handback"  # Quest B
    assert rig.takeover.mode is ControlSource.POLICY and rig.takeover.takeovers == 1


@pytest.mark.unit
def test_gripper_keys_only_while_the_operator_drives(rig):
    press(rig, " ")
    assert rig.takeover.width_m == 0.067
    press(rig, "c", width=0.05)
    assert rig.takeover.width_m == 0.05  # starts from the measured opening
    press(rig, "pagedown")
    assert rig.takeover.width_m == 0.0
    press(rig, " ")
    assert rig.takeover.width_m == 0.067


@pytest.mark.unit
def test_quit(rig):
    assert press(rig, "q") == "quit"


@pytest.mark.unit
def test_joint_target_stays_in_the_window(rig):
    press(rig, "c")
    far = rig.kin.fk(HOME_Q) + np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0])
    rig.takeover._held = far
    rig.takeover.retargeter.disengage()
    q_target, _ = rig.takeover.command(HOME_Q, STEP_S, rig.t[0])
    assert np.abs(q_target - HOME_Q).max() <= 0.15 + 1e-12


@pytest.mark.unit
def test_sync_policy_takes_over_target_and_gripper():
    module = SimpleNamespace(knuckle_for_width=lambda w: 0.93 * (1.0 - w / 0.095), KNUCKLE_CLOSED=0.93)
    pi = SimpleNamespace(issued=np.zeros(7), moved=np.zeros(7), last_action=np.zeros(8), grip_goal=0.3)
    target = np.full(7, 0.01)
    sync_policy(pi, module, target, 0.0)
    np.testing.assert_allclose(pi.issued, target)
    np.testing.assert_allclose(pi.moved, target)
    assert pi.grip_goal == pytest.approx(-1.0)
    assert pi.last_action[7] == pytest.approx(-1.0)
