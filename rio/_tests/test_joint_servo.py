# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest

from rio.policies.rollout import RolloutSafetyCfg, move_action_checked
from rio.policies.rollout.joint_servo import JointVelocityServo


def test_servo_feeds_forward_the_waypoint_speed():
    servo = JointVelocityServo(0.4, smoothing_s=0.0)
    for i in range(10):
        target = np.full(7, 0.003 * i)  # 0.3 rad/s at 100 Hz
        qd = servo.velocity(target, target, now=0.01 * i)
    assert qd == pytest.approx(np.full(7, 0.3))


def test_servo_starts_from_zero_and_bounds_the_correction():
    servo = JointVelocityServo(0.4, kp=2.0, max_correction=0.08)
    qd = servo.velocity(np.full(7, 0.5), np.zeros(7), now=0.0)
    # No feed-forward on the first tick; a 0.5 rad lag is corrected at the bound only.
    assert qd == pytest.approx(np.full(7, 0.08))


def test_servo_caps_feed_forward_and_reset_forgets_history():
    servo = JointVelocityServo(0.4, smoothing_s=0.0)
    servo.velocity(np.zeros(7), np.zeros(7), now=0.0)
    qd = servo.velocity(np.ones(7), np.ones(7), now=0.01)
    assert np.max(np.abs(qd)) == pytest.approx(0.4)
    servo.reset()
    assert servo.velocity(np.ones(7), np.ones(7), now=0.02) == pytest.approx(np.zeros(7))


def test_servo_low_pass_softens_a_speed_step():
    servo = JointVelocityServo(0.4, smoothing_s=0.05)
    servo.velocity(np.zeros(7), np.zeros(7), now=0.0)
    qd = servo.velocity(np.full(7, 0.003), np.full(7, 0.003), now=0.01)
    assert 0.0 < qd[0] < 0.3


def test_joint_command_goes_out_as_velocity_and_gripper():
    from rio_hw import time as rio_time

    now = rio_time.now()
    calls: dict[str, list] = {"speedJ": [], "gripper": [], "move": []}

    class _Arm:
        robot_controller = SimpleNamespace(name="JOINT_VEL")

        def get_state(self):
            return {"joint_q": np.zeros(7), "timestamp": now, "alarm_code": 0}

        def speedJ(self, qd, t):
            calls["speedJ"].append(np.asarray(qd))

    class _Robot:
        arm = _Arm()

        def move_gripper(self, g, t):
            calls["gripper"].append(g)

    class _Env:
        robot = _Robot()

        def move(self, command, t_cmd_target):
            calls["move"].append(command)

    command = np.zeros(8, dtype=np.float32)
    command[0], command[7] = 0.01, 0.7
    servo = JointVelocityServo(0.4)
    move_action_checked(_Env(), command, now + 0.01, joint_serve=True, limits=RolloutSafetyCfg(), servo=servo)
    assert not calls["move"]
    assert calls["gripper"] == [pytest.approx(0.7)]
    assert calls["speedJ"][0][0] == pytest.approx(0.02)  # kp 2 * 0.01 rad, no feed-forward yet
