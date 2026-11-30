# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""The RL runner's target follower: 20 Hz position targets to 100 Hz joint velocities."""

import numpy as np

from rio.apps.kassow.rl.run import TargetFollower


def simulate(follower: TargetFollower, targets: list[np.ndarray], q0: np.ndarray, tick: float = 0.01) -> np.ndarray:
    """Integrate the follower's velocity on an ideal arm; one target every 50 ms. Returns q at every tick."""
    q, t, out = q0.astype(float).copy(), 0.0, []
    for target in targets:
        follower.set_target(target, t)
        for _ in range(5):
            q = q + follower.velocity(q, t) * tick
            t += tick
            out.append(q.copy())
    return np.asarray(out)


def test_reaches_each_target_within_one_step():
    q0 = np.zeros(7)
    follower = TargetFollower(q0, kp=10.0, max_correction=0.15, max_speed=1.5)
    targets = [np.full(7, 0.02 * (k + 1)) for k in range(6)]
    q = simulate(follower, targets, q0)
    ends = q[4::5]
    np.testing.assert_allclose(ends, np.asarray(targets), atol=1e-9)


def test_holds_after_the_last_target():
    q0 = np.zeros(7)
    follower = TargetFollower(q0, kp=10.0, max_correction=0.15, max_speed=1.5)
    follower.set_target(np.full(7, 0.05), 0.0)
    q = q0.copy()
    for k in range(30):
        q = q + follower.velocity(q, k * 0.01) * 0.01
    np.testing.assert_allclose(q, 0.05, atol=1e-9)
    assert np.allclose(follower.velocity(q, 0.5), 0.0)


def test_speed_is_bounded():
    follower = TargetFollower(np.zeros(7), kp=10.0, max_correction=0.15, max_speed=1.5)
    follower.set_target(np.full(7, 1.0), 0.0)
    assert np.all(np.abs(follower.velocity(np.zeros(7), 0.0)) <= 1.5)


def test_correction_pulls_a_lagging_arm_back():
    follower = TargetFollower(np.zeros(7), kp=10.0, max_correction=0.15, max_speed=1.5)
    qd = follower.velocity(np.full(7, -0.01), 1.0)  # holding 0, arm 10 mrad behind
    np.testing.assert_allclose(qd, 0.1)
