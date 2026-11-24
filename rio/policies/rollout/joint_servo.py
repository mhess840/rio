# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""Joint-position waypoints to joint velocities for the Kassow ``joint_vel`` (VelCmd) controller.

Streaming every 100 Hz joint target as a KORD streamJ via-point lets the arm fall behind at the
streamJ tracking speed and trips ``JTORQUE_DEVIATION_EXCEEDED`` on the heavy joints (pi0.5 joint
rollout 2026-11-24, WAM 2026-11-18). The VelCmd path integrates ``qd`` inside the real-time loop,
as teleop and the kassow-wam follower do: feed-forward from the waypoint stream, low-passed against
20 Hz pulsing, plus a bounded correction toward the target. The arm node slew-limits ``qd``.
"""

import numpy as np


class JointVelocityServo:
    """Joint follower: ``qd = lowpass(d target / dt) + clip(kp * (target - q))``.

    Args:
        max_joint_speed: Ceiling on each joint's feed-forward speed in rad/s.
        kp: Gain of the position correction in 1/s.
        max_correction: Bound of the correction per joint in rad/s.
        smoothing_s: Time constant of the feed-forward low-pass in s; 0 disables it.
    """

    def __init__(
        self, max_joint_speed: float, *, kp: float = 2.0, max_correction: float = 0.08, smoothing_s: float = 0.05
    ) -> None:
        for name, value in (("max_joint_speed", max_joint_speed), ("kp", kp), ("max_correction", max_correction)):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(smoothing_s) or smoothing_s < 0.0:
            raise ValueError("smoothing_s must be finite and non-negative")
        self.max_joint_speed = float(max_joint_speed)
        self.kp = float(kp)
        self.max_correction = float(max_correction)
        self.smoothing_s = float(smoothing_s)
        self._prev_target: np.ndarray | None = None
        self._prev_t: float | None = None
        self._v_ff: np.ndarray | None = None

    def reset(self) -> None:
        """Forget the waypoint history, e.g. after a pause; the next call starts from zero feed-forward."""
        self._prev_target = None
        self._prev_t = None
        self._v_ff = None

    def velocity(self, target: np.ndarray, measured: np.ndarray, now: float) -> np.ndarray:
        """Joint velocity that tracks ``target`` from the measured position.

        Args:
            target: Joint target of this control tick (rad).
            measured: Measured joint position (rad), same length.
            now: Time of this tick (s), monotonic.

        Returns:
            Joint velocity command (rad/s).
        """
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        measured = np.asarray(measured, dtype=np.float64).reshape(-1)
        if target.shape != measured.shape or not (np.isfinite(target).all() and np.isfinite(measured).all()):
            raise ValueError("target and measured must be finite and of equal length")
        if self._prev_target is None or self._prev_t is None or self._v_ff is None:
            ff = np.zeros_like(target)
            self._v_ff = np.zeros_like(target)
        else:
            dt = min(max(float(now - self._prev_t), 1e-3), 0.1)
            ff = np.clip((target - self._prev_target) / dt, -self.max_joint_speed, self.max_joint_speed)
            alpha = 1.0 if self.smoothing_s == 0.0 else dt / (self.smoothing_s + dt)
            self._v_ff = self._v_ff + alpha * (ff - self._v_ff)
        self._prev_target = target
        self._prev_t = float(now)
        correction = np.clip(self.kp * (target - measured), -self.max_correction, self.max_correction)
        return self._v_ff + correction
