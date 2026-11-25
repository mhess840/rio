"""What the GaP graph needs from the real Kassow KR1018 + DH AG95 + three RealSense colour streams.

Fill in a subclass of :class:`KassowBackend` with your own robot code (KORD for the arm, the AG95's Modbus/RS485,
pyrealsense2 for the cameras) and pass it to ``real/run_real.py --backend your_module:YourBackend``.
Everything else (perception, planning, the straight-line IK, safety checks) is in this folder and stays as tested.

Units and frames: joints in rad, in the order joint0..joint6 of ``assets/kr1018.xml`` (= Kassow's own order),
widths in m. Images are RGB uint8 [480, 640, 3], undistorted colour streams of the calibrated cameras
(``assets/scene.json`` -> cameras: overview 261222078043, jev 262722073415, wrist 112322070077).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

CAMERAS = ("overview", "jev", "wrist")
AG95_STROKE_M = 0.095  # jaw opening at fully open


class KassowBackend(ABC):
    """The hardware. Every call blocks until done."""

    @abstractmethod
    def joints(self) -> np.ndarray:
        """The arm's 7 measured joint angles [rad]."""

    @abstractmethod
    def stream_joints(self, waypoints: np.ndarray, hz: float) -> None:
        """Follow a dense joint path: waypoints [N, 7] rad, one every 1/hz s, then hold the last one.

        The graph samples straight TCP lines at 50 Hz with eased start and end; consecutive waypoints are
        already checked (joint limits, joint speed) by the connector. On the Kassow this maps to KORD joint
        position/velocity streaming. Return only when the arm has settled at the last waypoint."""

    @abstractmethod
    def gripper_move(self, width_m: float, seconds: float) -> None:
        """Drive the AG95 jaws to ``width_m`` (0 .. 0.095) over about ``seconds`` and wait until they stop
        (on the target or on an object). Use the force you validated for the carton (light cardboard)."""

    @abstractmethod
    def gripper_width(self) -> float:
        """The jaws' measured opening [m] (AG95 position feedback)."""

    @abstractmethod
    def image(self, camera: str) -> np.ndarray:
        """A fresh RGB frame [480, 640, 3] uint8 of ``camera`` (one of CAMERAS)."""

    def stop(self) -> None:
        """Hold the arm where it is (called on any error). Override with your stop/hold."""

    def close(self) -> None:
        """Release the hardware."""
