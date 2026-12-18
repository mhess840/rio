# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""Operator takeover during an RL student rollout on the Kassow cell (HG-DAgger style).

The student drives. ``c`` takes over: the student's targets are dropped at once and the Vive clutch engages at
the current TCP (no valid tracker pose: the arm holds). While the operator drives, ``c`` releases and re-engages
the clutch, Space / PageUp / PageDown move the gripper, ``o`` toggles orientation tracking. With the clutch
released, ``r`` (or ``s``, B on the Quest controller) hands control back to the student. ``q`` ends the run.

The Vive target is a TCP pose; it becomes a joint target through the packaged Kassow URDF (local damped
least-squares IK, seeded with the measured joints) and goes through the runner's follower and checks like a
student target. The student keeps running while the operator drives: its observations stay live, and its issued
target and gripper goal follow what the operator commands, so it continues from the corrected state.
"""

import json
import math
from contextlib import ExitStack, contextmanager
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import scipy.spatial.transform as st
from loguru import logger
from rio_hw.interfaces.vive_retarget import (
    AXIS_MAP_STEAMVR_TO_ROBOT,
    ClutchRetargeter,
    WorkspaceLimits,
    pose_to_matrix,
    yaw_rotation,
)

from rio.apps.vive.controls import merge_held_keys
from rio.data.dagger import ControlSource

HANDBACK_KEYS = frozenset({"r", "s"})
"""``r`` on the keyboard, ``s`` from the B button of the Quest controller (``rio.xr.buttons``)."""


class RlTakeover:
    """Who drives the arm, and the operator's joint target while they do.

    Args:
        teleop: Vive tracker client (``get_state()`` with ``tracker_pose`` and ``pose_valid``).
        keyboards: Key sources whose held keys are merged (keyboard, clicker, Quest buttons).
        kin: Kinematics with ``fk(q) -> pose6`` and ``ik(q0, pose6) -> q`` (``KassowKinematics``).
        yaw_deg: Vive-to-robot yaw (``vive_yaw_cal.json``).
        open_width_m: Gripper opening for "open".
        close_width_m: Gripper opening for "close".
        max_pos_speed: TCP speed limit of the clutch (m/s).
        max_rot_speed: TCP rotation speed limit of the clutch (rad/s).
        max_lag: Release the clutch when its target runs this far ahead of the measured TCP (m).
        tracking_grace: Release the clutch after the tracker has been lost this long (s).
        joint_window: Largest joint step from the measured joints per target (rad), as the student's limiter.
        clutch_key: Takeover / clutch toggle.
        orientation_key: Orientation tracking toggle.
    """

    def __init__(
        self,
        teleop: Any,
        keyboards: list[Any],
        kin: Any,
        *,
        yaw_deg: float,
        open_width_m: float,
        close_width_m: float,
        max_pos_speed: float = 0.15,
        max_rot_speed: float = 0.5,
        max_lag: float = 0.10,
        tracking_grace: float = 0.25,
        joint_window: float = 0.15,
        clutch_key: str = "c",
        orientation_key: str = "o",
    ):
        self.teleop, self.keyboards, self.kin = teleop, keyboards, kin
        self.open_width_m, self.close_width_m = open_width_m, close_width_m
        self.max_lag, self.tracking_grace, self.joint_window = max_lag, tracking_grace, joint_window
        self.clutch_key, self.orientation_key = clutch_key, orientation_key
        self.retargeter = ClutchRetargeter(
            max_pos_speed=max_pos_speed,
            max_rot_speed=max_rot_speed,
            axis_map=yaw_rotation(math.radians(yaw_deg)) @ AXIS_MAP_STEAMVR_TO_ROBOT,
            workspace=WorkspaceLimits(min_radius=0.25, max_radius=1.40, min_z=0.05),
        )
        self.mode = ControlSource.POLICY
        self.width_m = open_width_m
        self.takeovers = 0
        self._previous_keys: set[str] = set()
        self._t_valid = -math.inf
        self._held: np.ndarray | None = None

    @property
    def operator_driving(self) -> bool:
        """True from a takeover until the handback."""
        return self.mode is ControlSource.HUMAN

    def _pressed(self) -> set[str]:
        keys = merge_held_keys(*(keyboard.get_state() for keyboard in self.keyboards))
        pressed = keys - self._previous_keys
        self._previous_keys = keys
        return pressed

    def _tracker(self, now: float) -> np.ndarray | None:
        state = self.teleop.get_state()
        if float(state["pose_valid"]) <= 0.5:
            return None
        self._t_valid = now
        return pose_to_matrix(state["tracker_pose"])

    def _engage(self, q: np.ndarray, now: float) -> bool:
        tracker = self._tracker(now)
        if tracker is None:
            logger.warning("TAKEOVER: no valid tracker pose, the arm holds; press '{}' to engage", self.clutch_key)
            return False
        pose = self._held if self._held is not None else self.kin.fk(q)
        self.retargeter.engage(tracker, pose[:3], st.Rotation.from_rotvec(pose[3:]).as_matrix())
        return True

    def _hold(self, q: np.ndarray) -> None:
        self._held = np.asarray(self.kin.fk(q), dtype=float)
        self.retargeter.hold_pose(self._held)

    def poll(self, q: np.ndarray, width_m: float, now: float) -> str | None:
        """Read the keys once per control step and switch who drives.

        Args:
            q: Measured joints.
            width_m: Measured gripper opening; the operator's gripper starts from it.
            now: Clock (s) for the tracking timeout.

        Returns:
            ``takeover``, ``handback``, ``quit`` or ``None``.
        """
        q = np.asarray(q, dtype=float)
        pressed = self._pressed()
        if "q" in pressed:
            return "quit"
        if self.operator_driving:
            if " " in pressed:
                mid = 0.5 * (self.open_width_m + self.close_width_m)
                self.width_m = self.close_width_m if self.width_m > mid else self.open_width_m
            elif "pagedown" in pressed:
                self.width_m = self.close_width_m
            elif "pageup" in pressed:
                self.width_m = self.open_width_m
            if self.orientation_key in pressed:
                self.retargeter.orientation_enabled = not self.retargeter.orientation_enabled
                logger.info("Orientation tracking: {}", self.retargeter.orientation_enabled)
        if self.clutch_key in pressed:
            if not self.operator_driving:
                self.mode = ControlSource.HUMAN
                self.takeovers += 1
                self.width_m = float(width_m)
                self._hold(q)
                if self._engage(q, now):
                    logger.info("TAKEOVER: you drive (clutch engaged at the current TCP)")
                return "takeover"
            if self.retargeter.engaged:
                self.retargeter.disengage()
                self._hold(q)
                logger.info("Clutch released, the arm holds. '{}' re-engages, 'r' hands back", self.clutch_key)
            elif self._engage(q, now):
                logger.info("Clutch engaged")
        if pressed & HANDBACK_KEYS and self.operator_driving:
            if self.retargeter.engaged:
                logger.warning("Release the clutch ('{}') before handing back", self.clutch_key)
            else:
                self.mode = ControlSource.POLICY
                logger.info("HANDBACK: the student drives again")
                return "handback"
        return None

    def command(self, q: np.ndarray, dt: float, now: float) -> tuple[np.ndarray, float]:
        """Joint target and gripper opening of the operator for this step.

        Args:
            q: Measured joints.
            dt: Control step (s).
            now: Clock (s).

        Returns:
            ``(q_target, width_m)``; ``q_target`` within ``joint_window`` of ``q``.
        """
        q = np.asarray(q, dtype=float)
        tracker = self._tracker(now)
        retargeter = self.retargeter
        if retargeter.engaged and tracker is None and now - self._t_valid > self.tracking_grace:
            retargeter.disengage()
            self._hold(q)
            logger.warning("Tracking lost, clutch released (the arm holds)")
        if self._held is None:
            self._hold(q)
        if retargeter.engaged and tracker is not None:
            target = retargeter.target_pose(tracker, dt)
            lag = float(np.linalg.norm(target[:3] - self.kin.fk(q)[:3]))
            if lag > self.max_lag:
                retargeter.disengage()
                self._hold(q)
                logger.warning("The command ran {:.3f} m ahead of the arm, clutch released", lag)
                return q.copy(), self.width_m
            self._held = np.asarray(target, dtype=float)
        else:
            target = self._held  # clutch released or tracker briefly lost: hold the last target
        q_target = np.asarray(self.kin.ik(q, target), dtype=float)
        return np.clip(q_target, q - self.joint_window, q + self.joint_window), self.width_m


def sync_policy(pi: Any, policy_module: Any, target: np.ndarray, width_m: float) -> None:
    """Make the student's internal state follow the operator's command.

    The student's history holds its issued target (relative to the measured joints) and its last action; while the
    operator drives, both describe what the arm was actually told, so the student resumes from there.

    Args:
        pi: ``StudentPolicy`` after this step's ``step()``.
        policy_module: The package's ``policy`` module (``knuckle_for_width``, ``KNUCKLE_CLOSED``).
        target: Joint target sent for the operator.
        width_m: Gripper opening sent for the operator.
    """
    target = np.asarray(target, dtype=np.float64)
    pi.moved = target - pi.issued
    pi.issued = target.copy()
    knuckle = policy_module.knuckle_for_width(width_m)
    pi.knuckle_target = knuckle
    pi.grip_goal = 2.0 * (1.0 - knuckle / policy_module.KNUCKLE_CLOSED) - 1.0
    pi.last_action = np.asarray(pi.last_action, dtype=np.float64).copy()
    pi.last_action[7] = pi.grip_goal


@contextmanager
def open_takeover(
    mw: str,
    *,
    yaw_file: Path,
    open_width_m: float,
    close_width_m: float,
    max_pos_speed: float,
    keyboard: bool = True,
    xr_url: str = "http://127.0.0.1:8770",
):
    """Vive tracker, keys (terminal, spare mouse, Quest buttons) and Kassow kinematics for an ``RlTakeover``.

    Args:
        mw: Middleware of the station.
        yaw_file: ``vive_yaw_cal.json`` of the Vive teleop.
        open_width_m: Gripper opening for "open".
        close_width_m: Gripper opening for "close".
        max_pos_speed: TCP speed limit of the clutch (m/s).
        keyboard: Read keys from this terminal (needs a terminal on stdin).
        xr_url: Local XR server for the Quest controller buttons; empty: off.
    """
    from types import SimpleNamespace

    from rio_hw.middleware import ServerManager
    from rio_hw.robots.kassow_kinematics import DEFAULT_URDF_PATH, KassowKinematics

    from rio.apps.kassow.orchestrator.actions import KEYBOARD_ADDR
    from rio.apps.kassow.stations.kassow_vive_gripper import KassowViveGripperStation
    from rio.envs.factory import make_node
    from rio.xr.buttons import open_xr_buttons

    defaults = {item.name: item.default_factory for item in fields(KassowViveGripperStation)}

    def station_default(name: str) -> dict:
        factory = defaults[name]
        if not callable(factory):
            raise TypeError(f"KassowViveGripperStation.{name} has no default factory")
        return factory().cfg

    nodes = {
        "tracker": ("ViveTracker", station_default("teleop_cfg")),
        "clicker": ("Clicker", station_default("teleop_clicker_cfg")),
    }
    if keyboard:
        nodes["keyboard"] = ("SshKeyboard", {"addr": KEYBOARD_ADDR, "freq": 100})
    made = {name: make_node(mw, "interfaces", node, cfg) for name, (node, cfg) in nodes.items()}
    yaw_deg = load_yaw(yaw_file)
    kin = KassowKinematics(urdf_path=DEFAULT_URDF_PATH)
    with ExitStack() as stack:
        stack.enter_context(ServerManager(mw, [server for server, _ in made.values()]))
        clients = {name: stack.enter_context(client()) for name, (_, client) in made.items()}
        xr = stack.enter_context(open_xr_buttons(SimpleNamespace(teleop_xr_url=xr_url)))
        keys = [clients["clicker"], *([clients["keyboard"]] if keyboard else []), *([xr] if xr is not None else [])]
        yield RlTakeover(
            clients["tracker"],
            keys,
            kin,
            yaw_deg=yaw_deg,
            open_width_m=open_width_m,
            close_width_m=close_width_m,
            max_pos_speed=max_pos_speed,
        )


def load_yaw(path: Path) -> float:
    """Vive-to-robot yaw (deg) from a ``vive_yaw_cal.json``.

    Raises:
        FileNotFoundError: Without a calibration; run ``uv run -m rio.apps.kassow.teleop --calibrate-yaw`` first.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; calibrate with: uv run -m rio.apps.kassow.teleop --calibrate-yaw")
    yaw = float(json.loads(path.read_text())["yaw_offset_deg"])
    logger.info("Vive yaw {:.1f} deg from {}", yaw, path)
    return yaw
