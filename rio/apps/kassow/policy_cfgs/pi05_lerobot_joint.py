"""Kassow π₀.₅ inference in joint space. Needs a joint-trained checkpoint.

In ``pick`` the joint targets go to the arm as velocities (VelCmd); other experiments keep streamJ (moveJ).

Convert a joint dataset of the active experiment, train it, register the model
(``uv run -m rio.apps.kassow.experiment_cli add-model``), then:

    uv run --group pi --no-group docs -m rio.apps.kassow.convert \\
        --variant joints_notrim --action-space joints --no-trim-idle --gripper-state-source commanded

    POLICY=Pi05LerobotJointCfg uv run --group pi --no-group docs -m rio.apps.kassow.serve \\
        --policy-path experiments/<exp>/models/<joint_model> --policy-cfg.device cuda:1

A TCP checkpoint is refused. See docs/workflow/pi05_kassow_pipeline.md, section 8.
"""

from dataclasses import dataclass

from .pi05_lerobot import Pi05LerobotCfg

# Experiments whose joint rollouts stream velocities (VelCmd). Every other experiment keeps streamJ.
JOINT_VELOCITY_EXPERIMENTS = frozenset({"pick"})
# rad/s² per joint. kassow-wam settled on 1.5 for its VelCmd follower (2.0 trembled, 2026-11-18).
JOINT_MAX_ACCEL = 1.5


@dataclass
class Pi05LerobotJointCfg(Pi05LerobotCfg):
    """Same station as ``Pi05LerobotCfg``, but actions are 8D joints + gripper."""

    # Empty: the selected model of the experiment (must be a joint checkpoint).
    policy_path: str = ""
    action_space: str = "joint_pos"

    def __post_init__(self):
        self.policy_cfg.action_space = "joints"
        self.policy_node_cfg.action_dim = 8
        super().__post_init__()
        self.action_space = "joint_pos"
        if self.experiment in JOINT_VELOCITY_EXPERIMENTS:
            # VelCmd, not streamJ: streamJ at 0.15 rad/s fell 0.18 rad behind the demo-speed chunks and
            # tripped JTORQUE_DEVIATION_EXCEEDED (2026-11-24). The rollout turns each joint target into a
            # velocity (``rio.policies.rollout.joint_servo``); the arm slew-limits it like the kassow-wam follower.
            self.arm_cfg.robot_controller = "joint_vel"
            self.arm_cfg.max_joint_accel = JOINT_MAX_ACCEL
        else:
            self.arm_cfg.robot_controller = "joint_pos"
            self.arm_cfg.stream_j_speed = 0.15
        self.policy_cfg.action_space = "joints"
        self.policy_node_cfg.action_dim = 8
