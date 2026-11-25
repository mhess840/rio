"""A stand-in for the real Kassow, to test real/ without hardware: the twin's cell at a seed's start, the arm
moved kinematically (joints set, no dynamics), images rendered by the twin's calibrated cameras.

The carton is not carried (no physics): from the grasp on it stays in the tray, so this checks the plumbing,
perception, planning and safety checks of the real path, not whether the insert succeeds. That is what the
twin's own runs (gap/run_graph.py, gap/batch.py) measure.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

TWIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TWIN / "gap"))
os.environ.setdefault("KASSOW_TWIN", str(TWIN))

from backend import CAMERAS, KassowBackend  # noqa: E402


class SimBackend(KassowBackend):
    def __init__(self, episode: int = 0) -> None:
        import kassow_task as kt

        self.env = kt.make_env(kt.make_task(), episode=episode, renderer="auto")
        self.env.reset(episode_id=episode)
        for _ in range(25):
            self.env.step(None)
        names = [str(s).rsplit("/", 1)[-1] for s in self.env.model.joint_label]
        start = self.env.model.joint_q_start.numpy()
        self.coords = [int(start[names.index(f"joint{i}")]) for i in range(7)]
        cams = {c.name: c for c in kt.twin.scene.cameras}
        cams.update({c.name: c for c in self.env.cameras})
        self.specs = [cams[n] for n in CAMERAS]
        self.renderer = None  # made on the first picture
        self.width = 0.095
        self.moves = 0

    def joints(self) -> np.ndarray:
        return np.asarray(self.env.state.joint_q.numpy(), float)[self.coords]

    def _set(self, q) -> None:
        jq = self.env.state.joint_q.numpy().copy()
        jq[self.coords] = q
        self.env.state.joint_q.assign(jq)
        import newton
        newton.eval_fk(self.env.model, self.env.state.joint_q, self.env.state.joint_qd, self.env.state)
        self.env.sync()

    def stream_joints(self, waypoints, hz) -> None:
        self._set(np.asarray(waypoints, float)[-1])
        self.moves += 1

    def gripper_move(self, width_m, seconds) -> None:
        self.width = max(float(width_m), 0.0245)  # the 24 mm carton stops a closing hand

    def gripper_width(self) -> float:
        return self.width

    def image(self, camera: str) -> np.ndarray:
        if self.renderer is None:
            self.renderer = self.env.make_renderer(self.env.platform.renderer_for("")[0], cameras=self.specs,
                                                   channels=["rgb"])
            self.renderer.render(self.env.state)  # the first frame only builds the stage
        shot = self.renderer.render(self.env.state)
        return np.asarray(shot[camera]["rgb"])[..., :3].astype(np.uint8)

    def close(self) -> None:
        self.env.close()
