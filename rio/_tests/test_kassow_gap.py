# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""GaP rollout on the Kassow cell without hardware or the package: walker, frames, path guard."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rio.apps.kassow.gap.cell import CellTools, DryArm, Guard, Operator, corrected_kin_class
from rio.apps.kassow.gap.twin import TCP_OFFSET_M, Frames, carton_xform, from_se3, se3
from rio.apps.kassow.gap.workflow import Runner, Stopped, install_shims, resolve

SCRIPT = """
from gap import NodeContext

def run(ctx: NodeContext, x: float = 0.0, fail: bool = False) -> dict:
    if fail:
        raise RuntimeError("asked to fail")
    return {"y": ctx.tool("cell.add", x=x)["sum"]}
"""


def _graph(tmp_path: Path, fail: bool) -> Path:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "step.py").write_text(SCRIPT)
    sub = {
        "nodes": {
            "a": {"type": "script", "script": "scripts/step.py", "inputs": {"x": 1.0}},
            "b": {"type": "script", "script": "scripts/step.py", "inputs": {"x": {"$ref": "a.y"}, "fail": fail}},
            "ok": {"type": "noop"},
        },
        "edges": [["START", "a"], ["a", "b"], ["b", "ok"], ["ok", "END"]],
        "exit": {"router_field": None, "success_values": ["ok"]},
        "on_error": "bad",
    }
    workflow = {
        "version": 3,
        "meta": {"name": "t"},
        "nodes": {
            "s": {"type": "subgraph", "ref": "sg"},
            "done": {"type": "end", "status": "success"},
            "abort": {"type": "end", "status": "failure"},
        },
        "edges": [["START", "s"]],
        "conditional_edges": {"s": {"router_field": "exit", "mapping": {"ok": "done", "bad": "abort"}}},
        "subgraphs": {"sg": sub},
    }
    (tmp_path / "workflow.json").write_text(json.dumps(workflow))
    return tmp_path


@pytest.fixture(autouse=True)
def _shims():
    import types

    install_shims(types.ModuleType("kassow_task"))


def test_runner_chains_scripts_and_routes_on_exit(tmp_path):
    calls = []

    def tool(name, inputs):
        calls.append((name, inputs))
        return {"sum": inputs["x"] + 10}

    result = Runner(_graph(tmp_path, fail=False), tool).run()
    assert result.status == "success" and result.end == "done"
    assert calls == [("cell.add", {"x": 1.0}), ("cell.add", {"x": 11.0})]
    assert result.outputs["s/b"] == {"y": 21.0}


def test_runner_error_takes_on_error(tmp_path):
    result = Runner(_graph(tmp_path, fail=True), lambda n, i: {"sum": 0}).run()
    assert result.status == "failure" and result.end == "abort"


def test_runner_stop_is_not_on_error(tmp_path):
    def tool(name, inputs):
        raise Stopped("operator")

    result = Runner(_graph(tmp_path, fail=False), tool).run()
    assert result.status == "stopped"


def test_resolve_refs():
    outputs = {"a": {"y": 2, "z": [1]}}
    assert resolve({"v": {"$ref": "a.y"}, "w": [{"$ref": "a"}]}, outputs) == {"v": 2, "w": [outputs["a"]]}
    with pytest.raises(KeyError):
        resolve({"$ref": "missing.y"}, outputs)


def test_frames_tcp_is_flange_plus_offset():
    scene = {
        "table": {"height_above_floor_m": 0.9},
        "robot": {"base_pose_work_surface": [0.1, 0.2, 0.02, 0, 0, -0.382683, 0.92388]},
    }
    frames = Frames.from_scene(scene)
    assert np.allclose(frames.world_from_base[:3, 3], [0.1, 0.2, 0.92])
    flange_down = np.array([0.3, 0.0, 0.5, np.pi, 0.0, 0.0])  # z axis pointing down
    tcp = frames.world_tcp(flange_down)
    flange = frames.world_from_flange(flange_down)
    assert np.isclose(flange[2, 3] - tcp[2, 3], TCP_OFFSET_M)
    assert np.allclose(from_se3(se3(tcp)), tcp)


def test_carton_rests_like_the_package():
    """Same rotation as ``kassow_task.carton_xform``; a steeper carton stands further out of the tray."""
    half = np.array([0.1016, 0.012, 0.0762])
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    package = Rotation.from_matrix(
        Rotation.from_euler("z", -1.45, degrees=True).as_matrix() @ Rotation.from_euler("x", 23.0, degrees=True).as_matrix()
    )
    assert abs(np.dot(package.as_quat(), carton_xform(23.0)[3:7])) == pytest.approx(1.0)
    tops = []
    for tilt in (13.0, 23.0, 33.0):
        pose = np.array(carton_xform(tilt))
        tops.append(np.max(pose[2] + Rotation.from_quat(pose[3:7]).apply(signs * half)[:, 2]))
    assert tops[0] > tops[1] > tops[2]


class _LineKin:
    """Seven joints summed into a TCP x; the body chain is a straight rod (enough for the guard)."""

    lo = np.full(7, -np.pi)
    hi = np.full(7, np.pi)
    flange = 2
    base_p = np.zeros(3)
    base_r = Rotation.identity()

    def __init__(self):
        self.data = SimpleNamespace(xpos=np.zeros((3, 3)))

    def tcp(self, q):
        x = float(np.sum(q))
        self.data.xpos = np.array([[0, 0, 0], [x / 2, 0, 0.5], [x, 0, 0.5]], dtype=float)
        return np.array([x, 0.0, 0.5]), Rotation.identity()


def test_guard_refuses_jumps_keep_out_and_floor():
    kin = _LineKin()
    q0 = np.zeros(7)
    slow = np.linspace(q0, q0 + np.array([0.1, 0, 0, 0, 0, 0, 0]), 50)
    guard = Guard(kin, keep_out=[], floor_z=0.0)
    assert guard.problems(slow, q0, 0.02) == []
    assert any("away from the measured" in p for p in guard.problems(slow + 0.2, q0, 0.02))
    assert any("rad/s" in p for p in guard.problems(slow, q0, 0.0001))
    near = Guard(kin, keep_out=[(np.array([0.05, 0.0, 0.5]), 0.1)], floor_z=0.0)
    assert any("keep-out" in p for p in near.problems(slow, q0, 0.02))
    high = Guard(kin, keep_out=[], floor_z=0.6)
    assert any("floor" in p for p in high.problems(slow, q0, 0.02))


def test_set_grip_maps_fraction_and_width():
    arm = DryArm(_LineKin(), np.zeros(7))
    tools = CellTools(arm, lambda role: None, {}, Frames(0.0, np.eye(4)), Guard(_LineKin(), [], 0.0), Operator(auto=True))
    assert tools("robot.set_grip", {"fraction_closed": 0.34})["opening"] == pytest.approx(0.66)
    assert tools("robot.set_grip", {"width_m": 0.038})["opening"] == pytest.approx(0.4)
    tools("robot.set_grip", {"fraction_closed": 0.95})
    assert tools("robot.get_gripper", {})["position"] > 0.12  # a dry close holds the carton
    with pytest.raises(ValueError):
        tools("robot.set_grip", {})


def test_aim_finds_the_missing_tilt_and_names_it():
    from rio.apps.kassow.gap.aim import advice, missing_rotation, project

    k = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    camera = np.eye(4)
    goal = camera.copy()
    goal[:3, :3] = Rotation.from_euler("x", -10, degrees=True).as_matrix()
    corners = np.array([[-0.1, 0.2, 1.0], [0.0, 0.2, 1.0], [0.0, 0.3, 1.0], [-0.1, 0.3, 1.0]])
    rv = missing_rotation(project(corners, camera, k), project(corners, goal, k), k)
    assert np.allclose(np.degrees(rv), [-10.0, 0.0, 0.0], atol=0.05)
    assert advice(rv)[0].startswith("nach UNTEN neigen: 10.0")
    assert advice(np.zeros(3)) == ["PASST (alle Winkel < 1 deg)"]


def test_corrected_model_lands_on_the_controller_tcp():
    class Model:
        def tcp(self, q):
            return np.array([float(np.sum(q)), 0.0, 0.5]), Rotation.identity()

    kin = corrected_kin_class(Model)()
    q = np.full(7, 0.1)
    kin.offset_p = np.array([0.003, -0.002, 0.001])
    kin.offset_r = Rotation.from_euler("z", 1.0, degrees=True)
    p, r = kin.tcp(q)
    assert np.allclose(p, kin.model_tcp(q)[0] + kin.offset_p)
    assert np.isclose(np.degrees(r.magnitude()), 1.0)


def test_twin_matches_the_package_scene():
    """``twin.py`` builds the carton, tray and crate as the package's ``scene.py`` does."""
    from rio.apps.kassow.gap import twin

    scene_py = twin.DEFAULT_PACKAGE / "scene.py"
    if not scene_py.exists():
        pytest.skip(f"no GaP package at {scene_py.parent}")
    source = scene_py.read_text()
    # The pure geometry between the tray and the carton body, without the simulator calls.
    block = source[source.index("TRAY_X0, TRAY_X1") : source.index("START_TILT_DEG = ")]
    names: dict = {"np": np, "R": Rotation, "slab": lambda *a, **k: None, "black": None}
    exec(compile(block, str(scene_py), "exec"), names)
    for tilt in (13.0, 23.0, 33.0):
        center, rot = names["carton_rest"](tilt)
        pose = np.array(twin.carton_xform(tilt))
        assert np.allclose(pose[:3], center, atol=1e-9)
        assert abs(np.dot(pose[3:7], rot.as_quat())) == pytest.approx(1.0)
    rim = next(w for w in twin._TRAY_WALLS if w[0] == "tray_end_-1")
    assert rim[2][1] + rim[1][1] == pytest.approx(names["RIM_Y"])
    crate = source[source.index("crate_rotation=") : source.index("def crate_pose")]
    assert "16.4" in crate and "-.1143" in crate
    assert twin._CRATE_TILT_DEG == 16.4 and twin._CRATE_ORIGIN[1] == -0.1143


def test_finger_points_follow_the_opening():
    from rio.apps.kassow.gap.cell import FINGER_POINTS

    wide, narrow = FINGER_POINTS(0.66), FINGER_POINTS(0.4)
    from rio.apps.kassow.gripper import width_m

    assert np.max(np.abs(wide[:, 1])) == pytest.approx(0.5 * width_m(0.66) + 0.012)  # the real AG-105, not the model
    assert np.max(np.abs(narrow[:, 1])) < np.max(np.abs(wide[:, 1]))
    assert np.max(wide[:, 2]) == pytest.approx(0.017)


def test_proprio_recorder_writes_every_field(tmp_path):
    import time

    from rio.apps.kassow.gap.record import ProprioRecorder

    class _Client:
        def __init__(self, state):
            self.state = state

        def get_state(self):
            return self.state

    arm = {"joint_q": np.arange(7.0), "joint_qd": np.zeros(7), "joint_tau": np.ones(7), "eef_pose": np.zeros(6)}
    arm |= {"alarm_code": np.uint32(0), "timestamp": 1.5}
    grip = {"gripper_position": 0.66, "gripper_commanded_position": 0.7, "timestamp": 2.5}
    env = SimpleNamespace(robot=SimpleNamespace(arm=_Client(arm), gripper=_Client(grip)))
    with ProprioRecorder(env, tmp_path / "proprio.npz", hz=100.0):
        time.sleep(0.15)
    data = np.load(tmp_path / "proprio.npz")
    n = len(data["wall_time"])
    assert n >= 5
    assert data["joint_q"].shape == (n, 7) and data["eef_pose"].shape == (n, 6)
    assert np.allclose(data["gripper_position"], 0.66) and float(data["hz"]) == 100.0
