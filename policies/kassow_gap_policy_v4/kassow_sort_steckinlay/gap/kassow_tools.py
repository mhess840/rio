"""Privileged tools this twin adds to a graph: where a bay of the crate insert is.

The bay is measured from the insert's own panels every call, so a graph aimed at
a bay follows it when the compartments shift. Privileged: it reads the simulator,
which a real robot cannot -- Phase 4 replaces it with perception.
"""
from __future__ import annotations

import numpy as np

import kassow_task as kt


def _se3(position, quat_xyzw) -> dict:
    x, y, z, w = (float(v) for v in quat_xyzw)
    p = [float(v) for v in position]
    return {"position": {"x": p[0], "y": p[1], "z": p[2]}, "rotation": {"w": w, "x": x, "y": y, "z": z}}


def register_kassow_tools(registry, env, bus) -> None:
    def slot_goal(space: int = kt.SPACE) -> dict:
        """The carton's goal pose centred in bay ``space``, and the crate's normal to descend along."""

        def read():
            point, rotation = kt.twin.slot_goal(env, int(space))
            point = np.asarray(point, dtype=float)
            return point, rotation.as_quat()

        point, quat = bus.call(read)
        normal = kt.twin.crate_rotation.apply([0.0, 0.0, 1.0])
        return {
            "space": int(space),
            "goal": _se3(point, quat),
            "normal": {"x": float(normal[0]), "y": float(normal[1]), "z": float(normal[2])},
        }

    registry.register_callable(
        "sim.kassow_slot_goal",
        slot_goal,
        summary="Ground-truth goal pose of the carton centred in one bay of the crate insert, and the crate normal.",
        tags=("privileged",),
    )


def register_debug_tools(registry, env, bus) -> None:
    """``sim.kassow_contacts``: which bodies touch right now, and how hard. For debugging graphs."""
    register_kassow_tools(registry, env, bus)

    def contacts(min_impulse: float = 1e-5) -> dict:
        def read():
            probe = env.contacts
            probe.update(None)
            shapes = probe.geom_to_shape
            shape_body = env.model.shape_body.numpy()
            labels = [str(s).rsplit("/", 1)[-1] for s in env.model.body_label]
            out = {}
            for (g1, g2), imp, depth in zip(probe.geoms, probe.impulses, probe.depths):
                s1, s2 = int(shapes[g1]), int(shapes[g2])
                b1 = labels[shape_body[s1]] if s1 >= 0 and shape_body[s1] >= 0 else "world"
                b2 = labels[shape_body[s2]] if s2 >= 0 and shape_body[s2] >= 0 else "world"
                force = float(np.linalg.norm(imp)) / probe.dt
                key = " | ".join(sorted((b1, b2)))
                if force * probe.dt >= min_impulse:
                    out[key] = max(out.get(key, 0.0), round(force, 2))
            jl = [str(x).rsplit("/", 1)[-1] for x in env.model.joint_label]
            q = env.state.joint_q.numpy()
            finger = float(q[env.model.joint_q_start.numpy()[jl.index("left_outer_knuckle_joint")]])
            from scipy.spatial.transform import Rotation as R
            p, quat = env.arm("kassow").ee_pose(env.state)
            box = np.asarray(env["fan_box"].pose, dtype=float)
            rel = R.from_quat(box[3:]).inv()
            return out, finger, (rel.apply(p - box[:3])).round(4).tolist(), (rel * R.from_quat(quat)).as_quat().round(4).tolist()
        pairs, finger, tcp_p, tcp_q = bus.call(read)
        return {"pairs_N": pairs, "finger_q": round(finger, 3), "tcp_in_carton": tcp_p, "tcp_in_carton_quat": tcp_q}

    registry.register_callable("sim.kassow_contacts", contacts,
                               summary="Every touching body pair and its contact force [N].", tags=("privileged",))
