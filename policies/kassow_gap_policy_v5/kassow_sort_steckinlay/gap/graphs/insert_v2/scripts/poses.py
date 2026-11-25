"""Pose helpers shared by this graph's scripts: Se3 dicts (wxyz) <-> scipy."""
import numpy as np
from scipy.spatial.transform import Rotation as R


def to_rt(pose: dict):
    p, q = pose["position"], pose["rotation"]
    return np.array([p["x"], p["y"], p["z"]], float), R.from_quat([q["x"], q["y"], q["z"], q["w"]])


def se3(p, r: R) -> dict:
    x, y, z, w = r.as_quat()
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def vec(d: dict) -> np.ndarray:
    return np.array([d["x"], d["y"], d["z"]], float)
