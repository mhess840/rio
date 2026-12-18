# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""AG gripper part soups -> ``gripper_mesh.npz`` for ``rio.xr.ghost.GripperModel``. See README.md.

Usage: build.py <folder with parts.npz and housing.npy> <cell mm> <out.npz> [ag105|ag95]
"""

import sys

import numpy as np
from scipy.spatial import cKDTree

from rio.xr.robodk import cluster

TIP_PARTS = ("FINGERTIP", "DISTAL_PHALANX", "M3X5", "к")  # "к" names the joint pins
# Per model, read off the CAD (mm, STEP frame): mount face centre (CX, Y0, CZ); right finger's proximal phalanx pivot
# on the body, its joint with the distal phalanx, the parallel rod's joint with the distal phalanx and the rod's pivot
# on the body (None: the parallelogram point ROD_JOINT - (JOINT - PIVOT)); stroke; adapter plate between the robot
# flange and the gripper. AG-105-145 (the gripper on the Kassow, 2026-12-18): its STEP names only some parts, so
# ``roles`` maps the part numbers of tessellate_solids.py to tip / turn / pair / static (left and right side).
MODELS = {
    "ag95": {"cx": 20.5, "y0": -25.72, "cz": 93.0, "pivot": (37.0, 85.0), "joint": (75.0, 122.5),
             "rod_joint": (86.5, 118.0), "rod_pivot": None, "stroke_m": 0.095, "adapter_m": 0.0, "roles": None},
    "ag105": {"cx": 3.9, "y0": -54.0, "cz": -0.7, "pivot": (19.9, 55.4), "joint": (83.9, 113.6),
              "rod_joint": (96.0, 98.3), "rod_pivot": (40.5, 47.9), "stroke_m": 0.145, "adapter_m": 0.005,
              "roles": {"tip": (2, 10, 12, 25, 20, 22, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38),
                        "crank": (8, 26), "proximal": (15, 17), "rod": (13, 23), "pair": (11, 14, 21, 24)}},
}  # fmt: skip
CFG = dict(MODELS["ag105"])  # the model being built; main() fills it


def to_flange(points: np.ndarray) -> np.ndarray:
    """STEP mm to flange metres: x stays (opening), y becomes z (approach), z becomes -y; plus the adapter plate."""
    p = np.asarray(points, dtype=float)
    cx, y0, cz = CFG["cx"], CFG["y0"], CFG["cz"]
    return np.stack([p[..., 0] - cx, -(p[..., 2] - cz), p[..., 1] - y0 + 1000 * CFG["adapter_m"]], -1) / 1000


def mirror(point: np.ndarray) -> np.ndarray:
    return np.array([2 * CFG["cx"] - point[0], point[1], point[2]])


def role(key: str) -> str:
    """tip, crank, proximal, rod, pair or static for one part of ``parts.npz``."""
    name, number = key.split("|")[-1], int(key.split(":")[0])
    if CFG["roles"] is not None:
        return next((r for r, numbers in CFG["roles"].items() if number in numbers), "static")
    if any(tag in name for tag in TIP_PARTS):
        return "tip"
    if "PROXIMAL_PHALANX" in name or "CRANK" in name:
        return "proximal"
    if "PARALLEL_ROB" in name:
        return "rod"
    if "ADAPTIVE" in name or not key.split(":")[1]:
        return "pair"
    return "static"


def ends(soup: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper end of an elongated part (centroids of the last 4 mm along its long axis)."""
    flat = soup[:, :2] - soup[:, :2].mean(0)
    along = flat @ np.linalg.svd(flat, full_matrices=False)[2][0]
    first, last = soup[along < along.min() + 4.0].mean(0), soup[along > along.max() - 4.0].mean(0)
    low, high = sorted((first, last), key=lambda point: point[1])
    return low, high


def main(folder: str, cell_mm: float, out_path: str, model: str = "ag105") -> None:
    CFG.update(MODELS[model])
    cx, cz = CFG["cx"], CFG["cz"]
    PIVOT, JOINT, ROD_JOINT = (np.array([*CFG[k], cz]) for k in ("pivot", "joint", "rod_joint"))
    parts = np.load(f"{folder}/parts.npz")
    housing = np.load(f"{folder}/housing.npy").reshape(-1, 3, 3)
    # The housing surface model also carries copies of the finger parts; keep what no solid covers.
    distance, _ = cKDTree(np.concatenate([parts[key] for key in parts.files])).query(housing.mean(1))
    static = [housing[distance > 2.0].reshape(-1, 3)]
    sides = {side: {"tip": [], "turns": [], "pairs": []} for side in ("left", "right")}
    for key in parts.files:
        soup = parts[key]
        side = "left" if soup[:, 0].mean() < cx else "right"
        place = (lambda p: p) if side == "right" else mirror
        arm = place(JOINT) - place(PIVOT)
        rod_pivot = place(ROD_JOINT) - arm if CFG["rod_pivot"] is None else place(np.array([*CFG["rod_pivot"], cz]))
        kind = role(key)
        if kind == "tip":
            sides[side]["tip"].append(soup)
        elif kind in ("proximal", "crank"):
            sides[side]["turns"].append((soup, place(PIVOT)))
        elif kind == "rod":
            sides[side]["turns"].append((soup, rod_pivot))
        elif kind == "pair":
            sides[side]["pairs"].append((soup, *ends(soup)))
        else:
            static.append(soup)
    out: dict[str, np.ndarray] = {"stroke_m": np.array(CFG["stroke_m"]), "model": np.array(model)}

    def put(prefix: str, soup: np.ndarray) -> None:
        vertices, triangles = cluster(to_flange(soup), cell_mm / 1000)
        out[f"{prefix}_vertices"] = vertices.astype(np.float32)
        out[f"{prefix}_triangles"] = triangles.astype(np.int32)
        print(prefix, len(triangles))

    put("static", np.concatenate(static))
    for side, groups in sides.items():
        place = (lambda p: p) if side == "right" else mirror
        put(f"{side}_tip", np.concatenate(groups["tip"]))
        for k, (soup, pivot) in enumerate(groups["turns"]):
            put(f"{side}_turn{k}", soup)
            out[f"{side}_turn{k}_pivot"] = to_flange(pivot)
        for k, (soup, low, high) in enumerate(groups["pairs"]):
            put(f"{side}_pair{k}", soup)
            out[f"{side}_pair{k}_low"], out[f"{side}_pair{k}_high"] = to_flange(low), to_flange(high)
        out[f"{side}_turns"], out[f"{side}_pairs"] = np.array(len(groups["turns"])), np.array(len(groups["pairs"]))
        out[f"{side}_pivot"], out[f"{side}_joint"] = to_flange(place(PIVOT)), to_flange(place(JOINT))
    np.savez_compressed(out_path, **out)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3], *sys.argv[4:5])
