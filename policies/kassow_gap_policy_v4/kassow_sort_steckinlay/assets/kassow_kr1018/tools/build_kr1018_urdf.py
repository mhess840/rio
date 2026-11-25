"""Build a full Kassow KR1018 URDF (visuals, collisions, inertias) from two sources.

* Kinematics, joint limits, effort/velocity, link masses and centres of mass: the
  Kassow kinematics URDF in rio-hw (``kr2_robot_S00V0000M1018.urdf``, from Kassow's xacro).
* Link shapes and colours: the RoboDK library file ``Kassow-Robots-KR1018.robot``.

The RoboDK meshes live in modified-DH frames; ``rio.xr.robodk.link_frames`` finds the
fixed transform from each URDF joint frame to the DH frame (and refuses when the two
chains disagree), so every mesh is written in its URDF link frame, in metres.

Run from the rio repo (needs rio, rio_hw, pinocchio, scipy):

    cd ~/Documents/rio
    uv run python ~/Documents/R2S2R_Transfer/kassow_kr1018/tools/build_kr1018_urdf.py \
        ~/Downloads/Kassow-Robots-KR1018.robot ~/Documents/R2S2R_Transfer/kassow_kr1018
"""

from __future__ import annotations

import struct
import sys
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from rio.xr.robodk import ENTRY_STRIDE, MESHES_AT, VERTEX_BYTES, link_frames, read_robodk
from rio_hw.robots.kassow_kinematics import DEFAULT_URDF_PATH

# Mesh i of the RoboDK file sits in the frame of pinocchio joint i (0 = base/universe),
# i.e. the child link of the i-th revolute joint. Fixed children ride along with it.
MESH_LINKS = ["base", "link1", "linkJ2", "link3", "linkJ4", "link5", "linkJ6", "end_effector"]
FIXED_CHILDREN = {"linkJ2": "link2", "linkJ4": "link4", "linkJ6": "link6"}
TINY_MASS = 1e-3
TINY_INERTIA = 1e-6


def read_colored_blocks(path: Path, links: int) -> list[list[tuple[tuple[float, ...], np.ndarray]]]:
    """Per link, the (RGBA, triangle soup in mm) blocks of the RoboDK file."""
    raw = zlib.decompress(Path(path).read_bytes()[4:])
    offset, entries = MESHES_AT, []
    while len(entries) < links * ENTRY_STRIDE:
        (count,) = struct.unpack_from("<q", raw, offset)
        offset += 8
        blocks = []
        for _ in range(count):
            (triangles,) = struct.unpack_from("<q", raw, offset)
            rgba = struct.unpack_from("<4f", raw, offset + 8)
            offset += 24
            end = offset + triangles * 3 * VERTEX_BYTES
            records = np.frombuffer(raw[offset:end], dtype=np.uint8).reshape(-1, VERTEX_BYTES)
            blocks.append((tuple(round(c, 3) for c in rgba), records[:, :12].copy().view("<f4").reshape(-1, 3).astype(float)))
            offset = end
        entries.append(blocks)
    return entries[::ENTRY_STRIDE]


def write_stl(path: Path, soup: np.ndarray) -> None:
    """Binary STL from a triangle soup ``(3T, 3)`` in metres."""
    tri = soup.reshape(-1, 3, 3).astype(np.float32)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    record = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    record["n"], record["v"] = normals, tri
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"Kassow KR1018 link mesh, metres".ljust(80, b" "))
        f.write(struct.pack("<I", len(tri)))
        f.write(record.tobytes())


def hull_soup(points: np.ndarray) -> tuple[np.ndarray, ConvexHull]:
    """Outward-facing triangle soup of the convex hull of ``points``."""
    hull = ConvexHull(points)
    inside = points[hull.vertices].mean(axis=0)
    tris = points[hull.simplices]
    flip = np.einsum("ij,ij->i", np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), tris[:, 0] - inside) < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris.reshape(-1, 3), hull


def solid_inertia(tris: np.ndarray, mass: float) -> tuple[np.ndarray, np.ndarray]:
    """Centroid and inertia tensor (about the centroid) of a closed, outward mesh of uniform density."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    total = vol.sum()
    centroid = (vol[:, None] * (a + b + c) / 4.0).sum(axis=0) / total
    # Second moment of each tetrahedron (origin, a, b, c).
    s = a + b + c
    cov = sum(v / 20.0 * (np.outer(a_, a_) + np.outer(b_, b_) + np.outer(c_, c_) + np.outer(s_, s_)) for v, a_, b_, c_, s_ in zip(vol, a, b, c, s))
    cov = cov - total * np.outer(centroid, centroid)
    inertia = (np.trace(cov) * np.eye(3) - cov) * (mass / total)
    return centroid, inertia


def origin_matrix(element: ET.Element | None) -> np.ndarray:
    """4x4 from a URDF ``<origin>`` (xyz, rpy as fixed-axis XYZ)."""
    m = np.eye(4)
    if element is None:
        return m
    xyz = [float(v) for v in element.get("xyz", "0 0 0").split()]
    r, p, y = (float(v) for v in element.get("rpy", "0 0 0").split())
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    m[:3, :3] = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    m[:3, 3] = xyz
    return m


def fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def main(source: Path, out_dir: Path) -> None:
    tree = ET.parse(DEFAULT_URDF_PATH)
    robot = tree.getroot()
    links = {link.get("name"): link for link in robot.findall("link")}
    joints = {j.find("child").get("link"): j for j in robot.findall("joint")}

    dh = read_robodk(source, joints=7).dh
    frames = link_frames(DEFAULT_URDF_PATH, dh)  # raises if DH and URDF disagree
    blocks = read_colored_blocks(source, len(MESH_LINKS))

    colors: dict[tuple[float, ...], str] = {}
    for index, name in enumerate(MESH_LINKS):
        frame = frames[index]
        link = links[name]
        everything = []
        for rgba, soup in blocks[index]:
            material = colors.setdefault(rgba, f"kassow_{len(colors)}")
            everything.append((material, rgba, soup / 1000.0 @ frame[:3, :3].T + frame[:3, 3]))
        # One visual STL per colour.
        by_material: dict[str, list[np.ndarray]] = {}
        for material, _, soup in everything:
            by_material.setdefault(material, []).append(soup)
        for material, soups in by_material.items():
            stl = f"meshes/visual/{name}_{material}.stl"
            write_stl(out_dir / stl, np.concatenate(soups))
            visual = ET.SubElement(link, "visual")
            ET.SubElement(visual, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename=stl)
            ET.SubElement(visual, "material", name=material)
        points = np.concatenate([soup for _, _, soup in everything])
        hull_tris, _ = hull_soup(points)
        stl = f"meshes/collision/{name}_hull.stl"
        write_stl(out_dir / stl, hull_tris)
        collision = ET.SubElement(link, "collision")
        ET.SubElement(collision, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(ET.SubElement(collision, "geometry"), "mesh", filename=stl)

        # Inertia: total mass of the rigid body (link + fixed child) from Kassow,
        # COM from Kassow (mass-weighted), tensor from the convex hull at uniform density.
        parts = [(link, np.eye(4))]
        if name in FIXED_CHILDREN:
            child = FIXED_CHILDREN[name]
            parts.append((links[child], origin_matrix(joints[child].find("origin"))))
        masses, coms = [], []
        for part, to_parent in parts:
            inertial = part.find("inertial")
            masses.append(float(inertial.find("mass").get("value")))
            com_local = origin_matrix(inertial.find("origin"))[:3, 3]
            coms.append(to_parent[:3, :3] @ com_local + to_parent[:3, 3])
        mass = sum(masses)
        com = sum(m * c for m, c in zip(masses, coms)) / mass if mass > 0 else np.zeros(3)
        _, inertia = solid_inertia(hull_tris.reshape(-1, 3, 3), mass)
        for part, _ in parts:
            part.remove(part.find("inertial"))
        inertial = ET.Element("inertial")
        ET.SubElement(inertial, "origin", xyz=fmt(com), rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=f"{mass:.6g}")
        ET.SubElement(inertial, "inertia", ixx=f"{inertia[0, 0]:.6g}", ixy=f"{inertia[0, 1]:.6g}", ixz=f"{inertia[0, 2]:.6g}",
                      iyy=f"{inertia[1, 1]:.6g}", iyz=f"{inertia[1, 2]:.6g}", izz=f"{inertia[2, 2]:.6g}")
        link.insert(0, inertial)
        if name in FIXED_CHILDREN:  # keep the frame, give it a negligible body so every parser is happy
            child_inertial = ET.Element("inertial")
            ET.SubElement(child_inertial, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(child_inertial, "mass", value=f"{TINY_MASS}")
            ET.SubElement(child_inertial, "inertia", ixx=f"{TINY_INERTIA}", ixy="0", ixz="0", iyy=f"{TINY_INERTIA}", iyz="0", izz=f"{TINY_INERTIA}")
            links[FIXED_CHILDREN[name]].insert(0, child_inertial)
        print(f"{name:13s} mass {mass:6.2f} kg  com {np.round(com, 4)}  I diag {np.round(np.diag(inertia), 4)}  "
              f"{sum(len(s) for _, _, s in everything) // 3} tris, hull {len(hull_tris) // 3}")

    for rgba, material in colors.items():
        element = ET.Element("material", name=material)
        ET.SubElement(element, "color", rgba=fmt(rgba))
        robot.insert(0, element)
    # MuJoCo reads this extension (keep mesh sub-paths, keep visuals); other parsers ignore it.
    mujoco = ET.Element("mujoco")
    ET.SubElement(mujoco, "compiler", strippath="false", discardvisual="false", balanceinertia="true")
    robot.insert(0, mujoco)
    robot.set("name", "kassow_kr1018")
    ET.indent(tree, "  ")
    header = ("<?xml version=\"1.0\"?>\n<!-- Kassow KR1018: kinematics/limits/masses from Kassow's xacro (rio-hw), shapes from the RoboDK library.\n"
              "     Generated by tools/build_kr1018_urdf.py. Inertia tensors are convex-hull estimates; damping is Kassow's placeholder. -->\n")
    (out_dir / "kr1018.urdf").write_text(header + ET.tostring(robot, encoding="unicode") + "\n")
    print("wrote", out_dir / "kr1018.urdf")


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser())
