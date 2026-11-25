"""Approximate the D435i enclosure around the measured RGB optical frame."""
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


def housing(pose):
    rotation = Rotation.from_quat(pose[3:])
    for name, offset, half, color in (
        ("housing", (-.022,0,-.015), (.045,.0125,.012), (.69,.70,.69)),
        ("face", (-.022,0,-.0024), (.043,.010,.0006), (.08,.09,.10)),
        ("rgb", (0,0,-.0012), (.0032,.0032,.0005), (.12,.21,.25)),
        ("ir", (-.050,0,-.0012), (.0036,.0036,.0005), (.12,.21,.25)),
    ):
        point = np.array(pose[:3]) + rotation.apply(offset)
        yield name, half, (*point,*rotation.as_quat()), color


def add_wrist(flange, pose):
    parts = list(housing(pose))
    # Center the housing along the jaw opening direction (flange Y).
    lateral_offset = parts[0][2][1]
    for name,half,xf,color in parts:
        xf = (xf[0], xf[1]-lateral_offset, *xf[2:])
        ET.SubElement(flange, "geom", type="box", name="wrist_camera_"+name,
                      size=" ".join(map(str,half)), pos=" ".join(map(str,xf[:3])),
                      quat=" ".join(map(str,(xf[6],*xf[3:6]))),
                      rgba=" ".join(map(str,(*color,1))), group="1",
                      contype="0", conaffinity="0", density="0")
