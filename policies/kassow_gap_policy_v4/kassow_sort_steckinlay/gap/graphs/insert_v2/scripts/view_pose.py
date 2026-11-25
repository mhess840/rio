"""Where the wrist camera looks at the carton from: a fixed hand pose, from the side of the tray, about 0.45 m
from the carton and 60 deg above it (run/find_view_pose.py, 2026-11-25). From there the camera sees the carton's
large face whole, past the tray's walls and clear of the fingers, at every tilt of the range and lying flat;
the pregrasp view and the overview see only a strip of it.

TCP pose in the world frame (m, quat xyzw); joints from home: [5.8484, -0.5308, 2.3636, 1.628, -0.1567, 0.8848, -0.1159]."""
import sys
from pathlib import Path
from typing import TypedDict

from gap import NodeContext
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from poses import se3  # noqa: E402

VIEW_TCP = ([0.203334, -0.050985, 1.216734], [0.640051, -0.721073, 0.15473, -0.215514])


class Output(TypedDict):
    view: dict


def run(ctx: NodeContext) -> Output:
    del ctx
    return {"view": se3(VIEW_TCP[0], R.from_quat(VIEW_TCP[1]))}
