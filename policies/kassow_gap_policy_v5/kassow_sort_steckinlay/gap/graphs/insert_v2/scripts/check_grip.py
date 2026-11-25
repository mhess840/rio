"""Raise unless the jaws stopped on something: a hand shut on air reads fully closed."""
from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    open_fraction: float


def run(ctx: NodeContext, least: float = 0.12) -> Output:
    reading = float(ctx.tool("robot.get_gripper")["position"])  # 1 open, 0 shut; the 24 mm carton holds it near 0.25
    if reading < least:
        raise RuntimeError(f"the jaws closed on nothing ({reading:.2f} open)")
    return {"open_fraction": reading}
