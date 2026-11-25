"""Raise unless the carton came out of the pocket with the hand."""
from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    rise_m: float


def run(ctx: NodeContext, before: dict, after: dict, least: float = 0.04) -> Output:
    del ctx
    rise = float(after["position"]["z"]) - float(before["position"]["z"])
    if rise < least:
        raise RuntimeError(f"the carton rose only {1000 * rise:.0f} mm with the hand: not held")
    return {"rise_m": rise}
