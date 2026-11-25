"""Which graph node is running now, for video overlays and probes.

The pinned gap runtime takes no node callbacks, so SolutionGraph.recording_stage
stays at "Graph: planning". Its tracer does see every node start; this wraps that.
"""
from gap.runtime.tracing import DagTrace

CURRENT = {"node": ""}
_orig = DagTrace.start_node


def _start_node(self, name):
    CURRENT["node"] = str(name)
    return _orig(self, name)


DagTrace.start_node = _start_node


def stage() -> str:
    node = CURRENT["node"]
    if not node:
        return "Graph: Start"
    scope, _, inner = node.partition(".")
    return f"Teilgraph: {scope}   ·   Knoten: {inner}" if inner else f"Knoten: {scope}"
