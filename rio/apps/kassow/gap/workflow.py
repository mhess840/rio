# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""Run a GaP v3 workflow with ``script`` nodes, as the package's graphs use them.

``rio.graph`` (branch ``graph-handeye``) runs only registered tools. The GaP
package's graphs (``gap/graphs/insert_v2``) are mostly ``script`` nodes: a Python
file with ``run(ctx, **inputs)`` that calls the cell through ``ctx.tool(name, **inputs)``.
This walker covers what those graphs use: ``subgraph``, ``script``, ``tool``,
``noop`` and ``end`` nodes, static and conditional edges, ``$ref`` inputs and a
subgraph's ``on_error``. It runs one node at a time; there is no parallelism.

The scripts import ``gap`` (for ``NodeContext``) and ``kassow_task`` (through
``gap/calib.py``). :func:`install_shims` puts stand-ins for both into
``sys.modules`` before the first script loads.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

START, END = "START", "END"
CallTool = Callable[[str, dict[str, Any]], dict[str, Any]]
"""``call_tool(name, inputs)`` runs one cell tool and returns its output."""
Event = dict[str, Any]


class Stopped(Exception):
    """The operator declined a motion or stopped the run; never turned into ``on_error``."""


class NodeContext:
    """What a GaP script receives as ``ctx``: the cell's tools, nothing else.

    Args:
        call_tool: Dispatch to the cell.
        node: Path of the running node, e.g. ``grasp/approach``.
    """

    def __init__(self, call_tool: CallTool, node: str) -> None:
        self._call_tool = call_tool
        self.node = node

    def tool(self, name: str, **inputs: Any) -> dict[str, Any]:
        """Run the cell tool ``name`` and return its output."""
        return self._call_tool(name, inputs)


def install_shims(kassow_task: types.ModuleType) -> None:
    """Make ``import gap`` and ``import kassow_task`` resolve to the real-cell stand-ins."""
    gap = types.ModuleType("gap")
    gap.NodeContext = NodeContext  # ty: ignore[unresolved-attribute]
    sys.modules["gap"] = gap
    sys.modules["kassow_task"] = kassow_task


def load_script(path: Path) -> Callable[..., Any]:
    """The ``run`` function of a GaP script file."""
    name = f"_gap_script_{path.parent.parent.name}_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    run = getattr(module, "run", None)
    if not callable(run):
        raise ImportError(f"{path} has no run(ctx, ...)")
    return run


def resolve(value: Any, outputs: dict[str, Any]) -> Any:
    """Replace ``{"$ref": "node"}`` and ``{"$ref": "node.field"}`` by earlier outputs of the same scope."""
    if isinstance(value, dict):
        if set(value) == {"$ref"}:
            node, _, key = str(value["$ref"]).partition(".")
            if node not in outputs:
                raise KeyError(f"$ref {value['$ref']!r}: node {node!r} has not run")
            out = outputs[node]
            return out[key] if key else out
        return {k: resolve(v, outputs) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, outputs) for v in value]
    return value


@dataclass
class Result:
    """How a run ended.

    Attributes:
        status: ``success`` / ``failure`` (an end node), ``stopped`` (operator) or ``error``.
        end: The end node reached, if any.
        reason: One line for the log.
        outputs: Outputs of every node, by path.
    """

    status: str
    end: str | None = None
    reason: str = ""
    outputs: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "success"


class Runner:
    """Walks one GaP v3 workflow file.

    Args:
        graph_dir: Folder with ``workflow.json`` and ``scripts/``.
        call_tool: The cell's tools.
        on_event: Receives every event (log, terminal).
        should_stop: Polled before every node; True stops the run.
        overrides: By node path (``insert/slot``): a callable runs a script node instead of its file
            (``run(ctx, **inputs)``); a dict replaces a tool node's inputs.
    """

    def __init__(
        self,
        graph_dir: Path,
        call_tool: CallTool,
        *,
        on_event: Callable[[Event], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        self.overrides = dict(overrides or {})
        self.graph_dir = Path(graph_dir)
        self.workflow = json.loads((self.graph_dir / "workflow.json").read_text())
        if self.workflow.get("version") != 3:
            raise ValueError(f"{self.graph_dir}: only GaP v3 workflows are supported")
        self.call_tool = call_tool
        self.on_event = on_event
        self.should_stop = should_stop
        self.outputs: dict[str, Any] = {}
        self._scripts: dict[str, Callable[..., Any]] = {}

    @property
    def name(self) -> str:
        return str(self.workflow.get("meta", {}).get("name", self.graph_dir.name))

    def scripts(self) -> list[Path]:
        """Every script file the workflow names, in the order they appear."""
        seen: list[Path] = []
        for sg in self.workflow.get("subgraphs", {}).values():
            for node in sg.get("nodes", {}).values():
                if node.get("type") == "script":
                    path = self.graph_dir / node["script"]
                    if path not in seen:
                        seen.append(path)
        return seen

    def tools(self) -> set[str]:
        """Every tool name the workflow calls directly from a ``tool`` node."""
        names = set()
        for scope in (self.workflow, *self.workflow.get("subgraphs", {}).values()):
            for node in scope.get("nodes", {}).values():
                if node.get("type") == "tool":
                    names.add(str(node["tool"]))
        return names

    def run(self, start: str | None = None) -> Result:
        """Walk from ``START`` (or from the top-level node ``start``) to an end node."""
        self._emit("run_start", "", name=self.name, start=start)
        try:
            end, status = self._scope(self.workflow, "", start)
        except Stopped as stop:
            return self._finish(Result("stopped", reason=str(stop)))
        except Exception as error:
            return self._finish(Result("error", reason=f"{type(error).__name__}: {error}"))
        return self._finish(Result(status, end=end, reason=f"{status} at {end}"))

    def run_node(self, path: str, inputs: dict[str, Any] | None = None) -> Any:
        """Run one node of a subgraph by its path (``grasp/look``) with explicit inputs; for checks."""
        top, _, inner = path.partition("/")
        sg = self.workflow["subgraphs"][self.workflow["nodes"][top]["ref"]]
        node = dict(sg["nodes"][inner])
        if inputs is not None:
            node["inputs"] = inputs
        return self._node(node, path, {})

    # --- scopes ---------------------------------------------------------------

    def _scope(self, scope: dict, prefix: str, start: str | None = None) -> tuple[str, str]:
        """Walk one scope from ``START`` or from ``start``. Returns (terminal node, its status or exit value)."""
        nodes = scope["nodes"]
        edges = [tuple(e) for e in scope.get("edges", [])]
        cond = scope.get("conditional_edges", {})
        outputs: dict[str, Any] = {}
        current = start or _single([dst for src, dst in edges if src == START], f"{prefix or 'workflow'}: START")
        if current not in nodes:
            raise KeyError(f"{prefix or 'workflow'}: no node {current!r}")
        for _ in range(200):
            if self.should_stop is not None and self.should_stop():
                raise Stopped(f"operator stopped before {prefix}{current}")
            node = nodes[current]
            path = f"{prefix}{current}"
            if node["type"] == "end":
                self._emit("end", path, status=node.get("status"))
                return current, str(node.get("status", "failure"))
            out = self._node(node, path, outputs)
            outputs[current] = out
            self.outputs[path] = out
            if current in cond:
                field_name = cond[current].get("router_field") or "exit"
                value = str(out.get(field_name)) if isinstance(out, dict) else None
                if value not in cond[current]["mapping"]:
                    raise RuntimeError(f"{path}: {field_name}={value!r} has no target")
                nxt = cond[current]["mapping"][value]
                self._emit("route", path, value=value, to=nxt)
            else:
                nxt = _single([dst for src, dst in edges if src == current], f"{path}: next node")
            if nxt == END:
                return current, current
            current = nxt
        raise RuntimeError(f"{prefix or 'workflow'}: more than 200 node visits")

    # --- nodes ----------------------------------------------------------------

    def _node(self, node: dict, path: str, outputs: dict[str, Any]) -> Any:
        kind = node["type"]
        if kind == "noop":
            self._emit("node", path, type="noop")
            return {}
        if kind == "subgraph":
            return self._subgraph(node, path)
        inputs = resolve(node.get("inputs") or {}, outputs)
        if kind == "tool":
            if isinstance(self.overrides.get(path), dict):
                inputs = dict(self.overrides[path])
                self._emit("override", path, inputs=inputs)
            return self._timed(path, "tool", str(node["tool"]), inputs, lambda: self.call_tool(node["tool"], inputs))
        if kind == "script":
            script = self.graph_dir / node["script"]
            ctx = NodeContext(self._tool_from(path), path)
            if path in self.overrides:
                override = self.overrides[path]
                return self._timed(
                    path,
                    "script",
                    f"real-cell:{getattr(override, '__name__', 'override')}",
                    inputs,
                    lambda: override(ctx, **inputs),
                )
            run = self._scripts.get(str(script)) or self._scripts.setdefault(str(script), load_script(script))
            return self._timed(path, "script", script.name, inputs, lambda: run(ctx, **inputs))
        raise ValueError(f"{path}: node type {kind!r} is not supported here")

    def _subgraph(self, node: dict, path: str) -> dict[str, Any]:
        sg = self.workflow["subgraphs"][node["ref"]]
        self._emit("subgraph_start", path)
        try:
            terminal, _ = self._scope(sg, f"{path}/")
            exit_value = terminal
        except Stopped:
            raise
        except Exception as error:
            if sg.get("on_error") is None:
                raise
            self._emit("subgraph_error", path, error=f"{type(error).__name__}: {error}")
            exit_value = str(sg["on_error"])
        self._emit("subgraph_end", path, exit=exit_value)
        return {"exit": exit_value}

    def _tool_from(self, path: str) -> CallTool:
        def call(name: str, inputs: dict[str, Any]) -> dict[str, Any]:
            return self._timed(path, "tool", name, inputs, lambda: self.call_tool(name, inputs))

        return call

    def _timed(self, path: str, kind: str, name: str, inputs: dict, fn: Callable[[], Any]) -> Any:
        self._emit(f"{kind}_start", path, name=name, inputs=inputs)
        started = time.monotonic()
        try:
            out = fn()
        except Stopped:
            raise
        except Exception as error:
            self._emit(f"{kind}_error", path, name=name, error=f"{type(error).__name__}: {error}")
            raise
        self._emit(f"{kind}_end", path, name=name, outputs=out, elapsed_s=round(time.monotonic() - started, 2))
        return out

    def _emit(self, kind: str, path: str, **data: Any) -> None:
        if self.on_event is not None:
            self.on_event({"t": round(time.time(), 3), "event": kind, "node": path, **data})

    def _finish(self, result: Result) -> Result:
        self._emit("run_end", "", status=result.status, end=result.end, reason=result.reason)
        result.outputs = dict(self.outputs)
        return result


def _single(items: list[str], what: str) -> str:
    if len(items) != 1:
        raise RuntimeError(f"{what}: expected one edge, found {items}")
    return items[0]
