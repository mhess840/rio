# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""What a GaP rollout keeps beyond the graph's own log: proprioception and a manifest.

``ProprioRecorder`` samples the arm and the gripper at a fixed rate for the whole run and writes ``proprio.npz``.
``write_manifest`` stores what is needed to reproduce or cite the run: code versions (commit plus the uncommitted
diff as ``code/<repo>.patch``), the policy's files and hashes, the calibrations, the run's arguments and the
operator's note on the start state.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from rio.apps.kassow.camera_calibration import PACKAGED_CALIBRATION_DIR

ARM_FIELDS = ("joint_q", "joint_qd", "joint_tau", "eef_pose", "alarm_code", "timestamp")
"""Arm state fields kept per sample (``eef_pose``: the controller's flange pose6 in the base frame)."""
GRIPPER_FIELDS = ("gripper_position", "gripper_commanded_position", "timestamp")
"""Gripper state fields kept per sample (positions 0 shut .. 1 open; feedback arrives at about 2 Hz)."""


class ProprioRecorder:
    """Context manager that samples the arm and gripper of a live env and writes them to ``path`` (``.npz``).

    Every array has one row per sample. ``wall_time`` is when the sample was taken; ``arm_timestamp`` and
    ``gripper_timestamp`` are the drivers' own stamps of the state they returned.

    Args:
        env: Live rio env with ``robot.arm`` and ``robot.gripper`` clients.
        path: Output ``.npz`` file.
        hz: Sampling rate.
    """

    def __init__(self, env: Any, path: Path, *, hz: float = 50.0) -> None:
        self.env = env
        self.path = Path(path)
        self.hz = float(hz)
        self.rows: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> ProprioRecorder:
        self._thread = threading.Thread(target=self._run, name="proprio-record", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self.write()

    def _run(self) -> None:
        period = 1.0 / self.hz
        next_t = time.monotonic()
        while not self._stop.is_set():
            try:
                arm = self.env.robot.arm.get_state()
                grip = self.env.robot.gripper.get_state()
                if not isinstance(arm, dict) or not isinstance(grip, dict):  # a driver not publishing yet
                    next_t += period
                    time.sleep(max(0.0, next_t - time.monotonic()))
                    continue
                row = {"wall_time": time.time()}
                for key in ARM_FIELDS:
                    row[f"arm_{key}" if key == "timestamp" else key] = np.array(arm[key], dtype=float, copy=True)
                for key in GRIPPER_FIELDS:
                    name = "gripper_timestamp" if key == "timestamp" else key
                    row[name] = float(np.asarray(grip.get(key, np.nan)).reshape(-1)[0])
                self.rows.append(row)
            except Exception as exc:  # recording must never stop the rollout
                logger.warning("proprio sample skipped: {}", exc)
            next_t += period
            time.sleep(max(0.0, next_t - time.monotonic()))

    def write(self) -> None:
        """Write the samples so far to ``path``."""
        if not self.rows:
            logger.warning("no proprio samples to write")
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {key: np.stack([np.asarray(r[key]) for r in self.rows]) for key in self.rows[0]}
        arrays["hz"] = np.asarray(self.hz)
        np.savez_compressed(self.path, allow_pickle=False, **arrays)
        logger.info("proprio {}: {} samples at {:.0f} Hz", self.path, len(self.rows), self.hz)


def _git(directory: Path) -> dict[str, Any]:
    """Commit, branch and dirty state of the repository that holds ``directory``."""

    def run(*cmd: str) -> str:
        return subprocess.run(["git", "-C", str(directory), *cmd], capture_output=True, text=True, check=False).stdout.strip()

    return {
        "path": run("rev-parse", "--show-toplevel"),
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty_files": [line[3:] for line in run("status", "--porcelain").splitlines()],
    }


def _file_hashes(folder: Path) -> dict[str, str]:
    """SHA-256 of every file under ``folder``, by relative path."""
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def _plain(value: Any) -> Any:
    """``value`` as JSON-friendly data."""
    if is_dataclass(value) and not isinstance(value, type):
        return {k: _plain(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_manifest(log_dir: Path, args: Any, package: Path, extra: dict[str, Any]) -> Path:
    """Write ``manifest.json`` and copy the calibrations in use into ``log_dir/calibration/``.

    Args:
        log_dir: The run's log folder.
        args: The run's arguments (a dataclass).
        package: The policy's twin folder (``.../kassow_sort_steckinlay``).
        extra: Further entries, e.g. TCP offset and camera settings.

    Returns:
        The manifest's path.
    """
    import rio_hw

    policy_root = package.parent
    hashes = _file_hashes(policy_root)
    calib_dir = log_dir / "calibration"
    calib_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(PACKAGED_CALIBRATION_DIR.glob("*.json")):
        shutil.copy2(path, calib_dir / path.name)
    code = {"rio": _git(Path(__file__).resolve().parent), "rio_hw": _git(Path(rio_hw.__file__).resolve().parent)}
    code_dir = log_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    for name, info in code.items():
        diff = subprocess.run(["git", "-C", info["path"], "diff", "HEAD"], capture_output=True, text=True, check=False).stdout
        (code_dir / f"{name}.patch").write_text(diff)
        info["patch"] = f"code/{name}.patch" if diff else None
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "args": _plain(args),
        "note": getattr(args, "note", ""),
        "code": code,
        "policy": {
            "folder": str(policy_root),
            "files": len(hashes),
            "sha256_of_hashes": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
            "file_sha256": hashes,
        },
        "calibration_files": sorted(p.name for p in calib_dir.glob("*.json")),
        **_plain(extra),
    }
    path = log_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=1))
    return path
