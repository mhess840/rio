# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""Record a running rio-hw camera client to an MP4 file next to a policy rollout.

The RealSense device belongs to the process that runs the policy, so the recording has to happen
there: a thread polls the client's newest frame and pipes new frames to ``ffmpeg``. The client
keeps its own capture thread, so polling never slows the control loop.
"""

import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger


class CameraVideoRecorder:
    """Context manager that writes the frames of a rio-hw camera client to ``path`` (H.264 MP4).

    Args:
        client: rio-hw camera client whose ``get_state()`` returns ``color`` (RGB uint8) and a timestamp.
        path: Output MP4 file; parent directories are created.
        fps: Frame rate of the file; frames are polled at this rate and repeated frames are skipped.

    Next to the MP4 it writes ``<name>.timestamps.csv``: for every frame in the file its index, the camera's
    own timestamp and the wall-clock time it was written, so the video can be aligned with other streams.
    """

    def __init__(self, client: Any, path: str | Path, *, fps: float = 15.0) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found; install it to record videos")
        if not np.isfinite(fps) or fps <= 0.0:
            raise ValueError("fps must be finite and positive")
        self.client = client
        self.path = Path(path)
        self.fps = float(fps)
        self.frames = 0
        self.stamps: list[tuple[int, float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None

    def __enter__(self) -> "CameraVideoRecorder":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, name="video-record", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        if self.stamps:
            lines = ["frame,camera_timestamp,wall_time"] + [f"{i},{c:.6f},{w:.6f}" for i, c, w in self.stamps]
            self.timestamps_path.write_text("\n".join(lines) + "\n")
        logger.info("Video {}: {} frames at {:.0f} fps", self.path, self.frames, self.fps)

    @property
    def timestamps_path(self) -> Path:
        """The CSV with one row per frame of the video."""
        return self.path.with_suffix(".timestamps.csv")

    def _open(self, height: int, width: int) -> subprocess.Popen:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{self.fps:g}", "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            str(self.path),
        ]  # fmt: skip
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def _run(self) -> None:
        period = 1.0 / self.fps
        last_stamp = None
        next_t = time.monotonic()
        try:
            while not self._stop.is_set():
                state = self.client.get_state()
                image = state.get("color")
                stamp = state.get("camera_receive_timestamp", state.get("timestamp"))
                if image is not None and stamp != last_stamp:
                    image = np.ascontiguousarray(image, dtype=np.uint8)
                    if self._proc is None:
                        self._proc = self._open(image.shape[0], image.shape[1])
                    assert self._proc.stdin is not None
                    self._proc.stdin.write(image.tobytes())
                    self.stamps.append((self.frames, float(stamp) if stamp is not None else float("nan"), time.time()))
                    self.frames += 1
                    last_stamp = stamp
                next_t += period
                time.sleep(max(0.0, next_t - time.monotonic()))
        except Exception as exc:  # the recording must never take the rollout down
            logger.warning("Video recording stopped: {}", exc)
        finally:
            if self._proc is not None and self._proc.stdin is not None:
                self._proc.stdin.close()
                self._proc.wait(timeout=30)
