# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

import shutil
import subprocess
import time

import numpy as np
import pytest

from rio.data.video_record import CameraVideoRecorder

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


class _Camera:
    """Fake rio-hw camera client: a new frame every call, as at a camera rate above the poll rate."""

    def __init__(self) -> None:
        self.n = 0

    def get_state(self) -> dict:
        self.n += 1
        return {"color": np.full((48, 64, 3), self.n % 255, dtype=np.uint8), "camera_receive_timestamp": float(self.n)}


def test_recorder_writes_a_playable_mp4(tmp_path):
    path = tmp_path / "videos" / "run.mp4"
    with CameraVideoRecorder(_Camera(), path, fps=20.0) as rec:
        time.sleep(0.5)
    assert rec.frames >= 5
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_read_frames", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    width, height, frames = probe.stdout.strip().split(",")
    assert (int(width), int(height)) == (64, 48)
    assert int(frames) == rec.frames
    rows = rec.timestamps_path.read_text().splitlines()
    assert rows[0] == "frame,camera_timestamp,wall_time" and len(rows) == rec.frames + 1
    stamps = [float(r.split(",")[1]) for r in rows[1:]]
    assert stamps == sorted(stamps)


def test_recorder_skips_repeated_frames(tmp_path):
    class _Still:
        def get_state(self) -> dict:
            return {"color": np.zeros((48, 64, 3), dtype=np.uint8), "camera_receive_timestamp": 1.0}

    with CameraVideoRecorder(_Still(), tmp_path / "still.mp4", fps=50.0) as rec:
        time.sleep(0.2)
    assert rec.frames == 1
