# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""Optional live status of a teleop session as a small JSON file, for an external status window.

Set ``RIO_TELEOP_STATUS=/path/status.json``; unset means nothing is written. The file is replaced
atomically a few times per second, so a reader never sees a half-written file.
"""

import json
import os
import time as _wall

STATUS_ENV = "RIO_TELEOP_STATUS"


class StatusFile:
    def __init__(self, path: str | None = None, period_s: float = 0.2) -> None:
        self.path = path if path is not None else os.environ.get(STATUS_ENV) or None
        self.period_s = period_s
        self._last = 0.0
        self.rec_started: float | None = None
        self.saved = 0

    def update(self, *, recording: bool, force: bool = False, lazy=None, **fields) -> None:
        """Write the status; ``lazy`` is a callable returning more fields, called only when writing."""
        now = _wall.time()
        if recording and self.rec_started is None:
            self.rec_started = now
        elif not recording and self.rec_started is not None:
            self.rec_started = None
            self.saved += 1
            force = True
        if self.path is None or (not force and now - self._last < self.period_s):
            return
        self._last = now
        data = {
            "time": now,
            "recording": recording,
            "rec_started": self.rec_started,
            "saved_this_session": self.saved,
            "pid": os.getpid(),
            **fields,
        }
        if lazy is not None:
            try:
                data.update(lazy())
            except Exception:
                pass
        tmp = f"{self.path}.tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(data, f)
            os.replace(tmp, self.path)
        except OSError:
            pass  # a status window must never break teleop
