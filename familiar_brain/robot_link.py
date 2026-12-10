"""Where the voice came from: the robot's mic array, read once per turn (plan of 2026-12-09,
Task 4).

The reachy_mini daemon answers GET /api/state/doa with {"angle": radians, "speech_detected":
bool}, 0 = left, pi/2 = front, pi = right. bearing() turns that into "left", "front" or
"right" for the GazeDirector, or None when nobody is speaking, on any error or timeout,
with no host, or when data/robot_caps.json (scripts/probe_robot.py) says the daemon has
no DoA route. A missing or unreadable caps file is unknown, so it still asks.

A turn never waits more than timeout_s for it. The GET runs on a short-lived daemon thread
that the request thread waits on, because requests' timeout covers each socket wait but
not name lookup (a ".local" name that does not resolve in WSL can block for seconds) nor
the total. After 3 failures in a row it stops asking for 60 s. Read-only: nothing is ever
sent to the robot but this GET.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from time import monotonic

import requests

log = logging.getLogger("familiar.robot_link")

CAPS_PATH = Path(__file__).resolve().parent.parent / "data" / "robot_caps.json"
DAEMON_PORT = 8000
LEFT_BELOW = 1.05  # radians; under this the voice is on Rocky's left
RIGHT_ABOVE = 2.09  # over this, on its right; between, in front
FAILURES_BEFORE_PAUSE = 3
PAUSE_S = 60.0


def bearing_from_angle(angle: float) -> str:
    if angle < LEFT_BELOW:
        return "left"
    if angle > RIGHT_ABOVE:
        return "right"
    return "front"


def _caps_say_no_doa() -> bool:
    """True only when the probe wrote has_doa: false. No file, bad JSON, or no key: unknown."""
    try:
        caps = json.loads(CAPS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(caps, dict) and caps.get("has_doa") is False


class RobotLink:
    def __init__(self, host: str | None, *, timeout_s: float = 0.15):
        self.host = host or None
        self.timeout_s = timeout_s
        self._session = requests.Session()
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._failures = 0
        self._paused_until = float("-inf")
        self._enabled = self.host is not None and not _caps_say_no_doa()
        if self.host is None:
            log.info("sound direction off: no robot host")
        elif not self._enabled:
            log.info("sound direction off: %s says the daemon has no DoA", CAPS_PATH)
        else:
            base = f"http://{self.host}" if ":" in self.host else f"http://{self.host}:{DAEMON_PORT}"
            self._url = f"{base}/api/state/doa"

    def bearing(self) -> str | None:
        if not self._enabled or monotonic() < self._paused_until:
            return None
        if not self._lock.acquire(blocking=False):  # another turn is already asking
            return None
        try:
            return self._ask()
        finally:
            self._lock.release()

    def _ask(self) -> str | None:
        if self._worker is not None and self._worker.is_alive():
            return self._fail("the last DoA read is still running")
        box: dict = {}
        self._worker = threading.Thread(target=self._get, args=(box,), daemon=True,
                                        name="robot-doa")
        self._worker.start()
        self._worker.join(self.timeout_s)
        if self._worker.is_alive():
            return self._fail(f"no answer within {self.timeout_s:.2f} s")
        if "error" in box:
            return self._fail(box["error"])
        self._failures = 0
        if not box["speech"]:
            return None
        return bearing_from_angle(box["angle"])

    def _get(self, box: dict) -> None:
        try:
            resp = self._session.get(self._url, timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
            box["angle"] = float(data["angle"])
            box["speech"] = bool(data["speech_detected"])
        except Exception as e:  # any failure is just "no bearing this turn"
            box["error"] = f"{type(e).__name__}: {e}"

    def _fail(self, why: str) -> None:
        self._failures += 1
        log.info("DoA read failed (%d in a row): %s", self._failures, why)
        if self._failures >= FAILURES_BEFORE_PAUSE:
            self._failures = 0
            self._paused_until = monotonic() + PAUSE_S
            log.warning("DoA failed %d times in a row; not asking again for %.0f s",
                        FAILURES_BEFORE_PAUSE, PAUSE_S)
        return None
