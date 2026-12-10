"""Where the voice came from: the robot's mic array, polled in the background (plan of
2026-12-09, Task 4; whole-branch review, finding 8).

The reachy_mini daemon answers GET /api/state/doa with {"angle": radians, "speech_detected":
bool}, 0 = left, pi/2 = front, pi = right. speech_detected is the mic array's live flag: by
the time a line reaches the brain (after the VAD's trailing silence, Smart Turn and the
final STT) its speaker has been quiet for half a second or more. So a daemon thread asks
every poll_s and keeps the last angle heard with speech, and bearing() answers at once from
that: "left", "front" or "right" for the GazeDirector, or None when nothing was heard with
speech in the last max_age_s, with no host, or when data/robot_caps.json
(scripts/probe_robot.py) says the daemon has no DoA route. A missing or unreadable caps file
is unknown, so it still asks.

A turn never waits on the robot. Each GET has timeout_s (a name lookup that hangs, which
that timeout does not cover, stalls only the poller); after 3 failures in a row the poller
stops asking for 60 s. Read-only: nothing is ever sent to the robot but this GET.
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
    def __init__(self, host: str | None, *, timeout_s: float = 0.15, poll_s: float = 0.2,
                 max_age_s: float = 3.0):
        self.host = host or None
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.max_age_s = max_age_s
        self._session = requests.Session()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._heard: tuple[float, float] | None = None  # (angle, monotonic time) with speech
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

    def start(self) -> None:
        """Start the poller; nothing to start with no host or no DoA route."""
        if not self._enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="robot-doa")
        self._thread.start()
        log.info("sound direction: polling %s every %.2f s", self._url, self.poll_s)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(self.timeout_s + 1.0)
        self._session.close()

    def bearing(self) -> str | None:
        heard = self._heard
        if heard is None or monotonic() - heard[1] > self.max_age_s:
            return None
        return bearing_from_angle(heard[0])

    def _run(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.poll_s)

    def _poll_once(self) -> None:
        if monotonic() < self._paused_until:
            return
        try:
            resp = self._session.get(self._url, timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
            angle, speech = float(data["angle"]), bool(data["speech_detected"])
        except Exception as e:  # any failure is just "no reading this time"
            self._fail(f"{type(e).__name__}: {e}")
            return
        self._failures = 0
        log.debug("DoA angle=%.3f speech=%s", angle, speech)
        if speech:
            self._heard = (angle, monotonic())

    def _fail(self, why: str) -> None:
        self._failures += 1
        log.debug("DoA read failed (%d in a row): %s", self._failures, why)
        if self._failures >= FAILURES_BEFORE_PAUSE:
            self._failures = 0
            self._paused_until = monotonic() + PAUSE_S
            log.info("DoA failed %d times in a row (%s); not asking again for %.0f s",
                     FAILURES_BEFORE_PAUSE, why, PAUSE_S)
