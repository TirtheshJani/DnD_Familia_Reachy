"""Where Rocky looks: a pure, clock-driven state machine (plan of 2026-12-09, Task 2).

The brain can only move the head on a turn, so the director is asked once per line and
answers with gaze commands for that turn. It holds eye contact (the daemon's face
tracker) only while Rocky is engaged, breaks it after max_lock_s with a brief look down,
glances toward a voice it can place, and otherwise looks around every idle_shift_s.
Asleep or muted it switches tracking off once and then keeps still.

A look is transient: the conversation app's idle breathing brings the head back to
neutral a moment after a move_head, so look_hold_s after a look (and whenever the
tracker lets go) the director takes the head to be at home again.

No threads of its own and no I/O: the clock and the random source are injected, so the
replay harness can drive it from a recorded session. A mutex guards the state, since the
app asks from each request's thread (on_line) and from a streaming reply (on_reply_start).
"""
from __future__ import annotations

import logging
import math
import random
import threading
from dataclasses import dataclass
from typing import Callable, Literal

log = logging.getLogger("familiar.gaze")

GazeCommand = tuple[Literal["track", "look"], bool | str]

IDLE_DIRECTIONS: tuple[str, ...] = ("left", "front", "right")


@dataclass(frozen=True)
class GazeConfig:
    engage_s: float = 8.0  # how long to hold eye contact after being addressed
    max_lock_s: float = 6.0  # longest unbroken tracking before a look-away
    look_away_s: float = 2.0
    speaker_glance_s: float = 4.0  # a line with no bearing this soon after a placed voice holds
    min_hold_s: float = 3.0  # minimum time between gaze moves
    idle_shift_s: float = 20.0  # idle look-around interval
    home: str = "front"
    look_hold_s: float = 3.0  # a look holds this long before the head is back at home


# The director's mutable state, as snapshot() copies it.
_STATE_FIELDS = ("_tracking", "_asleep", "_gaze", "_engage_until", "_lock_start",
                 "_away_until", "_last_move", "_last_bearing_at")


class GazeDirector:
    def __init__(self, cfg: GazeConfig, clock: Callable[[], float], rng: random.Random):
        self.cfg = cfg
        self.clock = clock
        self.rng = rng
        self._mutex = threading.Lock()
        self._tracking = False
        self._asleep = False
        self._gaze: str | None = None  # the last look; None for home or a face
        self._engage_until = -math.inf
        self._lock_start = 0.0
        self._away_until: float | None = None
        self._last_move: float | None = None
        self._last_bearing_at: float | None = None  # the last line that placed a voice

    @property
    def tracking(self) -> bool:
        return self._tracking

    def snapshot(self) -> tuple:
        """Everything a turn can change, the random source included, for restore()."""
        with self._mutex:
            return tuple(getattr(self, f) for f in _STATE_FIELDS), self.rng.getstate()

    def restore(self, snap: tuple) -> None:
        """Put the director back as snapshot() found it (a superseded turn's revision)."""
        values, rng_state = snap
        with self._mutex:
            for field, value in zip(_STATE_FIELDS, values):
                setattr(self, field, value)
            self.rng.setstate(rng_state)

    def on_line(self, *, addressed: bool, awake: bool, bearing: str | None = None,
                known_face: str | None = None) -> list[GazeCommand]:
        # known_face: where the camera last saw the face of whoever voice ID says is
        # talking (faces.py). On an addressed line it wins over the mic array's bearing.
        with self._mutex:
            now = self.clock()
            if not awake:
                return self._sleep()
            self._asleep = False
            if bearing is not None:
                self._last_bearing_at = now
            if addressed:
                self._engage_until = now + self.cfg.engage_s
                if self._tracking:
                    # Being spoken to keeps eye contact: never a look-away here.
                    self._lock_start = now
                    return []
                return self._face(now, known_face or bearing) + self._track_on(now)
            if now < self._engage_until:
                return self._engaged(now)
            out: list[GazeCommand] = []
            self._away_until = None
            if self._tracking:
                self._tracking = False
                log.info("gaze: engagement over, tracking off")
                out.append(("track", False))
            return out + self._wander(now, bearing)

    def on_reply_start(self) -> None:
        """Rocky starts speaking: the lock and the engage window start again from here, so
        eye contact holds through the reply. Nothing to send: the turn's tool calls are
        already out."""
        with self._mutex:
            if self._asleep:
                return
            now = self.clock()
            self._engage_until = max(self._engage_until, now + self.cfg.engage_s)
            if self._tracking:
                self._lock_start = now

    def _effective(self, now: float) -> str:
        """Where the head points while not tracking: the last look for look_hold_s, then
        home."""
        if self._gaze is None or self._last_move is None or now - self._last_move >= self.cfg.look_hold_s:
            return self.cfg.home
        return self._gaze

    def _face(self, now: float, bearing: str | None) -> list[GazeCommand]:
        # The tracker locks onto the face nearest where the head points, so turn toward
        # the speaker first. Being addressed wins over min_hold_s.
        if bearing is None or bearing == self._effective(now):
            return []
        log.info("gaze: turn to the speaker %s", bearing)
        return [("look", bearing)]

    def _sleep(self) -> list[GazeCommand]:
        if self._asleep:
            return []
        self._asleep = True
        self._tracking = False
        self._engage_until = -math.inf
        self._away_until = None
        log.info("gaze: asleep, tracking off")
        return [("track", False)]

    def _track_on(self, now: float) -> list[GazeCommand]:
        # The tracker owns the head; once it lets go the head is back at home.
        self._tracking = True
        self._gaze = None
        self._lock_start = now
        self._away_until = None
        self._last_move = now
        log.info("gaze: tracking on")
        return [("track", True)]

    def _engaged(self, now: float) -> list[GazeCommand]:
        if self._tracking:
            if now - self._lock_start < self.cfg.max_lock_s:
                return []
            self._tracking = False
            self._away_until = now + self.cfg.look_away_s
            self._move(now, "down")
            log.info("gaze: look-away after %.1f s of tracking", now - self._lock_start)
            return [("track", False), ("look", "down")]
        if self._away_until is not None and now < self._away_until:
            return []
        return self._track_on(now)

    def _wander(self, now: float, bearing: str | None) -> list[GazeCommand]:
        since = math.inf if self._last_move is None else now - self._last_move
        if since < self.cfg.min_hold_s:
            return []
        facing = self._effective(now)
        if bearing is not None:
            if bearing == facing:
                return []
            self._move(now, bearing)
            log.info("gaze: glance %s", bearing)
            return [("look", bearing)]
        if self._last_bearing_at is not None and now - self._last_bearing_at < self.cfg.speaker_glance_s:
            # A voice was placed a moment ago and may still be talking: do not look away.
            return []
        if self._gaze in ("up", "down"):
            # A look-away the window outlived: come back up, do not idle on the floor.
            wait = self.cfg.look_away_s
        else:
            wait = self.cfg.idle_shift_s
        if since < wait:
            return []
        # Never where the head already points: from home that leaves the two sides, and
        # home is picked only to come back from a side the head is still on.
        options = [d for d in IDLE_DIRECTIONS if d != facing]
        weights = [2 if d == self.cfg.home else 1 for d in options]
        direction = self.rng.choices(options, weights)[0]
        self._move(now, direction)
        log.info("gaze: idle look %s", direction)
        return [("look", direction)]

    def _move(self, now: float, direction: str) -> None:
        self._gaze = direction
        self._last_move = now
