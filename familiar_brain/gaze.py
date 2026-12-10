"""Where Rocky looks: a pure, clock-driven state machine (plan of 2026-12-09, Task 2).

The brain can only move the head on a turn, so the director is asked once per line and
answers with gaze commands for that turn. It holds eye contact (the daemon's face
tracker) only while Rocky is engaged, breaks it after max_lock_s with a brief look down,
glances toward a voice it can place, and otherwise looks around every idle_shift_s.
Asleep or muted it switches tracking off once and then keeps still.

No threads and no I/O: the clock and the random source are injected, so the replay
harness can drive it from a recorded session.
"""
from __future__ import annotations

import logging
import math
import random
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
    speaker_glance_s: float = 4.0  # a glance at a voice holds this long before idling on
    min_hold_s: float = 3.0  # minimum time between gaze moves
    idle_shift_s: float = 20.0  # idle look-around interval
    home: str = "front"


class GazeDirector:
    def __init__(self, cfg: GazeConfig, clock: Callable[[], float], rng: random.Random):
        self.cfg = cfg
        self.clock = clock
        self.rng = rng
        self._tracking = False
        self._asleep = False
        self._gaze: str | None = cfg.home  # where the head points; None while on a face
        self._engage_until = -math.inf
        self._lock_start = 0.0
        self._away_until: float | None = None
        self._last_move: float | None = None
        self._last_was_glance = False

    @property
    def tracking(self) -> bool:
        return self._tracking

    def on_line(self, *, addressed: bool, awake: bool, bearing: str | None = None,
                known_face: str | None = None) -> list[GazeCommand]:
        # known_face: where the camera last saw the face of whoever voice ID says is
        # talking (faces.py). On an addressed line it wins over the mic array's bearing.
        now = self.clock()
        if not awake:
            return self._sleep()
        self._asleep = False
        if addressed:
            bearing = known_face or bearing
            self._engage_until = now + self.cfg.engage_s
            if not self._tracking:
                return self._track_on(now, facing=bearing)
        if now < self._engage_until:
            return self._engaged(now)
        out: list[GazeCommand] = []
        self._away_until = None
        if self._tracking:
            self._tracking = False
            log.info("gaze: engagement over, tracking off")
            out.append(("track", False))
        return out + self._wander(now, bearing)

    def on_reply_start(self) -> list[GazeCommand]:
        """Rocky starts speaking: hold eye contact while it does."""
        if self._asleep:
            return []
        now = self.clock()
        self._engage_until = max(self._engage_until, now + self.cfg.engage_s)
        return [] if self._tracking else self._track_on(now)

    def _sleep(self) -> list[GazeCommand]:
        if self._asleep:
            return []
        self._asleep = True
        self._tracking = False
        self._engage_until = -math.inf
        self._away_until = None
        log.info("gaze: asleep, tracking off")
        return [("track", False)]

    def _track_on(self, now: float, facing: str | None = None) -> list[GazeCommand]:
        # The tracker turns the head to a face; facing is that face's bearing, if known.
        self._tracking = True
        self._gaze = facing
        self._lock_start = now
        self._away_until = None
        self._last_move = now
        self._last_was_glance = False
        log.info("gaze: tracking on")
        return [("track", True)]

    def _engaged(self, now: float) -> list[GazeCommand]:
        if self._tracking:
            if now - self._lock_start < self.cfg.max_lock_s:
                return []
            self._tracking = False
            self._away_until = now + self.cfg.look_away_s
            self._move(now, "down", glance=False)
            log.info("gaze: look-away after %.1f s of tracking", now - self._lock_start)
            return [("track", False), ("look", "down")]
        if self._away_until is not None and now < self._away_until:
            return []
        return self._track_on(now)

    def _wander(self, now: float, bearing: str | None) -> list[GazeCommand]:
        since = math.inf if self._last_move is None else now - self._last_move
        if since < self.cfg.min_hold_s:
            return []
        if bearing is not None:
            if bearing == self._gaze:
                return []
            self._move(now, bearing, glance=True)
            log.info("gaze: glance %s", bearing)
            return [("look", bearing)]
        if self._gaze in ("up", "down"):
            # A look-away the window outlived: come back up, do not idle on the floor.
            wait = self.cfg.look_away_s
        elif self._last_was_glance:
            wait = self.cfg.speaker_glance_s
        else:
            wait = self.cfg.idle_shift_s
        if since < wait:
            return []
        options = [d for d in IDLE_DIRECTIONS if d != self._gaze]
        weights = [2 if d == self.cfg.home else 1 for d in options]
        direction = self.rng.choices(options, weights)[0]
        self._move(now, direction, glance=False)
        log.info("gaze: idle look %s", direction)
        return [("look", direction)]

    def _move(self, now: float, direction: str, *, glance: bool) -> None:
        self._gaze = direction
        self._last_move = now
        self._last_was_glance = glance
