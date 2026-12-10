from __future__ import annotations

import json
import logging
import time

log = logging.getLogger("familiar.timing")


class TurnTimer:
    def __init__(self):
        self._t0 = time.perf_counter()
        self._last = self._t0
        self._marks: dict[str, float] = {}

    def mark(self, name: str) -> None:
        now = time.perf_counter()
        self._marks[f"{name}_ms"] = round((now - self._last) * 1000, 1)
        self._last = now

    def mark_once(self, name: str) -> None:
        """Record `name` the first time only, in ms since the turn started.

        Unlike mark() it does not restart the running mark, so the marks around it keep
        their meaning. first_token_ms reads as "brain request -> first token".
        """
        key = f"{name}_ms"
        if key not in self._marks:
            self._marks[key] = round((time.perf_counter() - self._t0) * 1000, 1)

    def finish(self, *, decision: str, spoke: bool) -> dict:
        rec = dict(self._marks)
        rec["total_ms"] = round((time.perf_counter() - self._t0) * 1000, 1)
        rec["decision"] = decision
        rec["spoke"] = spoke
        log.info(json.dumps(rec))
        return rec
