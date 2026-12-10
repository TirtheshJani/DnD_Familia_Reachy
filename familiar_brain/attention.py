"""Where Rocky looks, decided once per turn (plan of 2026-12-09, Task 3).

The brain can move the head only through the tool calls on a turn, so Attention is asked
once per line and answers with that turn's head_tracking and move_head items. Changes
go out on the next turn that carries a preface, never on a timer.

With [gaze] enabled it delegates to the GazeDirector (gaze.py): the daemon's face tracker
holds eye contact only while Rocky is engaged, a look-away breaks a long lock, and the
rest of the time Rocky looks around. move_head is invisible while the tracker owns the
head at weight 1, so a look always goes out after head_tracking(false) when tracking is
on. Muted or in Deep Night, tracking goes off once and the head keeps still.

With [gaze] disabled the old policy stays exactly (deviation P14): tracking on whenever
Rocky is awake, from the first line the brain hears, whoever it was said to, and no
move_head.

Toggles go out only on a change: the app's MovementManager keeps its own flag and a
repeated head_tracking(true) would reset its speaking handoff. state.tracking is what
the robot was last told; a greeting (a new app session) and a revision rewind set it
behind the director's back, so after each turn it is brought back to what the director
wants. None means unknown (after a wake, when the native robot client switches its tracker
on by itself): the next turn sends whichever toggle is wanted.
"""
from __future__ import annotations

import logging

from familiar_brain.gaze import GazeDirector
from familiar_brain.motion import tracking_item
from familiar_brain.responses_api import call_item
from familiar_brain.state import BrainState

log = logging.getLogger("familiar.attention")


class Attention:
    def __init__(self, *, state: BrainState, director: GazeDirector | None = None):
        self.state = state
        self.director = director

    @property
    def wants_tracking(self) -> bool:
        return not (self.state.muted or self.state.asleep)

    def items(self, *, addressed: bool, bearing: str | None = None,
              known_face: str | None = None) -> list[dict]:
        if self.director is None:
            return self._set_tracking(self.wants_tracking)
        out: list[dict] = []
        for kind, arg in self.director.on_line(addressed=addressed, awake=self.wants_tracking,
                                               bearing=bearing, known_face=known_face):
            if kind == "track":
                out += self._set_tracking(bool(arg))
            else:
                out += self._set_tracking(False)
                out.append(call_item("move_head", {"direction": arg}))
        return out + self._set_tracking(self.director.tracking)

    def _set_tracking(self, want: bool) -> list[dict]:
        if want == self.state.tracking:
            return []
        self.state.tracking = want
        log.info("head tracking %s", "on" if want else "off")
        return [tracking_item(want)]
