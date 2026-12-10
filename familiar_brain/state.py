from __future__ import annotations

import threading
import time


class BrainState:
    """Process-wide mutable state shared by HTTP handlers and the gate."""

    def __init__(self):
        self._lock = threading.Lock()
        self.muted = False
        self.asleep = False
        self.logging_enabled = True
        self._speak_now_armed = False
        self.session_started_at: float | None = None
        self.last_spoke_at: float | None = None
        self.last_turn_ms: float | None = None
        self.last_speaker: str | None = None
        self.last_speaker_confidence: float | None = None
        self.recent_segments: list[str] = []
        self.transcript: list[dict] = []
        # When the familiar was last named, aliased, or armed by Speak Now. The
        # follow-up window hangs off this rather than off last_spoke_at, because
        # anchoring it to speech let every reply re-arm it. See docs/deviations.md E6.
        self.last_named_at: float | None = None
        # The first reply after being named may push the window out once. After that
        # the deadline is fixed until somebody names the familiar again. None until the
        # extension is taken, then how far past last_named_at + window it moved the
        # deadline. Kept on state, not recomputed per turn, or the extension lasts one
        # turn. An offset rather than a clock time, so the deadline is always measured
        # from last_named_at and backdating that stamp still closes the window.
        self.window_extension_s: float | None = None
        # How many turns in a row the follow-up window has granted since the familiar
        # was last addressed outright. A cap on top of the fixed deadline, so a rapid
        # exchange inside one window still hands back to the classifier.
        self.follow_ups = 0
        # A gesture that must go out with the next response regardless of rate limits:
        # the mute and unmute cues. Set by handlers, consumed by the responses route.
        self._pending_cue: str | None = None
        # What the brain last told the robot about head tracking. Toggles go out only
        # on a change, so the app's MovementManager is never told the same thing twice.
        self.tracking = False
        # Enrolled people the last silent look saw, name to where their face sat in the
        # frame ("left", "front", "right"). Replaced by every look (faces.py).
        self.seen_faces: dict[str, str] = {}
        # Reply mode, see modes.py. "familiar" is the two-sentence table default.
        self.mode = "familiar"
        self.mode_set_at: float | None = None

    def arm_speak_now(self) -> None:
        with self._lock:
            self._speak_now_armed = True

    def disarm_speak_now(self) -> None:
        with self._lock:
            self._speak_now_armed = False

    def consume_speak_now(self) -> bool:
        with self._lock:
            armed, self._speak_now_armed = self._speak_now_armed, False
            return armed

    def set_cue(self, mood: str) -> None:
        with self._lock:
            self._pending_cue = mood

    def consume_cue(self) -> str | None:
        with self._lock:
            cue, self._pending_cue = self._pending_cue, None
            return cue

    def mark_spoke(self, at: float | None = None) -> None:
        self.last_spoke_at = time.time() if at is None else at

    def mark_named(self, at: float) -> None:
        """A fresh conversation: reopen the window, allow one extension, reset the cap."""
        self.last_named_at = at
        self.window_extension_s = None
        self.reset_follow_ups()

    def end_conversation(self) -> None:
        """A mute ends the conversation: close the follow-up window and disarm Speak Now.

        Left open, the window outlived the mute. Live on 2026-09-16: Rocky was named and
        answered, muted, unmuted, and the next table line, still inside the window, was
        answered uninvited. A Speak Now armed before the mute would fire the same way.
        """
        with self._lock:
            self._speak_now_armed = False
        self.last_named_at = None
        self.window_extension_s = None
        self.reset_follow_ups()

    def remember(self, segment: str, keep: int = 4) -> None:
        self.recent_segments = (self.recent_segments + [segment])[-keep:]

    def record_transcript(
        self,
        *,
        text: str,
        speaker: str | None,
        decision: str,
        spoke: bool,
        ts: float,
        keep: int = 50,
    ) -> None:
        entry = {
            "text": text,
            "speaker": speaker,
            "decision": decision,
            "spoke": spoke,
            "ts": ts,
        }
        with self._lock:
            self.transcript = (self.transcript + [entry])[-keep:]

    def clear_transcript(self) -> None:
        with self._lock:
            self.transcript = []

    def recent_transcript(self) -> list[dict]:
        with self._lock:
            return list(self.transcript)

    def reset_follow_ups(self) -> None:
        self.follow_ups = 0

    def count_follow_up(self) -> int:
        self.follow_ups += 1
        return self.follow_ups
