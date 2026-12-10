"""Replay a recorded session through the brain's turn logic, offline, and score it.

Every line of a session log goes through the real Gate, Attention (with the GazeDirector
when [gaze] is enabled) and Choreographer in
the order the /v1/responses route runs them (app.py `responses` and `_preface`), with a
fake clock that reads the line's own timestamp. Nothing is spoken and no robot is needed;
the report counts the tool-call items the turn logic emitted, so a change to gaze or
expression can be judged against the real night (plan of 2026-12-09, Task 1).

What it does not model: speaker ID (no roles in the log), the LLM classifiers (never
called here; the gate classifier and the reaction call are both off in config/brain.toml),
the embedding mood match unless a reaction classifier is passed in, mute and Deep Night, the
reply itself (so the follow-up window never takes its one extension from a reply), and
the revision rewind (each logged revision is a turn of its own).
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from typing import Iterable

from familiar_brain.attention import Attention
from familiar_brain.behavior import BehaviorSettings
from familiar_brain.config import Config
from familiar_brain.gate import Decision, Gate
from familiar_brain.gaze import GazeDirector
from familiar_brain.motion import Choreographer, MoodClassifier
from familiar_brain.persona import Persona
from familiar_brain.state import BrainState

GESTURE_WINDOW_S = 60.0
GAZE_SEED = 0  # the GazeDirector's idle picks, fixed so a replay is repeatable


@dataclass
class ReplayReport:
    lines: int
    addressed: int
    gestures: int
    gestures_per_hour: float
    mood_counts: dict[str, int]
    tracking_on_share: float
    longest_tracking_s: float
    gaze_moves: int
    max_gestures_in_any_60s: int


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _RecordingChoreographer(Choreographer):
    """The real Choreographer, noting the mood of every gesture it emits."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.moods: list[str] = []

    def gesture(self, mood: str) -> dict | None:
        item = super().gesture(mood)
        if item is not None:
            self.moods.append(mood)
        return item


def _max_in_window(times: list[float], window_s: float) -> int:
    best, start = 0, 0
    for end, t in enumerate(times):
        while t - times[start] >= window_s:
            start += 1
        best = max(best, end - start + 1)
    return best


def replay(lines: Iterable[dict], *, cfg: Config, persona: Persona,
           reaction_classifier: MoodClassifier | None = None) -> ReplayReport:
    """reaction_classifier, if given, is the Choreographer's (a mood_match.MoodMatcher, say)."""
    clock = _Clock()
    state = BrainState()
    gate = Gate(state=state, name=persona.name, aliases=persona.aliases,
                follow_up_window_s=cfg.gate.follow_up_window_s,
                max_follow_ups=cfg.gate.max_follow_ups, classifier=None, clock=clock)
    behavior = BehaviorSettings(None, defaults=asdict(cfg.behavior))
    choreo = _RecordingChoreographer(
        persona, min_gap_s=cfg.motion.min_gesture_gap_s, reaction_gap_s=cfg.motion.reaction_gap_s,
        clock=clock, reaction_classifier=reaction_classifier, behavior_provider=behavior.snapshot,
    )
    attention = Attention(state=state, director=GazeDirector(cfg.gaze, clock, random.Random(GAZE_SEED))
                          if cfg.gaze.enabled else None)

    n = addressed = gaze_moves = 0
    gesture_times: list[float] = []
    first_ts = last_ts = None
    tracking = False
    tracked_s = run_s = longest_s = 0.0
    for line in lines:
        now = float(line["ts"])
        text = str(line["text"])
        if last_ts is not None and tracking:
            tracked_s += now - last_ts
            run_s += now - last_ts
            longest_s = max(longest_s, run_s)
        first_ts = now if first_ts is None else first_ts
        last_ts = now
        clock.now = now
        n += 1

        state.remember(text)
        decision = gate.decide(state.recent_segments, speaker_role=None)
        addressed += decision is Decision.ADDRESSED

        # _preface, in its order: attention first, then the mood or the reaction. No cue
        # can be pending: nothing here mutes Rocky or puts it to sleep.
        for item in attention.items(addressed=decision is Decision.ADDRESSED):
            if item["name"] == "head_tracking":
                tracking = bool(json.loads(item["arguments"])["enabled"])
                run_s = run_s if tracking else 0.0
            elif item["name"] == "move_head":
                gaze_moves += 1
        gestures: list[dict] = []
        if text:
            if decision is Decision.ADDRESSED:
                gestures = choreo.for_addressed(text, now)
            else:
                gestures = choreo.for_table(text, now, ambient=decision is Decision.AMBIENT)
        gesture_times += [now] * len(gestures)

    span_s = (last_ts - first_ts) if n else 0.0
    mood_counts: dict[str, int] = {}
    for mood in choreo.moods:
        mood_counts[mood] = mood_counts.get(mood, 0) + 1
    return ReplayReport(
        lines=n,
        addressed=addressed,
        gestures=len(gesture_times),
        gestures_per_hour=len(gesture_times) * 3600.0 / span_s if span_s > 0 else 0.0,
        mood_counts=mood_counts,
        tracking_on_share=tracked_s / span_s if span_s > 0 else 0.0,
        longest_tracking_s=longest_s,
        gaze_moves=gaze_moves,
        max_gestures_in_any_60s=_max_in_window(gesture_times, GESTURE_WINDOW_S),
    )
