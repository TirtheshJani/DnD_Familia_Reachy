"""A reaction to a table line from sentence embeddings, with no LLM call.

The LLM reaction call timed out under GPU contention and is off (`llm_reaction = false`),
which left only the keyword rules in motion.py. This matches a line against a few short
example lines per mood (config/mood_prototypes.yaml) with the bge-small embedder the
knowledge store already has loaded, about 20 ms a line. A mood wins only when its closest
example is over the threshold and clearly closer than any other mood's, so table talk
that is near nothing, or near two moods at once, answers "none" (plan of 2026-12-09,
Task 10).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from familiar_brain.motion import REACTION_MOODS

log = logging.getLogger("familiar.mood_match")


def load_prototypes(path: Path | str) -> dict[str, list[str]]:
    """The example lines per mood, from a YAML mapping of mood to a list of lines."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {str(mood): [str(line) for line in lines] for mood, lines in raw.items()}


def _unit(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return vecs / np.where(norms == 0.0, 1.0, norms)


class MoodMatcher:
    """Callable as a Choreographer reaction classifier: line in, mood or "none" out.

    Prototypes may include a "none" entry: table talk that should play nothing (dice
    sums, turn order, ordering drinks). It competes like a mood, so a line closest to it
    answers none, and a mood must beat it by the margin as it must beat any other mood.
    """

    def __init__(self, embed: Callable[[list[str]], np.ndarray],
                 prototypes: dict[str, list[str]], *, threshold: float = 0.62,
                 margin: float = 0.04):
        unknown = sorted(set(prototypes) - set(REACTION_MOODS) - {"none"})
        if unknown:
            raise ValueError(f"mood prototypes for unknown moods {unknown}; "
                             f"expected some of {REACTION_MOODS}")
        self.embed = embed
        self.threshold = threshold
        self.margin = margin
        self.moods = [mood for mood, lines in prototypes.items() if lines]
        texts = [line for mood in self.moods for line in prototypes[mood]]
        self._owner = np.array([i for i, mood in enumerate(self.moods)
                                for _ in prototypes[mood]])
        self._vecs = _unit(np.asarray(embed(texts), dtype=float))

    def __call__(self, text: str) -> str:
        line = _unit(np.asarray(self.embed([text]), dtype=float)[0])
        sims = self._vecs @ line
        best = np.full(len(self.moods), -np.inf)
        np.maximum.at(best, self._owner, sims)
        order = np.argsort(best)[::-1]
        top = float(best[order[0]])
        runner_up = float(best[order[1]]) if len(order) > 1 else -np.inf
        mood = self.moods[order[0]]
        if top > self.threshold and top - runner_up >= self.margin:
            log.info("mood match %s (%.3f, next %.3f)", mood, top, runner_up)
            return mood
        log.info("mood match none (best %s %.3f, next %.3f)", mood, top, runner_up)
        return "none"
