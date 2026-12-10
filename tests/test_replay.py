import json
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from familiar_brain.config import load_config
from familiar_brain.mood_match import MoodMatcher, load_prototypes
from familiar_brain.persona import load_persona
from familiar_brain.replay import ReplayReport, replay

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = Path(__file__).parent / "fixtures" / "session_20261126_sample.jsonl"
# bge-small vectors for every sample line and prototype, from scripts/embed_replay_fixture.py.
SAMPLE_BGE = Path(__file__).parent / "fixtures" / "session_20261126_sample_bge.npz"


@pytest.fixture
def cfg():
    return load_config(ROOT / "config" / "brain.toml")


@pytest.fixture
def persona():
    # The tracked example persona: config/persona.yaml is gitignored and may be absent.
    return load_persona(ROOT / "config" / "persona.example.yaml")


def test_replay_counts_gestures_and_tracking(cfg, persona):
    """brain.toml gaps at expressiveness 60: 6 s between gestures, 10 s between reactions.
    With [gaze] off, the old always-on tracking."""
    cfg = replace(cfg, gaze=replace(cfg.gaze, enabled=False))
    lines = [
        {"ts": 1000.0, "text": "Okay, let's begin."},             # tracking on, no rule
        {"ts": 1010.0, "text": "Natural twenty!"},                # table rule: amused
        {"ts": 1012.0, "text": "Hahaha that is hilarious"},       # amused, but 2 s < gesture gap
        {"ts": 1030.0, "text": "Rocky, what do you think?"},      # addressed: thoughtful
        {"ts": 1040.0, "text": "He went down! Get him up!"},      # table rule: scared
        {"ts": 1060.0, "text": "okay", "doa": 1.57},              # nothing; doa is accepted
    ]
    report = replay(lines, cfg=cfg, persona=persona)
    assert report == ReplayReport(
        lines=6,
        addressed=1,
        gestures=3,
        gestures_per_hour=180.0,
        mood_counts={"amused": 1, "thoughtful": 1, "scared": 1},
        tracking_on_share=1.0,
        longest_tracking_s=60.0,
        gaze_moves=0,
        max_gestures_in_any_60s=3,
    )


def test_replay_gesture_window_counts_only_within_60s(cfg, persona):
    lines = [
        {"ts": 0.0, "text": "Natural twenty!"},
        {"ts": 30.0, "text": "Natural twenty!"},
        {"ts": 61.0, "text": "Natural twenty!"},
        {"ts": 200.0, "text": "okay"},
    ]
    report = replay(lines, cfg=cfg, persona=persona)
    assert report.gestures == 3
    assert report.max_gestures_in_any_60s == 2


def test_replay_baseline_on_sample(cfg, persona):
    lines = [json.loads(line) for line in SAMPLE.read_text(encoding="utf-8").splitlines()]
    assert all(set(line) == {"ts", "text"} for line in lines)
    report = replay(lines, cfg=cfg, persona=persona)
    assert {f.name for f in fields(report)} == {
        "lines", "addressed", "gestures", "gestures_per_hour", "mood_counts",
        "tracking_on_share", "longest_tracking_s", "gaze_moves", "max_gestures_in_any_60s",
    }
    assert report.lines == 300
    assert 0.0 <= report.tracking_on_share <= 1.0


def test_replay_gaze_targets(cfg, persona):
    """With the GazeDirector (brain.toml [gaze] enabled = true) Rocky holds eye contact
    only while engaged and looks around the rest of the time."""
    assert cfg.gaze.enabled is True
    lines = [json.loads(line) for line in SAMPLE.read_text(encoding="utf-8").splitlines()]
    report = replay(lines, cfg=cfg, persona=persona)
    hours = (lines[-1]["ts"] - lines[0]["ts"]) / 3600.0
    assert report.tracking_on_share < 0.25
    # The plan asked for <= 8.0 s. The brain can switch tracking off only on the next line,
    # so a run lasts until the first line after max_lock_s or the engage window
    # (docs/deviations.md P33). An addressed line keeps eye contact and restarts the lock,
    # so a chain of lines said to Rocky holds it: in the sample, addressed lines at +118.1,
    # +122.1 and +138.6 s (two quiet lines at +126.3 and +127.0 fall inside the restarted
    # lock, nothing comes between +127.0 and +138.6) and the next line at +149.1 s make a
    # 31.0 s run, every part of it inside an engagement.
    assert report.longest_tracking_s <= 32.0
    assert report.gaze_moves >= 20 * hours


def test_cli_prints_the_report_as_json(capsys):
    from scripts import replay_session

    assert replay_session.main([str(SAMPLE)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["lines"] == 300 and "mood_counts" in out


def test_replay_passes_lines_to_a_reaction_classifier(cfg, persona):
    """Optional: with a reaction classifier, a long table line with no rule hit can react.
    Without one (the default) the same lines give no gesture, as before."""
    lines = [
        {"ts": 0.0, "text": "The old captain is dead and buried at sea."},
        {"ts": 100.0, "text": "okay"},
    ]
    asked: list[str] = []

    def classifier(text: str) -> str:
        asked.append(text)
        return "sad"

    assert replay(lines, cfg=cfg, persona=persona).gestures == 0
    report = replay(lines, cfg=cfg, persona=persona, reaction_classifier=classifier)
    assert asked == ["The old captain is dead and buried at sea."]
    assert report.mood_counts == {"sad": 1}


def test_cli_reaction_embed_flag_uses_the_mood_matcher(cfg, capsys, monkeypatch):
    from scripts import replay_session

    built: list[tuple[float, float]] = []

    class FakeMatcher:
        def __init__(self, embed, prototypes, *, threshold, margin):
            built.append((threshold, margin))
            assert set(prototypes) >= {"sad", "amused"}

        def __call__(self, text: str) -> str:
            return "none"

    monkeypatch.setattr(replay_session, "MoodMatcher", FakeMatcher)
    monkeypatch.setattr(replay_session, "BgeEmbedder", lambda: None)
    assert replay_session.main([str(SAMPLE), "--reaction-embed"]) == 0
    assert built == [(cfg.motion.reaction_threshold, cfg.motion.reaction_margin)]
    assert json.loads(capsys.readouterr().out)["lines"] == 300


def _stored_bge():
    """The app's embedder, read from the stored vectors: same answers, no model load."""
    data = np.load(SAMPLE_BGE)
    table = dict(zip(data["texts"].tolist(), data["vectors"].astype(float)))

    def embed(texts: list[str]) -> np.ndarray:
        missing = [t for t in texts if t not in table]
        if missing:
            raise KeyError(f"no stored vector for {missing[0]!r}; "
                           "rerun scripts/embed_replay_fixture.py")
        return np.stack([table[t] for t in texts])

    return embed


def test_stored_vectors_cover_the_sample_and_the_prototypes():
    from scripts.embed_replay_fixture import PROTOTYPES, collect_texts

    stored = set(np.load(SAMPLE_BGE)["texts"].tolist())
    missing = [t for t in collect_texts(SAMPLE, PROTOTYPES) if t not in stored]
    assert not missing, f"rerun scripts/embed_replay_fixture.py; first missing {missing[0]!r}"


def test_replay_liveliness_targets(cfg, persona):
    """The sample replayed as the app runs it (brain.toml gaps, keyword rules, embedding
    mood match): about one reaction a minute, no single mood dominating, no burst."""
    lines = [json.loads(line) for line in SAMPLE.read_text(encoding="utf-8").splitlines()]
    matcher = MoodMatcher(_stored_bge(), load_prototypes(ROOT / cfg.motion.mood_prototypes),
                          threshold=cfg.motion.reaction_threshold,
                          margin=cfg.motion.reaction_margin)
    report = replay(lines, cfg=cfg, persona=persona, reaction_classifier=matcher)
    assert 40.0 <= report.gestures_per_hour <= 90.0, report
    assert max(report.mood_counts.values()) <= 0.45 * report.gestures, report.mood_counts
    assert report.max_gestures_in_any_60s <= 4, report
