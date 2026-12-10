"""The embedding mood match for table reactions (plan of 2026-12-09, Task 10).

The fast tests use a keyword embedder whose geometry is known exactly: each mood word is
one axis, and a line with no mood word lies on an axis of its own, orthogonal to every
prototype. The slow test runs the real bge-small model on the shipped prototypes.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from familiar_brain.motion import REACTION_MOODS
from familiar_brain.mood_match import MoodMatcher, load_prototypes

ROOT = Path(__file__).resolve().parents[1]
PROTOTYPES = ROOT / "config" / "mood_prototypes.yaml"

_AXES = {
    "died": 0, "dead": 0, "funeral": 0,
    "hilarious": 1, "joke": 1, "haha": 1,
    "crit": 2, "victory": 2, "slain": 2,
    "dragon": 3, "monster": 3, "trap": 3,
    "betrayed": 4, "traitor": 4, "twist": 4,
    "gold": 5, "loot": 5, "treasure": 5,
    "sigil": 6, "mystery": 6,
    "furious": 7, "bastard": 7,
}
_NOTHING = 8


def fake_embed(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), _NOTHING + 1))
    for i, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            if word in _AXES:
                out[i, _AXES[word]] += 1.0
        if not out[i].any():
            out[i, _NOTHING] = 1.0
    return out


FAKE_PROTOTYPES = {
    "sad": ["he died", "she is dead", "a funeral"],
    "amused": ["that is hilarious", "what a joke", "haha"],
    "cheer": ["a crit", "victory", "the beast is slain"],
    "scared": ["a dragon", "the monster", "a trap"],
    "alarmed": ["he betrayed us", "a traitor", "what a twist"],
    "joyful": ["gold", "loot", "treasure"],
    "curious": ["a strange sigil", "a mystery"],
    "angry": ["I am furious", "that bastard"],
}


@pytest.fixture
def matcher():
    return MoodMatcher(fake_embed, FAKE_PROTOTYPES)


def test_obvious_lines_map_to_moods(matcher):
    assert matcher("Oh no, the old captain died in the fire.") == "sad"
    assert matcher("Haha, that is honestly hilarious.") == "amused"
    assert matcher("Natural twenty, that is a crit!") == "cheer"
    assert matcher("A dragon lands on the deck in front of you.") == "scared"
    assert matcher("The butler was the traitor all along.") == "alarmed"
    assert matcher("You open the chest and it is full of gold.") == "joyful"


def test_small_talk_is_none(matcher):
    for line in ("pass the chips", "I got Taco Bell before this", "okay", "yeah"):
        assert matcher(line) == "none", line


def test_margin_blocks_ambiguous(matcher):
    # Equal pull toward sad and scared: both over the threshold (0.71), no margin.
    assert matcher("The dragon died.") == "none"
    # Two parts sad to one part scared: sad wins by well over the margin.
    assert matcher("The dragon died, he is dead.") == "sad"


def test_threshold_blocks_weak_matches(matcher):
    # Sad at 0.89 and scared at 0.45: sad wins at the default threshold, and nothing
    # does once the threshold is above 0.89.
    line = "The dragon died, he is dead."
    assert matcher(line) == "sad"
    assert MoodMatcher(fake_embed, FAKE_PROTOTYPES, threshold=0.9)(line) == "none"


def test_answers_are_reaction_moods(matcher):
    assert set(FAKE_PROTOTYPES) <= set(REACTION_MOODS)
    assert {"curious", "joyful", "angry"} <= set(REACTION_MOODS)
    assert matcher("a strange sigil on the door") == "curious"
    assert matcher("that bastard, I am furious") == "angry"


def test_unknown_mood_in_prototypes_fails_loudly():
    with pytest.raises(ValueError, match="hungry"):
        MoodMatcher(fake_embed, {**FAKE_PROTOTYPES, "hungry": ["pass the chips"]})


def test_none_prototypes_veto_a_mood():
    """Examples under "none" are table talk that plays nothing: a line closest to one
    answers none, and a mood must beat the closest "none" example by the margin too."""
    protos = {**FAKE_PROTOTYPES, "none": ["roll the dice for the trap"]}
    with_none = MoodMatcher(fake_embed, protos)
    # "trap" alone is scared without the none examples, and none with them.
    assert MoodMatcher(fake_embed, FAKE_PROTOTYPES)("roll the dice for the trap") == "scared"
    assert with_none("roll the dice for the trap") == "none"
    # A line far from every "none" example still gets its mood.
    assert with_none("Oh no, the old captain died in the fire.") == "sad"


def test_shipped_prototypes_cover_every_reaction_mood():
    prototypes = load_prototypes(PROTOTYPES)
    assert set(prototypes) == set(REACTION_MOODS) | {"none"}
    for mood, lines in prototypes.items():
        if mood != "none":
            assert 8 <= len(lines) <= 12, mood
        assert all(isinstance(line, str) and line.strip() for line in lines), mood


def test_shipped_prototypes_name_no_player():
    players_file = ROOT / "config" / "players.txt"
    if not players_file.exists():
        pytest.skip("config/players.txt is gitignored and absent here")
    players = [p.strip() for p in players_file.read_text(encoding="utf-8").splitlines()
               if p.strip() and not p.startswith("#")]
    text = PROTOTYPES.read_text(encoding="utf-8")
    for name in players:
        assert not re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE)


def test_config_defaults_keep_rules_and_brain_toml_turns_embed_on(tmp_path):
    from familiar_brain.config import Motion, load_config

    assert Motion().reaction == "rules"
    assert Motion().reaction_threshold == 0.62 and Motion().reaction_margin == 0.04
    assert Motion().mood_prototypes == "config/mood_prototypes.yaml"
    assert load_config(ROOT / "config" / "brain.toml").motion.reaction == "embed"


def test_an_unknown_reaction_kind_fails_loudly(tmp_path):
    from familiar_brain.config import load_config

    text = (ROOT / "config" / "brain.toml").read_text(encoding="utf-8")
    p = tmp_path / "brain.toml"
    p.write_text(text.replace('reaction = "embed"', 'reaction = "embedding"'), encoding="utf-8")
    with pytest.raises(ValueError, match="embedding"):
        load_config(p)


def test_app_wires_the_matcher_when_reaction_is_embed(tmp_path, monkeypatch):
    """[motion] reaction = "embed": a table line close to a prototype plays its gesture,
    with no call to the LLM."""
    import json

    from familiar_brain import indexing
    from familiar_brain.app import create_app
    from familiar_brain.retrieval import Store
    from tests.fakes.embedder import FakeEmbedder
    from tests.fakes.llm_server import FakeLLM

    fake = FakeLLM()
    monkeypatch.setattr(indexing, "open_store",
                        lambda cfg: Store(tmp_path / "k.db", embedder=FakeEmbedder()))
    persona = tmp_path / "persona.yaml"
    persona.write_text("name: Rocky\naliases: [rocky]\ngestures:\n  sad: play_emotion:sad\n"
                       "  scared: play_emotion:scared\n")
    protos = tmp_path / "protos.yaml"
    protos.write_text("sad:\n  - the old captain is dead and buried at sea\n"
                      "scared:\n  - a huge dragon lands on the deck in front of you\n")
    cfg = tmp_path / "brain.toml"
    cfg.write_text(f"""
[server]
host = "127.0.0.1"
port = 0
[upstream]
base_url = "{fake.base_url}"
generate_slot = 0
classify_slot = 1
classify_timeout_s = 1.0
[gate]
follow_up_window_s = 8
[paths]
persona = "{persona.as_posix()}"
sessions_dir = "{(tmp_path / 'sessions').as_posix()}"
[knowledge]
db_path = "{(tmp_path / 'k.db').as_posix()}"
notes_dir = "{(tmp_path / 'notes').as_posix()}"
chunks_per_corpus = 3
max_context_chars = 4800
retention_days = 7
[motion]
min_gesture_gap_s = 0
reaction_gap_s = 0
reaction = "embed"
mood_prototypes = "{protos.as_posix()}"
""")
    app = create_app(cfg)
    try:
        resp = app.test_client().post("/v1/responses", json={
            "model": "familiar", "stream": True, "tools": [],
            "input": [{"role": "user", "content": "The old captain is dead and buried at sea."}]})
        calls = []
        for raw in resp.get_data(as_text=True).splitlines():
            if raw.startswith("data: "):
                ev = json.loads(raw[6:])
                item = ev.get("item") or {}
                if ev["type"] == "response.output_item.done" and item.get("type") == "function_call":
                    calls.append((item["name"], json.loads(item["arguments"])))
        assert ("play_emotion", {"emotion": "sad"}) in calls
        assert [r for r in fake.requests if r["path"].endswith("/chat/completions")] == []
    finally:
        app.extensions["close"]()
        fake.close()


@pytest.mark.slow
@pytest.mark.timeout(180)
def test_real_model_maps_table_lines():
    from familiar_brain.config import load_config
    from familiar_brain.embeddings import BgeEmbedder

    cfg = load_config(ROOT / "config" / "brain.toml")
    bge = BgeEmbedder()
    real = MoodMatcher(lambda texts: np.asarray(bge.embed(texts)), load_prototypes(PROTOTYPES),
                       threshold=cfg.motion.reaction_threshold, margin=cfg.motion.reaction_margin)
    assert real("Hahaha, that is the funniest thing I have heard all night.") == "amused"
    assert real("A huge dragon lands on the deck in front of you and roars.") == "scared"
    assert real("The butler was the traitor all along, he betrayed you.") == "alarmed"
    assert real("You open the chest and it is full of gold and jewels.") == "joyful"
    for line in ("pass the chips", "I got Taco Bell before this", "okay", "yeah"):
        assert real(line) == "none", line
