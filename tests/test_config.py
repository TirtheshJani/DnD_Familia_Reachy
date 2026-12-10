from pathlib import Path

import pytest

from familiar_brain.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]

MINIMAL = """
[server]
host = "127.0.0.1"
port = 0
[upstream]
base_url = "http://127.0.0.1:1/v1"
generate_slot = 0
classify_slot = 1
classify_timeout_s = 0.6
[gate]
follow_up_window_s = 8
[paths]
persona = "p.yaml"
sessions_dir = "s"
[knowledge]
db_path = "k.db"
notes_dir = "n"
chunks_per_corpus = 3
max_context_chars = 4800
retention_days = 7
"""


def test_load_config_reads_all_fields(tmp_path: Path):
    p = tmp_path / "brain.toml"
    p.write_text("""
[server]
host = "0.0.0.0"
port = 8090
[upstream]
base_url = "http://127.0.0.1:8080/v1"
generate_slot = 0
classify_slot = 1
classify_timeout_s = 0.6
[gate]
follow_up_window_s = 8
[paths]
persona = "config/persona.yaml"
sessions_dir = "data/sessions"
[knowledge]
db_path = "data/familiar.db"
notes_dir = "data/notes"
chunks_per_corpus = 3
max_context_chars = 4800
retention_days = 7
""")
    c = load_config(p)
    assert c.server.port == 8090
    assert c.upstream.base_url.endswith("/v1")
    assert c.upstream.classify_timeout_s == 0.6
    assert c.gate.follow_up_window_s == 8
    assert c.paths.sessions_dir == "data/sessions"
    assert c.paths.lexicon == "config/lexicon.tsv"  # defaulted, absent from this TOML
    assert c.paths.players == "config/players.txt"  # defaulted too
    assert c.knowledge.db_path == "data/familiar.db"
    assert c.knowledge.chunks_per_corpus == 3
    assert c.knowledge.retention_days == 7


def test_motion_section_is_optional_with_defaults(tmp_path):
    p = tmp_path / "brain.toml"
    p.write_text(MINIMAL)
    cfg = load_config(p)
    assert cfg.motion.min_gesture_gap_s == 6.0 and cfg.motion.reaction_gap_s == 10.0
    assert cfg.motion.mode_timeout_s == 300.0


def test_motion_section_loads_when_present(tmp_path):
    p = tmp_path / "brain.toml"
    p.write_text(MINIMAL + '\n[motion]\nreaction_gap_s = 30\n')
    assert load_config(p).motion.reaction_gap_s == 30.0


def test_a_brain_toml_with_the_retired_glance_keys_still_loads(tmp_path):
    """The DoA glances went when tracking became always on. A local brain.toml written
    before that still has [robot] and the two motion keys, and must not stop the brain."""
    p = tmp_path / "brain.toml"
    p.write_text(MINIMAL + '\n[robot]\ndaemon_url = "http://10.0.0.100:8000"\ndoa_timeout_s = 0.15\n'
                 '[motion]\nglance_gap_s = 20\ntracking_linger_s = 4\nreaction_gap_s = 30\n')
    cfg = load_config(p)
    assert cfg.motion.reaction_gap_s == 30.0
    assert not hasattr(cfg, "robot") and not hasattr(cfg.motion, "glance_gap_s")


def test_a_misspelt_motion_key_still_fails_loudly(tmp_path):
    p = tmp_path / "brain.toml"
    p.write_text(MINIMAL + '\n[motion]\nreaction_gap = 30\n')
    with pytest.raises(TypeError):
        load_config(p)


def test_gaze_section_loads_and_defaults_off_when_absent(tmp_path):
    """No [gaze] section is a brain.toml from before the GazeDirector: the old always-on
    tracking. The shipped config/brain.toml switches it on with the plan's defaults."""
    p = tmp_path / "brain.toml"
    p.write_text(MINIMAL)
    assert load_config(p).gaze.enabled is False
    p.write_text(MINIMAL + '\n[gaze]\nenabled = true\nmax_lock_s = 5\n')
    g = load_config(p).gaze
    assert g.enabled is True and g.max_lock_s == 5.0 and g.engage_s == 8.0
    shipped = load_config(Path(__file__).resolve().parents[1] / "config" / "brain.toml").gaze
    assert shipped.enabled is True
    assert (shipped.engage_s, shipped.max_lock_s, shipped.look_away_s, shipped.speaker_glance_s,
            shipped.min_hold_s, shipped.idle_shift_s, shipped.home) == (8.0, 6.0, 2.0, 4.0, 3.0, 20.0, "front")


def test_barge_in_section_is_optional_with_defaults(tmp_path):
    p = tmp_path / "brain.toml"
    p.write_text(MINIMAL)
    cfg = load_config(p)
    assert cfg.barge_in.after_s == 1.0 and cfg.barge_in.min_ms == 700


def test_barge_in_section_loads_when_present(tmp_path):
    p = tmp_path / "brain.toml"
    p.write_text(MINIMAL + '\n[barge_in]\nafter_s = 1.5\nmin_ms = 900\n')
    cfg = load_config(p)
    assert cfg.barge_in.after_s == 1.5 and cfg.barge_in.min_ms == 900


def test_summary_slot_defaults_to_2_and_can_be_overridden(tmp_path):
    """A brain.toml written before the summariser had its own llama slot still loads."""
    p = tmp_path / "brain.toml"
    p.write_text(MINIMAL)
    assert load_config(p).upstream.summary_slot == 2
    p.write_text(MINIMAL.replace("classify_slot = 1\n", "classify_slot = 1\nsummary_slot = 4\n"))
    assert load_config(p).upstream.summary_slot == 4


def test_shipped_slots_are_distinct_and_all_exist_in_llama_server():
    """Live replies, the classifier and the summariser each pin their own slot, and
    start_all.sh starts llama-server with enough slots (-np) for all three. Each slot gets
    -c / -np tokens; a summary merge is up to about 10.3k (summariser.MERGE_MAX_TOKENS),
    so 32768 / 3 = 10922 left too little room and the context is 36864, 12288 a slot."""
    import re
    up = load_config(REPO_ROOT / "config" / "brain.toml").upstream
    slots = (up.generate_slot, up.classify_slot, up.summary_slot)
    assert slots == (0, 1, 2)
    script = (REPO_ROOT / "scripts" / "start_all.sh").read_text(encoding="utf-8")
    m = re.search(r"-np (\d+) -c (\d+)", script)
    np_, ctx = int(m.group(1)), int(m.group(2))
    assert np_ == 3 and max(slots) < np_
    assert ctx // np_ >= 12288

def test_llama_readiness_wait_defaults_and_ships_in_brain_toml(tmp_path):
    """How long the brain waits for llama-server to load before its startup warmup and
    learning catch-up give up, and how often it asks /health meanwhile."""
    p = tmp_path / "brain.toml"
    p.write_text(MINIMAL)
    cfg = load_config(p)
    assert cfg.upstream.ready_timeout_s == 300.0 and cfg.upstream.ready_poll_s == 2.0
    shipped = load_config(Path(__file__).resolve().parents[1] / "config" / "brain.toml").upstream
    assert (shipped.ready_timeout_s, shipped.ready_poll_s) == (300.0, 2.0)
