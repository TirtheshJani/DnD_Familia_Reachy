"""The brain starts before llama-server has loaded its model (start_all.sh launches them
side by side), so the first LLM warmup and the learner's catch-up meet HTTP 503. Once
llama answers /health the brain warms the live slot once and catches the learner up,
in a background thread, while the Companion UI is already serving.

The learner runs synchronously here (learning._spawn) and the live indexer's worker is
never started (live_index._spawn)."""
import json
import sys
import threading
from pathlib import Path

import pytest
import requests

from familiar_brain import app as app_mod
from familiar_brain import indexing, learning, live_index, readiness
from familiar_brain.app import create_app
from familiar_brain.retrieval import Store
from tests.fakes.embedder import FakeEmbedder
from tests.fakes.llm_server import FakeLLM

SUMMARY = "## Scenes\n- The cistern\n## NPCs met\n- The barkeep\n"


class FakeClock:
    """A clock that only moves when the code under test sleeps."""

    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.now += s


@pytest.fixture
def make(tmp_path: Path, monkeypatch):
    fake = FakeLLM()
    store = Store(tmp_path / "k.db", embedder=FakeEmbedder())
    monkeypatch.setattr(indexing, "open_store", lambda cfg: store)
    monkeypatch.setattr(learning, "_spawn", lambda fn: fn())
    monkeypatch.setattr(live_index, "_spawn", lambda fn: None)
    (tmp_path / "persona.yaml").write_text("name: Understudy\naliases: []\ntts_speaker: A\nmanner: dry\n")
    (tmp_path / "notes").mkdir()
    (tmp_path / "sessions").mkdir()
    (tmp_path / "brain.toml").write_text(f"""
[server]
host = "127.0.0.1"
port = 0
[upstream]
base_url = "{fake.base_url}"
generate_slot = 0
classify_slot = 1
classify_timeout_s = 1.0
ready_timeout_s = 10
ready_poll_s = 0.01
[gate]
follow_up_window_s = 8
[paths]
persona = "{(tmp_path / 'persona.yaml').as_posix()}"
sessions_dir = "{(tmp_path / 'sessions').as_posix()}"
players = "{(tmp_path / 'players.txt').as_posix()}"
[knowledge]
db_path = "{(tmp_path / 'k.db').as_posix()}"
notes_dir = "{(tmp_path / 'notes').as_posix()}"
chunks_per_corpus = 3
max_context_chars = 4800
retention_days = 7
""")
    apps = []

    def _make():
        app = create_app(tmp_path / "brain.toml")
        app.config["TESTING"] = True
        apps.append(app)
        return app

    yield _make, fake, tmp_path
    for app in apps:
        app.extensions["close"]()
    fake.close()


def _orphan(tmp: Path, sid: str) -> Path:
    p = tmp / "sessions" / f"{sid}.jsonl"
    p.write_text(json.dumps({"ts": 1, "text": "The barkeep hides a key.", "decision": "IGNORE",
                             "spoke": False}) + "\n", encoding="utf-8")
    return p


def _streamed_responses(fake: FakeLLM) -> list[dict]:
    return [r for r in fake.requests if r["path"].endswith("/responses") and r["body"].get("stream")]


# --- readiness helpers ---------------------------------------------------------------

def test_health_url_is_the_server_root_not_the_v1_api():
    assert readiness.health_url("http://127.0.0.1:8080/v1") == "http://127.0.0.1:8080/health"
    assert readiness.health_url("http://127.0.0.1:8080/v1/") == "http://127.0.0.1:8080/health"
    assert readiness.health_url("http://host:8080") == "http://host:8080/health"


def test_not_ready_means_a_503_or_no_connection_and_nothing_else():
    def http_error(code: int) -> requests.HTTPError:
        r = requests.Response()
        r.status_code = code
        return requests.HTTPError(response=r)

    assert readiness.not_ready(http_error(503))
    assert readiness.not_ready(requests.ConnectionError("refused"))
    assert not readiness.not_ready(http_error(500))
    assert not readiness.not_ready(requests.ReadTimeout("slow"))
    assert not readiness.not_ready(ValueError("cut off"))


def test_llama_healthy_follows_the_health_route():
    fake = FakeLLM()
    try:
        url = readiness.health_url(fake.base_url)
        fake.loading = True
        assert readiness.llama_healthy(url) is False
        fake.loading = False
        assert readiness.llama_healthy(url) is True
    finally:
        fake.close()
    assert readiness.llama_healthy(url) is False  # nothing listening


def test_wait_until_polls_until_the_check_passes():
    clock = FakeClock()
    answers = iter([False, False, True])
    assert readiness.wait_until(lambda: next(answers), timeout_s=10, poll_s=2,
                                clock=clock, sleep=clock.sleep) is True
    assert clock.sleeps == [2, 2]


def test_wait_until_gives_up_after_the_timeout():
    clock = FakeClock()
    assert readiness.wait_until(lambda: False, timeout_s=5, poll_s=2,
                                clock=clock, sleep=clock.sleep) is False
    assert clock.now >= 5


# --- the brain -----------------------------------------------------------------------

def test_warmup_says_when_llama_is_still_loading(make):
    build, fake, _ = make
    fake.loading = True
    res = build().extensions["warmup"](warm_llm=True)
    assert res["llm"] is False and res["llm_not_ready"] is True


def test_once_llama_is_ready_the_brain_warms_up_and_catches_the_learner_up(make):
    build, fake, tmp = make
    raw = _orphan(tmp, "20261126-190000-aaaaaa")
    fake.loading = True
    app = build()  # the startup catch-up meets the 503 and learns nothing
    assert not raw.with_suffix(".summary.md").exists()
    fake.loading = False
    fake.chat_replies.append(SUMMARY)
    clock = FakeClock()
    answers = iter([False, False, True])
    assert app.extensions["await_llm"](health=lambda: next(answers), clock=clock, sleep=clock.sleep) is True
    assert len(_streamed_responses(fake)) == 1
    assert raw.with_suffix(".summary.md").read_text() == SUMMARY


def test_the_learner_waits_while_a_session_is_active_even_once_llama_is_ready(make):
    build, fake, tmp = make
    raw = _orphan(tmp, "20261126-190000-aaaaaa")
    fake.loading = True
    app = build()
    client = app.test_client()
    client.post("/api/session/start")
    fake.loading = False
    fake.chat_replies.append(SUMMARY)
    assert app.extensions["await_llm"](health=lambda: True) is True
    assert not raw.with_suffix(".summary.md").exists()


def test_gives_up_quietly_when_llama_never_comes_up(make):
    build, fake, tmp = make
    raw = _orphan(tmp, "20261126-190000-aaaaaa")
    fake.loading = True
    app = build()
    clock = FakeClock()
    assert app.extensions["await_llm"](health=lambda: False, clock=clock, sleep=clock.sleep) is False
    assert clock.now >= 10  # ready_timeout_s from the fixture's brain.toml
    assert fake.requests == []
    assert not raw.with_suffix(".summary.md").exists()


def test_no_warmup_once_a_live_turn_has_reached_llama(make):
    build, fake, _ = make
    app = build()
    baseline = app.extensions["upstream"].started
    client = app.test_client()
    client.post("/v1/responses", json={"input": [{"role": "user", "content": "Understudy, roll a d20."}],
                                       "stream": True}).get_data()
    assert len(_streamed_responses(fake)) == 1
    assert app.extensions["await_llm"](baseline=baseline, health=lambda: True) is True
    assert len(_streamed_responses(fake)) == 1  # only the live turn: no warmup beside it


def test_main_serves_at_once_and_warms_up_in_the_background_once_llama_loads(make, monkeypatch):
    build, fake, tmp = make
    raw = _orphan(tmp, "20261126-190000-aaaaaa")
    fake.loading = True
    app = build()
    seen: dict = {}

    def run(host, port, threaded=True):
        # app.run is reached while llama is still loading: the UI is not held up.
        waiter = next(t for t in threading.enumerate() if t.name == "llm-ready")
        seen["waiting"] = waiter.is_alive()
        seen["state"] = app.test_client().get("/api/state").status_code
        assert not _streamed_responses(fake)
        fake.chat_replies.append(SUMMARY)
        fake.loading = False
        waiter.join(timeout=10)
        seen["joined"] = not waiter.is_alive()

    app.run = run
    monkeypatch.setenv("FAMILIAR_WARMUP_LLM", "1")
    monkeypatch.setattr(app_mod, "create_app", lambda _cfg: app)
    monkeypatch.setattr(sys, "argv", ["familiar_brain", str(tmp / "brain.toml")])
    app_mod.main()
    assert seen == {"waiting": True, "state": 200, "joined": True}
    assert len(_streamed_responses(fake)) == 1
    assert raw.with_suffix(".summary.md").read_text() == SUMMARY
