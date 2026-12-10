"""One request at a time on the live llama slot.

Two requests pinned to the same llama-server slot corrupt each other's output, so
Upstream serialises every post to generate_slot behind one lock: held from just before
the HTTP request until that response is consumed or closed, released between tool
rounds, and given up on after slot_wait_s so a stuck holder never costs a live turn.
"""
import json
import logging
import threading
from pathlib import Path

import pytest
import requests

from familiar_brain import upstream as upstream_mod
from familiar_brain.config import load_config
from familiar_brain.upstream import Upstream

TEXT_TURN = [
    {"type": "response.output_text.delta", "delta": "Aye."},
    {"type": "response.completed", "response": {"id": "r1", "output": []}},
]


class FakeResp:
    def __init__(self, slot: "FakeSlot", events: list[dict]):
        self.slot, self.events, self.encoding, self.closed = slot, events, None, False

    def raise_for_status(self) -> None:
        pass

    def iter_lines(self, decode_unicode: bool = False):
        for ev in self.events:
            if ev == "boom":
                raise requests.ConnectionError("llama went away mid-stream")
            yield "data: " + json.dumps(ev)
            yield ""

    def json(self) -> dict:
        return {"id": "r_nonstream", "output": []}

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.slot.done()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeSlot:
    """Stands in for llama's slot 0 and its HTTP session: counts requests in flight."""

    def __init__(self, scripts: list[list] | None = None):
        self._lock = threading.Lock()
        self.scripts = list(scripts or [])
        self.in_flight = self.max_in_flight = 0
        self.posts: list[dict] = []
        self.fail_post = False

    def done(self) -> None:
        with self._lock:
            self.in_flight -= 1

    def post(self, url, json=None, stream=False, timeout=None):
        with self._lock:
            self.posts.append(json)
            if self.fail_post:
                raise requests.ConnectionError("llama refused the connection")
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            events = self.scripts.pop(0) if self.scripts else TEXT_TURN
        resp = FakeResp(self, events)
        if not stream:  # a non-streamed body is read in full before post returns
            resp.close()
        return resp


def _upstream(slot: FakeSlot, monkeypatch, *, slot_wait_s: float = 1.0, tools=frozenset()) -> Upstream:
    up = Upstream(base_url="http://llama.invalid/v1", generate_slot=0, brain_tool_names=set(tools),
                  slot_wait_s=slot_wait_s)
    monkeypatch.setattr(up, "_session", lambda: slot)
    return up


REQ = {"input": [{"role": "user", "content": "hi"}], "stream": True}


def test_two_concurrent_streams_never_post_at_once(monkeypatch):
    slot = FakeSlot()
    up = _upstream(slot, monkeypatch, slot_wait_s=1.5)
    first = up.stream(REQ)
    next(first)  # the first turn is mid-stream on llama
    second = threading.Thread(target=lambda: list(up.stream(REQ)))
    second.start()
    second.join(0.2)
    assert second.is_alive() and len(slot.posts) == 1, "the second turn must wait for the slot"
    list(first)
    second.join(1.0)
    assert not second.is_alive()
    assert len(slot.posts) == 2 and slot.max_in_flight == 1


def test_a_compaction_waits_for_the_live_stream(monkeypatch):
    slot = FakeSlot()
    up = _upstream(slot, monkeypatch, slot_wait_s=1.5)
    live = up.stream(REQ)
    next(live)
    done = threading.Event()
    threading.Thread(target=lambda: (up.complete({"input": []}), done.set())).start()
    assert not done.wait(0.2)
    list(live)
    assert done.wait(1.0)
    assert slot.max_in_flight == 1


def test_a_stream_closed_mid_reply_frees_the_slot(monkeypatch):
    """Werkzeug closes an abandoned streaming generator (GeneratorExit) on its next failed write."""
    slot = FakeSlot()
    up = _upstream(slot, monkeypatch)
    gen = up.stream(REQ)
    next(gen)
    assert up._slot_lock.locked()
    gen.close()
    assert not up._slot_lock.locked()
    assert slot.in_flight == 0


@pytest.mark.parametrize("where", ["post", "mid_stream", "complete"])
def test_an_error_frees_the_slot(monkeypatch, where):
    slot = FakeSlot([[TEXT_TURN[0], "boom"]] if where == "mid_stream" else None)
    slot.fail_post = where in ("post", "complete")
    up = _upstream(slot, monkeypatch)
    with pytest.raises(requests.ConnectionError):
        if where == "complete":
            up.complete({"input": []})
        else:
            list(up.stream(REQ))
    assert not up._slot_lock.locked()


def test_a_holder_that_never_lets_go_costs_at_most_slot_wait_s(monkeypatch, caplog):
    slot = FakeSlot()
    up = _upstream(slot, monkeypatch, slot_wait_s=0.05)
    assert up._slot_lock.acquire(blocking=False)  # a request that never finishes
    with caplog.at_level(logging.WARNING, logger="familiar.upstream"):
        frames = list(up.stream(REQ))
        up.complete({"input": []})
    assert any("response.completed" in f for f in frames)
    assert len(slot.posts) == 2
    assert sum("slot" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING) == 2
    assert up._slot_lock.locked(), "a request that never held the lock must not release it"


def test_the_slot_is_free_while_a_brain_tool_runs(monkeypatch):
    call = {"id": "fc1", "type": "function_call", "call_id": "c1", "name": "roll",
            "arguments": "{}", "status": "completed"}
    slot = FakeSlot([
        [{"type": "response.output_item.done", "output_index": 0, "item": call},
         {"type": "response.completed", "response": {"id": "r1", "output": [call]}}],
        TEXT_TURN,
    ])
    up = _upstream(slot, monkeypatch, tools={"roll"})
    held_during_tool: list[bool] = []

    def run(name, args):
        held_during_tool.append(up._slot_lock.locked())
        return "Rolled 1d20: 12"

    monkeypatch.setattr(upstream_mod.tools, "run", run)
    frames = list(up.stream(REQ))
    assert held_during_tool == [False]
    assert len(slot.posts) == 2 and any("Aye." in f for f in frames)
    assert not up._slot_lock.locked()


def test_slot_wait_s_is_configured_under_upstream(tmp_path):
    assert load_config(Path("config/brain.toml")).upstream.slot_wait_s == 3.0
    text = Path("config/brain.toml").read_text().replace("slot_wait_s = 3.0\n", "")
    (tmp_path / "brain.toml").write_text(text)
    assert load_config(tmp_path / "brain.toml").upstream.slot_wait_s == 3.0  # an older brain.toml
