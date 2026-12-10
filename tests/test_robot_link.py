"""RobotLink: the sound direction from the robot's mic array (plan of 2026-12-09, Task 4),
polled in the background and kept while it is fresh. Every test talks to a local fake
daemon, never the robot."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from familiar_brain import robot_link
from familiar_brain.robot_link import RobotLink


class FakeDaemon:
    """GET /api/state/doa answers with `doa` (or `status` with no body), after `delay` s."""

    def __init__(self) -> None:
        self.doa: dict = {"angle": 1.57, "speech_detected": True}
        self.status = 200
        self.delay = 0.0
        self.calls: list[str] = []
        daemon = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                daemon.calls.append(self.path)
                if daemon.delay:
                    time.sleep(daemon.delay)
                if self.path != "/api/state/doa" or daemon.status != 200:
                    self.send_response(404 if self.path != "/api/state/doa" else daemon.status)
                    self.end_headers()
                    return
                body = json.dumps(daemon.doa).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.host = f"127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def daemon():
    d = FakeDaemon()
    yield d
    d.close()


@pytest.fixture(autouse=True)
def no_caps_file(tmp_path: Path, monkeypatch):
    """No data/robot_caps.json: capabilities unknown, so RobotLink calls."""
    monkeypatch.setattr(robot_link, "CAPS_PATH", tmp_path / "missing" / "robot_caps.json")


def _wait(cond, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, "timed out waiting"
        time.sleep(0.005)


@pytest.fixture
def link_on():
    """RobotLink(host, polling every 10 ms), started; closed after the test."""
    made: list[RobotLink] = []

    def make(host, **kw) -> RobotLink:
        link = RobotLink(host, poll_s=kw.pop("poll_s", 0.01), **kw)
        link.start()
        made.append(link)
        return link

    yield make
    for link in made:
        link.close()


def _polled(daemon, n: int = 2) -> None:
    """At least n GETs seen: the poller is sequential, so all but the last are answered."""
    _wait(lambda: len(daemon.calls) >= n)


def test_bearing_maps_angles(daemon, link_on):
    link = link_on(daemon.host)
    for angle, want in ((0.3, "left"), (1.57, "front"), (2.8, "right")):
        daemon.doa = {"angle": angle, "speech_detected": True}
        _wait(lambda: link.bearing() == want)
    assert set(daemon.calls) == {"/api/state/doa"}


def test_no_speech_is_none(daemon, link_on):
    daemon.doa = {"angle": 0.3, "speech_detected": False}
    link = link_on(daemon.host)
    _polled(daemon)
    assert link.bearing() is None


def test_the_voice_is_still_placed_after_the_speaker_stops(daemon, link_on):
    """The brain request arrives about 0.5 s after the line's speaker went quiet: the angle
    last heard with speech still answers, not the silent reading of that moment."""
    daemon.doa = {"angle": 2.8, "speech_detected": True}
    link = link_on(daemon.host)
    _wait(lambda: link.bearing() == "right")
    daemon.doa = {"angle": 0.3, "speech_detected": False}
    n = len(daemon.calls)
    _polled(daemon, n + 2)
    assert link.bearing() == "right"


def test_an_old_reading_is_none(daemon, link_on, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(robot_link, "monotonic", lambda: clock[0])
    daemon.doa = {"angle": 2.8, "speech_detected": True}
    link = link_on(daemon.host, max_age_s=3.0)
    _wait(lambda: link.bearing() == "right")
    daemon.doa = {"angle": 2.8, "speech_detected": False}
    _polled(daemon, len(daemon.calls) + 2)
    clock[0] += 2.9
    assert link.bearing() == "right"
    clock[0] += 0.2
    assert link.bearing() is None


def test_timeout_is_none_within_budget(daemon, link_on):
    """bearing() never waits on the robot: a GET hanging past timeout_s costs the turn nothing."""
    daemon.delay = 1.0
    link = link_on(daemon.host, timeout_s=0.15)
    _polled(daemon, 1)
    t0 = time.perf_counter()
    assert link.bearing() is None
    assert time.perf_counter() - t0 < 0.02


def test_a_cached_bearing_answers_at_once_while_the_robot_hangs(daemon, link_on):
    link = link_on(daemon.host, timeout_s=0.15)
    _wait(lambda: link.bearing() == "front")
    daemon.delay = 1.0
    _polled(daemon, len(daemon.calls) + 1)
    t0 = time.perf_counter()
    assert link.bearing() == "front"
    assert time.perf_counter() - t0 < 0.02


def test_backs_off_after_three_failures(daemon, link_on, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(robot_link, "monotonic", lambda: clock[0])
    daemon.status = 500
    link = link_on(daemon.host)
    _polled(daemon, 3)
    time.sleep(0.1)  # about ten poll periods
    assert len(daemon.calls) == 3  # paused: no request
    clock[0] += 59.0
    time.sleep(0.1)
    assert len(daemon.calls) == 3
    daemon.status = 200
    daemon.doa = {"angle": 2.8, "speech_detected": True}
    clock[0] += 2.0
    _wait(lambda: link.bearing() == "right")
    assert len(daemon.calls) >= 4


def test_a_success_resets_the_failure_count(daemon):
    """Driven one poll at a time: two failures, a success, two failures never pause."""
    link = RobotLink(daemon.host)
    daemon.status = 500
    link._poll_once(); link._poll_once()
    daemon.status = 200
    link._poll_once()
    daemon.status = 500
    link._poll_once(); link._poll_once()
    daemon.status = 200
    link._poll_once()
    assert link.bearing() == "front"
    assert len(daemon.calls) == 6


def test_close_stops_polling(daemon, link_on):
    link = link_on(daemon.host)
    _polled(daemon)
    link.close()
    n = len(daemon.calls)
    time.sleep(0.1)
    assert len(daemon.calls) == n


def test_no_host_is_none_and_starts_nothing(link_on):
    link = link_on(None)
    assert link.bearing() is None
    assert not any(t.name == "robot-doa" for t in threading.enumerate())


def test_caps_without_doa_disable_calls(daemon, tmp_path, monkeypatch, link_on):
    caps = tmp_path / "robot_caps.json"
    caps.write_text(json.dumps({"reachable": True, "has_doa": False}))
    monkeypatch.setattr(robot_link, "CAPS_PATH", caps)
    link = link_on(daemon.host)
    time.sleep(0.05)
    assert link.bearing() is None
    assert daemon.calls == []


@pytest.mark.parametrize("content", [None, "not json", json.dumps({"reachable": False}),
                                     json.dumps({"has_doa": True})])
def test_missing_or_unclear_caps_still_call(daemon, tmp_path, monkeypatch, content, link_on):
    caps = tmp_path / "robot_caps.json"
    if content is not None:
        caps.write_text(content)
    monkeypatch.setattr(robot_link, "CAPS_PATH", caps)
    link = link_on(daemon.host)
    _wait(lambda: link.bearing() == "front")


def test_malformed_answer_is_none(daemon, link_on):
    daemon.doa = {"speech_detected": True}
    link = link_on(daemon.host)
    _polled(daemon)
    assert link.bearing() is None


def test_config_defaults_for_polling(tmp_path):
    from familiar_brain.config import Gaze, load_config
    assert Gaze().sound_direction_poll_s == 0.2
    assert Gaze().sound_direction_max_age_s == 3.0
    shipped = load_config(Path(__file__).resolve().parents[1] / "config" / "brain.toml").gaze
    assert shipped.sound_direction_poll_s == 0.2
    assert shipped.sound_direction_max_age_s == 3.0


# --- wired into the app: ROBOT_HOST names the daemon, the bearing reaches the director ---

def _app(tmp_path, monkeypatch, daemon, extra: str):
    from tests.test_app_expression import _build
    monkeypatch.setenv("ROBOT_HOST", daemon.host)
    monkeypatch.delenv("FAMILIAR_NO_ROBOT", raising=False)
    return _build(tmp_path, monkeypatch, extra)


def test_ignored_line_glances_toward_the_voice(daemon, tmp_path, monkeypatch):
    from tests.test_app_expression import _calls, _say
    daemon.doa = {"angle": 2.8, "speech_detected": True}
    client, fake, _, app = _app(tmp_path, monkeypatch, daemon,
                                "[gaze]\nenabled = true\nsound_direction_poll_s = 0.01\n")
    try:
        _polled(daemon)
        daemon.doa = {"angle": 2.8, "speech_detected": False}  # the speaker has stopped
        _polled(daemon, len(daemon.calls) + 2)
        fake.chat_replies.append("IGNORE")
        assert _calls(_say(client, "the door creaks")) == [("move_head", {"direction": "right"})]
        assert set(daemon.calls) == {"/api/state/doa"}
    finally:
        app.extensions["close"]()
        fake.close()


def test_app_close_stops_the_poller(daemon, tmp_path, monkeypatch):
    client, fake, _, app = _app(tmp_path, monkeypatch, daemon,
                                "[gaze]\nenabled = true\nsound_direction_poll_s = 0.01\n")
    try:
        _polled(daemon)
    finally:
        app.extensions["close"]()
        fake.close()
    n = len(daemon.calls)
    time.sleep(0.1)
    assert len(daemon.calls) == n


def test_gaze_off_never_calls_the_robot(daemon, tmp_path, monkeypatch):
    client, fake, _, app = _app(tmp_path, monkeypatch, daemon, "[gaze]\nenabled = false\n")
    try:
        time.sleep(0.05)
        assert daemon.calls == []
    finally:
        app.extensions["close"]()
        fake.close()


def test_sound_direction_off_never_calls_the_robot(daemon, tmp_path, monkeypatch):
    from tests.test_app_expression import _say
    client, fake, _, app = _app(tmp_path, monkeypatch, daemon,
                                "[gaze]\nenabled = true\nuse_sound_direction = false\n")
    try:
        fake.chat_replies.append("IGNORE")
        _say(client, "the door creaks")
        _say(client, "Rocky, what was that?")
        assert daemon.calls == []
    finally:
        app.extensions["close"]()
        fake.close()


def test_no_robot_env_never_calls_the_robot(daemon, tmp_path, monkeypatch):
    """--skip-robot (start_all.sh sets FAMILIAR_NO_ROBOT=1) means no robot, whatever ROBOT_HOST says."""
    from tests.test_app_expression import _build, _say
    monkeypatch.setenv("ROBOT_HOST", daemon.host)
    monkeypatch.setenv("FAMILIAR_NO_ROBOT", "1")
    client, fake, _, app = _build(tmp_path, monkeypatch, "[gaze]\nenabled = true\n")
    try:
        fake.chat_replies.append("IGNORE")
        _say(client, "the door creaks")
        assert daemon.calls == []
    finally:
        app.extensions["close"]()
        fake.close()
