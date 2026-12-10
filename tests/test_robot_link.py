"""RobotLink: the sound direction from the robot's mic array, read once per turn (plan of
2026-12-09, Task 4). Every test talks to a local fake daemon, never the robot."""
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


def test_bearing_maps_angles(daemon):
    link = RobotLink(daemon.host)
    seen = []
    for angle in (0.3, 1.57, 2.8):
        daemon.doa = {"angle": angle, "speech_detected": True}
        seen.append(link.bearing())
    assert seen == ["left", "front", "right"]
    assert daemon.calls == ["/api/state/doa"] * 3


def test_no_speech_is_none(daemon):
    daemon.doa = {"angle": 0.3, "speech_detected": False}
    assert RobotLink(daemon.host).bearing() is None


def test_timeout_is_none_within_budget(daemon):
    daemon.delay = 1.0
    link = RobotLink(daemon.host)
    t0 = time.perf_counter()
    assert link.bearing() is None
    assert time.perf_counter() - t0 < 0.3


def test_backs_off_after_three_failures(daemon, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(robot_link, "monotonic", lambda: clock[0])
    daemon.status = 500
    link = RobotLink(daemon.host)
    for _ in range(3):
        assert link.bearing() is None
    assert len(daemon.calls) == 3
    clock[0] += 59.0
    assert link.bearing() is None
    assert len(daemon.calls) == 3  # paused: no request
    clock[0] += 2.0
    daemon.status = 200
    daemon.doa = {"angle": 2.8, "speech_detected": True}
    assert link.bearing() == "right"
    assert len(daemon.calls) == 4


def test_a_success_resets_the_failure_count(daemon):
    link = RobotLink(daemon.host)
    daemon.status = 500
    link.bearing(); link.bearing()
    daemon.status = 200
    assert link.bearing() == "front"
    daemon.status = 500
    link.bearing(); link.bearing()
    daemon.status = 200
    assert link.bearing() == "front"
    assert len(daemon.calls) == 6


def test_no_host_is_none_and_calls_nothing():
    assert RobotLink(None).bearing() is None


def test_caps_without_doa_disable_calls(daemon, tmp_path, monkeypatch):
    caps = tmp_path / "robot_caps.json"
    caps.write_text(json.dumps({"reachable": True, "has_doa": False}))
    monkeypatch.setattr(robot_link, "CAPS_PATH", caps)
    assert RobotLink(daemon.host).bearing() is None
    assert daemon.calls == []


@pytest.mark.parametrize("content", [None, "not json", json.dumps({"reachable": False}),
                                     json.dumps({"has_doa": True})])
def test_missing_or_unclear_caps_still_call(daemon, tmp_path, monkeypatch, content):
    caps = tmp_path / "robot_caps.json"
    if content is not None:
        caps.write_text(content)
    monkeypatch.setattr(robot_link, "CAPS_PATH", caps)
    assert RobotLink(daemon.host).bearing() == "front"


def test_malformed_answer_is_none(daemon):
    daemon.doa = {"speech_detected": True}
    assert RobotLink(daemon.host).bearing() is None


# --- wired into the app: ROBOT_HOST names the daemon, the bearing reaches the director ---

def _app(tmp_path, monkeypatch, daemon, extra: str):
    from tests.test_app_expression import _build
    monkeypatch.setenv("ROBOT_HOST", daemon.host)
    monkeypatch.delenv("FAMILIAR_NO_ROBOT", raising=False)
    return _build(tmp_path, monkeypatch, extra)


def test_ignored_line_glances_toward_the_voice(daemon, tmp_path, monkeypatch):
    from tests.test_app_expression import _calls, _say
    daemon.doa = {"angle": 2.8, "speech_detected": True}
    client, fake, _, app = _app(tmp_path, monkeypatch, daemon, "[gaze]\nenabled = true\n")
    try:
        fake.chat_replies.append("IGNORE")
        assert _calls(_say(client, "the door creaks")) == [("move_head", {"direction": "right"})]
        assert daemon.calls == ["/api/state/doa"]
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
