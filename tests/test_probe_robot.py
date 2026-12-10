from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from scripts import probe_robot

ROUTES = {
    "/api/daemon/status": {"robot_name": "reachy_mini", "version": "1.11.0", "state": "running"},
    "/api/apps/current-app-status": {
        "state": "running",
        "info": {"name": "reachy_mini_conversation_app", "version": "1.2.0"},
    },
    "/api/state/doa": {"angle": 1.57, "speech_detected": False},
    "/api/media/tracking/face": {"enabled": False},
}


def _serve(routes: dict) -> tuple[ThreadingHTTPServer, list[tuple[str, str]]]:
    calls: list[tuple[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            calls.append(("GET", path))
            if path not in routes:
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(routes[path]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _refuse(self) -> None:
            calls.append((self.command, self.path))
            self.send_response(405)
            self.end_headers()

        do_POST = do_PUT = do_DELETE = _refuse

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, calls


def test_probe_reports_caps_from_fake_daemon():
    server, calls = _serve(ROUTES)
    try:
        host = f"127.0.0.1:{server.server_address[1]}"
        caps = probe_robot.probe(host)
    finally:
        server.shutdown()
    assert caps == {
        "daemon_version": "1.11.0",
        "app_version": "1.2.0",
        "has_doa": True,
        "has_tracking_face": True,
        "reachable": True,
    }
    assert {method for method, _ in calls} == {"GET"}


def test_probe_old_daemon_without_new_routes_reports_false():
    routes = {"/api/daemon/status": {"version": "1.10.0"}}
    server, _ = _serve(routes)
    try:
        caps = probe_robot.probe(f"127.0.0.1:{server.server_address[1]}")
    finally:
        server.shutdown()
    assert caps == {
        "daemon_version": "1.10.0",
        "app_version": None,
        "has_doa": False,
        "has_tracking_face": False,
        "reachable": True,
    }


def test_probe_unreachable_host_is_all_false():
    # A port that was just free on loopback: connections are refused at once.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    start = time.monotonic()
    caps = probe_robot.probe(f"127.0.0.1:{port}")
    assert time.monotonic() - start < 3.0
    assert caps == {
        "daemon_version": None,
        "app_version": None,
        "has_doa": False,
        "has_tracking_face": False,
        "reachable": False,
    }


def test_probe_unroutable_host_returns_within_budget():
    # 10.255.255.1 is a private address nothing answers on, so connect attempts hang until timeout.
    start = time.monotonic()
    caps = probe_robot.probe("10.255.255.1", timeout=0.5)
    assert time.monotonic() - start < 3.0
    assert caps["reachable"] is False


def test_cli_prints_json_and_writes_caps_file(tmp_path, capsys):
    server, _ = _serve(ROUTES)
    out = tmp_path / "robot_caps.json"
    try:
        rc = probe_robot.main([f"127.0.0.1:{server.server_address[1]}", "--out", str(out)])
    finally:
        server.shutdown()
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["reachable"] is True
    assert json.loads(out.read_text()) == printed
