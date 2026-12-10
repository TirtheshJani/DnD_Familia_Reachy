"""Report what the robot's daemon and conversation app can do, read-only.

Four GETs against the reachy_mini daemon REST API on port 8000, nothing else:

  /api/daemon/status            daemon version (the "version" key)
  /api/apps/current-app-status  conversation app version, when that app is the one running
  /api/state/doa                sound direction from the mic array (reachy_mini 1.11.0+)
  /api/media/tracking/face      face tracking state (reachy_mini 1.11.0+)

A capability counts as present when its route answers 200. If the daemon status does
not answer, the robot is unreachable and nothing else is tried.

    uv run python scripts/probe_robot.py                 # host from ROBOT_HOST, else reachy-mini.local
    uv run python scripts/probe_robot.py 10.0.0.100

Prints the result as JSON and writes it to data/robot_caps.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import requests

APP = "reachy_mini_conversation_app"
DAEMON_PORT = 8000
CAPS_PATH = Path(__file__).resolve().parent.parent / "data" / "robot_caps.json"


def _base_url(host: str) -> str:
    return f"http://{host}" if ":" in host else f"http://{host}:{DAEMON_PORT}"


def _get_json(session: requests.Session, url: str, timeout: float) -> Any:
    """The JSON body of a 200 answer, {} for a 200 that is not JSON, None for anything else."""
    try:
        resp = session.get(url, timeout=timeout)
    except requests.RequestException:
        return None
    if resp.status_code != 200:
        return None
    try:
        return resp.json()
    except ValueError:
        return {}


def probe(host: str, timeout: float = 2.0) -> dict:
    caps: dict[str, Any] = {
        "daemon_version": None,
        "app_version": None,
        "has_doa": False,
        "has_tracking_face": False,
        "reachable": False,
    }
    base = _base_url(host)
    with requests.Session() as session:
        status = _get_json(session, f"{base}/api/daemon/status", timeout)
        if status is None:
            return caps
        caps["reachable"] = True
        if isinstance(status, dict) and status.get("version"):
            caps["daemon_version"] = str(status["version"])
        app = _get_json(session, f"{base}/api/apps/current-app-status", timeout)
        info = app.get("info") if isinstance(app, dict) else None
        if isinstance(info, dict) and info.get("name") == APP:
            version = info.get("version") or app.get("version")
            caps["app_version"] = str(version) if version else None
        caps["has_doa"] = _get_json(session, f"{base}/api/state/doa", timeout) is not None
        caps["has_tracking_face"] = _get_json(session, f"{base}/api/media/tracking/face", timeout) is not None
    return caps


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("host", nargs="?", default=os.environ.get("ROBOT_HOST") or "reachy-mini.local",
                    help="robot hostname or IP, optionally host:port (default: ROBOT_HOST, else reachy-mini.local)")
    ap.add_argument("--timeout", type=float, default=2.0, help="seconds per GET (default 2.0)")
    ap.add_argument("--out", type=Path, default=CAPS_PATH, help="where to write the JSON (default data/robot_caps.json)")
    args = ap.parse_args(argv)
    caps = probe(args.host, timeout=args.timeout)
    text = json.dumps(caps, indent=2)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
