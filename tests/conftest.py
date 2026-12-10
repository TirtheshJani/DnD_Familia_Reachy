import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def _no_robot_host_from_the_shell(monkeypatch):
    """A shell started by launch.ps1 exports ROBOT_HOST. Tests never reach the real robot:
    the brain reads sound direction from ROBOT_HOST (robot_link.py), so a test that wants a
    host sets one itself."""
    monkeypatch.delenv("ROBOT_HOST", raising=False)
