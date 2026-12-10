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


_REAL_RUN_LOGS = Path(__file__).resolve().parents[1] / "data" / "logs"


def _real_runs() -> set[str]:
    return {p.name for p in _REAL_RUN_LOGS.glob("[0-9]*-[0-9]*")} if _REAL_RUN_LOGS.is_dir() else set()


@pytest.fixture(autouse=True, scope="session")
def _tests_leave_the_real_run_logs_alone():
    """start_all.sh prunes data/logs to its newest 20 runs, so a test that launches it in
    the real checkout deletes recorded runs (it did, 2026-12-10: docs/deviations.md P43).
    Tests launch it from a tmp copy instead; this fails the run if one ever stops doing so."""
    before = _real_runs()
    yield
    added = sorted(_real_runs() - before)
    assert not added, f"tests created run dirs in the real data/logs: {added}"
