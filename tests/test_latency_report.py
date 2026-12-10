"""scripts/latency_report.py on real excerpts of the 2026-11-26 run (data/logs/20261126-185149).

s2s_turn53.log is 120 consecutive lines of that run's s2s.log, 19:05:10 to 19:05:30, around
"Rocky, are you ready?" (VAD turn_53). brain_turn53.log is the matching stretch of brain.log;
its timing JSON has no timestamp (the format before Task 7), so it cannot be placed on the
s2s clock and the report must fall back to s2s's own lines.
"""
from __future__ import annotations

from pathlib import Path

from scripts import latency_report

FIXTURES = Path(__file__).parent / "fixtures"


def _lines(name: str) -> list[str]:
    return (FIXTURES / name).read_text(encoding="utf-8").splitlines()


def test_latency_report_on_fixture():
    rep = latency_report.latency_report(_lines("s2s_turn53.log"), _lines("brain_turn53.log"))
    # turn_52's tail is in the excerpt too, but its response went out with no tokens (ignored).
    assert [t["turn"] for t in rep["turns"]] == ["turn_53"]
    turn = rep["turns"][0]
    assert turn["cancellations"] == 2
    assert 4.0 <= turn["speech_end_to_done_s"] <= 7.0
    chain = [turn[k] for k in ("speech_end", "final_transcript", "brain_request", "first_token", "response_done")]
    assert all(chain) and chain == sorted(chain)
    assert turn["first_token_source"] == "s2s_chunk"
    assert rep["p50_speech_end_to_first_token_s"] == turn["speech_end_to_first_token_s"]


def test_latency_report_prefers_timestamped_brain_and_delta_lines():
    s2s = [
        "2026-12-10 20:00:00,000 - [pipeline 0] speech_to_speech.VAD.vad_handler - INFO - Speech started (confirmed, active=192ms, min=192ms, segment=192ms, turn=turn_7 rev=0)",
        "2026-12-10 20:00:01,000 - [pipeline 0] speech_to_speech.VAD.vad_handler - INFO - Speech soft-ended (segment=1000ms, active=800ms, turn=turn_7 rev=0)",
        "2026-12-10 20:00:01,300 - [pipeline 0] speech_to_speech.STT.transcription_notifier - INFO - Transcription completed (language=en): chars=21",
        "2026-12-10 20:00:01,400 - [pipeline 0] httpx - INFO - HTTP Request: POST http://127.0.0.1:8090/v1/responses \"HTTP/1.1 200 OK\"",
        "2026-12-10 20:00:02,000 - [pipeline 0] run_s2s - INFO - LLM first text delta after 0.600 s",
        "2026-12-10 20:00:02,100 - [pipeline 0] speech_to_speech.baseHandler - INFO - ResponsesApiModelHandler: 0.700 s",
        # The response was cancelled before "Response done": only the brain says it was addressed.
    ]
    brain = ['2026-12-10T20:00:02.500 {"first_token_ms": 550.0, "total_ms": 1100.0, "decision": "ADDRESSED", "spoke": true}']
    rep = latency_report.latency_report(s2s, brain)
    assert [t["turn"] for t in rep["turns"]] == ["turn_7"]
    turn = rep["turns"][0]
    assert turn["first_token_source"] == "s2s_delta"
    assert turn["speech_end_to_first_token_s"] == 1.0
    assert turn["response_done"] is None and turn["speech_end_to_done_s"] is None

    # Without run_s2s's delta line, the brain record places the first token on its own clock.
    rep = latency_report.latency_report([ln for ln in s2s if "first text delta" not in ln], brain)
    turn = rep["turns"][0]
    assert turn["first_token_source"] == "brain"
    assert turn["speech_end_to_first_token_s"] == 0.95  # 20:00:02.5 - 1.1 s + 0.55 s


def test_brain_log_format_round_trips():
    """The format create_app gives the brain log is one the report can place on the clock."""
    import json
    import logging

    from familiar_brain.app import LOG_DATEFMT, LOG_FORMAT

    rec = {"first_token_ms": 400.0, "total_ms": 900.0, "decision": "ADDRESSED", "spoke": True}
    record = logging.LogRecord("familiar.timing", logging.INFO, __file__, 1, json.dumps(rec), None, None)
    line = logging.Formatter(LOG_FORMAT, LOG_DATEFMT).format(record)
    parsed = latency_report.parse_brain_records([line])
    assert len(parsed) == 1 and parsed[0][1] == rec
