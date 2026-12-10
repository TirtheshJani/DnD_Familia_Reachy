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


def _s2s(ts: str, msg: str) -> str:
    return f"2026-12-10 20:00:{ts} - [pipeline 0] {msg}"


POST_LINE = 'httpx - INFO - HTTP Request: POST http://127.0.0.1:8090/v1/responses "HTTP/1.1 200 OK"'


def test_requests_pair_with_their_transcript_by_order_across_a_new_turn():
    """Review finding 22: table talk starts turn_8 while turn_7's reply is still out. The
    request, first delta and 'Response done' lines carry no turn id; they belong to the
    transcript they answer, not to whichever VAD turn was named last."""
    s2s = [
        _s2s("00,000", "speech_to_speech.VAD.vad_handler - INFO - Speech started (confirmed, active=192ms, min=192ms, segment=192ms, turn=turn_7 rev=0)"),
        _s2s("01,000", "speech_to_speech.VAD.vad_handler - INFO - Speech soft-ended (segment=1000ms, active=800ms, turn=turn_7 rev=0)"),
        _s2s("01,300", "speech_to_speech.STT.transcription_notifier - INFO - Transcription completed (language=en): chars=21"),
        _s2s("01,350", "speech_to_speech.VAD.vad_handler - INFO - Speech started (confirmed, active=384ms, min=384ms, segment=384ms, turn=turn_8 rev=0)"),
        _s2s("01,400", POST_LINE),  # turn_7's request, logged after turn_8 began
        _s2s("02,000", "run_s2s - INFO - LLM first text delta after 0.600 s"),
        _s2s("02,100", "speech_to_speech.baseHandler - INFO - ResponsesApiModelHandler: 0.700 s"),
        _s2s("03,000", "speech_to_speech.VAD.vad_handler - INFO - Speech soft-ended (segment=1650ms, active=1200ms, turn=turn_8 rev=0)"),
        _s2s("03,300", "speech_to_speech.STT.transcription_notifier - INFO - Transcription completed (language=en): chars=12"),
        _s2s("04,400", POST_LINE),  # turn_8's own request: the brain ignores it
        _s2s("04,420", "speech_to_speech.baseHandler - INFO - ResponsesApiModelHandler: 0.020 s"),
        _s2s("06,000", "speech_to_speech.api.openai_realtime.handlers.response - INFO - Response done (status=completed) - this response: input_tokens=3168, output_tokens=17, audio=1.00s"),
        _s2s("06,100", "speech_to_speech.api.openai_realtime.handlers.response - INFO - Response done (status=completed) - this response: input_tokens=0, output_tokens=0, audio=1.65s"),
    ]
    rep = latency_report.latency_report(s2s)
    assert [t["turn"] for t in rep["turns"]] == ["turn_7"]
    turn = rep["turns"][0]
    assert turn["brain_request"] == "2026-12-10T20:00:01.400"
    assert turn["first_token_source"] == "s2s_delta"
    assert turn["speech_end_to_first_token_s"] == 1.0
    assert turn["response_done"] == "2026-12-10T20:00:06.000"


def test_a_cancelled_generation_gives_up_its_place_in_line():
    """A request cancelled mid-generation never gets a 'Response done'; the next done is the
    next request's."""
    s2s = [
        _s2s("00,000", "speech_to_speech.VAD.vad_handler - INFO - Speech soft-ended (segment=1000ms, active=800ms, turn=turn_3 rev=0)"),
        _s2s("00,300", "speech_to_speech.STT.transcription_notifier - INFO - Transcription completed (language=en): chars=21"),
        _s2s("00,400", POST_LINE),
        _s2s("00,900", "speech_to_speech.LLM.base_openai_compatible_language_model - INFO - LLM generation cancelled (stale speculative turn)"),
        _s2s("01,000", "speech_to_speech.VAD.vad_handler - INFO - Speech soft-ended (segment=900ms, active=600ms, turn=turn_3 rev=1)"),
        _s2s("01,300", "speech_to_speech.STT.transcription_notifier - INFO - Transcription completed (language=en): chars=30"),
        _s2s("01,400", POST_LINE),
        _s2s("02,000", "speech_to_speech.baseHandler - INFO - ResponsesApiModelHandler: 0.600 s"),
        _s2s("03,000", "speech_to_speech.api.openai_realtime.handlers.response - INFO - Response done (status=completed) - this response: input_tokens=3000, output_tokens=9, audio=2.00s"),
    ]
    turn = latency_report.latency_report(s2s)["turns"][0]
    assert turn["brain_request"] == "2026-12-10T20:00:01.400"
    assert turn["response_done"] == "2026-12-10T20:00:03.000"


def test_a_reply_cancelled_by_table_talk_gives_up_its_place_in_line():
    """As at 20:23:59 in the 2026-11-26 run: the reply was generated, then speech cancelled it
    before it played, so it never got a 'Response done'. The next done is the next
    request's, not the cancelled one's."""
    s2s = [
        _s2s("00,000", "speech_to_speech.VAD.vad_handler - INFO - Speech soft-ended (segment=1000ms, active=800ms, turn=turn_85 rev=7)"),
        _s2s("00,300", "speech_to_speech.STT.transcription_notifier - INFO - Transcription completed (language=en): chars=129"),
        _s2s("00,400", POST_LINE),
        _s2s("00,800", "speech_to_speech.baseHandler - INFO - ResponsesApiModelHandler: 0.481 s"),
        _s2s("00,810", "speech_to_speech.api.openai_realtime.websocket_router - INFO - Pipeline 0: speech during pending response: cancelled, queue flushed"),
        _s2s("01,000", "speech_to_speech.VAD.vad_handler - INFO - Speech soft-ended (segment=2000ms, active=1500ms, turn=turn_86 rev=0)"),
        _s2s("01,300", "speech_to_speech.STT.transcription_notifier - INFO - Transcription completed (language=en): chars=133"),
        _s2s("01,400", POST_LINE),
        _s2s("02,900", "speech_to_speech.baseHandler - INFO - ResponsesApiModelHandler: 1.500 s"),
        _s2s("03,500", "speech_to_speech.api.openai_realtime.handlers.response - INFO - Response done (status=completed) - this response: input_tokens=3100, output_tokens=12, audio=2.00s"),
    ]
    rep = latency_report.latency_report(s2s)
    assert [t["turn"] for t in rep["turns"]] == ["turn_86"]
    assert rep["turns"][0]["response_done"] == "2026-12-10T20:00:03.500"


def test_latency_report_on_real_overlapping_turns():
    """s2s_overlap_turn186.log is lines 25837 to 25976 of the 2026-11-26 run's s2s.log
    (19:43:47 to 19:44:03, player names scrubbed with summariser.scrub_players: none were
    there). turn_185's addressed request is cancelled by turn_186's speech; its 'LLM
    generation cancelled' line is logged inside turn_186. turn_186's first request is
    cancelled too, and its second is answered (input_tokens=3220). turn_187 is ignored."""
    rep = latency_report.latency_report(_lines("s2s_overlap_turn186.log"))
    assert [t["turn"] for t in rep["turns"]] == ["turn_186"]
    turn = rep["turns"][0]
    assert turn["brain_request"] == "2026-11-26T19:43:52.661"
    assert turn["first_token"] == "2026-11-26T19:43:53.109"
    assert turn["response_done"] == "2026-11-26T19:43:53.791"
    assert turn["speech_end_to_first_token_s"] == 2.783
