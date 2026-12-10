"""Per-turn latency of addressed turns in one start_all.sh run dir, as the table felt it.

    python scripts/latency_report.py data/logs/<run>            # one line per turn
    python scripts/latency_report.py data/logs/<run> --json     # the same as JSON

For each addressed turn it prints speech_end -> final transcript -> brain request ->
first token -> response done, and how many times table talk cancelled a pending response
inside that turn, then p50/p90 of speech_end -> first token.

A turn is one VAD turn id in s2s.log (turn=turn_N). speech_end is the turn's first
"Speech soft-ended": the moment the table first went quiet, so every reopen that follows
counts against the reply. A turn is addressed when its response went out with input
tokens (the brain asked llama), or when a timestamped ADDRESSED record in brain.log lines
up with its brain request. The first token comes from, in order: run_s2s.py's "LLM first
text delta" line (s2s's own clock), the brain's first_token_ms, or, for logs older than
both, the first chunk s2s's LLM handler emitted (a sentence or a tool call, so later
than the first token).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # run as a file, scripts/ is on the path and the repo is not
    sys.path.insert(0, str(ROOT))

from scripts.run_s2s import FIRST_DELTA_RE  # noqa: E402

S2S_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) - ")
TURN = re.compile(r"\bturn=(turn_\d+)\b")
SOFT_END = "Speech soft-ended"
TRANSCRIBED = "Transcription completed"
CANCELLED = "speech during pending response: cancelled"
BRAIN_POST = re.compile(r"HTTP Request: POST \S+/v1/responses ")
# speech_to_speech/baseHandler.py logs this at every LLMResponseChunk it emits.
CHUNK = "ResponsesApiModelHandler: "
DONE = re.compile(r"Response done \(status=\w+\)\D*input_tokens=(\d+)")
BRAIN_LINE = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}) (?P<json>\{.*\})\s*$")
# How far apart the brain's and s2s's view of the same request may be (two processes, and
# s2s runs in WSL with its own clock).
MATCH_TOLERANCE_S = 1.0


def parse_brain_records(lines: Iterable[str]) -> list[tuple[datetime, dict]]:
    """Timestamped turn timing records from brain.log. Records without a timestamp (the
    format before Task 7) cannot be placed on a clock and are skipped."""
    out = []
    for line in lines:
        m = BRAIN_LINE.match(line.strip())
        if not m:
            continue
        try:
            rec = json.loads(m["json"])
        except ValueError:
            continue
        if isinstance(rec, dict) and "decision" in rec and "total_ms" in rec:
            out.append((datetime.fromisoformat(m["ts"]), rec))
    return out


def _segments(s2s_lines: Iterable[str]) -> list[tuple[str, list[tuple[datetime, str]]]]:
    segs: list[tuple[str, list[tuple[datetime, str]]]] = []
    for line in s2s_lines:
        m = S2S_TS.match(line)
        if not m:
            continue  # Live:, USER:, uvicorn access lines and other untimed output
        ts = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S,%f")
        turn = TURN.search(line)
        if turn and (not segs or segs[-1][0] != turn[1]):
            segs.append((turn[1], []))
        if segs:
            segs[-1][1].append((ts, line))
    return segs


def _first(lines: list[tuple[datetime, str]], after: datetime, pred) -> datetime | None:
    return next((ts for ts, ln in lines if ts >= after and pred(ln)), None)


def _iso(ts: datetime | None) -> str | None:
    return ts.isoformat(timespec="milliseconds") if ts else None


def _since(start: datetime, ts: datetime | None) -> float | None:
    return round((ts - start).total_seconds(), 3) if ts else None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (pos - lo), 3)


def latency_report(s2s_lines: Iterable[str], brain_lines: Iterable[str] = ()) -> dict:
    brain = [(ts - timedelta(milliseconds=rec["total_ms"]), rec)
             for ts, rec in parse_brain_records(brain_lines) if rec["decision"] == "ADDRESSED"]
    turns = []
    for turn_id, lines in _segments(s2s_lines):
        soft_ends = [ts for ts, ln in lines if SOFT_END in ln]
        transcribed = [ts for ts, ln in lines if TRANSCRIBED in ln]
        if not soft_ends or not transcribed:
            continue
        speech_end, final = soft_ends[0], transcribed[-1]
        request = _first(lines, final, BRAIN_POST.search)
        if request is None:
            continue
        done_line = next(((ts, DONE.search(ln)) for ts, ln in lines if ts >= request and DONE.search(ln)), None)
        done = done_line[0] if done_line else None
        record = min(((abs((start - request).total_seconds()), start, rec) for start, rec in brain
                      if abs((start - request).total_seconds()) <= MATCH_TOLERANCE_S),
                     key=lambda t: t[0], default=None)
        if not ((done_line and int(done_line[1][1]) > 0) or record):
            continue  # an ignored line: the brain answered without asking llama
        first, source = _first(lines, request, FIRST_DELTA_RE.search), "s2s_delta"
        if first is None and record and "first_token_ms" in record[2]:
            first, source = record[1] + timedelta(milliseconds=record[2]["first_token_ms"]), "brain"
        if first is None:
            first, source = _first(lines, request, lambda ln: CHUNK in ln), "s2s_chunk"
        turns.append({
            "turn": turn_id,
            "speech_end": _iso(speech_end),
            "final_transcript": _iso(final),
            "brain_request": _iso(request),
            "first_token": _iso(first),
            "response_done": _iso(done),
            "first_token_source": source if first else None,
            "cancellations": sum(1 for _ts, ln in lines if CANCELLED in ln),
            "speech_end_to_first_token_s": _since(speech_end, first),
            "speech_end_to_done_s": _since(speech_end, done),
        })
    to_first = [t["speech_end_to_first_token_s"] for t in turns if t["speech_end_to_first_token_s"] is not None]
    return {
        "turns": turns,
        "p50_speech_end_to_first_token_s": _percentile(to_first, 0.5),
        "p90_speech_end_to_first_token_s": _percentile(to_first, 0.9),
    }


def _fmt(turn: dict) -> str:
    start = datetime.fromisoformat(turn["speech_end"])

    def step(key: str, label: str) -> str:
        ts = turn[key]
        return f"{label} +{_since(start, datetime.fromisoformat(ts)):.3f}" if ts else f"{label} -"

    return (f"{turn['turn']:<9} speech_end {start.time().isoformat(timespec='milliseconds')}  "
            f"{step('final_transcript', 'transcript')}  {step('brain_request', 'brain')}  "
            f"{step('first_token', 'first_token')} ({turn['first_token_source']})  "
            f"{step('response_done', 'done')}  cancellations {turn['cancellations']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path, help="a start_all.sh run dir holding s2s.log and brain.log")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    s2s = (args.run_dir / "s2s.log").read_text(encoding="utf-8", errors="replace").splitlines()
    brain_path = args.run_dir / "brain.log"
    brain = brain_path.read_text(encoding="utf-8", errors="replace").splitlines() if brain_path.exists() else []
    rep = latency_report(s2s, brain)
    if args.json:
        print(json.dumps(rep, indent=2))
        return 0
    for turn in rep["turns"]:
        print(_fmt(turn))
    print(f"addressed turns: {len(rep['turns'])}  speech_end -> first token "
          f"p50 {rep['p50_speech_end_to_first_token_s']} s  p90 {rep['p90_speech_end_to_first_token_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
