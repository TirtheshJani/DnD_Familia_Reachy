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

The request, first-token and "Response done" lines carry no turn id, and table talk can
start the next VAD turn before they are logged, so they are paired by order, not by the
turn named last. s2s's LLM handler sends one request per final transcript, one at a time:
a turn's request is the first pipeline POST after its last "Transcription completed" and
before the next one (a transcript flushed before its request has none), and a first-delta
or chunk line belongs to the latest request. "Response done" comes after the reply's TTS,
possibly after the next request has gone out, so it goes to the oldest request still open;
"LLM generation cancelled" and "Ignoring stale response_generation_done" close the latest
request without one, and table talk cancelling the reply closes every open request.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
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
# s2s's pipeline threads tag their lines "[pipeline N]"; the untagged POSTs are other
# clients in the process (the warm-up and the like), never a turn's request.
BRAIN_POST = re.compile(r"\[pipeline \d+\] httpx - INFO - HTTP Request: POST \S+/v1/responses ")
# speech_to_speech/baseHandler.py logs this at every LLMResponseChunk it emits.
CHUNK = "ResponsesApiModelHandler: "
DONE = re.compile(r"Response done \(status=\w+\)\D*input_tokens=(\d+)")
# A request whose generation ends with one of these never gets a "Response done".
GENERATION_DROPPED = ("LLM generation cancelled", "Ignoring stale response_generation_done")
# Table talk cancelling the reply: every request still open gets no "Response done" (a
# reply already playing logs its "Response done (status=cancelled)" just before this).
REPLY_CANCELLED = re.compile(r"speech during (pending )?response: cancelled")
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


@dataclass
class _Request:
    ts: datetime
    first_delta: datetime | None = None
    first_chunk: datetime | None = None
    done: datetime | None = None
    input_tokens: int = 0
    closed: bool = False


@dataclass
class _Transcript:
    ts: datetime
    request: _Request | None = None


@dataclass
class _Turn:
    turn_id: str
    lines: list[tuple[datetime, str]] = field(default_factory=list)
    transcripts: list[_Transcript] = field(default_factory=list)


def _parse(s2s_lines: Iterable[str]) -> list[_Turn]:
    """Each VAD turn's own lines and transcripts, each transcript with its brain request."""
    turns: list[_Turn] = []
    requests: list[_Request] = []
    waiting: _Transcript | None = None  # the last transcript, until its request or the next one
    for line in s2s_lines:
        m = S2S_TS.match(line)
        if not m:
            continue  # Live:, USER:, uvicorn access lines and other untimed output
        ts = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S,%f")
        turn = TURN.search(line)
        if turn and (not turns or turns[-1].turn_id != turn[1]):
            turns.append(_Turn(turn[1]))
        if turns:
            turns[-1].lines.append((ts, line))
        if TRANSCRIBED in line:
            waiting = _Transcript(ts)
            if turns:
                turns[-1].transcripts.append(waiting)
        elif BRAIN_POST.search(line):
            requests.append(_Request(ts))
            if waiting is not None:
                waiting.request, waiting = requests[-1], None
        elif not requests:
            continue
        elif FIRST_DELTA_RE.search(line):
            requests[-1].first_delta = requests[-1].first_delta or ts
        elif CHUNK in line:
            requests[-1].first_chunk = requests[-1].first_chunk or ts
        elif any(marker in line for marker in GENERATION_DROPPED):
            requests[-1].closed = True
        elif REPLY_CANCELLED.search(line):
            for req in requests:
                req.closed = True
        elif done := DONE.search(line):
            req = next((r for r in requests if not r.closed), None)
            if req is not None:
                req.done, req.input_tokens, req.closed = ts, int(done[1]), True
    return turns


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
    for t in _parse(s2s_lines):
        soft_ends = [ts for ts, ln in t.lines if SOFT_END in ln]
        if not soft_ends or not t.transcripts:
            continue
        speech_end, final, req = soft_ends[0], t.transcripts[-1].ts, t.transcripts[-1].request
        if req is None:
            continue
        request, done = req.ts, req.done
        record = min(((abs((start - request).total_seconds()), start, rec) for start, rec in brain
                      if abs((start - request).total_seconds()) <= MATCH_TOLERANCE_S),
                     key=lambda r: r[0], default=None)
        if not (req.input_tokens > 0 or record):
            continue  # an ignored line: the brain answered without asking llama
        first, source = req.first_delta, "s2s_delta"
        if first is None and record and "first_token_ms" in record[2]:
            first, source = record[1] + timedelta(milliseconds=record[2]["first_token_ms"]), "brain"
        if first is None:
            first, source = req.first_chunk, "s2s_chunk"
        turns.append({
            "turn": t.turn_id,
            "speech_end": _iso(speech_end),
            "final_transcript": _iso(final),
            "brain_request": _iso(request),
            "first_token": _iso(first),
            "response_done": _iso(done),
            "first_token_source": source if first else None,
            "cancellations": sum(1 for _ts, ln in t.lines if CANCELLED in ln),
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
