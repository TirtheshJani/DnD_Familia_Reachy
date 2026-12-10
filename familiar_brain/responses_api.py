from __future__ import annotations

import base64
import binascii
import copy
import json
import logging
import re
import time
import uuid
from typing import Iterable, Iterator

log = logging.getLogger("familiar.responses")

IDLE_TOOL = "idle_do_nothing"
CAMERA_TOOL = "camera"
# The conversation app opens a session by asking the model for a greeting with this
# exact prompt (prompts.py DEFAULT_GREETING_PROMPT). It is not a table utterance.
GREETING_MARKER = "Start the conversation now"
# speech-to-speech compacts history by asking the model for a JSON summary of a rendered
# transcript (LLM/compaction_prompt.py COMPACTION_USER_TEMPLATE, 1.0.0).
COMPACTION_MARKER = "--- CONVERSATION START ---"
# The arguments of the camera call the brain adds itself to see who is at the table
# (faces.py, plan of 2026-12-09 Task 5). The app's camera tool refuses an empty question
# (tools/camera.py). speech-to-speech rewrites call ids (docs/protocol-notes.md 3) but keeps
# the arguments, so these are how the frame that comes back is told apart from one Gemma
# asked for.
SILENT_LOOK_ARGS = {"question": "silent look: who is at the table"}


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in ("input_text", "text", "output_text"))
    return ""


def latest_user_text(req: dict) -> str:
    for item in reversed(req.get("input") or []):
        if isinstance(item, dict) and item.get("role") == "user":
            return _text_of(item.get("content")).strip()
    return ""


def function_call_outputs(req: dict) -> list[tuple[str, str]]:
    return [(i["call_id"], str(i.get("output", ""))) for i in (req.get("input") or [])
            if isinstance(i, dict) and i.get("type") == "function_call_output"]


def continuation_kind(req: dict) -> str | None:
    """Classify a request that is not a fresh utterance from the table.

    None:       an ordinary utterance; run the gate. A user message that carries text
                alongside an image is still an utterance.
    "sight":    the client just attached a camera frame, or returned the camera tool's
                result; the next generation must see it, so the gate is bypassed.
    "echo":     the client returned the output of another robot-side tool (the app
                requests a response after idle_do_nothing and camera, which keep
                needs_response=True). Answer with nothing; it cannot loop.
                The tool follow-up prefetch is one too: speech-to-speech asks again after
                every tool output, with each output moved next to its call
                (Chat._with_adjacent_tool_outputs), so the request ends on the assistant's
                own reply. Gated as an utterance it ran a second, unheard generation.
    "greeting": the app's session-open greeting prompt.
    "compaction": speech-to-speech summarising its history. The transcript quotes the
                table and the greeting prompt, so it is checked before the greeting.
    Shapes from huggingface_realtime.py (app 1.0.1) and docs/protocol-notes.md 4 and 6.
    """
    items = req.get("input")
    # The Responses API also accepts a bare string as the whole input; that is an
    # utterance, never a continuation.
    if not isinstance(items, list) or not items:
        return None
    last = items[-1]
    if not isinstance(last, dict):
        return None
    if last.get("role") == "assistant":
        return "echo"
    if last.get("role") == "user":
        content = last.get("content")
        if COMPACTION_MARKER in _text_of(content):
            return "compaction"
        if isinstance(content, list):
            kinds = {p.get("type") for p in content if isinstance(p, dict)}
            if "input_image" in kinds and not kinds & {"input_text", "text"}:
                return "sight"
        return "greeting" if GREETING_MARKER in _text_of(content) else None
    if last.get("type") == "function_call_output":
        # A result whose call is missing (the client may have trimmed history) is an
        # echo too: a tool result is never something the table said.
        names = {i.get("call_id"): i.get("name") for i in items
                 if isinstance(i, dict) and i.get("type") == "function_call"}
        return "sight" if names.get(last.get("call_id")) == CAMERA_TOOL else "echo"
    return None


def _is_silent_look_call(item) -> bool:
    if not (isinstance(item, dict) and item.get("type") == "function_call" and item.get("name") == CAMERA_TOOL):
        return False
    try:
        return json.loads(item.get("arguments") or "{}") == SILENT_LOOK_ARGS
    except (TypeError, ValueError):
        return False


def _image_only(item) -> bool:
    if not (isinstance(item, dict) and item.get("role") == "user" and isinstance(item.get("content"), list)):
        return False
    kinds = {p.get("type") for p in item["content"] if isinstance(p, dict)}
    return "input_image" in kinds and not kinds & {"input_text", "text"}


def is_silent_look(req: dict) -> bool:
    """True when the camera result this sight continuation carries answers the brain's own
    silent look, not a camera call Gemma made."""
    items = [i for i in req.get("input") or [] if isinstance(i, dict)]
    output = next((i for i in reversed(items) if i.get("type") == "function_call_output"), None)
    if output is None:
        return False
    return any(_is_silent_look_call(i) and i.get("call_id") == output.get("call_id") for i in items)


def attached_jpeg(req: dict) -> bytes | None:
    """The frame in the request's closing image-only user message, decoded, or None."""
    items = req.get("input") or []
    last = items[-1] if items else None
    if not _image_only(last):
        return None
    for part in last["content"]:
        url = part.get("image_url") if isinstance(part, dict) else None
        if isinstance(url, str) and url.startswith("data:image/") and "," in url:
            try:
                return base64.b64decode(url.split(",", 1)[1], validate=True)
            except (binascii.Error, ValueError):
                return None
    return None


def without_silent_looks(items: list) -> list:
    """The history without the brain's silent looks: each camera call, its result and the
    frame right after it. Gemma never sees a frame it did not ask for."""
    ids = {i.get("call_id") for i in items if _is_silent_look_call(i)} - {None}
    kept: list = []
    drop_frame = False
    for item in items:
        if _is_silent_look_call(item):
            continue
        if isinstance(item, dict) and item.get("type") == "function_call_output" and item.get("call_id") in ids:
            drop_frame = True
            continue
        if drop_frame and _image_only(item):
            drop_frame = False
            continue
        drop_frame = False
        kept.append(item)
    return kept


def wants_stream(req: dict) -> bool:
    """True only when the client explicitly asked for SSE.

    speech-to-speech's ResponsesApiModelHandler.warmup() and its compaction helper
    both call responses.create() without `stream`, so an absent flag must mean a
    plain JSON Response body, not an event stream.
    """
    return bool(req.get("stream"))


def sse(event: dict) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


def call_item(name: str, args: dict | None = None) -> dict:
    """A completed function_call item for a tool the robot owns.

    call_id must be client-supplied and prefixed 'call_': speech_to_speech's
    Chat.add_item rejects a function_call without one (docs/protocol-notes.md 3).
    """
    return {"id": f"fc_{uuid.uuid4().hex[:8]}", "type": "function_call", "status": "completed",
            "call_id": f"call_{uuid.uuid4().hex[:12]}", "name": name,
            "arguments": json.dumps(args or {}, separators=(",", ":"))}


def _idle_item() -> dict:
    return call_item(IDLE_TOOL)


def idle_items() -> list[dict]:
    """The one-item preface for a turn that has nothing else to send."""
    return [_idle_item()]


def item_events(items: list[dict], *, start_index: int = 0) -> list[dict]:
    """The added, delta, done, done quartet for each item, without the envelope.

    Used on its own to preface an upstream text stream with gestures: speech-to-speech
    consumes only output_item.done, output_text.delta and completed, so the preface can
    precede the upstream response.created without confusing it.
    """
    out: list[dict] = []
    for i, item in enumerate(items, start=start_index):
        out += [
            {"type": "response.output_item.added", "output_index": i,
             "item": {**item, "status": "in_progress", "arguments": ""}},
            {"type": "response.function_call_arguments.delta", "output_index": i,
             "item_id": item["id"], "delta": item["arguments"]},
            {"type": "response.function_call_arguments.done", "output_index": i,
             "item_id": item["id"], "arguments": item["arguments"]},
            {"type": "response.output_item.done", "output_index": i, "item": item},
        ]
    return out


def tool_call_events(items: list[dict], *, response_id: str | None = None) -> list[dict]:
    """A complete streamed response whose only output is the given tool calls."""
    rid = response_id or f"resp_{uuid.uuid4().hex[:12]}"
    return ([{"type": "response.created", "response": {"id": rid, "status": "in_progress", "output": []}}]
            + item_events(items)
            + [{"type": "response.completed", "response": {"id": rid, "status": "completed", "output": list(items)}}])


def idle_response_events(*, response_id: str | None = None) -> list[dict]:
    return tool_call_events(idle_items(), response_id=response_id)


def empty_response_events(*, response_id: str | None = None) -> list[dict]:
    """A completed response with nothing in it. The answer to a tool-result echo the
    client sends after a robot-side tool that needed no reply; it cannot start a loop
    because it carries no tool call for the client to execute."""
    return tool_call_events([], response_id=response_id)


def response_json(output: list[dict], *, response_id: str | None = None, model: str = "familiar") -> dict:
    """A complete non-streaming Responses API body.

    The openai SDK parses this into a Response model, so the envelope fields matter
    even when the caller only times the round trip.
    """
    return {
        "id": response_id or f"resp_{uuid.uuid4().hex[:12]}",
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": model,
        "output": output,
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    }


def idle_response_json(*, response_id: str | None = None, model: str = "familiar") -> dict:
    return response_json([_idle_item()], response_id=response_id, model=model)


def with_instructions_and_tools(req: dict, *, instructions: str, extra_tools: list[dict]) -> dict:
    out = copy.deepcopy(req)
    out["instructions"] = instructions
    have = {t.get("name") for t in out.get("tools") or []}
    out["tools"] = list(out.get("tools") or []) + [t for t in extra_tools if t.get("name") not in have]
    return out


# Text-to-speech reads whatever the model writes. On 2026-11-26 Rocky said aloud
# "(Rocky remains motionless, observing the sudden surge in vocal volume and kinetic
# energy.)" and "Telepathically, I signal my readiness, Brokk."
_PAREN = re.compile(r"\([^()]*\)")
_STARS = re.compile(r"\*+")
# Up to this many words between asterisks is emphasis ("Do *not* open that door") and
# keeps its words; a longer span is a stage direction ("*whirs softly and settles back*").
MAX_EMPHASIS_WORDS = 3
_TELEPATHIC = re.compile(r"^\s*telepathically\b[,.:]?\s*", re.IGNORECASE)
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,!?;:])")
_SPACES = re.compile(r"\s{2,}")


# A closed parenthesis is blanked to this rather than to spaces, so a "*" right next to
# it still has a non-space neighbour ("*whirs (softly)*" closes).
_GAP = "\x00"


def _blank_parens(text: str) -> str:
    """Every closed parenthesis, nested ones included, as _GAP characters of the same
    length, so positions in the text still line up with the original."""
    while True:
        blanked = _PAREN.sub(lambda m: _GAP * len(m.group()), text)
        if blanked == text:
            return text
        text = blanked


def _neighbours(text: str, m: re.Match) -> tuple[str, str]:
    """The characters either side of an asterisk run, a space past either end."""
    return (text[m.start() - 1] if m.start() else " ",
            text[m.end()] if m.end() < len(text) else " ")


def _can_open(text: str, m: re.Match) -> bool:
    """A run opens a span only at the start of a word: no letter or digit before it and
    no space after it. So "2*6", "2d6*2", "5 * 3" and a bullet open nothing."""
    before, after = _neighbours(text, m)
    return not before.isalnum() and not after.isspace()


def _can_close(text: str, m: re.Match) -> bool:
    """A run closes a span only at the end of a word: no space before it and no letter
    or digit after it."""
    before, after = _neighbours(text, m)
    return not before.isspace() and not after.isalnum()


def _unstar(text: str) -> str:
    """Asterisk spans paired left to right, an opener with the next closer after it: a
    short one unwrapped to its words, a longer one dropped. Every other run, and a last
    opener with no closer, is left as it is."""
    out, last, opener = [], 0, None
    for m in _STARS.finditer(text):
        if opener is None:
            opener = m if _can_open(text, m) else None
        elif _can_close(text, m):
            inner = text[opener.end():m.start()]
            out += [text[last:opener.start()], inner if len(inner.split()) <= MAX_EMPHASIS_WORDS else " "]
            last, opener = m.end(), None
    out.append(text[last:])
    return "".join(out)


# A "(" that cannot open a stage direction is masked to this before parentheses pair, so
# it never pairs with a later ")" and the streamed text cleans the same as the whole reply.
_LITERAL = ""


def _mask_literal_parens(text: str, *, final: bool) -> str:
    """Each "(" that is literal as _LITERAL, same length. It is literal when it follows ":"
    or ";" (an emoticon) or is followed by a space; a word after it starts a direction
    ("(I settle back"). A "(" at the very end is undecided while streaming, so it stays and
    holds the text there, and literal at the end of the reply. Only its neighbours decide,
    so a later delta never changes the verdict."""
    chars = list(text)
    for i, ch in enumerate(chars):
        if ch != "(":
            continue
        after = text[i + 1] if i + 1 < len(text) else None
        if (i and text[i - 1] in ":;") or (after is not None and after.isspace()) or (after is None and final):
            chars[i] = _LITERAL
    return "".join(chars)


def clean_spoken(text: str) -> str:
    """The words of a reply that are meant to be heard: parenthesised stage directions
    dropped (nested ones too, and an unclosed one that opens a direction, see
    _mask_literal_parens, to the end of the text), asterisk spans
    of more than MAX_EMPHASIS_WORDS words dropped and shorter ones unwrapped, and a
    leading "Telepathically," dropped. "" when nothing is left."""
    text = _blank_parens(_mask_literal_parens(text, final=True))
    open_paren = text.find("(")
    if open_paren >= 0:
        text = text[:open_paren]
    text = _TELEPATHIC.sub("", _unstar(text).replace(_GAP, " ").replace(_LITERAL, "("))
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return _SPACES.sub(" ", text).strip()


def _safe_end(text: str) -> int:
    """How much of the streamed text clean_spoken can already clean for good: up to the
    first unclosed "(" that opens a direction, an asterisk span still open, or an asterisk run with nothing
    settled after it (the next character, or whether that "(" closes, decides what it
    does). Runs pair by the same rules as in _unstar."""
    blanked = _blank_parens(_mask_literal_parens(text, final=False))
    end = blanked.find("(")
    blanked = blanked if end < 0 else blanked[:end]
    opener = None
    for m in _STARS.finditer(blanked):
        if m.end() == len(blanked):
            return m.start() if opener is None else opener.start()
        if opener is None:
            opener = m if _can_open(blanked, m) else None
        elif _can_close(blanked, m):
            opener = None
    return len(blanked) if opener is None else opener.start()


class SpokenFilter:
    """clean_spoken over streamed deltas. Text after an open "(" or "*" is held until it
    closes, and the start of a reply is held while it could still be "Telepathically",
    so a stage direction split across deltas is still caught."""

    def __init__(self) -> None:
        self.raw = ""
        self.spoken = ""

    def feed(self, delta: str) -> str:
        self.raw += delta
        return self._advance(self.raw[:_safe_end(self.raw)], final=False)

    def flush(self) -> str:
        return self._advance(self.raw, final=True)

    def _advance(self, text: str, *, final: bool) -> str:
        cleaned = clean_spoken(text)
        if not final and not self.spoken and "telepathically".startswith(cleaned.lower()):
            return ""
        if not cleaned.startswith(self.spoken):
            return ""
        new, self.spoken = cleaned[len(self.spoken):], cleaned
        return new


def _frame_event(frame: str) -> dict | None:
    for line in frame.splitlines():
        if line.startswith("data: "):
            try:
                return json.loads(line[6:])
            except json.JSONDecodeError:
                return None
    return None


def clean_spoken_frames(frames: Iterable[str]) -> Iterator[str]:
    """The upstream SSE frames with clean_spoken applied to what will be heard: the text
    deltas (spoken by text-to-speech) and the message item (kept in the client's history).
    A reply with nothing left after cleaning goes out with no text and no message item,
    which speech-to-speech speaks as nothing."""
    filt, last_delta = SpokenFilter(), None

    def finish_text() -> Iterator[str]:
        tail = filt.flush()
        if tail:
            yield sse({**last_delta, "delta": tail})
        if filt.raw.strip() and not filt.spoken:
            log.info("reply was only stage directions, spoken as nothing: %r", filt.raw[:200])

    for frame in frames:
        ev = _frame_event(frame) or {}
        etype = ev.get("type")
        if etype == "response.output_text.delta":
            last_delta = ev
            text = filt.feed(str(ev.get("delta") or ""))
            if text:
                yield sse({**ev, "delta": text})
            continue
        if last_delta is not None:
            yield from finish_text()
            filt, last_delta = SpokenFilter(), None
        item = ev.get("item") or {}
        if etype == "response.output_item.done" and item.get("type") == "message":
            content = [{**p, "text": clean_spoken(p["text"])} if isinstance(p.get("text"), str) else p
                       for p in item.get("content") or [] if isinstance(p, dict)]
            if not any(p.get("text") for p in content):
                continue
            yield sse({**ev, "item": {**item, "content": content}})
            continue
        yield frame
    if last_delta is not None:
        yield from finish_text()
