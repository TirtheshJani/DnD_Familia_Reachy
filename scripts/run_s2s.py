"""Thin runner around speech-to-speech that bounds speculative VAD turns.

In speech-to-speech 1.0.0:
1. VADHandler._should_reopen_current_turn keeps concatenating _speculative_audio_prefix
   indefinitely while a turn is uncommitted, causing O(T^2) Parakeet memory growth
   during rapid table speech.
2. LMOutputProcessor.process never commits speculative_turns when an LLM response
   contains only tool calls (e.g. idle_do_nothing on IGNORE turns) and no TTSInput,
   leaving every IGNORE turn uncommitted forever.
3. Chat.has_pending_tool_calls refuses every later LLM request while any function_call
   lacks its output, with no timeout, so one robot gesture result the app never sends
   silences the familiar until reconnect.
4. One brain request could hold the LLM thread for about a minute: the SDK retried a
   timed-out request twice and nothing bounded a slow stream. The same wrapper logs when
   the first spoken word arrives, for scripts/latency_report.py.
5. A wedged handler leaves its pool unit "stuck" forever while /v1/pool still answers 200,
   so every reconnect gets session_limit_reached. A watchdog thread exits with code 70
   so start_all.sh restarts s2s.
6. Any table talk reopened a turn Rocky was already answering, or cancelled the reply
   (VADHandler reopen and the router's "speech during response" branch). Once a spoken
   reply has started, crosstalk no longer does either; a long interruption or one that
   names Rocky still does (patch_reply_protection).

This wrapper applies surgical runtime guards before launching speech_to_speech.cli.main().
"""
from __future__ import annotations

import functools
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterator

# Run as a script from the s2s venv, so the repo root is not on sys.path by default.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# pool_is_wedged is re-exported here; the wake daemon imports it from familiar_brain.
from familiar_brain.stack_health import DEFAULT_STUCK_EXIT_S, pool_is_wedged  # noqa: E402

logger = logging.getLogger("run_s2s")

DEFAULT_MAX_TURN_AUDIO_S = 30.0
DEFAULT_MAX_TURN_REVISIONS = 8
DEFAULT_LLM_DEADLINE_S = 20.0
KOKORO_VOICE_RE = re.compile(r"^[abefhijpz][fm]_[a-z][a-z0-9_]*$")
# Logged once per brain request at its first spoken word; scripts/latency_report.py reads it.
FIRST_DELTA_RE = re.compile(r"LLM first text delta after (?P<s>[0-9.]+) s")
# Robot-side tools that only move Rocky (robot_profile/familiar/profile.md, app.py
# GESTURE_TOOLS). An unanswered call to one of these must not block later turns.
ROBOT_GESTURE_TOOLS = frozenset({"play_emotion", "stop_emotion", "head_tracking", "move_head", "idle_do_nothing"})
# Where the barge-in thresholds and the persona (for Rocky's name) are read from.
DEFAULT_BRAIN_TOML = Path(_REPO_ROOT) / "config" / "brain.toml"


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def configure_cuda_env() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def configure_espeak_env() -> None:
    """Populate phonemizer/espeak paths from espeakng_loader if installed (no sudo needed)."""
    try:
        import espeakng_loader  # type: ignore[import-not-found]
    except ImportError:
        return
    try:
        lib_path = espeakng_loader.get_library_path()
        data_path = espeakng_loader.get_data_path()
    except Exception:
        return
    if lib_path:
        os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", str(lib_path))
    if data_path:
        os.environ.setdefault("ESPEAK_DATA_PATH", str(data_path))


def patch_vad_handler(
    vad_cls: type[Any],
    *,
    max_turn_audio_s: float | None = None,
    max_turn_revisions: int | None = None,
) -> bool:
    """Bound cumulative speculative audio and reopen count on VADHandler."""
    if getattr(vad_cls._should_reopen_current_turn, "_familiar_runaway_patched", False):
        return False

    orig_should_reopen = vad_cls._should_reopen_current_turn

    @functools.wraps(orig_should_reopen)
    def bounded_should_reopen(self: Any, audio_start_ms: int) -> bool:
        if not orig_should_reopen(self, audio_start_ms):
            return False

        audio_cap_s = (
            max_turn_audio_s
            if max_turn_audio_s is not None
            else float(
                getattr(self, "max_turn_audio_s", None)
                or _env_float("S2S_MAX_TURN_AUDIO_S", DEFAULT_MAX_TURN_AUDIO_S)
            )
        )
        rev_cap = (
            max_turn_revisions
            if max_turn_revisions is not None
            else int(
                getattr(self, "max_turn_revisions", None)
                or _env_int("S2S_MAX_TURN_REVISIONS", DEFAULT_MAX_TURN_REVISIONS)
            )
        )

        prefix = getattr(self, "_speculative_audio_prefix", None)
        sample_rate = getattr(self, "sample_rate", 16000) or 16000
        if prefix is not None and audio_cap_s > 0 and len(prefix) >= int(sample_rate * audio_cap_s):
            logger.info(
                "VAD: capping turn %s (prefix=%.2fs >= %.2fs); starting fresh turn",
                getattr(self, "_current_turn_id", None),
                len(prefix) / sample_rate,
                audio_cap_s,
            )
            return False

        rev = getattr(self, "_current_turn_revision", None)
        if rev is not None and rev_cap > 0 and int(rev) >= rev_cap:
            logger.info(
                "VAD: capping turn %s (revision=%s >= %s); starting fresh turn",
                getattr(self, "_current_turn_id", None),
                rev,
                rev_cap,
            )
            return False

        return True

    bounded_should_reopen._familiar_runaway_patched = True  # type: ignore[attr-defined]
    vad_cls._should_reopen_current_turn = bounded_should_reopen
    return True


def patch_lm_output_processor(lm_proc_cls: type[Any]) -> bool:
    """Commit speculative turns when an EndOfResponse completes with tool calls only."""
    if getattr(lm_proc_cls.process, "_familiar_commit_patched", False):
        return False

    orig_process = lm_proc_cls.process

    @functools.wraps(orig_process)
    def committing_process(self: Any, lm_output: Any) -> Iterator[Any]:
        is_end_of_response = (
            hasattr(lm_output, "error")
            and hasattr(lm_output, "turn_id")
            and hasattr(lm_output, "turn_revision")
            and type(lm_output).__name__ == "EndOfResponse"
        )
        had_tool_calls = bool(getattr(self, "_tool_call_ids", None)) if is_end_of_response else False
        turn_id = getattr(lm_output, "turn_id", None) if is_end_of_response else None
        turn_revision = getattr(lm_output, "turn_revision", None) if is_end_of_response else None

        # Set up by patch_reply_protection on the queue this unit's VAD shares.
        guard = getattr(getattr(self, "text_output_queue", None), "_familiar_reply_guard", None)
        saw_response_done = False
        for item in orig_process(self, lm_output):
            if is_end_of_response and type(item).__name__ == "AssistantResponseDoneEvent":
                saw_response_done = True
            # TTSInput only carries non-empty text of a response that wants audio, so
            # tool-only and empty responses (ignored lines, echoes) never start protection.
            if guard is not None and type(item).__name__ == "TTSInput":
                guard.reply_started(getattr(item, "turn_id", None), getattr(item, "response_key", None))
            yield item

        if is_end_of_response and saw_response_done and had_tool_calls:
            speculative_turns = getattr(self, "speculative_turns", None)
            if speculative_turns is not None:
                speculative_turns.commit(turn_id, turn_revision)

    committing_process._familiar_commit_patched = True  # type: ignore[attr-defined]
    lm_proc_cls.process = committing_process

    orig_session_end = getattr(lm_proc_cls, "on_session_end", None)
    if orig_session_end is not None:
        @functools.wraps(orig_session_end)
        def reply_aware_session_end(self: Any) -> Any:
            # The VAD clears the guard when the session ends, but a reply's first
            # TTSInput can still be released after that and arm it again. This handler
            # sees SESSION_END after every output queued before it.
            guard = getattr(getattr(self, "text_output_queue", None), "_familiar_reply_guard", None)
            if guard is not None:
                guard.clear()
            return orig_session_end(self)

        lm_proc_cls.on_session_end = reply_aware_session_end
    return True


def persona_names(config_path: Path | str) -> tuple[str, ...]:
    """The persona's name and aliases, from the persona file brain.toml names, then the
    lexicon's misheard spellings of them ("Roggy"), which the brain corrects before its
    gate listens. Empty, with a warning, if brain.toml or the persona file is unreadable."""
    try:
        from familiar_brain.config import load_config
        from familiar_brain.persona import load_persona  # needs PyYAML in the s2s venv

        paths = load_config(config_path).paths
        persona = load_persona(Path(_REPO_ROOT, paths.persona))
    except Exception as exc:
        logger.warning("reply protection: no persona names (%s); only long speech can cut a reply off", exc)
        return ()
    names = (persona.name, *persona.aliases)
    try:
        from familiar_brain.lexicon import Lexicon  # stdlib only

        variants = Lexicon.load(Path(_REPO_ROOT, paths.lexicon)).variants
    except Exception as exc:
        logger.warning("reply protection: lexicon unreadable (%s); misheard names will not cut a reply off", exc)
        return names
    lower = {n.lower() for n in names}
    return names + tuple(v for v, canon in variants.items() if canon.lower() in lower and v not in lower)


def _barge_in_thresholds(config_path: Path | str) -> tuple[float, float]:
    """(after_s, min_ms): brain.toml [barge_in], then FAMILIAR_BARGE_IN_AFTER_S / _MIN_MS."""
    from familiar_brain.config import BargeIn, load_config

    try:
        cfg = load_config(config_path).barge_in
    except Exception as exc:
        logger.warning("reply protection: brain.toml unreadable (%s); using default barge-in thresholds", exc)
        cfg = BargeIn()
    return (_env_float("FAMILIAR_BARGE_IN_AFTER_S", cfg.after_s),
            _env_float("FAMILIAR_BARGE_IN_MIN_MS", cfg.min_ms))


class _ReplyGuard:
    """One pipeline unit's protected reply, shared through its text_output_queue by the
    VAD, transcription and LM output threads. It sits in front of the queue's put, so it
    sees every speech start and live transcript before the router does."""

    def __init__(self, queue: Any, events: Any, *, after_s: float, min_ms: float,
                 names: tuple[str, ...]) -> None:
        self._put = queue.put
        self._events = events
        self._after_s = after_s
        self._min_ms = min_ms
        self._name_re = (re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b", re.IGNORECASE)
                         if names else None)
        self._lock = threading.Lock()
        self._turn: str | None = None  # the turn whose spoken reply is protected
        self._key: str | None = None  # its response key; kept after the protection ends
        self._started = 0.0
        self._held: Any = None  # the speech start kept from cancelling the reply

    def reply_started(self, turn_id: str | None, response_key: str | None) -> None:
        with self._lock:
            if turn_id is None or response_key == self._key:
                return
            self._turn, self._key, self._started, self._held = turn_id, response_key, time.monotonic(), None
        logger.info("reply protection: reply to %s started; table talk will not cancel it", turn_id)

    def protects(self, turn_id: str | None) -> bool:
        with self._lock:
            return self._turn is not None and turn_id == self._turn

    def clear(self) -> None:
        with self._lock:
            self._turn, self._held = None, None

    def put(self, item: Any, block: bool = True, timeout: float | None = None) -> None:
        ev = self._events
        barge = None
        with self._lock:
            if self._turn is not None:
                if isinstance(item, ev.SpeechStartedEvent):
                    if item.interrupt_response:
                        item.interrupt_response = False
                        item._familiar_held = True  # patch_held_speech_start keeps it off the wire
                        self._held = item
                        logger.info("reply protection: speech on %s kept from cancelling the reply to %s",
                                    item.turn_id, self._turn)
                elif isinstance(item, (ev.PartialTranscriptionEvent, ev.TranscriptionCompletedEvent)):
                    text = str(getattr(item, "delta", None) or getattr(item, "transcript", "") or "")
                    # Any line but the one being answered (which may well name Rocky): an
                    # earlier held line can finish after a later start was held.
                    if (self._held is not None and item.turn_id != self._turn
                            and self._name_re is not None and self._name_re.search(text)):
                        barge = self._barge_in_locked("it names Rocky")
                    elif (isinstance(item, ev.TranscriptionCompletedEvent) and text.strip()
                          and item.turn_id != self._turn
                          and (self._held is None or item.turn_id == self._held.turn_id)):
                        # The table finished a new line; its own response is never protected.
                        # A held start of other, still running speech keeps its barge-in.
                        self._turn, self._held = None, None
        if barge is not None:
            self._put(barge)
        self._put(item, block, timeout)

    def check_long_speech(self, active_ms: float) -> None:
        with self._lock:
            if (self._held is None or active_ms < self._min_ms
                    or time.monotonic() - self._started < self._after_s):
                return
            barge = self._barge_in_locked(f"{active_ms:.0f} ms of speech")
        self._put(barge)

    def _barge_in_locked(self, why: str) -> Any:
        held = self._held
        logger.info("reply protection: speech on %s cuts off the reply to %s (%s)", held.turn_id, self._turn, why)
        self._turn, self._held = None, None
        # Same turn and revision as the held start, marked reopened so the realtime service
        # reuses that input item; interrupt_response defaults to True, so the router cancels.
        return self._events.SpeechStartedEvent(
            audio_start_ms=held.audio_start_ms, turn_id=held.turn_id,
            turn_revision=held.turn_revision, reopened=True,
        )


def patch_reply_protection(vad_cls: type[Any], router_mod: Any) -> bool:
    """Once Rocky's spoken reply has started, table talk neither reopens that turn nor
    cancels it, until the reply has spoken FAMILIAR_BARGE_IN_AFTER_S and the new speech
    has FAMILIAR_BARGE_IN_MIN_MS of active audio, or its live transcript names Rocky.

    The reply start comes from patch_lm_output_processor. The router honours
    SpeechStartedEvent.interrupt_response (websocket_router.py, the "speech during
    response" branch), so a held start goes out with it False and a barge-in sends the
    start again with it True. router_mod supplies the event classes the router checks.
    patch_held_speech_start keeps the held start's speech_started off the wire.
    """
    if getattr(vad_cls.process, "_familiar_reply_patched", False):
        return False

    after_s, min_ms = _barge_in_thresholds(DEFAULT_BRAIN_TOML)
    names = persona_names(DEFAULT_BRAIN_TOML)
    orig_should_reopen = vad_cls._should_reopen_current_turn
    orig_process = vad_cls.process
    orig_session_end = getattr(vad_cls, "on_session_end", None)

    def guard_of(vad: Any) -> _ReplyGuard | None:
        queue = getattr(vad, "text_output_queue", None)
        if queue is None:
            return None
        guard = getattr(queue, "_familiar_reply_guard", None)
        if guard is None:
            guard = _ReplyGuard(queue, router_mod, after_s=after_s, min_ms=min_ms, names=names)
            queue._familiar_reply_guard = guard
            queue.put = guard.put
        return guard

    @functools.wraps(orig_should_reopen)
    def reply_aware_should_reopen(self: Any, audio_start_ms: int) -> bool:
        guard = guard_of(self)
        if guard is not None and guard.protects(getattr(self, "_current_turn_id", None)):
            return False
        return orig_should_reopen(self, audio_start_ms)

    @functools.wraps(orig_process)
    def reply_aware_process(self: Any, audio_chunk: Any) -> Iterator[Any]:
        guard = guard_of(self)
        yield from orig_process(self, audio_chunk)
        if guard is not None:
            guard.check_long_speech(self._current_active_speech_duration_ms())

    reply_aware_process._familiar_reply_patched = True  # type: ignore[attr-defined]
    vad_cls._should_reopen_current_turn = reply_aware_should_reopen
    vad_cls.process = reply_aware_process

    if orig_session_end is not None:
        @functools.wraps(orig_session_end)
        def reply_aware_session_end(self: Any) -> Any:
            guard = guard_of(self)
            if guard is not None:
                guard.clear()  # the next session numbers its turns from turn_1 again
            return orig_session_end(self)

        vad_cls.on_session_end = reply_aware_session_end
    logger.info("reply protection: barge-in after %.1f s and %.0f ms of speech, or on %s",
                after_s, min_ms, ", ".join(names) or "no names")
    return True


def patch_held_speech_start(audio_handler_cls: type[Any]) -> bool:
    """Keep a held speech start (see _ReplyGuard.put) from reaching the client.

    The realtime AudioHandler answers every SpeechStartedEvent with
    input_audio_buffer.speech_started, and the robot clients treat that as a barge-in:
    they clear the robot's audio buffer and drop the reply's audio until the next
    response.created (reachy_familiar audio_bridge._handle_server_event). So table talk
    would still silence Rocky even though s2s no longer cancels the reply. The input item
    is still started or reused; only that one server event is dropped. The barge-in start
    is not marked, so a real interruption still mutes the client.
    """
    orig = audio_handler_cls.on_speech_started
    if getattr(orig, "_familiar_held_patched", False):
        return False

    @functools.wraps(orig)
    def quiet_held_start(self: Any, conn_id: str, event: Any) -> list[Any]:
        events = orig(self, conn_id, event)
        if not getattr(event, "_familiar_held", False):
            return events
        logger.info("reply protection: speech_started for %s not sent; the reply keeps playing",
                    getattr(event, "turn_id", None))
        return [e for e in events if getattr(e, "type", None) != "input_audio_buffer.speech_started"]

    quiet_held_start._familiar_held_patched = True  # type: ignore[attr-defined]
    audio_handler_cls.on_speech_started = quiet_held_start
    return True


def patch_chat_pending_tools(chat_cls: type[Any]) -> bool:
    """Let later turns generate while only robot gesture calls await their output.

    Chat.has_pending_tool_calls is the gate every LLM request and response.create checks.
    A gesture needs no reply and the app may never send its result, so it must not hold
    the conversation. Its late output is still accepted by append_tool_output.
    The brain's own silent look (a camera call with SILENT_LOOK_ARGS) does not block
    either: the brain answers its frame with nothing, and s2s refuses (drops, not delays)
    a line said while a call blocks. A late frame's response.create during a reply gets
    conversation_already_has_active_response and leaves the reply alone.
    """
    if getattr(chat_cls.has_pending_tool_calls, "_familiar_pending_patched", False):
        return False

    from familiar_brain.responses_api import CAMERA_TOOL, SILENT_LOOK_ARGS

    def is_silent_look(fc: Any) -> bool:
        if getattr(fc, "name", None) != CAMERA_TOOL:
            return False
        try:
            return json.loads(getattr(fc, "arguments", None) or "{}") == SILENT_LOOK_ARGS
        except (TypeError, ValueError):
            return False

    orig_has_pending = chat_cls.has_pending_tool_calls

    @functools.wraps(orig_has_pending)
    def has_blocking_pending_tool_calls(self: Any) -> bool:
        with self._lock:
            return any(
                getattr(fc, "name", None) not in ROBOT_GESTURE_TOOLS and not is_silent_look(fc)
                for fc in self._pending_tool_calls.values()
            )

    has_blocking_pending_tool_calls._familiar_pending_patched = True  # type: ignore[attr-defined]
    chat_cls.has_pending_tool_calls = has_blocking_pending_tool_calls
    return True


def patch_responses_request(lm_cls: type[Any]) -> bool:
    """Bound one brain request: no SDK retries, and a total deadline on the stream.

    Each retry cost another httpx read timeout, and nothing could interrupt a slow stream,
    so one turn held the LLM thread for about a minute. At the deadline the stream is
    closed and httpx.ReadTimeout raised, which s2s's _generate already turns into its
    fallback reply and an EndOfResponse.
    """
    if getattr(lm_cls._request, "_familiar_deadline_patched", False):
        return False

    orig_request = lm_cls._request
    orig_iter = lm_cls._iter_stream_events

    @functools.wraps(orig_request)
    def no_retry_request(self: Any, api_input: Any, optional_kwargs: dict[str, Any]) -> Any:
        if self.client.max_retries != 0:
            self.client = self.client.with_options(max_retries=0)
        return orig_request(self, api_input, optional_kwargs)

    @functools.wraps(orig_iter)
    def deadline_iter(self: Any, api_response: Any) -> Iterator[Any]:
        import httpx

        deadline_s = _env_float("FAMILIAR_LLM_DEADLINE_S", DEFAULT_LLM_DEADLINE_S)
        expired = threading.Event()
        lock = threading.Lock()
        finished = False

        def expire() -> None:
            with lock:  # never close a stream this generator has already let go of
                if finished:
                    return
                expired.set()
            logger.warning("LLM stream passed its %.1fs deadline; closing it", deadline_s)
            api_response.close()

        timer = threading.Timer(deadline_s, expire)
        timer.daemon = True
        timer.start()
        started = time.perf_counter()
        first_delta = True
        try:
            for event in orig_iter(self, api_response):
                if expired.is_set():
                    break
                # s2s's own TextDelta provider event, matched by name so this file imports
                # nothing from speech_to_speech at load time.
                if first_delta and type(event).__name__ == "TextDelta" and getattr(event, "text", ""):
                    first_delta = False
                    logger.info("LLM first text delta after %.3f s", time.perf_counter() - started)
                yield event
        except Exception as exc:
            if expired.is_set():
                raise httpx.ReadTimeout(f"LLM stream passed its {deadline_s:.1f}s deadline") from exc
            raise
        finally:
            with lock:
                finished = True
            timer.cancel()
        if expired.is_set():
            raise httpx.ReadTimeout(f"LLM stream passed its {deadline_s:.1f}s deadline")

    no_retry_request._familiar_deadline_patched = True  # type: ignore[attr-defined]
    lm_cls._request = no_retry_request
    lm_cls._iter_stream_events = deadline_iter
    return True


def is_valid_kokoro_voice(voice: str | None) -> bool:
    return bool(voice and KOKORO_VOICE_RE.match(voice.strip()))


def _read_override_voice() -> str | None:
    """Read live Kokoro voice override written by POST /api/voice (data/voice.json)."""
    voice_file = os.environ.get("FAMILIAR_VOICE_FILE", "data/voice.json")
    try:
        import json
        from pathlib import Path

        p = Path(voice_file)
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        v = data.get("voice") if isinstance(data, dict) else None
        if is_valid_kokoro_voice(v):
            return str(v).strip()
    except Exception:
        return None
    return None


def patch_kokoro_voice_guard(kokoro_cls: type[Any]) -> bool:
    """Prevent non-Kokoro Realtime session voice overrides (e.g. 'Aiden') from crashing KPipeline,
    and honor live Kokoro voice changes written to data/voice.json without restarting s2s."""
    patched = False
    for attr in ("_process_kokoro", "_process_mlx"):
        orig_fn = getattr(kokoro_cls, attr, None)
        if orig_fn is None or getattr(orig_fn, "_familiar_voice_guard_patched", False):
            continue

        @functools.wraps(orig_fn)
        def guarded(self: Any, llm_sentence: str, language_code: str | None = None, _orig: Any = orig_fn) -> Iterator[Any]:
            override = _read_override_voice()
            if override:
                self.voice = override
                # Kokoro voice prefix ('a' American, 'b' British) selects language pipeline.
                if override[0] in ("a", "b") and language_code is None:
                    language_code = override[0]
            current_voice = getattr(self, "voice", None)
            if not is_valid_kokoro_voice(current_voice):
                fallback = getattr(self, "_initial_voice", None)
                if not is_valid_kokoro_voice(fallback):
                    fallback = "bm_fable"
                logger.warning(
                    "Kokoro: ignoring non-Kokoro session voice %r; keeping %r",
                    current_voice,
                    fallback,
                )
                self.voice = fallback
            yield from _orig(self, llm_sentence, language_code)

        guarded._familiar_voice_guard_patched = True  # type: ignore[attr-defined]
        setattr(kokoro_cls, attr, guarded)
        patched = True
    return patched


def apply_s2s_patches(
    *,
    max_turn_audio_s: float | None = None,
    max_turn_revisions: int | None = None,
) -> None:
    from speech_to_speech.LLM.chat import Chat  # type: ignore[import-not-found]
    from speech_to_speech.LLM.lm_output_processor import LMOutputProcessor  # type: ignore[import-not-found]
    from speech_to_speech.LLM.responses_api_language_model import ResponsesApiModelHandler  # type: ignore[import-not-found]
    from speech_to_speech.TTS.kokoro_handler import KokoroTTSHandler  # type: ignore[import-not-found]
    from speech_to_speech.VAD.vad_handler import VADHandler  # type: ignore[import-not-found]
    from speech_to_speech.api.openai_realtime import websocket_router  # type: ignore[import-not-found]
    from speech_to_speech.api.openai_realtime.handlers.audio import AudioHandler  # type: ignore[import-not-found]

    patch_vad_handler(
        VADHandler,
        max_turn_audio_s=max_turn_audio_s,
        max_turn_revisions=max_turn_revisions,
    )
    patch_reply_protection(VADHandler, websocket_router)
    patch_held_speech_start(AudioHandler)  # before RealtimeService binds on_speech_started
    patch_lm_output_processor(LMOutputProcessor)
    patch_chat_pending_tools(Chat)
    patch_responses_request(ResponsesApiModelHandler)
    patch_kokoro_voice_guard(KokoroTTSHandler)


WEDGED_EXIT_CODE = 70
POOL_POLL_INTERVAL_S = 5.0


def pool_wedged_now(url: str, max_drain_s: float, timeout_s: float = POOL_POLL_INTERVAL_S) -> bool:
    """One /v1/pool poll. Unreachable (models still loading) counts as not wedged."""
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            pool = json.load(resp)
    except OSError:
        return False
    except ValueError as exc:
        logger.warning("pool watchdog: /v1/pool returned bad JSON: %s", exc)
        return False
    if pool_is_wedged(pool, max_drain_s):
        logger.warning("pool watchdog: s2s pool is wedged: %s", pool.get("units") if isinstance(pool, dict) else pool)
        return True
    return False


def watch_pool(
    url: str,
    *,
    max_drain_s: float,
    interval_s: float = POOL_POLL_INTERVAL_S,
    exit_fn: Callable[[int], Any] = os._exit,
) -> None:
    while True:
        time.sleep(interval_s)
        try:
            wedged = pool_wedged_now(url, max_drain_s, timeout_s=interval_s)
        except Exception:
            # e.g. http.client.IncompleteRead; the watchdog must outlive any one bad poll.
            logger.warning("pool watchdog: poll failed", exc_info=True)
            continue
        if wedged:
            logger.warning("pool watchdog: exiting with code %d so start_all.sh restarts s2s", WEDGED_EXIT_CODE)
            # os._exit skips logging's flush at exit, so flush the WARNING into s2s.log first.
            for handler in logging.getLogger().handlers:
                handler.flush()
            sys.stderr.flush()
            exit_fn(WEDGED_EXIT_CODE)


def _serve_port(args: list[str]) -> int:
    for i, arg in enumerate(args):
        if arg == "--port" and i + 1 < len(args):
            return int(args[i + 1])
        if arg.startswith("--port="):
            return int(arg.split("=", 1)[1])
    return 8765  # speech_to_speech realtime server default


def start_pool_watchdog(args: list[str]) -> threading.Thread:
    url = f"http://127.0.0.1:{_serve_port(args)}/v1/pool"
    max_drain_s = _env_float("S2S_STUCK_EXIT_S", DEFAULT_STUCK_EXIT_S)
    thread = threading.Thread(
        target=watch_pool, args=(url,), kwargs={"max_drain_s": max_drain_s}, daemon=True, name="pool-watchdog"
    )
    thread.start()
    return thread


def main(argv: list[str] | None = None) -> int:
    configure_cuda_env()
    configure_espeak_env()
    apply_s2s_patches()
    start_pool_watchdog(list(sys.argv[1:] if argv is None else argv))

    from speech_to_speech.cli import main as s2s_main  # type: ignore[import-not-found]

    if argv is not None:
        sys.argv = [sys.argv[0], *argv]
    result = s2s_main()
    return int(result) if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
