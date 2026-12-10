from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_s2s


class _FakeSpeculativeTurns:
    def __init__(self) -> None:
        self.commits: list[tuple[str | None, int | None]] = []

    def commit(self, turn_id: str | None, revision: int | None) -> None:
        self.commits.append((turn_id, revision))


def _make_vad_cls(orig_result: bool = True):
    class FakeVAD:
        sample_rate = 16000

        def __init__(self, prefix_samples: int = 0, revision: int = 0) -> None:
            self._current_turn_id = "turn_1"
            self._current_turn_revision = revision
            self._speculative_audio_prefix = (
                np.zeros(prefix_samples, dtype=np.float32) if prefix_samples > 0 else None
            )

        def _should_reopen_current_turn(self, audio_start_ms: int) -> bool:
            return orig_result

    return FakeVAD


def test_patch_vad_handler_caps_audio_and_revisions_idempotently(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("S2S_MAX_TURN_AUDIO_S", "30")
    monkeypatch.setenv("S2S_MAX_TURN_REVISIONS", "8")
    FakeVAD = _make_vad_cls(orig_result=True)

    assert run_s2s.patch_vad_handler(FakeVAD) is True
    assert run_s2s.patch_vad_handler(FakeVAD) is False

    # Under both caps -> allowed
    ok = FakeVAD(prefix_samples=16000 * 10, revision=2)
    assert ok._should_reopen_current_turn(1000) is True

    # At audio cap (30s) -> rejected
    at_audio_cap = FakeVAD(prefix_samples=16000 * 30, revision=1)
    assert at_audio_cap._should_reopen_current_turn(1000) is False

    # At revision cap (8) -> rejected
    at_rev_cap = FakeVAD(prefix_samples=16000 * 5, revision=8)
    assert at_rev_cap._should_reopen_current_turn(1000) is False


def test_patch_vad_handler_respects_original_false() -> None:
    FakeVAD = _make_vad_cls(orig_result=False)
    assert run_s2s.patch_vad_handler(FakeVAD, max_turn_audio_s=30.0, max_turn_revisions=8) is True
    inst = FakeVAD(prefix_samples=16000, revision=0)
    assert inst._should_reopen_current_turn(500) is False


def test_patch_lm_output_processor_commits_tool_only_end_of_response() -> None:
    class EndOfResponse:
        def __init__(self, turn_id: str, turn_revision: int, error: str | None = None) -> None:
            self.turn_id = turn_id
            self.turn_revision = turn_revision
            self.error = error

    class AssistantResponseDoneEvent:
        pass

    class ResponseFailedEvent:
        pass

    class FakeLMOutputProcessor:
        def __init__(self, *, succeed: bool = True, stale: bool = False) -> None:
            self.speculative_turns = _FakeSpeculativeTurns()
            self._tool_call_ids: list[str] = []
            self._succeed = succeed
            self._stale = stale

        def process(self, lm_output):
            if self._stale:
                self._tool_call_ids = []
                yield EndOfResponse(lm_output.turn_id, lm_output.turn_revision)
                return
            if self._succeed:
                yield AssistantResponseDoneEvent()
            else:
                yield ResponseFailedEvent()
            yield lm_output
            self._tool_call_ids = []

    assert run_s2s.patch_lm_output_processor(FakeLMOutputProcessor) is True
    assert run_s2s.patch_lm_output_processor(FakeLMOutputProcessor) is False

    # Tool-only IGNORE response -> commits after AssistantResponseDoneEvent even though _reset cleared _tool_call_ids
    proc = FakeLMOutputProcessor(succeed=True)
    proc._tool_call_ids = ["call_idle_1"]
    items = list(proc.process(EndOfResponse("turn_9", 2)))
    assert len(items) == 2
    assert proc.speculative_turns.commits == [("turn_9", 2)]

    # Stale turn -> no commit
    stale_proc = FakeLMOutputProcessor(stale=True)
    stale_proc._tool_call_ids = ["call_idle_2"]
    list(stale_proc.process(EndOfResponse("turn_9", 1)))
    assert stale_proc.speculative_turns.commits == []

    # Errored turn -> no commit
    err_proc = FakeLMOutputProcessor(succeed=False)
    err_proc._tool_call_ids = ["call_idle_3"]
    list(err_proc.process(EndOfResponse("turn_9", 3, error="boom")))
    assert err_proc.speculative_turns.commits == []

    # Non-tool turn -> LMOutputProcessor patch does not double-commit
    plain_proc = FakeLMOutputProcessor(succeed=True)
    plain_proc._tool_call_ids = []
    list(plain_proc.process(EndOfResponse("turn_10", 0)))
    assert plain_proc.speculative_turns.commits == []


def test_configure_cuda_env_sets_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    run_s2s.configure_cuda_env()
    assert run_s2s.os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    run_s2s.configure_cuda_env()
    assert run_s2s.os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:128"


def test_patch_kokoro_voice_guard_blocks_invalid_override(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAMILIAR_VOICE_FILE", str(tmp_path / "voice.json"))
    class FakeKokoro:
        def __init__(self) -> None:
            self._initial_voice = "bm_fable"
            self.voice = "bm_fable"
            self.seen_voices: list[str] = []

        def _process_kokoro(self, llm_sentence: str, language_code=None):
            self.seen_voices.append(self.voice)
            yield llm_sentence

    assert run_s2s.patch_kokoro_voice_guard(FakeKokoro) is True
    assert run_s2s.patch_kokoro_voice_guard(FakeKokoro) is False

    k = FakeKokoro()
    k.voice = "Aiden"  # invalid Kokoro voice override from Realtime session
    list(k._process_kokoro("Hello"))
    assert k.voice == "bm_fable"
    assert k.seen_voices == ["bm_fable"]

    k.voice = "bm_george"  # valid Kokoro voice override allowed
    list(k._process_kokoro("Hello again"))
    assert k.seen_voices[-1] == "bm_george"


@pytest.mark.skipif(
    importlib.util.find_spec("speech_to_speech") is None,
    reason="speech_to_speech package only installed in WSL2 s2s venv",
)
def test_real_s2s_vad_and_lm_processor_bound_continuous_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    from queue import Queue
    from openai.types.responses.response_function_tool_call import ResponseFunctionToolCall
    from speech_to_speech.LLM.lm_output_processor import LMOutputProcessor
    from speech_to_speech.pipeline.messages import AssistantToolCallPart, EndOfResponse, LLMResponseChunk
    from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
    from speech_to_speech.TTS.kokoro_handler import KokoroTTSHandler
    from speech_to_speech.VAD.vad_handler import VADHandler

    monkeypatch.setenv("S2S_MAX_TURN_AUDIO_S", "30")
    monkeypatch.setenv("S2S_MAX_TURN_REVISIONS", "8")
    run_s2s.apply_s2s_patches(max_turn_audio_s=30.0, max_turn_revisions=8)

    tracker = SpeculativeTurnTracker()
    vad = VADHandler.__new__(VADHandler)
    vad.sample_rate = 16000
    vad.speculative_turns = tracker
    vad.unanswered_reopen_ms = 1500
    vad.speculative_reopen_ms = 1200
    vad.streaming_stt_sink = None
    vad._pending_reopen_candidate = None
    vad._speech_started_emitted = False
    vad._current_turn_id = None
    vad._current_turn_revision = None
    vad._last_final_audio_ms = None
    vad._speculative_audio_prefix = None
    vad._speculative_raw_audio_prefix = None
    vad._turn_counter = 0

    # Simulate 24 consecutive 5s segments separated by 300ms pauses (120s total speech)
    # without any assistant commit: turns MUST split so prefix never exceeds 30s!
    turn_ids: list[str] = []
    max_prefix_s = 0.0
    t_ms = 0
    for _ in range(24):
        seg = np.zeros(16000 * 5, dtype=np.float32)
        turn_id, rev, _reopened = vad._ensure_turn_for_speech_start(t_ms)
        combined = vad._combined_turn_audio(seg)
        max_prefix_s = max(max_prefix_s, len(combined) / 16000.0)
        vad._speculative_audio_prefix = combined
        vad._last_final_audio_ms = t_ms + 5000
        vad._speech_started_emitted = False
        turn_ids.append(turn_id)
        t_ms += 5300  # 300ms pause < unanswered_reopen_ms

    assert max_prefix_s <= 35.0
    assert len(set(turn_ids)) >= 4

    # Verify LMOutputProcessor commits tool-only IGNORE turns cleanly
    proc = LMOutputProcessor(stop_event=SimpleNamespace(is_set=lambda: False), queue_in=Queue(), queue_out=Queue())
    proc.setup(speculative_turns=tracker, text_output_queue=Queue())
    tracker.observe("turn_ignore", 0)
    chunk = LLMResponseChunk(
        parts=[
            AssistantToolCallPart(
                tool=ResponseFunctionToolCall(
                    call_id="call_1",
                    name="idle_do_nothing",
                    arguments="{}",
                    type="function_call",
                )
            )
        ],
        turn_id="turn_ignore",
        turn_revision=0,
    )
    list(proc.process(chunk))
    list(proc.process(EndOfResponse(turn_id="turn_ignore", turn_revision=0)))
    assert tracker.is_committed("turn_ignore", 0) is True
    assert getattr(KokoroTTSHandler._process_kokoro, "_familiar_voice_guard_patched", False) is True


@pytest.mark.skipif(
    importlib.util.find_spec("speech_to_speech") is None,
    reason="speech_to_speech package only installed in WSL2 s2s venv",
)
def test_unanswered_gesture_call_does_not_block_next_turn() -> None:
    from openai.types.realtime.conversation_item import (
        RealtimeConversationItemFunctionCall,
        RealtimeConversationItemFunctionCallOutput,
        RealtimeConversationItemUserMessage,
    )
    from speech_to_speech.LLM.chat import Chat

    run_s2s.apply_s2s_patches()

    def user(text: str) -> RealtimeConversationItemUserMessage:
        return RealtimeConversationItemUserMessage(
            type="message", role="user", content=[{"type": "input_text", "text": text}]
        )

    def call(name: str, call_id: str) -> RealtimeConversationItemFunctionCall:
        return RealtimeConversationItemFunctionCall(
            type="function_call", name=name, call_id=call_id, arguments="{}"
        )

    chat = Chat(size=10)
    chat.add_item(user("Rocky, the dragon is here"))
    # The pipeline records an LLM-emitted call this way (language_model.py).
    chat.add_ordered_function_call(call("play_emotion", "call_x"))
    chat.add_item(user("Rocky, what do we do"))
    assert chat.has_pending_tool_calls() is False
    # The realtime handler checks a copy of the chat before response.create.
    assert chat.copy(deep=True).has_pending_tool_calls() is False

    blocked = Chat(size=10)
    blocked.add_item(user("Rocky, look at this"))
    blocked.add_ordered_function_call(call("camera", "call_cam"))
    assert blocked.has_pending_tool_calls() is True

    # The brain's own silent look (familiar_brain/app.py) does not hold a real turn.
    look = Chat(size=10)
    look.add_item(user("pass the dice"))
    look.add_ordered_function_call(RealtimeConversationItemFunctionCall(
        type="function_call", name="camera", call_id="call_look",
        arguments='{"question":"silent look: who is at the table"}'))
    look.add_item(user("Rocky, what do I roll?"))
    assert look.has_pending_tool_calls() is False
    assert look.copy(deep=True).has_pending_tool_calls() is False

    # The app's late result for the gesture is still accepted.
    chat.add_item(
        RealtimeConversationItemFunctionCallOutput(
            type="function_call_output", call_id="call_x", output='{"status":"ok"}'
        )
    )
    assert chat.has_pending_tool_calls() is False


def test_silent_look_camera_call_does_not_block_but_a_real_camera_call_does() -> None:
    """The brain's own camera call (SILENT_LOOK_ARGS) is answered with nothing, so a line
    said while its frame is out must still be generated; s2s would drop it, not delay it.
    A camera call Gemma made still blocks: the reply needs its frame."""
    import json
    import threading

    from familiar_brain.responses_api import SILENT_LOOK_ARGS

    class FakeChat:
        def __init__(self, *calls: tuple[str, str]) -> None:
            self._lock = threading.RLock()
            self._pending_tool_calls = {
                f"call_{i}": SimpleNamespace(name=name, arguments=args) for i, (name, args) in enumerate(calls)
            }

        def has_pending_tool_calls(self) -> bool:
            with self._lock:
                return bool(self._pending_tool_calls)

    run_s2s.patch_chat_pending_tools(FakeChat)
    look = json.dumps(SILENT_LOOK_ARGS)
    assert FakeChat(("camera", look)).has_pending_tool_calls() is False
    assert FakeChat(("camera", json.dumps(SILENT_LOOK_ARGS, separators=(",", ":"))),
                    ("idle_do_nothing", "{}")).has_pending_tool_calls() is False
    assert FakeChat(("camera", '{"question":"what is on the table"}')).has_pending_tool_calls() is True
    assert FakeChat(("camera", "not json")).has_pending_tool_calls() is True
    assert FakeChat(("camera", look), ("camera", "{}")).has_pending_tool_calls() is True
    assert FakeChat(("lookup_rule", look)).has_pending_tool_calls() is True

@pytest.mark.skipif(
    importlib.util.find_spec("speech_to_speech") is None,
    reason="speech_to_speech package only installed in WSL2 s2s venv",
)
def test_llm_stream_has_total_deadline_and_no_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import httpx
    from speech_to_speech.LLM.responses_api_language_model import ResponsesApiModelHandler

    posts: list[str] = []
    fail_status: list[int] = []
    stop = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if not body.get("stream"):  # setup()'s warmup probe
                out = json.dumps({"id": "resp_w", "object": "response", "status": "completed",
                                  "created_at": 0, "model": "familiar", "output": []}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            posts.append(self.path)
            if fail_status:
                self.send_response(fail_status[0])
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            n = 0
            while not stop.is_set():
                ev = {"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0,
                      "content_index": 0, "sequence_number": n, "delta": "and on ", "logprobs": []}
                try:
                    self.wfile.write(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
                except OSError:
                    return
                n += 1
                stop.wait(0.5)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("FAMILIAR_LLM_DEADLINE_S", "1.5")
    run_s2s.apply_s2s_patches()
    handler = ResponsesApiModelHandler.__new__(ResponsesApiModelHandler)
    handler.setup(model_name="familiar", base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                  api_key="none", stream=True, request_timeout_s=5.0)
    api_input = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Rocky?"}]}]
    try:
        start = time.monotonic()
        api_response = handler._request(api_input, {})
        with pytest.raises(httpx.ReadTimeout):
            for _ in handler._iter_stream_events(api_response):
                assert time.monotonic() - start < 3.0, "the stream ran past its deadline"
        assert time.monotonic() - start < 3.0
        assert len(posts) == 1

        # A failed request is not sent again: each SDK retry used to cost another read timeout.
        fail_status.append(500)
        with pytest.raises(Exception):
            handler._request(api_input, {})
        assert len(posts) == 2
    finally:
        stop.set()
        server.shutdown()
        server.server_close()


def test_pool_is_wedged_flags_stuck_and_long_drain() -> None:
    def pool(*units: dict) -> dict:
        return {"size": len(units), "in_use": len(units), "units": list(units)}

    # Field names match the installed s2s 1.0.0 /v1/pool handler (websocket_router.py).
    assert run_s2s.pool_is_wedged(pool({"index": 0, "state": "stuck", "draining_for_s": 200.0, "stuck_for_s": 20.0}), 45) is True
    assert run_s2s.pool_is_wedged(pool({"index": 0, "state": "draining", "draining_for_s": 60.0}), 45) is True
    assert run_s2s.pool_is_wedged(pool({"index": 0, "state": "draining", "draining_for_s": 3.0}), 45) is False
    assert run_s2s.pool_is_wedged(pool({"index": 0, "state": "idle", "session_id": None}), 45) is False
    assert run_s2s.pool_is_wedged(pool({"index": 0, "state": "active", "session_id": "s"}), 45) is False
    assert run_s2s.pool_is_wedged({}, 45) is False


def test_pool_watchdog_exits_70_when_wedged_but_not_while_s2s_loads() -> None:
    import json
    import socket
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    # Nothing listening yet (models still loading): connection refused is not a wedge.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        closed_port = s.getsockname()[1]
    assert run_s2s.pool_wedged_now(f"http://127.0.0.1:{closed_port}/v1/pool", 45.0, timeout_s=1.0) is False

    body = json.dumps({"size": 1, "in_use": 1, "units": [{"index": 0, "state": "stuck", "session_id": "s",
                                                           "draining_for_s": 200.0, "stuck_for_s": 20.0}]}).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    codes: list[int] = []

    def fake_exit(code: int) -> None:
        codes.append(code)
        raise SystemExit(code)

    try:
        with pytest.raises(SystemExit):
            run_s2s.watch_pool(f"http://127.0.0.1:{server.server_address[1]}/v1/pool",
                               max_drain_s=45.0, interval_s=0.05, exit_fn=fake_exit)
        assert codes == [70]
    finally:
        server.shutdown()
        server.server_close()


def test_pool_is_wedged_tolerates_odd_pool_bodies() -> None:
    for odd in (None, [], "x", {"units": None}, {"units": ["x", None]},
                {"units": [{"state": "draining", "draining_for_s": "soon"}]}):
        assert run_s2s.pool_is_wedged(odd, 45.0) is False  # type: ignore[arg-type]


def test_pool_watchdog_keeps_running_after_a_poll_error(monkeypatch, caplog) -> None:
    calls: list[int] = []

    def flaky(url: str, max_drain_s: float, timeout_s: float = 5.0) -> bool:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("IncompleteRead")
        return True

    codes: list[int] = []

    def fake_exit(code: int) -> None:
        codes.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(run_s2s, "pool_wedged_now", flaky)
    with caplog.at_level("WARNING"), pytest.raises(SystemExit):
        run_s2s.watch_pool("http://127.0.0.1:9/v1/pool", max_drain_s=45.0, interval_s=0.01, exit_fn=fake_exit)
    assert codes == [run_s2s.WEDGED_EXIT_CODE]
    assert any("poll failed" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")


def test_first_text_delta_is_logged_once_per_stream(caplog: pytest.LogCaptureFixture) -> None:
    """latency_report.py reads this line: the first word the brain sent, on s2s's own clock."""

    # The shapes ResponsesApiModelHandler._iter_stream_events yields in speech_to_speech
    # 1.0.0 (LLM/base_openai_compatible_language_model.py): its own provider events, not
    # the SDK's response.* events.
    class TextDelta:
        def __init__(self, text: str) -> None:
            self.text = text

    class ToolCall:
        item = None

    class FakeLM:
        client = SimpleNamespace(max_retries=0)

        def _request(self, api_input: object, optional_kwargs: dict) -> object:
            return SimpleNamespace(close=lambda: None)

        def _iter_stream_events(self, api_response: object):
            yield ToolCall()  # a preface gesture
            yield TextDelta("")
            yield TextDelta("Yes")
            yield TextDelta(", master.")

    run_s2s.patch_responses_request(FakeLM)
    caplog.set_level("INFO", logger="run_s2s")
    lm = FakeLM()
    for _ in range(2):  # two requests, one line each
        assert len(list(lm._iter_stream_events(lm._request([], {})))) == 4
    lines = [r.getMessage() for r in caplog.records if "first text delta" in r.getMessage()]
    assert len(lines) == 2 and all(run_s2s.FIRST_DELTA_RE.search(m) for m in lines)


# Reply protection (Task 8). Stand-ins for the three event classes the realtime router
# imports (speech_to_speech/pipeline/events.py), with the fields the patch reads.
class _SpeechStartedEvent:
    def __init__(self, audio_start_ms: int = 0, turn_id: str | None = None, turn_revision: int | None = None,
                 reopened: bool = False, interrupt_response: bool = True) -> None:
        self.audio_start_ms = audio_start_ms
        self.turn_id = turn_id
        self.turn_revision = turn_revision
        self.reopened = reopened
        self.interrupt_response = interrupt_response


class _PartialTranscriptionEvent:
    def __init__(self, delta: str, turn_id: str | None = None, turn_revision: int | None = None) -> None:
        self.delta = delta
        self.turn_id = turn_id
        self.turn_revision = turn_revision


class _TranscriptionCompletedEvent:
    def __init__(self, transcript: str, turn_id: str | None = None, turn_revision: int | None = None) -> None:
        self.transcript = transcript
        self.turn_id = turn_id
        self.turn_revision = turn_revision


_ROUTER = SimpleNamespace(
    SpeechStartedEvent=_SpeechStartedEvent,
    PartialTranscriptionEvent=_PartialTranscriptionEvent,
    TranscriptionCompletedEvent=_TranscriptionCompletedEvent,
)


class TTSInput:  # matched by class name, like EndOfResponse above
    def __init__(self, text: str, turn_id: str, response_key: str) -> None:
        self.text = text
        self.turn_id = turn_id
        self.response_key = response_key


class AssistantOutputEvent:
    def __init__(self, turn_id: str, response_key: str) -> None:
        self.turn_id = turn_id
        self.response_key = response_key


def _make_reply_vad_cls():
    """The VAD as the reply patch sees it: a speech start reopens the current turn when
    _should_reopen_current_turn allows it (an uncommitted turn inside its grace), or starts
    the next turn, then puts a SpeechStartedEvent on the queue (vad_handler.py:334, 657)."""

    class FakeVAD:
        def __init__(self, queue) -> None:
            self.text_output_queue = queue
            self._current_turn_id = "turn_1"
            self._current_turn_revision = 0
            self._turn_counter = 1
            self.active_ms = 0.0

        def _should_reopen_current_turn(self, audio_start_ms: int) -> bool:
            return True

        def _current_active_speech_duration_ms(self) -> float:
            return self.active_ms

        def process(self, chunk: dict):
            self.active_ms = chunk.get("active_ms", self.active_ms)
            if chunk.get("start"):
                reopened = self._should_reopen_current_turn(1000)
                if reopened:
                    self._current_turn_revision += 1
                else:
                    self._turn_counter += 1
                    self._current_turn_id = f"turn_{self._turn_counter}"
                    self._current_turn_revision = 0
                self.text_output_queue.put(_SpeechStartedEvent(
                    audio_start_ms=1000, turn_id=self._current_turn_id,
                    turn_revision=self._current_turn_revision, reopened=reopened))
            yield from ()

        def on_session_end(self) -> None:
            self._current_turn_id = None

    return FakeVAD


def _make_reply_lm_cls():
    class FakeLMOutputProcessor:
        def __init__(self, queue) -> None:
            self.text_output_queue = queue
            self.speculative_turns = _FakeSpeculativeTurns()
            self._tool_call_ids: list[str] = []

        def process(self, items):
            yield from items

        def on_session_end(self) -> None:
            pass

    return FakeLMOutputProcessor


@pytest.fixture
def reply_stack(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """A patched VAD and LM output processor sharing one text_output_queue, reading the
    persona named by a brain.toml like the real one."""
    import queue as queue_mod
    import re
    from pathlib import Path

    persona = tmp_path / "persona.yaml"
    persona.write_text("name: Rocky\naliases: [rocky, rocki]\n", encoding="utf-8")
    lexicon = tmp_path / "lexicon.tsv"
    lexicon.write_text("Rocky\tRockie|Rocki|Roggy\nBrokk\tBrock\n", encoding="utf-8")
    real = (Path(run_s2s._REPO_ROOT) / "config" / "brain.toml").read_text(encoding="utf-8")
    real = re.sub(r'(?m)^persona = ".*"$', f'persona = "{persona.as_posix()}"', real)
    real = re.sub(r'(?m)^lexicon = ".*"$', f'lexicon = "{lexicon.as_posix()}"', real)
    toml = tmp_path / "brain.toml"
    toml.write_text(real, encoding="utf-8")
    monkeypatch.setattr(run_s2s, "DEFAULT_BRAIN_TOML", toml, raising=False)
    monkeypatch.delenv("FAMILIAR_BARGE_IN_AFTER_S", raising=False)
    monkeypatch.delenv("FAMILIAR_BARGE_IN_MIN_MS", raising=False)

    def build():
        VAD, LM = _make_reply_vad_cls(), _make_reply_lm_cls()
        assert run_s2s.patch_reply_protection(VAD, _ROUTER) is True
        assert run_s2s.patch_reply_protection(VAD, _ROUTER) is False
        run_s2s.patch_lm_output_processor(LM)
        q = queue_mod.Queue()
        vad, lm = VAD(q), LM(q)
        list(vad.process({}))  # the VAD runs from session start, before any reply
        return vad, lm, q

    return build


def _drain(q) -> list:
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


def _speech_starts(items: list) -> list[_SpeechStartedEvent]:
    return [i for i in items if isinstance(i, _SpeechStartedEvent)]


def _start_reply(lm, turn_id: str = "turn_1", key: str = "resp_1") -> None:
    list(lm.process([AssistantOutputEvent(turn_id, key), TTSInput("Yes, master.", turn_id, key)]))


def test_crosstalk_does_not_cancel_started_reply(reply_stack) -> None:
    vad, lm, q = reply_stack()
    _start_reply(lm)

    # Table talk inside the reopen window: it neither reopens the answered turn nor cancels.
    assert vad._should_reopen_current_turn(1000) is False
    list(vad.process({"start": True, "active_ms": 400}))
    list(vad.process({"active_ms": 650}))
    q.put(_PartialTranscriptionEvent("pass me the dice", turn_id="turn_2", turn_revision=0))
    starts = _speech_starts(_drain(q))
    assert [(s.turn_id, s.turn_revision, s.reopened) for s in starts] == [("turn_2", 0, False)]
    assert starts[0].interrupt_response is False


def test_named_interruption_still_cancels(reply_stack, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAMILIAR_BARGE_IN_AFTER_S", "60")  # the name alone is enough
    vad, lm, q = reply_stack()
    _start_reply(lm)
    list(vad.process({"start": True, "active_ms": 400}))
    q.put(_PartialTranscriptionEvent("rocky stop", turn_id="turn_2", turn_revision=0))
    items = _drain(q)
    starts = _speech_starts(items)
    assert [s.interrupt_response for s in starts] == [False, True]
    late = starts[1]
    assert (late.turn_id, late.turn_revision, late.reopened, late.audio_start_ms) == ("turn_2", 0, True, 1000)
    assert any(isinstance(i, _PartialTranscriptionEvent) for i in items)  # still reaches the client

    # Once cut off, the reply is not protected any more.
    list(vad.process({"start": True, "active_ms": 400}))
    assert _speech_starts(_drain(q))[-1].interrupt_response is True


def test_long_interruption_cancels_after_grace(reply_stack, monkeypatch: pytest.MonkeyPatch) -> None:
    # Before the reply has spoken FAMILIAR_BARGE_IN_AFTER_S, even long speech does not cancel.
    monkeypatch.setenv("FAMILIAR_BARGE_IN_AFTER_S", "60")
    vad, lm, q = reply_stack()
    _start_reply(lm)
    list(vad.process({"start": True, "active_ms": 400}))
    list(vad.process({"active_ms": 2000}))
    assert [s.interrupt_response for s in _speech_starts(_drain(q))] == [False]

    # After it, speech under FAMILIAR_BARGE_IN_MIN_MS (default 700) still does not cancel,
    # and speech that reaches it cancels once.
    monkeypatch.setenv("FAMILIAR_BARGE_IN_AFTER_S", "0")
    vad, lm, q = reply_stack()
    _start_reply(lm)
    list(vad.process({"start": True, "active_ms": 400}))
    list(vad.process({"active_ms": 650}))
    assert [s.interrupt_response for s in _speech_starts(_drain(q))] == [False]
    list(vad.process({"active_ms": 720}))
    list(vad.process({"active_ms": 900}))
    late = _speech_starts(_drain(q))
    assert [(s.turn_id, s.interrupt_response, s.reopened) for s in late] == [("turn_2", True, True)]


def test_ignored_turn_reopen_unchanged(reply_stack) -> None:
    vad, lm, q = reply_stack()
    # A tool-only answer (an ignored line, or an empty echo) carries no spoken text.
    list(lm.process([AssistantOutputEvent("turn_1", "resp_idle")]))
    assert vad._should_reopen_current_turn(1000) is True
    list(vad.process({"start": True, "active_ms": 400}))
    starts = _speech_starts(_drain(q))
    assert [(s.turn_id, s.turn_revision, s.reopened, s.interrupt_response) for s in starts] == [
        ("turn_1", 1, True, True)]


def test_protection_ends_when_the_table_finishes_a_new_line(reply_stack) -> None:
    vad, lm, q = reply_stack()
    _start_reply(lm)
    list(vad.process({"start": True, "active_ms": 400}))
    # The crosstalk line gets its own response, which is not protected.
    q.put(_TranscriptionCompletedEvent("pass me the dice", turn_id="turn_2", turn_revision=0))
    list(vad.process({"start": True, "active_ms": 400}))
    assert [s.interrupt_response for s in _speech_starts(_drain(q))] == [False, True]

    # A new session numbers its turns from turn_1 again; an old reply must not block it.
    vad2, lm2, q2 = reply_stack()
    _start_reply(lm2, turn_id="turn_1")
    vad2.on_session_end()
    vad2._current_turn_id = "turn_1"
    assert vad2._should_reopen_current_turn(1000) is True


def test_persona_names_come_from_the_persona_brain_toml_names(reply_stack) -> None:
    reply_stack()
    # Name and aliases, then the lexicon's misheard spellings of them that the gate
    # also accepts (config/lexicon.tsv, "Roggy" from 2026-11-26).
    assert run_s2s.persona_names(run_s2s.DEFAULT_BRAIN_TOML) == ("Rocky", "rocky", "rocki", "rockie", "roggy")


def test_a_misheard_name_the_gate_accepts_still_cancels(reply_stack, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAMILIAR_BARGE_IN_AFTER_S", "60")
    vad, lm, q = reply_stack()
    _start_reply(lm)
    list(vad.process({"start": True, "active_ms": 400}))
    q.put(_PartialTranscriptionEvent("Roggy, stop.", turn_id="turn_2", turn_revision=0))
    assert [s.interrupt_response for s in _speech_starts(_drain(q))] == [False, True]


def test_an_unrelated_finished_line_keeps_a_later_held_start_able_to_cancel(
        reply_stack, monkeypatch: pytest.MonkeyPatch) -> None:
    # Crosstalk starts turn_2, other speech starts turn_3 before turn_2's transcript is
    # in. turn_2 finishing must not drop turn_3's held start: it can still barge in.
    monkeypatch.setenv("FAMILIAR_BARGE_IN_AFTER_S", "60")
    vad, lm, q = reply_stack()
    _start_reply(lm)
    list(vad.process({"start": True, "active_ms": 400}))
    q.put(_SpeechStartedEvent(audio_start_ms=3000, turn_id="turn_3", turn_revision=0))
    q.put(_TranscriptionCompletedEvent("pass me the dice", turn_id="turn_2", turn_revision=0))
    q.put(_PartialTranscriptionEvent("rocky stop", turn_id="turn_3", turn_revision=0))
    starts = _speech_starts(_drain(q))
    assert [(s.turn_id, s.interrupt_response) for s in starts] == [
        ("turn_2", False), ("turn_3", False), ("turn_3", True)]

    # By length too, once the grace has passed.
    monkeypatch.setenv("FAMILIAR_BARGE_IN_AFTER_S", "0")
    vad, lm, q = reply_stack()
    _start_reply(lm)
    list(vad.process({"start": True, "active_ms": 400}))
    q.put(_SpeechStartedEvent(audio_start_ms=3000, turn_id="turn_3", turn_revision=0))
    q.put(_TranscriptionCompletedEvent("pass me the dice", turn_id="turn_2", turn_revision=0))
    list(vad.process({"active_ms": 900}))
    assert [(s.turn_id, s.interrupt_response) for s in _speech_starts(_drain(q))] == [
        ("turn_2", False), ("turn_3", False), ("turn_3", True)]


def test_a_finished_line_naming_rocky_cancels_even_when_a_later_start_is_held(
        reply_stack, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAMILIAR_BARGE_IN_AFTER_S", "60")
    vad, lm, q = reply_stack()
    _start_reply(lm)
    list(vad.process({"start": True, "active_ms": 400}))
    q.put(_SpeechStartedEvent(audio_start_ms=3000, turn_id="turn_3", turn_revision=0))
    q.put(_TranscriptionCompletedEvent("Rocky, stop.", turn_id="turn_2", turn_revision=0))
    assert [s.interrupt_response for s in _speech_starts(_drain(q))] == [False, False, True]


def test_a_reply_released_after_session_end_does_not_protect_the_next_session(reply_stack) -> None:
    # The VAD clears the guard first; a first TTSInput still waiting in the LM output
    # processor then arrives, and only that processor's own session end comes after it.
    vad, lm, q = reply_stack()
    vad.on_session_end()
    _start_reply(lm, turn_id="turn_1", key="resp_stale")
    lm.on_session_end()
    vad._current_turn_id = "turn_1"
    assert vad._should_reopen_current_turn(1000) is True


def test_barge_in_thresholds_come_from_brain_toml(reply_stack) -> None:
    import re

    reply_stack()  # writes the brain.toml copy
    toml = run_s2s.DEFAULT_BRAIN_TOML
    text = re.sub(r"(?ms)^\[barge_in\].*?(?=^\[|\Z)", "", toml.read_text(encoding="utf-8"))
    toml.write_text(text + "\n[barge_in]\nafter_s = 0\nmin_ms = 500\n", encoding="utf-8")
    vad, lm, q = reply_stack()
    _start_reply(lm)
    list(vad.process({"start": True, "active_ms": 400}))
    list(vad.process({"active_ms": 550}))
    assert [s.interrupt_response for s in _speech_starts(_drain(q))] == [False, True]


class _AudioHandler:
    """The realtime AudioHandler as the wire patch sees it: on_speech_started always
    answers with input_audio_buffer.speech_started (handlers/audio.py), which the robot
    clients treat as a barge-in and use to drop the reply's audio."""

    def on_speech_started(self, conn_id: str, event: _SpeechStartedEvent) -> list:
        return [SimpleNamespace(type="input_audio_buffer.speech_started", item_id=f"item_{event.turn_id}")]


def test_held_start_sends_no_speech_started_to_the_client(reply_stack) -> None:
    vad, lm, q = reply_stack()
    _start_reply(lm)
    list(vad.process({"start": True, "active_ms": 400}))
    q.put(_PartialTranscriptionEvent("rocky stop", turn_id="turn_2", turn_revision=0))
    held, barge = _speech_starts(_drain(q))

    assert run_s2s.patch_held_speech_start(_AudioHandler) is True
    assert run_s2s.patch_held_speech_start(_AudioHandler) is False
    handler = _AudioHandler()
    # Table talk during the reply: the client must not mute Rocky.
    assert handler.on_speech_started("conn", held) == []
    # The barge-in start is a real interruption, so the client hears about it.
    assert [e.type for e in handler.on_speech_started("conn", barge)] == ["input_audio_buffer.speech_started"]
    # s2s's own non-interrupting starts (vad_handler.py, delayed short segments) are unchanged.
    own = _SpeechStartedEvent(turn_id="turn_3", interrupt_response=False)
    assert [e.type for e in handler.on_speech_started("conn", own)] == ["input_audio_buffer.speech_started"]


def test_name_in_completed_line_barges_before_the_line(reply_stack) -> None:
    # The realtime service queues the LLM request when it dispatches the completed event
    # (service.py _on_transcription_completed), so the barge-in start must reach the router
    # first: its cancel then runs before the addressed line is queued, not after.
    vad, lm, q = reply_stack()
    _start_reply(lm)
    list(vad.process({"start": True, "active_ms": 400}))
    q.put(_TranscriptionCompletedEvent("Rocky?", turn_id="turn_2", turn_revision=0))
    items = _drain(q)
    kinds = [(type(i).__name__, getattr(i, "interrupt_response", None)) for i in items]
    assert kinds == [("_SpeechStartedEvent", False), ("_SpeechStartedEvent", True),
                     ("_TranscriptionCompletedEvent", None)]


def test_persona_names_survive_an_unimportable_persona_module(monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "familiar_brain.persona", None)  # import raises ImportError
    with caplog.at_level("WARNING", logger="run_s2s"):
        assert run_s2s.persona_names(run_s2s.DEFAULT_BRAIN_TOML) == ()
    assert any("no persona names" in r.getMessage() for r in caplog.records)


@pytest.mark.skipif(
    importlib.util.find_spec("speech_to_speech") is None,
    reason="speech_to_speech package only installed in WSL2 s2s venv",
)
def test_real_held_start_sends_no_speech_started_to_the_client() -> None:
    from speech_to_speech.api.openai_realtime.service import RealtimeService
    from speech_to_speech.pipeline.events import SpeechStartedEvent

    run_s2s.apply_s2s_patches()
    service = RealtimeService()
    conn = service.register()

    held = SpeechStartedEvent(audio_start_ms=1000, turn_id="turn_2", turn_revision=0, interrupt_response=False)
    held._familiar_held = True  # what _ReplyGuard.put marks
    assert [e.type for e in service.dispatch_pipeline_event(conn, held)] == []
    assert service._state(conn).speculative_turn_id == "turn_2"  # the input item still started

    barge = SpeechStartedEvent(audio_start_ms=1000, turn_id="turn_2", turn_revision=0, reopened=True)
    assert [e.type for e in service.dispatch_pipeline_event(conn, barge)] == ["input_audio_buffer.speech_started"]
