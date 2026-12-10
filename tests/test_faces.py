"""Face recognition, consent first (plan of 2026-12-09, Task 5)."""
from __future__ import annotations

import base64
import json
import random
import time as _time
from pathlib import Path

import cv2
import numpy as np
import pytest

from familiar_brain.faces import SFACE_FILE, YUNET_FILE, FaceBook
from familiar_brain.gaze import GazeConfig, GazeDirector
from familiar_brain.responses_api import SILENT_LOOK_ARGS, call_item, continuation_kind, empty_response_events
from tests.test_app_expression import _say, _types, make_env  # noqa: F401  (fixture reuse)


def pollen_camera_follow_up(history: list[dict], camera_call: dict, jpeg: bytes | None) -> dict:
    """The request speech-to-speech relays after the app runs a camera call.

    Mirrors pollen-robotics/reachy_mini_conversation_app (main, read 2026-12-09):
    tools/camera.py returns {"b64_im": ...} (or {"error": ...}); huggingface_realtime.py
    _handle_tool_result adds a function_call_output holding the sanitised result
    (_sanitize_tool_result_for_model swaps b64_im for image_attached: true), then a user
    message whose only part is an input_image, then one response.create because camera
    keeps needs_response = True.
    """
    if jpeg is None:
        result = {"error": "No frame available"}
        tail: list[dict] = []
    else:
        b64 = base64.b64encode(jpeg).decode("utf-8")
        result = {"image_attached": True}
        tail = [{"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"}]}]
    call = {**camera_call, "call_id": "call_s2s0001"}   # speech-to-speech rewrites call ids
    output = {"type": "function_call_output", "call_id": call["call_id"], "output": json.dumps(result)}
    return {"model": "familiar", "stream": True, "tools": [], "input": [*history, call, output, *tail]}


def test_spike_brain_camera_call_comes_back_as_sight_and_an_empty_answer_is_silent():
    """Step 1 spike: a camera call the brain adds to a non-addressed turn comes back as a
    sight continuation carrying the frame, and empty_response_events holds no text (no
    speech) and no tool call (nothing for the app to run, so no further request)."""
    line = {"role": "user", "content": [{"type": "input_text", "text": "pass the dice"}]}
    camera = call_item("camera", {"question": "who is at the table"})
    assert json.loads(camera["arguments"])["question"]          # camera.py refuses an empty question
    req = pollen_camera_follow_up([line], camera, b"\xff\xd8fake")
    assert continuation_kind(req) == "sight"
    assert req["input"][-1]["content"][0]["image_url"].startswith("data:image/jpeg;base64,")
    events = empty_response_events()
    assert [e["type"] for e in events] == ["response.created", "response.completed"]
    assert events[-1]["response"]["output"] == []
    # A camera error (no frame, or the app's camera disabled) still comes back as sight.
    assert continuation_kind(pollen_camera_follow_up([line], camera, None)) == "sight"


# --- the FaceBook and its routes (Step 2) ---

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "data" / "models"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "faces"
needs_models = pytest.mark.skipif(
    not all((MODELS / f).exists() for f in (YUNET_FILE, SFACE_FILE)),
    reason="face models absent: run scripts/fetch_face_models.py to put them in data/models/",
)


def _jpeg(name: str) -> bytes:
    return (FIXTURES / f"{name}.jpg").read_bytes()


def _blank_jpeg(width: int = 240, height: int = 300) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.full((height, width, 3), 128, np.uint8))
    assert ok
    return buf.tobytes()


def _side_by_side(left: str, right: str) -> bytes:
    """Two portraits on one 720 px frame with a blank third between them."""
    a, b = (cv2.imdecode(np.frombuffer(_jpeg(n), np.uint8), cv2.IMREAD_COLOR) for n in (left, right))
    h = max(a.shape[0], b.shape[0])
    pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    frame = np.hstack([pad(a), np.full((h, 240, 3), 128, np.uint8), pad(b)])
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return buf.tobytes()


def _book(tmp_path: Path) -> FaceBook:
    return FaceBook(tmp_path / "faces.json", models_dir=MODELS)


@needs_models
def test_enroll_then_identify_same_person(tmp_path):
    book = _book(tmp_path)
    assert book.enroll("Neil", _jpeg("armstrong_a")) is True
    seen = book.identify(_jpeg("armstrong_b"))
    assert [(f.name, f.bearing) for f in seen] == [("Neil", "front")]
    assert seen[0].score >= 0.36
    # It survives a restart: the store is on disk.
    assert [f.name for f in _book(tmp_path).identify(_jpeg("armstrong_b"))] == ["Neil"]


@needs_models
def test_two_people_are_told_apart(tmp_path):
    book = _book(tmp_path)
    assert book.enroll("Neil", _jpeg("armstrong_a")) and book.enroll("Sally", _jpeg("ride_a"))
    seen = book.identify(_side_by_side("armstrong_b", "ride_b"))
    assert sorted((f.bearing, f.name) for f in seen) == [("left", "Neil"), ("right", "Sally")]


@needs_models
def test_unknown_face_is_not_stored(tmp_path):
    book = _book(tmp_path)
    assert book.enroll("Neil", _jpeg("armstrong_a"))
    before = (tmp_path / "faces.json").read_bytes()
    seen = book.identify(_jpeg("aldrin"))
    assert len(seen) == 1 and seen[0].name is None and seen[0].bearing == "front"
    assert (tmp_path / "faces.json").read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["faces.json"]


@needs_models
def test_no_face_returns_empty(tmp_path):
    book = _book(tmp_path)
    assert book.identify(_blank_jpeg()) == []
    assert book.enroll("Nobody", _blank_jpeg()) is False
    assert book.identify(b"not a jpeg") == []
    assert not (tmp_path / "faces.json").exists()


@needs_models
def test_enroll_refuses_a_frame_with_two_faces(tmp_path):
    """Consent: with two faces in the frame the one under the name may be a bystander, so
    nothing is enrolled, not even the larger face."""
    book = _book(tmp_path)
    assert book.enroll("Sally", _side_by_side("armstrong_a", "ride_a")) is False
    assert book.names() == [] and not (tmp_path / "faces.json").exists()


@needs_models
def test_enroll_refuses_a_face_that_matches_another_name(tmp_path):
    """A face already enrolled under one name is not added under another: a frame of Neil
    taken by mistake must not make Neil answer to Sally too."""
    book = _book(tmp_path)
    assert book.enroll("Neil", _jpeg("armstrong_a"))
    assert book.enroll("Sally", _jpeg("armstrong_b")) is False
    assert book.names() == ["Neil"]
    assert book.enroll("Neil", _jpeg("armstrong_b")) is True   # more of the same person is fine


@needs_models
def test_forget_all_removes_every_face(tmp_path):
    book = _book(tmp_path)
    assert book.enroll("Neil", _jpeg("armstrong_a"))
    book.forget_all()
    assert book.names() == [] and not (tmp_path / "faces.json").exists()
    assert [f.name for f in book.identify(_jpeg("armstrong_b"))] == [None]


def test_routes_refuse_when_camera_disabled(make_env):
    client, _, tmp, _ = make_env("[behavior]\ncamera_enabled = false\n")
    assert client.post("/api/faces/enroll", json={"name": "Neil"}).status_code == 409
    assert client.delete("/api/faces").status_code == 409
    assert not (tmp / "faces.json").exists()


GAZE_ON = f"""
[gaze]
enabled = true
use_sound_direction = false
face_check_s = 0
face_retry_s = 0
face_models_dir = "{MODELS.as_posix()}"
"""


def _silent_call(resp) -> dict | None:
    for line in resp.get_data(as_text=True).splitlines():
        if line.startswith("data: "):
            ev = json.loads(line[6:])
            item = ev.get("item") or {}
            if ev["type"] == "response.output_item.done" and item.get("type") == "function_call" and item.get("name") == "camera" \
                    and json.loads(item["arguments"]) == SILENT_LOOK_ARGS:
                return item
    return None


@needs_models
def test_silent_look_never_reaches_llm(make_env):
    client, fake, tmp, app = make_env(GAZE_ON)
    client.post("/api/session/start")
    line = {"role": "user", "content": "pass the dice"}
    # Nobody enrolled: no look.
    assert _silent_call(_say(client, "pass the dice")) is None
    # Enrolment takes the next frame, on the next line that is not said to Rocky.
    assert client.post("/api/faces/enroll", json={"name": "Neil"}).status_code == 202
    call = _silent_call(_say(client, "pass the dice"))
    assert call is not None
    responses_before = [r for r in fake.requests if r["path"].endswith("/responses")]
    resp = client.post("/v1/responses", json=pollen_camera_follow_up([line], call, _jpeg("armstrong_a")))
    assert _types(resp) == ["response.created", "response.completed"]
    assert FaceBook(tmp / "faces.json", models_dir=MODELS).names() == ["Neil"]
    # Enrolled: the next quiet line looks, and the frame is matched, never answered.
    call = _silent_call(_say(client, "pass the dice"))
    assert call is not None
    body = client.post("/v1/responses",
                       json={**pollen_camera_follow_up([line], call, _jpeg("armstrong_b")), "stream": False}).get_json()
    assert body["output"] == []
    assert app.extensions["brain_state"].seen_faces == {"Neil": "front"}
    # A camera error on a silent look is not spoken about either.
    call = _silent_call(_say(client, "pass the dice"))
    assert _types(client.post("/v1/responses", json=pollen_camera_follow_up([line], call, None))) == [
        "response.created", "response.completed"]
    assert [r for r in fake.requests if r["path"].endswith("/responses")] == responses_before
    # Later, an addressed line: the look stays out of what Gemma is sent.
    history = pollen_camera_follow_up([line], call_item("camera", SILENT_LOOK_ARGS), _jpeg("armstrong_b"))["input"]
    client.post("/v1/responses", json={"model": "familiar", "stream": True, "tools": [], "input": [
        *history, {"role": "user", "content": "Rocky, who is here?"}]}).get_data()
    sent = json.dumps(fake.requests[-1]["body"]["input"])
    assert "input_image" not in sent and "camera" not in sent and "Rocky, who is here?" in sent
    assert "data:image" not in next((tmp / "sessions").glob("*.jsonl")).read_text()


@needs_models
def test_failed_enrolment_is_reported_and_not_retried(make_env):
    client, _, tmp, _ = make_env(GAZE_ON)
    client.post("/api/session/start")
    line = {"role": "user", "content": "pass the dice"}
    assert client.post("/api/faces/enroll", json={"name": "Sally"}).status_code == 202
    call = _silent_call(_say(client, "pass the dice"))
    two = pollen_camera_follow_up([line], call, _side_by_side("armstrong_a", "ride_a"))
    assert _types(client.post("/v1/responses", json=two)) == ["response.created", "response.completed"]
    faces = client.get("/api/faces").get_json()
    assert faces["pending"] is None and faces["names"] == []
    assert faces["last_enrolment"] == {"name": "Sally", "ok": False}
    assert not (tmp / "faces.json").exists()
    assert client.post("/api/faces/enroll", json={"name": "Sally"}).status_code == 202
    call = _silent_call(_say(client, "pass the dice"))
    client.post("/v1/responses", json=pollen_camera_follow_up([line], call, _jpeg("ride_a"))).get_data()
    faces = client.get("/api/faces").get_json()
    assert faces["names"] == ["Sally"] and faces["last_enrolment"] == {"name": "Sally", "ok": True}


class _Clock:
    """app.py's time module with a hand-set time.time(), for the waits in face_state."""

    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def time(self) -> float:
        return self.t

    def __getattr__(self, name):
        return getattr(_time, name)


@pytest.fixture
def clock(monkeypatch):
    import familiar_brain.app as app_module

    c = _Clock()
    monkeypatch.setattr(app_module, "time", c)
    return c


def _enrolled(client, line, name: str, jpeg: bytes) -> None:
    assert client.post("/api/faces/enroll", json={"name": name}).status_code == 202
    call = _silent_call(_say(client, "pass the dice"))
    assert call is not None
    client.post("/v1/responses", json=pollen_camera_follow_up([line], call, jpeg)).get_data()
    assert client.get("/api/faces").get_json()["last_enrolment"] == {"name": name, "ok": True}


@needs_models
def test_frame_from_a_look_sent_before_enrol_is_not_enrolled(make_env):
    """An identify look is out when Enrol face is pressed: its frame (Neil, alone) is
    matched, not enrolled as Sally. Only a look sent after the press enrols."""
    client, _, tmp, app = make_env(GAZE_ON)
    client.post("/api/session/start")
    line = {"role": "user", "content": "pass the dice"}
    _enrolled(client, line, "Neil", _jpeg("armstrong_a"))
    early = _silent_call(_say(client, "pass the dice"))          # an identify look goes out
    assert early is not None
    assert client.post("/api/faces/enroll", json={"name": "Sally"}).status_code == 202
    client.post("/v1/responses", json=pollen_camera_follow_up([line], early, _jpeg("armstrong_b"))).get_data()
    faces = client.get("/api/faces").get_json()
    assert faces["names"] == ["Neil"] and faces["pending"] == "Sally"
    assert app.extensions["brain_state"].seen_faces == {"Neil": "front"}
    call = _silent_call(_say(client, "pass the dice"))           # the look sent after the press
    client.post("/v1/responses", json=pollen_camera_follow_up([line], call, _jpeg("ride_a"))).get_data()
    faces = client.get("/api/faces").get_json()
    assert faces["names"] == ["Neil", "Sally"] and faces["pending"] is None


@needs_models
@pytest.mark.parametrize("close", [
    lambda c: c.post("/api/camera", json={"enabled": False}),
    lambda c: c.post("/api/camera", json={}),                     # the toggle
    lambda c: c.post("/api/behavior", json={"camera_enabled": False}),
])
def test_eyes_closed_cancels_a_waiting_enrolment(make_env, close):
    client, _, tmp, _ = make_env(GAZE_ON)
    client.post("/api/session/start")
    assert client.post("/api/faces/enroll", json={"name": "Brokk"}).status_code == 202
    assert close(client).status_code == 200
    faces = client.get("/api/faces").get_json()
    assert faces["camera_enabled"] is False and faces["pending"] is None
    assert faces["last_enrolment"] == {"name": "Brokk", "ok": False, "reason": "cancelled"}
    client.post("/api/camera", json={"enabled": True})
    assert _silent_call(_say(client, "pass the dice")) is None   # nobody enrolled, nothing waiting
    assert not (tmp / "faces.json").exists()


@needs_models
def test_waiting_enrolment_expires(make_env, clock):
    client, _, tmp, app = make_env(GAZE_ON)
    client.post("/api/session/start")
    assert client.post("/api/faces/enroll", json={"name": "Brokk"}).status_code == 202
    clock.t += 181   # [gaze] face_enroll_timeout_s defaults to 180
    assert _silent_call(_say(client, "pass the dice")) is None
    faces = client.get("/api/faces").get_json()
    assert faces["pending"] is None
    assert faces["last_enrolment"] == {"name": "Brokk", "ok": False, "reason": "timed out"}


@needs_models
def test_camera_error_on_the_enrol_look_ends_the_enrolment(make_env):
    """No frame came back (the app's camera off, or none to give): the enrolment is over
    and says so, and the next quiet lines carry no more looks."""
    client, _, tmp, _ = make_env(GAZE_ON)
    client.post("/api/session/start")
    line = {"role": "user", "content": "pass the dice"}
    assert client.post("/api/faces/enroll", json={"name": "Neil"}).status_code == 202
    call = _silent_call(_say(client, "pass the dice"))
    client.post("/v1/responses", json=pollen_camera_follow_up([line], call, None)).get_data()
    faces = client.get("/api/faces").get_json()
    assert faces["pending"] is None
    assert faces["last_enrolment"] == {"name": "Neil", "ok": False, "reason": "no frame"}
    assert [_silent_call(_say(client, "pass the dice")) for _ in range(3)] == [None, None, None]


@needs_models
def test_prefetch_between_result_and_frame_keeps_the_enrolment(make_env):
    """speech-to-speech may ask again after the camera result and before the frame message
    (tool follow-up prefetch). That request says a frame is attached but holds none: the
    enrolment waits for the frame."""
    client, fake, tmp, _ = make_env(GAZE_ON)
    client.post("/api/session/start")
    line = {"role": "user", "content": "pass the dice"}
    assert client.post("/api/faces/enroll", json={"name": "Neil"}).status_code == 202
    call = _silent_call(_say(client, "pass the dice"))
    full = pollen_camera_follow_up([line], call, _jpeg("armstrong_a"))
    before = len(fake.requests)
    prefetch = {**full, "input": full["input"][:-1]}
    assert _types(client.post("/v1/responses", json=prefetch)) == ["response.created", "response.completed"]
    assert client.get("/api/faces").get_json()["pending"] == "Neil"
    stripped = {**full, "input": [i for i in full["input"] if i.get("type") != "function_call"]}
    client.post("/v1/responses", json=stripped).get_data()       # its call stripped (P21), still the look's
    assert len(fake.requests) == before
    assert client.get("/api/faces").get_json()["names"] == ["Neil"]


@needs_models
def test_looks_keep_a_minimum_interval_while_an_enrolment_waits(make_env, clock):
    client, _, tmp, _ = make_env(GAZE_ON.replace("face_retry_s = 0", "face_retry_s = 10"))
    client.post("/api/session/start")
    assert client.post("/api/faces/enroll", json={"name": "Neil"}).status_code == 202
    assert _silent_call(_say(client, "pass the dice")) is not None   # its frame never comes
    clock.t += 1
    assert _silent_call(_say(client, "pass the dice")) is None
    clock.t += 10
    assert _silent_call(_say(client, "pass the dice")) is not None


@needs_models
def test_silent_look_stripped_by_s2s_is_still_silent(make_env):
    """speech-to-speech can strip the camera call from the history it relays (P21). The
    frame that comes back right after a silent look is still the look's, not a question."""
    client, fake, tmp, _ = make_env(GAZE_ON)
    client.post("/api/session/start")
    line = {"role": "user", "content": "pass the dice"}
    assert client.post("/api/faces/enroll", json={"name": "Neil"}).status_code == 202
    call = _silent_call(_say(client, "pass the dice"))
    assert call is not None
    req = pollen_camera_follow_up([line], call, _jpeg("armstrong_a"))
    req["input"] = [i for i in req["input"] if i.get("type") != "function_call"]   # the call is gone
    before = len(fake.requests)
    assert _types(client.post("/v1/responses", json=req)) == ["response.created", "response.completed"]
    assert len(fake.requests) == before
    assert FaceBook(tmp / "faces.json", models_dir=MODELS).names() == ["Neil"]
    # Once Rocky has been addressed, a frame without its call is Gemma's to answer.
    _say(client, "Rocky, who is here?")
    before = len(fake.requests)
    client.post("/v1/responses", json=req).get_data()
    assert len(fake.requests) == before + 1


def test_known_face_bearing_wins_when_addressed():
    """Voice ID named the speaker and the camera placed their face: an addressed turn turns
    the head toward them, not the direction the mic array heard, before tracking starts."""
    d = GazeDirector(GazeConfig(), lambda: 100.0, random.Random(0))
    assert d.on_line(addressed=True, awake=True, bearing="left", known_face="right") == [
        ("look", "right"), ("track", True)]
