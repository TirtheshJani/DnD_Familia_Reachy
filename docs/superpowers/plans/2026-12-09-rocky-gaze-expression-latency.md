# Rocky Gaze, Expression and Responsiveness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Use superpowers:dispatching-parallel-agents for the three lanes named under "Lanes".

**Goal:** Rocky stops staring at one person, looks at whoever is speaking the way a living familiar would, shows about one visible reaction a minute, and starts answering within about 1.5 s of being spoken to at a noisy table.

**Architecture:** A pure, clock-driven `GazeDirector` in the brain replaces the "tracking always on" policy and sends its decisions through the tool calls that already ride on every transcribed line (one line roughly every 7 s on 2026-11-26). Sound direction from the robot's mic array and, behind a consent switch, laptop-side face recognition tell it where to look and who is there. Latency is cut at its three measured sources: crosstalk cancelling replies, the prompt being re-read every turn, and no visible acknowledgement while Rocky thinks. Every behaviour change is scored by replaying the real 2026-11-26 session through a new harness, so "better" is a number.

**Tech Stack:** Python 3.11+, Flask brain (`familiar_brain/`), HF speech-to-speech 1.0.0 patched only through `scripts/run_s2s.py`, llama-server (Gemma 4 E4B), Pollen `reachy_mini_conversation_app` on the robot with its stock tools (`head_tracking`, `move_head`, `play_emotion`, `camera`), reachy_mini daemon REST on the robot's port 8000, bge-small embeddings (already loaded), OpenCV YuNet + SFace for faces, pytest.

**Spec:** This plan argues from the evidence in the "Evidence" section below, taken from the laptop's logs of the 2026-11-26 session (`data/logs/20261126-185149/`, `data/sessions/20261126-191123-88fd8f.jsonl`) and from reading reachy_mini 1.11.0 and the Pollen app source.

## Evidence (2026-11-26 session, about 3 hours)

- **Staring.** `familiar_brain/attention.py` keeps `head_tracking` on whenever Rocky is awake. The daemon tracker (`reachy_mini/vision/face_tracking.py`, class `Tracker`) acquires the largest face, then keeps the nearest face to that one until it is lost for 20 frames. So Rocky locks onto whoever sits closest and never lets go. `move_head` is invisible while tracking holds the head at weight 1. The brain log shows tracking toggled twice all night.
- **Flat expression.** 1,617 table lines produced 34 gestures (18 alarmed, 10 amused, 4 cheer, 2 sad). `[motion] llm_reaction = false`, so only the keyword rules in `motion.py` fire, and an addressed turn whose mood is "attentive" sends nothing.
- **Delay.** Brain time per addressed turn was a steady 2.0 s (p50), of which llama spent 1.0 to 1.2 s re-reading a 3,000 to 3,400 token prompt every turn (`llama.log` prompt eval) and only 0.2 to 0.6 s generating. Retrieval context sits at the front of the system prompt, so nothing is reused. On top of that, s2s logged 1,045 "speech during pending response: cancelled" and 476 "stale speculative turn" cancellations: any table talk inside the 800 to 1200 ms reopen grace throws Rocky's reply away and restarts it. "Rocky, are you ready?" took about 5 s to answer and was restarted twice. Of 16 addressed turns, 9 replies were spoken.
- **Fluency.** Spoken replies included stage directions ("(Rocky remains motionless, observing...") and "Telepathically, I signal my readiness". "Rocky, can you roll the dice?" got talk, not a roll. "This is Rocky" (an introduction) was ignored four times, and "Rocky, say hi" never reached the brain as an addressed line.
- **Robot facts to confirm (Task 0).** `docs/versions.md` records daemon 1.10.0. Sound direction (`GET /api/state/doa`) and `GET /api/media/tracking/face` are in reachy_mini 1.11.0; whether the robot has them is unknown. There is no camera snapshot endpoint on the daemon, so frames can only reach the brain through the app's `camera` tool.

## Global Constraints

- Simplest thing that meets the numbers. No new process, no new channel to the motors: gaze and gestures go out as tool calls on turns, as today. The only new robot traffic is read-only GETs to the daemon.
- Do not edit installed packages. Patch s2s only through `scripts/run_s2s.py` `apply_s2s_patches()`. Nothing is changed on the robot by code in this plan.
- Everything stays local. Face data never leaves the laptop. Face recognition and the camera stay off unless `[behavior] camera_enabled` is true and a person has been enrolled on purpose; unknown faces are never stored.
- Gaze and gesture logic is pure and takes an injected clock, so it runs under the replay harness with no robot.
- Every tunable lands in `config/brain.toml` with the default given in the task. No tunable without a default.
- Tests: `uv run pytest -q`, 20 s per test. Record the baseline before Task 1 and never let it get worse. One `docs/deviations.md` entry per task. No em dashes in docs or UI copy.
- The laptop repo has uncommitted edits (`familiar_brain/app.py`, `scripts/robot_connect.py`, three test files, `docs/deviations.md`). Task 0 commits them on their own branch before anything else; never discard them.

## Review Focus

1. Nobody in frame, or the camera covered: Rocky must idle and look around, not freeze or hunt. Pinned in Task 2 (`test_no_face_never_tracks_forever`).
2. Rocky muted or in Deep Night: no gaze moves, no reactions, tracking off. Pinned in Task 3 (`test_muted_sends_only_tracking_off`).
3. A real interruption ("Rocky, stop") while Rocky is speaking must still cut it off even though crosstalk no longer does. Pinned in Task 8 (`test_named_interruption_still_cancels`).
4. Two people talking over each other from opposite sides: the head must not ping-pong. Pinned in Task 2 (`test_min_hold_between_glances`).
5. An unknown or unenrolled face: treated as "someone", never labelled, never saved. Pinned in Task 5 (`test_unknown_face_is_not_stored`).

## Lanes

Task 0 and Task 1 run first, in order. Then three lanes run in parallel, each in its own worktree from branch `rocky-gaze`:
- **Lane A, gaze:** Tasks 2, 3, 4, 5 in order.
- **Lane B, responsiveness:** Tasks 6, 7, 8, 9 in order.
- **Lane C, expression and voice:** Tasks 10, 11, 12 in order.
Merge order A, B, C (all three touch `familiar_brain/app.py`, in different functions). Then Task 13. Task 14 is TJ's.

---

### Task 0: Preflight and robot probe

**Files:**
- Create: `scripts/probe_robot.py`
- Test: `tests/test_probe_robot.py`

**Interfaces:**
- Produces: `probe(host: str, timeout: float = 2.0) -> dict` with keys `daemon_version: str | None`, `app_version: str | None`, `has_doa: bool`, `has_tracking_face: bool`, `reachable: bool`. CLI prints the dict as JSON and writes it to `data/robot_caps.json`.

- [ ] **Step 1:** On the laptop, commit the existing uncommitted edits to branch `local-edits-2026-12-09` and push it; then create `rocky-gaze` from `main` and merge `local-edits-2026-12-09` into it only if `uv run pytest -q` stays at baseline with them. Record the baseline counts.
- [ ] **Step 2:** Write `test_probe_reports_caps_from_fake_daemon` (a local HTTP server answering `/api/daemon/status`, `/api/state/doa`, `/api/media/tracking/face`) and `test_probe_unreachable_host_is_all_false` (must return within 3 s, no exception). Run, see them fail.
- [ ] **Step 3:** Implement `probe` with `requests`, GET only.
- [ ] **Step 4:** Run tests, pass. If the robot is on, run `python scripts/probe_robot.py` and paste the output into `docs/versions.md`. If it is off, say so in the final report; Tasks 4 and 5 are built against fakes either way.
- [ ] **Step 5:** Commit `feat(probe): report robot daemon and app capabilities`.

### Task 1: Session replay harness

Everything after this is judged by replaying the real night.

**Files:**
- Create: `familiar_brain/replay.py`, `scripts/replay_session.py`
- Create: `tests/fixtures/session_20261126_sample.jsonl` (first 300 lines of the real session log, text only, with player names passed through the existing player-name guard)
- Test: `tests/test_replay.py`

**Interfaces:**
- Produces: `replay(lines: Iterable[dict], *, cfg, persona) -> ReplayReport`. `ReplayReport` fields: `lines: int`, `addressed: int`, `gestures: int`, `gestures_per_hour: float`, `mood_counts: dict[str, int]`, `tracking_on_share: float` (0 to 1), `longest_tracking_s: float`, `gaze_moves: int`, `max_gestures_in_any_60s: int`. Each input line is `{"ts": float, "text": str}` plus optional `"doa": float`. The harness builds the real `Gate`, `Choreographer` and (from Task 3) `GazeDirector` with a fake clock driven by `ts`, and counts the tool-call items they emit.
- CLI: `python scripts/replay_session.py data/sessions/<file>.jsonl` prints the report as JSON.

- [ ] **Step 1:** Write `test_replay_counts_gestures_and_tracking` on a 6-line hand-made log with known rule hits, and `test_replay_baseline_on_sample` asserting only that the report has every field and `lines == 300`. Run, fail.
- [ ] **Step 2:** Implement. Reuse the object construction in `familiar_brain/app.py` `create_app` by extracting nothing: build the three objects directly, as the existing unit tests do.
- [ ] **Step 3:** Run tests, pass. Run the CLI on the full 2026-11-26 log and write the numbers into `docs/deviations.md` as the "before" row (expected roughly: 34 gestures, tracking share near 1.0).
- [ ] **Step 4:** Commit `feat(replay): score a recorded session offline`.

### Task 2: GazeDirector, the look-around brain

**Files:**
- Create: `familiar_brain/gaze.py`
- Test: `tests/test_gaze.py`

**Interfaces:**
- Produces:
  - `class GazeConfig` (dataclass): `engage_s: float = 8.0` (how long to hold eye contact after being addressed), `max_lock_s: float = 6.0` (longest unbroken tracking before a look-away), `look_away_s: float = 2.0`, `speaker_glance_s: float = 4.0`, `min_hold_s: float = 3.0` (minimum time between gaze moves), `idle_shift_s: float = 20.0` (idle look-around interval), `home: str = "front"`.
  - `class GazeDirector(cfg: GazeConfig, clock: Callable[[], float], rng: random.Random)`.
  - `GazeDirector.on_line(*, addressed: bool, awake: bool, bearing: str | None = None, known_face: str | None = None) -> list[GazeCommand]`, called once per turn. `bearing` is `"left" | "front" | "right" | None`.
  - `GazeDirector.on_reply_start() -> list[GazeCommand]`.
  - `GazeCommand = tuple[Literal["track", "look"], bool | str]`: `("track", True|False)` or `("look", "left"|"right"|"up"|"down"|"front")`.
  - Property `tracking: bool`.
- Behaviour, in priority order: not awake gives `[("track", False)]` once and then nothing. Addressed gives `("track", True)` and starts an engage window. Inside an engage window, after `max_lock_s` of unbroken tracking emit `("track", False), ("look", "down")`, then after `look_away_s` resume tracking if the window is still open. Outside an engage window tracking is off; a line with a `bearing` different from the current gaze, and at least `min_hold_s` since the last move, gives `("look", bearing)` (a glance at the speaker); with no bearing, every `idle_shift_s` pick a new direction from left, front, right (never the same twice running, `home` twice as likely). `up` and `down` are used only for look-aways.

- [ ] **Step 1:** Write the tests: `test_addressed_turns_tracking_on`, `test_tracking_released_after_engage_window`, `test_max_lock_forces_look_away_then_resumes`, `test_glance_follows_bearing`, `test_min_hold_between_glances` (alternating left/right every second yields at most one move per `min_hold_s`), `test_idle_shift_varies_direction`, `test_no_face_never_tracks_forever` (200 non-addressed lines over an hour: `tracking` is never True), `test_not_awake_emits_single_track_off`. Run, fail.
- [ ] **Step 2:** Implement as one small state machine; no threads, no I/O.
- [ ] **Step 3:** Run tests, pass.
- [ ] **Step 4:** Commit `feat(gaze): GazeDirector decides where Rocky looks`.

### Task 3: Wire gaze into turns

**Files:**
- Modify: `familiar_brain/attention.py` (the `Attention` class delegates to `GazeDirector`; rewrite the module docstring, since "tracking always on" is no longer the policy)
- Modify: `familiar_brain/app.py` (`_preface`, around lines 584-650; the non-addressed return around line 797; `create_app` wiring near line 290), `familiar_brain/config.py` (new `[gaze]` table), `config/brain.toml`, `familiar_brain/replay.py`
- Test: `tests/test_attention.py`, `tests/test_app_expression.py`, `tests/test_replay.py`

**Interfaces:**
- Consumes: `GazeDirector`, `GazeCommand` from Task 2.
- Produces: `Attention.items(*, addressed: bool, bearing: str | None = None, known_face: str | None = None) -> list[dict]`, mapping `("track", b)` to `tracking_item(b)` and `("look", d)` to `call_item("move_head", {"direction": d})`. A `("look", ...)` is always preceded by `tracking_item(False)` if tracking is on, because `move_head` is invisible under tracking. `[gaze] enabled = true`; with `enabled = false` the old always-on behaviour is kept exactly.
- A non-addressed turn that has gaze items but no gesture now returns them through `tool_call_events(...)` instead of `empty_response_events()`.

- [ ] **Step 1:** Write `test_muted_sends_only_tracking_off`, `test_look_is_preceded_by_tracking_off`, `test_ignored_line_can_carry_a_glance`, `test_gaze_disabled_keeps_always_on`, and `test_replay_gaze_targets` on the sample fixture: `tracking_on_share < 0.25`, `longest_tracking_s <= 8.0`, `gaze_moves` at least 20 per replayed hour. Run, fail.
- [ ] **Step 2:** Implement.
- [ ] **Step 3:** Run those tests plus `tests/test_app_integration.py`. Run the full replay and record the "after" numbers.
- [ ] **Step 4:** Commit `feat(gaze): Rocky looks around and only holds eye contact when engaged`.

### Task 4: Look toward the voice

**Files:**
- Create: `familiar_brain/robot_link.py`
- Modify: `familiar_brain/app.py` (pass `bearing` into `Attention.items`), `familiar_brain/config.py`, `config/brain.toml`
- Test: `tests/test_robot_link.py`

**Interfaces:**
- Produces: `class RobotLink(host: str | None, *, timeout_s: float = 0.15)`, `RobotLink.bearing() -> str | None`. It GETs `http://<host>:8000/api/state/doa`, whose JSON is `{"angle": radians, "speech_detected": bool}` with 0 = left, pi/2 = front, pi = right. Returns `"left"` for angle < 1.05, `"right"` for angle > 2.09, else `"front"`; `None` when `speech_detected` is false, on any error, on timeout, when `host` is None, or when `data/robot_caps.json` says `has_doa` is false. After 3 consecutive failures it stops calling for 60 s. Host comes from the `ROBOT_HOST` environment variable that `launch.ps1` already sets.
- `[gaze] use_sound_direction = true`.

- [ ] **Step 1:** Write `test_bearing_maps_angles` (0.3 left, 1.57 front, 2.8 right), `test_no_speech_is_none`, `test_timeout_is_none_within_budget` (a server that sleeps 1 s; call returns in under 0.3 s), `test_backs_off_after_three_failures`. Run, fail.
- [ ] **Step 2:** Implement with one `requests.Session`. The call happens once per turn, on the request thread, before `_preface`.
- [ ] **Step 3:** Run tests, pass.
- [ ] **Step 4:** Commit `feat(gaze): glance toward the current speaker using the mic array`.

### Task 5: Face recognition, consent first

This is the riskiest task. Do the spike in Step 1 before any other step, and stop the task (leave it out, report why) if the spike fails.

**Files:**
- Create: `familiar_brain/faces.py`, `scripts/fetch_face_models.py`
- Modify: `familiar_brain/app.py` (sight path near lines 698-731; new routes), `familiar_brain/static/companion_plus.js` and `index.html` (an "Enrol face" button beside the existing speaker enrolment, and a "Forget faces" button), `pyproject.toml` (add `opencv-python-headless`)
- Test: `tests/test_faces.py`

**Interfaces:**
- Produces: `class FaceBook(store_path: Path, *, threshold: float = 0.36)`; `FaceBook.enroll(name: str, jpeg: bytes) -> bool`; `FaceBook.identify(jpeg: bytes) -> list[SeenFace]`; `FaceBook.forget_all() -> None`. `SeenFace` fields: `name: str | None`, `bearing: str` (from the face centre x: left third, middle, right third), `score: float`. Detection is OpenCV `FaceDetectorYN` (YuNet), embedding is `FaceRecognizerSF` (SFace), cosine match. Model files go in `data/models/` (gitignored), fetched by `scripts/fetch_face_models.py` from the OpenCV model zoo; confirm the exact file names and licences there before pinning them.
- Routes: `POST /api/faces/enroll {"name": str}` (takes the next camera frame), `DELETE /api/faces`. Both refuse with 409 while `camera_enabled` is false.
- A "silent look": at most once every `[gaze] face_check_s = 45`, on a non-addressed turn, the brain adds a `camera` tool call. When the frame comes back on the follow-up request, the brain runs `identify`, stores `{name: bearing}` in `BrainState`, answers with `empty_response_events()` and never sends the frame to Gemma. `Attention.items` gets `known_face` and prefers the bearing of the person who addressed Rocky when voice ID named them.

- [ ] **Step 1 (spike, 30 min cap):** Read how the Pollen app returns the `camera` result (`tools/camera.py`, `huggingface_realtime.py` around the `input_image` handling) and how the brain's sight path receives it (`familiar_brain/responses_api.py:69-84`). Confirm in a unit test with a recorded-shape fake that a brain-issued `camera` call on a non-addressed turn produces a follow-up request carrying the image and that answering it with an empty response makes no speech. If it cannot be done without Rocky speaking or without a second generation, stop here.
- [ ] **Step 2:** Write `test_enroll_then_identify_same_person`, `test_two_people_are_told_apart`, `test_unknown_face_is_not_stored` (identify on an unenrolled face returns `name=None` and the store file is byte-identical afterwards), `test_no_face_returns_empty`, `test_routes_refuse_when_camera_disabled`, `test_silent_look_never_reaches_llm`. Use a few small synthetic or permissively licensed face images in `tests/fixtures/faces/`; mark the tests `skip` with a clear reason when the model files are absent. Run, fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run tests, pass.
- [ ] **Step 5:** Commit `feat(faces): opt-in local face recognition feeds gaze`.

### Task 6: Stop re-reading the prompt every turn

**Files:**
- Modify: `familiar_brain/persona.py` (`render_system_prompt`, line 72), `familiar_brain/app.py` (`_instructions`, line 558)
- Test: `tests/test_persona.py`, `tests/test_app_knowledge.py`

**Interfaces:**
- Produces: `render_system_prompt(...)` returns the same content with the order changed: everything that is identical from turn to turn first (persona, rules of speech, campaign profile, behaviour dials, mode block), then one marker line `--- context for this line ---`, then the retrieved context and the per-turn speaker line last. Signature unchanged.

- [ ] **Step 1:** Write `test_prompt_prefix_is_stable_across_contexts`: render with two different contexts and speaker roles; the common prefix is at least 70% of the shorter string's length. Write `test_prompt_still_contains_context_and_rules`. Run, first fails.
- [ ] **Step 2:** Implement the reorder. Check that the llama request body already sets `cache_prompt` (add `"cache_prompt": true` in `familiar_brain/upstream.py` if it is not there).
- [ ] **Step 3:** Run tests, pass. Live check for Task 14: on the second addressed turn `llama.log` should show prompt eval under 800 tokens.
- [ ] **Step 4:** Commit `perf(prompt): stable prefix so llama reuses its cache`.

### Task 7: Measure what the table feels

**Files:**
- Modify: `familiar_brain/timing.py`, `familiar_brain/app.py` (the streaming generator near lines 820-840), `scripts/run_s2s.py`
- Create: `scripts/latency_report.py`
- Test: `tests/test_timing.py`, `tests/test_latency_report.py`

**Interfaces:**
- Produces: `TurnTimer.mark_once(name: str) -> None`; the turn record gains `first_token_ms`. Brain log lines gain a wall-clock timestamp (ISO, local) by configuring the root handler format once in `create_app`.
- Produces: `scripts/latency_report.py <run_dir>` prints, per addressed turn, `speech_end -> final transcript -> brain request -> first token -> response done`, the count of cancellations inside that turn, and p50/p90 of `speech_end -> first token`. It parses the s2s lines "Speech soft-ended", "Transcription completed", "speech during pending response: cancelled" and the brain's timing JSON.

- [ ] **Step 1:** Write `test_first_token_recorded_once`, and `test_latency_report_on_fixture` using a 120-line excerpt of the 2026-11-26 `s2s.log` around 19:05:14 to 19:05:25 (the "Rocky, are you ready?" turn) saved as `tests/fixtures/s2s_turn53.log`; assert it reports 2 cancellations and a speech-end to response-done time between 4 and 7 s. Run, fail.
- [ ] **Step 2:** Implement.
- [ ] **Step 3:** Run tests, pass. Run the report on the full 2026-11-26 run dir and record p50/p90 as the "before" row in `docs/deviations.md`.
- [ ] **Step 4:** Commit `feat(timing): first-token time and a per-turn latency report`.

### Task 8: Table talk no longer cancels Rocky's reply

**Files:**
- Modify: `scripts/run_s2s.py` (new `patch_reply_protection`, registered in `apply_s2s_patches()`), `scripts/start_all.sh` (S2S_ARGS), `familiar_brain/responses_api.py` (a marker the patch can see)
- Test: `tests/test_run_s2s.py`, `tests/test_start_all_vad_args.py`

**Interfaces:**
- Produces: `patch_reply_protection(vad_cls: type[Any], router_mod: Any) -> bool`. Rule: once the brain has started a spoken reply for a turn (the response stream has produced its first output text delta), resumed speech does not reopen that turn and does not cancel the response until the reply has been speaking for `FAMILIAR_BARGE_IN_AFTER_S` (default 1.0) and the new speech lasts at least `FAMILIAR_BARGE_IN_MIN_MS` (default 700) of active audio, or its live transcript contains one of the persona aliases. Tool-only and empty responses (ignored lines) are never protected, so normal turn stitching for table talk is unchanged.
- `start_all.sh`: `--smart_turn_max_wait_ms 800` (was 1200). Leave `--unanswered_reopen_ms 1500`.

- [ ] **Step 1:** Read the code paths first and write down the exact hook points in the task's deviation entry: `VADHandler._should_reopen_current_turn` (already wrapped at `run_s2s.py:95-147`), and in `api/openai_realtime/websocket_router.py` the branch that logs "speech during pending response: cancelled, queue flushed". If the reply-started state is not reachable from either hook without editing s2s, fall back to the smaller change: protect any turn whose brain response carried text, keyed by response id recorded in the existing `LMOutputProcessor` patch.
- [ ] **Step 2:** Write `test_crosstalk_does_not_cancel_started_reply`, `test_named_interruption_still_cancels` (live transcript "rocky stop" during the reply cancels), `test_long_interruption_cancels_after_grace`, `test_ignored_turn_reopen_unchanged`, using the stub classes the file already uses for the VAD patch tests. Run, fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run tests, pass.
- [ ] **Step 5:** Commit `fix(s2s): crosstalk cannot cancel a reply that has started`.

### Task 9: Show Rocky heard you, at once

**Files:**
- Modify: `familiar_brain/motion.py` (`Choreographer.for_addressed`, lines 258-276), `config/persona.yaml` and `config/persona.example.yaml` (a short `ack` gesture)
- Test: `tests/test_motion.py`

**Interfaces:**
- Produces: an addressed turn always carries one gesture unless the gesture gap blocks it: the rule or classifier mood if there is one, otherwise the new `ack` mood (map it to the shortest attentive emotion in Pollen's library; pick by listing durations in the emotions dataset, and fall back to `play_emotion:attentive`). The gaze `("track", True)` from Task 3 already goes out on the same turn, so Rocky turns to the speaker and nods before the words arrive.

- [ ] **Step 1:** Write `test_plain_addressed_line_gets_ack`, `test_mood_rule_still_wins_over_ack`, `test_ack_respects_gesture_gap`. Run, fail.
- [ ] **Step 2:** Implement.
- [ ] **Step 3:** Run tests, pass.
- [ ] **Step 4:** Commit `feat(motion): acknowledge being addressed before the reply`.

### Task 10: Reactions that understand the line, without an LLM call

The LLM reaction call was unreliable and is off. bge-small embeddings are already loaded and take about 20 ms.

**Files:**
- Create: `familiar_brain/mood_match.py`, `config/mood_prototypes.yaml`
- Modify: `familiar_brain/app.py` (wire as `reaction_classifier` near line 291 when `[motion] reaction = "embed"`), `familiar_brain/config.py`, `config/brain.toml`
- Test: `tests/test_mood_match.py`

**Interfaces:**
- Produces: `class MoodMatcher(embed: Callable[[list[str]], np.ndarray], prototypes: dict[str, list[str]], *, threshold: float = 0.62, margin: float = 0.04)`; `MoodMatcher(text: str) -> str` returning a mood in `REACTION_MOODS + ("curious", "joyful", "angry")` or `"none"`. A mood wins only if its best prototype similarity is over `threshold` and beats the runner-up mood by `margin`. `config/mood_prototypes.yaml` holds 8 to 12 short table-talk examples per mood, written from real lines in the 2026-11-26 session (a death, a crit, a joke landing, a reveal, a betrayal, loot).
- Extend `REACTION_MOODS` in `motion.py` to include `curious`, `joyful`, `angry` (the persona already maps them).

- [ ] **Step 1:** Write `test_obvious_lines_map_to_moods` (6 hand-picked lines), `test_small_talk_is_none` ("pass the chips", "I got Taco Bell before this", "okay", "yeah"), `test_margin_blocks_ambiguous`, using a deterministic fake embedder, plus one `slow`-marked test with the real model. Run, fail.
- [ ] **Step 2:** Implement. Tune `threshold` on the full replay so that small talk stays quiet.
- [ ] **Step 3:** Run tests, pass.
- [ ] **Step 4:** Commit `feat(motion): embedding mood match for table reactions`.

### Task 11: Tune liveliness against the real night

**Files:**
- Modify: `config/brain.toml` (`[motion] min_gesture_gap_s`, `reaction_gap_s`), `familiar_brain/motion.py` only if a rule misfires in the replay
- Test: `tests/test_replay.py`

**Interfaces:**
- Consumes: `replay`, `MoodMatcher`, `GazeDirector`.

- [ ] **Step 1:** Write `test_replay_liveliness_targets` on the sample fixture: `gestures_per_hour` between 40 and 90, no single mood over 45% of gestures, `max_gestures_in_any_60s <= 4`. Run, fail.
- [ ] **Step 2:** Adjust the two gaps and the matcher threshold until the test passes and the full-session replay also lands inside the same bounds. Read 40 random fired reactions from the full replay and list any that are plainly wrong in the deviation entry; fix the prototype or rule that caused each.
- [ ] **Step 3:** Commit `tune(motion): about one reaction a minute on the recorded session`.

### Task 12: Rocky speaks like a creature, and answers what was asked

**Files:**
- Modify: `familiar_brain/persona.py` (speech rules in the stable part of the prompt), `familiar_brain/app.py` (reply text filter in the streaming generator), `familiar_brain/gate.py`, `config/lexicon.tsv`
- Test: `tests/test_persona.py`, `tests/test_gate.py`, `tests/test_app_integration.py`

**Interfaces:**
- Produces: `clean_spoken(text: str) -> str` in `familiar_brain/responses_api.py`: drops parenthesised or asterisked stage directions and a leading "Telepathically,"; applied to streamed text deltas with a small buffer so a split parenthesis is still caught. If nothing is left, the turn is spoken as nothing (empty response) and logged at INFO.
- Prompt rules added (exact wording): "Say only words Rocky speaks aloud. Never describe your own actions, never use brackets, never say 'telepathically'." and "When asked to roll, call the roll tool and then say the result in one short sentence."
- Gate: an introduction of Rocky ("this is Rocky", "meet Rocky", "say hi/hello, Rocky", "Rocky, say hi") is ADDRESSED. Add lexicon aliases for the mishearings of "Rocky" found by grepping the full 2026-11-26 session and `s2s.log` for near-misses around the recording's 00:27:24 mark (about 19:42 local); list what was found in the deviation entry.

- [ ] **Step 1:** Write `test_clean_spoken_strips_stage_directions` (the two real replies from the Evidence section), `test_clean_spoken_handles_split_delta`, `test_introduction_is_addressed`, `test_prompt_has_speech_rules`, `test_roll_request_offers_roll_tool` (the outgoing request to llama for "Rocky, can you roll the dice?" includes the roll tool and the rule). Run, fail.
- [ ] **Step 2:** Implement.
- [ ] **Step 3:** Run tests, pass.
- [ ] **Step 4:** Commit `fix(persona): no spoken stage directions; introductions and rolls handled`.

### Task 13: Integrate, review, verify

- [ ] **Step 1:** Merge lanes A, B, C into `rocky-gaze`. Run the full suite once; it must match or beat the baseline.
- [ ] **Step 2:** Run the full-session replay and the latency report; put the before and after rows side by side in `docs/deviations.md`.
- [ ] **Step 3:** Whole-branch review (superpowers:requesting-code-review) against the Review Focus list and Global Constraints. Fix only real bugs.
- [ ] **Step 4:** superpowers:verification-before-completion: show the final test output, and start `scripts/start_all.sh --skip-robot` long enough to see every component ready with the patches logged as applied, then stop it.
- [ ] **Step 5:** Push `rocky-gaze` and open a pull request. Do not merge; TJ merges after Task 14.

### Task 14: Live checks with the robot (TJ)

- [ ] `python scripts/probe_robot.py` with the robot on. If `has_doa` is false, update the robot's daemon from the dashboard and probe again.
- [ ] Sit two or three people around Rocky and talk among yourselves for five minutes. Pass: Rocky looks around and glances toward whoever is talking; it never holds one face for more than about 8 s unless that person is talking to it.
- [ ] Say "Rocky, are you ready?" while someone else keeps talking. Pass: Rocky turns and nods at once and starts speaking within about 2 s; `python scripts/latency_report.py data/logs/latest` shows 0 cancellations on that turn and prompt eval under 800 tokens from the second addressed turn on.
- [ ] Say "Rocky, stop" mid-reply. Pass: it stops.
- [ ] "Rocky, roll a d20." Pass: a number, no stage directions.
- [ ] Optional, with everyone's agreement: turn the camera on in the Companion UI, enrol yourself, and check Rocky turns to you when you address it from the side. "Forget faces" must empty `data/faces.json`.

## Overnight run prompt

Paste into Claude Code in the repo, with Opus and the highest effort selected in `/model`:

> Execute docs/superpowers/plans/2026-12-09-rocky-gaze-expression-latency.md end to end overnight. Load superpowers:using-superpowers, then run it with superpowers:subagent-driven-development and superpowers:dispatching-parallel-agents exactly as its "Lanes" section says: Tasks 0 and 1 first, then lanes A, B and C in parallel worktrees, then Task 13. Every implementer uses superpowers:test-driven-development and the karpathy-guidelines skill, reads the code a task names before changing it, and uses superpowers:systematic-debugging on any failure the plan did not predict. A fresh reviewer checks each task against its tests, its Interfaces block and the Global Constraints before the next task in that lane starts. Do not ask me questions; if a task cannot be done as written (Task 5 has an explicit stop rule), skip it, record why, and continue. Do not merge to main and do not attempt Task 14. Finish with the pull request link, before and after test counts, the before and after replay and latency numbers, one line per task, and anything skipped.
