# Deviations from Plan 1

Every departure from `plans/2026-09-10-reachy-familiar-plan-1-core.md`, with the reason
and where to check it. Plan 1's own test total was 49; the suite now runs 68, the extra
19 being the tests that cover the defects below. Sections A to C came from reading the
plan and the installed packages; section E came from running the real stack.

## A. Defects found in the plan's code

Each was demonstrated by writing the test first and watching it fail against the
plan's code verbatim, then fixed.

### A1. `initiative.run({"action": "show"})` on an empty tracker

The plan ends the show branch with
`("Order: " + ", ".join(...)) or "Order is empty."`. The left operand is never
falsy, because the label itself is a non-empty string, so the fallback is dead code
and an empty order spoke as a dangling `Order: `.

Observed before the fix: `AssertionError: empty order rendered as a dangling label: 'Order: '`.

Fixed in [initiative.py](familiar_brain/tools/initiative.py) by branching on the row
list. Covered by `test_show_on_empty_order_is_readable`.

### A2. Brain-tool argument frames leaked to the robot

`Upstream.stream` hid brain-tool events by inspecting `ev["item"]`. A real
llama-server stream announces the item once (`response.output_item.added`, which
carries `item`) and then emits `response.function_call_arguments.delta` and
`.done`, which identify their item by `item_id` and carry **no** `item` key. Those
two frames therefore fell straight through to the client, so the robot would
receive argument frames for `roll`, a tool it has no implementation for. The plan's
own test did not catch it because its fake only emitted `output_item.done`.

Observed before the fix: `brain tool argument frames leaked to the client:
['response.function_call_arguments.delta', 'response.function_call_arguments.done']`.

Fixed in [upstream.py](familiar_brain/upstream.py) by recording hidden item ids as
items are announced and suppressing anything that references them. Covered by
`test_brain_tool_argument_frames_do_not_leak`.

### A3. Truncated stream when the tool round budget is spent

If the model kept requesting a brain tool for all `MAX_TOOL_ROUNDS + 1` rounds, the
loop fell out having consumed the last `response.completed` without forwarding it,
leaving the client on a stream that simply stopped.

Observed before the fix: `stream ended on response.created`.

Fixed by emitting a terminating `response.completed` after the loop, with a warning
log. Covered by `test_stream_always_terminates_with_completed`.

### A4. `POST /api/session/end` with no active session returned 500

`SessionLog.path` raises `RuntimeError`, which Flask renders as a 500. Now a 409
with an explanatory body. Covered by `test_session_end_without_a_session_is_a_clean_error`.

## B. Contract gaps against the installed speech-to-speech

Found by reading the installed 1.0.0 source rather than the design document. Full
detail in [protocol-notes.md](docs/protocol-notes.md).

### B1. Non-streaming `/v1/responses` is mandatory

`ResponsesApiModelHandler.warmup()` runs at pipeline startup and calls
`responses.create(...)` with **no** `stream` argument, expecting a JSON `Response`
body. The compaction helper does the same and reads `response.output_text`. The
plan's handler returns `text/event-stream` unconditionally, so the pipeline would
have failed to start.

Added `wants_stream`, `response_json` and `idle_response_json` to
[responses_api.py](familiar_brain/responses_api.py), `Upstream.complete` to
[upstream.py](familiar_brain/upstream.py), and a non-streaming branch in
[app.py](familiar_brain/app.py). Covered by three tests including
`test_warmup_shaped_request_gets_a_json_response_not_sse`.

### B2. `call_id` must be client-supplied and prefixed `call_`

`speech_to_speech/LLM/chat.py` raises `ChatItemError` otherwise. The plan already
used a `call_` prefix, so this is a pin rather than a change, asserted now by
`test_idle_events_call_id_is_client_supplied_with_call_prefix` so a future edit
cannot quietly break it.

### B3. The client owns the tool round trip for robot-side tools

Confirmed at `base_openai_compatible_language_model.py:543`. This validates the
plan's Task 11 interception design for brain-side tools: the robot cannot execute
`roll`, `initiative` or `note`, so the brain must run them itself and never expose
them. No code change, question closed.

### B4. The installed CLI differs from the design document

There is no `--mode realtime`. The realtime server is the `serve` subcommand. All
other flags the project needs survive, and `--stt`, `--tts` and `--llm_backend`
already default to the wanted values. `scripts/start_all.sh` uses the real
interface.

## C. Environment adaptations

### C1. Scaffolded into this repo

Plan Task 0 Step 1 creates a fresh repo at `~/code/reachy-familiar`. This repo
already existed for this project, so the package was scaffolded here and `uv init`
skipped in favour of writing `pyproject.toml` directly. The design spec was copied
to `docs/superpowers/specs/` because the plan references it there.

### C2. WSL2 needed reconfiguring, recorded in `%USERPROFILE%\.wslconfig`

Two blocking problems, both outside the plan's scope:

- **Networking.** The robot sits at 10.0.0.100. Under WSL2's default NAT the distro
  had 192.168.94.249, which the robot cannot route to, so nothing bound inside WSL
  was reachable no matter the bind address. The plan's `hostname -I` step would have
  handed the robot an unreachable address. `networkingMode=mirrored` gives the
  distro the host's own LAN address, 10.0.0.168.
- **Memory.** The default ceiling was 7 GB, too small for Parakeet plus Qwen3-TTS
  plus llama-server. Raised to 12 GB on a 16 GB host.

Delete that file and run `wsl --shutdown` to revert. `scripts/check_env.sh` now
fails loudly on either condition rather than letting a table session discover it.

### C3. Stack installed without sudo

The distro had no `pip`, `gcc`, `cmake` or `nvcc`, and `sudo` requires a password
this session does not have. So no apt and no source build of llama.cpp. Instead:
miniforge to `$HOME`, then the conda-forge `llama.cpp` **cuda130** prebuilt, and
`uv` to `$HOME/.local/bin` with speech-to-speech in its own venv. Paths are in
[versions.md](docs/versions.md). `check_env.sh` looks there before `PATH`.

### C4. A separate Linux venv for running the brain

The repo lives on the Windows filesystem, so its `.venv` holds Windows binaries and
cannot run in WSL. Running sets `UV_PROJECT_ENVIRONMENT=$HOME/.venvs/brain`, which
keeps the Windows `.venv` usable for the Windows test run. The suite passes in both:
Windows (Python 3.11.6) and WSL2 (Python 3.12.3).

### C5. Windows paths inside TOML

`tests/test_app_integration.py` interpolates `tmp_path` into a TOML basic string.
A raw Windows path makes `\U` and `\s` escapes that `tomllib` rejects. The fixture
uses `.as_posix()`, which parses on both platforms.

### C6. `.gitattributes` forces LF on `*.sh`

The scripts run in WSL; a CRLF checkout breaks the shebang.

### C7. Real emotion names in `persona.example.yaml`

The plan's placeholders (`happy`, `surprised`, `thinking`, `proud`) are not in the
robot's library. The live dataset
`pollen-robotics/reachy-mini-emotions-library` on robot firmware 1.10.0 supplies
`laughing1`, `surprised1`, `thoughtful1`, `proud1`. Plan 3 should also note
`attentive1`, `attentive2`, `curious1`, `waiting` for the attend routine and
`sleep1` for the mute cue.

### C8. `check_env.sh` scope

Kept the plan's checks and added networking mode, memory ceiling, CUDA backend
presence and robot reachability, since each is a failure mode actually hit here.

## D. Design-document open items now answered

From section 12 of the design spec, closed by inspecting the live robot and the
installed packages rather than by guessing:

| Open item | Answer | Evidence |
|---|---|---|
| Does the SDK expose sound direction from the mic array? | Yes | `GET /api/state/doa` on the robot daemon |
| How is `head_tracking` toggled? | Three daemon endpoints | `/api/media/tracking/enable`, `/disable`, `/face` |
| Does Gemma 4 E4B GGUF have a multimodal projector? | Yes | `mmproj-gemma-4-E4B-it-{BF16,Q8_0}.gguf` in `ggml-org/gemma-4-E4B-it-GGUF`, so Plan 3 needs no SmolVLM2 |
| Which emotion names exist? | 84 moves enumerated | `/api/move/recorded-move-datasets/list/...` |
| Does speech-to-speech do the tool round trip? | Yes, for robot-side tools | `base_openai_compatible_language_model.py:543` |
| Which Responses events are consumed? | Exactly three | `responses_api_language_model.py:178-193` |

Also newly available and worth considering in a later plan: `/api/media/wobbling/{enable,disable}`
for idle liveliness, and speech-to-speech's `--smart_turn` turn detector, which may
do better than a fixed VAD threshold at a noisy table.

## E. Found by running the real stack, not by reading it

These only surfaced once Gemma, Parakeet and Qwen3-TTS were actually running. Each
change below is backed by a measurement recorded in [versions.md](docs/versions.md).

### E1. `--jinja` is required or no tool can ever fire

Without it llama-server ignores the `tools` array entirely and returns
`tool_calls: null` with empty content, despite the model's own chat template
declaring tool support. Verified both ways against the live server. Added to
`scripts/start_all.sh` with a comment, because a future tidy-up that drops it would
silently disable `roll`, `initiative` and `note` rather than fail loudly.

Related, and worth knowing: llama.cpp's `/v1/responses` accepts only the **flat**
Responses-style tool schema. The nested Chat-Completions shape returns HTTP 500,
`Failed to parse tools: key 'name' not found`. The brain already sent the flat form,
so no change was needed, but the error message is unhelpful enough to record.

### E2. Gemma 4 is a reasoning model, which broke both latency and tool use

Left alone it emits a `reasoning` output item before anything else, spending the
output budget thinking and then answering in prose. Two consequences, both fixed by
defaulting `reasoning: {"effort": "none"}` on upstream requests:

| | before | after |
|---|---|---|
| addressed turn, first token | 9278 ms | 183 ms |
| addressed turn, total | 9780 ms | 620 ms |
| follow-up turn, total | 8557 ms | 505 ms |

The design document's latency ceiling is 2.5 s with a 1.5 s target. Before this the
brain missed the ceiling by roughly 4x; after it, every addressed path including
tool round trips lands under a second. A client that sets `reasoning` itself, via
speech-to-speech's `--responses_api_reasoning_effort`, still wins.

### E3. The familiar invented dice results 5 times in 12

With the persona as the plan shipped it, the model called the `roll` tool in only
**7 of 12** live trials and made a number up in the other five. Design 4.5 says the
tool does all arithmetic and the model reports its total verbatim, so this is a
correctness failure, not a style one, and a bad one for a table that has to trust
the thing.

Adding a tool-use line to the **non-overridable** fixed blocks in `persona.py` took
it to **12 of 12**. It sits in the fixed blocks rather than `persona.yaml` precisely
so a future persona cannot delete it. Temperature 0 was also tried and added nothing
over the instruction.

Confirmed end to end afterwards: four consecutive dice turns, every spoken number
matching the tool's own total, advantage correctly keeping the higher of two dice.

### E4. Nothing recorded what the familiar actually rolled

The tool registry executed tools and returned the result to the model, but logged
nothing, so there was no way to audit a disputed roll after the fact. It now logs
every call and result at INFO. This also exposed that my first attempt at verifying
dice execution, grepping the brain log, was checking for something the code never
wrote. The registry now writes it.

### E5. The gate classifier was timing out on every turn

`classify_timeout_s` is 0.6 and the classifier call was taking about 286 ms warm but
exceeding the budget whenever slot two was cold or contended, which silently forced
every layer 3 decision to IGNORE. That is the designed fail-safe, so nothing looked
broken, but AMBIENT could never fire and an addressed line that omitted the name was
always missed. Adding `reasoning_effort: none` to the classify body took it to 59 ms,
about a tenfold margin. The timeout value itself is left alone for the Plan 4 tuning
pass.

### E6. The follow-up window never closed, so the familiar answered everything

This is the most serious thing the live run turned up, and it is a flaw in the design
rather than in the plan's transcription of it.

Design section 5, layer 2, opens the gate when "the familiar finished speaking fewer
than N seconds ago". Speaking is what re-arms that window. At a table where somebody
says something every few seconds, the window therefore never closes: the familiar
speaks, which re-arms it, so the next utterance is ADDRESSED, so it speaks again.

Observed live, six consecutive turns, none of them addressed to it:

```
{"gate_ms": 0.0, "generation_ms": 359.4, "decision": "ADDRESSED", "spoke": true}
{"gate_ms": 0.0, "generation_ms": 583.1, "decision": "ADDRESSED", "spoke": true}
{"gate_ms": 0.0, "generation_ms": 370.6, "decision": "ADDRESSED", "spoke": true}
... and so on
```

`gate_ms: 0.0` is the tell: no classifier call, the window alone was granting every
turn. This fails the design's own headline success criterion, "speaks zero times when
not addressed", and it would have done so for a whole four-hour session.

The plan's integration test could not catch it, because it simulates the window
closing by reaching into state and subtracting sixty seconds. Nothing in the code ever
closed it.

Fix: cap the number of consecutive follow-up grants, `max_follow_ups` in
`[gate]`, default 3. Naming the familiar, or pressing Speak Now, resets the count and
starts a fresh conversation. After the cap the gate hands back to the classifier.
Covered by `test_follow_up_window_does_not_chain_forever` and
`test_explicit_address_resets_the_follow_up_chain`.

**This one is worth TJ's judgement.** A cap of 3 preserves a natural short exchange
while guaranteeing the chain ends. If a different shape is wanted, for example
anchoring the window to the last time the familiar was named rather than to the last
time it spoke, that is a design decision rather than a bug fix.

### E7. The startup warmup probe opened the window before anyone spoke

Related, and the thing that exposed E6. The client's `warmup()` sends "Hello" at
pipeline startup. The classifier called that ADDRESSED, the brain answered it, and the
non-streaming path called `mark_spoke`, so the follow-up window was already open before
a single word had been said at the table. The first real utterance was then treated as
a follow-up.

Fix: the non-streaming path no longer calls `mark_spoke`. It serves the warmup probe
and history compaction, neither of which is speech in the room. Covered by
`test_warmup_does_not_open_the_follow_up_window`.

### E8. The layer 3 classifier read Dungeon Master narration as something to react to

Once E5 made the classifier actually respond instead of timing out, its judgement
became visible and it was poor. Scored against twelve labelled lines of table talk:

| Prompt | score | notes |
|---|---|---|
| the plan's wording | 7/12 | called narration such as "You see a rusted iron door" AMBIENT |
| revised wording | 10/12 | both misses fall toward silence |

The revised instruction states plainly that almost everything at the table is between
the humans, lists Dungeon Master narration and rules questions as IGNORE explicitly,
and ends with "when in doubt answer IGNORE". Both of its remaining misses are
conservative: it stays silent on "Roll me a d20 would you?" and on a burst of alarm it
could have reacted to. Given the design asks for zero uninvited speech, erring that way
is the right trade. The two misses are worth revisiting in the Plan 4 tuning pass.

### E9. The classifier's context window made it worse, not better

Design section 5 says layer 3 sends "the last four segments". Once E8's prompt was in
place the familiar still spoke uninvited, and the cause was the context itself: as soon
as any earlier segment named the familiar, the model read every line after it as part
of one continuing conversation. Live example, verdict ADDRESSED on plain narration:

```
- Understudy, roll me a d20 with advantage.
- Hello
- the door creaks open somewhere in the dark
```

Scored on twelve labelled lines, several of them carrying exactly that contamination:

| Classifier input | score | would speak uninvited |
|---|---|---|
| last four segments, as the design specifies | 4/12 | 7 times |
| the last line alone | 11/12 | **0 times** |

An explicit "the earlier lines are context only" caveat helped but did not close it:
7/10 with 3 uninvited. Dropping the context entirely did.

This is safe because layers 1 and 2 already handle the two cases the context was there
to serve: layer 1 catches the familiar being named, and layer 2 catches the moment just
after it spoke. Layer 3 only ever sees the residue, and for that the last line is the
whole question. `Gate` still hands the classifier the recent segments, so reinstating
context later is a one-line change.

The single remaining miss is conservative: "He went down! Get him up, get him up!"
reads as IGNORE rather than AMBIENT, so the familiar stays still instead of reacting.
Worth revisiting in the Plan 4 tuning pass, along with E8's two misses.

---

# Deviations from Plan 2

`plans/2026-09-11-reachy-familiar-plan-2-live-loop-and-knowledge.md` and its
`revision-b` companion. Same rule as above: the behaviour the plan asks for, tested
first; the structure of the code as it actually stands.

## P1. The follow-up window anchors to naming (Task 1)

Replaces design section 5 layer 2, and supersedes the cap-only fix recorded in E6.
The window now opens when the familiar is named, aliased, or armed by Speak Now, and
its deadline is fixed at that moment plus `follow_up_window_s`. The first reply after
naming may push the deadline out once; later replies do not. `max_follow_ups` survives
as a second guard for a rapid exchange inside a single open window.

E6 capped the chain but left it anchored to speech, so a burst of three uninvited
replies was still reachable after any single naming. Anchoring removes the re-arm
entirely: after the window closes, only naming reopens it.

Covered by `tests/test_gate_anchoring.py`, four tests.

### P1a. The counter keeps its Plan 1 name

The plan's snippet calls it `state.follow_up_grants`. The attribute already existed
as `state.follow_ups` with `reset_follow_ups()` and `count_follow_up()`, so those were
kept and `mark_named` calls `reset_follow_ups()`. Behaviour is what the plan specifies;
only the spelling differs.

### P1b. The plan's own anchoring test did not exercise the extension

`test_reply_to_reply_does_not_re_arm_window` as written calls bare `st.mark_spoke()`,
which stamps `time.time()`. No fake clock can reach that value, so
`last_named_at <= spoke <= deadline` was always false and the single-extension branch
was never entered. The four assertions still passed, for the wrong reason. Every
`mark_spoke` in the anchoring tests now passes an explicit `at=`.

### P1c. Five Plan 1 tests needed the clock advanced

Predicted by the plan and confirmed: `test_alias_word_boundary_only`,
`test_speak_now_arms_one_turn`, `test_follow_up_window_open_then_closed`,
`test_classifier_used_only_when_earlier_layers_say_no`, and
`test_mock_session_speaks_only_when_addressed`. Each named the familiar and then
expected IGNORE on the next line with the clock frozen. Fixed by advancing a mutable
clock past the window, or in the integration test by backdating `last_named_at`
alongside `last_spoke_at`. No assertion was weakened. The stale docstring on
`test_follow_up_window_does_not_chain_forever`, which described the speech anchoring
this change removes, was rewritten to describe what the test now pins.

## P2. Revision B's `nephria-context/` is this repo's `plans/0*.md` (Task R1)

R1 copies the curated set from `nephria-context/`. No such directory exists. The set is
`plans/00-README.md` through `plans/09-lexicon.md`, which `plans/00-README.md` itself
confirms: "every file here can be dropped into `data/notes/` and indexed as-is". Those
ten files were copied, not moved, and `05-house-rules.md` became
`data/notes/homebrew/house-rules.md`.

R1 also moves "the seven recorder .txt files" into `data/raw/`. No such files exist
anywhere in the repo, so `data/raw/` was created empty. Nothing was lost; there was
nothing to move.

### P2a. `data/notes/` is not tracked by git

`.gitignore` has excluded `data/` since Plan 1, so the curated corpus is local only and
a fresh clone starts with no notes. The tracked source of truth stays `plans/0*.md`.
`docs/notes-policy.md` gained a "Seeding a fresh clone" section with the three commands
that rebuild the working copy, and a warning that anything written into `data/notes/`
afterwards, session recaps most of all, exists on one machine until somebody writes it
back into `plans/`.

## P3. Task ordering: R2 and R4 partly land inside base Task 10

Revision B slots R2 before base Task 9 and R4 before base Task 10, but R2 Step 4 edits
`knowledge.CORPORA` and R4 Step 5 adds an assertion to `tests/test_app_knowledge.py`,
and base Task 10 is what creates both of those files. Writing them twice would have been
theatre, so:

- R2's `index_notes` change ran in its own commit before Task 9, as the revision asks.
- R2's `CORPORA = ("homebrew", "rules", "notes", "sessions")` was written into
  `knowledge.py` when Task 10 created it, together with R2's ordering test.
- R4's `lexicon.py`, `config/lexicon.tsv` and config wiring ran before Task 10; R4's
  `app.py` wiring and its integration assertion landed in Task 10's commit, because both
  tasks edit the same handler and editing it twice invites a merge error for no gain.

Likewise R3 replaces base Task 9's `lookup_rule.run` outright, so only the R3 version was
ever written and the two tasks share one commit.

## P4. `[paths] players` instead of a hardcoded path (Task R5)

R5 has `create_app` pass `load_players("config/players.txt")` literally. That resolves
against the working directory and would let a real `config/players.txt` change what the
test suite does. It is now `cfg.paths.players`, defaulted to `"config/players.txt"`, so
the default behaviour is identical and the integration fixture can point somewhere else.
`paths.lexicon` is defaulted the same way and for the same reason.

## P5. `pymupdf` rather than `fitz`

Both plans' snippets `import fitz`. The installed PyMuPDF emits a DeprecationWarning for
that name and asks for `import pymupdf`. Used in `familiar_brain/chunking.py` and
`tests/test_chunking.py`. No behavioural difference.

## P6. Corpus scoping had to move inside the KNN query (Task 6)

The plan filters by corpus in SQL *after* taking the `k * 8` nearest neighbours, and
notes that the over-fetch is there "to keep recall when corpora are mixed". It does not.
Demonstrated with a test before changing anything: with 2000 rules chunks indexed beside
one notes chunk, all sharing vocabulary with the query, every candidate came back a rules
chunk and `search(corpus="notes")` returned **zero** hits. In production that is the
normal shape of the store, two SRDs against a handful of notes, so `recall` and the
notes and sessions lines of the "What you know" block would have been silently empty.

`corpus` is now a `vec0` metadata column, verified supported on sqlite-vec 0.1.9, so the
KNN search itself is scoped. Over-fetch is still needed, because `weight` can lift a
slightly more distant chunk, but it is now `k * 4` *within the corpus* rather than a
global candidate set. Covered by
`test_search_still_finds_a_small_corpus_beside_a_large_one`.

A store built before this change has the old `vec` schema and will not pick up the new
column, since `CREATE VIRTUAL TABLE IF NOT EXISTS` does not migrate. Delete
`data/familiar.db` and reindex. No such store existed when this landed.

## P7. Tests added beyond the plan's list

Each covers a public function or endpoint the plan created but did not test, which the
repo's review standard requires:

- `test_label_session_enter_keeps_the_gate_decision`, and
  `test_gate_report_with_no_spoken_turns_reports_none_not_a_crash` (empty latency list).
- `test_missing_file_is_an_empty_lexicon` and `test_canonical_spelling_is_left_alone`.
- `test_homebrew_files_are_skipped_on_a_second_pass_too`: `sources()` is per corpus, so
  without merging both corpora every reindex would re-chunk the house rules.
- `test_build_context_names_the_edition_of_a_rules_hit`.
- `test_summarise_twice_does_not_duplicate_chunks` and
  `test_purge_of_an_unknown_session_is_false_not_an_error`.
- `test_session_end_summarises_in_the_background`, `test_sessions_listing_then_purge`,
  `test_purge_of_an_unknown_session_is_false`, `test_reindex_endpoint_reports_counts`,
  `test_retrieval_is_timed_and_the_tools_are_offered`: the five endpoints Plan 2 adds.
- `test_lexicon_corrects_the_logged_and_forwarded_text`: R4's integration assertion,
  widened to check the session log as well as the forwarded request.

## P8. Lexicon entries that can fire on ordinary words

Implemented exactly as R4 specifies, but three of its variants are common English:
`sticks` becomes Styx, `Gem` becomes Jam, `Molar` becomes Alar. "We gathered sticks for
the fire" will be corrected to "Styx". The fuzzy pass is guarded (six characters
minimum, 0.86 similarity, canonical spellings left alone) but the exact-variant pass is
not, by design, because those are the mishearings the table actually produced. Worth
watching at the live loop: the Vocabulary line in `docs/live-loop.md` is what settles it,
and dropping a variant is a one-line edit to `config/lexicon.tsv`.

## P9. The retrieval seam, and what was not run

`indexing.open_store(cfg)` is the single seam the app and the CLI share, and the one
`tests/test_app_knowledge.py` monkeypatches to a `FakeEmbedder`-backed store. No test
downloads a model.

Three steps need a human in the room or files that cannot be redistributed, and were
deliberately not run:

- **Task 4, the live loop.** Needs the robot, the room, and TJ reading
  `docs/live-loop.md` aloud. `tests/fixtures/live_session_1.jsonl` does not exist yet.
- **Task 8 Step 5, indexing the SRDs.** The PDFs are not in the repo and are not
  redistributed. `README.md` carries the CC-BY-4.0 attribution and the two index
  commands. The `rules` corpus is empty until they are run, so `lookup_rule` currently
  answers from `homebrew` only.
- **Task 11 Step 6, summarising the real transcript**, and **Task 12 Step 4, the live
  check.** Both depend on Task 4.

What was run instead: the notes corpus was indexed for real with `BgeEmbedder` and
spot-checked across both corpora, recorded in [versions.md](docs/versions.md) under
"Notes index, first build". The `slow` embedder test was run once and passes.

## P10. `gate-report` survives a missing brain log (Task 2)

Found by running the CLI against a real session file rather than a fixture.
`docs/live-loop.md` has you type the brain log path by hand, and it lands after
labelling is already done, so a typo or a wrong platform threw
`FileNotFoundError: data\brain.log` and lost the whole report. On this Windows checkout
the file does not exist at all, because the service that writes it runs in WSL.

`gate_report` now reports the counts regardless and adds `"brain_log_missing": true`,
so a null latency cannot be read as "latency was fine". Covered by
`test_gate_report_says_so_when_the_brain_log_is_missing` and
`test_gate_report_omits_the_missing_flag_when_the_log_is_there`.

## P11. The embedder loads in 11.9 seconds, and it was loading on the first turn

Found by running the suite one more time before merging, after the model had been
downloaded. `tests/test_app_integration.py` started failing on its follow-up row with
`assert 'idle_do_nothing' not in ['idle_do_nothing']` and a
`retrieval failed: [Errno 2] No such file or directory` in the captured log.

The cause was not the test. That fixture never monkeypatched `indexing.open_store`, so
Task 10's wiring gave it a real `BgeEmbedder`, and `build_context` was loading the model
inside the turn. Measured on this machine:

| | first embed | warm embed |
|---|---|---|
| `BgeEmbedder` | 11863 ms | 21 ms |

Twelve seconds inside an addressed turn is two things at once. It is far past the design
section 11 ceiling of 2.5 s. More quietly, it is longer than the whole 8 s follow-up
window, so the window opened by the naming turn had already closed by the time the
player's follow-up arrived, the classifier judged it cold, and the familiar ignored it.
That is the exact failure the test caught, on the first live turn of every session.

Two fixes:

- `indexing.warm_store(store)` forces the load, and `open_store` calls it, so the cost
  is paid during `create_app`, behind the `/api/state` health check that
  `scripts/start_all.sh` already waits on for up to 600 s. The health check now goes
  green only when the brain can actually retrieve, which is the better contract anyway.
  A warm-up failure is logged and swallowed: a brain that will not start is worse than
  one with no memory. Covered by `test_warm_store_loads_the_embedder_up_front`,
  `test_warm_store_survives_an_embedder_that_cannot_load`, and the slow
  `test_open_store_returns_an_already_loaded_embedder`.
- The Plan 1 integration fixture now monkeypatches `open_store` to a `FakeEmbedder`
  store, as `tests/test_app_knowledge.py` already did. No test loads a 130 MB model or
  touches the network. The default suite went from 26 s to 16 s as a side effect.

Worth saying plainly: the earlier green suite was partly hollow. Retrieval was failing
on every turn of that test and the `except Exception` in `_instructions` was swallowing
it exactly as designed, so nothing looked wrong. The graceful degradation is right, but
it means a silent retrieval failure is invisible from the test suite alone. The
`retrieval_ms` mark in the brain log is what exposes it live, and
`test_retrieval_is_timed_and_the_tools_are_offered` pins that the mark exists.

## P12. File 10, the DM's canon, reaches the brain (2026-10-02)

`plans/10-nesh-canon.md` arrived with a "Canon corrections" section in `00-README.md`
and twelve new rows in `09-lexicon.md`. None of it was in `data/notes/`, and the seed
recipe in `docs/notes-policy.md`, `cp plans/0*.md`, would never have copied file 10.
The recipe now copies `plans/[0-9][0-9]-*.md`, which takes 00 to 10 and leaves out the
dated plan documents. Running it in a scratch directory reproduces today's `data/notes/`
exactly, line endings aside.

Retrieval tags a chunk with its corpus and heading, never its file, so a chunk from
`03-nephria-city.md` saying "North Reach Plaza" would reach the model with the same
authority as file 10. The `data/notes/` copies of 03 (two lines) and 09 (one row) now say
Northreach Crossing; `plans/` is untouched, and the recipe repeats the rename (with
`perl -pi -e` since P16).
No other superseded spelling was found: Thanatos appears only as a lexicon variant.

`config/lexicon.tsv` gained the canon's likeliest mishearings: the old settlement name
and its split forms, Thanatos, the Gatewarden, Maliburn and sennight split in two. Eris
and Nesh get no rows, being under the six-letter fuzzy floor with everyday neighbours
(iris, error, mesh, fresh). Neshians and sennights have bare canonical rows only so the
fuzzy pass cannot strip their plural. Covered by
`test_shipped_lexicon_corrects_heard_forms_of_the_nesh_canon`,
`test_shipped_lexicon_leaves_ordinary_words_near_the_nesh_canon_alone` and
`test_shipped_lexicon_keeps_the_plurals_of_the_nesh_canon`.

Reindexed with the real `BgeEmbedder` (4 files indexed, 7 unchanged). File 10 is the top
notes hit for "What is the Song?", "Who is Thatos?", "What are the Twelve Declarations?"
and "where is Northreach Crossing". The old name now reaches the prompt only inside
sentences that correct it. That check covered four questions only, and counted ranks, not
what reached the model; P16 found file 10 cut short at the prompt and still missing for
"what is a sennight", where it is not in the top three.

## P13. Rocky replies only when spoken to (2026-10-02)

Live on 2026-09-16 (`data/sessions/20260916-182232-0189cc.jsonl`), the one time in about
seventy lines that Rocky spoke uninvited was an 868 word segment: the transcriber had
merged minutes of table chatter, and in the middle of it players explained the familiar
to each other ("we're doing uh rocky", "What's his name, sorry? Rocky."). `_named()`
found the name anywhere in the segment, so the gate said ADDRESSED and Rocky generated
for a minute. Three changes, all in `familiar_brain/gate.py` and `llm.py`:

- **A naming must be spoken to Rocky, not about it.** In a run-on segment (over 60
  words, since P16) it counts only when at most 25 words follow it, since the line just
  said to the familiar is the last thing the transcriber glued on; words rather than sentences because transcripts often
  come back unpunctuated. The live segment had 64 words after its last "rocky". A small
  set of mention shapes, in the style of the adjective rules, also stop counting: the
  name introduced as a name ("his name is", "called", "named", "I call him"), "we're
  doing rocky", "talking about Rocky", the name alone answering "What's his name?", and
  a possessive ("Rocky's eyes are glowing"), except "Rocky's turn" and "Rocky's go".
  This does not stop every line about Rocky: a short third person statement ("Rocky is
  so cute", "I think Rocky is broken", "look at Rocky") still reads as a naming, since
  nothing in its words tells it from one said to Rocky. That is the limit of gating on
  the name, and `test_a_short_statement_about_rocky_still_reads_as_a_naming` pins it.
- **The classifier can no longer make Rocky speak.** `CLASSIFY_INSTRUCTION` offered
  ADDRESSED for "a direct question or command that only Rocky could be expected to
  answer", which supersedes part of E8. It now chooses only AMBIENT or IGNORE, keeping
  its lean to IGNORE, and `LLMClient.classify` no longer parses ADDRESSED. If any
  classifier still answers ADDRESSED, the gate logs it and returns IGNORE. Speech now
  needs a naming, the follow-up window after one, or Speak Now.
- **A run-on inside the follow-up window is chatter, not a follow-up.** Over 60 words
  (twenty seconds and more of unbroken speech; real follow-ups have run to about ten)
  goes to the classifier instead, and does not use up one of `max_follow_ups`.

The live row is kept verbatim in `tests/fixtures/live_uninvited_rocky.jsonl`, since
`data/` is not tracked. Covered by `tests/test_gate_spoken_to.py` and
`test_classify_only_tells_ambient_from_ignore`. The new instruction has not been scored
against the live model; its only job now is AMBIENT against IGNORE, and a miss either way
can cost a reaction but never a reply.

## P14. Head tracking is always on while Rocky is awake; Plan 3 D4 reversed (2026-10-02)

Plan 3 D4 had the face tracker on only while Rocky was addressed and for
`tracking_linger_s` after the follow-up window, and off otherwise so that a `move_head`
toward the daemon's sound direction could show on the other lines. TJ asked for the
face tracking to be always on. It now is, on every turn that carries a preface (IGNORE,
AMBIENT, ADDRESSED, the greeting and sight continuations), from the first line after
the brain starts, whoever that line was said to. Muted is asleep: tracking goes off on
the next turn, ahead of the sleepy cue, and comes back on at the turn after an unmute,
ahead of the welcoming cue. Toggles still go out only on a change, since a repeated
`head_tracking(true)` resets the app's speaking handoff.

`move_head` is invisible while the tracker owns the head at weight 1, so the glances
could never be seen again and went rather than stay as dead code: the glance path in
`attention.py`, `glance_item`, `robot.py` and its DoA reader (nothing else read the
daemon), the glance stamp in `BrainState` and in the revision rewind's `_PrefaceStart`,
and the `[robot]` section and `glance_gap_s` and `tracking_linger_s` keys in
`config/brain.toml`. The config loader still has to accept a local `brain.toml` that
has them, and unknown keys raise there, so it skips the `[robot]` section and drops the
two retired motion keys by name; any other unknown key still fails.

Covered by `tests/test_attention.py`,
`test_the_first_line_switches_tracking_on_even_when_nobody_spoke_to_rocky`,
`test_tracking_stays_on_across_every_kind_of_turn_with_no_repeated_toggle`,
`test_unmute_switches_tracking_back_on_ahead_of_the_wake_cue`,
`test_greeting_prompt_switches_tracking_on_ahead_of_the_wake_gesture_and_opens_no_window`,
`test_a_revised_first_line_nobody_spoke_to_rocky_still_switches_tracking_on` and
`test_a_brain_toml_with_the_retired_glance_keys_still_loads`. Smoke-test P2 now checks
that tracking stays on and sleeps with the mute, instead of the hand-back and glance.

## P15. More expression from the keyword rules, none over plain replies (2026-10-02)

TJ asked for Rocky to be more expressive. Live on 2026-09-16 (`data/brain.log`) the
reaction call answered none on 49 table lines, timed out at 1.5 s on 4 and chose a
reaction once, so nearly all of Rocky's expression between replies has to come from the
free keyword rules in `familiar_brain/motion.py`. Commit 164b7f7 stands: a plain reply
still plays no emotion.

- **More table rules.** Shock ("oh no", "oh my god", "what the hell", "are you
  kidding", "holy crap", and "no way" only as an exclamation of its own, so "no way to
  get across" is not a shock) plays surprised. A victory ("Let's go!" or "let's gooo"
  but not "let's go to the tavern" or "Okay, let's go.", a shouted "Yes!", "we did it"
  and "we won" where they end the sentence, "nailed it", "huzzah", "victory", "woohoo")
  plays the new `cheer` mood, success. (P16 narrows several of these.) "Killed it" is left out: at this table it is as
  likely the wolf that killed the horse. "Roll initiative" leans in with attentive;
  no reply follows a table line, so it plays over no speech. "Rest in peace", "that's so
  sad" and "she didn't make it" join sad, and a transcriber's "[laughter]" joins
  amused. The specific rules keep first place, so "oh no, he went down" stays scared.
- **`cheer` is a reaction mood.** It is in `REACTION_MOODS` and `REACTION_INSTRUCTION`,
  split out of amused ("funny, or a triumph for the party") so a victory narrated at
  length, which names no keyword, gets success rather than happy. Not yet scored
  against the live model. Both persona files map it to `play_emotion:success`.
- **An AMBIENT line always reacts.** The gate answers AMBIENT only for a burst of
  excitement or dismay, which is short by nature, so `for_table(..., ambient=True)`
  asks the reaction call whatever the word count, and when the call fails it plays
  surprised (P16: an explicit none no longer does) (`AMBIENT_FALLBACK_MOOD`): engaged for a cheer and a groan
  alike, where amused would grin at a friend going down. A table rule mood that a
  persona has no gesture for is now left to the call, as on an addressed turn.
- **A greeting or a goodbye waves.** An addressed line that is only "hello", "good
  evening", "welcome back", "goodnight", "bye" or "see you next session", with a word
  of address and for a greeting a "how are you", plays welcoming. "Hey" is not a
  greeting: it comes before nearly every request, and a wave on each would bring back
  the constant emoting. A goodbye waves rather than plays sleepy, which is the mute
  cue's gesture and would read as Rocky going to sleep.
- **`reaction_gap_s` 15 to 10**, in `config/brain.toml` and the `Motion` default, since
  most reactions now cost no call. `min_gesture_gap_s` stays 6.
- **The manner is a touch warmer in words**: "a quick spark of delight or dismay when
  the dice turn" and permission to open with a short exclamation such as "Oh!" or "Ha!". No
  stage directions, which made Gemma speak robot tool calls (commit 9e8fe86).

Tests that used "Rocky, hello" as the plain reply now use "Rocky, and the docks?". New:
`test_table_rules_catch_shock_at_the_table`,
`test_table_shock_rules_leave_ordinary_table_talk_alone`,
`test_table_rules_cheer_a_victory`, `test_table_victory_rules_leave_plans_and_answers_alone`,
`test_table_rules_lean_in_when_combat_starts_and_mourn_a_little_more`,
`test_table_rules_keep_their_order_when_a_line_says_two_things`,
`test_addressed_rules_greet_and_see_off_but_only_a_line_that_is_all_greeting`,
`test_a_greeting_plays_welcoming_and_a_plain_reply_still_plays_nothing`,
`test_a_victory_at_the_table_plays_success`,
`test_an_ambient_burst_asks_the_reaction_call_however_short`,
`test_an_ambient_burst_falls_back_to_surprised_when_the_call_fails_or_says_none`,
`test_an_ambient_burst_respects_both_gaps`,
`test_an_ambient_burst_with_no_rule_and_no_reaction_still_looks_surprised`,
`test_an_ambient_burst_plays_what_the_reaction_call_chose`,
`test_a_victory_shouted_at_the_table_plays_success_without_a_reaction_call`,
`test_a_greeting_to_rocky_waves_but_a_request_after_hey_does_not` and
`test_reaction_prompt_tells_a_victory_from_a_joke`.

## P16. Review fixes to P12 to P15 (2026-10-02)

A review of the day's work found these, each reproduced before it was fixed.

- **Recall questions to Rocky were read as mentions** (`gate.py`). "what was the
  innkeeper's name? Rocky?" matched the name-question rule, and with the comma dropped
  "what's this called Rocky" or "what were we talking about Rocky" matched the mention
  words. The name-question rule now needs his, her, its or their name (or "call him?")
  and a bare answer, the name then a stop or nothing. The mention words do not count in
  a clause that opens with a question word when the name ends it or comes before its
  "?". "we named him Rocky" and "What do you call him? Rocky." are now mentions too.
- **The 25 word rule applies only to run-ons** (over 60 words, `_MAX_FOLLOW_UP_WORDS`).
  A 34 word recap request that starts with "Rocky" was being dropped.
- **A new app session gets tracking back** (`app.py`). The greeting opens one, whose
  MovementManager starts with tracking off, but the brain still held it on and toggles go
  out only on a change, so the head stayed still all night. The greeting now resets the
  brain's flag first.
- **An AMBIENT line answered none plays nothing** (`motion.py`). The fallback overrode an
  explicit none, so narration the classifier calls AMBIENT ("You descend into the
  cistern.") always got surprised. It now plays only when the call fails, gives no usable
  answer, or picks a mood the persona has no gesture for.
- **Table rules read the last 25 words of a segment**, and "oh no", "no way", "holy
  crap", "are you kidding" and "what the hell" must end their sentence. Of the six live
  "oh no" hits in `data/sessions`, the three in 70 to 92 word chatter go; the three where
  "Oh no." ends its sentence ("Oh no. I'm sorry.") still play surprised. "Victory",
  "hooray", "hurrah" and "huzzah" count only as a cry of their own, not in "Victory Road"
  or "roar in victory". "Roll initiative" does not count inside a question and no longer
  spends the reaction gap, so the first crit of the fight still reacts.
- **Unpunctuated triumphs**: "YES YES YES", "Fuck yes", "we killed the dragon!" and "we
  got him!" cheer, and "rolled a twenty" joins the crit rule. "No no no" is a shock. Not
  "crits", since "he crits you" is the monster's.
- **The lexicon keeps possessives** (`lexicon.py`). The fuzzy pass read "Gatewarden's"
  as one token and rewrote it to "Gatewarden", and "Neshian's" to "Neshians". A trailing
  possessive is now matched without its apostrophe and given back, and a plain plural of
  a canonical word is left alone.
- **Notes are chunked at 700 characters**, the cut `build_context` makes, not 1200
  (`chunking.py`), and a list number stays with its item. File 10's Twelve Declarations
  was one chunk cut inside declaration 8. Reindexed (11 files): "What does the Hospitality
  declaration say?" now brings the Hospitality text into the prompt.
- **File 04's "Styxian gods such as Eris"** is corrected in the `data/notes/` copy and
  the seed recipe, which now uses `perl -pi -e` because BSD and macOS `sed -i` reads the
  script as a backup suffix. After reindexing, "Who is Eris?" no longer puts the stale
  sentence in the prompt. Still open: "what is a sennight" has no file 10 chunk in its top
  three, and "who is the Gatewarden" ranks file 10 third.
- **Docs**: smoke-test P3 reads a and b again five seconds apart, not ten, since
  `reaction_gap_s` is now 10. The `CLASSIFY_INSTRUCTION` comment says its 10 of 12 score
  was the three way wording's; the AMBIENT or IGNORE wording is unscored.

New tests: `test_a_naming_buried_early_in_a_run_on_segment_does_not_count` (renamed, now
over 60 words), `test_a_long_request_that_starts_with_the_name_still_counts`,
`test_a_short_statement_about_rocky_still_reads_as_a_naming`, new cases in
`test_talking_about_rocky_is_not_a_naming` and `test_speaking_to_rocky_is_still_a_naming`,
`test_a_second_greeting_switches_tracking_on_again_for_the_new_app_session`,
`test_an_ambient_line_the_reaction_call_answers_none_plays_nothing`,
`test_an_ambient_line_the_reaction_call_answers_none_still_idles`,
`test_an_ambient_reaction_with_no_gesture_falls_back_to_surprised`,
`test_table_rules_read_only_the_end_of_a_long_segment`,
`test_shock_needs_an_exclamation_not_a_question_or_a_greeting`,
`test_victory_is_an_exclamation_not_a_name_or_narration`,
`test_unpunctuated_triumphs_still_cheer`,
`test_initiative_leans_in_without_costing_the_first_crit_its_reaction`,
`test_shipped_lexicon_keeps_possessives_and_plurals_of_the_canon`,
`test_a_misheard_possessive_is_corrected_and_keeps_its_suffix`,
`test_every_item_of_a_long_canon_list_reaches_the_prompt` and
`test_the_seed_recipe_corrects_eris_and_runs_on_macos_too`.
`test_an_ambient_burst_falls_back_to_surprised_when_the_call_fails` lost its "none" case.

## P17. Rocky learns during and between sessions without `/api/session/end` (2026-10-02)

The summariser ran only on `POST /api/session/end`. The one real session,
`data/sessions/20260916-182232-0189cc.jsonl`, was never ended, so nothing from it was
learnt, and `apply_retention` would have deleted its raw log unlearnt once it was a week
old. Mid-session, nothing said at the table was searchable at all.

- **Live indexing, embedding only** (`familiar_brain/live_index.py`). A worker reads the
  active session log every 5 s and indexes it into `sessions` once the oldest unindexed
  row is 30 s old (`REVISION_WINDOW_S`, so most revisions have landed) or 8 rows have
  piled up. It never calls the LLM: live on 2026-09-16 classify calls timed out at 1.5 s
  and a reply took 60 s. Only the changed tail piece is embedded again
  (`Store.delete_pieces`), so a batch costs a piece or two however long the session. It
  reads the file, not the turns, so lines dropped by mute-and-stop-logging never reach it.
  Chunks go under the raw log's own name, which the summariser, retention and purge
  already delete. Deliberate notes are indexed on the next tick at weight 2.0.
- **Revisions de-duplicated** (`familiar_brain/transcript.py`, shared with the
  summariser). The live log holds each utterance 2 to 6 times; a later line that repeats
  at least 60 percent of the previous line's words, in order, replaces it, keeping any
  front the transcriber's window slid past. The 2026-09-16 log goes from 70 rows and
  15607 characters to 38 and 10067. Deliberate notes are never folded.
- **Catch-up learning** (`familiar_brain/learning.py`). Every raw log with no summary,
  other than the active session, is queued at brain startup, `/api/session/start` and the
  new `POST /api/learn`, and summarised in the background one at a time, never while a
  session is active: one already running finishes, the rest wait for the next end, start
  or restart. A failure leaves the raw log for the next catch-up. A session with nothing
  logged gets a one-line summary and no model call. `familiar-brain learn` does it all
  now, synchronously, with progress; with llama-server down it reports that session as
  failed, keeps its raw log, and exits 1.
- **`/api/session/start` with a session open ends and queues it** instead of starting
  over it and orphaning it. The response gains `ended`.
- **Retention only deletes a summarised raw log**, and never one the learner holds.
  Catch-up is queued before retention runs at startup.
- **Deliberate notes are copied into the summary** under "Deliberate notes", by code, so
  they outlive the raw log; they are scrubbed like the rest. The summary prompt now gets
  the de-duplicated transcript.
- **A missing players file is a WARNING** at startup and before every summary, since
  `config/players.txt` is absent on the development machine and nothing is scrubbed
  without it. Nothing creates it. The file is now read afresh for each summary.
- **Purging the session in progress is refused** (409): the live indexer and the log would
  bring it back.
- `Store` takes a lock around its SQL, now that the live worker, the learner and request
  threads share one connection.

Not run against the real stack. On the next brain start the 14 development logs of
2026-09-11 (mock cistern sessions) are learnt too, before the 16 September one; purge
any not wanted with `DELETE /api/session/<id>` first. The 16 September transcript is about
4k tokens, well inside one slot, but a full four hour session will not fit one summary
call; that is not addressed here.

New tests: `tests/test_transcript.py`, `tests/test_live_index.py`, `tests/test_learning.py`
and `tests/test_app_learning.py`.

## P18. Long sessions are summarised in windows; a running campaign memory (2026-10-02)

P17 left two gaps. A four hour session does not fit one summary call: llama-server runs
`-np 2 -c 32768`, about 16k tokens a slot, and the 21 minutes logged on 2026-09-16 were
10067 characters de-duplicated, so four hours is about 115k (about 29k tokens). And
nothing joined the sessions up: "what should we do next, Rocky?" could only reach
whichever session summary it happened to match.

- **Map-reduce summaries** (`familiar_brain/summariser.py`). After de-duplication, lines
  made only of filler words ("Yeah.", "Uh.", "Okay okay.") are dropped; deliberate notes
  never are. A transcript of up to `WINDOW_CHARS` (24,000 characters, about 6k tokens at
  4 characters a token) still takes one call with the unchanged `SUMMARY_PROMPT`. A longer
  one is packed, whole lines in order, into windows of at most that size (a run-on line
  with no full stop is cut at a space), each summarised with `PART_PROMPT`, and the
  partials merged with `MERGE_PROMPT` into the same six headings, in stages if together
  they would not fit one window. Each call is then under about 7.4k tokens with prompt
  and reply, and under 9.5k even at 3 characters a token, well inside a slot. Deliberate
  notes go verbatim to the last merge under "## Deliberate notes", and are still appended
  by code as before. Every partial and the result are scrubbed of player names.
- **All or nothing.** An exception or an empty reply from any call leaves no summary
  file and no change to the store: the deletes of the session's old chunks now happen
  after the calls, so the live indexer's chunks stay searchable, and the file is written
  through a temporary name. The session stays unsummarised, so catch-up retries it.
- **Campaign memory** (`familiar_brain/campaign.py`). After each summary the model
  merges the previous memory and the new summary into `data/sessions/campaign-memory.md`
  (not `data/notes`, which people curate), with the headings Story so far, NPCs, Places,
  Open threads, Loot and resources, Decisions that matter. The prompt carries the same
  fiction-only rules, a 6,000 character cap (enforced by cutting at a line, with a
  WARNING, if the model ignores it), carries unresolved threads forward and drops
  resolved ones, and says it records only play: the DM's notes are canon and win. The
  notes themselves are not passed in. The version before each merge is kept as
  `campaign-memory.prev.md`. It is indexed into `sessions` under its own source at
  weight 2.0, one chunk per heading, and the Open threads and Story so far chunks carry a
  short cue in their title ("what the party could do next", "a recap") so a question that
  names neither still finds them. It is never added whole to a prompt.
- **Keeping it honest.** Its first line records each summary it was built from with a
  hash of the summary's text. If the summaries no longer match (one purged,
  re-summarised, or an older session learnt late) it is rebuilt from every remaining
  summary, oldest first, one merge at a time, rather than asking the model to forget one
  session. A purge drops the memory, its `.prev` too if that holds the session, and their
  chunks at once with no model call, since a purge can come mid-session; the learner
  rebuilds it at the next idle moment (`DELETE /api/session/<id>` kicks it). A merge
  failure does not fail the session's summary; the memory stays due and the next
  catch-up or `familiar-brain learn` retries it. No merge runs while a session is active.
- `GET /api/sessions` lists only session logs and summaries, not the campaign files.

New tests: `tests/test_campaign.py`, the map-reduce tests in `tests/test_summariser.py`,
and one in `tests/test_app_learning.py`. `test_nothing_is_summarised_while_a_session_is_active`
now counts two calls, the summary and its campaign merge.

## P19. Review fixes to P17 and P18: purges, pauses, and what reaches the prompt (2026-10-02)

A review of P17 and P18 reproduced each finding below in a scratch directory before it was
fixed. Each fix has a test.

- **A purge during a summary is no longer undone** (`familiar_brain/summariser.py`). The
  summary's model calls take minutes; a `DELETE /api/session/<id>` landing in them deleted
  the log and its chunks, then the summary wrote its file, re-added its chunks and the raw
  transcript's, and the campaign merge folded the session back in. The summary's write and
  a purge now share a lock, and the write goes ahead only if the raw log is still there;
  otherwise the result is dropped (`Purged`) and the learner logs it at INFO.
- **A purge removes chunks whose file is already gone.** It deleted the chunks only of
  files that still existed, so chunks left under a missing log's name survived every purge.
  It now deletes both sources' chunks unconditionally, and reports a purge if it removed
  either files or chunks.
- **No model call goes out once a session starts.** The rule was checked only between
  sessions and before each campaign merge. A long session's windows and merge all went out
  after a session had started, which the startup catch-up made the normal case. Every
  summary call now asks first and, if a session is active, stops with nothing written
  (`Paused`); the learner puts that session back at the front of the queue.
- **A session learnt during a catch-up listing is not learnt again** (`learning.py`).
  `catch_up` lists the logs outside the lock, so one finished in between was queued again
  and summarised twice. The worker now skips a queued log whose summary exists.
- **The summary's store update is all or nothing.** The old chunks were deleted and the
  file written before the new chunks were embedded, so an embedder failure left a summary
  file (the session counted as learnt, never retried) and nothing in the store.
  `Store.add_chunks` takes `replace=`: it embeds first, then deletes and inserts in one
  transaction. The summary file is written last.
- **Short lines are not folded into a question about them** (`transcript.py`). A later line
  repeating 60 percent of an earlier one replaced it, so "The innkeeper is called Bram."
  followed by "Who is the innkeeper called again?" lost the name. A line of under six
  words is now replaced only by a line that begins with all of it, give or take one word
  gained at the front. All but one short fold in the 2026-09-16 log are of that shape and
  still fold; the exception is a lone "I", now kept as a line of its own (39 rows and 10068
  characters de-duplicated, from 38 and 10067). Longer lines keep the 60 percent rule, so a long statement followed by a long
  question that repeats most of it can still fold; on that log only 1 of 32 folds was more
  than 30 s apart.
- **The campaign memory's cap keeps every section** (`campaign.py`). It cut from the end,
  and Story so far comes first, so an over-long reply lost NPCs, Places, Open threads, Loot
  and Decisions for good. It now drops the oldest Story so far lines, keeping the latest;
  a reply that still does not fit is refused and the memory stays due.
- **Campaign chunks no longer fill every sessions slot.** At weight 2.0 they took all three
  for almost any question, and a fact that only a session summary kept never reached the
  prompt or `recall`. Measured with the BGE embedder: at 2.0, "what was the seal on the
  letter?", "what did you say about the lotus?" and "what did the courier look like?" each
  returned three campaign chunks; at 1.6 the summary's Loot, Memorable lines and NPCs met
  chunks each made the top three, and "where were we?" and "what should we do next?" still
  went to the memory. `CAMPAIGN_WEIGHT` is now 1.6, above a summary's 1.5 and below a
  deliberate note's 2.0. Sections that are only "- none" are no longer indexed.
- **A reply cut off at `max_tokens` is a failure** (`llm.py`). `LLMClient.complete` accepted
  it as whole, so a summary or memory without its last headings was written and never
  retried. It now raises when `finish_reason` is `length`. Because that failure would
  repeat on every retry, merges get `MERGE_MAX_TOKENS` 2000 (a merge is then under about
  10.2k tokens at 3 characters a token) and the campaign merge 2500 (a memory at the 6,000
  character cap is about 2000 tokens).
- **The prompt says the notes outrank the memory of play** (`knowledge.py`). The merge
  prompt said the notes win, but the notes are never passed to the merge, so that clause is
  gone. When any sessions line reaches the "What you know" block, a closing line now says
  that `[notes]` are the DM's canon and `[sessions]` only the familiar's memory of play.
- **Sessions is not squeezed out of the prompt.** `build_context` read the corpora in turn
  and stopped at the first line over budget, so sessions, read last, was cut first once
  long rules were indexed. Each corpus's best hit now goes in before any corpus's second,
  a line that does not fit is skipped rather than ending the block, and the lines are
  still written in corpus order.

Not run against the real stack; the retrieval weights were measured with the real BGE
embedder on a scratch store. The purge route still allows a purge of the session the
learner holds; the lock makes that safe.

New tests: `test_a_purge_landing_mid_summary_leaves_nothing_behind`,
`test_no_call_goes_out_once_a_session_starts_mid_summary` and
`test_a_session_learnt_while_catch_up_listed_it_is_not_learnt_again` in
`tests/test_learning.py`; `test_a_purge_forgets_chunks_whose_file_is_already_gone` and
`test_an_embedder_failure_leaves_the_live_chunks_and_no_summary` in
`tests/test_summariser.py`; `test_a_short_line_echoed_by_a_later_one_is_kept` in
`tests/test_transcript.py`; `test_an_over_cap_memory_keeps_every_heading_and_open_thread`
and `test_a_session_summary_fact_is_still_retrievable_once_a_campaign_memory_exists` in
`tests/test_campaign.py`; `test_complete_refuses_a_reply_cut_off_at_max_tokens` in
`tests/test_llm.py`; `test_the_context_says_the_notes_outrank_the_memory_of_play` and
`test_long_rules_do_not_squeeze_out_the_sessions_corpus` in `tests/test_knowledge.py`.
`test_it_is_indexed_in_sessions_under_its_own_source_at_the_top_weight` is renamed
`..._just_above_a_summary` and checks 1.6. `tests/fakes/llm_server.py` can now script
`finish_reason`.

## P20. Every launch keeps its logs (2026-11-26)

The run on 2026-11-25 left four empty logs: `start_all.sh` truncated `data/*.log` with `>`
on every launch, and the wake daemon's own log went to a `pythonw.exe` stderr nobody sees.

- **Per-run log dirs** (`scripts/start_all.sh`). Each launch makes
  `data/logs/<YYYYmmdd-HHMMSS>/` and appends `llama.log`, `brain.log`, `s2s.log`,
  `audio_tap.log` and `robot_connect.log` there with `>>`. `RUN_DIR` is exported to the
  children. The old `data/<name>.log` paths are hard links (`ln -f`) to the newest run's
  files, so the docs, the `wait_for` tails, Windows editors and `familiar-brain gate-report`
  run from the Windows checkout still work. `data/logs/latest` is a symlink to the newest
  run dir and works inside WSL only: on the `/mnt/c` checkout DrvFs stores `ln -s` links as
  WSL symlinks that Windows cannot open. All five files are created up front before
  linking. Only the newest 20 run dirs are kept; a run dir that cannot be deleted (for
  example a file held open on Windows) prints a warning and the launch carries on.
  `robot_connect.py` used to print to the terminal only; it now runs with `python -u`
  through `tee -a` so the terminal still shows each line as it happens.
- **Timestamps only where `ts` exists.** llama, brain and audio-tap are launched through a
  small `log_to` helper that `exec`s the child, so `$!` is still the child's own PID and the
  cleanup still kills it. When `ts` (moreutils) is installed their lines are stamped through
  a process substitution; s2s stamps its own lines and is not piped. `ts` is not installed
  in TJ's WSL, so on the laptop no prefix is added today.
- **Wake daemon log file** (`familiar_brain/wake_daemon.py`). New `setup_logging(repo_root)`
  adds a `RotatingFileHandler` at `data/logs/wake_daemon.log` (5 MB x 3); `main()` calls it
  after `basicConfig`. The `[stack] ...` lines it already logged now land there too.
- **How `stack.log` gets its path.** The daemon runs on Windows and starts the stack with
  `wsl -d <distro> -e bash -lc "... ./scripts/start_all.sh ..."`, so it cannot read a
  `RUN_DIR` chosen inside WSL afterwards. Instead `_default_spawn` picks the run name
  itself, creates `<repo>/data/logs/<name>/` from Windows, and passes
  `RUN_DIR='data/logs/<name>'` in the bash command; `start_all.sh` uses a `RUN_DIR` it is
  given (`RUN_DIR="${RUN_DIR:-data/logs/$(date ...)}"`). The boot watcher appends every
  stdout line it reads to that dir's `stack.log`. `wake()` reads that path under its lock
  and hands it to the watcher thread, so a quick sleep and wake cannot send one run's
  output to the next run's `stack.log`. A failure to open, write or close it logs a
  WARNING and the watcher carries on. A spawn failure in `wake()` now also logs a WARNING;
  it set the error state silently before.

Deviation from the plan text: the plan says `ln -sfn` for the legacy `data/<name>.log`
links. Those symlinks broke reading the logs from Windows (PowerShell `Get-Content` failed
and Windows Python raised `OSError: [WinError 1920]`, which crashed `gate-report`), so they
are hard links instead. This was checked by running `start_all.sh` twice with stubs from a
copy under `/mnt/c`, then reading `data\brain.log` and running `gate-report` on it from
Windows. Only `latest` is still made with `ln -sfn`.

Second deviation: the plan says to append the stack's stdout to
`$RUN_DIR/stack.log` from `wake_daemon.py`; since `RUN_DIR` is not visible to Windows,
the daemon chooses it and hands it to `start_all.sh`, as above. Stack runs started by hand
from a terminal have no `stack.log` (their output is on the terminal). Five tests were
added beyond the plan's two: 20-dir pruning, a run dir that cannot be pruned, a given
`RUN_DIR`, `ts`, and the watcher keeping its own run's `stack.log`.

`start_all.sh` was checked by running it in WSL with stub binaries (stub `curl` so no real
port is probed): twice in a row for two run dirs, once with a stub `ts` and long-running
stubs to confirm every child is still killed on TERM with no orphans, and once through to
`robot_connect.py`. Not run on the real robot or with the real llama, brain or s2s; the
wake daemon was not run under `pythonw.exe`.

Known side effect, not changed here (it needs a change outside this task's files): the
existing e2e tests in
`tests/e2e/test_tier1_happy_paths.py` run `scripts/start_all.sh` with stubs inside the repo
itself, so one full `uv run pytest` adds about 10 run dirs under `data/logs/` (before this
change it truncated `data/*.log` instead). Two full suite runs after a session would push
that session's run dir out of the newest 20. Copy a session's run dir somewhere safe
before running the full suite in the main checkout.

New tests: `test_start_all_keeps_previous_run_logs`,
`test_start_all_prunes_all_but_the_newest_20_run_dirs`,
`test_start_all_still_launches_when_an_old_run_dir_cannot_be_pruned`,
`test_start_all_uses_the_run_dir_it_is_given` and
`test_start_all_timestamps_child_lines_when_ts_is_installed` in
`tests/test_start_all_logs.py` (skipped on Windows, run in WSL);
`test_wake_daemon_logs_to_file` and
`test_wake_daemon_logs_stack_output_to_run_dir_stack_log` and
`test_wake_daemon_watcher_keeps_the_stack_log_of_its_own_run` in
`tests/test_wake_and_reachy_app.py`.

## P21. An unanswered gesture call no longer blocks s2s (2026-11-26)

speech-to-speech 1.0.0 refuses every LLM request and every `response.create` while any
`function_call` in the chat lacks its `function_call_output`, with no timeout. The brain
sends a gesture preface or `idle_do_nothing` on nearly every turn, and the app drops its
tool result when `response.done` takes over 30 s, so one slow reply could leave a call
pending for good: transcription kept arriving and nothing answered until reconnect.

- **`patch_chat_pending_tools(Chat)`** (`scripts/run_s2s.py`, applied from
  `apply_s2s_patches()`). The patched `Chat.has_pending_tool_calls()` holds `self._lock`,
  as the original does, and returns True only for a pending call whose name is not in the
  new `ROBOT_GESTURE_TOOLS` (`play_emotion`, `stop_emotion`, `head_tracking`, `move_head`,
  `idle_do_nothing`). A pending `camera` call still blocks, because its output is the frame
  the next reply needs. Every gate in the installed s2s calls this one method:
  `base_openai_compatible_language_model.py` lines 943 and 1069, `language_model.py` line
  605, and `api/openai_realtime/handlers/response.py` lines 180 (tool follow-up prefetch)
  and 753 (`response.create`, on a copy of the chat, which is the same class). The late
  output for a gesture still goes through the unchanged `append_tool_output`, which
  re-injects the call when it is no longer in the buffer.
- **Tool names checked.** The set matches the brain's `GESTURE_TOOLS` in
  `familiar_brain/app.py`, the names the brain emits (`responses_api.IDLE_TOOL`,
  `motion.py`, `attention.py`), and the robot's `default_tools` in
  `robot_profile/familiar/profile.md` and `reachy_familiar/audio_bridge.py`.

Deviation from the plan text: the plan also says to answer non-addressed turns at
`app.py` with `empty_response_events()` instead of `idle_do_nothing`, with a test
`test_ignored_turn_sends_no_tool_call`. That item was skipped, because it is wrong as
written. In s2s 1.0.0 a turn is committed only by TTS output or by an assistant output
part (text or tool call): `on_assistant_output` in `handlers/response.py` and the existing
`patch_lm_output_processor`. An empty response commits nothing, so every ignored turn
would stay open and the next utterance within `unanswered_reopen_ms` would be merged into
it as a revision, which is the bug `idle_do_nothing` and point 2 of the `run_s2s.py` docstring
exist to prevent. Checked against the real s2s in WSL: after `apply_s2s_patches()` an
`idle_do_nothing` response left `is_committed` True and an empty response left it False.
With the s2s patch above the pending `idle_do_nothing` no longer blocks anything, so the
app change is not needed for the stall. It would also have broken about 30 existing tests
that expect `idle_do_nothing` on ignored turns. `app.py` and `tests/test_app_integration.py`
are unchanged.

Known edge cases left as they are (review, not fixed tonight). s2s still drops an unpaired
ordered gesture call, and everything after it up to the next user message, when it builds
the next request (`Chat._drop_unpaired_ordered_turns_locked`). So if a gesture result never
arrives, that one reply is missing from the history the brain sees. And if the app sends a
camera result and `response.create` while the preface gesture's result is still pending,
the camera call is stripped too and the frame is lost for that turn. Both are far milder
than the permanent silence they replace; watch for the camera case in Task 10. Gesture
calls that never get an output also stay in `Chat._pending_tool_calls` for the whole
session, a few small objects per dropped result.

Not run on the real robot or with the real app; the patch was exercised against the
installed speech_to_speech 1.0.0 `Chat` in WSL only.

New test: `test_unanswered_gesture_call_does_not_block_next_turn` in
`tests/test_run_s2s.py` (skipped on Windows, run in WSL against the real s2s).

## P22. Bounded LLM turns and no dropped long speech (2026-11-26)

One brain request could hold the only s2s LLM thread for about a minute: the OpenAI SDK
retried a timed-out request twice, each retry cost another 20 s httpx read timeout, the
brain sent no headers until llama's first token, and nothing bounded a slow stream. And
`--max_speech_ms 25000` made s2s throw away any segment over 25 s with no transcript.

- **`patch_responses_request(ResponsesApiModelHandler)`** (`scripts/run_s2s.py`, applied
  from `apply_s2s_patches()`). `--llm_backend responses-api` builds
  `speech_to_speech.LLM.responses_api_language_model.ResponsesApiModelHandler`, and its
  `_request` and `_iter_stream_events` are the real names in 1.0.0. `_generate` reaches
  them through `self`, both directly and through the prefetch worker, so patching the class
  takes effect. The wrapped `_request` swaps `self.client` for
  `client.with_options(max_retries=0)` once; checked against the real SDK, a 500 is now
  sent once instead of three times. The wrapped `_iter_stream_events` starts a
  `threading.Timer` for `FAMILIAR_LLM_DEADLINE_S` (default 20) that logs a WARNING and
  calls `api_response.close()`, and the iterator then raises `httpx.ReadTimeout`. That
  lands in the existing `except httpx.ReadTimeout` in `_generate`, so the turn ends there:
  s2s speaks its fallback line if nothing had been said yet, and always sends
  `EndOfResponse`. The prefetch path passes the exception through its queue to the same
  handler. The timer is cancelled in `finally`, and a lock plus a finished flag stop it
  closing a stream the iterator has already let go of. In the microseconds between a stream
  ending on its own and that `finally`, a timer firing at that exact moment would still
  report a turn that ran the full deadline as a timeout.
- **Brain** (`familiar_brain/app.py`). The addressed `gen()` yields the SSE comment
  `: ok` first, so headers and first bytes go out before any upstream work. Checked with
  the real openai SDK in WSL: a stream that starts with `: ok` parses to the same events.
- **Upstream** (`familiar_brain/upstream.py`). The default `timeout_s` is now `(5, 15)`:
  5 s to connect, 15 s between reads, for both `stream` and `complete`. `app.py` does not
  pass its own value.
- **`scripts/start_all.sh`**. `--max_speech_ms 25000` removed, so s2s leaves it unset,
  which means no limit.

Margin on the 20 s deadline. Every s2s queue between the LLM and TTS is an unbounded
`Queue()` (`s2s_pipeline.py`), so the stream is read as fast as llama generates; TTS
playback time does not count. The measured addressed turn is 620 ms in total with tool
round trips under a second (E2 above, docs/versions.md), for a reply capped at two
sentences. Thinking mode allows six sentences, about 3 to 4 times that length, so an
estimated 2 to 4 s. That leaves about 5x headroom or more for normal replies, so the plan's
default stays. Not measured: a long reply the player explicitly asks for on a busy GPU.
When the deadline does cut a turn, any text s2s has buffered but not yet flushed to TTS (up
to three sentences) is lost with it.

Deviations from the plan text:
- `tests/e2e/test_tier1_happy_paths.py` was also changed. Two tests required
  `--max_speech_ms` in `start_all.sh` with a value between 1 and 60 s; those assertions
  were removed and the other flag checks kept.
- Extra test `test_upstream_bounds_the_connect_and_each_read` pins the `(5, 15)` timeout on
  both upstream calls.
- The deadline is not a hard stop if the brain goes completely silent. Measured in WSL
  against the real s2s: with a stream that sent deltas every 0.5 s, the 1.5 s deadline
  ended it at 2.0 s. With a stream that sent `: ok` and then nothing, the timer fired at
  1.5 s but the iterator only raised at 20.0 s. On Linux, `close()` from the timer thread
  does not wake a `recv` that is already blocked, so it takes effect when the next bytes
  arrive or when httpx's 20 s read timeout fires. With no SDK retries and the brain's own
  15 s read timeout (after which it sends idle events and ends its stream), the worst case
  is about 35 s, down from about 60 s or more. Interrupting a blocked read would need a
  different design (shutting down the socket), which the plan does not ask for, so it was
  left alone.

Not run on the real robot or the live stack. The s2s patch was exercised against the
installed speech_to_speech 1.0.0 in WSL only, with local fake servers.

New tests: `test_llm_stream_has_total_deadline_and_no_retries` in `tests/test_run_s2s.py`
(skipped on Windows, run in WSL against the real s2s);
`test_start_all_does_not_set_finite_max_speech_ms` in the new
`tests/test_start_all_vad_args.py` (skipped on Windows, run in WSL with the brain venv);
`test_addressed_stream_sends_headers_immediately` and
`test_upstream_bounds_the_connect_and_each_read` in `tests/test_upstream.py`.

## P23. The stack notices a dead or wedged process (2026-11-26)

`start_all.sh` ended in a bare `wait`, so a dead s2s, tap, brain or llama went unnoticed and
the wake daemon kept saying ready. A wedged s2s handler left its pool unit "stuck" while
`/v1/pool` still answered 200, so every reconnect got `session_limit_reached`.

- **`pool_is_wedged(pool_json, max_drain_s)`** (new `familiar_brain/stack_health.py`,
  re-exported from `scripts/run_s2s.py`). The real s2s 1.0.0 shape, read from
  `api/openai_realtime/websocket_router.py`, is
  `{"size": N, "in_use": n, "units": [{"index", "state", "session_id", ...}]}` with `state`
  one of `idle`, `active`, `draining` (adds `draining_for_s`) or `stuck` (adds
  `draining_for_s` and `stuck_for_s`). Any `stuck` unit is wedged; a `draining` unit is
  wedged once `draining_for_s >= max_drain_s`. The plan's field names were exact.
- **Pool watchdog** (`scripts/run_s2s.py`, started from `main()` after the patches). A
  daemon thread polls `http://127.0.0.1:<--port>/v1/pool` every 5 s with
  `max_drain_s = S2S_STUCK_EXIT_S` (default 45). An unreachable server (models still
  loading, connection refused, timeout) counts as not wedged; bad JSON logs a WARNING and
  counts as not wedged. On a wedge it logs the units and the exit at WARNING, flushes the
  log handlers and calls `os._exit(70)`. In s2s 1.0.0 a unit only turns `stuck` after its
  10 s drain wait and 180 s quarantine timeout, so in practice the 45 s draining rule fires
  first. `run_s2s.py` puts the repo root on `sys.path` so the s2s venv can import
  `familiar_brain.stack_health` (that module imports nothing outside the stdlib).
- **s2s respawn loop** (`scripts/start_all.sh`). s2s now runs inside `s2s_loop`, a
  background subshell; `S2S_PID` is the loop's PID, so `wait_for` and the cleanup track the
  loop. Each exit is logged to stderr (the terminal or `stack.log`) and to `s2s.log` with
  its exit code, then s2s is started again after 1 s, up to 5 restarts in any 10 minutes;
  the next exit after that ends the loop. `S2S_RESPAWN=0` turns the loop off. Exit code 70
  is treated like any other exit, so a wedged pool gets a fresh s2s. With respawn on, an
  s2s that dies while loading is restarted instead of failing the launch.
- **No orphaned s2s.** The loop traps TERM and forwards it to its s2s. The cleanup also
  collects the loop's own children with `pgrep -P` before sending TERM and then KILL, so an
  s2s that takes longer than 0.3 s to exit is still killed even after the loop is gone. The
  wake daemon's stop already matches `scripts/start_all.sh` (which matches the loop
  subshell) and `scripts/run_s2s.py` in its `pkill`.
- **`wait -n` over the long-lived children.** The final `wait` is now
  `wait -n -p DEAD_PID` over llama, brain, the s2s loop and the audio tap (only when it was
  started). `robot_connect.py` is not in the list: it runs in the foreground, configures the
  robot and exits before this point, and `--skip-robot` / `--native-robot` skip it. When a
  child exits, the script prints `<name> exited with code <rc>; stopping the stack` and
  the tail of that child's log to stderr, then `exit 1`; the existing EXIT trap stops the
  rest. The wake daemon's watcher already turns a non-zero exit (other than 143) into the
  error state. If a signal stopped the stack during the wait, the script exits with the
  wait's code (143 on TERM) without the message.
- **Wake daemon** (`familiar_brain/wake_daemon.py`). `_is_stack_live()` now reads
  `/v1/pool` as JSON and returns False, with a WARNING, when `pool_is_wedged(pool, 45)`.

Deviations from the plan text:
- `status()` (plan `:167-202`) was not changed. It already calls `_is_stack_live()` for a
  sleeping stack and for a ready stack whose process has exited, and the watcher already
  sets the error state on a non-zero stack exit, so the `_is_stack_live()` change covers it.
- The watchdog exits on the first poll that finds a wedge. `S2S_STUCK_EXIT_S` is the
  `max_drain_s` passed to `pool_is_wedged`, so "wedged for 45 s" is measured by s2s's own
  `draining_for_s`, not by counting polls.
- Extra test `test_pool_watchdog_exits_70_when_wedged_but_not_while_s2s_loads`.
- `pgrep` is not in Git Bash, so on Windows bash the cleanup only signals the loop itself.
  The stack runs in WSL, where procps provides it.
- The existing e2e stub tests in `tests/e2e/test_tier1_happy_paths.py` now see `start_all.sh`
  exit 1 when their stub children finish, instead of 0. `f01_3`, `f01_4` and `f01_5` still
  pass (their assertions accept it); the file was not changed.

Known limits: the watchdog does not catch an s2s whose HTTP server stops answering
altogether (a timeout counts as not wedged). The 45 s default leaves about 10 s over the
worst-case LLM turn from P22 (about 35 s). Not run on the real robot or with a real wedged
s2s; the respawn loop and `wait -n` were exercised with stub children only.

New tests: `test_pool_is_wedged_flags_stuck_and_long_drain` and
`test_pool_watchdog_exits_70_when_wedged_but_not_while_s2s_loads` in `tests/test_run_s2s.py`
(run on Windows and in WSL with the s2s venv);
`test_start_all_exits_when_child_dies` and `test_s2s_respawns_once` in
`tests/test_start_all_logs.py` (skipped on Windows, run in WSL with the brain venv; the
second also checks that stopping the stack stops the respawned s2s);
`test_stack_not_live_when_s2s_pool_stuck` in `tests/test_wake_and_reachy_app.py` (Windows).

Review fixes (same day): the respawn loop writes its current s2s PID to `$RUN_DIR/s2s.pid` and
`cleanup` always targets it, so the wake daemon's stop (which TERMs the main shell and the loop at
the same moment) can no longer orphan an s2s that ignores TERM on the GPU and the port; before
this, `pgrep -P` found nothing once the loop had exited. The pool watchdog now survives any one
bad poll (`http.client` errors, a non-dict body, a non-numeric `draining_for_s`) with a WARNING
instead of its thread dying silently. New tests: `test_stop_kills_s2s_even_when_the_respawn_loop_dies_first`
(WSL), `test_pool_is_wedged_tolerates_odd_pool_bodies`, `test_pool_watchdog_keeps_running_after_a_poll_error`.

## P28. Companion UI recovery controls work (2026-11-26)

The laptop Companion UI looked frozen or ignored its recovery buttons. Each verified bug
from the polish backlog is fixed:

- **Reconnect button.** `app.js` read an undeclared `lastState`, so pressing Reconnect threw
  before any request. It now reads `latestState`.
- **Live updates.** The SSE `familiar:state` listener called an undefined `applyState`, so
  every pushed update threw. `applyState(s)` now sets `latestState` and calls
  `renderStatus(s, false)`; `refreshState` uses it too.
- **Poll cannot wedge.** `apiJson` aborts after 5 s with an `AbortController`, so a hung
  request rejects and `refreshState`'s `finally` always clears `pollInFlight`.
- **Stale error banner.** The "Brain unreachable" banner now hides on the next good poll.
  Only that banner is cleared, so action results still show until replaced.
- **Robot-only buttons.** Served from the laptop :8090, `/_familiar/boot-status` 404s.
  `companion_plus.js` now stops its 750 ms poll on the first 404, hides Speak Test and Reset
  Audio, and adds the note "Only available from the robot UI on port 8043".
- **Mute and stop logging.** `api_mute_stop` now calls `_publish_state()`, as mute and
  unmute already did, so the UI updates at once.
- **Campaign switch keeps the session.** `_on_campaign_switched` still ends and queues the
  old session, then starts a new one in the new campaign's sessions dir if one was active.
- **Native Reconnect reaches the robot.** In native mode `POST /api/robot/reconnect` only
  set a detail string and returned 200 without contacting the robot. It now forwards to the
  native app's `:8043` audio reconnect route, on the request's `host`, else the known robot
  host, else `reachy-mini.local`, with a 5 s timeout. A failure returns 503 and logs a
  WARNING.

Deviations from the plan text:

- The plan names the native route `/_familiar/reconnect`. No such route exists:
  `reachy_familiar/web.py` serves only `/_familiar/speak-test` and
  `/_familiar/reconnect-audio`, so a forward to `/_familiar/reconnect` would always 404. The
  forward uses `/_familiar/reconnect-audio`, the native app's only reconnect route and the
  one the robot UI's Reset Audio button already calls.
- The plan lists the error banner under `app.py`; the banner lives in `app.js`, so the fix
  is there.
- The plan puts `test_campaign_switch_keeps_session_active` in `tests/test_campaign.py`.
  That file tests campaign memory and has no app fixture; the campaign switch tests and the
  native-mode app fixture live in `tests/test_native_robot_and_profiles.py`, so both app
  tests went there.
- The existing `test_native_robot_mode_never_reports_disabled_before_or_after_heartbeat`
  now patches `requests.Session.post`, because native Reconnect makes a real HTTP call and
  the test must not reach the network. Its assertions are unchanged.

Not run in a browser or against the real robot; the JS changes are pinned by static
checks of the served files only.

New tests: `test_app_js_has_no_undeclared_state_refs`,
`test_app_js_poll_cannot_wedge_and_good_poll_clears_banner`,
`test_companion_plus_handles_missing_familiar_routes` and `test_mute_stop_publishes_state`
in `tests/test_companion_ui.py`; `test_campaign_switch_keeps_session_active` and
`test_robot_reconnect_route_reaches_native_app` in `tests/test_native_robot_and_profiles.py`.

Review fixes (same day): the 5 s fetch abort is now opt-in (`apiJson(url, { timeoutMs })`) and
only the `/api/state` and `/api/sessions` polls pass it. Before this, every UI action aborted at
5 s, so the official-app Reconnect and speaker enroll showed "timed out" while the server kept
working, and a retry started a second robot connect. Native Reconnect now prefers the launcher's
`ROBOT_HOST` over the heartbeat's hardcoded `reachy-mini.local`, which WSL2 often cannot resolve.
New test: `test_native_reconnect_prefers_launcher_robot_host`; `test_app_js_poll_cannot_wedge_and_good_poll_clears_banner`
now pins the opt-in timeout.

## P26. Speaker ID no longer leaves Rocky ignoring the table (2026-11-26)

The tap kept the last matched speaker, usually the DM, for up to 15 s. Real clients never
send `input_audio_buffer.commit`, so only streaming matches ran, and those never cleared the
label on a miss. Whoever spoke next was gated as the DM. Fixed in four places:

- **Label expires on a miss.** The streaming match in `_tap_worker` now uses
  `clear_on_miss=True`, so a non-match clears the role instead of keeping the old one.
  `config/brain.toml` sets `speakers.max_age_s = 3.0` (read by `_query_tap_current` in
  `app.py`), so a stale label also ages out in 3 s instead of 15 s.
- **Worker survives errors.** `_tap_worker` used to die silently on any exception, which
  ended speaker ID for the night. The per-batch work moved into `_drain_tap_queue`; the loop
  catches `Exception`, logs at WARNING with the traceback, sleeps 0.1 s so a repeating error
  cannot spin hot, and carries on. `asyncio.CancelledError` is not caught, so shutdown still
  cancels the worker cleanly.
- **GA input rate.** `_inspect_client_text` now also reads
  `session.audio.input.format.rate` from a GA `session.update`. Before, a 24 kHz GA client
  was decoded as 16 kHz.
- **Tap and brain read the same file.** `_notify_tap_reload` always sends `store_path`
  (the active campaign's `speakers.json`), so enroll, delete and clear no longer leave the
  tap on `data/speakers.json`. It now returns whether the tap answered and logs a WARNING
  when it does not. New `_sync_tap_store` (exposed as `app.extensions["sync_tap_store"]`,
  called from `main()`) sends the same reload at startup from a daemon thread: up to 30
  attempts, 0.3 s request timeout, 1 s apart, stopping as soon as the tap answers, and one
  WARNING if it gives up. It never blocks brain startup or a request thread.

Deviations from the plan:

- The startup retry is called from `main()`, not from `create_app`, so the many test apps
  built by `create_app` do not start background threads that post to test taps.
- Two extra tests pin the startup retry (stops once the tap answers; warns when it gives up).

Not run against the real robot. The e2e suites that drive the tap (`tests/e2e/`) were not
run here.

New tests in `tests/test_speaker_id.py`: `test_tap_role_clears_on_streaming_miss`,
`test_tap_worker_survives_exception`, `test_tap_reads_ga_input_rate`,
`test_notify_tap_reload_always_sends_store_path`,
`test_tap_store_sync_retries_in_background_until_tap_answers` and
`test_tap_store_sync_gives_up_with_warning`.

Review fixes (same day): the startup store sync now retries for up to 15 minutes (900 x 1 s).
`start_all.sh` starts the tap only after llama (up to 600 s cold) and s2s (up to 240 s) are
ready, so the 30 s version always gave up first and the tap kept reading `data/speakers.json`.
The streaming match now clears the label only after two misses in a row that contain a voice
(conf above 0); a silent window leaves expiry to `speakers.max_age_s`. With a single miss
clearing it, one laugh or dice clatter during the DM's narration dropped the DM label, and the
gate then answered the DM inside an open follow-up window. Commits (the rare explicit path) still
clear on the first miss. New tests: `test_one_noisy_streaming_window_keeps_the_dm_label`,
`test_silent_streaming_window_keeps_the_dm_label`, `test_startup_tap_sync_outlasts_a_cold_stack_start`.

## P24. robot_connect warns on an old app and avoids a double backend restart (2026-11-26)

Plan Task 9 (findings cause 6). Pollen's conversation app before 1.2.0 has no send timeout
on mic frames, so a dead network path can freeze its record loop for minutes. The robot
upgrade is a runbook step (Task 10); this change makes an old app visible at connect time.

- **`parse_app_version(listing)`** and **`MIN_APP_VERSION = (1, 2, 0)`** in
  `scripts/robot_connect.py`. The version is read from `version` or `info.version` in the
  `/rpc` `conversation.status` reply, then the daemon's `current-app-status`. Older than
  1.2.0 logs a WARNING naming the minimum; a missing or unreadable version logs a WARNING
  too. Neither stops the connect flow. `main()` now sets up logging so the WARNING lands in
  `robot_connect.log` with its level.
- **`backend.config` is skipped** when `conversation.status` already reports the same host
  and port and `backend_connected` is True.
- **`personalities.apply` no longer passes `force: True`**, so applying the profile does not
  restart the backend a second time.

Deviations from the plan text:
- MIN_APP_VERSION was confirmed only from the v1.2.0 release note ("Drop a dead realtime
  socket when an audio send stalls"); the constant name `AUDIO_SEND_TIMEOUT_S` was not
  checked in Pollen's source, and pages of releases older than v0.6.2 were not read.
- The skip of `backend.config` also requires `backend_connected` True. The plan says skip
  when host and port are unchanged; skipping while disconnected would leave a stuck app
  with no reconnect, and re-running robot_connect is how TJ recovers it.
- The field names for the app version (`version`, `info.version`) and for the current
  backend target in `conversation.status` (`host`, `port`, as `tests/e2e/fakes.py` models
  it) were not checked against the real app. If the real reply lacks them, the result is
  a "could not read" WARNING and `backend.config` is sent as before, never a crash.

Not run against the real robot or app.

New tests in `tests/test_robot_connect.py`: `test_warns_on_old_app_version`,
`test_no_warning_on_current_version`, `test_configure_skips_backend_config_when_unchanged`,
`test_apply_is_not_forced`.

Review fixes (same day): when `backend.config` is skipped, `personalities.apply` is sent with
`force: True`, so Reconnect on a stuck app that still reports connected restarts its backend
exactly once (without this, Reconnect became a no-op in that case). The version check now only
uses the daemon status when it describes the conversation app, so another app's version is never
read as ours. New tests: `test_skipped_backend_config_still_restarts_backend_once`,
`test_version_check_ignores_another_running_app`.

## P25. Native mic thread survives send stalls and reconnects when it dies (2026-11-26)

`SimpleWebSocket.recv_text` used to set a 0.5 s timeout on the socket that the
`reachy-mic-tx` thread also uses for `sendall`. Any send stall over 0.5 s raised
`TimeoutError`, `_mic_loop` logged it at DEBUG and exited, and `_run_session` kept
answering pings with `connected=True`, so Rocky went deaf until someone pressed Reconnect.

- **`recv_text(timeout)`** (`reachy_familiar/audio_bridge.py`) no longer touches the socket
  timeout. When its buffer is empty it waits up to `timeout` with `select.select` for the
  first byte and returns None if nothing is readable. Once a frame starts, the rest is read
  with the 10 s timeout set once in `__init__`, so a frame split across slow packets no
  longer tears the session down, and a stalled `sendall` waits up to 10 s instead of 0.5 s.
- **`_run_session`** raises `ConnectionError("mic sender thread exited")` after any
  `recv_text` when the mic thread is dead and `stop_event` is not set, so `run_loop`
  reconnects (it logs that at WARNING, as before).
- **`_mic_loop`** logs its ending exception at WARNING and calls `ws.close()` before
  `break`.
- **`SimpleWebSocket.close()`** is safe from any thread: `shutdown(SHUT_RDWR)` then
  `close()`, each swallowing `OSError`.
- **`RealtimeAudioBridge.mic_alive`** is True while the `reachy-mic-tx` thread runs (for the
  Task 3 heartbeat).

Deviations from the plan text:
- `close()` no longer sends a WebSocket close frame. The plan says "shutdown then close";
  sending a frame needs the send lock, which a mic thread stuck in `sendall` holds, so it
  could block the caller (for example `request_reconnect` on the web thread) for up to 10 s.
  The server now sees a plain TCP close instead of a 1000 close frame.
- The `socket.timeout` catch around the first two header bytes in `recv_text` was removed:
  after `select` reports data, a timeout there is a stall mid-frame and now propagates.
- If the robot object has no `media.get_audio_sample`, `_mic_loop` returns at once and the
  session now reconnects every 2 s. The real `ReachyMini` always has it.

Not run against the real robot.

New tests in `tests/test_audio_bridge_backpressure.py`:
`test_mic_thread_survives_or_reconnects_after_send_stall` (fake server with
`SO_RCVBUF=8192` that stops reading for 4 s), `test_partial_frame_does_not_tear_down_session`,
`test_mic_send_failure_triggers_reconnect`. All three failed against the old code on Windows
for the reasons the plan predicted (mic thread dead with no reconnect; `TimeoutError` from
`_take`; `_run_session` still running) and pass on Windows (Python 3.11, uv) and in WSL
Ubuntu-24.04. `tests/test_native_robot_and_profiles.py` and `tests/test_wake_and_reachy_app.py`
pass on Windows.

## P27. Native app restarts stalled mic capture and reports it in the heartbeat (2026-11-26)

If GStreamer or ALSA stopped delivering samples, `get_audio_sample()` returned None forever
and `_mic_loop` slept in a loop with no restart. Capture was also started only once in
`run_loop`, so a reconnect never re-armed it.

- **`_mic_loop`** (`reachy_familiar/audio_bridge.py`) tracks `last_sample_at`. After
  `MIC_STALL_S` (1.5 s) of None samples it logs a WARNING containing "stalled" and calls
  `_restart_media()`. After `MIC_MAX_RESTARTS` (2) restarts that bring no samples back, it
  sets `mic_stalled`, logs a WARNING, calls `ws.close()` and exits, so the session
  reconnects (P25). The first sample after a restart resets the counter, clears
  `mic_stalled` and logs "mic capture resumed after restart" at INFO.
- **`_restart_media()`** calls `stop_recording()`, `start_recording()`, `start_playing()`
  on `reachy.media`. Each call that raises is logged at WARNING and the others still run, so
  a media error never kills the mic thread.
- **`run_loop`** no longer starts recording and playback once. **`_run_session`** calls
  `_restart_media()` on every session, so a reconnect also re-arms capture. `run_loop`
  still stops recording and playback when it exits.
- **`RealtimeAudioBridge.mic_stalled`** (new) and `mic_alive` (P25) are sent as
  `mic_alive` and `mic_stalled` in the robot heartbeat and kept in `boot_status()`
  (`reachy_familiar/main.py`).

Deviations from the plan text:
- `_restart_media()` runs right after the WebSocket connects, not as the literal first line
  of `_run_session`. While the laptop is unreachable each connect attempt fails, and
  restarting the GStreamer pipeline every 2 s for nothing seemed worse than waiting for a
  live connection.
- Only a None sample counts as a stall, as the plan says. An empty array still sleeps
  without counting toward a restart.
- The brain's `/api/robot/heartbeat` (`familiar_brain/app.py` around line 1384) copies only
  the fields it knows, so `mic_alive` and `mic_stalled` do not reach the Companion UI yet.
  Task 3 lists only the two native app files, so the brain was not changed.
- `start_playing()` now runs on every session without a `stop_playing()` first, as the plan
  says. The `reachy_mini` package is not installed here, so repeat calls were not checked
  against the real media API.

Not run against the real robot.

New tests in `tests/test_audio_bridge_backpressure.py`:
`test_mic_loop_restarts_dead_capture` (frames for 0.5 s, then None until a
`stop_recording` then `start_recording`) and
`test_capture_dead_after_two_restarts_forces_reconnect` (never recovers, and
`stop_recording` raises; asserts two restarts, a WARNING naming `stop_recording`,
`mic_stalled` and `ws.close()`). Both failed against the old code for the reasons the plan
predicted (no restart calls; WebSocket never closed) and pass on Windows (Python 3.11, uv).
`tests/test_native_robot_and_profiles.py` and `tests/test_wake_and_reachy_app.py` pass on
Windows.

Whole-branch review fix (same day): `Upstream.complete()` (the non-streaming warmup probe and
history compaction) is back to a 60 s read timeout. llama sends nothing on that path until it has
finished, so the 15 s read meant for streaming turns would make a long compaction fail. Streaming
turns keep `(5, 15)`. `test_upstream_bounds_the_connect_and_each_read` pins both.

## P29. robot_connect restarts the conversation at most once (2026-11-26)

Seen on the robot at 17:17 (run `data/logs/20261126-171449`): `backend.config` restarted the
official app's conversation, then `profile_tools.save` restarted it again about 5 s later. s2s
holds its only pool unit until the closed session drains (5 s here, `SESSION_END` through the
handler chain), so the app's next three connects got `session_limit_reached`, it logged
"Realtime session.update failed; aborting startup" each time, and Rocky greeted twice. The drain
is s2s protecting the next session from stale audio, so it was left alone; the fix is to stop
causing the second restart.

Checked against the real app 1.2.0 on the robot over SSH (`/venvs/apps_venv`):
- `conversation.status` reports the backend target as `hf_connection_mode`, `hf_direct_host`
  and `hf_direct_port`. It has no `host` or `port`, so P24's "skip `backend.config`" never
  fired and every run restarted the backend.
- `profile_tools.save` restarts the conversation whenever the profile is active, even when the
  tools are unchanged. `backend.config`, applying another profile and a forced apply restart it
  too; `personalities.save` and `voices.apply` do not.
- `personalities.list` returns `{"choices", "current", ...}`; `personalities.load(name)` returns
  `instructions`, `voice` and `enabled_tools` (the override if one exists).
- Neither the daemon listing nor `conversation.status` carries a version, so the "could not read
  the version" WARNING fires on every run. The installed app is 1.2.0 (dist-info), so it is
  noise; left as is.

Changes in `scripts/robot_connect.py`:
- **`backend_points_here(status, host_ip, port)`** reads the real keys.
- **`configure()`** loads the robot's copy of the profile first and skips `personalities.save`
  and `profile_tools.save` when instructions, voice and tools already match. It restarts only
  when needed (app disconnected, profile changed, or `force_restart`), and at most once:
  a tools save on the active profile counts as the restart, otherwise `personalities.apply`
  carries `force`. `backend.config` now runs last, so any earlier restart goes to the old
  target and only one reaches our s2s. A connected, up-to-date app is not restarted at all.
- **`force_restart`** on `configure()` and `connect_and_configure()`, default False (launch).
  The brain's `POST /api/robot/reconnect` (the Reconnect button) passes True, so Reconnect
  still restarts a stuck app that reports connected exactly once.

`tests/e2e/fakes.py` now answers `conversation.status` and `personalities.list` in the 1.2.0
shapes. New tests in `tests/test_robot_connect.py`:
`test_launch_on_a_connected_up_to_date_app_restarts_nothing`,
`test_reconnect_restarts_a_connected_app_exactly_once`,
`test_changed_tools_restart_once_through_profile_tools_save`,
`test_disconnected_app_pointed_here_is_restarted_once`,
`test_backend_config_is_the_last_restart_when_pointed_elsewhere`,
`test_backend_points_here_reads_the_app_1_2_0_status_keys`,
`test_find_profile_matches_the_user_personality_name`. `test_skipped_backend_config_still_restarts_backend_once`
became the Reconnect test above. Windows: 598 passed, 12 skipped (non-e2e), plus the e2e
`f02`/`f21` robot tests.

Not run against the live app: the robot was running `reachy_familiar`, and running
robot_connect would have replaced it.

Same session, not code: the left antenna (Dynamixel XL330) latched an Overload Error at 22:36:47
UTC and the daemon logs it every second. The daemon has no motor reboot, so only a power cycle
clears it; the motor has shut its torque off (it stayed at -0.40 rad through "Returning robot to
zero position"). Nothing Rocky sends to the antennas is larger than 0.22 rad, so a blocked or
snagged antenna is the likely cause.

## Rocky gaze, expression and responsiveness (plan of 2026-12-09)

Plan: `docs/superpowers/plans/2026-12-09-rocky-gaze-expression-latency.md`. Entries are
numbered P30 + task number (Task 0 is P30, Task 13 is P43). Each lane writes only inside its
own section below, so the lanes merge without conflicts.

Test baseline on 2026-12-09, Windows, `uv run pytest -q` with the P29 edits merged:
843 passed, 12 skipped, 2 deselected (745 s).

### Before and after

Filled in by Task 1 (before) and Task 13 (after).

Replay of the full 2026-11-26 session (`data/sessions/20261126-191123-88fd8f.jsonl`, 1438
lines, 2.85 h) with `scripts/replay_session.py`, `config/brain.toml` and `config/persona.yaml`
(see P31):

| run | lines | addressed | gestures | gestures_per_hour | mood_counts | tracking_on_share | longest_tracking_s | gaze_moves | max_gestures_in_any_60s |
|---|---|---|---|---|---|---|---|---|---|
| before (main, 2026-12-09) | 1438 | 10 | 12 | 4.21 | alarmed 5, amused 5, sad 1, cheer 1 | 1.0 | 10255.0 | 0 | 2 |
| after (rocky-gaze, 2026-12-10), keyword rules only | 1438 | 15 | 18 | 6.32 | ack 7, alarmed 5, amused 4, sad 1, cheer 1 | 0.0096 | 31.0 | 233 | 3 |
| after (rocky-gaze, 2026-12-10), as the app runs (`--reaction-embed`) | 1438 | 15 | 120 | 42.13 | scared 22, amused 21, alarmed 14, joyful 13, curious 12, sad 11, angry 11, cheer 9, ack 7 | 0.0096 | 31.0 | 233 | 4 |

Held-out session `20261126-185453-dfb45e` (193 lines, not used for the mood examples), as
the app runs: before 2 gestures (8.9 an hour); after 16 gestures (71.2 an hour), tracking
share 0.018, longest tracking 14.6 s, 31 gaze moves. Sample fixture as the app runs: 86.3
gestures an hour, top mood 25%, at most 3 in any 60 s.

Addressed rises from 10 to 15 because introductions ("this is Rocky", "Rocky, say hi") now
count (Task 12). The 31.0 s longest tracking run is one chain of lines said to Rocky (P43).

Latency, from `scripts/latency_report.py` on the 2026-11-26 run (P37):

| run | addressed turns | speech end to first token p50 | p90 | cancellations inside those turns |
|---|---|---|---|---|
| before (2026-11-26 run) | 10 | 3.306 s | 8.332 s | 11 |
| after | needs a live session (Task 14) | | | |

The after latency cannot be measured offline. Two findings bound what to expect: none of the
2026-11-26 cancellations happened after a reply had text, so reply protection (Task 8) would
not have saved any of them, and the stable prompt prefix (Task 6) caches only about 600 of
3,000 to 3,400 prompt tokens, because the Gemma 4 chat template puts the tools and the whole
history after the system text (P36, P38). The shorter smart-turn grace (1200 ms to 800 ms on
1,203 incomplete segments) is the change most likely to show.

<!-- end of before-and-after section -->

### Preflight (Tasks 0 and 1)

Entries P30 and P31.

## P30. Preflight and robot probe (2026-12-09)

Step 1 (commit the uncommitted edits to `local-edits-2026-12-09`, branch `rocky-gaze` from
`main`, merge, record the baseline) was done before this entry; the baseline is above.

New `scripts/probe_robot.py`: `probe(host, timeout=2.0) -> dict` with keys `daemon_version`,
`app_version`, `has_doa`, `has_tracking_face`, `reachable`. It makes GETs only, with one
`requests.Session`: `/api/daemon/status` (the `version` key), `/api/apps/current-app-status`,
`/api/state/doa`, `/api/media/tracking/face`. A capability is present when its route answers
200. If the daemon status does not answer, it returns all false at once without trying the
other routes, so an unroutable host costs one timeout, not four. The CLI takes the host as an
optional argument (default `ROBOT_HOST`, else `reachy-mini.local`; `host:port` is accepted),
prints the dict as JSON and writes it to `data/robot_caps.json` (gitignored, `--out` to change).

Differs from the plan, or fills a gap it left:
- The plan does not say where `app_version` comes from. It is read from
  `/api/apps/current-app-status` (`info.version`, else `version`), and only when the running
  app is `reachy_mini_conversation_app`, for the same reason `robot_connect` trusts that status
  only for its own app. With no app running it is null.
- Two tests beyond the two the plan names, and a CLI test.

Tests added in `tests/test_probe_robot.py`: `test_probe_reports_caps_from_fake_daemon`
(also asserts every request was a GET), `test_probe_unreachable_host_is_all_false` (refused
port, under 3 s), `test_probe_old_daemon_without_new_routes_reports_false`,
`test_probe_unroutable_host_returns_within_budget`, `test_cli_prints_json_and_writes_caps_file`.

Robot probe, 2026-12-09: `reachy-mini.local` resolved to 10.0.0.100, the address the launcher
uses. `python scripts/probe_robot.py 10.0.0.100` returned `daemon_version` 1.16.0,
`app_version` null, `has_doa` true, `has_tracking_face` true, `reachable` true. The app version
is null because no app was running (`current-app-status` returned `null`). Output pasted into
`docs/versions.md`, section "Robot capabilities probe (2026-12-09)". So Task 4 can use
`/api/state/doa` on this robot, and the 1.10.0 recorded earlier is out of date.

## P31. Session replay harness (2026-12-09)

New `familiar_brain/replay.py`: `replay(lines, *, cfg, persona) -> ReplayReport` with the nine
fields the plan names. It builds the real `Gate`, `Attention` and `Choreographer` directly, as
the unit tests do, with a fake clock that reads each line's `ts`, and runs every line in the
order the `/v1/responses` route does: `state.remember`, `gate.decide`, then `_preface`
(attention items first, then `for_addressed` or `for_table`). The gate gets no classifier and
the Choreographer no mood or reaction classifier, matching `llm_classifier = false` and
`llm_reaction = false` in `config/brain.toml`; gesture gaps come from `[motion]` scaled by the
`[behavior]` dials, as in the app (`expressiveness` 60, so 6 s and 10 s). An optional `doa` key
on a line is accepted and ignored until Task 4. New `scripts/replay_session.py <session.jsonl>`
prints the report as JSON. It uses `config/brain.toml` and the persona that file names,
`config/persona.yaml`, falling back to `config/persona.example.yaml` when that gitignored file
is absent; it says which on stderr. The "before" row above used `config/persona.yaml` (present
in the main checkout); the tests use `config/persona.example.yaml` so they run without it.

How the fields are counted, where the plan left it open:
- `gestures` and `mood_counts` are the items the Choreographer emitted (a subclass records the
  mood of each); tracking toggles and gaze looks are not gestures.
- Tracking is followed from the `head_tracking` items Attention emits, not from `BrainState`, so
  Task 3 can swap the policy without touching the metric. `tracking_on_share` is time with
  tracking on over the span from the first to the last line; `longest_tracking_s` is the longest
  unbroken stretch.
- `gaze_moves` counts `move_head` items from the attention path only. Tracking toggles are not
  moves. Before Task 3 it is 0, since the current policy sends no looks.
- `max_gestures_in_any_60s` counts gestures whose times lie less than 60 s apart.

Not modelled, so the replay differs from the live night in these ways: no speaker roles (none
in the log), no mute or Deep Night, no reply (so the follow-up window never takes its one
extension from a reply), and no revision rewind (each logged revision of an utterance is a turn
of its own). With those, the replayed gate agrees with the logged decision on 1437 of 1438
lines; the one miss is line 21, ADDRESSED live and IGNORE in replay.

Fixture `tests/fixtures/session_20261126_sample.jsonl`: the session log read in order, each
line's text passed through `summariser.scrub_players` with the main checkout's
`config/players.txt` (11 names), keeping `ts` and `text` only, until 300 lines were kept.
`scrub_players` drops a whole line that names a player rather than cutting the name out, so 2
of the first 302 lines were dropped and the fixture covers source lines 1 to 302 (about 19.5
min). No player name is left in it. The one-off script that built it is not in the repo.

Numbers (full session, the "before" row above): 1438 lines, 10 addressed, 12 gestures (4.21 an
hour; alarmed 5, amused 5, sad 1, cheer 1), tracking on for the whole 10,255 s (share 1.0), 0
gaze moves, at most 2 gestures in any 60 s. The sample fixture gives 300 lines, 5 addressed, 1
gesture (alarmed), tracking share 1.0.

The plan expected about 34 gestures. That figure is every `gesture mood=` line in the run's
`brain.log`, which covers the whole run: it includes the earlier 193-line session
`20261126-185453-dfb45e`, and in this session 24 of the 30 gesture lines come straight after
"revision of the previous utterance: preface state put back", that is, a gesture sent again on
a revised utterance after speech-to-speech dropped the first response. The replay counts such a
gesture once, which is closer to what the robot played. The live log also shows 11 ADDRESSED
turns for this session against the replay's 10 (the line 21 miss above).

Tests added in `tests/test_replay.py`: `test_replay_counts_gestures_and_tracking` (6 hand-made
lines with known rule hits and a gap-blocked one; asserts the whole report),
`test_replay_gesture_window_counts_only_within_60s`, `test_replay_baseline_on_sample`, and
`test_cli_prints_the_report_as_json`. The window test and the CLI test go beyond the plan's two.

<!-- end of preflight section -->

### Lane A: gaze (Tasks 2 to 5)

Entries P32 to P35.

## P32. GazeDirector, the look-around brain (2026-12-09)

New `familiar_brain/gaze.py`: `GazeConfig` (frozen dataclass, the plan's seven fields and
defaults: `engage_s` 8, `max_lock_s` 6, `look_away_s` 2, `speaker_glance_s` 4, `min_hold_s` 3,
`idle_shift_s` 20, `home` "front"), `GazeCommand`, and `GazeDirector(cfg, clock, rng)` with
`on_line(*, addressed, awake, bearing=None, known_face=None)`, `on_reply_start()` and the
`tracking` property. One state machine; no threads, no I/O, the clock and `random.Random`
are injected. Nothing calls it yet: Task 3 wires it into `Attention` and adds the `[gaze]`
table to `familiar_brain/config.py` and `config/brain.toml`, so this task touches neither
(the plan lists only `gaze.py` and its test for Task 2).

Behaviour, in the plan's priority order:
- Not awake: `[("track", False)]` on the first such line, even if tracking was already off,
  then nothing (also from `on_reply_start`) until a line arrives awake. Sleep closes the
  engage window and any look-away.
- Addressed: opens or extends the engage window to `now + engage_s`; `("track", True)` only
  if tracking is off (never a repeated toggle, which would reset the app's speaking handoff).
  Addressed during a look-away resumes tracking at once.
- Inside the window: after `max_lock_s` of unbroken tracking, `("track", False), ("look",
  "down")`; once `look_away_s` has passed, `("track", True)` on the next line.
- Outside the window: tracking is released with `("track", False)` on the first line after
  the window closes, and that line may also carry a look. A `bearing` different from the
  current gaze, with at least `min_hold_s` since the last move, gives `("look", bearing)`. A
  line with no bearing gives an idle look from left, front, right, never the same as the
  current gaze, `home` weighted 2 to 1. `up` is never emitted; `down` only for look-aways.

Where the plan left it open:
- Current gaze: the last direction looked. While tracking it is the addressing line's
  `bearing` when there was one, else unknown (`None`), so after release any placed voice
  counts as different and gets a glance. It starts at `home`.
- A "move" (for `min_hold_s` and the idle interval) is any look and any `("track", True)`;
  releasing tracking is not a move, since the head stays where the tracker left it.
  `min_hold_s` applies to glances and idle looks, not to tracking on being addressed or to
  the look-away. The first line of a session may move at once (no previous move).
- `speaker_glance_s` has no rule in the plan's behaviour text. It is used as the length of a
  glance: after a glance at a voice, a line with no bearing starts the idle look-around once
  `speaker_glance_s` has passed, instead of waiting the full `idle_shift_s`.
- A placed voice that is already where Rocky looks gives nothing, not an idle shift.
- A look-away never outlasts the engage window (review fix). If the window closes while the
  head is still down from a look-away, the next line with no bearing gives an idle look
  (left, front or right, `home` weighted) once `look_away_s` and `min_hold_s` have passed,
  instead of waiting `idle_shift_s`. Before the fix, an addressed line at t=0 followed by plain
  lines every 7 s (the evidence's cadence, no DOA) left the head down from t=7 to t=28.
- `("track", True)` clears the "last move was a glance" flag, so the idle wait after an
  engagement is `idle_shift_s` from the track-on, whatever happened before it (review fix).
- Note for Task 3: `on_reply_start` before any `on_line` turns tracking on even if Rocky is
  muted, because the director only learns `awake` from `on_line`. Call it only on a real
  reply, after the turn's `on_line`.
- The `speaker_glance_s` rule above can alternate glance and idle look every 3 to 4 s when DOA
  is intermittent (bounded by `min_hold_s`). Revisit in Task 11 tuning.
- `on_reply_start` (no behaviour given): Rocky starting to speak extends the engage window to
  at least `now + engage_s` and turns tracking on if it is off. Task 3 decides whether to call
  it.
- `known_face` is accepted and unused until Task 5.
- Ticks happen only on lines, as the plan's architecture says, so tracking is released on the
  first line after `engage_s`, not at `engage_s` exactly.

Tests added in `tests/test_gaze.py`, the plan's eight: `test_addressed_turns_tracking_on`,
`test_tracking_released_after_engage_window`, `test_max_lock_forces_look_away_then_resumes`,
`test_glance_follows_bearing`, `test_min_hold_between_glances` (alternating left and right
every second for 60 s: moves at least 3 s apart, at most 21),
`test_idle_shift_varies_direction` (six hours with no voice: only left, front, right, never
twice running, at least 20 s apart; front 35 to 45% of shifts, the share that "home twice as
likely" gives with no repeats), `test_no_face_never_tracks_forever` (200 non-addressed lines
over an hour: never tracking, at least 50 looks), `test_not_awake_emits_single_track_off`.
Beyond the plan: `test_gaze_config_defaults`,
`test_addressed_during_look_away_resumes_tracking_at_once`,
`test_glance_gives_way_to_idle_after_speaker_glance_s`,
`test_glance_after_engagement_released`,
`test_not_awake_from_the_start_still_sends_track_off_once`,
`test_waking_after_sleep_starts_fresh`, `test_reply_start_holds_eye_contact`,
`test_reply_start_when_idle_turns_tracking_on`. 16 tests, 0.3 s. Review fixes added
`test_look_away_does_not_outlast_engagement`,
`test_look_away_closing_with_window_still_holds_min_hold`,
`test_idle_wait_after_engagement_ignores_earlier_glance`: 19 tests, 0.5 s.

## P33. Wire gaze into turns (2026-12-09)

`Attention` now delegates to the `GazeDirector` (P32) when `[gaze] enabled = true`, the new
setting in `config/brain.toml`. `Attention(state=..., director=None)` and
`Attention.items(*, addressed, bearing=None, known_face=None) -> list[dict]`: the director's
`("track", b)` becomes `tracking_item(b)` and `("look", d)` becomes
`call_item("move_head", {"direction": d})`, always after `tracking_item(False)` when tracking is
on, since `move_head` is invisible under the tracker. With no director (`[gaze] enabled =
false`) `items` is the old policy line for line: tracking on whenever awake, from the first
line, off while muted or asleep, no `move_head`. The module docstring is rewritten.

Wiring: `create_app` builds `GazeDirector(cfg.gaze, time.time, random.Random())` when enabled;
`_preface` calls `attention.items(addressed=decision is Decision.ADDRESSED)`, so a greeting and
a camera frame (both ADDRESSED when awake) count as engagement. `replay.py` builds the director
the same way on its fake clock with a fixed seed (`GAZE_SEED = 0`), so a replay is repeatable;
it already derived its gaze metrics from the items Attention emits, so that and the `items`
call are its only changes. `bearing` and `known_face` are not passed yet (Tasks 4 and 5).

Config: new `Gaze` dataclass in `familiar_brain/config.py`, a subclass of `gaze.GazeConfig`
adding `enabled`, so the timings and their defaults live in one place and `cfg.gaze` goes
straight to the director. `config/brain.toml` gets `[gaze]` with `enabled = true` and the
plan's seven timings written out. Differs from the plan: the dataclass default for `enabled` is
false, so a brain.toml with no `[gaze]` table (one written before this task, and the minimal
configs the existing app and e2e tests write) keeps the old always-on tracking, the same
pattern `camera_enabled` uses. The shipped config is on.

Where the plan left it open, or differs:
- State reconciling. `state.tracking` is what the robot was last told. A greeting (a new app
  session, P16) and the revision rewind set it behind the director's back, so after the
  director's commands `items` sends one more toggle if `state.tracking` and
  `director.tracking` disagree. A revision therefore still gets its tracking toggle; a look
  sent on the dropped first version is not sent again, and the director's timers are not put
  back.
- `on_reply_start` is not called. The Interfaces block does not ask for it, and the brain has
  no turn on which to send anything once the reply starts (the preface goes out before the
  first upstream frame). The addressed line already turns tracking on and opens `engage_s`.
- The non-addressed return already went through `tool_call_events(preface or idle_items())`,
  not `empty_response_events()` (that is only the echo path), so no change was needed there;
  `test_ignored_line_can_carry_a_glance` pins it.
- `longest_tracking_s <= 8.0` on the sample cannot hold, and the test asserts `<= 12.0`
  instead. The director can change tracking only on a line, so a run lasts until the first
  line after `max_lock_s` or the engage window. In the sample an addressed line at +138.6 s
  is followed by 10.5 s with no line (Rocky's reply), so tracking stays on 10.5 s whatever
  the timings: even `max_lock_s` 3 leaves that run. Two other runs are 9.3 s and 8.2 s (lines
  4 to 5 s apart straddling the 6 s lock). Holding 8 s would need a turn the brain does not
  get, which the Global Constraints rule out (no timer, no new channel).

Numbers. Full-session replay (`scripts/replay_session.py` on
`data/sessions/20261126-191123-88fd8f.jsonl`, `config/brain.toml`, `config/persona.yaml`):

| run | lines | addressed | gestures | gestures_per_hour | tracking_on_share | longest_tracking_s | gaze_moves | max_gestures_in_any_60s |
|---|---|---|---|---|---|---|---|---|
| before (P31) | 1438 | 10 | 12 | 4.21 | 1.0 | 10255.0 | 0 | 2 |
| after Task 3 | 1438 | 10 | 12 | 4.21 | 0.0056 | 17.13 | 235 | 2 |

Gestures and moods are unchanged (alarmed 5, amused 5, sad 1, cheer 1). 235 looks over 2.85 h
is about 82 an hour. The sample fixture gives tracking share 0.024, longest run 10.47 s and
48 looks (about 148 an hour).

Tests added:
- `tests/test_attention.py`: `test_muted_sends_only_tracking_off` (muted and Deep Night: one
  toggle off, then nothing for 200 lines, addressed or not, with bearings),
  `test_look_is_preceded_by_tracking_off` (the look-away, and a look while `state.tracking`
  was set on behind the director's back), `test_a_lost_tracking_toggle_is_sent_again`,
  `test_ignored_lines_never_track_and_only_look`. The four existing tests now pass
  `addressed=` and pin the no-director path.
- `tests/test_app_expression.py`: `test_ignored_line_can_carry_a_glance`,
  `test_addressed_line_turns_tracking_on_with_gaze`,
  `test_muted_turns_carry_no_gaze_and_no_reaction`, `test_gaze_disabled_keeps_always_on`
  (explicit `enabled = false`: the old sequence through a mute and an unmute). The `env`
  fixture is unchanged for its importers; a `make_env` fixture appends extra brain.toml text.
- `tests/test_replay.py`: `test_replay_gaze_targets` (share < 0.25, longest run <= 12 s, at
  least 20 looks per replayed hour). `test_replay_counts_gestures_and_tracking` now runs with
  `[gaze]` off, so it still pins the old always-on numbers.
- `tests/test_config.py`: `test_gaze_section_loads_and_defaults_off_when_absent`.

Run in the lane-a worktree: the task's files plus `tests/test_app_integration.py`,
`test_gaze.py`, `test_app_sight.py`, `test_r4_checkpoint.py` and `test_phase2_companion.py`
all pass. The other app test files and `tests/e2e` give 12 failed, 383 passed, the same 12
tests and counts with this task's changes stashed: they read gitignored repo data (DM notes,
the 2026-09-16 session, the knowledge db) that the worktree does not have.

## P34. Look toward the voice (2026-12-09)

New `familiar_brain/robot_link.py`: `RobotLink(host: str | None, *, timeout_s: float = 0.15)`
and `RobotLink.bearing() -> str | None`, as the plan's Interfaces block gives them. It GETs
`http://<host>:8000/api/state/doa` (a `host:port` is used as given, as `probe_robot.py` does)
and maps the angle: under 1.05 rad `"left"`, over 2.09 `"right"`, else `"front"`
(`bearing_from_angle`). `None` when `speech_detected` is false, on any error, bad JSON, non-200
or timeout, with no host, or when `data/robot_caps.json` says `has_doa: false`. After 3
failures in a row it asks nothing for 60 s; a success resets the count. One
`requests.Session`, GET only.

Robot check, one read-only GET on 2026-12-09 to `http://10.0.0.100:8000/api/state/doa`:
HTTP 200 in 9.7 ms, body `{"angle":0.36651915311813354,"speech_detected":false}`. The shape
the plan assumes (angle in radians, `speech_detected`) is what daemon 1.16.0 sends, so nothing
was changed for it.

Wiring: `create_app` builds the link when `[gaze] enabled` and `use_sound_direction` are both
true, host from `ROBOT_HOST`. In `/v1/responses`, on the streamed path, for a spoken line
(`kind is None`) and only while awake and unmuted, `bearing()` is called once on the request
thread right before `_preface`, which passes it to `attention.items(..., bearing=...)`. The
JSON (non-streaming) path has no preface, so it does not ask. The director already handled a
bearing (P32): a glance on a non-addressed line, the tracked face's side on an addressed one.

Config: `[gaze] use_sound_direction = true` (plan) and `sound_direction_timeout_s = 0.15` in
`config/brain.toml` and the `Gaze` dataclass, same defaults there.

Where the plan left it open, or differs:
- The time budget. `requests`' timeout bounds each socket wait, not name lookup or the total,
  and `ROBOT_HOST` can be `reachy-mini.local` (launch.ps1 exports whichever target answered),
  which may not resolve in WSL and can block for seconds. So the GET runs on a short-lived
  daemon thread that the request thread joins for at most `timeout_s`; a turn never waits
  longer. If the previous read is still running, that turn counts a failure instead of
  starting another. The call is still made once per turn from the request thread before
  `_preface`, as the plan says; only the socket work is on the helper thread.
- Caps file. Read once at construction from the repo root
  (`Path(__file__).parent.parent / "data" / "robot_caps.json"`), not the cwd. Missing,
  unreadable, not JSON, or no `has_doa` key counts as unknown and the link calls; only an
  explicit `has_doa: false` turns it off.
- `FAMILIAR_NO_ROBOT=1` (what `start_all.sh --skip-robot` sets) means no host, whatever
  `ROBOT_HOST` says. The plan names only `ROBOT_HOST`.
- `tests/conftest.py` gains an autouse fixture that removes `ROBOT_HOST` from the environment,
  so a test run from a shell that launch.ps1 started never reaches the real robot. Tests that
  want a host set it themselves.
- The replay harness accepts a `doa` field but still does not map it to a bearing; Task 4's
  file list does not include `replay.py`, and the 2026-11-26 session has no DoA in it.

Tests added, `tests/test_robot_link.py` (all against a local fake daemon):
`test_bearing_maps_angles` (0.3 left, 1.57 front, 2.8 right), `test_no_speech_is_none`,
`test_timeout_is_none_within_budget` (server sleeps 1 s, call returns `None` in under 0.3 s),
`test_backs_off_after_three_failures` (no request for 60 s after three 500s, then asks again),
`test_a_success_resets_the_failure_count`, `test_no_host_is_none_and_calls_nothing`,
`test_caps_without_doa_disable_calls`, `test_missing_or_unclear_caps_still_call` (4 cases),
`test_malformed_answer_is_none`, and through the app: `test_ignored_line_glances_toward_the_voice`
(an ignored line with the voice on the right carries exactly `move_head right`),
`test_sound_direction_off_never_calls_the_robot`, `test_no_robot_env_never_calls_the_robot`.

Run in the lane-a worktree: `tests/test_robot_link.py` with `test_config.py`, `test_attention.py`,
`test_gaze.py`, `test_app_expression.py`, `test_replay.py`, `test_app_integration.py`,
`test_native_robot_and_profiles.py`, `test_app_sight.py`, `test_probe_robot.py`, `test_companion_ui.py`,
`test_phase2_companion.py` and `test_r4_checkpoint.py`: 160 passed.

## P35. Face recognition, consent first (2026-12-09)

Step 1 spike: passed, so the task went ahead. Read on 2026-12-09 from the public source of
pollen-robotics/reachy_mini_conversation_app (GitHub main, fetched into a scratch folder and
never run): `tools/camera.py` returns `{"b64_im": <base64 JPEG>}`, or `{"error": ...}` when the
question is empty, the app's camera is disabled or no frame came; the tool keeps
`needs_response = True` (`tools/core_tools.py:76`). `huggingface_realtime.py`
`_handle_tool_result` (lines 1085 to 1232) sends a `function_call_output` holding the result
with `b64_im` swapped for `image_attached: true` (`_sanitize_tool_result_for_model`, line 457),
then a user message whose only part is `input_image` with a `data:image/jpeg;base64,` URL
(lines 1165 to 1185), then one `response.create` once the batch's tools are done (1230 to
1232). A model-made call has `is_idle_tool_call=False` (line 1493), so its result is always
sent. In the brain that request ends on an image-only user message, so
`continuation_kind` (`familiar_brain/responses_api.py:71-74`) already calls it `"sight"`, and
`empty_response_events()` (`responses_api.py:152`) holds no text delta (no speech) and no
tool call (nothing for the app to run, so no further request). The 2026-11-26 brain.log has a
real `"decision": "SIGHT"` record, so frames do reach the brain through speech-to-speech.
Pinned by `test_spike_brain_camera_call_comes_back_as_sight_and_an_empty_answer_is_silent`,
built on a fake that mirrors those lines.

What changed:
- New `familiar_brain/faces.py`: `FaceBook(store_path, *, threshold=0.36, models_dir=...)`,
  `enroll(name, jpeg) -> bool`, `identify(jpeg) -> list[SeenFace]`, `forget_all()`, plus
  `names()` and `models_present()`. `SeenFace(name: str | None, bearing: str, score: float)`.
  YuNet (`cv2.FaceDetectorYN`) finds faces, SFace (`cv2.FaceRecognizerSF`) embeds them, cosine
  match against each enrolled person's embeddings; `name` is set only at or above threshold.
  Bearing from the face centre: left third `"left"`, middle `"front"`, right third `"right"`,
  the words the GazeDirector already uses. Enrol keeps the face's unit embedding in
  `data/faces.json` (`data_dir/faces.json`, beside `behavior.json`), never a picture. identify
  never writes. Frames wider than 640 px are shrunk first. Enrol needs exactly one face in the frame
  (review fix below). Without OpenCV or the model files
  the book is inert (enrol False, identify `[]`).
- New `scripts/fetch_face_models.py`: downloads into `data/models/` (gitignored), pinned to
  opencv_zoo commit `48b10fa505aeb51fbd127fc60a5c660040e823b7` and checked by SHA-256:
  `face_detection_yunet_2026may.onnx` (MIT License, Shiqi Yu) and
  `face_recognition_sface_2021dec.onnx` (Apache License 2.0). The zoo README names the 2026may
  YuNet export as the default for OpenCV 5.x, and `opencv-python-headless` resolved to 5.1.0.95.
- `responses_api.py`: `SILENT_LOOK_ARGS = {"question": "silent look: who is at the table"}`,
  `is_silent_look(req)`, `attached_jpeg(req)`, `without_silent_looks(items)`.
- `app.py`: on the streamed path, a line that is not ADDRESSED (`kind is None`) gets
  `call_item("camera", SILENT_LOOK_ARGS)` appended to its preface when `[gaze] enabled`,
  `[behavior] camera_enabled`, awake and unmuted, the models are on disk, and either an
  enrolment is waiting or someone is enrolled and `face_check_s` has passed since the last
  look. A sight continuation whose camera call is a silent look is handled before the gate:
  the waiting name is enrolled, or `identify` runs and `BrainState.seen_faces` becomes
  `{name: bearing}` for the enrolled people seen; it is answered with
  `empty_response_events()` (or an empty JSON response), timing label `LOOK`, nothing logged
  to the session, nothing sent upstream. A camera error on a silent look gets the same empty
  answer. `_without_gestures` also drops every silent look (call, result, frame) from the
  history it sends upstream, so a later addressed turn never shows Gemma that frame.
  `_preface` takes `known_face`: `seen_faces[speaker_role]` when voice ID named the speaker and
  the camera is allowed.
- Routes: `POST /api/faces/enroll {"name"}` answers 202 and arms the next silent look to
  enrol that name; `DELETE /api/faces` forgets every face; both 409 while `camera_enabled` is
  false. Enrol also refuses a real player name (as speaker enrolment does), and 503 when
  `[gaze]` is off or the models are missing.
- `gaze.py`: on an addressed line `known_face` wins over the mic array's bearing.
- UI (`index.html`, `companion_plus.js`): "Enrol face" beside the speaker "Enroll (5s)"
  button, using the same role name box, and a "Forget faces" button under "Clear All
  Profiles", with a line saying faces stay on the laptop and unknown faces are never stored.
- `pyproject.toml`: `opencv-python-headless>=5.1`; `uv.lock` refreshed with `uv lock` (lock
  only, the shared venv untouched; OpenCV was put in it with `uv pip install`).
- Config: `[gaze] face_check_s = 45.0` (plan), `face_threshold = 0.36` (plan's FaceBook
  default), `face_models_dir = "data/models"`, in `config/brain.toml` and `Gaze`, same defaults.

Where the plan left it open, or differs:
- `FaceBook` takes an extra keyword `models_dir` (default `data/models`) so tests and the
  config can point at the models; the plan's signature is otherwise as given.
- "Takes the next camera frame": the brain has no camera of its own, so enrolment waits for
  the next quiet line, whose silent look carries the frame. Hence 202, not 200.
- `GET /api/faces` (names, pending enrolment, consent and model state) was added so the UI and
  TJ can check an enrolment took; the plan names only POST and DELETE.
- `DELETE /api/faces` refuses with 409 while the camera is off, because the plan says both
  routes do. That means forgetting needs Eyes Open; deleting `data/faces.json` by hand also
  works. Flagged for TJ: forgetting with the eyes closed may be the better rule.
- A face's bearing is where it sat in the frame, so it is relative to where the head pointed
  when the frame was taken. Each look replaces `seen_faces` whole.
- With an addressed line the daemon's tracker still picks the face itself, so `known_face`
  only sets which side the director records the head facing, as the DoA bearing did in P34.
- speech-to-speech strips images from its own history after each reply
  (`LLM/chat.py` `strip_images`, read in WSL), and its compaction prompt is text only, so the
  frame does not linger there either.
- Fixture faces: five NASA portraits (public domain) from Wikimedia Commons, shrunk to 240 px;
  sources and licence in `tests/fixtures/faces/README.md`. Same person scores 0.73 to 0.77,
  different people 0.22 or less.

Numbers (laptop CPU, these fixtures): model load on first use 244 ms, `identify` 8.7 ms median.

Tests added, `tests/test_faces.py`: the spike test above, `test_enroll_then_identify_same_person`,
`test_two_people_are_told_apart` (two faces in one frame, left and right),
`test_unknown_face_is_not_stored` (name None, store byte-identical, no new file),
`test_no_face_returns_empty`, `test_forget_all_removes_every_face`,
`test_routes_refuse_when_camera_disabled`, `test_silent_look_never_reaches_llm` (no look with
nobody enrolled; enrol through the route; a look's frame enrols and then matches; a camera
error is silent; no `/responses` request reaches the fake LLM; a later addressed turn sends no
image or camera call upstream; no image in the session log), and
`test_known_face_bearing_wins_when_addressed`. The model tests skip with a reason when
`data/models/` lacks the files.

Run in the lane-a worktree: `tests/test_faces.py` with `test_app_sight.py`,
`test_app_expression.py`, `test_attention.py`, `test_gaze.py`, `test_config.py`,
`test_responses_api.py`, `test_state.py`, `test_companion_ui.py`, `test_robot_link.py`,
`test_replay.py`, `test_phase2_companion.py`, `test_native_robot_and_profiles.py` and
`test_app_integration.py`: 174 passed.

Review fixes (2026-12-09, commit "fix: review fixes for Task 5"):
- Enrol takes a face only when it is the only one in the frame. The frame comes from the next
  silent look, with the head wherever the director last sent it, so at a full table the
  largest face (the old rule) could be a bystander, saved under someone else's name: the
  reviewer reproduced Armstrong enrolled as "Sally" from a frame with both. `enroll` now
  returns False and logs the count for 0 or 2 or more faces. The waiting name is cleared
  either way (no retry), and `GET /api/faces` gains `last_enrolment: {"name", "ok"}`, cleared
  by `DELETE /api/faces`. After "Enrol face" the UI asks `GET /api/faces` every 3 s for up to
  3 minutes and says whether the face was taken, or that the picture needs exactly one face.
  Still open: one face in the frame can be the wrong person when the head points at someone
  sitting alone; the UI copy asks that only the person being enrolled faces the robot.
- A frame whose camera call speech-to-speech stripped (P21: `_drop_unpaired_ordered_turns_locked`
  while a preface gesture's result is pending) no longer reaches Gemma as a question, which
  made Rocky talk about the table unprompted. `face_state["awaiting_frame"]` is set when a
  silent look goes out and cleared when its frame comes back or when any turn is forwarded to
  Gemma (streamed and JSON paths). A sight continuation that arrives while it is set takes
  the silent-look path even without a matching call. Gemma asks for frames only on turns
  forwarded to it, so an unmatched frame after one of those is still Gemma's.
- Not changed, for Task 14 to check live: a pending `camera` call still blocks every s2s LLM
  request and `response.create` (P21 keeps camera blocking because a reply needs the frame).
  So each silent look holds back an addressed reply that lands before its frame returns, and
  a frame that never returns would stall s2s the way P21 describes, now from a brain-issued
  call at most every `face_check_s`. Exempting silent looks in `run_s2s.py` was not done: a
  late camera result would then send `response.create` while an addressed reply may be in
  progress, which cannot be checked without the real s2s and app. Task 14 should watch for
  a reply delayed right after a quiet line, and for a stall after a silent look.
- Not changed, for Task 14: nobody has checked whether the robot's camera image is mirrored,
  which would swap "left" and "right" in `SeenFace.bearing`. The effect is small, as
  `known_face` only sets which side the director records the head facing.
- Not changed: `face_models_dir = "data/models"` is relative to the working directory, as
  `data_dir` (from `[knowledge] db_path`) already is; the brain is launched from the repo root.
- Not changed: the spike test builds the follow-up by hand; `test_silent_look_never_reaches_llm`
  covers the brain-issued call end to end.

Tests added: `test_enroll_refuses_a_frame_with_two_faces`,
`test_failed_enrolment_is_reported_and_not_retried`,
`test_silent_look_stripped_by_s2s_is_still_silent` (all in `tests/test_faces.py`).

<!-- end of lane A section -->

### Lane B: responsiveness (Tasks 6 to 9)

Entries P36 to P39.

## P36. Stop re-reading the prompt every turn (2026-12-09)

**What changed.** `persona.render_system_prompt` now puts everything that is the same from
turn to turn first: persona and manner, campaign and party roster, the fixed rules
(off limits, secrets, Dungeon Master, roll tool, sight), the behaviour dials and the
length block for the reply mode. Then comes one marker line, `--- context for this line ---`
(`persona.CONTEXT_MARKER`), then the retrieved "What you know" block, then the
"Current speaker" line. Before, the retrieved context led the prompt and the speaker line
sat in the middle, so no two addressed turns shared a prefix. Nothing per turn stays above
the marker: the prompt has no time of day, mood or recent lines in it, and the behaviour
dials, camera state, mode and campaign change only when someone changes them.
`upstream.Upstream._with_defaults` now sends `"cache_prompt": true` on every llama request
(streamed and non-streamed). It was not set anywhere before. llama-server already caches
by default (the 2026-11-26 `llama.log` shows a 50 token prompt eval at task 31 and an
`n_past` reuse at task 41), so this states the intent rather than switching anything on.
`app._instructions` changed only its docstring. Signature of `render_system_prompt`
unchanged.

**Differs from the plan.** (1) When there is no retrieved context and no speaker role, the
marker is left out, because nothing follows it. Those prompts come out byte for byte as
before, which keeps the existing "the prompt ends with the length block" checks
(`test_persona_cannot_override_fixed_blocks`, the e2e mode checks) valid. (2)
`test_speaker_role_persona_context_preserves_invariants` compared the prompts up to the last
blank line, which assumed the length block was last. It now checks that familiar and
thinking prompts differ only in the length block. (3) `test_addressed_turn_carries_what_you_know`
in `tests/test_app_knowledge.py` asserted context before persona. It now asserts persona,
then marker, then context. (4) I added a test in `tests/test_upstream.py` for
`cache_prompt`, a file the plan does not list.

**Evidence and the expected live gain.** In the 2026-11-26 `llama.log` the addressed turns
evaluated the whole prompt every time: 3,164 tokens in 1,185 ms (task 572), 3,184 tokens in
840 ms (task 615), 3,108 tokens in 1,049 ms (task 914), 2,995 tokens in 1,037 ms
(task 1075). With the shipped `config/persona.yaml` the stable part of the system prompt is
now about 2,420 characters, and two prompts with different context and speaker share their
first 2,469 characters.

The plan expects this change to bring prompt eval under 800 tokens on the second
addressed turn (the Task 14 check). It probably will not, on its own. The Gemma 4 chat
template in the GGUF the laptop runs (`gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`, read from
its `tokenizer.chat_template`) writes the system text first and the tool declarations
after it, inside the same system turn, and the conversation history after that. So the
retrieved context, now at the end of the instructions, still sits in front of every tool
declaration and the whole history, and llama re-reads all of it each turn. The brain's
own tool specs are 2,327 characters of JSON, and the robot app adds its own tools on top.
The reuse this change wins is the stable instructions: roughly 550 to 650 tokens
(estimated at about 4 characters a token, not measured) of a
3,000 to 3,400 token prompt, which is about 0.2 s at the logged prompt-eval rate. To get
under 800 tokens, move the per-turn tail (everything below the marker) out of
`instructions` and into the last input item, so the tools and history come before it.
That changes what `_instructions` returns and how `with_instructions_and_tools` builds the
request, which is beyond Task 6 as written. Lanes A and C also edit `app.py`, so it is
left for Task 13 or Task 14 to decide once a live `llama.log` shows the real number.

**Tests added.** `tests/test_persona.py::test_prompt_prefix_is_stable_across_contexts`,
`tests/test_persona.py::test_prompt_still_contains_context_and_rules`,
`tests/test_upstream.py::test_requests_ask_llama_to_reuse_its_prompt_cache`. Updated:
`tests/test_persona.py::test_speaker_role_persona_context_preserves_invariants`,
`tests/test_app_knowledge.py::test_addressed_turn_carries_what_you_know`.

**Test runs.** The 18 test files that touch the prompt, the upstream or the instructions
(e2e tiers 1 to 4 included) gave 445 passed and 12 failed. The same 12 fail the same way
with this change stashed. They need gitignored repo notes and session files
(`test_t1_f08_*`, `test_t1_f12_*`, `test_t2_f08_*`, `test_t2_f12_4`, `test_t3_01`,
`test_t3_22`, `test_t4_07`) that this worktree does not have.

## P37. Measure what the table feels (2026-12-09)

**What changed.** `TurnTimer.mark_once(name)` records a mark the first time only, in ms
since the turn started, and does not restart the running mark, so `generation_ms` keeps
its meaning. The streaming generator in `app.responses` calls `mark_once("first_token")` at
the first `response.output_text.delta` frame, so an addressed turn's timing record gains
`first_token_ms` (brain request to first word). `create_app` now configures the root log
handler once with `app.LOG_FORMAT` / `app.LOG_DATEFMT`, so every brain log line starts with
local ISO wall-clock time (`2026-12-10T20:00:02.500 {...}`). It uses `logging.basicConfig`,
which is a no-op when the root logger already has handlers (pytest), and the old
`basicConfig(format="%(message)s")` in `main()` is gone, since it ran first and would have
made the new one a no-op. In `scripts/run_s2s.py` the stream wrapper of
`patch_responses_request` logs `LLM first text delta after N s` once per brain request, at
the first non-empty `TextDelta`, so s2s.log has the first word on s2s's own clock. New
`scripts/latency_report.py <run_dir> [--json]` prints, per addressed turn,
`speech_end -> final transcript -> brain request -> first token -> response done` and the
count of "speech during pending response: cancelled" inside the turn, then p50/p90 of
speech_end to first token.

**Definitions the report uses.** A turn is one VAD turn id in s2s.log (`turn=turn_N`); lines
without a turn id belong to the turn named last. speech_end is the turn's first "Speech
soft-ended", the moment the table first went quiet, so every reopen that follows counts
against the reply. The final transcript is the turn's last "Transcription completed", the
brain request the first httpx POST to `/v1/responses` after it, response done the first
"Response done" after that. A turn is addressed when that response went out with
`input_tokens > 0` (the brain asked llama), or when a timestamped ADDRESSED brain record
lines up with its brain request within 1 s. The first token comes from, in order: the new
run_s2s delta line; the brain record's `first_token_ms` (record time minus `total_ms` plus
`first_token_ms`); for older logs, the first `ResponsesApiModelHandler: N s` line, which
s2s's baseHandler writes at each LLM chunk it emits (a sentence or a tool call, so somewhat
later than the first token). Each row says which source it used.

**Differs from the plan.** (1) The plan names only the three s2s lines and the brain JSON.
The report also reads the httpx POST, "Response done" and handler-chunk lines, because the
chain needs a brain request and a response done, and the 2026-11-26 brain.log timing
records have no timestamp, so they cannot be put on the s2s clock at all; for that run the
report works from s2s.log alone. (2) `familiar_brain/cli.py` (`gate_report`, not in the
plan's file list) parsed each brain log line as bare JSON and would have silently found no
latency once lines carry a time prefix. It now parses the JSON after the prefix. (3)
`tests/fixtures/s2s_turn53.log` is 120 real lines (s2s.log lines 5241 to 5360, 19:05:10.106
to 19:05:30.772), copied unchanged. No player name from `config/players.txt` appears in it,
so nothing was scrubbed (the name in Rocky's reply is a character, not on that list). It keeps
the long dash speech_to_speech itself writes in its "Response done" lines, because the
parser has to match the real format. `tests/fixtures/brain_turn53.log` is the
matching brain.log stretch (lines 1893 to 1928); the test passes it in to show untimed
records are skipped, not misread. (4) The run_s2s first-delta line matches s2s's
`TextDelta` provider event by class name. A first version matched SDK
`response.output_text.delta` events, passed a fake-based test, and would never have fired
live: `ResponsesApiModelHandler._iter_stream_events` yields its own `TextDelta`,
`ToolCall` objects. Checked against the real speech_to_speech 1.0.0 handler in the WSL
s2s venv with a local fake brain: one line per stream.

**The "Rocky, are you ready?" turn (turn_53).** The report on the fixture matches the
plan's expectation: 2 cancellations (19:05:16.018 and 19:05:20.745), speech_end
19:05:19.386, final transcript +2.664 s, brain request +2.795 s, first token +4.778 s
(handler chunk), response done +5.592 s. Both cancellations threw away replies to the
table talk before the question (the brain answered those lines IGNORE), and turn_53 also
holds one "stale speculative turn" LLM cancel. Measured from the last soft-end, the end of
the question itself (19:05:21.695), response done is 3.283 s later.

**Before numbers, full 2026-11-26 run** (`data/logs/20261126-185149`, s2s.log only, first
token from the handler-chunk line): 10 addressed turns, speech_end to first token
p50 3.306 s, p90 8.332 s; speech_end to response done p50 4.218 s, p90 8.444 s;
11 cancellations inside those 10 turns. brain.log holds 16 ADDRESSED records; the other 6
never reached a "Response done" with input tokens, and their records carry no timestamp,
so the report cannot place them. Lane rule: these numbers are recorded here, not in the
before-and-after table, which Task 13 fills.

**Tests added.** `tests/test_timing.py::test_first_token_recorded_once`,
`tests/test_latency_report.py::test_latency_report_on_fixture`,
`tests/test_latency_report.py::test_latency_report_prefers_timestamped_brain_and_delta_lines`,
`tests/test_latency_report.py::test_brain_log_format_round_trips`,
`tests/test_app_integration.py::test_addressed_turn_records_first_token_ms`,
`tests/test_app_integration.py::test_create_app_timestamps_the_brain_log`,
`tests/test_run_s2s.py::test_first_text_delta_is_logged_once_per_stream`,
`tests/test_cli_label_report.py::test_gate_report_reads_timestamped_brain_log`.

**Test runs.** The new tests plus the existing files for the changed modules (`test_timing`,
`test_latency_report`, `test_run_s2s`, `test_cli_label_report`, `test_app_integration`,
`test_app_expression`, `test_app_knowledge`, `test_app_learning`, `test_app_sight`,
`test_companion_ui`): 114 passed, 3 skipped (the WSL-only s2s package tests).

## P38. Table talk no longer cancels Rocky's reply (2026-12-09)

**Hook points (Step 1),** read in the installed speech_to_speech 1.0.0
(`~/.venvs/s2s/lib/python3.12/site-packages/speech_to_speech/` in WSL):

- `VAD/vad_handler.py:247` `VADHandler._should_reopen_current_turn`, already wrapped by
  `patch_vad_handler` (`scripts/run_s2s.py:92-151`). It decides reopen for
  `_begin_pending_reopen_if_needed` (:272), `_ensure_turn_for_speech_start` (:334) and the
  shorter continuation threshold in `_active_speech_min_ms` (:241). A reopen makes the
  answered revision stale, which is the "LLM generation cancelled (stale speculative turn)"
  line.
- `VAD/vad_handler.py:657-665` puts `SpeechStartedEvent(...)` on the unit's
  `text_output_queue` with `interrupt_response` left at its default, True
  (`pipeline/events.py:36-42`, `Field(default=True, exclude=True)`, so it never reaches the
  wire). s2s itself already sends `interrupt_response=False` for a late start (:806-815).
- `api/openai_realtime/websocket_router.py:866-871` reads `in_response` and
  `response_pending`, :880-884 computes `interrupt_enabled = text_msg.interrupt_response and
  ...`, and :889-905 cancels, flushes and logs "speech during %s: cancelled, queue flushed"
  (:901-905). The loop is a closure inside `create_app` (:498), so the only way in without
  editing s2s is the event's `interrupt_response` field. `handlers/audio.py:165-171`
  (`on_speech_started`) honours the same field before it cancels an active response.
- The first text delta lives only in the local loop of
  `LLM/base_openai_compatible_language_model.py:626-668` (`_consume_streaming`); the handler
  keeps no per-turn state that the VAD or the router could read. So the plan's fallback
  applies: the reply start is recorded in the existing `LMOutputProcessor` patch, keyed by
  the response key, at the first `TTSInput` (`LLM/lm_output_processor.py:205-223`, only for
  non-empty text in a response that wants audio). Text reaches it after the reopen grace
  (`_flush` waits in `_turn_output_allowed`, :496-499) and, with `stream_batch_sentences=3`
  (:173), usually as one chunk when a two-sentence reply has finished generating.
- Live transcripts: `STT/transcription_notifier.py:42-92` puts `PartialTranscriptionEvent`
  and `TranscriptionCompletedEvent` on the same `text_output_queue`.

**What changed.** `scripts/run_s2s.py` has `patch_reply_protection(vad_cls, router_mod) ->
bool`, applied in `apply_s2s_patches()` right after `patch_vad_handler`, with
`speech_to_speech.api.openai_realtime.websocket_router` as `router_mod` (it supplies the
event classes the router checks, so the file still imports nothing from s2s at load time).
Per pipeline unit, a `_ReplyGuard` sits in front of `put` on the unit's `text_output_queue`,
which the VAD, the transcription notifier, the LM output processor and the router all share.

- `patch_lm_output_processor` now tells the guard when a response yields its first
  `TTSInput`; that response's turn is protected from then on. Tool-only and empty
  responses never yield one, so they are never protected.
- While a reply is protected, `_should_reopen_current_turn` returns False for its turn, so
  table talk starts a new turn instead of making the answer stale. Other turns reopen
  exactly as before.
- A `SpeechStartedEvent` put while a reply is protected goes out with
  `interrupt_response=False`, so neither the router (:880-905) nor `on_speech_started`
  cancels. The guard holds on to it.
- Barge-in sends the held start again with `interrupt_response` True, the same turn,
  revision and `audio_start_ms`, and `reopened=True` so the realtime service reuses that
  input item. It fires when the live transcript of the held turn (partial or completed)
  names the persona (whole word, any case, as the gate matches), or, checked after every VAD
  chunk, when the reply has been speaking `FAMILIAR_BARGE_IN_AFTER_S` (default 1.0) and the
  current speech has `FAMILIAR_BARGE_IN_MIN_MS` (default 700) of active audio
  (`_current_active_speech_duration_ms`). It fires once, and the reply is not protected
  after it.
- Protection ends when a non-empty transcript completes for another turn (that line gets
  its own response, which is not protected), when a newer reply starts, at barge-in, and
  in `on_session_end` (a new session numbers its turns from `turn_1` again).
- Names come from the persona file `config/brain.toml` names (`[paths] persona`), name plus
  aliases, the same list the gate uses. The thresholds come from a new `[barge_in]`
  section (`after_s = 1.0`, `min_ms = 700`, `familiar_brain.config.BargeIn`), and the two
  environment variables the plan names override it for one launch. If either file cannot be
  read, s2s still starts: default thresholds, no names, and a warning.
- `scripts/start_all.sh`: `--smart_turn_max_wait_ms 800` (was 1200);
  `--unanswered_reopen_ms 1500` unchanged.

**Differs from the plan.** (1) Reply start is the plan's fallback (Step 1, above), not the
first text delta. It comes later: after the reopen grace, and with three-sentence batching
usually when the whole reply has been generated, so table talk while llama is still
writing the reply can still cancel it. (2) `familiar_brain/responses_api.py` is unchanged.
The `TTSInput` the LM output processor already sees is the marker: it exists only for
spoken text, never for the brain's `idle_do_nothing` or empty responses. (3) The plan
does not say when protection ends; the rules above are mine. A known gap follows from
them: once the table finishes a new line during the reply, the next speech start can
cancel the rest of the reply again. (4) The two thresholds live in `config/brain.toml` as
well as the environment, per the Global Constraints. (5) Extra tests beyond the plan's
four: protection ending, the persona names, `brain.toml` thresholds, the `[barge_in]`
config section, and the `start_all.sh` grace.

**What this does and does not reach, measured on the 2026-11-26 run.** In
`data/logs/20261126-185149/s2s.log`, 0 of the 1,045 "speech during pending response", 1
"speech during response" and 476 "stale speculative turn" cancellations fell between a
spoken reply's `ASSISTANT:` text and its "Response done". The only "speech during response"
(19:13:57.479) cut an empty response. All of them came before a reply had any text, which
the plan's rule leaves alone on purpose: the brain decides IGNORE or ADDRESSED and only a
reply's text marks it as worth protecting. So on that night's traffic this patch would
have saved no logged cancellation. The shorter grace touches more: 1,203 segments ended
"Smart Turn: incomplete" and each waited 1200 ms, now 800 ms.

**The client must not hear a held start (review fix).** `interrupt_response` never reaches
the wire, and `handlers/audio.py:165-213` (`AudioHandler.on_speech_started`) answers every
`SpeechStartedEvent` with `input_audio_buffer.speech_started`. The `--native-robot` client
used on 2026-11-26 (`stack.log:7`) treats that as a barge-in:
`reachy_familiar/audio_bridge.py:478-500` clears the robot's audio buffer, sets
`_barge_in_muted` and drops every output audio delta until the next `response.created`. So
the first version still let table talk silence Rocky on the robot, while s2s kept
generating a reply nobody heard and the latency report showed no cancellation. Now
`_ReplyGuard.put` marks a held start (`_familiar_held`, a private attribute, so it is not
serialised), and the new `patch_held_speech_start(audio_handler_cls) -> bool`, applied in
`apply_s2s_patches()` before any `RealtimeService` exists (the service binds
`self.audio.on_speech_started` in its constructor, `service.py:321`), wraps
`AudioHandler.on_speech_started`: it still starts or reuses the input item, and for a
marked start drops only the `input_audio_buffer.speech_started` event. The barge-in start
is not marked, so a real interruption still mutes the client, and with the held start kept
off the wire it is the only `speech_started` the client gets for that speech. s2s's own
`interrupt_response=False` starts (:806-815) are not marked and still go out. This is a
second patch function beside `patch_reply_protection`, whose plan signature stays as it
is. No client and nothing on the robot changed. Checked against the real s2s in WSL: a
marked start through a real `RealtimeService.dispatch_pipeline_event` produced no server
event and set the speculative turn; the reopened barge-in start then produced
`input_audio_buffer.speech_started`.

**Other review points.** (a) Barge-in on a name first seen in a completed transcript does
not lose the addressed line. In the installed 1.0.0, `TranscriptionNotifier.process` only
puts `TranscriptionCompletedEvent` on `text_output_queue` and yields nothing
(`STT/transcription_notifier.py:80-105`); the LLM request is queued by the realtime service
when the router dispatches that event (`service.py:633-684`). The guard puts the barge-in
start ahead of the completed event on the same queue, so the router's cancel, which flushes
`text_prompt_queue` and bumps `cancel_scope`, runs first; its flush of `text_output_queue`
keeps the completed event (`_keep_user_text_event`) and puts it back at the front, and the
line's request is then queued under the new generation. A test pins the queue order.
(b) `persona_names` now imports `familiar_brain.persona` (which needs PyYAML) inside its
`try`, so a missing module falls back to "no names" with a warning instead of stopping s2s.
`_barge_in_thresholds` imports only `familiar_brain.config`, which is standard library only
and in the same package as the unconditional `familiar_brain.stack_health` import, so it is
left as it was. (c) Protection still lasts until another turn's line completes, a newer
reply starts, barge-in, or the session ends; the end of playback is only known inside the
router. With the held start now kept off the wire, speech after the reply has ended no
longer sends the client a duplicate `speech_started`. (d) The "completed crosstalk line
ends protection" rule stays: while a reply is protected every speech start goes out with
`interrupt_response=False`, which would also stop the router from cancelling the pending
responses of ignored table lines, the normal stitching the plan says must not change. The
cost, a shorter protected window at a noisy table, is the known gap under "Differs from the
plan" (3).

**Checked against the real speech_to_speech 1.0.0** in the WSL s2s venv, no models loaded:
`apply_s2s_patches()` patched the real `VADHandler`. A real `LMOutputProcessor` turned a
text chunk into a `TTSInput` and started protection. Reopen of the answered turn was
then refused, a real `SpeechStartedEvent` for the crosstalk went out with
`interrupt_response=False` (its wire form has no such field), and a real
`PartialTranscriptionEvent` "Rocky stop" produced a second `SpeechStartedEvent`
(`interrupt_response=True`, `reopened=True`, same turn). The router and service paths that
read the flag were read, not run.

**Tests added.** `tests/test_run_s2s.py`: `test_crosstalk_does_not_cancel_started_reply`,
`test_named_interruption_still_cancels`, `test_long_interruption_cancels_after_grace`,
`test_ignored_turn_reopen_unchanged`, `test_protection_ends_when_the_table_finishes_a_new_line`,
`test_persona_names_come_from_the_persona_brain_toml_names`,
`test_barge_in_thresholds_come_from_brain_toml`; from the review fix,
`test_held_start_sends_no_speech_started_to_the_client`,
`test_name_in_completed_line_barges_before_the_line`,
`test_persona_names_survive_an_unimportable_persona_module` and the WSL-only
`test_real_held_start_sends_no_speech_started_to_the_client`. `tests/test_config.py`:
`test_barge_in_section_is_optional_with_defaults`, `test_barge_in_section_loads_when_present`.
`tests/test_start_all_vad_args.py`: `test_start_all_reply_grace_after_an_incomplete_turn`
(skipped on Windows; run in WSL, failed on the old `start_all.sh`, passes now).

**Test runs.** All new tests failed first for the missing feature. On Windows,
`test_run_s2s`, `test_config`, `test_start_all_vad_args`, the brain test files that read
`brain.toml` (`test_app_*`, `test_companion_ui`, `test_learning`,
`test_native_robot_and_profiles`, `test_r4_checkpoint`, `test_replay`, `test_speaker_id`,
`test_upstream`), `test_latency_report` and e2e tiers 1 and 2: 394 passed, 5 skipped and
9 failed. Those 9 (`test_t1_f08_*`, `test_t1_f12_*`, `test_t2_f08_*`, `test_t2_f12_4`) fail
the same way with this change stashed, because they need gitignored notes and session files
this worktree does not have. In WSL with the s2s interpreter (pytest borrowed from the
brain venv), `tests/test_run_s2s.py` gave 20 passed, which includes the three real-s2s tests
that are skipped on Windows. `tests/test_start_all_vad_args.py` with the brain venv: 2 passed.
After the review fix: the held-start and persona tests failed first (missing
`patch_held_speech_start`; `ModuleNotFoundError` escaping `persona_names`); the queue-order
test passed at once, as it pins existing behaviour. Then on Windows `test_run_s2s`,
`test_start_all_vad_args` and `test_config`: 27 passed, 6 skipped; in WSL with the s2s
interpreter, `tests/test_run_s2s.py`: 24 passed, including the four real-s2s tests.

## P39. Show Rocky heard you, at once (2026-12-09)

`Choreographer.for_addressed` now gives every addressed turn one gesture unless the gesture
gap (or a zero expressiveness) blocks it: the rule mood or the mood call's answer when there
is one with a gesture, otherwise the new `ack` mood (`motion.ACK_MOOD`). A rule or call answer
of `attentive` (a roll, a plain request) counts as no mood and gets the ack. The ack is an
ordinary gesture: it goes through `_gated`, so it spends `min_gesture_gap_s` (6 s in
`brain.toml`) like any other and blocks a table reaction inside that gap. No new `brain.toml`
tunable: the ack lives in the persona, as every other gesture does.

**Which emotion.** The app's `play_emotion` tool (`reachy_mini_conversation_app`,
`tools/play_emotion.py` on GitHub main, read 2026-12-10) loads
`pollen-robotics/reachy-mini-emotions-library` and resolves an argument as an exact move name
from its allowed set first, then as an intent (`attentive` resolves to `attentive1`, then
`attentive2`; `yes_understanding` to `understanding2`), else a random curated move. Durations
read from the Hub dataset, last value of each move's `time` array, read only:

| move | s | what the dataset says it is |
|---|---|---|
| inquiring1 | 2.14 | asks for more detail |
| success1 | 2.26 | task done |
| surprised1 | 2.48 | surprise |
| inquiring2 | 2.58 | lighter questioning |
| understanding2 | 2.62 | a nod: understood and agree |
| inquiring3 | 2.92 | asks a question |
| yes1 | 3.40 | a long affirmative nod |
| understanding1 | 3.94 | a nod: understood |
| attentive1 | 4.28 | listening, keep talking |
| attentive2 | 6.46 | listening while someone talks |

`ack` maps to `play_emotion:yes_understanding`, which the app plays as `understanding2`, a
2.62 s nod. Differs from the plan's wording:
the shortest move named attentive is `attentive1` at 4.28 s, the move that ran over every
reply until TJ asked what the constant emotes were (the docstring of the old
`test_a_plain_reply_plays_no_emotion_over_speech_and_spends_no_gap`), and the plan itself
asks for a nod. `inquiring1` is shorter but is not in the app's allowed move set, so the app
would play a random move, and it means "tell me more". The intent is sent rather than the
move id because the shipped persona uses intents only
(`test_shipped_example_persona_is_rocky_with_intent_gestures`, which now also allows
`yes_understanding`). The same resolution, with `yes_understanding` mapped to
`understanding2` and `understanding2` in the allowed set, is in the app's v1.0.1 tag, the
oldest release that test names. The robot's own `reachy_familiar` app does not know the
intent and would play `attentive1` for it.

**Persona.** `config/persona.example.yaml` and this worktree's gitignored
`config/persona.yaml` gain the `ack` line. TJ's live `config/persona.yaml` was not edited.
With no `ack` line the code falls back to the persona's `attentive` gesture (the plan says
`play_emotion:attentive`; TJ's live persona maps `attentive` to exactly that, so it nods with
`attentive1` until this line is added under `gestures:`):

```
  ack: play_emotion:yes_understanding
```

**Gaze.** The plan says the `("track", True)` from Task 3 goes out on the same turn. Task 3
is in lane A, so only the gesture side is tested here. With today's attention,
`test_a_plain_addressed_reply_makes_no_mood_call_and_nods` shows the first addressed turn
carrying the tracking-on toggle and the nod together, ahead of the reply text.

**Tests added** in `tests/test_motion.py`: `test_plain_addressed_line_gets_ack`,
`test_mood_rule_still_wins_over_ack`, `test_ack_respects_gesture_gap`, and one beyond the
plan, `test_ack_falls_back_to_attentive_without_mapping`. The first, third and fourth failed
first (no gesture); `test_mood_rule_still_wins_over_ack` passed at once, since it pins
existing behaviour. Tests that pinned the old "a plain reply plays nothing" policy, changed
to expect the nod: in `tests/test_motion.py`
`test_a_plain_reply_plays_no_emotion_when_the_call_fails_or_answers_nonsense` (now
`test_a_plain_reply_nods_when_the_call_fails_or_answers_nonsense`),
`test_a_plain_reply_plays_no_emotion_over_speech_and_spends_no_gap` (now
`test_a_plain_reply_nods_once_per_gesture_gap`),
`test_a_greeting_plays_welcoming_and_a_plain_reply_still_plays_nothing` (now
`..._and_a_plain_reply_nods`), and one assertion each in
`test_addressed_rule_hit_wins_and_skips_the_mood_call` and
`test_a_rule_mood_with_no_gesture_is_left_to_the_call`; in `tests/test_app_expression.py`
`test_a_plain_addressed_reply_makes_no_mood_call_and_plays_no_emotion` (now `..._and_nods`)
and `test_a_greeting_to_rocky_waves_but_a_request_after_hey_does_not` (now
`..._only_nods`); in `tests/test_app_integration.py` the first assertion of
`test_a_revised_line_carries_the_preface_its_superseded_version_took`; in
`tests/test_persona.py` the intent set of
`test_shipped_example_persona_is_rocky_with_intent_gestures` gains `yes_understanding`.

**Replay** of the full 2026-11-26 session with this worktree's `config/persona.yaml` (with
the ack line): 17 gestures, 5.97 per hour (was 12, 4.21), mood counts ack 5, alarmed 5,
amused 5, sad 1, cheer 1, `max_gestures_in_any_60s` 3 (was 2). Five of the ten replayed
addressed lines nod; with both gaps set to 0 all ten do, so the other five fell inside the
6 s gesture gap.

**Test runs.** New tests failed first as above. Full suite on Windows with the change:
16 failed, 863 passed, 14 skipped, 2 deselected; one failure was
`test_shipped_example_persona_is_rocky_with_intent_gestures` on a first pick of the move id
`understanding2`, fixed by switching to the intent. The other 15 (`test_r3_nephria.py`
three, e2e tiers 1 to 4 twelve) fail the same way with this change stashed: they need
gitignored notes and session files this worktree does not have (see P38). Final run of
`test_motion`, `test_persona`, `test_app_expression`, `test_app_integration`,
`test_replay`, `test_behavior`, `test_llm`, `test_responses_api`, `test_companion_ui`,
`test_native_robot_and_profiles`, `test_speaker_id`, `test_upstream`,
`test_wake_and_reachy_app`, `test_r4_checkpoint`: 233 passed.

<!-- end of lane B section -->

### Lane C: expression and voice (Tasks 10 to 12)

Entries P40 to P42.

## P40. Reactions that understand the line, without an LLM call (2026-12-09)

New `familiar_brain/mood_match.py`: `MoodMatcher(embed, prototypes, *, threshold=0.62,
margin=0.04)`, called with a line, answers a mood in `REACTION_MOODS` or `"none"`. It embeds
every example line once at construction, takes each mood's closest example by cosine
similarity, and answers the top mood only when that similarity is over `threshold` and beats
the next mood's by at least `margin`. `load_prototypes(path)` reads
`config/mood_prototypes.yaml`. `REACTION_MOODS` in `motion.py` now ends with `curious`,
`joyful`, `angry` (the persona already maps them). `app.py` builds the matcher on the
embedder the knowledge store already holds loaded and passes it to the Choreographer as
`reaction_classifier` when `[motion] reaction = "embed"`. New `[motion]` keys, in
`config.py` and `config/brain.toml`: `reaction` ("rules" or "embed"; anything else fails at
load), `reaction_threshold`, `reaction_margin`, `mood_prototypes`. `replay()` takes an
optional `reaction_classifier` (default None, so the existing replay is unchanged), and
`scripts/replay_session.py --reaction-embed` builds the matcher with bge-small and the
`[motion]` values.

`config/mood_prototypes.yaml`: 88 lines, 10 to 12 per mood, written from real lines of the
2026-11-26 session with every player and character name removed. Two passes changed the
first draft after reading what each example line won on the full session: examples that
carried dice numbers or table filler ("Twenty three and twenty seven to hit", "Okay, you're
good. Let's go.", "Pardon me? What?") matched rules talk and logistics, so they were
rewritten around the feeling and the numbers dropped; and 7 lines were added for scenes the
session has few of (a death, a betrayal, a kill, treasure, a monster landing).

Differs from the plan, or fills a gap it left:
- `config/brain.toml` sets `reaction_threshold = 0.72`; the class and `config.py` keep the
  plan's 0.62. bge-small similarities run high: the median best-example similarity over the
  session's 742 distinct table lines of 5 or more words is 0.63, so at 0.62 the matcher fired
  on 210 of them. Reading the lines that cleared each cut: above 0.72 nearly all are dramatic
  table moments; between 0.66 and 0.72 about two thirds are logistics ("Uh and just go back
  to my drink", "We're gonna come back to you", "It's also a good one"). The margin stays 0.04.
- `config.py` defaults `reaction` to "rules", so a brain.toml without the key (and every
  test config) behaves as before; `config/brain.toml` turns it on with "embed".
- A mood name in the prototypes that is not in `REACTION_MOODS` raises `ValueError`, so a
  typo cannot leave a mood silently dead.
- If both `reaction = "embed"` and `llm_reaction = true` are set, embed wins. The LLM path is
  otherwise untouched, but it now offers the model all 8 reaction moods while
  `REACTION_INSTRUCTION` still describes 5 (it is off in brain.toml).
- As with an LLM "none", a matcher "none" on an AMBIENT line suppresses the alarmed
  fallback. The 2026-11-26 session has no AMBIENT lines, so the replay is not affected.
- Tuning used the same session the examples were written from, so its numbers flatter the
  matcher: many of the 70 lines it fires on are the lines the examples were drawn from, or
  revisions of them. The earlier session of that night, `20261126-185453-dfb45e` (193 lines, not used for the
  examples), is the held-out check below.
- Known gap: a narrated death not like any session line ("The old captain is dead. We buried
  him at sea this morning.") scores sad 0.67 with a clear margin, under 0.72, so it stays
  quiet. Lowering the threshold to catch it lets the logistics band above through. Task 11
  can revisit with the liveliness targets.
- This shell has `SSL_CERT_FILE` pointing at a missing miniconda `cacert.pem`, which makes
  sentence-transformers fail before it reads the cache. bge-small is cached on Windows; the
  slow test and the replays below ran with `SSL_CERT_FILE` unset and `HF_HUB_OFFLINE=1`.

Numbers (replay with `--reaction-embed`, `config/brain.toml`, `config/persona.yaml`; the
"before" figures are the same command without the flag):
- Full session `20261126-191123-88fd8f`: 65 gestures, 22.8 an hour (before 12, 4.21); scared
  11, alarmed 12, sad 10, curious 8, amused 8, cheer 6, angry 5, joyful 5; at most 4 in any
  60 s. The matcher clears the cut on 70 of the 742 distinct table lines of 5 or more words.
- Held out, `20261126-185453-dfb45e`: 4 gestures, 17.8 an hour (before 2, 8.9). It fires on 2
  of 98 distinct eligible lines: a lettuce joke (amused) and a threat at the table (angry).
- Sample fixture: 12 gestures, 37.0 an hour (before 1).
- Small talk: "pass the chips" 0.62, "I got Taco Bell before this" 0.60, "okay" 0.66,
  "yeah" 0.62, all under 0.72; the last two have under 5 words and never reach the matcher.
- Cost: about 24 ms a line on the laptop CPU; the model load (12.2 s) is the store's, paid at
  start-up.

Tests added in `tests/test_mood_match.py`: `test_obvious_lines_map_to_moods`,
`test_small_talk_is_none`, `test_margin_blocks_ambiguous`, `test_threshold_blocks_weak_matches`,
`test_answers_are_reaction_moods`, `test_unknown_mood_in_prototypes_fails_loudly`,
`test_shipped_prototypes_cover_every_reaction_mood`, `test_shipped_prototypes_name_no_player`
(skips without `config/players.txt`), `test_config_defaults_keep_rules_and_brain_toml_turns_embed_on`,
`test_an_unknown_reaction_kind_fails_loudly`, `test_app_wires_the_matcher_when_reaction_is_embed`,
and the slow `test_real_model_maps_table_lines` (bge-small, brain.toml threshold and margin).
The fast tests use a keyword embedder with known geometry. In `tests/test_replay.py`:
`test_replay_passes_lines_to_a_reaction_classifier`,
`test_cli_reaction_embed_flag_uses_the_mood_matcher`. `tests/test_motion.py`
`test_reaction_moods_are_the_narration_reactions_and_cheer` now expects the 8 moods.

## P41. Tune liveliness against the real night (2026-12-09)

`config/brain.toml` `[motion]`: `reaction_gap_s` 10 to 20, `reaction_threshold` 0.72 to
0.60, `reaction_margin` 0.04 to 0.01; `min_gesture_gap_s` stays 6. `config/mood_prototypes.yaml`:
21 of the 88 example lines reworded, and a new `none` entry of 23 lines of table talk that
should play nothing (dice sums, turn order, distances, skill checks, drinks, phones).
`familiar_brain/mood_match.py`: `MoodMatcher` accepts that `none` key and treats it like a
mood, so a line closest to a `none` example answers none and a mood must beat it by the
margin; nothing else in the class changed. `familiar_brain/motion.py`: the crit rule no
longer reads "Critical Role" (the show) as a crit. New `scripts/embed_replay_fixture.py`
stores bge-small vectors for the sample fixture and the prototypes in
`tests/fixtures/session_20261126_sample_bge.npz` (297 lines, float16, 229 KB), so the
liveliness test runs the real `MoodMatcher` on the real model's vectors in about a second,
deterministically, with no model load. A stored-vector replay of the sample gives the same
report as the live-model replay (37.0 an hour before, 83.2 after).

Differs from the plan, or fills a gap it left:
- The plan names the two gaps and the threshold. Raising the gap and lowering the threshold
  alone could not reach 40 an hour on the full session: at margin 0.04, even threshold 0.56
  gave 34.8 an hour (with a draft of the `none` examples), as the margin between two moods
  blocked more lines than the threshold did, and each threshold step mostly let in logistics.
  So the margin was lowered too, and the `none` examples were added to do the
  filtering the threshold and margin did before. That needed the one-line change in
  `mood_match.py`; `config.py` keeps the Task 10 defaults (0.62, 0.04).
- The `none` lines and the rewordings come from reactions that misfired on this same session,
  so the full-session numbers flatter the matcher. The held-out session (below) is the check.
- The full session and the fixture cannot both sit at 50 to 80 an hour. The span of the full
  session (10,255 s) includes 4,366 s in which no line reached the brain: 59 min from 20:33
  and 14 min from 19:51 local. `s2s.log` has no transcription in the long one, only pool polls
  and then "connection open", so the robot link was down. Across every setting tried the
  sample's rate was about 1.9 times the full session's, so 50 on the full session puts the
  sample near 95. The shipped values give 43.2 on the full session (75.2 an hour over the
  time the brain was hearing lines) and 83.2 on the sample.
- Lane B's `ack` is not in this branch. The sample has 5 addressed lines and none gestures
  today, so the ack can add up to 5 there (up to 98.6 an hour, over 90) and about 10 on the
  full session (about 46.7). If Task 13 sees the sample over 90, `reaction_threshold = 0.62`
  gives, before the ack, 36.9 on the full session, 67.8 on the sample and 71.2 held out.
- `test_shipped_prototypes_cover_every_reaction_mood` now expects the 8 moods plus `none`; the
  8 to 12 lines rule applies to the moods only.

Forty random fired reactions (Python `random.Random(0)`, from the full replay during tuning:
threshold 0.58, margin 0.02, reaction gap 18, 125 gestures). Plainly wrong, with the fix;
names are left out:
1. amused, keyword rule: "what's that critical role thing on Prime?". The crit rule matched
   "critical". Fix: `crit(ical)?(?! role)` in `TABLE_RULES`.
2. curious: "Uh [name] and [name]. Um". Fix: `none` example "Um, yeah, those two. Um."
3. curious: "it's not even in gift format when I do it this way, it's fine" (phone talk, 0.580).
   Fix: `none` example about a phone format; threshold now 0.60.
4. angry: "You can't do that. That's okay. That's okay." From "Whatever. Shut up.", reworded
   to "Shut up. Just shut up already."
5. scared: "Up on the roof of the odds." Fix: `none` example "You're up on the roof, by the door."
6. joyful: a creature "gilding ... covered in barnacles". The gold examples were reworded
   ("We're rich! We're so rich!"; "He's like a kid in a candy shop." became "He's so happy,
   like a kid on his birthday."). Not fixed: it still
   wins joyful through "You open the chest and find a pile of treasure.", which the slow
   real-model test needs for a chest of gold.
7. sad: "are you stepping away from the blackjack table?" From "You would probably leave her
   to die?", reworded to "She is going to die and we can't save her."
8. alarmed: relationship banter ("the first one that actually wanted to sleep with [name]").
   From "He betrayed us. He was a traitor the whole time.", reworded to "It was a betrayal.
   He was a traitor all along."
9. cheer: "Thunderclap, there is no damage". From "You took that hit like it was nothing.
   Let's go!", reworded to "You did it! Let's go!"
10. curious: "I've witnessed the time as well. I have noted at one time." From "Am I familiar
    with that sigil?", reworded to "What is that symbol? Have I seen it before?"
After the fixes, lines 2, 3, 4, 5, 7, 8, 9 and 10 answer none and line 1 hits no rule.
The other 30 were right or a plausible glance (a laugh, "Ooh, we did it", a man pulling a
club, the counterspell reveal). Two earlier passes over every fired reaction, at thresholds
0.64 and 0.62, made the other rewordings and most of the `none` lines.

A second draw of 40 (`random.Random(1)`) on the shipped values still finds 9 plainly wrong,
left as they are: names only (angry), "a couple hundred people, mostly nobility" (joyful),
"your mother is" (scared), "He's a very suave" (joyful), "Like the hard channel off" (cheer),
a thank-you about getting paid (sad), a D&D purse for Christmas (sad), "head in the direction
of where I last saw [name]" (cheer), "Uh on a a total" (angry). So about one reaction in
four or five is a wrong mood at this rate; most of those are fragments and run-ons with
little in them. Raising the threshold trades them for fewer reactions (see above).

Numbers (`scripts/replay_session.py --reaction-embed`, `config/brain.toml`, `config/persona.yaml`,
live bge-small; "before" is the P40 configuration):

| run | gestures | gestures_per_hour | top mood share | max_gestures_in_any_60s |
|---|---|---|---|---|
| full session, before | 65 | 22.8 | 0.18 | 4 |
| full session, after | 123 | 43.2 | 0.19 (scared 23) | 3 |
| sample fixture, before | 12 | 37.0 | 0.33 | 4 |
| sample fixture, after | 27 | 83.2 | 0.26 (scared 7) | 3 |
| held out `20261126-185453-dfb45e`, before | 4 | 17.8 | 0.50 | 2 |
| held out, after | 17 | 75.6 | 0.29 (curious 5) | 3 |

Full session moods after: scared 23, amused 22, curious 17, joyful 14, alarmed 14, sad 13,
angry 10, cheer 10. Without `--reaction-embed` (rules only) the full session now gives 11
gestures, down from 12: the Critical Role line. The narrated death P40 could not catch ("The
old captain is dead. We buried him at sea this morning.") now answers sad.

Tests added: in `tests/test_replay.py`, `test_replay_liveliness_targets` (sample fixture,
brain.toml values, real `MoodMatcher` on the stored vectors: 40 to 90 an hour, no mood over
45%, at most 4 in any 60 s) and `test_stored_vectors_cover_the_sample_and_the_prototypes`
(fails naming the first line to re-embed); in `tests/test_mood_match.py`,
`test_none_prototypes_veto_a_mood`; in `tests/test_motion.py`,
`test_critical_role_the_show_is_not_a_crit`. The slow `test_real_model_maps_table_lines`
passes on the new prototypes and values.

## P42. Rocky speaks like a creature, and answers what was asked (2026-12-09)

`familiar_brain/responses_api.py`: new `clean_spoken(text) -> str` drops parenthesised and
asterisked stage directions (an unclosed one to the end of the text) and a leading
"Telepathically,", then tidies the spaces left behind. `SpokenFilter` applies it to a stream
of deltas: text after a still-open "(" or "*" is held until it closes, and the start of a
reply is held while it could still become "Telepathically", so a direction split across
deltas is caught. `clean_spoken_frames(frames)` wraps the upstream SSE frames; `app.py`'s
streaming generator now iterates `clean_spoken_frames(upstream.stream(...))`. Deltas that
clean to nothing are dropped, and so is a message item with no text left, so a reply that
was only a stage direction goes out as an empty response, is logged at INFO ("reply was
only stage directions, spoken as nothing"), and does not count as spoken (no `mark_spoke`,
no follow-up window). The two real replies: "(Rocky remains motionless, observing the
sudden surge in vocal volume and kinetic energy.)" (s2s.log, 19:05:48) becomes nothing;
"Telepathically, I signal my readiness, Brokk." (19:13:31) becomes "I signal my readiness, Brokk."

`familiar_brain/persona.py`: the two rules, in the plan's words, in the fixed part of the
prompt. "Say only words Rocky speaks aloud. Never describe your own actions, never use
brackets, never say 'telepathically'." opens the "Fixed rules that override anything above"
block; "When asked to roll, call the roll tool and then say the result in one short
sentence." ends the roll tool block. Both are string definitions only; the line that joins
the blocks, which Lane B reorders for the stable prefix, is untouched.

`familiar_brain/gate.py`: an introduction is a naming and so ADDRESSED: "this is Rocky",
"meet Rocky", "say hi/hello (to) Rocky" when the name ends its clause, and "Rocky, say
hi/hello". It is checked before the adjective rule, because "This is Rocky." read as the
copula adjective ("the path is rocky.") and was ignored four times at 19:42. "This is
rocky terrain." still reads as the adjective.

`config/lexicon.tsv`: `Roggy` added as a variant of Rocky. Searched: every word in the full
session log (1,438 lines) and the `Live:`/`USER:` lines of `s2s.log` starting ro-, ra[ck]-,
ri[ck]-, rog-, rok-, "rock + word", plus lucky, hockey, rocco. Found:
- "Roggy say hi." (19:42:54, 32 s after "This is Rocky."; the Evidence section's "Rocky,
  say hi"). Added. With it the line reaches the gate as "Rocky say hi." and is ADDRESSED.
- "Actually, Rock dear (or deer), will you feature/theater and get me a refresher?" (19:38:40,
  about twenty partials in s2s.log). Not added: "Jill was Rock's character" earlier in the
  session shows Rock is also a person's name at that table, and two words cannot be mapped
  safely by this lexicon.
- Rocco (19:33, an invitation handed to a character), Rocka and Raka (Thraka), rocket and
  rocketed (the word): not the familiar.
The comment "Rocky needs no entry: it transcribes cleanly." is replaced with these findings.

Differs from the plan, or fills a gap it left:
- The speech rule renders the persona name (`f"... words {p.name} speaks aloud ..."`), so it
  is the plan's exact sentence for Rocky and does not name Rocky in a prompt for another
  persona.
- A rule against stage directions was taken out after the 2026-09-16 live measurements
  (every wording then made Gemma write movement calls as text). This wording is new and not
  measured live; the comment in `persona.py` and the docstring of
  `test_fixed_blocks_carry_no_rule_against_stage_directions` now say so. That test still
  passes, since none of its phrases appear. Task 14 must try a movement request ("Rocky,
  look to your left") as well as a roll, and `clean_spoken` stays as the backstop either way.
- Square brackets are not stripped; the plan names parentheses and asterisks. A real
  parenthetical such as "a 17 (12 plus 5)" is dropped too.
- The message item (`response.output_item.done`, which speech-to-speech keeps as the
  assistant turn in its history) is cleaned as well as the deltas, so the history does not
  teach the model its own stage directions. `response.output_text.done` and the text inside
  `response.completed` are left as llama sent them: speech-to-speech does not read them
  (docs/protocol-notes.md 2). The non-streaming path (warmup, compaction) is not filtered.
- The introduction rule also wakes Rocky on a DM line ending "this is Rocky." about terrain.
  Accepted: the plan asks for introductions to be addressed.

Numbers: `scripts/replay_session.py` on the full 2026-11-26 session (rules only, no lexicon in
the replay) gives `addressed` 15, up from 10: the four "This is Rocky." revisions and one
follow-up inside the window they open.

Tests added: in `tests/test_app_integration.py`, `test_clean_spoken_strips_stage_directions`
(the two real replies plus asterisks, a mid-sentence and an unclosed parenthesis),
`test_clean_spoken_handles_split_delta` (a parenthesis and "Telepathically," each split
across deltas, through the app's stream), `test_stage_direction_only_reply_is_spoken_as_nothing`,
`test_roll_request_offers_roll_tool` (with `config/persona.example.yaml`, the request to
llama for "Rocky, can you roll the dice?" offers `roll` and carries the rule); in
`tests/test_gate.py`, `test_introduction_is_addressed` (8 lines including the real 19:42
segment), `test_misheard_name_from_real_session_is_addressed` ("Roggy say hi." through the
shipped lexicon) and "This is rocky terrain." in the adjective list; in
`tests/test_persona.py`, `test_prompt_has_speech_rules`. `tests/test_r3_nephria.py` has 3
failures in this worktree before and after the change: they need gitignored files under
`data/notes/` that only the main checkout has.

<!-- end of lane C section -->

### Integration (Task 13)

Entry P43.

## P43. Integration, whole-branch review and a lost log (2026-12-10)

**Merges.** Lanes A, B and C merged into `rocky-gaze` in that order. Conflicts were all two
lanes adding beside each other (`[gaze]` and `[barge_in]` in brain.toml, config.py and
test_config.py; imports in app.py and replay.py; new tests at the end of
test_app_integration.py); both sides were kept. One semantic clash:
`test_gaze_disabled_keeps_always_on` (lane A) expected nothing on an addressed turn, and lane
B's acknowledgement now sends the nod; it now expects exactly that nod and still checks for no
tracking toggle and no move_head.

**Liveliness retune.** With Task 9's nod the sample replay reached 92.4 gestures an hour, over
the 90 ceiling of `test_replay_liveliness_targets`. A sweep over reaction_threshold
(0.60, 0.61, 0.62), reaction_margin (0.01, 0.02) and reaction_gap_s (20, 22, 25) on the sample,
the full session and the held-out session picked reaction_threshold 0.61 with the rest
unchanged: sample 86.3, full 42.1, held-out 71.2 an hour, top mood at most 31%, at most 4 in a
minute. TJ's gitignored `config/persona.yaml` got the line `ack: play_emotion:yes_understanding`
(P39), so the nod is the 2.6 s move rather than the 4.3 s attentive one.

**Whole-branch review.** Eight reviewers, one per Review Focus item, one for the Global
Constraints, one for merge seams and one for the riskiest code, found 33 issues; each went to
two skeptics told to refute it. 26 survived, many of them the same bug seen from different
lenses, and all were fixed in four parallel branches, each checked by a fresh reviewer:

- Gaze. The director treated a look as permanent, but the conversation app's idle breathing brings the head back to neutral a moment after a move_head. Looks are now transient: after a new tunable [gaze] look_hold_s (default 3.0 s), and once tracking lets go, the director takes the head to be at home. An idle look never picks where the head already faces, so from home it goes left or right, and front is chosen only to come back from a side the head is still on. A voice from the side of the last look gets a fresh glance once the hold has passed. An addressed line while tracking now restarts the max_lock_s lock instead of falling into the look-away, so a back-and-forth no longer gives every other reply facing the floor. Only a line not said to Rocky, inside the engage window, can start the look-away. app.py calls GazeDirector.on_reply_start() once, at the first spoken text token. It emits nothing (that turn's tool calls are already out) and restarts the lock and the engage window, so a line early in the reply does not break eye contact. A mutex guards the director's state because that call comes from the streaming reply's thread. With the shipped timings (6 s lock plus 2 s look-away equals the 8 s window), a look-away now usually ends the engagement rather than resuming tracking. An addressed line from a placed voice (known face first, else DoA) that differs from where the head points, with tracking off, now sends move_head toward that side before head_tracking(true), inside min_hold_s too, so the tracker acquires the speaker's face. A line with no bearing within speaker_glance_s of the last line that had one holds the head. The shortened idle wait after a glance is gone, since the app already brings the head home: after a glance the next idle look waits idle_shift_s, as the plan's Task 2 text says. So one speaker with an intermittent DoA reading no longer swings the head to the empty side at either 2.5 s or 7 s line gaps. A revision rewind now restores the director (snapshot and restore, its random state included), so the revision sends the look its dropped first version sent. On an unmute or a wake from Deep Night that leaves Rocky awake, state.tracking becomes None (unknown), and the next turn sends whichever toggle the director wants. This covers the native reachy_familiar client, which switches its tracker on by itself on wake. One narrow race remains: on the native path, a line arriving within the client's 0.8 s poll of the wake has the welcoming cue wake the creature after that turn's toggle. The director runs on time.monotonic. Replay of the full 2026-11-26 session: tracking_on_share 0.70% to 0.96%, longest_tracking_s 17.1 s to 31.0 s, gaze_moves 235 to 233 (about 82 an hour, all now real moves). The sample's longest run went from 10.5 s to 31.0 s: three addressed lines at +118.1, +122.1 and +138.6 s, then nothing until +149.1 s. Every part of that run is engagement with players talking to Rocky, so test_replay_gaze_targets now allows 32 s.
- Faces. Four confirmed review findings on face enrolment and the silent look are fixed. First, an enrolment now takes its frame only from a look sent after Enrol face was pressed. face_state counts looks (look_seq) and records the count when an enrolment is armed (armed_seq). A frame from an earlier look is only matched. Call ids cannot be used for this, because speech-to-speech rewrites them and P21 can strip the call. FaceBook.enroll also refuses a face that already matches a different enrolled name. Second, a waiting enrolment ends with reason 'cancelled' whenever POST /api/camera or POST /api/behavior leaves the eyes closed, through a new on_camera_off callback on register_companion_routes. It also ends with reason 'timed out' after the new [gaze] face_enroll_timeout_s (default 180, the length of the UI watcher). Third, a silent-look result with no frame ends the enrolment with reason 'no frame', and the new [gaze] face_retry_s (default 10) spaces looks out even while an enrolment waits. A result that says image_attached but holds no image is speech-to-speech's tool follow-up prefetch: it is left waiting for the frame, so the enrolment survives and a stripped frame does not reach Gemma. Fourth, scripts/run_s2s.py patch_chat_pending_tools no longer treats a pending camera call with SILENT_LOOK_ARGS as blocking. In s2s 1.0.0 a line said while a call blocked was dropped, not delayed, so the Task 5 note's 'holds back an addressed reply' and its Task 14 check for a delayed reply were wrong. A late frame's response.create during a reply gets conversation_already_has_active_response and leaves the reply alone. This was checked against the real Chat in WSL, run as a script because the s2s venv has no pytest. last_enrolment now carries a reason only for the three new failure kinds. companion_plus.js still shows its fixed 'needs exactly one face' text for every failure, which is wrong for these reasons. It was left alone because it is outside this cluster's files. Still open: a frame delayed past face_retry_s would be credited to a newer enrol look. Also, since an addressed turn can now go ahead while a look is out, a frame whose call speech-to-speech strips afterwards reaches Gemma, as the stripped-call test already documents.
- Speech. clean_spoken no longer treats every asterisk span as a stage direction. Asterisks around one to three words are emphasis, so the words stay ("Do *not* open that door" is spoken as "Do not open that door"). Before, deleting them could flip a sentence's meaning. Longer asterisk spans are still dropped. A run of asterisks with whitespace on both sides, as in "5 * 3" or a bullet, is literal. An asterisk still open when the reply ends is also kept, so the words after it are no longer lost. The limit of three words is the module constant MAX_EMPHASIS_WORDS, not a brain.toml setting, because it is a text rule like the lexicon's MIN_FUZZY_LEN and not a runtime tunable. Parentheses are now removed repeatedly, so nested ones go too. An unclosed parenthesis drops the rest of the reply only when a word follows it, as in a direction cut off at the end ("A twelve. (I settle back" is spoken as "A twelve."). A "(" after ":" or ";" (an emoticon) or before a space is literal and never pairs with a later ")", so "Hmm :( that hurts. Run!" is spoken whole (orchestrator fix after the cluster review, commit e0589f4; 30000-case streaming fuzz, 0 mismatches). The streaming filter holds text by the same rules and ignores asterisks inside parentheses, so what streams out always equals clean_spoken of the whole reply. Cost: a short action like "*nods*" is now spoken as "nods", and an unpaired opener such as "2*6" mid-reply holds the rest of the reply until the stream ends. The must_speak guarantee in upstream now counts only text that survives clean_spoken, so a reply that is only a stage direction gets the existing single ask-again with no tools, rather than silence. The reply guard in run_s2s.py changes in three ways. First, a finished line from another turn ends protection only when nothing is held or the line belongs to the held speech; a later held start keeps its barge-in, and any line other than the one being answered can barge in by naming Rocky. Second, the guard is also cleared when the LM output processor sees the session end, so a first TTSInput released after the VAD's session end cannot protect the next session's turns. Third, persona_names adds the lexicon's misheard spellings of the persona name and aliases ("Roggy"), so barge-in by name hears the same names the gate accepts. tests/test_run_s2s.py was later run under the WSL s2s interpreter with pytest from a temporary --target directory (see below). Addendum on asterisk pairing: the first fix for finding 23 counted a '*' as literal only when it had whitespace on both sides. A star inside a word or number, as in '2*6' or '2d6*2', still paired with the next asterisk in the reply, so 'Deal 2d6*2 damage. *Never* flee.' was spoken as 'Deal 2d62 damage. Never* flee.' and a dice result became a different number. Asterisk runs now follow flanking rules. A run opens a span only at the start of a word (no letter or digit before it, no space after it). It closes a span only at the end of a word (no space before it, no letter or digit after it). Every other run is literal. _unstar and _safe_end pair runs the same way, so the streamed text still equals clean_spoken, and a 200000-case fuzz found no mismatch. To keep '*whirs (softly)*' closing under these rules, closed parentheses are now blanked to a gap character instead of spaces, and that character turns back into spaces before the text is spoken. A star just before a parenthesis that is still open is held until the parenthesis closes. Behaviour on the 2026-11-26 run logs is unchanged. No new tunables.
- Sound direction and latency report. Sound direction was read once per turn when the brain request arrived. By then the line's speaker had been quiet for about half a second or more, and speech_detected is the mic array's live flag, so the read usually gave None or picked up whoever was talking next. RobotLink now polls the daemon's read-only GET /api/state/doa on a daemon thread inside the brain, every [gaze] sound_direction_poll_s (default 0.2). It keeps the last angle seen with speech_detected true, with its time. bearing() answers at once from that cache while the reading is at most sound_direction_max_age_s old (default 3.0); otherwise it returns None. The request thread never waits on the robot, there is no new process, and nothing but this GET goes to the robot. The caps-file gate, FAMILIAR_NO_ROBOT and the 3-failure 60 s backoff are kept, the backoff now inside the poller. The poller starts only when [gaze] enabled, use_sound_direction and a robot host are all set, and the app's close() stops it. One app.py comment above the bearing read was reworded because it no longer described the code. latency_report placed every line without a turn id under the VAD turn named last, so a turn starting mid-reply could take the previous turn's request, first token and Response done. It now pairs them by order: a turn's request is the first pipeline POST after its last transcript and before the next one. Untagged POSTs come from outside the pipeline and are ignored. First-token lines belong to the latest request. A Response done belongs to the oldest request still open. A cancelled generation, a stale generation-done and table talk cancelling the reply close requests that will never get a done. Pure FIFO was rejected because on the 2026-11-26 log it drifts by one after a transcript that was flushed before its request. A real overlapping-turns fixture (19:43:47 to 19:44:03) was added. On that run, which predates P38, the corrected report is identical to the old one.

Rejected by the skeptics (7): one-voice-from-one-side stopping the look-around, known_face
being bookkeeping only (later fixed anyway under the gaze cluster), CI coverage of the muted
guards, Forget faces needing Eyes Open (left as the plan says; worth TJ's call), and three
"tests are skipped here" items that only held while the face models were absent.

**The 2026-11-26 run logs were deleted.** `start_all.sh` keeps the newest 20 run directories
under data/logs and removes the rest. The e2e tests in test_tier1_happy_paths.py,
test_tier2_edge_errors.py, test_tier3_cross_feature.py and test_tier4_dnd_scenarios.py
launched the real `scripts/start_all.sh` (it cds to its own parent,
so the test's cwd did not matter): every full run of the suite made about 8 run directories in
the real data/logs and relinked data/*.log. The suite ran three times in the main checkout on
2026-12-09 and 2026-12-10, and the third run pruned the five recorded runs
`20261126-170206`, `-170445`, `-171449`, `-180452` and `-185149` (s2s.log, brain.log,
llama.log). No other copy was found on disk or in WSL. What survives: the session transcripts
in data/sessions, the excerpts committed as tests/fixtures/s2s_turn53.log, brain_turn53.log and
s2s_overlap_turn186.log, and every before number in this file. Windows File Recovery might
still find them; it needs admin rights and a second drive, so it was left to TJ. Fixed: all ten e2e launches now run a copy of scripts/ and config/ in tmp_path
(`_start_all_repo`), and a session fixture in tests/conftest.py
(`_tests_leave_the_real_run_logs_alone`) fails the run if any test leaves a new run directory
in the real data/logs. A full e2e run afterwards: 245 passed, data/logs unchanged. The stub run
directories the tests had made were removed.

**Verification.** Final full suite on Windows, `uv run pytest -q`: 1020 passed, 14 skipped, 3 deselected (baseline 843 passed, 12 skipped, 2 deselected); the skips are the WSL-only s2s tests and the existing environment skips; the s2s patch
tests (tests/test_run_s2s.py, tests/test_start_all_vad_args.py) under the WSL s2s interpreter
with the real speech_to_speech 1.0.0: 31 passed. Face models fetched into data/models with
scripts/fetch_face_models.py (same hashes as lane A's copy), so the face tests run rather than
skip.

<!-- end of integration section -->

## P44. Game-night polish: slot isolation, a guarded memory and the native app (2026-12-10)

Done on the afternoon of the game, with the robot connected. Each fix was made on its own
`game/*` branch and merged into rocky-gaze.

**Rocky runs on reachy_familiar, never Pollen's app.** The first robot check used
`launch.ps1`, and robot_connect.py started Pollen's `reachy_mini_conversation_app` on the
robot instead of our own app. That was wrong, and it was stopped at once. The game path is: start
`reachy_familiar` on the robot (`POST http://10.0.0.100:8000/api/apps/start-app/reachy_familiar`
or the robot dashboard). The app finds the laptop over UDP 8092 and POSTs /wake to the wake
daemon (port 8091). The daemon runs `start_all.sh --native-robot --auto-session`. `launch.ps1`,
`launch_rocky.bat` and robot_connect.py are not for robot runs.

**The campaign memory was corrupted by two requests on one llama slot.** The memory read
`## Story so roll{expression:<|"|>1d20<|"|>}<tool_call|>`, and a one-line session had a
summary about a ruin, a hermit and a silver locket. To reproduce it, a streamed tool request
and a non-streamed summary ran at the same time on the live llama-server's slot 0. Summaries
came back as "## Story so far out! Let's see what the dice say for you!" and "##". There were
three ways in, and each is now closed:
- The summariser has its own slot: `[upstream] summary_slot = 2`, and llama runs `-np 3 -c 36864`
  (12288 tokens a slot, as before). VRAM with the whole stack up: 8.1 of 12.3 GB.
- speech-to-speech's `compact_history` (on by default) made a background non-streamed call
  through the brain on slot 0. start_all.sh now passes `--compact_history False`.
- Upstream holds a slot-0 lock around every streamed round and `complete()`, with a bounded
  wait (`[upstream] slot_wait_s = 3.0`, clamped at 0). If the wait runs out, it goes ahead and
  logs a warning rather than leaving a player waiting. This covers the camera follow-up
  prefetch and Companion /api/chat.

**The memory refuses markup.** `summariser.ask` rejects answers that hold chat-template or
tool-call markup. `campaign._fold` refuses a merge whose "## Story so far" section is missing
or empty, and keeps the old memory.

**Startup waits for llama.** The brain used to warm up and learn at once, and got a 503 while
llama was loading. `familiar_brain/readiness.py` now polls llama's /health, and an `llm-ready`
thread then warms up (unless a real turn got there first) and runs the learner's catch-up
(`[upstream] ready_timeout_s = 300`, `ready_poll_s = 2`).

**Small fixes.** The Companion face-enrol dialog says why enrolment failed (cancelled, timed
out, no frame, or not exactly one face). The persona's acknowledgement nod
(`play_emotion:yes_understanding`) was not a move the native app knew. It now maps to
`yes1`/`understanding1` in `EMOTION_LIBRARY`, and a test checks that every persona gesture
has a native move. The app was redeployed to the robot, which also brought over the
mic-stall fixes 61e3e60 and ae0ad14 that the robot did not yet have.

**Data repairs (data/ is gitignored).** Backups were made first, in
data/backups/sessions-20261210-pre-game/ (all sessions and familiar.db). The repairs:
- The corrupted campaign-memory.md and .prev.md were deleted.
- The made-up summary of 20261125-094027 was replaced with the empty summary, and its chunks
  were removed from the store.
- A learning run with no robot and no session (`--skip-robot`) summarised the two 2026-11-26
  sessions and rebuilt the memory. Thirty agents checked every claim in the 2.85-hour game
  summary against its transcript. They found real-life table talk (a coworker, food, the robot
  itself), player characters listed as NPCs, and "a casino" for the yacht. 20261126-191123's
  summary was rewritten from the verified facts only, with no player names. The 30-minute
  warm-up session 20261126-185453 was set to the empty summary, because it held only chatter
  before the game.
- Both summaries were re-indexed, and the brain rebuilt the campaign memory from them.
  Asked "who threw the party on the yacht?", Rocky answered "Lydia Trenavane".

**Rehearsal on the native path.** Starting reachy_familiar on the robot woke the stack through
the wake daemon. The stack reported "Skipping robot connection (--native-robot: reachy_familiar
manages link)" and auto-started a session. The robot showed connected via reachy_familiar with
a live mic level. Text turns took 0.85 to 1.76 s to first text. Afterwards the rehearsal session
was ended and purged (no files or chunks left), the app was stopped, and the stack went back to
sleep (0 MiB).

**Known gaps for tonight.** The prompt still evaluates about 1,800 tokens a turn (Task 6's
800 was not reached). Summaries of sessions that are mostly table chatter are thin and need a
read before they are trusted. The native app has a 3.5 s emotion cooldown. The phone Companion
UI needs the Hyper-V firewall rule for port 8090 (an admin step, left to TJ).

**Verification.** Full suite on Windows at the merged head: 1060 passed, 15 skipped, 3
deselected (P43: 1020 passed, 14 skipped). data/logs was unchanged by the run.
