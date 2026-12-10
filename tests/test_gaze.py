"""GazeDirector: where Rocky looks, as a pure state machine on an injected clock."""
import random
from collections import Counter

from familiar_brain.gaze import GazeConfig, GazeDirector

TRACK_ON, TRACK_OFF = ("track", True), ("track", False)
SIDES = ("left", "front", "right")


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def make(seed: int = 7, **cfg):
    clock = Clock()
    return clock, GazeDirector(GazeConfig(**cfg), clock, random.Random(seed))


def looks(cmds):
    return [c[1] for c in cmds if c[0] == "look"]


def test_gaze_config_defaults():
    c = GazeConfig()
    assert (c.engage_s, c.max_lock_s, c.look_away_s, c.speaker_glance_s, c.min_hold_s,
            c.idle_shift_s, c.home, c.look_hold_s) == (8.0, 6.0, 2.0, 4.0, 3.0, 20.0, "front", 3.0)


def test_look_hold_s_loads_from_config(tmp_path):
    """A [gaze] section written before look_hold_s keeps the default; the shipped
    config/brain.toml sets it."""
    from pathlib import Path

    from familiar_brain.config import load_config
    from tests.test_config import MINIMAL

    p = tmp_path / "brain.toml"
    p.write_text(MINIMAL + "\n[gaze]\nenabled = true\n")
    assert load_config(p).gaze.look_hold_s == 3.0
    p.write_text(MINIMAL + "\n[gaze]\nenabled = true\nlook_hold_s = 4.5\n")
    assert load_config(p).gaze.look_hold_s == 4.5
    shipped = Path(__file__).resolve().parents[1] / "config" / "brain.toml"
    assert load_config(shipped).gaze.look_hold_s == 3.0


def test_addressed_turns_tracking_on():
    clock, gd = make()
    assert gd.tracking is False
    assert gd.on_line(addressed=True, awake=True) == [TRACK_ON]
    assert gd.tracking is True
    clock.t += 1
    # No repeated head_tracking(true): it would reset the app's speaking handoff.
    assert gd.on_line(addressed=True, awake=True) == []
    assert gd.tracking is True


def test_tracking_released_after_engage_window():
    clock, gd = make()
    gd.on_line(addressed=True, awake=True)
    clock.t += 3
    assert gd.on_line(addressed=False, awake=True) == []
    assert gd.tracking is True
    clock.t += 6  # 9 s after being addressed, engage_s is 8
    cmds = gd.on_line(addressed=False, awake=True)
    assert cmds[0] == TRACK_OFF
    assert TRACK_ON not in cmds
    assert gd.tracking is False


def test_max_lock_forces_look_away_then_resumes():
    # An addressed line restarts the lock as well as the window, so with the shipped
    # timings (6 s lock + 2 s look-away = the 8 s window) the window closes as the
    # look-away ends. A longer window shows the resume.
    clock, gd = make(engage_s=12.0)
    t0 = clock.t
    assert gd.on_line(addressed=True, awake=True) == [TRACK_ON]  # window open to t0 + 12
    clock.t = t0 + 6.5  # 6.5 s of unbroken tracking, max_lock_s is 6
    assert gd.on_line(addressed=False, awake=True) == [TRACK_OFF, ("look", "down")]
    assert gd.tracking is False
    clock.t = t0 + 7.5  # still inside look_away_s
    assert gd.on_line(addressed=False, awake=True, bearing="left") == []
    clock.t = t0 + 8.5  # look-away over, window still open
    assert gd.on_line(addressed=False, awake=True) == [TRACK_ON]
    assert gd.tracking is True


def test_addressed_line_while_tracking_restarts_the_lock():
    """A back-and-forth with Rocky: every addressed line keeps eye contact. Only a line
    not said to Rocky, inside the window, can start the max_lock_s look-away."""
    clock, gd = make()
    t0 = clock.t
    assert gd.on_line(addressed=True, awake=True) == [TRACK_ON]
    for dt in (7, 14, 21, 28):  # each past max_lock_s since the one before
        clock.t = t0 + dt
        assert gd.on_line(addressed=True, awake=True, bearing="left") == []
        assert gd.tracking is True
    clock.t = t0 + 28 + 5  # 5 s since the last addressed line restarted the lock
    assert gd.on_line(addressed=False, awake=True) == []
    clock.t = t0 + 28 + 6.5
    assert gd.on_line(addressed=False, awake=True) == [TRACK_OFF, ("look", "down")]


def test_addressed_during_look_away_resumes_tracking_at_once():
    clock, gd = make()
    t0 = clock.t
    gd.on_line(addressed=True, awake=True)
    clock.t = t0 + 6
    assert gd.on_line(addressed=False, awake=True) == [TRACK_OFF, ("look", "down")]
    clock.t = t0 + 6.5
    assert gd.on_line(addressed=True, awake=True) == [TRACK_ON]


def test_glance_follows_bearing():
    clock, gd = make(look_hold_s=5.0)
    t0 = clock.t
    assert gd.on_line(addressed=False, awake=True, bearing="left") == [("look", "left")]
    clock.t = t0 + 4
    assert gd.on_line(addressed=False, awake=True, bearing="left") == []  # still there
    clock.t = t0 + 10
    assert gd.on_line(addressed=False, awake=True, bearing="right") == [("look", "right")]
    assert gd.tracking is False


def test_a_look_is_transient():
    """The conversation app's idle breathing brings the head back to neutral a moment
    after a move_head, so after look_hold_s the head is at home again: the same voice
    gets a fresh glance, and a voice from home gets none."""
    clock, gd = make()
    t0 = clock.t
    assert gd.on_line(addressed=False, awake=True, bearing="left") == [("look", "left")]
    clock.t = t0 + 5  # min_hold_s and look_hold_s (3) passed: the head is home
    assert gd.on_line(addressed=False, awake=True, bearing="left") == [("look", "left")]
    clock.t = t0 + 10
    assert gd.on_line(addressed=False, awake=True, bearing="front") == []


def test_released_tracking_leaves_the_head_at_home():
    """After the tracker lets go, the head is back at home whatever side the face was on,
    so a voice from that side still gets a glance."""
    clock, gd = make()
    t0 = clock.t
    assert gd.on_line(addressed=True, awake=True, bearing="left") == [("look", "left"), TRACK_ON]
    clock.t = t0 + 10  # window closed
    assert gd.on_line(addressed=False, awake=True, bearing="left") == [TRACK_OFF, ("look", "left")]


def test_no_bearing_holds_while_a_voice_was_just_placed():
    """A line with no bearing within speaker_glance_s of the last line that had one holds:
    no idle look away from a voice that was just heard."""
    clock, gd = make()
    t0 = clock.t
    assert gd.on_line(addressed=False, awake=True, bearing="front") == []  # already home
    clock.t = t0 + 30  # long past idle_shift_s since anything moved
    assert gd.on_line(addressed=False, awake=True, bearing="front") == []
    clock.t = t0 + 32  # 2 s after a voice was placed: hold
    assert gd.on_line(addressed=False, awake=True) == []
    clock.t = t0 + 34.5  # 4.5 s after it: the look-around resumes, from home to a side
    out = looks(gd.on_line(addressed=False, awake=True))
    assert len(out) == 1 and out[0] in ("left", "right")


def test_one_speaker_with_an_intermittent_bearing_never_swings_to_the_far_side():
    """One person on the left narrating, the mic array catching them on some lines only:
    the head goes back to them, never across to the empty right."""
    for gap, pattern in ((2.5, (True, False)), (7.0, (True, False)),
                         (2.5, (True, False, False)), (7.0, (True, False, False))):
        for seed in range(5):
            clock, gd = make(seed=seed)
            t0 = clock.t
            seen = []
            for i in range(int(60 / gap) + 1):
                clock.t = t0 + i * gap
                bearing = "left" if pattern[i % len(pattern)] else None
                seen += looks(gd.on_line(addressed=False, awake=True, bearing=bearing))
            assert "left" in seen, (gap, pattern, seed)
            assert "right" not in seen, (gap, pattern, seed, seen)


def test_glance_after_engagement_released():
    """The tracker held a face; once the window closes a voice elsewhere gets a glance."""
    clock, gd = make()
    gd.on_line(addressed=True, awake=True, bearing="front")
    clock.t += 10
    assert gd.on_line(addressed=False, awake=True, bearing="left") == [TRACK_OFF, ("look", "left")]


def test_min_hold_between_glances():
    """Two people talking over each other from opposite sides: no ping-pong."""
    clock, gd = make()
    t0 = clock.t
    moves = []
    for i in range(60):
        clock.t = t0 + i
        for d in looks(gd.on_line(addressed=False, awake=True,
                                  bearing="left" if i % 2 else "right")):
            moves.append(clock.t)
    assert moves, "the head froze"
    assert all(b - a >= 3.0 for a, b in zip(moves, moves[1:]))
    assert len(moves) <= 60 / 3.0 + 1


def _idle_looks(gd, clock, hours: float = 6.0):
    t0 = clock.t
    seen = []  # (time, direction)
    for i in range(int(hours * 3600)):  # one line a second, nobody speaking
        clock.t = t0 + i
        for d in looks(gd.on_line(addressed=False, awake=True)):
            seen.append((clock.t, d))
    return seen


def test_idle_shift_varies_direction():
    """A look holds look_hold_s (3 s) and the idle shift comes every idle_shift_s (20 s),
    so every idle look starts from home: it goes left or right, evenly, never to the
    front the head already faces (that look would be a no-op)."""
    clock, gd = make(seed=3)
    seen = _idle_looks(gd, clock)
    dirs = [d for _, d in seen]
    assert set(dirs) == {"left", "right"}  # up and down are for look-aways only
    assert all(b - a >= 20.0 for (a, _), (b, _) in zip(seen, seen[1:]))
    assert len(seen) >= 6 * 3600 / 21  # about one shift every idle_shift_s
    n = Counter(dirs)
    assert 0.45 < n["left"] / len(dirs) < 0.55


def test_idle_shift_comes_back_to_front_only_from_a_side():
    """With a look that outlasts the idle shift, the head is still on a side at the next
    shift: then home is a real move, twice as likely as the other side."""
    clock, gd = make(seed=3, look_hold_s=30.0)
    dirs = [d for _, d in _idle_looks(gd, clock)]
    assert set(dirs) == set(SIDES)
    assert all(a != b for a, b in zip(dirs, dirs[1:]))  # never the same twice running
    assert all(b in ("left", "right") for a, b in zip(dirs, dirs[1:]) if a == "front")
    n = Counter(dirs)
    # From a side, front at weight 2 against the other side; from front, a side.
    assert n["front"] > n["left"] and n["front"] > n["right"]
    assert 0.35 < n["front"] / len(dirs) < 0.45


def test_no_face_never_tracks_forever():
    """Nobody in frame, or the camera covered: idle and look around, never track."""
    clock, gd = make()
    t0 = clock.t
    rng = random.Random(11)
    n_looks = 0
    for i in range(200):  # 200 lines over an hour, none addressed
        clock.t = t0 + i * 18.0
        cmds = gd.on_line(addressed=False, awake=True,
                          bearing=rng.choice([None, None, "left", "front", "right"]))
        assert TRACK_ON not in cmds
        assert gd.tracking is False
        n_looks += len(looks(cmds))
    assert n_looks >= 50  # looks around, does not freeze


def test_not_awake_emits_single_track_off():
    clock, gd = make()
    gd.on_line(addressed=True, awake=True)
    clock.t += 1
    assert gd.on_line(addressed=False, awake=False) == [TRACK_OFF]
    assert gd.tracking is False
    for _ in range(5):
        clock.t += 30
        assert gd.on_line(addressed=True, awake=False, bearing="left") == []
    gd.on_reply_start()
    assert gd.tracking is False
    clock.t += 1
    assert gd.on_line(addressed=False, awake=False) == []


def test_not_awake_from_the_start_still_sends_track_off_once():
    clock, gd = make()
    assert gd.on_line(addressed=False, awake=False) == [TRACK_OFF]
    clock.t += 1
    assert gd.on_line(addressed=False, awake=False) == []


def test_waking_after_sleep_starts_fresh():
    clock, gd = make()
    gd.on_line(addressed=True, awake=True)
    clock.t += 1
    gd.on_line(addressed=False, awake=False)
    clock.t += 1
    assert gd.on_line(addressed=True, awake=True) == [TRACK_ON]


def test_reply_start_restarts_the_lock_and_the_window():
    """Rocky starts talking: the lock and the engage window start again from there, so a
    line that lands during the reply does not look away from the person it answers. It
    emits nothing: that turn's tool calls have already gone out."""
    clock, gd = make()
    t0 = clock.t
    assert gd.on_line(addressed=True, awake=True) == [TRACK_ON]
    clock.t = t0 + 2
    assert gd.on_reply_start() is None
    assert gd.tracking is True
    clock.t = t0 + 7  # 7 s after the line, 5 s into the reply
    assert gd.on_line(addressed=False, awake=True) == []
    assert gd.tracking is True
    clock.t = t0 + 9.5  # past the first window (t0 + 8); the reply moved it to t0 + 10
    assert gd.on_line(addressed=False, awake=True) == [TRACK_OFF, ("look", "down")]


def test_reply_start_when_idle_changes_nothing_on_the_robot():
    clock, gd = make()
    assert gd.on_reply_start() is None
    assert gd.tracking is False


def test_addressed_line_looks_toward_the_speaker_before_tracking():
    """The tracker locks onto the face nearest where the head points, so an addressed line
    from a placed voice first turns the head that way, even inside min_hold_s."""
    clock, gd = make()
    t0 = clock.t
    assert gd.on_line(addressed=False, awake=True, bearing="left") == [("look", "left")]
    clock.t = t0 + 1
    assert gd.on_line(addressed=True, awake=True, bearing="right") == [("look", "right"), TRACK_ON]
    # Already tracking: a look is invisible under the tracker, so none is sent.
    clock.t = t0 + 2
    assert gd.on_line(addressed=True, awake=True, bearing="left") == []


def test_addressed_line_from_where_the_head_points_only_tracks():
    clock, gd = make()
    t0 = clock.t
    assert gd.on_line(addressed=False, awake=True, bearing="left") == [("look", "left")]
    clock.t = t0 + 1  # the head is still on the left
    assert gd.on_line(addressed=True, awake=True, bearing="left") == [TRACK_ON]
    clock.t = t0 + 30
    gd.on_line(addressed=False, awake=True)  # released
    clock.t = t0 + 60
    assert gd.on_line(addressed=True, awake=True, bearing="front") == [TRACK_ON]


def test_snapshot_and_restore_replay_the_same_turn():
    """A revision rewind puts the director back, so the revision sends the look its
    dropped first version sent."""
    clock, gd = make()
    gd.on_line(addressed=False, awake=True, bearing="left")
    clock.t += 30
    snap = gd.snapshot()
    first = gd.on_line(addressed=False, awake=True)
    assert looks(first)
    clock.t += 1
    gd.restore(snap)
    assert gd.on_line(addressed=False, awake=True) == first
    clock.t += 1
    gd.restore(snap)
    assert gd.on_line(addressed=True, awake=True) == [TRACK_ON]


def test_look_away_does_not_outlast_engagement():
    """A look-away near the end of the window must not leave Rocky staring at the floor
    for idle_shift_s once the window closes (no DOA, so no bearing ever arrives)."""
    clock, gd = make()
    t0 = clock.t
    assert gd.on_line(addressed=True, awake=True) == [TRACK_ON]
    clock.t = t0 + 7  # 7 s of tracking, window open to t0 + 8
    assert gd.on_line(addressed=False, awake=True) == [TRACK_OFF, ("look", "down")]
    clock.t = t0 + 14  # window closed
    out = looks(gd.on_line(addressed=False, awake=True))
    assert len(out) == 1 and out[0] in SIDES
    assert gd.tracking is False


def test_look_away_closing_with_window_still_holds_min_hold():
    clock, gd = make()
    t0 = clock.t
    gd.on_line(addressed=True, awake=True)
    clock.t = t0 + 7.5
    assert gd.on_line(addressed=False, awake=True) == [TRACK_OFF, ("look", "down")]
    clock.t = t0 + 9  # window closed, but only 1.5 s since the look-down
    assert gd.on_line(addressed=False, awake=True) == []
    clock.t = t0 + 10.5  # min_hold_s (3) passed: back up off the floor
    out = looks(gd.on_line(addressed=False, awake=True))
    assert len(out) == 1 and out[0] in SIDES


def test_idle_wait_after_engagement_ignores_earlier_glance():
    """A glance before tracking does not shorten the idle wait after the release."""
    clock, gd = make()
    t0 = clock.t
    assert gd.on_line(addressed=False, awake=True, bearing="left") == [("look", "left")]
    clock.t = t0 + 5
    assert gd.on_line(addressed=True, awake=True) == [TRACK_ON]
    clock.t = t0 + 14  # window closed at t0 + 13; 9 s since tracking began
    assert gd.on_line(addressed=False, awake=True) == [TRACK_OFF]
