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
            c.idle_shift_s, c.home) == (8.0, 6.0, 2.0, 4.0, 3.0, 20.0, "front")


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
    clock, gd = make()
    t0 = clock.t
    assert gd.on_line(addressed=True, awake=True) == [TRACK_ON]
    clock.t = t0 + 5
    assert gd.on_line(addressed=True, awake=True) == []  # window now open to t0 + 13
    clock.t = t0 + 6.5  # 6.5 s of unbroken tracking, max_lock_s is 6
    assert gd.on_line(addressed=False, awake=True) == [TRACK_OFF, ("look", "down")]
    assert gd.tracking is False
    clock.t = t0 + 7.5  # still inside look_away_s
    assert gd.on_line(addressed=False, awake=True, bearing="left") == []
    clock.t = t0 + 8.5  # look-away over, window still open
    assert gd.on_line(addressed=False, awake=True) == [TRACK_ON]
    assert gd.tracking is True


def test_addressed_during_look_away_resumes_tracking_at_once():
    clock, gd = make()
    t0 = clock.t
    gd.on_line(addressed=True, awake=True)
    clock.t = t0 + 6
    assert gd.on_line(addressed=False, awake=True) == [TRACK_OFF, ("look", "down")]
    clock.t = t0 + 6.5
    assert gd.on_line(addressed=True, awake=True) == [TRACK_ON]


def test_glance_follows_bearing():
    clock, gd = make()
    assert gd.on_line(addressed=False, awake=True, bearing="left") == [("look", "left")]
    clock.t += 5
    assert gd.on_line(addressed=False, awake=True, bearing="left") == []  # already there
    clock.t += 5
    assert gd.on_line(addressed=False, awake=True, bearing="right") == [("look", "right")]
    assert gd.tracking is False


def test_glance_gives_way_to_idle_after_speaker_glance_s():
    """A glance is brief: once no voice is placed, the look-around resumes after
    speaker_glance_s rather than the full idle_shift_s."""
    clock, gd = make()
    t0 = clock.t
    gd.on_line(addressed=False, awake=True, bearing="left")
    clock.t = t0 + 3
    assert gd.on_line(addressed=False, awake=True) == []
    clock.t = t0 + 4.5
    out = looks(gd.on_line(addressed=False, awake=True))
    assert len(out) == 1 and out[0] in ("front", "right")
    clock.t = t0 + 10  # an idle shift holds for idle_shift_s
    assert gd.on_line(addressed=False, awake=True) == []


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


def test_idle_shift_varies_direction():
    clock, gd = make(seed=3)
    t0 = clock.t
    seen = []  # (time, direction)
    for i in range(6 * 3600):  # six hours of one line a second, nobody speaking
        clock.t = t0 + i
        for d in looks(gd.on_line(addressed=False, awake=True)):
            seen.append((clock.t, d))
    dirs = [d for _, d in seen]
    assert set(dirs) == set(SIDES)  # up and down are for look-aways only
    assert all(a != b for a, b in zip(dirs, dirs[1:]))  # never the same twice running
    assert all(b - a >= 20.0 for (a, _), (b, _) in zip(seen, seen[1:]))
    assert len(seen) >= 6 * 3600 / 21  # about one shift every idle_shift_s
    n = Counter(dirs)
    # home twice as likely: with no repeats that settles at about 40% front, 30% a side.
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
    assert gd.on_reply_start() == []
    assert gd.tracking is False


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


def test_reply_start_holds_eye_contact():
    clock, gd = make()
    t0 = clock.t
    gd.on_line(addressed=True, awake=True)
    clock.t = t0 + 6
    gd.on_line(addressed=False, awake=True)  # look-away
    clock.t = t0 + 6.5
    assert gd.on_reply_start() == [TRACK_ON]
    assert gd.tracking is True
    clock.t = t0 + 7
    assert gd.on_reply_start() == []  # already tracking, no repeat
    clock.t = t0 + 12  # past the first window; the reply extended it
    assert gd.on_line(addressed=False, awake=True) == []
    assert gd.tracking is True


def test_reply_start_when_idle_turns_tracking_on():
    clock, gd = make()
    assert gd.on_reply_start() == [TRACK_ON]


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
