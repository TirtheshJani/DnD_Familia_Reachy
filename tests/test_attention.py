import json
import random

from familiar_brain.attention import Attention
from familiar_brain.gaze import GazeConfig, GazeDirector
from familiar_brain.state import BrainState

ON, OFF = ("head_tracking", {"enabled": True}), ("head_tracking", {"enabled": False})


def make():
    st = BrainState()
    return st, Attention(state=st)


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def make_gaze(seed: int = 7):
    st, clock = BrainState(), Clock()
    director = GazeDirector(GazeConfig(), clock, random.Random(seed))
    return st, clock, Attention(state=st, director=director)


def _calls(items):
    return [(i["name"], json.loads(i["arguments"])) for i in items]


def test_the_first_turn_switches_tracking_on_whoever_it_was_said_to():
    """state.tracking starts False, so the first line the brain hears, an IGNORE line
    included, turns the tracker on."""
    st, att = make()
    assert _calls(att.items(addressed=False)) == [ON]
    assert st.tracking is True


def test_tracking_stays_on_with_no_repeated_toggle():
    """A repeated head_tracking(true) resets the app's speaking handoff."""
    _, att = make()
    att.items(addressed=False)
    assert [att.items(addressed=i % 2 == 0) for i in range(5)] == [[]] * 5


def test_a_mute_switches_tracking_off_once_and_an_unmute_back_on():
    st, att = make()
    att.items(addressed=False)
    st.muted = True
    assert _calls(att.items(addressed=False)) == [OFF]
    assert att.items(addressed=False) == [] and st.tracking is False
    st.muted = False
    assert _calls(att.items(addressed=False)) == [ON]
    assert att.items(addressed=False) == []


def test_muted_from_the_start_sends_nothing():
    st, att = make()
    st.muted = True
    assert att.items(addressed=False) == [] and st.tracking is False


# --- with the GazeDirector ([gaze] enabled = true) ---

def test_muted_sends_only_tracking_off():
    """Muted or in Deep Night: the tracker goes off once, then no gaze move at all, however
    long the table talks and whoever it talks to."""
    for flag in ("muted", "asleep"):
        st, clock, att = make_gaze()
        assert _calls(att.items(addressed=True)) == [ON]
        setattr(st, flag, True)
        clock.t += 1
        assert _calls(att.items(addressed=True)) == [OFF]
        for i in range(200):
            clock.t += 9
            assert att.items(addressed=i % 3 == 0, bearing=("left", "right")[i % 2]) == [], flag
        assert st.tracking is False


def test_look_is_preceded_by_tracking_off():
    """move_head is invisible while the tracker holds the head, so a look always goes out
    after head_tracking(false) when tracking is on."""
    st, clock, att = make_gaze()
    att.items(addressed=True)
    clock.t += 7  # still engaged, past max_lock_s: the look-away
    assert _calls(att.items(addressed=False)) == [OFF, ("move_head", {"direction": "down"})]
    assert st.tracking is False
    # The robot can be told tracking is on behind the director's back (a revision put the
    # state back): the next look still switches it off first.
    clock.t += 30
    st.tracking = True
    calls = _calls(att.items(addressed=False, bearing="left"))
    assert calls == [OFF, ("move_head", {"direction": "left"})]
    assert st.tracking is False


def test_a_lost_tracking_toggle_is_sent_again():
    """A greeting opens a new app session with tracking off, and a revision puts the state
    back. Either way the robot must end up where the director wants it."""
    st, clock, att = make_gaze()
    assert _calls(att.items(addressed=True)) == [ON]
    st.tracking = False
    clock.t += 1
    assert _calls(att.items(addressed=True)) == [ON]
    assert st.tracking is True


def test_ignored_lines_never_track_and_only_look():
    st, clock, att = make_gaze()
    names = []
    for _ in range(100):
        clock.t += 7
        names += [c[0] for c in _calls(att.items(addressed=False))]
    assert set(names) == {"move_head"} and st.tracking is False


def test_a_back_and_forth_never_looks_away_from_the_speaker():
    """A player and Rocky trading lines every 9 s: each addressed line keeps eye contact,
    so no turn says head_tracking(false) or looks down ahead of Rocky's answer."""
    st, clock, att = make_gaze()
    assert _calls(att.items(addressed=True)) == [ON]
    for _ in range(6):
        clock.t += 9
        assert att.items(addressed=True) == []
    assert st.tracking is True


def test_an_addressed_line_turns_to_the_speaker_before_tracking():
    st, clock, att = make_gaze()
    assert _calls(att.items(addressed=True, bearing="left", known_face="right")) == [
        ("move_head", {"direction": "right"}), ON]
    assert st.tracking is True


def test_an_unknown_tracking_state_gets_the_toggle_the_director_wants():
    """After a wake the app marks the tracker unknown (None): the next turn says what the
    director wants, off as well as on."""
    st, clock, att = make_gaze()
    st.tracking = None
    clock.t += 1
    assert _calls(att.items(addressed=False))[0] == OFF
    st.tracking = None
    clock.t += 1
    assert _calls(att.items(addressed=True)) == [ON]


def test_a_late_revision_of_an_addressed_line_still_turns_tracking_on():
    """The app rewinds state.tracking and the director before a revision's preface. A
    revision 6.5 s after its first version (past max_lock_s) must still carry the track-on
    the dropped first version carried, and no look down."""
    st, clock, att = make_gaze()
    before, snap = st.tracking, att.director.snapshot()
    assert _calls(att.items(addressed=True)) == [ON]
    clock.t += 6.5
    st.tracking = before
    att.director.restore(snap)
    assert _calls(att.items(addressed=True)) == [ON]
