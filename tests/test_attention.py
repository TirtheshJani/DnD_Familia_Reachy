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
