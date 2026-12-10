from familiar_brain.timing import TurnTimer


def test_turn_timer_records_named_marks_in_ms():
    t = TurnTimer()
    t.mark("gate")
    t.mark("retrieval")
    rec = t.finish(decision="ADDRESSED", spoke=True)
    assert set(rec) >= {"gate_ms", "retrieval_ms", "total_ms", "decision", "spoke"}
    assert rec["total_ms"] >= rec["gate_ms"] >= 0


def test_first_token_recorded_once(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("familiar_brain.timing.time.perf_counter", lambda: now[0])
    t = TurnTimer()
    now[0] = 100.2
    t.mark("retrieval")
    now[0] = 100.5
    t.mark_once("first_token")
    now[0] = 100.9
    t.mark_once("first_token")  # later deltas must not move it
    now[0] = 101.0
    t.mark("generation")
    rec = t.finish(decision="ADDRESSED", spoke=True)
    # Measured from the start of the turn, so it reads as "brain request -> first token".
    assert rec["first_token_ms"] == 500.0
    # mark_once does not reset the running mark: generation still covers retrieval -> end.
    assert rec["generation_ms"] == 800.0
    assert rec["total_ms"] == 1000.0
