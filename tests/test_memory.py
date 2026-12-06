"""Checkpoint 0 tests for src/memory.py."""
import json

from src.memory import load_people, record_person, save_people

T1 = "2026-09-22T13:15:00"
T2 = "2026-09-22T14:30:00"


def test_first_sighting_creates_record():
    people = {}
    rec = record_person(people, "Alice", T1)
    assert rec == {"times_seen": 1, "first_seen": T1, "last_seen": T1}


def test_repeat_sighting_updates_last_seen_not_first_seen():
    people = {}
    record_person(people, "Alice", T1)
    record_person(people, "Alice", T2)
    assert people["Alice"] == {"times_seen": 2, "first_seen": T1, "last_seen": T2}


def test_people_are_independent():
    people = {}
    record_person(people, "Alice", T1)
    record_person(people, "Bob", T2)
    assert people["Alice"]["times_seen"] == 1
    assert people["Bob"]["first_seen"] == T2


def test_load_missing_file_returns_empty(tmp_path):
    assert load_people(tmp_path / "nope.json") == {}


def test_state_survives_restart(tmp_path):
    path = tmp_path / "state.json"

    # "First run"
    people = load_people(path)
    record_person(people, "Alice", T1)
    save_people(people, path)

    # "Restart": fresh load from disk, no shared in-memory objects
    del people
    people = load_people(path)
    record_person(people, "Alice", T2)
    save_people(people, path)

    reloaded = load_people(path)
    assert reloaded["Alice"] == {"times_seen": 2, "first_seen": T1, "last_seen": T2}


def test_save_is_valid_json_and_leaves_no_temp_files(tmp_path):
    path = tmp_path / "state.json"
    save_people({"Bob": {"times_seen": 1, "first_seen": T1, "last_seen": T1}}, path)
    assert json.loads(path.read_text())["Bob"]["times_seen"] == 1
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


# ---------------------------------------------------------------------------
# Checkpoint 5: EncounterMemory (debouncing). Time is simulated: `at(s)` is
# s seconds after a fixed start, so "leave for 15 s" takes no real time.
# ---------------------------------------------------------------------------
from datetime import datetime, timedelta, timezone

import pytest

from src.memory import EncounterMemory, format_ago

T0 = datetime(2026, 9, 22, 15, 20, 0, tzinfo=timezone(timedelta(hours=-4)))
FPS = 30


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def play(mem, start, end, ids=("p1",), fps=FPS):
    """Feed frames from `start` to `end` seconds in which `ids` are recognized."""
    events = []
    n = round((end - start) * fps)
    for i in range(n):
        events += mem.update(ids, at(start + i / fps))
    return events


def count(mem, pid="p1"):
    rec = mem.record(pid)
    return rec["encounter_count"] if rec else 0


def test_staying_in_view_is_one_encounter():
    mem = EncounterMemory()
    play(mem, 0, 60)                            # 1800 frames
    assert count(mem) == 1
    assert mem.record("p1")["active"]


def test_brief_loss_is_still_one_encounter():
    mem = EncounterMemory()
    play(mem, 0, 10)
    play(mem, 10, 14, ids=())                   # turned away / blocked for 4 s
    play(mem, 14, 20)
    assert count(mem) == 1


def test_leaving_longer_than_gap_is_a_new_encounter():
    mem = EncounterMemory()
    play(mem, 0, 10)
    events = play(mem, 10, 25, ids=())          # gone 15 s
    assert [e.kind for e in events] == ["ended"]
    assert not mem.record("p1")["active"]
    play(mem, 25, 30)
    assert count(mem) == 2


def test_empty_frames_mark_people_inactive():
    """No faces at all must still end encounters (the loop runs with [] too)."""
    mem = EncounterMemory()
    play(mem, 0, 2)
    mem.update([], at(2 + 10))
    assert not mem.record("p1")["active"]


def test_gap_boundary():
    mem = EncounterMemory(confirm_frames=1)
    mem.update(["p1"], at(0))
    mem.update([], at(9.99))
    assert mem.record("p1")["active"]           # just under the gap: still here
    mem.update([], at(10.0))
    assert not mem.record("p1")["active"]       # exactly the gap: gone


def test_single_frame_misrecognition_does_not_count():
    mem = EncounterMemory()                     # needs 3 frames within 1 s
    mem.update(["p1"], at(0))
    play(mem, 0.04, 5, ids=())
    mem.update(["p1"], at(5))
    assert count(mem) == 0


def test_confirm_frames_must_be_close_together():
    mem = EncounterMemory(confirm_frames=3, confirm_window_s=1.0)
    for t in (0, 0.8, 1.6, 2.4):                # each pair < 1 s apart, but never 3 within 1 s
        mem.update(["p1"], at(t))
    assert count(mem) == 0
    mem.update(["p1"], at(2.5))
    mem.update(["p1"], at(2.6))                 # 2.4, 2.5, 2.6: confirmed
    assert count(mem) == 1


def test_encounter_starts_at_first_confirming_frame():
    mem = EncounterMemory()
    play(mem, 0, 1)
    assert mem.record("p1")["first_seen"] == mem.record("p1")["encounters"][0]["start"]
    assert mem.record("p1")["first_seen"].startswith("2026-09-22T15:20:00.000")


def test_back_after_short_gap_continues_same_encounter():
    mem = EncounterMemory()
    play(mem, 0, 2)
    mem.update([], at(5))
    play(mem, 5.5, 6)                           # back after a 3.5 s gap
    assert count(mem) == 1
    assert mem.record("p1")["last_detection"].startswith("2026-09-22T15:20:05.9")


def test_stray_frame_while_away_does_not_keep_encounter_alive():
    """Leave at 20 s, one misrecognized frame at 27 s, return at 35 s.
    The stray frame must not refresh last_detection, or the two visits merge."""
    mem = EncounterMemory()
    play(mem, 0, 20)
    mem.update(["p1"], at(27))                  # stranger matched as p1, one frame
    assert mem.record("p1")["last_detection"].startswith("2026-09-22T15:20:19.9")
    play(mem, 27.04, 35, ids=())
    play(mem, 35, 40)
    assert count(mem) == 2


def test_two_people_tracked_independently():
    mem = EncounterMemory()
    play(mem, 0, 5, ids=("p1", "p2"))
    play(mem, 5, 20, ids=("p1",))               # p2 leaves, p1 stays
    play(mem, 20, 25, ids=("p1", "p2"))         # p2 returns
    assert count(mem, "p1") == 1
    assert count(mem, "p2") == 2


def test_same_id_twice_in_one_frame_counts_once():
    mem = EncounterMemory(confirm_frames=3)
    mem.update(["p1", "p1", "p1"], at(0))       # e.g. you and your photo, both matched
    assert count(mem) == 0


def test_last_seen_is_end_of_previous_encounter():
    mem = EncounterMemory()
    play(mem, 0, 5)
    assert mem.record("p1")["last_seen"] is None            # first encounter
    assert mem.summary("p1", at(5))[1] == "first encounter"
    play(mem, 5, 120, ids=())                               # gone ~2 min
    play(mem, 120, 125)                                     # back
    rec = mem.record("p1")
    assert rec["last_seen"].startswith("2026-09-22T15:20:04.9")   # last frame of encounter 1
    assert mem.summary("p1", at(125)) == ["encounters: 2", "last seen 2 min ago"]


def test_history_is_capped_but_count_is_not():
    mem = EncounterMemory(history_max=3, confirm_frames=1)
    for k in range(5):
        mem.update(["p1"], at(k * 100))
        mem.update([], at(k * 100 + 50))
    rec = mem.record("p1")
    assert rec["encounter_count"] == 5
    assert len(rec["encounters"]) == 3
    assert rec["encounters"][0]["start"] == at(200).isoformat(timespec="milliseconds")


def test_memory_survives_restart(tmp_path):
    path = tmp_path / "memory.json"
    mem = EncounterMemory(path)
    play(mem, 0, 5)
    mem.update([], at(20))                      # encounter 1 ends
    mem.save()

    mem = EncounterMemory(path)                 # "restart"
    play(mem, 100, 105)
    assert count(mem) == 2
    assert mem.record("p1")["last_seen"].startswith("2026-09-22T15:20:04.9")


def test_restart_while_still_in_view_continues_encounter(tmp_path):
    path = tmp_path / "memory.json"
    mem = EncounterMemory(path)
    play(mem, 0, 5)
    mem.save()
    mem = EncounterMemory(path)                 # app restarted 3 s later
    play(mem, 8, 10)
    assert count(mem) == 1


def test_restart_after_long_time_closes_stale_encounter(tmp_path):
    path = tmp_path / "memory.json"
    mem = EncounterMemory(path)
    play(mem, 0, 5)
    mem.save()                                  # app quit while "active"
    mem = EncounterMemory(path)
    events = mem.update([], at(3600))
    assert [e.kind for e in events] == ["ended"]
    assert mem.record("p1")["last_seen"].startswith("2026-09-22T15:20:04.9")


def test_saves_on_changes_and_periodically_not_every_frame(tmp_path):
    mem = EncounterMemory(tmp_path / "memory.json", save_interval_s=5)
    saves = 0
    for i in range(10 * FPS):                   # 10 s in view at 30 FPS
        mem.update(["p1"], at(i / FPS))
        saves += mem.maybe_save(at(i / FPS))
    assert 2 <= saves <= 4                      # encounter start + every ~5 s, not 300
    assert (tmp_path / "memory.json").exists()


def test_forget_removes_history(tmp_path):
    mem = EncounterMemory(tmp_path / "memory.json")
    play(mem, 0, 2)
    assert mem.forget("p1")
    assert mem.record("p1") is None
    assert not mem.forget("p1")
    mem.save()
    assert EncounterMemory(tmp_path / "memory.json").record("p1") is None


@pytest.mark.parametrize("seconds, text", [
    (0, "0 s ago"), (59, "59 s ago"), (60, "1 min ago"), (3599, "59 min ago"),
    (3600, "1 h ago"), (86400, "1 day ago"), (3 * 86400, "3 days ago"), (-5, "0 s ago"),
])
def test_format_ago(seconds, text):
    assert format_ago(seconds) == text
