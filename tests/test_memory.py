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
