
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

People = dict[str, dict]


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def record_person(people: People, name: str, timestamp: str) -> dict:
    if name not in people:
        people[name] = {
            "times_seen": 0,
            "first_seen": timestamp,
            "last_seen": timestamp,
        }
    record = people[name]
    record["times_seen"] += 1
    record["last_seen"] = timestamp
    return record


def load_people(path: str | Path) -> People:
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return data


def save_people(people: People, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(people, f, indent=2, sort_keys=True)
        os.replace(tmp_name, path)
    except BaseException:
        os.unlink(tmp_name)
        raise
