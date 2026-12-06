
"""Persistent memory of who has been seen.

Checkpoint 0: record_person / load_people / save_people, a simple
name -> {times_seen, first_seen, last_seen} store (experiments/checkpoint0_state.py).

Checkpoint 5: EncounterMemory, which counts ENCOUNTERS, not frames. At 30 FPS a
person standing in front of the camera for 10 seconds is recognized ~300
times; that is one encounter. See EncounterMemory for the rules.
"""
from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src import config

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


# ---------------------------------------------------------------------------
# Checkpoint 5: encounter memory with debouncing
# ---------------------------------------------------------------------------

def now_local() -> datetime:
    """Current time with the local UTC offset attached. Offset-aware times
    compare correctly across daylight-saving changes and restarts."""
    return datetime.now().astimezone()


def to_iso(t: datetime) -> str:
    return t.isoformat(timespec="milliseconds")


def from_iso(s: str) -> datetime:
    return datetime.fromisoformat(s)


def format_ago(seconds: float) -> str:
    """Human-friendly elapsed time: '12 s ago', '2 min ago', '3 h ago', '4 days ago'."""
    s = max(0, int(seconds))
    if s < 60:
        return f"{s} s ago"
    if s < 3600:
        return f"{s // 60} min ago"
    if s < 86400:
        return f"{s // 3600} h ago"
    d = s // 86400
    return f"{d} day{'s' if d != 1 else ''} ago"


@dataclass(frozen=True)
class EncounterEvent:
    kind: str              # "started" or "ended"
    person_id: str
    encounter_number: int  # the person's encounter_count for this encounter


class EncounterMemory:
    """Per-person encounter records, debounced over time.

    Call update(seen_ids, now) once per frame with the IDs recognized in that
    frame -- including an empty set when nobody is in view, because that is
    when people get marked as gone.

    Rules:
      0. A sighting only counts once it is CONFIRMED: the person was
         recognized in ENCOUNTER_CONFIRM_FRAMES frames within
         ENCOUNTER_CONFIRM_WINDOW_S. A single stray misrecognition can then
         neither start an encounter nor keep an old one alive.
      1. While a person keeps being recognized, only last_detection changes.
         Short gaps (< ABSENCE_GAP_SECONDS) don't matter: turning away, being
         briefly blocked, or the wearer looking away is still one encounter.
      2. Not recognized for ABSENCE_GAP_SECONDS -> inactive; the encounter ends
         at their last detection.
      3. An inactive (or never seen) person's next confirmed sighting starts a
         NEW encounter.

    Record fields (data/memory.json, keyed by person ID):
      first_seen       start of the first encounter
      last_seen        end of the most recent FINISHED encounter (None during
                       the first one). While you're talking to someone this
                       answers "when did I last see them before now?"
      encounter_count  number of encounters ever
      active           currently in an encounter
      last_detection   most recent frame the person was recognized
      encounters       [{start, end}] of the most recent ENCOUNTER_HISTORY_MAX

    Time is always passed in, so tests can simulate minutes instantly.
    """

    def __init__(self, path: str | Path | None = None,
                 gap_s: float = config.ABSENCE_GAP_SECONDS,
                 confirm_frames: int = config.ENCOUNTER_CONFIRM_FRAMES,
                 confirm_window_s: float = config.ENCOUNTER_CONFIRM_WINDOW_S,
                 history_max: int = config.ENCOUNTER_HISTORY_MAX,
                 save_interval_s: float = config.MEMORY_SAVE_INTERVAL_S):
        if confirm_frames < 1:
            raise ValueError("confirm_frames must be >= 1")
        self.path = Path(path) if path else None
        self.gap_s = gap_s
        self.confirm_frames = confirm_frames
        self.confirm_window_s = confirm_window_s
        self.history_max = history_max
        self.save_interval_s = save_interval_s
        # Reuses Checkpoint 0's JSON loader (empty dict if no file yet).
        self.records: dict[str, dict] = load_people(self.path) if self.path else {}
        # Each person's sightings within the confirm window (not saved).
        self._recent: dict[str, list[datetime]] = {}
        self._changed = False        # encounter started/ended/forgotten: save now
        self._dirty = False          # only last_detection moved: save periodically
        self._last_save: datetime | None = None

    # --- per-frame update -------------------------------------------------

    def update(self, seen_ids: Iterable[str], now: datetime) -> list[EncounterEvent]:
        """Feed one frame's recognized IDs. Returns encounters started/ended."""
        events = []

        # 1. End the encounters of people gone for at least the gap.
        for pid, rec in self.records.items():
            if rec["active"] and self._since(rec["last_detection"], now) >= self.gap_s:
                end = rec["last_detection"]
                rec["active"] = False
                rec["last_seen"] = end
                rec["encounters"][-1]["end"] = end
                self._changed = True
                events.append(EncounterEvent("ended", pid, rec["encounter_count"]))

        # 2. Forget sightings older than the confirm window.
        for pid in list(self._recent):
            recent = [t for t in self._recent[pid]
                      if (now - t).total_seconds() <= self.confirm_window_s]
            if recent:
                self._recent[pid] = recent
            else:
                del self._recent[pid]

        # 3. Process this frame's sightings (a set: two boxes with the same
        #    ID in one frame count once).
        for pid in set(seen_ids):
            recent = self._recent.setdefault(pid, [])
            recent.append(now)
            if len(recent) < self.confirm_frames:
                continue                                  # not confirmed (yet)
            rec = self.records.get(pid)
            if rec and rec["active"]:
                rec["last_detection"] = to_iso(now)      # same encounter continues
                rec["encounters"][-1]["end"] = to_iso(now)
                self._dirty = True
            else:
                # New encounter, starting at the first of the confirming frames.
                events.append(self._start_encounter(pid, recent[0], now))
        return events

    def _start_encounter(self, pid: str, start: datetime, now: datetime) -> EncounterEvent:
        rec = self.records.setdefault(pid, {
            "first_seen": to_iso(start),
            "last_seen": None,
            "encounter_count": 0,
            "active": False,
            "last_detection": None,
            "encounters": [],
        })
        rec["encounter_count"] += 1
        rec["active"] = True
        rec["last_detection"] = to_iso(now)
        # The encounter began at the first confirming sighting, not now.
        rec["encounters"].append({"start": to_iso(start), "end": to_iso(now)})
        del rec["encounters"][:-self.history_max]
        self._changed = True
        return EncounterEvent("started", pid, rec["encounter_count"])

    def _since(self, iso: str, now: datetime) -> float:
        return (now - from_iso(iso)).total_seconds()

    # --- queries ----------------------------------------------------------

    def record(self, person_id: str) -> dict | None:
        return self.records.get(person_id)

    def summary(self, person_id: str, now: datetime) -> list[str]:
        """Display lines for a recognized person, e.g.
        ['encounters: 4', 'last seen 2 min ago']."""
        rec = self.records.get(person_id)
        if rec is None:
            return ["first encounter"]
        lines = [f"encounters: {rec['encounter_count']}"]
        if rec["last_seen"]:
            lines.append(f"last seen {format_ago(self._since(rec['last_seen'], now))}")
        else:
            lines.append("first encounter")
        return lines

    # --- changes and saving -------------------------------------------------

    def forget(self, person_id: str) -> bool:
        """Delete a person's history (used when they are unenrolled)."""
        self._recent.pop(person_id, None)
        if self.records.pop(person_id, None) is None:
            return False
        self._changed = True
        return True

    def maybe_save(self, now: datetime) -> bool:
        """Save if an encounter started/ended, or every save_interval_s while
        someone is in view. Avoids writing the file 30 times a second."""
        if self.path is None:
            return False
        due = self._dirty and (self._last_save is None or
                               (now - self._last_save).total_seconds() >= self.save_interval_s)
        if self._changed or due:
            self.save()
            self._last_save = now
            return True
        return False

    def save(self) -> None:
        if self.path is None:
            raise ValueError("this memory has no file path")
        save_people(self.records, self.path)   # atomic write from Checkpoint 0
        self._changed = self._dirty = False
