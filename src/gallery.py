"""The gallery: who is enrolled, and their reference embeddings.

Two files (both gitignored -- face embeddings are biometric data):

    data/people.json      {"person_001": {"display_name": "Richard Li",
                                          "enrolled_at": "2026-12-05T14:03:11"}}
    data/embeddings.npz   embeddings  (N, 128) float32, one row per reference image
                          person_ids  (N,)  which person each row belongs to
                          next_number       counter for the next new ID

Why a stable ID separate from the name: the name is only for display. It can be
changed or duplicated (two "Alex"es) without breaking anything that refers to
the person -- memory records, logs, and the embeddings all use the ID.

Why one flat array instead of a list per person: comparing a face against the
whole gallery is then a single matrix multiply (see recognition.identify).
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from src import config
from src.embeddings import l2_normalize
from src.memory import now_iso


class Gallery:
    def __init__(self) -> None:
        self.people: dict[str, dict] = {}
        self.embeddings = np.zeros((0, config.EMBEDDING_DIM), np.float32)
        self.person_ids = np.zeros((0,), dtype="<U16")
        self._next_number = 1   # saved, so removed IDs are never handed out again

    # --- queries ---------------------------------------------------------

    def __len__(self) -> int:
        """Number of enrolled people (not embeddings)."""
        return len(self.people)

    def display_name(self, person_id: str | None) -> str:
        if person_id is None:
            return "Unknown"
        return self.people[person_id]["display_name"]

    def find_by_name(self, display_name: str) -> list[str]:
        """IDs of everyone with this display name (case-insensitive)."""
        key = display_name.strip().lower()
        return [pid for pid, rec in self.people.items()
                if rec["display_name"].strip().lower() == key]

    def embeddings_for(self, person_id: str) -> np.ndarray:
        return self.embeddings[self.person_ids == person_id]

    # --- changes ---------------------------------------------------------

    def _next_id(self) -> str:
        # Never reuse an ID, even after a removal: memory records and logs may
        # still mention the old person, and must not suddenly point at someone new.
        used = [int(pid.split("_")[1]) for pid in self.people]
        n = max([self._next_number, *(u + 1 for u in used)])
        self._next_number = n + 1
        return f"person_{n:03d}"

    def add_person(self, display_name: str, embeddings) -> str:
        """Enroll a new person. Returns their new ID."""
        if not display_name.strip():
            raise ValueError("display name is empty")
        rows = _clean(embeddings)
        person_id = self._next_id()
        self.people[person_id] = {"display_name": display_name.strip(),
                                  "enrolled_at": now_iso()}
        self._append(person_id, rows)
        return person_id

    def add_embeddings(self, person_id: str, embeddings) -> None:
        """Add more reference images to an existing person (e.g. new lighting)."""
        self._require(person_id)
        self._append(person_id, _clean(embeddings))

    def replace_embeddings(self, person_id: str, embeddings) -> None:
        """Throw away a person's references and use these instead."""
        self._require(person_id)
        rows = _clean(embeddings)
        keep = self.person_ids != person_id
        self.embeddings, self.person_ids = self.embeddings[keep], self.person_ids[keep]
        self._append(person_id, rows)
        self.people[person_id]["enrolled_at"] = now_iso()

    def remove_person(self, person_id: str) -> None:
        self._require(person_id)
        keep = self.person_ids != person_id
        self.embeddings, self.person_ids = self.embeddings[keep], self.person_ids[keep]
        del self.people[person_id]

    def _require(self, person_id: str) -> None:
        if person_id not in self.people:
            raise KeyError(f"no such person: {person_id}")

    def _append(self, person_id: str, rows: np.ndarray) -> None:
        self.embeddings = np.vstack([self.embeddings, rows])
        self.person_ids = np.concatenate(
            [self.person_ids, np.full(len(rows), person_id, dtype="<U16")])

    # --- files -----------------------------------------------------------

    def save(self, embeddings_path: str | Path = config.GALLERY_EMBEDDINGS_PATH,
             people_path: str | Path = config.GALLERY_PEOPLE_PATH) -> None:
        """Write both files. Each write is atomic: a crash mid-save leaves the
        old file intact instead of a half-written one."""
        def write_npz(f):
            np.savez(f, embeddings=self.embeddings, person_ids=self.person_ids,
                     next_number=np.int64(self._next_number))

        def write_json(f):
            f.write(json.dumps(self.people, indent=2, sort_keys=True).encode("utf-8"))

        _atomic_write(Path(embeddings_path), write_npz)
        _atomic_write(Path(people_path), write_json)

    @classmethod
    def load(cls, embeddings_path: str | Path = config.GALLERY_EMBEDDINGS_PATH,
             people_path: str | Path = config.GALLERY_PEOPLE_PATH) -> "Gallery":
        """Load the gallery; an empty one if nothing has been enrolled yet."""
        embeddings_path, people_path = Path(embeddings_path), Path(people_path)
        g = cls()
        if not people_path.exists() and not embeddings_path.exists():
            return g
        if not (people_path.exists() and embeddings_path.exists()):
            raise FileNotFoundError(
                f"gallery is half missing: need both {people_path} and {embeddings_path}")

        g.people = json.loads(people_path.read_text(encoding="utf-8"))
        with np.load(embeddings_path, allow_pickle=False) as data:
            g.embeddings = data["embeddings"].astype(np.float32)
            g.person_ids = data["person_ids"].astype("<U16")
            if "next_number" in data:
                g._next_number = int(data["next_number"])

        # The two files must describe the same people.
        if set(g.person_ids) != set(g.people):
            raise ValueError("people.json and embeddings.npz list different people")
        if g.embeddings.shape[1:] != (config.EMBEDDING_DIM,) or \
                len(g.embeddings) != len(g.person_ids):
            raise ValueError(f"unexpected embeddings shape {g.embeddings.shape}")
        return g


def _clean(embeddings) -> np.ndarray:
    """Validate a batch of embeddings and make every row unit length."""
    rows = np.atleast_2d(np.asarray(embeddings, dtype=np.float32))
    if rows.shape[0] == 0:
        raise ValueError("need at least one embedding")
    if rows.shape[1] != config.EMBEDDING_DIM:
        raise ValueError(f"embeddings must have {config.EMBEDDING_DIM} values, "
                         f"got {rows.shape[1]}")
    return np.stack([l2_normalize(r) for r in rows])


def _atomic_write(path: Path, write) -> None:
    """Write to a temp file in the same folder, then swap it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
