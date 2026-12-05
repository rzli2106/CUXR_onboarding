"""Comparing embeddings: cosine similarity.

cosine_similarity(a, b) = (a . b) / (|a| |b|)

It measures the angle between two vectors and ignores their length:
     1.0  same direction    (very similar faces)
     0.0  perpendicular     (unrelated)
    -1.0  opposite direction
For SFace, different people usually score around 0.0-0.3 and the same person
around 0.4-0.9, but the two ranges overlap. That overlap is why a threshold
always trades false accepts against false rejects.

A similarity score is NOT a probability: 0.6 does not mean "60% sure".
It is only meaningful relative to a threshold measured on real data.

identify() answers "who is this?" by comparing one face against every
reference embedding in the gallery.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from src import config

if TYPE_CHECKING:
    from src.gallery import Gallery


def cosine_similarity(a, b) -> float:
    """Cosine similarity of two 1-D vectors, in [-1, 1]."""
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    if a.shape != b.shape:
        raise ValueError(f"vector sizes differ: {a.shape} vs {b.shape}")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    # Clip tiny floating-point overshoot (e.g. 1.0000001) back into [-1, 1].
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def cosine_similarity_matrix(A, B) -> np.ndarray:
    """All pairwise cosine similarities: rows of A (n, d) vs rows of B (m, d).

    Returns an (n, m) array where [i, j] == cosine_similarity(A[i], B[j]).
    Normalizing every row first turns the whole comparison into one matrix
    multiply, which is much faster than a Python double loop.
    """
    A = np.atleast_2d(np.asarray(A, dtype=np.float32))
    B = np.atleast_2d(np.asarray(B, dtype=np.float32))
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"vector sizes differ: {A.shape[1]} vs {B.shape[1]}")
    na = np.linalg.norm(A, axis=1, keepdims=True)
    nb = np.linalg.norm(B, axis=1, keepdims=True)
    if (na == 0).any() or (nb == 0).any():
        raise ValueError("cosine similarity is undefined for a zero vector")
    return np.clip((A / na) @ (B / nb).T, -1.0, 1.0)


@dataclass(frozen=True)
class Match:
    """Result of identify().

    person_id      the decision: the matched ID, or None for "Unknown"
    best_id        nearest person in the gallery, even when below threshold
                   (logged so thresholds can be re-swept offline)
    best_score     similarity to best_id's closest reference image
    second_score   best similarity to any OTHER person, or None if the gallery
                   has only one person. A small gap between best and second
                   means the decision was close to ambiguous.
    """
    person_id: str | None
    best_id: str | None
    best_score: float
    second_score: float | None

    @property
    def known(self) -> bool:
        return self.person_id is not None


def decide(scores: np.ndarray, person_ids: np.ndarray,
           threshold: float = config.RECOGNITION_THRESHOLD) -> Match:
    """Turn per-reference scores into a decision.

    scores[i] is the query's similarity to reference embedding i, which belongs
    to person_ids[i]. Each person is scored by their BEST reference image, so a
    slightly turned face only needs to resemble one of that person's photos.
    """
    if len(scores) == 0:
        return Match(None, None, -1.0, None)
    ids, owner = np.unique(person_ids, return_inverse=True)
    per_person = np.full(len(ids), -np.inf)
    np.maximum.at(per_person, owner, scores)     # max score per person
    order = np.argsort(per_person)[::-1]
    best_id, best = str(ids[order[0]]), float(per_person[order[0]])
    second = float(per_person[order[1]]) if len(ids) > 1 else None
    # Never force a face onto the nearest person: below threshold is Unknown.
    return Match(best_id if best >= threshold else None, best_id, best, second)


def identify(query, gallery: "Gallery",
             threshold: float = config.RECOGNITION_THRESHOLD) -> Match:
    """Who is this embedding? Compares it against every enrolled reference."""
    if len(gallery.embeddings) == 0:
        return Match(None, None, -1.0, None)
    scores = cosine_similarity_matrix(query, gallery.embeddings)[0]
    return decide(scores, gallery.person_ids, threshold)
