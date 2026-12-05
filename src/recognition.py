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

(Checkpoint 4 adds identify(): best match in the gallery + threshold.)
"""
from __future__ import annotations

import numpy as np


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
