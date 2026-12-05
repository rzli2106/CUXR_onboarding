"""Face embeddings with OpenCV's SFace model.

Turns a detected face into a 128-number vector (an "embedding") so that faces
can be compared with plain arithmetic. Photos of the same person should give
vectors pointing in similar directions; different people, different directions.

Two steps per face:
  1. align:  use the 5 detector landmarks (eyes, nose, mouth corners) to
             rotate, scale and crop the face to a standard 112x112 pose,
             so the eyes always land on the same pixels. The model was trained
             on faces aligned this way; unaligned crops give worse vectors.
  2. embed:  run SFace on the aligned crop -> 128 float32 values.

We L2-normalize each embedding (scale it to length 1). The direction is
unchanged, so cosine similarity is unchanged, but afterwards cosine similarity
is just a dot product, which makes comparing against a whole gallery one
matrix multiply.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src import config
from src.detector import Face

ALIGNED_SIZE = 112  # SFace input: 112x112 BGR


def l2_normalize(v: np.ndarray) -> np.ndarray:
    """Scale a vector to length 1 (direction unchanged)."""
    v = np.asarray(v, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError("cannot normalize a zero or non-finite vector")
    return v / norm


class Embedder:
    """Wraps cv2.FaceRecognizerSF: aligned face crop -> unit-length 128-d vector."""

    def __init__(self, model_path: str | Path = config.RECOGNIZER_MODEL):
        model_path = Path(model_path)
        if not model_path.exists() or model_path.stat().st_size < 1_000_000:
            raise FileNotFoundError(
                f"SFace model missing or a Git LFS pointer: {model_path}. "
                "See README > Models."
            )
        self._net = cv2.FaceRecognizerSF.create(str(model_path), "")

    def align(self, frame: np.ndarray, face: Face) -> np.ndarray:
        """Crop `face` out of `frame` and warp it to the standard 112x112 pose.

        `face` must come from FaceDetector run on this same frame (same pixel
        coordinates), because alignment uses its landmarks.
        """
        return self._net.alignCrop(frame, face.raw.reshape(1, -1))

    def embed_aligned(self, aligned: np.ndarray) -> np.ndarray:
        """128-d unit-length embedding of an already aligned 112x112 crop."""
        feature = self._net.feature(aligned)       # shape (1, 128)
        # .copy(): OpenCV may reuse the output buffer on the next call.
        return l2_normalize(feature.flatten().copy())

    def embed(self, frame: np.ndarray, face: Face) -> np.ndarray:
        """Align + embed in one step. Returns a (128,) float32 unit vector."""
        return self.embed_aligned(self.align(frame, face))
