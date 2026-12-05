"""Face detection with OpenCV's YuNet model.

Answers "is there a face, and where?" Each detection is returned as a `Face`:
a bounding box, 5 facial landmarks, and a confidence score. Recognition
(Checkpoint 3) uses the landmarks to align the face before embedding it.

YuNet output format, one row of 15 float32 values per face:
    [0:4]   x, y, w, h            bounding box (top-left corner + size)
    [4:14]  5 landmarks as (x, y): right eye, left eye, nose tip,
            right mouth corner, left mouth corner (subject's right/left)
    [14]    detection confidence score
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src import config


@dataclass(frozen=True)
class Face:
    bbox: tuple[int, int, int, int]   # x, y, w, h in pixels
    landmarks: np.ndarray             # (5, 2) float32
    score: float                      # detector confidence, 0..1
    raw: np.ndarray                   # original 15-value row; alignCrop needs it

    @classmethod
    def from_row(cls, row: np.ndarray) -> "Face":
        x, y, w, h = (int(round(v)) for v in row[:4])
        return cls(
            bbox=(x, y, w, h),
            landmarks=row[4:14].reshape(5, 2).astype(np.float32),
            score=float(row[14]),
            raw=row.astype(np.float32),
        )


class FaceDetector:
    """Wraps cv2.FaceDetectorYN.

    detect() always returns a list (empty when no face is found), so callers
    never have to special-case YuNet's `None` result.
    """

    def __init__(self,
                 model_path: str | Path = config.DETECTOR_MODEL,
                 score_threshold: float = config.DETECTOR_SCORE_THRESHOLD,
                 nms_threshold: float = config.DETECTOR_NMS_THRESHOLD,
                 top_k: int = config.DETECTOR_TOP_K,
                 max_input_width: int | None = config.DETECTOR_MAX_INPUT_WIDTH):
        model_path = Path(model_path)
        if not model_path.exists() or model_path.stat().st_size < 10_000:
            raise FileNotFoundError(
                f"YuNet model missing or a Git LFS pointer: {model_path}. "
                "See README > Models."
            )
        # The input size given here is a placeholder; detect() sets the real
        # size to match each frame.
        self._net = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320),
            score_threshold, nms_threshold, top_k,
        )
        self._input_size: tuple[int, int] | None = None
        self.max_input_width = max_input_width

    def detect(self, frame: np.ndarray) -> list[Face]:
        """Return all faces in a BGR uint8 frame, highest score first.

        Coordinates are always in the original frame's pixels, even when the
        frame was shrunk for detection.
        """
        if frame is None or frame.size == 0:
            return []

        # Shrink large frames before detecting. YuNet is trained on faces up
        # to roughly 250-300 px, so a face close to a 720p/1080p camera is
        # "too big" and gets missed. Shrinking also makes detection faster.
        # Cost: faces far away get smaller too, and below ~30 px are missed.
        scale = 1.0
        if self.max_input_width and frame.shape[1] > self.max_input_width:
            scale = self.max_input_width / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)

        h, w = frame.shape[:2]
        # YuNet must be told the frame size. Only call setInputSize when it
        # changes, since webcam frames are almost always the same size.
        if self._input_size != (w, h):
            self._net.setInputSize((w, h))
            self._input_size = (w, h)

        _, rows = self._net.detect(frame)
        if rows is None:
            return []
        rows = rows.copy()
        rows[:, :14] /= scale  # box + landmarks back to original-frame pixels
        faces = [Face.from_row(r) for r in rows]
        faces.sort(key=lambda f: f.score, reverse=True)
        return faces
