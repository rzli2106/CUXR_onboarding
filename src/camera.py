"""Camera adapter: turns a video device or file into a stream of BGR frames.

This is the only module that knows where frames come from. The rest of the
pipeline just consumes numpy arrays, so swapping the laptop webcam for a
recorded video (replaying eval sessions) or the RayNeo camera does not touch
detection/recognition code.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def parse_source(source: str | int | Path) -> int | str:
    """'0' -> 0 (device index); anything else -> file path / URL string."""
    if isinstance(source, int):
        return source
    s = str(source)
    return int(s) if s.isdigit() else s


class Camera:
    """Thin wrapper around cv2.VideoCapture.

        with Camera(0) as cam:
            for frame in cam.frames():
                ...
    """

    def __init__(self, source: str | int | Path = 0,
                 width: int | None = None, height: int | None = None):
        self.source = parse_source(source)
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Could not open video source {self.source!r}. "
                "On macOS, check System Settings > Privacy & Security > Camera "
                "for your terminal/editor."
            )
        if width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self) -> np.ndarray | None:
        """Next frame (H x W x 3, BGR, uint8), or None at end of stream / error."""
        ok, frame = self._cap.read()
        return frame if ok else None

    def frames(self) -> Iterator[np.ndarray]:
        """Yield frames until the stream ends."""
        while (frame := self.read()) is not None:
            yield frame

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *exc) -> None:
        self.release()
