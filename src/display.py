"""Laptop display: draws overlays onto frames and shows them in a window.

On the glasses this module is replaced by the AR overlay; nothing else in the
pipeline calls cv2.imshow.
"""
from __future__ import annotations

import cv2
import numpy as np

WINDOW_NAME = "Camera"
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_text(frame: np.ndarray, text: str, org: tuple[int, int],
              color: tuple[int, int, int] = (0, 255, 0), scale: float = 0.6) -> None:
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(frame, text, org, _FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, _FONT, scale, color, 1, cv2.LINE_AA)


def draw_fps(frame: np.ndarray, fps: float) -> None:
    draw_text(frame, f"FPS: {fps:.1f}", (10, 25))


def draw_status(frame: np.ndarray, lines: list[str]) -> None:
    """Stack status lines in the top-left corner."""
    for i, line in enumerate(lines):
        draw_text(frame, line, (10, 25 + 22 * i))


# One color per YuNet landmark: right eye, left eye, nose, right/left mouth.
_LANDMARK_COLORS = [(255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 0, 255), (0, 255, 255)]


def draw_faces(frame: np.ndarray, faces) -> None:
    """Draw each face's box, 5 landmarks and detector confidence.

    `faces` is a list of detector.Face; an empty list draws nothing.
    """
    for face in faces:
        x, y, w, h = face.bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        for (lx, ly), color in zip(face.landmarks, _LANDMARK_COLORS):
            cv2.circle(frame, (int(lx), int(ly)), 3, color, -1)
        draw_text(frame, f"det {face.score:.2f}", (x, max(15, y - 8)), scale=0.5)


def show(frame: np.ndarray, window: str = WINDOW_NAME) -> int:
    """Display the frame and return the pressed key (or -1 / 255 if none)."""
    cv2.imshow(window, frame)
    return cv2.waitKey(1) & 0xFF


def close() -> None:
    cv2.destroyAllWindows()
