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


def show(frame: np.ndarray, window: str = WINDOW_NAME) -> int:
    """Display the frame and return the pressed key (or -1 / 255 if none)."""
    cv2.imshow(window, frame)
    return cv2.waitKey(1) & 0xFF


def close() -> None:
    cv2.destroyAllWindows()
