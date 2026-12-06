"""Laptop display: draws overlays onto frames and shows them in a window.

On the glasses this module is replaced by the AR overlay; nothing else in the
pipeline calls cv2.imshow.

Text sizes are given for a 640 px wide frame and scaled up with the frame,
so overlays stay readable on a 720p or 1080p webcam.
"""
from __future__ import annotations

import cv2
import numpy as np

WINDOW_NAME = "Camera"
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_BASE_WIDTH = 640


def _ui(frame: np.ndarray) -> float:
    """How much bigger than a 640 px wide frame this one is."""
    return max(frame.shape[1] / _BASE_WIDTH, 0.5)


def draw_text(frame: np.ndarray, text: str, org: tuple[int, int],
              color: tuple[int, int, int] = (0, 255, 0), scale: float = 0.6) -> int:
    """Text with a thin dark outline so it stays readable on any background.

    `org` is the bottom-left corner of the text. Returns the text height in
    pixels, so callers can stack lines without overlap.
    """
    s = scale * _ui(frame)
    thick = max(1, round(1.5 * _ui(frame)))
    cv2.putText(frame, text, org, _FONT, s, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(frame, text, org, _FONT, s, color, thick, cv2.LINE_AA)
    return cv2.getTextSize(text, _FONT, s, thick)[0][1]


def draw_status(frame: np.ndarray, lines: list[str], scale: float = 0.45) -> None:
    """Status lines in the top-left corner, on a semi-transparent dark panel."""
    if not lines:
        return
    ui = _ui(frame)
    s, thick = scale * ui, max(1, round(1.5 * ui))
    sizes = [cv2.getTextSize(line, _FONT, s, thick)[0] for line in lines]
    pad, gap = round(8 * ui), round(8 * ui)
    line_h = max(h for _, h in sizes)
    w = max(w for w, _ in sizes) + 2 * pad
    h = len(lines) * line_h + (len(lines) - 1) * gap + 2 * pad
    x0, y0 = round(6 * ui), round(6 * ui)

    # Darken the panel area (blend 55% black) so text reads on any background.
    roi = frame[y0:y0 + h, x0:x0 + w]
    roi[:] = (roi * 0.45).astype(frame.dtype)

    y = y0 + pad + line_h
    for line in lines:
        cv2.putText(frame, line, (x0 + pad, y), _FONT, s, (255, 255, 255), thick, cv2.LINE_AA)
        y += line_h + gap


# One color per YuNet landmark: right eye, left eye, nose, right/left mouth.
_LANDMARK_COLORS = [(255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 0, 255), (0, 255, 255)]


def draw_faces(frame: np.ndarray, faces) -> None:
    """Draw each face's box, 5 landmarks and detector confidence.

    `faces` is a list of detector.Face; an empty list draws nothing.
    """
    ui = _ui(frame)
    for face in faces:
        x, y, w, h = face.bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), max(2, round(2 * ui)))
        for (lx, ly), color in zip(face.landmarks, _LANDMARK_COLORS):
            cv2.circle(frame, (int(lx), int(ly)), max(3, round(3 * ui)), color, -1)
        draw_text(frame, f"det {face.score:.2f}", (x, max(round(20 * ui), y - round(8 * ui))),
                  scale=0.5)


def draw_identity(frame: np.ndarray, face, name: str, score: float | None,
                  known: bool, details: list[str] = ()) -> None:
    """Box + name label for a recognized (green) or Unknown (orange) face.

    The score is shown as a raw similarity ("match 0.62"), never as a
    percentage: it is not a probability. `details` (e.g. encounter count,
    last seen) are drawn under the box.
    """
    ui = _ui(frame)
    color = (0, 200, 0) if known else (0, 165, 255)
    x, y, w, h = face.bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, max(2, round(2 * ui)))
    gap = round(8 * ui)
    name_h = round(22 * ui)               # ~height of the 0.7-scale name text
    # Score just above the box, name above the score; pushed down if near the top.
    score_y = max(y - gap, name_h + 2 * gap + round(14 * ui))
    name_y = score_y - round(14 * ui) - gap
    draw_text(frame, name, (x, name_y), color=color, scale=0.7)
    if score is not None:
        draw_text(frame, f"match {score:.2f}", (x, score_y), color=color, scale=0.5)
    line_y = y + h + gap
    for line in details:
        line_y += draw_text(frame, line, (x, line_y + round(12 * ui)), color=color, scale=0.5) + gap


def show(frame: np.ndarray, window: str = WINDOW_NAME) -> int:
    """Display the frame and return the pressed key (or -1 / 255 if none)."""
    cv2.imshow(window, frame)
    return cv2.waitKey(1) & 0xFF


def close() -> None:
    cv2.destroyAllWindows()
