"""Enrollment rules, shared by the webcam and photo-folder flows.

Pure logic (no camera, no window), so it can be tested and reused on the glasses:
  - frame_problem():   is this frame good enough to enroll from?
  - WebcamCapture:     when to take the next shot, and which pose to ask for
  - drop_outliers():   after capture, remove images that don't match the rest
"""
from __future__ import annotations

import numpy as np

from src import config
from src.recognition import cosine_similarity_matrix

POSE_PROMPTS = ["Look straight at the camera",
                "Turn your head slightly LEFT",
                "Turn your head slightly RIGHT"]


def frame_problem(faces, min_face_px: int = config.ENROLL_MIN_FACE_PX) -> str | None:
    """Why this frame can't be used for enrollment, or None if it's fine."""
    if not faces:
        return "no face found"
    if len(faces) > 1:
        # We can't know which face is the person being enrolled.
        return "more than one face"
    if faces[0].bbox[2] < min_face_px:
        return "face too small - move closer"
    return None


class WebcamCapture:
    """Decides when to capture during webcam enrollment.

    The captures are split across three poses (straight, slightly left,
    slightly right). Before each pose the user must confirm they're ready
    (SPACE in the laptop app), and capturing starts `settle_s` later, so
    they have time to turn their head first. Within a pose, captures are
    spaced `interval_s` apart so the frames differ.

    Time is passed in (`now`), so tests don't need to wait.
    """

    def __init__(self, target: int = config.ENROLL_WEBCAM_IMAGES,
                 interval_s: float = config.ENROLL_CAPTURE_INTERVAL_S,
                 settle_s: float = config.ENROLL_POSE_SETTLE_S):
        if not config.ENROLL_MIN_IMAGES <= target <= config.ENROLL_MAX_IMAGES:
            raise ValueError(f"target must be {config.ENROLL_MIN_IMAGES}-"
                             f"{config.ENROLL_MAX_IMAGES}, got {target}")
        self.target = target
        self.interval_s = interval_s
        self.settle_s = settle_s
        self.embeddings: list[np.ndarray] = []
        self._last_capture: float | None = None
        self._confirmed_pose = -1        # last pose the user said they're ready for
        self._capture_from = 0.0         # no captures before this time (settling)

    @property
    def done(self) -> bool:
        return len(self.embeddings) >= self.target

    @property
    def pose(self) -> int:
        """Index of the current pose; captures are split evenly across poses."""
        return min(len(self.embeddings) * len(POSE_PROMPTS) // self.target,
                   len(POSE_PROMPTS) - 1)

    @property
    def prompt(self) -> str:
        return POSE_PROMPTS[self.pose]

    @property
    def waiting_for_confirm(self) -> bool:
        """True at the start and between poses, until confirm() is called."""
        return not self.done and self.pose > self._confirmed_pose

    def confirm(self, now: float) -> None:
        """The user is ready for the next pose. Capturing starts after settle_s."""
        if self.waiting_for_confirm:
            self._confirmed_pose = self.pose
            self._capture_from = now + self.settle_s

    def settling(self, now: float) -> float:
        """Seconds left before capturing starts (0 when not settling)."""
        return max(0.0, self._capture_from - now)

    def ready(self, now: float) -> bool:
        """Should the next good frame be captured?"""
        return (not self.done and not self.waiting_for_confirm
                and now >= self._capture_from
                and (self._last_capture is None
                     or now - self._last_capture >= self.interval_s))

    def add(self, embedding: np.ndarray, now: float) -> None:
        self.embeddings.append(np.asarray(embedding, np.float32))
        self._last_capture = now


def drop_outliers(embeddings, min_similarity: float = config.ENROLL_CONSISTENCY_MIN):
    """Split embeddings into (kept, dropped_indices, median_scores).

    Each image is scored by its median similarity to the person's OTHER
    images. A low score means the image doesn't look like the rest: a blurry
    or badly lit frame, or a photo of someone else in the folder. Those would
    make the gallery match the wrong people, so they are dropped.
    """
    E = np.asarray(embeddings, np.float32)
    if len(E) < 3:   # with 1-2 images there's no majority to compare against
        return E, [], np.ones(len(E))
    S = cosine_similarity_matrix(E, E)
    np.fill_diagonal(S, np.nan)
    medians = np.nanmedian(S, axis=1)
    dropped = [int(i) for i in np.flatnonzero(medians < min_similarity)]
    keep = np.setdiff1d(np.arange(len(E)), dropped)
    return E[keep], dropped, medians
