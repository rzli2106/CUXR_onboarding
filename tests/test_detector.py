"""Detector tests: no-face, one face, multiple faces, and output format.

The face tests use raw LFW photos (250x250) from data/lfw/ and are skipped if
the dataset hasn't been downloaded (python -m experiments.checkpoint1_dataset).
"""
import cv2
import numpy as np
import pytest

from src import config
from src.detector import Face, FaceDetector

LFW_RAW = config.LFW_DIR / "lfw_home" / "lfw_funneled"
needs_lfw = pytest.mark.skipif(not LFW_RAW.exists(), reason="LFW not downloaded")


@pytest.fixture(scope="module")
def detector():
    return FaceDetector()


def lfw_photo(person: str, n: int = 1) -> np.ndarray:
    img = cv2.imread(str(LFW_RAW / person / f"{person}_{n:04d}.jpg"))
    assert img is not None
    return img


def test_blank_frame_returns_empty_list(detector):
    assert detector.detect(np.zeros((480, 640, 3), np.uint8)) == []


def test_noise_frame_returns_empty_list(detector):
    noise = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    assert detector.detect(noise) == []


def test_empty_or_none_frame_does_not_crash(detector):
    assert detector.detect(None) == []
    assert detector.detect(np.zeros((0, 0, 3), np.uint8)) == []


def test_frame_size_change_is_handled(detector):
    detector.detect(np.zeros((480, 640, 3), np.uint8))
    detector.detect(np.zeros((720, 1280, 3), np.uint8))  # would misbehave without setInputSize


def test_face_from_row_parses_yunet_layout():
    row = np.arange(15, dtype=np.float32)
    row[14] = 0.95
    face = Face.from_row(row)
    assert face.bbox == (0, 1, 2, 3)
    assert face.landmarks.shape == (5, 2)
    assert face.landmarks[0].tolist() == [4, 5]
    assert face.score == pytest.approx(0.95)
    assert face.raw.shape == (15,)


@needs_lfw
def test_one_face_detected_inside_image(detector):
    img = lfw_photo("George_W_Bush")
    faces = detector.detect(img)
    assert len(faces) == 1
    x, y, w, h = faces[0].bbox
    assert w > 40 and h > 40
    # Center of the box lands near the center of the (centered) LFW photo.
    assert abs(x + w / 2 - 125) < 40 and abs(y + h / 2 - 125) < 40
    assert faces[0].score >= config.DETECTOR_SCORE_THRESHOLD


@needs_lfw
def test_close_up_face_in_hd_frame(detector):
    """A face ~600 px wide (person close to a 720p webcam) is still found,
    and coordinates come back in the original 1280x720 frame's pixels."""
    face = cv2.resize(lfw_photo("George_W_Bush"), (720, 720))   # face ~330..600 px
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, 280:1000] = face
    faces = detector.detect(frame)
    assert len(faces) == 1
    x, y, w, h = faces[0].bbox
    assert w > 250                              # big, i.e. not in shrunken coordinates
    assert abs(x + w / 2 - 640) < 100           # centered in the full frame


@needs_lfw
def test_shrinking_disabled_keeps_full_resolution(detector):
    full = FaceDetector(max_input_width=None)
    img = lfw_photo("George_W_Bush")
    assert full.detect(img)[0].bbox == detector.detect(img)[0].bbox  # 250 px: no shrink either way


@needs_lfw
def test_two_faces_side_by_side(detector):
    pair = np.hstack([lfw_photo("George_W_Bush"), lfw_photo("Colin_Powell")])
    faces = detector.detect(pair)
    assert len(faces) == 2
    centers = sorted(f.bbox[0] + f.bbox[2] / 2 for f in faces)
    assert centers[0] < 250 < centers[1]  # one face in each half
    assert faces[0].score >= faces[1].score  # sorted by confidence
