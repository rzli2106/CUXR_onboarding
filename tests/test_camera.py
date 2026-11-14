"""Camera adapter tests using a generated video file instead of a webcam."""
import cv2
import numpy as np
import pytest

from src.camera import Camera, parse_source


def test_parse_source():
    assert parse_source("0") == 0
    assert parse_source(2) == 2
    assert parse_source("clip.mp4") == "clip.mp4"


def test_reads_all_frames_from_video_file(tmp_path):
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    if not writer.isOpened():
        pytest.skip("MJPG writer not available in this OpenCV build")
    for i in range(5):
        writer.write(np.full((48, 64, 3), i * 40, dtype=np.uint8))
    writer.release()

    with Camera(path) as cam:
        frames = list(cam.frames())
    assert len(frames) == 5
    assert frames[0].shape == (48, 64, 3)
    assert frames[0].dtype == np.uint8


def test_bad_source_raises(tmp_path):
    with pytest.raises(RuntimeError):
        Camera(str(tmp_path / "missing.mp4"))
