"""Enrollment rules: frame checks, capture pacing, outlier removal (no camera)."""
import numpy as np
import pytest

from src import config
from src.detector import Face
from src.embeddings import l2_normalize
from src.enrollment import POSE_PROMPTS, WebcamCapture, drop_outliers, frame_problem


def face(width=150):
    row = np.zeros(15, np.float32)
    row[2] = row[3] = width
    row[14] = 0.95
    return Face.from_row(row)


# --- frame_problem ---------------------------------------------------------

def test_one_big_face_is_fine():
    assert frame_problem([face(150)]) is None


def test_no_face_rejected():
    assert frame_problem([]) == "no face found"


def test_two_faces_rejected():
    # Can't tell which face is the person being enrolled.
    assert frame_problem([face(), face()]) == "more than one face"


def test_small_face_rejected():
    assert "too small" in frame_problem([face(config.ENROLL_MIN_FACE_PX - 1)])


# --- WebcamCapture ---------------------------------------------------------

def run_capture(cap, start=0.0, step=1.0):
    """Simulate the user: press SPACE whenever asked, capture whenever ready.
    Returns (prompt at each capture, times SPACE was needed)."""
    seen, confirms, now = [], 0, start
    while not cap.done:
        if cap.waiting_for_confirm:
            cap.confirm(now)
            confirms += 1
        if cap.ready(now):
            seen.append(cap.prompt)
            cap.add(np.ones(128), now)
        now += step
    return seen, confirms


def test_nothing_captured_until_first_confirm():
    cap = WebcamCapture(target=6, interval_s=0, settle_s=0)
    assert cap.waiting_for_confirm
    assert not cap.ready(now=100.0)
    cap.confirm(now=100.0)
    assert cap.ready(now=100.0)


def test_pauses_before_each_new_pose():
    cap = WebcamCapture(target=6, interval_s=0, settle_s=0)
    cap.confirm(0.0)
    cap.add(np.ones(128), 0.0)
    cap.add(np.ones(128), 1.0)          # 2 of 6: straight pose finished
    assert cap.waiting_for_confirm      # must press SPACE before turning LEFT
    assert cap.prompt == POSE_PROMPTS[1]
    assert not cap.ready(now=50.0)      # no matter how long we wait
    cap.confirm(50.0)
    assert cap.ready(50.0)


def test_extra_confirm_does_nothing_mid_pose():
    cap = WebcamCapture(target=6, interval_s=0, settle_s=1.0)
    cap.confirm(0.0)
    cap.confirm(0.5)                    # SPACE pressed twice: no extra delay
    assert cap.ready(now=1.0)


def test_settle_delay_after_confirm():
    cap = WebcamCapture(target=6, interval_s=0, settle_s=1.0)
    cap.confirm(now=10.0)
    assert cap.settling(10.4) == pytest.approx(0.6)
    assert not cap.ready(10.4)          # still turning their head
    assert cap.ready(11.0)
    assert cap.settling(11.0) == 0


def test_captures_are_spaced_in_time():
    cap = WebcamCapture(target=5, interval_s=0.5, settle_s=0)
    cap.confirm(10.0)
    assert cap.ready(now=10.0)
    cap.add(np.ones(128), now=10.0)
    assert not cap.ready(now=10.2)      # too soon: frames would be near-identical
    assert cap.ready(now=10.5)


def test_stops_at_target():
    cap = WebcamCapture(target=5, interval_s=0.5)
    run_capture(cap)
    assert cap.done and len(cap.embeddings) == 5
    assert not cap.waiting_for_confirm
    assert not cap.ready(now=1000.0)


def test_prompts_move_through_all_poses():
    seen, confirms = run_capture(WebcamCapture(target=9, interval_s=0, settle_s=0))
    assert [seen.count(p) for p in POSE_PROMPTS] == [3, 3, 3]
    assert seen == sorted(seen, key=POSE_PROMPTS.index)   # straight, then left, then right
    assert confirms == 3                                    # once per pose


@pytest.mark.parametrize("bad", [config.ENROLL_MIN_IMAGES - 1, config.ENROLL_MAX_IMAGES + 1])
def test_target_must_be_within_5_to_10(bad):
    with pytest.raises(ValueError):
        WebcamCapture(target=bad)


# --- drop_outliers ---------------------------------------------------------

def same_person(n, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=128)
    return [l2_normalize(base + 0.5 * rng.normal(size=128)) for _ in range(n)]


def test_consistent_images_all_kept():
    kept, dropped, _ = drop_outliers(same_person(6))
    assert len(kept) == 6 and dropped == []


def test_someone_elses_photo_is_dropped():
    imgs = same_person(6)
    stranger = l2_normalize(np.random.default_rng(42).normal(size=128))
    imgs.insert(2, stranger)
    kept, dropped, medians = drop_outliers(imgs)
    assert dropped == [2]
    assert len(kept) == 6
    assert medians[2] < config.ENROLL_CONSISTENCY_MIN


def test_too_few_images_to_judge_keeps_all():
    kept, dropped, _ = drop_outliers(same_person(2))
    assert len(kept) == 2 and dropped == []
