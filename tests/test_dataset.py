"""Tests for the LFW split rules, using synthetic labels (no download needed)."""
import numpy as np
import pytest

from src.dataset import make_split, to_bgr_uint8

# 10 people with 20..29 images each, labels interleaved like a real dataset.
TARGETS = np.array([p for p in range(10) for _ in range(20 + p)])
np.random.default_rng(0).shuffle(TARGETS)


def test_no_image_in_two_sets():
    s = make_split(TARGETS, enroll_per_person=5, unknown_fraction=0.2, seed=1)
    sets = [set(s.enroll_idx), set(s.eval_idx), set(s.unknown_idx)]
    assert not sets[0] & sets[1]
    assert not sets[0] & sets[2]
    assert not sets[1] & sets[2]
    assert len(sets[0] | sets[1] | sets[2]) == len(TARGETS)  # nothing dropped


def test_unknown_people_never_enrolled():
    s = make_split(TARGETS, enroll_per_person=5, unknown_fraction=0.2, seed=1)
    assert len(s.unknown_labels) == 2
    assert not set(TARGETS[s.enroll_idx]) & set(s.unknown_labels)
    assert not set(TARGETS[s.eval_idx]) & set(s.unknown_labels)
    assert set(TARGETS[s.unknown_idx]) == set(s.unknown_labels)


def test_each_known_person_has_exact_enroll_count():
    s = make_split(TARGETS, enroll_per_person=5, unknown_fraction=0.2, seed=1)
    counts = np.bincount(TARGETS[s.enroll_idx], minlength=10)
    for label in s.known_labels:
        assert counts[label] == 5


def test_same_seed_same_split_different_seed_different_split():
    a = make_split(TARGETS, seed=7)
    b = make_split(TARGETS, seed=7)
    c = make_split(TARGETS, seed=8)
    assert a.to_dict() == b.to_dict()
    assert a.to_dict() != c.to_dict()


def test_too_few_images_raises():
    with pytest.raises(ValueError):
        make_split(np.array([0, 0, 0, 1, 1, 1]), enroll_per_person=3, unknown_fraction=0)


def test_to_bgr_uint8_swaps_channels_and_scales():
    rgb = np.zeros((2, 2, 3), dtype=np.float32)
    rgb[..., 0] = 1.0  # pure red in 0-1 float RGB
    bgr = to_bgr_uint8(rgb)
    assert bgr.dtype == np.uint8
    assert (bgr[..., 2] == 255).all() and (bgr[..., :2] == 0).all()
