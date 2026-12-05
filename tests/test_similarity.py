"""Cosine similarity: the math, on hand-made vectors (no models needed)."""
import numpy as np
import pytest

from src.recognition import cosine_similarity, cosine_similarity_matrix


def test_identical_vectors_score_one():
    v = [0.2, -1.5, 3.0]
    assert cosine_similarity(v, v) == pytest.approx(1.0)


def test_opposite_vectors_score_minus_one():
    assert cosine_similarity([1, 2, 3], [-1, -2, -3]) == pytest.approx(-1.0)


def test_perpendicular_vectors_score_zero():
    assert cosine_similarity([1, 0], [0, 5]) == pytest.approx(0.0)


def test_known_angle():
    # 45 degrees apart -> cos(45deg) = 0.7071
    assert cosine_similarity([1, 0], [1, 1]) == pytest.approx(np.sqrt(0.5))


def test_length_does_not_matter_only_direction():
    a, b = np.array([1.0, 2.0, 3.0]), np.array([3.0, -1.0, 0.5])
    assert cosine_similarity(a, b) == pytest.approx(cosine_similarity(10 * a, 0.01 * b))


def test_symmetric():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=128), rng.normal(size=128)
    assert cosine_similarity(a, b) == pytest.approx(cosine_similarity(b, a))


def test_result_always_within_minus_one_and_one():
    rng = np.random.default_rng(1)
    for _ in range(100):
        s = cosine_similarity(rng.normal(size=128), rng.normal(size=128))
        assert -1.0 <= s <= 1.0


def test_zero_vector_rejected():
    with pytest.raises(ValueError):
        cosine_similarity([0, 0, 0], [1, 2, 3])


def test_size_mismatch_rejected():
    with pytest.raises(ValueError):
        cosine_similarity([1, 2, 3], [1, 2])


def test_matrix_matches_pairwise_function():
    rng = np.random.default_rng(2)
    A, B = rng.normal(size=(4, 128)), rng.normal(size=(6, 128))
    M = cosine_similarity_matrix(A, B)
    assert M.shape == (4, 6)
    for i in range(4):
        for j in range(6):
            assert M[i, j] == pytest.approx(cosine_similarity(A[i], B[j]), abs=1e-5)


def test_matrix_accepts_single_vector():
    v = np.array([1.0, 0.0])
    assert cosine_similarity_matrix(v, [[1, 0], [0, 1]]).tolist() == [[1.0, 0.0]]
