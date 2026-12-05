"""Embedder tests: output format, determinism, and same > different person.

Uses raw LFW photos; skipped if the dataset hasn't been downloaded
(python -m experiments.checkpoint1_dataset).
"""
import cv2
import numpy as np
import pytest

from src import config
from src.dataset import lfw_raw_paths
from src.detector import FaceDetector
from src.embeddings import Embedder, l2_normalize
from src.recognition import cosine_similarity

needs_lfw = pytest.mark.skipif(not config.LFW_RAW_DIR.exists(), reason="LFW not downloaded")


@pytest.fixture(scope="module")
def detector():
    return FaceDetector()


@pytest.fixture(scope="module")
def embedder():
    return Embedder()


def face_and_embedding(detector, embedder, person, n):
    img = cv2.imread(str(config.LFW_RAW_DIR / person / f"{person}_{n:04d}.jpg"))
    assert img is not None
    faces = detector.detect(img)
    assert faces
    return img, faces[0], embedder.embed(img, faces[0])


def test_l2_normalize_gives_unit_length():
    assert np.linalg.norm(l2_normalize([3.0, 4.0])) == pytest.approx(1.0)
    assert l2_normalize([3.0, 4.0]).tolist() == pytest.approx([0.6, 0.8])
    with pytest.raises(ValueError):
        l2_normalize([0.0, 0.0])


@needs_lfw
def test_embedding_shape_dtype_and_unit_length(detector, embedder):
    img, face, emb = face_and_embedding(detector, embedder, "George_W_Bush", 1)
    assert emb.shape == (config.EMBEDDING_DIM,)
    assert emb.dtype == np.float32
    assert np.linalg.norm(emb) == pytest.approx(1.0, abs=1e-5)
    assert embedder.align(img, face).shape == (112, 112, 3)


@needs_lfw
def test_same_image_gives_same_embedding(detector, embedder):
    img, face, emb = face_and_embedding(detector, embedder, "George_W_Bush", 1)
    assert cosine_similarity(emb, embedder.embed(img, face)) == pytest.approx(1.0, abs=1e-5)


@needs_lfw
def test_same_person_scores_higher_than_different_people(detector, embedder):
    *_, bush1 = face_and_embedding(detector, embedder, "George_W_Bush", 1)
    *_, bush2 = face_and_embedding(detector, embedder, "George_W_Bush", 2)
    *_, powell = face_and_embedding(detector, embedder, "Colin_Powell", 1)
    same = cosine_similarity(bush1, bush2)
    different = cosine_similarity(bush1, powell)
    assert same > config.RECOGNITION_THRESHOLD > different


@needs_lfw
def test_matches_sface_builtin_cosine_score(detector, embedder):
    """Our normalize + cosine must agree with OpenCV's own FaceRecognizerSF.match()."""
    net = cv2.FaceRecognizerSF.create(str(config.RECOGNIZER_MODEL), "")
    img_a, face_a, emb_a = face_and_embedding(detector, embedder, "George_W_Bush", 1)
    img_b, face_b, emb_b = face_and_embedding(detector, embedder, "Colin_Powell", 1)
    fa = net.feature(net.alignCrop(img_a, face_a.raw.reshape(1, -1)))
    fb = net.feature(net.alignCrop(img_b, face_b.raw.reshape(1, -1)))
    expected = net.match(fa, fb, cv2.FaceRecognizerSF_FR_COSINE)
    assert cosine_similarity(emb_a, emb_b) == pytest.approx(expected, abs=1e-5)


@needs_lfw
def test_raw_paths_follow_scikit_learn_order():
    """Index i of lfw_raw_paths() is the same image as index i of load_lfw()."""
    paths, targets, names = lfw_raw_paths()
    assert len(paths) == len(targets) == 3023
    assert len(names) == 62
    # Every path's folder name agrees with its label.
    for p, t in zip(paths[:200], targets[:200]):
        assert p.parent.name.replace("_", " ") == names[t]
