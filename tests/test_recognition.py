"""identify() and the gallery, on synthetic embeddings (no camera or models).

Each fake person is a random direction in 128-d space; their "photos" are
that direction plus a little noise. Random 128-d directions are nearly
perpendicular (similarity ~0), like different people in SFace.
"""
import json

import numpy as np
import pytest

from src import config
from src.embeddings import l2_normalize
from src.gallery import Gallery
from src.recognition import cosine_similarity, decide, identify

RNG = np.random.default_rng(0)
ALICE, BOB, CAROL = (RNG.normal(size=128) for _ in range(3))


def photos(direction, n=5, noise=0.3, seed=1):
    rng = np.random.default_rng(seed)
    return np.stack([l2_normalize(direction + noise * rng.normal(size=128) / np.sqrt(128) * 10)
                     for _ in range(n)])


@pytest.fixture
def gallery():
    g = Gallery()
    g.add_person("Alice", photos(ALICE, seed=1))
    g.add_person("Bob", photos(BOB, seed=2))
    return g


# --- identify -------------------------------------------------------------

def test_enrolled_face_is_identified(gallery):
    query = photos(ALICE, n=1, seed=99)[0]          # a new photo, not in the gallery
    m = identify(query, gallery)
    assert m.known
    assert gallery.display_name(m.person_id) == "Alice"
    assert m.best_score >= config.RECOGNITION_THRESHOLD


def test_unenrolled_face_is_unknown(gallery):
    m = identify(photos(CAROL, n=1, seed=5)[0], gallery)
    assert m.person_id is None and not m.known
    assert gallery.display_name(m.person_id) == "Unknown"
    # Nearest person and raw score are still reported, for offline threshold sweeps.
    assert m.best_id in gallery.people
    assert m.best_score < config.RECOGNITION_THRESHOLD


def test_empty_gallery_gives_unknown_without_crashing():
    m = identify(l2_normalize(ALICE), Gallery())
    assert m.person_id is None and m.best_id is None and m.second_score is None


def test_two_faces_identified_independently(gallery):
    a = identify(photos(ALICE, n=1, seed=7)[0], gallery)
    b = identify(photos(BOB, n=1, seed=8)[0], gallery)
    assert {gallery.display_name(a.person_id), gallery.display_name(b.person_id)} == {"Alice", "Bob"}


def test_score_exactly_at_threshold_is_accepted():
    m = decide(np.array([0.40, 0.10]), np.array(["p1", "p2"]), threshold=0.40)
    assert m.person_id == "p1"


def test_person_scored_by_best_reference_image():
    # p1's best image (0.7) wins over p2's (0.6), even though p2 has more good ones.
    m = decide(np.array([0.2, 0.7, 0.6, 0.6, 0.6]),
               np.array(["p1", "p1", "p2", "p2", "p2"]), threshold=0.36)
    assert m.best_id == "p1" and m.best_score == pytest.approx(0.7)


def test_second_score_is_a_different_person():
    # p1's two references score 0.9 and 0.8; the runner-up is p2 (0.3), not 0.8.
    m = decide(np.array([0.9, 0.8, 0.3]), np.array(["p1", "p1", "p2"]))
    assert m.second_score == pytest.approx(0.3)


def test_second_score_none_with_one_person():
    assert decide(np.array([0.9, 0.8]), np.array(["p1", "p1"])).second_score is None


def test_threshold_controls_the_decision(gallery):
    query = photos(ALICE, n=1, seed=99)[0]
    score = identify(query, gallery).best_score
    assert identify(query, gallery, threshold=score - 0.01).known
    assert not identify(query, gallery, threshold=score + 0.01).known


# --- gallery --------------------------------------------------------------

def test_ids_are_stable_and_separate_from_names(gallery):
    assert sorted(gallery.people) == ["person_001", "person_002"]
    assert gallery.find_by_name("alice") == ["person_001"]      # case-insensitive
    assert len(gallery.embeddings_for("person_001")) == 5        # all images kept, not averaged


def test_save_and_reload_round_trip(gallery, tmp_path):
    emb, ppl = tmp_path / "embeddings.npz", tmp_path / "people.json"
    gallery.save(emb, ppl)
    loaded = Gallery.load(emb, ppl)
    assert loaded.people == gallery.people
    assert np.allclose(loaded.embeddings, gallery.embeddings)
    assert list(loaded.person_ids) == list(gallery.person_ids)
    assert json.loads(ppl.read_text())["person_001"]["display_name"] == "Alice"
    q = photos(BOB, n=1, seed=3)[0]
    assert identify(q, loaded) == identify(q, gallery)


def test_missing_files_give_empty_gallery(tmp_path):
    g = Gallery.load(tmp_path / "e.npz", tmp_path / "p.json")
    assert len(g) == 0 and g.embeddings.shape == (0, 128)


def test_ids_never_reused_after_removal(gallery, tmp_path):
    gallery.remove_person("person_002")            # remove the NEWEST person
    assert gallery.add_person("Carol", photos(CAROL)) == "person_003"
    # ...and the counter survives a save/reload.
    emb, ppl = tmp_path / "embeddings.npz", tmp_path / "people.json"
    gallery.remove_person("person_003")
    gallery.save(emb, ppl)
    assert Gallery.load(emb, ppl).add_person("Dan", photos(CAROL, seed=4)) == "person_004"


def test_new_id_follows_highest_existing(gallery):
    gallery.remove_person("person_001")
    assert gallery.add_person("Carol", photos(CAROL)) == "person_003"


def test_add_and_replace_embeddings(gallery):
    gallery.add_embeddings("person_001", photos(ALICE, n=2, seed=9))
    assert len(gallery.embeddings_for("person_001")) == 7
    gallery.replace_embeddings("person_001", photos(ALICE, n=6, seed=10))
    assert len(gallery.embeddings_for("person_001")) == 6
    assert len(gallery.embeddings_for("person_002")) == 5        # Bob untouched


def test_removed_person_no_longer_matches(gallery):
    gallery.remove_person("person_001")
    assert not identify(photos(ALICE, n=1, seed=99)[0], gallery).known


def test_stored_embeddings_are_unit_length():
    g = Gallery()
    g.add_person("Big", 50 * photos(ALICE))
    assert np.allclose(np.linalg.norm(g.embeddings, axis=1), 1.0, atol=1e-5)


def test_bad_embeddings_rejected():
    g = Gallery()
    with pytest.raises(ValueError):
        g.add_person("Alice", np.zeros((0, 128)))
    with pytest.raises(ValueError):
        g.add_person("Alice", np.ones((3, 64)))
    with pytest.raises(ValueError):
        g.add_person("   ", photos(ALICE))


def test_inconsistent_files_rejected(gallery, tmp_path):
    emb, ppl = tmp_path / "embeddings.npz", tmp_path / "people.json"
    gallery.save(emb, ppl)
    ppl.write_text(json.dumps({"person_001": {"display_name": "Alice"}}))  # Bob missing
    with pytest.raises(ValueError):
        Gallery.load(emb, ppl)


def test_fake_people_behave_like_real_embeddings():
    """Sanity check on the synthetic data itself."""
    assert cosine_similarity(photos(ALICE, 1, seed=1)[0], photos(ALICE, 1, seed=2)[0]) > 0.6
    assert abs(cosine_similarity(ALICE, BOB)) < 0.3
