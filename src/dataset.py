"""LFW loading and the reproducible enrollment / evaluation / unknown split.

Split rules (from the onboarding spec):
- A fixed seed, so every run and every teammate gets the same split.
- Known identities: their images are divided into an enrollment (gallery) set
  and an evaluation (probe) set. No image is ever in both.
- Unknown identities: a held-out set of *people* who are never enrolled.
  All their images are probes, used to measure false accepts. This is what
  "person-disjoint" means: no unknown person has any image in the gallery.

The split is computed from integer image indices into the LFW arrays, so it
does not depend on image resolution settings.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src import config


@dataclass
class LFWData:
    images: np.ndarray        # (N, H, W, 3) RGB, as returned by scikit-learn
    targets: np.ndarray       # (N,) integer person label per image
    target_names: np.ndarray  # (num_people,) name for each label


@dataclass
class Split:
    enroll_idx: np.ndarray    # gallery images of known people
    eval_idx: np.ndarray      # held-out probe images of known people
    unknown_idx: np.ndarray   # all images of never-enrolled people
    known_labels: np.ndarray  # labels of enrolled identities
    unknown_labels: np.ndarray

    def to_dict(self) -> dict:
        return {k: v.tolist() for k, v in self.__dict__.items()}


def load_lfw(resize: float = 0.5, color: bool = True,
             min_faces_per_person: int = config.LFW_MIN_FACES_PER_PERSON) -> LFWData:
    """Load (downloading on first use) LFW people via scikit-learn."""
    from sklearn.datasets import fetch_lfw_people  # slow import, only when needed

    lfw = fetch_lfw_people(
        data_home=str(config.LFW_DIR),
        min_faces_per_person=min_faces_per_person,
        resize=resize,
        color=color,
    )
    return LFWData(lfw.images, lfw.target, lfw.target_names)


def make_split(targets: np.ndarray,
               enroll_per_person: int = config.SPLIT_ENROLL_PER_PERSON,
               unknown_fraction: float = config.SPLIT_UNKNOWN_FRACTION,
               seed: int = config.SPLIT_SEED) -> Split:
    """Split image indices into enroll / eval / unknown sets."""
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)

    labels = np.unique(targets)
    shuffled = rng.permutation(labels)
    n_unknown = int(round(len(labels) * unknown_fraction))
    unknown_labels = np.sort(shuffled[:n_unknown])
    known_labels = np.sort(shuffled[n_unknown:])

    enroll, evaluate = [], []
    for label in known_labels:  # sorted, so RNG draws happen in a fixed order
        idx = rng.permutation(np.flatnonzero(targets == label))
        if len(idx) <= enroll_per_person:
            raise ValueError(
                f"label {label} has {len(idx)} images; need more than "
                f"{enroll_per_person} to leave any for evaluation"
            )
        enroll.extend(idx[:enroll_per_person])
        evaluate.extend(idx[enroll_per_person:])

    unknown = np.flatnonzero(np.isin(targets, unknown_labels))

    return Split(
        enroll_idx=np.sort(np.array(enroll, dtype=int)),
        eval_idx=np.sort(np.array(evaluate, dtype=int)),
        unknown_idx=np.sort(unknown.astype(int)),
        known_labels=known_labels,
        unknown_labels=unknown_labels,
    )


def to_bgr_uint8(image: np.ndarray) -> np.ndarray:
    """Convert a scikit-learn LFW image (RGB float) to OpenCV's BGR uint8.

    OpenCV models expect BGR channel order and 0-255 uint8 pixels; scikit-learn
    returns RGB floats. Handles both 0-1 and 0-255 float ranges.
    """
    img = np.asarray(image, dtype=np.float32)
    if img.max() <= 1.0:
        img = img * 255.0
    img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img[..., ::-1])
