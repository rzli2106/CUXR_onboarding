"""Checkpoint 3: how far apart are same-person and different-person scores?

Usage (from the project root):
    python -m experiments.checkpoint3_similarity
    python -m experiments.checkpoint3_similarity --people 10 --per-person 3

Which images: the ENROLLMENT images of the known people from lfw_split.json
(5 per person, 50 people). Choosing a threshold is a form of tuning, so we
tune it only on these images and keep the eval and unknown images untouched
for the Checkpoint 4 FAR/FRR test. Otherwise Checkpoint 4 would grade the
threshold on the same data it was picked from and look better than it is.

Steps:
  1. Map split indices to the original 250x250 LFW photos (scikit-learn's
     copies are too small for reliable detection).
  2. Detect -> align -> embed each photo. Photos where YuNet finds no face are
     skipped and counted. If a photo has several faces, the one nearest the
     center is used (LFW photos are centered on the labeled person).
  3. Score every pair of photos with cosine similarity.

Outputs:
    experiments/similarity_scores.csv  one row per pair
    experiments/similarity_scores.png  score histograms + FAR/FRR vs threshold
"""
import argparse
import csv
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.dataset import lfw_raw_paths
from src.detector import FaceDetector
from src.embeddings import Embedder
from src.recognition import cosine_similarity_matrix

SPLIT_PATH = config.EXPERIMENTS_DIR / "lfw_split.json"
OUT_CSV = config.EXPERIMENTS_DIR / "similarity_scores.csv"
OUT_PNG = config.EXPERIMENTS_DIR / "similarity_scores.png"
SFACE_REFERENCE = 0.363
SWEEP = np.round(np.arange(0.20, 0.601, 0.02), 2)   # thresholds to report


def central_face(faces, shape):
    """The detected face whose box center is closest to the image center."""
    cy, cx = shape[0] / 2, shape[1] / 2
    return min(faces, key=lambda f: (f.bbox[0] + f.bbox[2] / 2 - cx) ** 2
                                    + (f.bbox[1] + f.bbox[3] / 2 - cy) ** 2)


def select_images(n_people, per_person):
    """(path, person name) for up to `per_person` enroll photos of `n_people` known people."""
    split = json.loads(SPLIT_PATH.read_text())
    paths, targets, names = lfw_raw_paths(split["min_faces_per_person"])
    if list(names) != split["target_names"]:
        raise SystemExit("raw LFW folders don't match lfw_split.json; rerun checkpoint1")

    chosen = []
    for label in split["known_labels"][:n_people]:
        idx = [i for i in split["enroll_idx"] if targets[i] == label][:per_person]
        chosen.extend((paths[i], str(names[label])) for i in idx)
    return chosen


def embed_all(images):
    detector, embedder = FaceDetector(), Embedder()
    kept, embeddings, skipped, multi = [], [], [], 0
    for path, person in images:
        img = cv2.imread(str(path))
        faces = detector.detect(img)
        if not faces:
            skipped.append(path.name)
            continue
        multi += len(faces) > 1
        embeddings.append(embedder.embed(img, central_face(faces, img.shape)))
        kept.append((path.name, person))
    return kept, np.array(embeddings), skipped, multi


def far_frr(same, diff, t):
    """False accept rate and false reject rate if we accepted every score >= t."""
    far = float(np.mean(diff >= t))   # different people wrongly called a match
    frr = float(np.mean(same < t))    # same person wrongly called no match
    return far, frr


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--people", type=int, default=50, help="how many known identities")
    p.add_argument("--per-person", type=int, default=5, help="images per identity (3-5)")
    args = p.parse_args()

    images = select_images(args.people, args.per_person)
    kept, E, skipped, multi = embed_all(images)
    n_people = len({person for _, person in kept})
    print(f"{len(images)} photos of {args.people} people -> embedded {len(kept)}, "
          f"skipped {len(skipped)} (no face found){': ' + ', '.join(skipped) if skipped else ''}")
    if multi:
        print(f"{multi} photos had more than one face; used the most central one")

    # Every pair (i < j): the upper triangle of the similarity matrix.
    S = cosine_similarity_matrix(E, E)
    rows, same, diff = [], [], []
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            is_same = kept[i][1] == kept[j][1]
            score = float(S[i, j])
            (same if is_same else diff).append(score)
            rows.append((kept[i][0], kept[j][0], kept[i][1], kept[j][1],
                         int(is_same), f"{score:.4f}"))
    same, diff = np.array(same), np.array(diff)

    with OUT_CSV.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_a", "image_b", "person_a", "person_b", "same_person", "score"])
        w.writerows(rows)

    print(f"\n{n_people} identities, {len(same)} same-person pairs, "
          f"{len(diff)} different-person pairs")
    for label, s in [("same person", same), ("different people", diff)]:
        print(f"  {label:<17} mean {s.mean():.3f}  std {s.std():.3f}  "
              f"min {s.min():.3f}  max {s.max():.3f}")
    overlap = int(np.sum(diff >= same.min())), int(np.sum(same <= diff.max()))
    print(f"  overlap zone {same.min():.3f}..{diff.max():.3f}: "
          f"{overlap[0]} different-person and {overlap[1]} same-person pairs fall in it")

    # Threshold sweep.
    print(f"\n{'threshold':>9}  {'FAR':>7}  {'FRR':>7}   (FAR: different people accepted, "
          "FRR: same person rejected)")
    for t in SWEEP:
        far, frr = far_frr(same, diff, t)
        mark = "  <- SFace reference 0.363" if abs(t - 0.36) < 1e-9 else ""
        print(f"{t:>9.2f}  {far:>7.2%}  {frr:>7.2%}{mark}")

    # Reference points.
    fine = np.linspace(0, 1, 1001)
    curves = np.array([far_frr(same, diff, t) for t in fine])
    eer_i = int(np.argmin(np.abs(curves[:, 0] - curves[:, 1])))
    print(f"\nat SFace reference {SFACE_REFERENCE}: FAR {far_frr(same, diff, SFACE_REFERENCE)[0]:.2%}, "
          f"FRR {far_frr(same, diff, SFACE_REFERENCE)[1]:.2%}")
    print(f"equal error rate: ~{curves[eer_i].mean():.2%} at threshold {fine[eer_i]:.3f}")
    for target in (0.01, 0.001):
        ok = np.flatnonzero(curves[:, 0] <= target)
        t = fine[ok[0]]
        print(f"lowest threshold with FAR <= {target:.1%}: {t:.3f} (FRR there {far_frr(same, diff, t)[1]:.2%})")

    # The hardest cases are worth opening and looking at.
    pairs = [(r[0], r[1], float(r[5])) for r in rows]
    same_pairs = sorted((p for p, r in zip(pairs, rows) if r[4]), key=lambda p: p[2])
    diff_pairs = sorted((p for p, r in zip(pairs, rows) if not r[4]), key=lambda p: -p[2])
    print("\nlowest-scoring same-person pairs (likely false rejects):")
    for a, b, s in same_pairs[:5]:
        print(f"  {s:.3f}  {a}  {b}")
    print("highest-scoring different-person pairs (likely false accepts):")
    for a, b, s in diff_pairs[:5]:
        print(f"  {s:.3f}  {a}  {b}")

    plot(same, diff, fine, curves)
    print(f"\nwrote {OUT_CSV.relative_to(config.PROJECT_ROOT)} ({len(rows)} pairs), "
          f"{OUT_PNG.relative_to(config.PROJECT_ROOT)}")


def plot(same, diff, thresholds, curves):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.linspace(-0.3, 1.0, 66)
    # density=True: the classes differ ~60x in size, so raw counts would hide
    # the same-person histogram. Each histogram now has area 1.
    ax1.hist(diff, bins=bins, density=True, alpha=0.6, label=f"different people (n={len(diff)})")
    ax1.hist(same, bins=bins, density=True, alpha=0.6, label=f"same person (n={len(same)})")
    ax1.axvline(SFACE_REFERENCE, color="k", ls="--", lw=1, label=f"SFace ref {SFACE_REFERENCE}")
    if config.RECOGNITION_THRESHOLD != SFACE_REFERENCE:
        ax1.axvline(config.RECOGNITION_THRESHOLD, color="r", lw=1,
                    label=f"config {config.RECOGNITION_THRESHOLD}")
    ax1.set_xlabel("cosine similarity")
    ax1.set_ylabel("density")
    ax1.set_title("Score distributions", fontsize=10)
    ax1.legend(fontsize=8)

    ax2.plot(thresholds, curves[:, 0], label="FAR (different people accepted)")
    ax2.plot(thresholds, curves[:, 1], label="FRR (same person rejected)")
    ax2.axvline(SFACE_REFERENCE, color="k", ls="--", lw=1)
    ax2.set_xlim(0.0, 0.8)
    ax2.set_yscale("log")
    ax2.set_ylim(1e-4, 1.0)
    ax2.set_xlabel("threshold")
    ax2.set_ylabel("error rate (log scale)")
    ax2.set_title("Error rates vs threshold", fontsize=10)
    ax2.grid(alpha=0.3, which="both")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
