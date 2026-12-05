"""Checkpoint 4: offline recognition test on held-out LFW images.

Usage (from the project root):
    python -m experiments.checkpoint4_recognition_eval

Builds a gallery from the ENROLL images of the 50 known people (5 each), then
runs every held-out image through identify():
  - eval images (known people, never in the gallery) -> should get their name
  - unknown images (12 people never enrolled)        -> should be Unknown

Unlike Checkpoint 3 (one pair at a time), each probe here is compared against
all 250 reference images and the best match wins. That's how the live app
works, and it gives an impostor 250 chances to resemble someone.

For each threshold, every outcome is counted:
  known person:   correct          right name shown
                  misidentified    WRONG name shown (worst error for the glasses)
                  false reject     shown as Unknown
  unknown person: false accept     shown with any enrolled name

This LFW gallery is built in memory only; your own data/embeddings.npz is
not touched. Embeddings are cached in data/lfw/ so reruns take seconds.

Outputs:
    experiments/recognition_eval.csv   error rates per threshold
    experiments/recognition_eval.png   error rates vs threshold
"""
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
from src.gallery import Gallery
from src.recognition import cosine_similarity_matrix, decide

SPLIT_PATH = config.EXPERIMENTS_DIR / "lfw_split.json"
CACHE_PATH = config.LFW_DIR / "embeddings_cache.npz"
OUT_CSV = config.EXPERIMENTS_DIR / "recognition_eval.csv"
OUT_PNG = config.EXPERIMENTS_DIR / "recognition_eval.png"
SWEEP = np.round(np.arange(0.20, 0.601, 0.02), 2)


def central_face(faces, shape):
    cy, cx = shape[0] / 2, shape[1] / 2
    return min(faces, key=lambda f: (f.bbox[0] + f.bbox[2] / 2 - cx) ** 2
                                    + (f.bbox[1] + f.bbox[3] / 2 - cy) ** 2)


def all_embeddings(paths):
    """(N, 128) embeddings for every LFW image; NaN rows where no face was found."""
    if CACHE_PATH.exists():
        with np.load(CACHE_PATH) as c:
            if len(c["embeddings"]) == len(paths):
                return c["embeddings"]
    print(f"embedding {len(paths)} images (first run only, ~1 min)...", flush=True)
    detector, embedder = FaceDetector(), Embedder()
    E = np.full((len(paths), config.EMBEDDING_DIM), np.nan, np.float32)
    for i, p in enumerate(paths):
        img = cv2.imread(str(p))
        faces = detector.detect(img)
        if faces:
            E[i] = embedder.embed(img, central_face(faces, img.shape))
    np.savez(CACHE_PATH, embeddings=E)
    return E


def main():
    split = json.loads(SPLIT_PATH.read_text())
    paths, targets, names = lfw_raw_paths(split["min_faces_per_person"])
    E = all_embeddings(paths)
    found = ~np.isnan(E[:, 0])

    def usable(idx):
        idx = np.array(idx)
        return idx[found[idx]], int((~found[idx]).sum())

    enroll, sk_e = usable(split["enroll_idx"])
    known, sk_k = usable(split["eval_idx"])
    unknown, sk_u = usable(split["unknown_idx"])
    print(f"no face found (skipped): {sk_e} enroll, {sk_k} eval, {sk_u} unknown images")

    # Gallery: label -> person ID, built exactly like real enrollment.
    gallery = Gallery()
    id_of = {}
    for label in split["known_labels"]:
        rows = enroll[targets[enroll] == label]
        id_of[label] = gallery.add_person(str(names[label]), E[rows])
    print(f"gallery: {len(gallery)} people, {len(gallery.embeddings)} reference images")
    print(f"probes:  {len(known)} images of enrolled people, "
          f"{len(unknown)} images of {len(split['unknown_labels'])} never-enrolled people\n")

    # Best match for every probe, ignoring the threshold (threshold applied below).
    def best_matches(idx):
        S = cosine_similarity_matrix(E[idx], gallery.embeddings)
        ms = [decide(row, gallery.person_ids, threshold=-np.inf) for row in S]
        return np.array([m.best_id for m in ms]), np.array([m.best_score for m in ms])

    k_best, k_score = best_matches(known)
    u_best, u_score = best_matches(unknown)
    k_truth = np.array([id_of[t] for t in targets[known]])
    k_right = k_best == k_truth
    print(f"rank-1 accuracy (nearest person is right, no threshold): {k_right.mean():.2%}")

    rows = []
    for t in SWEEP:
        acc_k = k_score >= t
        rows.append(dict(
            threshold=t,
            correct=np.mean(acc_k & k_right),
            misidentified=np.mean(acc_k & ~k_right),
            false_reject=np.mean(~acc_k),
            false_accept=np.mean(u_score >= t),
        ))
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows({k: (f"{v:.4f}" if k != "threshold" else f"{v:.2f}") for k, v in r.items()}
                    for r in rows)

    print(f"\n{'thresh':>6} {'correct':>8} {'misID':>7} {'FRR':>7} {'FAR':>7}")
    print(f"{'':>6} {'(known)':>8} {'(known)':>7} {'(known)':>7} {'(unkn.)':>7}")
    for r in rows:
        mark = "  <- config" if abs(r["threshold"] - round(config.RECOGNITION_THRESHOLD, 2)) < 1e-9 else ""
        print(f"{r['threshold']:>6.2f} {r['correct']:>8.2%} {r['misidentified']:>7.2%} "
              f"{r['false_reject']:>7.2%} {r['false_accept']:>7.2%}{mark}")

    # Exact numbers at the configured threshold, overall and per person.
    t = config.RECOGNITION_THRESHOLD
    acc_k = k_score >= t
    print(f"\nat threshold {t}:")
    print(f"  known people:   {np.mean(acc_k & k_right):.2%} correct, "
          f"{np.mean(acc_k & ~k_right):.2%} misidentified, {np.mean(~acc_k):.2%} false reject")
    print(f"  unknown people: {np.mean(u_score >= t):.2%} false accept "
          f"({int(np.sum(u_score >= t))} of {len(unknown)} images)")
    # Per person: LFW is imbalanced (Bush has hundreds of images), so the
    # overall rate mostly reflects a few people. Average per person as well.
    per_person = {lab: np.mean((acc_k & k_right)[targets[known] == lab])
                  for lab in np.unique(targets[known])}
    print(f"  correct rate averaged per person: {np.mean(list(per_person.values())):.2%}")
    worst = sorted(per_person.items(), key=lambda kv: kv[1])[:5]
    print("  hardest people: " + ", ".join(
        f"{names[lab]} {rate:.0%} (n={int(np.sum(targets[known] == lab))})" for lab, rate in worst))
    bad = sorted(zip(u_score, u_best, targets[unknown]), reverse=True)[:5]
    print("  strongest false accepts: " + ", ".join(
        f"{names[true]} -> {gallery.display_name(pid)} {s:.2f}" for s, pid, true in bad if s >= t))

    plot(rows)
    print(f"\nwrote {OUT_CSV.relative_to(config.PROJECT_ROOT)}, "
          f"{OUT_PNG.relative_to(config.PROJECT_ROOT)}")


def plot(rows):
    t = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, [r["false_accept"] for r in rows], "-o", ms=3, label="FAR: unknown person given a name")
    ax.plot(t, [r["false_reject"] for r in rows], "-o", ms=3, label="FRR: known person shown Unknown")
    ax.plot(t, [r["misidentified"] for r in rows], "-o", ms=3, label="known person given WRONG name")
    ax.axvline(config.RECOGNITION_THRESHOLD, color="k", ls="--", lw=1,
               label=f"config threshold {config.RECOGNITION_THRESHOLD}")
    ax.set_xlabel("threshold")
    ax.set_ylabel("rate")
    ax.set_ylim(0, None)
    ax.set_title("LFW held-out recognition: errors vs threshold", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
