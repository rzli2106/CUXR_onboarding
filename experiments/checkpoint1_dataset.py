"""Checkpoint 1: download LFW, make the seeded split, save it and a sample grid.

Usage (from the project root):
    python -m experiments.checkpoint1_dataset

Outputs:
    experiments/lfw_split.json   indices + labels for enroll / eval / unknown
    experiments/lfw_samples.png  a few images per identity, to eyeball the data
"""
import json

import matplotlib

matplotlib.use("Agg")  # write files only, no GUI window
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.dataset import load_lfw, make_split

SPLIT_PATH = config.EXPERIMENTS_DIR / "lfw_split.json"
SAMPLES_PATH = config.EXPERIMENTS_DIR / "lfw_samples.png"


def save_sample_grid(data, people=6, per_person=5):
    fig, axes = plt.subplots(people, per_person, figsize=(per_person * 1.4, people * 1.8))
    for row, label in enumerate(range(people)):
        idx = np.flatnonzero(data.targets == label)[:per_person]
        for col in range(per_person):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(idx):
                img = data.images[idx[col]]
                ax.imshow(img / 255.0 if img.max() > 1 else img)
        axes[row, 0].set_title(data.target_names[label], fontsize=7, loc="left")
    fig.tight_layout()
    fig.savefig(SAMPLES_PATH, dpi=120)
    plt.close(fig)


def main():
    data = load_lfw()
    print(f"images: {data.images.shape} {data.images.dtype}, "
          f"pixel range {data.images.min():.1f}..{data.images.max():.1f}")
    print(f"identities: {len(data.target_names)}  e.g. {', '.join(map(str, data.target_names[:5]))}")

    counts = np.bincount(data.targets)
    print(f"images per person: min {counts.min()}, median {int(np.median(counts))}, "
          f"max {counts.max()}")

    split = make_split(data.targets)
    print(f"\nsplit (seed={config.SPLIT_SEED}):")
    print(f"  known people:   {len(split.known_labels)}")
    print(f"    enroll imgs:  {len(split.enroll_idx)} "
          f"({config.SPLIT_ENROLL_PER_PERSON} per person)")
    print(f"    eval imgs:    {len(split.eval_idx)}")
    print(f"  unknown people: {len(split.unknown_labels)}  "
          f"({len(split.unknown_idx)} imgs, never enrolled)")

    payload = {
        "seed": config.SPLIT_SEED,
        "min_faces_per_person": config.LFW_MIN_FACES_PER_PERSON,
        "enroll_per_person": config.SPLIT_ENROLL_PER_PERSON,
        "unknown_fraction": config.SPLIT_UNKNOWN_FRACTION,
        "target_names": data.target_names.tolist(),
        **split.to_dict(),
    }
    SPLIT_PATH.write_text(json.dumps(payload, indent=1))
    save_sample_grid(data)
    print(f"\nwrote {SPLIT_PATH.relative_to(config.PROJECT_ROOT)} and "
          f"{SAMPLES_PATH.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
