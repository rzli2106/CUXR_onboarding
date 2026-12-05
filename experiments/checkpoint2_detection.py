"""Checkpoint 2: where does YuNet stop finding faces, and are boxes stable?

Two modes (run from the project root):

    python -m experiments.checkpoint2_detection
        Robustness sweep on raw LFW photos (which all contain one face).
        Degrades each photo -- darker, rotated, smaller -- and measures the
        detection rate at each level. Also tests a simple low-light fix
        (CLAHE contrast equalization) to see whether preprocessing helps.
        Writes experiments/detection_robustness.csv and .png.

    python -m experiments.checkpoint2_detection --source 0          # webcam, 10 s
    python -m experiments.checkpoint2_detection --source clip.mov
        Box stability: tracks the largest face across frames and reports how
        much the box center and size jump from one frame to the next.
"""
import argparse
import csv
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config, display
from src.camera import Camera
from src.detector import FaceDetector

LFW_RAW = config.LFW_DIR / "lfw_home" / "lfw_funneled"
OUT_CSV = config.EXPERIMENTS_DIR / "detection_robustness.csv"
OUT_PNG = config.EXPERIMENTS_DIR / "detection_robustness.png"
N_IMAGES = 300

BRIGHTNESS = [1.0, 0.5, 0.25, 0.12, 0.06, 0.03]
ROTATION_DEG = [0, 15, 30, 45, 60, 90]
FACE_SIZE_PX = [250, 160, 100, 70, 50, 35]   # side of the (square) LFW photo


# --- Degradations -----------------------------------------------------------

def darken(img, factor, rng):
    """Scale brightness down and add sensor-like noise (real dark frames are noisy)."""
    dark = img.astype(np.float32) * factor + rng.normal(0, 2.0, img.shape)
    return np.clip(dark, 0, 255).astype(np.uint8)


def rotate(img, deg):
    """In-plane rotation (head tilt), padding with the edge so no black corners."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def shrink(img, size):
    """Simulate a face further from the camera: shrink, then place on a 250px canvas."""
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    canvas = np.full_like(img, int(img.mean()))
    off = (img.shape[0] - size) // 2
    canvas[off:off + size, off:off + size] = small
    return canvas


def clahe(img):
    """Low-light fix: equalize contrast locally on the lightness channel only."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


# --- Robustness sweep -------------------------------------------------------

def load_sample(rng):
    paths = sorted(LFW_RAW.glob("*/*.jpg"))
    if not paths:
        raise SystemExit("LFW not found; run python -m experiments.checkpoint1_dataset")
    pick = rng.choice(len(paths), size=min(N_IMAGES, len(paths)), replace=False)
    return [cv2.imread(str(paths[i])) for i in pick]


def rate(detector, images):
    return float(np.mean([len(detector.detect(im)) > 0 for im in images]))


def sweep():
    rng = np.random.default_rng(config.SPLIT_SEED)
    images = load_sample(rng)
    detector = FaceDetector()
    rows = []

    for f in BRIGHTNESS:
        dark = [darken(im, f, rng) for im in images]
        rows.append(("brightness", f, "none", rate(detector, dark)))
        rows.append(("brightness", f, "clahe", rate(detector, [clahe(d) for d in dark])))
    for deg in ROTATION_DEG:
        rows.append(("rotation_deg", deg, "none", rate(detector, [rotate(im, deg) for im in images])))
    for s in FACE_SIZE_PX:
        rows.append(("image_px", s, "none", rate(detector, [shrink(im, s) for im in images])))

    with OUT_CSV.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["factor", "level", "fix", "detection_rate"])
        w.writerows(rows)

    print(f"{len(images)} LFW photos, score threshold {config.DETECTOR_SCORE_THRESHOLD}\n")
    print(f"{'factor':<14}{'level':>7}  {'fix':<6}{'detected':>9}")
    for factor, level, fix, r in rows:
        print(f"{factor:<14}{level:>7}  {fix:<6}{r:>8.0%}")

    plot(rows)
    print(f"\nwrote {OUT_CSV.relative_to(config.PROJECT_ROOT)}, "
          f"{OUT_PNG.relative_to(config.PROJECT_ROOT)}")


def plot(rows):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    panels = [("brightness", "Brightness (x original)", True),
              ("rotation_deg", "In-plane rotation (deg)", False),
              ("image_px", "Photo size (px; face ~half)", True)]
    for ax, (factor, label, invert) in zip(axes, panels):
        for fix, style in [("none", "-o"), ("clahe", "--s")]:
            pts = [(lv, r) for fc, lv, fx, r in rows if fc == factor and fx == fix]
            if pts:
                xs, ys = zip(*pts)
                ax.plot(range(len(xs)), ys, style,
                        label="no fix" if fix == "none" else "CLAHE")
                ax.set_xticks(range(len(xs)), [str(x) for x in xs])
        ax.set_title(label, fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        if factor == "brightness":
            ax.legend(fontsize=8)
    axes[0].set_ylabel("Detection rate")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=110)
    plt.close(fig)


# --- Box stability on live / recorded video ---------------------------------

def stability(source, seconds):
    detector = FaceDetector()
    centers, sizes, frames, hits = [], [], 0, 0
    is_live = source.isdigit()
    if is_live:
        print(f"Recording {seconds:.0f} s from camera {source}: keep your face in view "
              "(q in the preview window stops early)...", flush=True)
    start = time.perf_counter()
    with Camera(source) as cam:
        for frame in cam.frames():
            frames += 1
            faces = detector.detect(frame)
            if faces:
                hits += 1
                x, y, w, h = max(faces, key=lambda f: f.bbox[2] * f.bbox[3]).bbox
                centers.append((x + w / 2, y + h / 2))
                sizes.append(w)
            else:
                centers.append(None)
                sizes.append(None)

            elapsed = time.perf_counter() - start
            display.draw_faces(frame, faces)
            status = [f"frame {frames}"]
            if is_live:
                status.append(f"{max(0, seconds - elapsed):.1f} s left")
            display.draw_status(frame, status)
            if display.show(frame, "Stability test") == ord("q"):
                break
            if is_live and elapsed > seconds:
                break
    display.close()

    # Frame-to-frame changes, only between consecutive frames that both had a face.
    d_center, d_size = [], []
    for (c0, s0), (c1, s1) in zip(zip(centers, sizes), zip(centers[1:], sizes[1:])):
        if c0 is not None and c1 is not None:
            d_center.append(np.hypot(c1[0] - c0[0], c1[1] - c0[1]))
            d_size.append(abs(s1 - s0) / s0)

    print(f"frames: {frames}, face detected in {hits} ({hits / max(frames, 1):.0%})")
    if d_center:
        print(f"box center jump per frame: median {np.median(d_center):.1f} px, "
              f"95th pct {np.percentile(d_center, 95):.1f} px")
        print(f"box width change per frame: median {np.median(d_size):.1%}, "
              f"95th pct {np.percentile(d_size, 95):.1%}")
        print(f"median face width: {np.median([s for s in sizes if s]):.0f} px")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", help="camera index or video file for the stability test")
    p.add_argument("--seconds", type=float, default=10, help="webcam duration")
    args = p.parse_args()
    if args.source is None:
        sweep()
    else:
        stability(args.source, args.seconds)


if __name__ == "__main__":
    main()
