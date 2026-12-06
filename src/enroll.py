"""Enroll a person into the gallery, from the webcam or a folder of photos.

Usage (from the project root):
    python -m src.enroll --name "Richard Li"                  # webcam (default)
    python -m src.enroll --name "Richard Li" --images ~/Pictures/me
    python -m src.enroll --name "Richard Li" --add            # add more images
    python -m src.enroll --name "Richard Li" --replace        # start over
    python -m src.enroll --list                               # who is enrolled
    python -m src.enroll --remove person_002

Only embeddings are saved (data/embeddings.npz + data/people.json, both
gitignored). Webcam frames and the photos themselves are never copied.

Webcam: three poses (straight, slightly left, slightly right). Before each
pose the app pauses; press SPACE when you're ready, and capturing starts a
second later. q cancels at any time.
Folder: JPEG/PNG photos where you are the only face. iPhone HEIC photos must be
exported as JPEG first (OpenCV can't read HEIC).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src import config, display
from src.camera import Camera
from src.detector import FaceDetector
from src.embeddings import Embedder
from src.enrollment import WebcamCapture, drop_outliers, frame_problem
from src.gallery import Gallery
from src.memory import EncounterMemory

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ENROLL_TEXT_SCALE = 0.75   # bigger than the live app's status text (0.45)


def capture_from_webcam(source, target):
    """Returns the captured embeddings, or None if cancelled."""
    detector, embedder = FaceDetector(), Embedder()
    capture = WebcamCapture(target=target)
    with Camera(source) as cam:
        for frame in cam.frames():
            faces = detector.detect(frame)
            problem = frame_problem(faces)
            now = time.monotonic()
            if problem is None and capture.ready(now):
                capture.add(embedder.embed(frame, faces[0]), now)

            display.draw_faces(frame, faces)
            progress = f"captured {len(capture.embeddings)}/{capture.target}"
            if capture.waiting_for_confirm:
                # Paused: before the first pose, and between poses.
                lines = [f"Next: {capture.prompt}",
                         "Press SPACE when ready  (q = cancel)", progress]
            elif capture.settling(now) > 0:
                lines = [capture.prompt,
                         f"capturing in {capture.settling(now):.1f} s", progress]
            else:
                lines = [capture.prompt, progress]
            if problem:
                lines.append(problem)
            display.draw_status(frame, lines, scale=ENROLL_TEXT_SCALE)
            key = display.show(frame, "Enrollment")
            if key == ord("q"):
                display.close()
                return None
            if key == ord(" "):
                capture.confirm(now)
            if capture.done:
                break
    display.close()
    if not capture.done:
        print("camera stopped before enrollment finished")
        return None
    return capture.embeddings


def embeddings_from_folder(folder: Path):
    detector, embedder = FaceDetector(), Embedder()
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    heic = [p.name for p in folder.iterdir() if p.suffix.lower() in {".heic", ".heif"}]
    if heic:
        print(f"skipping {len(heic)} HEIC photo(s); export them as JPEG to use them")
    embeddings, labels = [], []
    for path in files:
        img = cv2.imread(str(path))   # also applies the photo's EXIF rotation
        if img is None:
            print(f"  skip {path.name}: unreadable")
            continue
        faces = detector.detect(img)
        problem = frame_problem(faces)
        if problem:
            print(f"  skip {path.name}: {problem}")
            continue
        embeddings.append(embedder.embed(img, faces[0]))
        labels.append(path.name)
        print(f"  ok   {path.name}")
    return embeddings, labels


def main():
    p = argparse.ArgumentParser(description="Enroll a person into the gallery")
    p.add_argument("--name", help="display name, e.g. \"Richard Li\"")
    p.add_argument("--images", type=Path, help="folder of photos (default: webcam)")
    p.add_argument("--source", default="0", help="camera index for webcam enrollment")
    p.add_argument("--count", type=int, default=config.ENROLL_WEBCAM_IMAGES,
                   help=f"webcam images to capture ({config.ENROLL_MIN_IMAGES}-"
                        f"{config.ENROLL_MAX_IMAGES})")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--add", action="store_true", help="add images to an existing person")
    mode.add_argument("--replace", action="store_true", help="replace an existing person's images")
    p.add_argument("--list", action="store_true", help="list enrolled people and exit")
    p.add_argument("--remove", metavar="PERSON_ID", help="remove a person and exit")
    args = p.parse_args()

    gallery = Gallery.load()

    if args.list:
        if not len(gallery):
            print("nobody enrolled yet")
        for pid, rec in sorted(gallery.people.items()):
            print(f"{pid}  {rec['display_name']:<20} {len(gallery.embeddings_for(pid))} images, "
                  f"enrolled {rec['enrolled_at']}")
        return
    if args.remove:
        name = gallery.display_name(args.remove)
        gallery.remove_person(args.remove)
        gallery.save()
        # Unenrolling also deletes their encounter history: no record of a
        # person should outlive their face data.
        memory = EncounterMemory(config.MEMORY_PATH)
        if memory.forget(args.remove):
            memory.save()
        print(f"removed {args.remove} ({name}) and their encounter history")
        return
    if not args.name:
        p.error("--name is required")

    existing = gallery.find_by_name(args.name)
    if existing and not (args.add or args.replace):
        sys.exit(f"{args.name!r} is already enrolled as {existing[0]}. "
                 "Use --add to add images or --replace to start over.")
    if (args.add or args.replace) and not existing:
        sys.exit(f"{args.name!r} is not enrolled yet; run without --add/--replace")

    # 1. Collect embeddings.
    if args.images:
        if not args.images.is_dir():
            sys.exit(f"not a folder: {args.images}")
        print(f"reading photos from {args.images}")
        embeddings, labels = embeddings_from_folder(args.images)
    else:
        embeddings = capture_from_webcam(args.source, args.count)
        if embeddings is None:
            sys.exit("cancelled; nothing saved")
        labels = [f"webcam frame {i + 1}" for i in range(len(embeddings))]

    # 2. Drop images that don't look like the others.
    kept, dropped, medians = drop_outliers(embeddings)
    for i in dropped:
        print(f"  dropped {labels[i]}: median similarity to the others "
              f"{medians[i]:.2f} < {config.ENROLL_CONSISTENCY_MIN}")
    if len(kept) > config.ENROLL_MAX_IMAGES:
        # Keep the most typical ones (highest agreement with the rest).
        order = np.argsort(np.delete(medians, dropped))[::-1]
        kept = kept[np.sort(order[:config.ENROLL_MAX_IMAGES])]
        print(f"  using the {config.ENROLL_MAX_IMAGES} most consistent images")
    if len(kept) < config.ENROLL_MIN_IMAGES and not args.add:
        sys.exit(f"only {len(kept)} usable images; need at least "
                 f"{config.ENROLL_MIN_IMAGES}. Nothing saved.")
    if len(kept) == 0:
        sys.exit("no usable images. Nothing saved.")
    if len(medians) >= 3:
        print(f"consistency: median similarity between the enrolled images "
              f"{np.median(np.delete(medians, dropped)):.2f} "
              f"(threshold {config.RECOGNITION_THRESHOLD})")

    # 3. Save.
    if args.add:
        gallery.add_embeddings(existing[0], kept)
        pid = existing[0]
    elif args.replace:
        gallery.replace_embeddings(existing[0], kept)
        pid = existing[0]
    else:
        pid = gallery.add_person(args.name, kept)
    gallery.save()
    print(f"saved {pid} ({gallery.display_name(pid)}): "
          f"{len(gallery.embeddings_for(pid))} reference images. "
          f"Gallery now has {len(gallery)} {'person' if len(gallery) == 1 else 'people'}.")


if __name__ == "__main__":
    main()
