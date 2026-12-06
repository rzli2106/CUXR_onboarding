"""Live demo entry point. Wires modules together; contains no model/IO logic.

Usage (from the project root):
    python -m src.main                         # default webcam
    python -m src.main --source 1              # another camera index
    python -m src.main --source clip.mp4       # replay a recording
    python -m src.main --threshold 0.45        # stricter recognition
    python -m src.main --score-threshold 0.6   # looser detector
Press q to quit. Enroll people first: python -m src.enroll --name "..."

Encounter memory (data/memory.json) is updated every frame and survives
restarts; encounters that start or end are printed to the terminal.
"""
import argparse

from src import config, display
from src.camera import Camera
from src.detector import FaceDetector
from src.embeddings import Embedder
from src.gallery import Gallery
from src.memory import EncounterMemory, now_local
from src.recognition import identify
from src.timing import FPSCounter, Stopwatch


def main() -> None:
    parser = argparse.ArgumentParser(description="Live face recognition demo")
    parser.add_argument("--source", default="0", help="camera index or video path")
    parser.add_argument("--score-threshold", type=float,
                        default=config.DETECTOR_SCORE_THRESHOLD,
                        help="YuNet minimum confidence (default from config)")
    parser.add_argument("--threshold", type=float, default=config.RECOGNITION_THRESHOLD,
                        help="cosine similarity needed to accept a match")
    args = parser.parse_args()

    detector = FaceDetector(score_threshold=args.score_threshold)
    embedder = Embedder()
    gallery = Gallery.load()
    print(f"gallery: {len(gallery)} people, {len(gallery.embeddings)} reference images"
          + ("" if len(gallery) else ' -- enroll with: python -m src.enroll --name "..."'))
    memory = EncounterMemory(config.MEMORY_PATH)
    fps = FPSCounter()

    try:
        run(args, detector, embedder, gallery, memory, fps)
    finally:
        memory.save()        # also on q, Ctrl-C or a crash
        display.close()


def run(args, detector, embedder, gallery, memory, fps) -> None:
    with Camera(args.source) as cam:
        for frame in cam.frames():
            now = now_local()
            with Stopwatch() as t_detect:
                faces = detector.detect(frame)   # [] when no face: loop below just doesn't run

            # 1. Recognize every face BEFORE drawing anything: drawing changes
            #    the frame's pixels, and a box drawn for one face must not end
            #    up inside the crop of a neighbouring face.
            t_embed_ms = t_match_ms = 0.0
            results = []
            for face in faces:                   # each face is recognized independently
                with Stopwatch() as t_embed:
                    emb = embedder.embed(frame, face)
                with Stopwatch() as t_match:
                    match = identify(emb, gallery, args.threshold)
                t_embed_ms += t_embed.elapsed_ms
                t_match_ms += t_match.elapsed_ms
                results.append((face, match))

            # 2. Memory: called EVERY frame, even with no faces, so people who
            #    left get marked inactive after ABSENCE_GAP_SECONDS.
            seen = [m.person_id for _, m in results if m.known]
            for event in memory.update(seen, now):
                name = gallery.display_name(event.person_id) \
                    if event.person_id in gallery.people else event.person_id
                print(f"{now:%H:%M:%S}  encounter #{event.encounter_number} "
                      f"{event.kind}: {name}", flush=True)
            memory.maybe_save(now)

            # 3. Draw: status panel first, so face labels are never hidden under it.
            display.draw_status(frame, [
                f"FPS: {fps.tick():.1f}",
                f"detect {t_detect.elapsed_ms:.1f} ms, embed {t_embed_ms:.1f} ms, "
                f"match {t_match_ms:.2f} ms",
                f"faces: {len(faces)}   threshold {args.threshold:.3f}",
            ])
            for face, match in results:
                score = match.best_score if match.best_id else None
                details = memory.summary(match.person_id, now) if match.known else []
                display.draw_identity(frame, face, gallery.display_name(match.person_id),
                                      score, match.known, details)
            if display.show(frame) == ord("q"):
                break


if __name__ == "__main__":
    main()
