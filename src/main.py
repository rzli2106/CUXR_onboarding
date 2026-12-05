"""Live demo entry point. Wires modules together; contains no model/IO logic.

Usage (from the project root):
    python -m src.main                         # default webcam
    python -m src.main --source 1              # another camera index
    python -m src.main --source clip.mp4       # replay a recording
    python -m src.main --score-threshold 0.6   # try a looser detector
Press q to quit.
"""
import argparse

from src import config, display
from src.camera import Camera
from src.detector import FaceDetector
from src.timing import FPSCounter, Stopwatch


def main() -> None:
    parser = argparse.ArgumentParser(description="Live face pipeline demo")
    parser.add_argument("--source", default="0", help="camera index or video path")
    parser.add_argument("--score-threshold", type=float,
                        default=config.DETECTOR_SCORE_THRESHOLD,
                        help="YuNet minimum confidence (default from config)")
    args = parser.parse_args()

    detector = FaceDetector(score_threshold=args.score_threshold)
    fps = FPSCounter()

    with Camera(args.source) as cam:
        for frame in cam.frames():
            with Stopwatch() as t_detect:
                faces = detector.detect(frame)   # [] when no face: nothing special to handle

            display.draw_faces(frame, faces)
            display.draw_status(frame, [
                f"FPS: {fps.tick():.1f}",
                f"detect: {t_detect.elapsed_ms:.1f} ms",
                f"faces: {len(faces)}",
            ])
            if display.show(frame) == ord("q"):
                break
    display.close()


if __name__ == "__main__":
    main()
