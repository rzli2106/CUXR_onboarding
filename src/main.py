"""Live demo entry point. Wires modules together; contains no model/IO logic.

Usage (from the project root):
    python -m src.main                 # default webcam
    python -m src.main --source 1      # another camera index
    python -m src.main --source clip.mp4
Press q to quit.
"""
import argparse

from src import display
from src.camera import Camera
from src.timing import FPSCounter


def main() -> None:
    parser = argparse.ArgumentParser(description="Live face pipeline demo")
    parser.add_argument("--source", default="0", help="camera index or video path")
    args = parser.parse_args()

    fps = FPSCounter()
    with Camera(args.source) as cam:
        for frame in cam.frames():
            display.draw_fps(frame, fps.tick())
            if display.show(frame) == ord("q"):
                break
    display.close()


if __name__ == "__main__":
    main()
