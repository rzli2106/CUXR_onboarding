"""Tests for src/timing.py using a fake clock (no real waiting)."""
import pytest

from src.timing import FPSCounter, Stopwatch


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


def test_fps_zero_until_two_frames():
    clock = FakeClock()
    fps = FPSCounter(clock=clock)
    assert fps.fps == 0.0
    assert fps.tick() == 0.0


def test_fps_steady_30():
    clock = FakeClock()
    fps = FPSCounter(window=10, clock=clock)
    for _ in range(20):
        fps.tick()
        clock.advance(1 / 30)
    assert fps.fps == pytest.approx(30.0)


def test_fps_window_forgets_old_frames():
    clock = FakeClock()
    fps = FPSCounter(window=5, clock=clock)
    for _ in range(10):          # slow phase: 10 FPS
        fps.tick()
        clock.advance(0.1)
    for _ in range(10):          # fast phase: 50 FPS
        fps.tick()
        clock.advance(0.02)
    assert fps.fps == pytest.approx(50.0)


def test_stopwatch_ms():
    clock = FakeClock()
    with Stopwatch(clock=clock) as sw:
        clock.advance(0.0125)
    assert sw.elapsed_ms == pytest.approx(12.5)
