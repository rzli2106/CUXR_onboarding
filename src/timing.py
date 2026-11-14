"""Timing utilities: an FPS counter and a per-stage stopwatch.

Both take an injectable `clock` so tests can drive time deterministically.
These are reused later for per-stage latency (t_detect_ms, t_embed_ms, ...)
in the glasses evaluation log.
"""
from __future__ import annotations

import time
from collections import deque
from typing import Callable

Clock = Callable[[], float]


class FPSCounter:
    """Rolling-average frames per second over the last `window` frames.

    A rolling window (instead of 1 / last-frame-time) smooths out jitter so
    the number on screen is readable, while still reacting within ~1 second
    when performance changes.
    """

    def __init__(self, window: int = 30, clock: Clock = time.perf_counter):
        if window < 1:
            raise ValueError("window must be >= 1")
        self._clock = clock
        # window + 1 timestamps bound `window` frame intervals.
        self._times: deque[float] = deque(maxlen=window + 1)

    def tick(self) -> float:
        """Call once per frame. Returns the current FPS estimate."""
        self._times.append(self._clock())
        return self.fps

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._times) - 1) / elapsed


class Stopwatch:
    """Context manager that measures elapsed wall time in milliseconds.

        with Stopwatch() as sw:
            faces = detector.detect(frame)
        print(sw.elapsed_ms)
    """

    def __init__(self, clock: Clock = time.perf_counter):
        self._clock = clock
        self._start: float | None = None
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "Stopwatch":
        self._start = self._clock()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed_ms = (self._clock() - self._start) * 1000.0
