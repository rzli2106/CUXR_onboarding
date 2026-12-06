"""Checkpoint 5: does the debouncer count encounters correctly?

Usage (from the project root):
    python -m experiments.checkpoint5_scenarios

Replays scripted timelines at 30 FPS through EncounterMemory -- the encounter
scenarios from the glasses evaluation (spec section 10.3) plus a few edge
cases -- and compares the encounter count with the expected answer. No camera
or models: each frame just says which person was recognized.

Each scenario runs twice: with the real settings (a sighting counts only
after 3 frames within 1 s) and with confirmation off (1 frame), to show what
that rule buys.

Scenarios marked "limit" are expected to fail: a stranger misrecognized
repeatedly looks exactly like a real person arriving, so no time-based rule
can catch it. That error has to be prevented by the recognition threshold.
"""
from datetime import datetime, timedelta

import numpy as np

from src import config
from src.memory import EncounterMemory

FPS = 30
T0 = datetime(2026, 1, 1, 12, 0, 0).astimezone()


def frames(duration_s, visible, misses=0.0, false_frames=(), seed=0):
    """Per-frame booleans: is the subject recognized in this frame?

    visible       list of (start_s, end_s) intervals the subject is in view
    misses        fraction of in-view frames randomly NOT recognized (blur, angle)
    false_frames  times (s) of single-frame misrecognitions while not in view
    """
    rng = np.random.default_rng(seed)
    t = np.arange(round(duration_s * FPS)) / FPS
    seen = np.zeros(len(t), bool)
    for a, b in visible:
        seen |= (t >= a) & (t < b)
    seen &= rng.random(len(t)) >= misses
    for f in false_frames:
        seen[round(f * FPS)] = True
    return seen


# (name, true number of encounters, frame timeline, known limitation?)
SCENARIOS = [
    ("continuous 60 s", 1, frames(60, [(0, 60)]), False),
    ("brief loss 4 s (turns away / blocked)", 1, frames(40, [(0, 20), (24, 40)]), False),
    ("wearer looks away 3 s", 1, frames(30, [(0, 12), (15, 30)]), False),
    ("leave 15 s and return", 2, frames(50, [(0, 20), (35, 50)]), False),
    ("gone just under the gap (9.5 s)", 1, frames(40, [(0, 15), (24.5, 40)]), False),
    ("gone just over the gap (10.5 s)", 2, frames(40, [(0, 15), (25.5, 40)]), False),
    ("patchy recognition (40% of frames missed)", 1, frames(60, [(0, 60)], misses=0.4), False),
    ("nobody there, 1 stray misrecognition", 0, frames(30, [], false_frames=[10]), False),
    ("leave 15 s, 1 stray frame while away", 2,
     frames(50, [(0, 20), (35, 50)], false_frames=[27]), False),
    ("stranger misrecognized 3x within 1 s", 0,
     frames(30, [], false_frames=[10, 10.5, 11]), True),
]


def run(seen, confirm_frames):
    mem = EncounterMemory(confirm_frames=confirm_frames)
    for i, s in enumerate(seen):
        mem.update(["p1"] if s else [], T0 + timedelta(seconds=i / FPS))
    rec = mem.record("p1")
    return rec["encounter_count"] if rec else 0


def main():
    print(f"ABSENCE_GAP_SECONDS={config.ABSENCE_GAP_SECONDS}, "
          f"confirm {config.ENCOUNTER_CONFIRM_FRAMES} frames within "
          f"{config.ENCOUNTER_CONFIRM_WINDOW_S} s, {FPS} FPS\n")
    print(f"{'scenario':<44}{'expected':>9}{'got':>5}{'no confirm':>12}")
    correct = 0
    for name, expected, seen, limit in SCENARIOS:
        got = run(seen, config.ENCOUNTER_CONFIRM_FRAMES)
        raw = run(seen, 1)
        correct += got == expected
        flag = "" if got == expected else ("   (limit)" if limit else "   <-- WRONG")
        print(f"{name:<44}{expected:>9}{got:>5}{raw:>12}{flag}")
    print(f"\n{correct}/{len(SCENARIOS)} scenarios correct "
          f"(the debouncer is not designed to catch the 'limit' cases)")


if __name__ == "__main__":
    main()
