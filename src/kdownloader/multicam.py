"""Multicam Buddy: choose which camera to show when, from the sound each camera hears.

Whoever is talking is louder in the camera that is nearest to them. Each camera's loudness is compared
with its own loud moments (cameras differ in gain), and the picture follows the loudest one, without
cutting too often or staying on one shot too long. Nothing leaves the computer.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

DT = 0.1                    # seconds per step of the analysis
SMOOTH = 5                  # steps averaged together (half a second)
MARGIN = 3.0                # dB another camera must be louder by before we cut to it
QUIET = -20.0               # dB below a camera's loud moments: nobody is talking
QUIET_STEPS = 20            # how long that lasts before cutting to the wide shot
HOLD_STEPS = 8              # a new voice must carry on this long, so a "mm-hm" doesn't cut away
LEAD_STEPS = 3              # the cut lands this long after the new voice starts, like an editor's would

STYLES = ("speaker", "rhythm")


@dataclass
class Piece:
    """A stretch of one camera's sound placed on the timeline."""
    at: float               # where it starts on the timeline, seconds
    tin: float              # where in the file the stretch begins, seconds
    length: float
    sound: object           # mono samples


@dataclass
class Camera:
    name: str
    pieces: List[Piece] = field(default_factory=list)


@dataclass
class Shot:
    start: float
    end: float
    camera: int             # index into the cameras


def pace_to_lengths(pace: float) -> Tuple[float, float]:
    """0 = calm (long shots) .. 1 = fast: the shortest and longest a shot may be, in seconds."""
    pace = min(1.0, max(0.0, pace))
    return 9.0 - 7.0 * pace, 40.0 - 30.0 * pace


def _scores(cameras: List[Camera], rate: int, first: float, steps: int):
    """For every camera and step: how loud it is compared with its own usual level, and whether it exists."""
    import numpy as np
    block = int(rate * DT)
    score = np.full((len(cameras), steps), -40.0)
    here = np.zeros((len(cameras), steps), dtype=bool)
    for c, camera in enumerate(cameras):
        level = np.full(steps, np.nan)
        for piece in camera.pieces:
            sound = piece.sound[int(piece.tin * rate): int((piece.tin + piece.length) * rate)]
            count = len(sound) // block
            if count < 1:
                continue
            rms = np.sqrt(np.mean(np.square(sound[:count * block].reshape(count, block)), axis=1))
            start = int(round((piece.at - first) / DT))
            lo, hi = max(0, start), min(steps, start + count)
            if hi > lo:
                level[lo:hi] = 20 * np.log10(rms[lo - start: hi - start] + 1e-5)
        known = ~np.isnan(level)
        if known.any():
            values = level[known]
            # a camera's loud moments are its own speaker talking: measure against those
            relative = np.where(known, level - float(np.percentile(values, 85)), -40.0)
            smooth = np.convolve(relative, np.ones(SMOOTH) / SMOOTH, mode="same")
            score[c] = np.where(known, smooth, -40.0)
        here[c] = known
    return score, here


def _follow(score, here, min_steps: int, max_steps: int, wide: Optional[int]) -> List[Tuple[int, int, int]]:
    cameras, steps = score.shape
    shots: List[Tuple[int, int, int]] = []
    current, began, quiet = -1, 0, 0
    challenger, since = -1, 0               # who has started talking instead, and when
    rng = random.Random(11)
    limit = max_steps

    def close(at: int) -> None:
        if current >= 0 and at > began:
            shots.append((began, at, current))

    for t in range(steps):
        present = [c for c in range(cameras) if here[c, t]]
        if not present:
            close(t)
            current, challenger = -1, -1
            continue
        voices = [c for c in present if c != wide] or present       # the wide shot is for quiet moments
        best = max(voices, key=lambda c: score[c, t])
        talking = score[best, t] > QUIET
        quiet = 0 if talking else quiet + 1
        louder = (talking and current in present and best != current
                  and (current == wide or score[best, t] - score[current, t] > MARGIN))
        if not louder:
            challenger = -1
        elif best != challenger:
            challenger, since = best, t
        choice, at = None, t
        if current < 0:
            choice = wide if wide in present and not talking else best
        elif current not in present:
            choice = best
        elif t - began >= min_steps:
            if wide in present and current != wide and quiet >= QUIET_STEPS:
                choice = wide
            elif louder and t - since + 1 >= HOLD_STEPS:
                choice = challenger
                at = min(t, max(since + LEAD_STEPS, began + min_steps))
            # a long shot is broken at a breath, not in the middle of a word
            elif t - began >= limit and (not talking or score[current, t] < -8 or t - began >= limit * 1.3):
                others = [c for c in voices if c != current] or [c for c in present if c != current]
                if others:
                    choice = max(others, key=lambda c: score[c, t])
        if choice is not None and choice != current:
            close(at)
            current, began, challenger = choice, at, -1
            limit = max(min_steps, int(max_steps * rng.uniform(0.75, 1.15)))   # not like clockwork
    close(steps)
    return shots


def _rhythm(here, min_steps: int, max_steps: int) -> List[Tuple[int, int, int]]:
    cameras, steps = here.shape
    rng = random.Random(7)
    shots, t, current = [], 0, -1
    while t < steps:
        present = [c for c in range(cameras) if here[c, t]]
        if not present:
            t += 1
            current = -1
            continue
        length = rng.randint(min_steps, max(min_steps, max_steps))
        # next camera after the current one, so every camera gets its turn
        order = sorted(present, key=lambda c: (c <= current, c))
        choice = order[0]
        run = 1
        while t + run < steps and here[choice, t + run] and run < length:
            run += 1
        shots.append((t, t + run, choice))
        t, current = t + run, choice
    return shots


def edit(cameras: List[Camera], rate: int, fps: float, style: str = "speaker", pace: float = 0.5,
         wide: Optional[int] = None) -> List[Shot]:
    """The shots of the finished edit, in timeline seconds. Cut points sit on whole frames."""
    pieces = [p for c in cameras for p in c.pieces]
    if len(cameras) < 2 or not pieces:
        return []
    first = min(p.at for p in pieces)
    steps = int(round((max(p.at + p.length for p in pieces) - first) / DT))
    score, here = _scores(cameras, rate, first, steps)
    low, high = pace_to_lengths(pace)
    min_steps, max_steps = max(1, int(round(low / DT))), max(1, int(round(high / DT)))
    raw = _rhythm(here, min_steps, max_steps) if style == "rhythm" else _follow(score, here, min_steps, max_steps, wide)

    merged: List[List[int]] = []
    for a, b, c in raw:
        if merged and merged[-1][2] == c and merged[-1][1] == a:
            merged[-1][1] = b
        else:
            merged.append([a, b, c])
    frame = lambda s: round((first + s * DT) * fps) / fps  # noqa: E731
    shots = []
    for a, b, c in merged:
        start, end = frame(a), frame(b)
        if end - start >= 1 / fps - 1e-9:
            shots.append(Shot(start, end, c))
    return shots
