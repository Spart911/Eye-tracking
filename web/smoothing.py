from collections import deque

import numpy as np


class EmaPoint2D:
    def __init__(self, alpha: float = 0.25):
        self.alpha = alpha
        self._value: np.ndarray | None = None

    def reset(self):
        self._value = None

    def update(self, x: float, y: float) -> tuple[float, float]:
        point = np.array([x, y], dtype=np.float32)
        if self._value is None:
            self._value = point
        else:
            self._value = self.alpha * point + (1.0 - self.alpha) * self._value
        return float(self._value[0]), float(self._value[1])


class MovementStabilizer:
    def __init__(self, hold_frames: int = 8):
        self.hold_frames = hold_frames
        self._current: str | None = None
        self._candidate: str | None = None
        self._candidate_count = 0

    def reset(self):
        self._current = None
        self._candidate = None
        self._candidate_count = 0

    def update(self, movement: str) -> str:
        if self._current is None:
            self._current = movement
            return movement

        if movement == self._current:
            self._candidate = None
            self._candidate_count = 0
            return self._current

        if movement == self._candidate:
            self._candidate_count += 1
        else:
            self._candidate = movement
            self._candidate_count = 1

        if self._candidate_count >= self.hold_frames:
            self._current = self._candidate
            self._candidate = None
            self._candidate_count = 0

        return self._current


class GazeTrail:
    def __init__(self, maxlen: int = 24):
        self._points: deque[tuple[float, float]] = deque(maxlen=maxlen)

    def reset(self):
        self._points.clear()

    def push(self, x: float, y: float):
        self._points.append((x, y))

    def as_list(self) -> list[tuple[float, float]]:
        return list(self._points)
