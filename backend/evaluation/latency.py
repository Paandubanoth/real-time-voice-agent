"""Lightweight latency / timing statistics.

`LatencyStats` keeps a bounded window of samples per metric and reports
count / mean / p50 / p95 / min / max. Used by every pipeline stage so all
numbers in the UI and reports come from the same code path.
"""

from __future__ import annotations

import time
from collections import deque
from contextlib import contextmanager
from typing import Iterator

import numpy as np


def now_ms() -> float:
    """Wall-clock epoch milliseconds (comparable with browser Date.now())."""
    return time.time() * 1000.0


def mono_ms() -> float:
    """Monotonic milliseconds, for measuring durations inside the server."""
    return time.perf_counter() * 1000.0


class LatencyStats:
    def __init__(self, window: int = 1000) -> None:
        self._metrics: dict[str, deque[float]] = {}
        self._totals: dict[str, int] = {}
        self._window = window

    def record(self, name: str, value_ms: float) -> None:
        if name not in self._metrics:
            self._metrics[name] = deque(maxlen=self._window)
            self._totals[name] = 0
        self._metrics[name].append(value_ms)
        self._totals[name] += 1

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, (time.perf_counter() - start) * 1000.0)

    def summary(self, name: str) -> dict[str, float] | None:
        samples = self._metrics.get(name)
        if not samples:
            return None
        arr = np.fromiter(samples, dtype=np.float64)
        return {
            "count": self._totals[name],
            "mean": round(float(arr.mean()), 3),
            "p50": round(float(np.percentile(arr, 50)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "min": round(float(arr.min()), 3),
            "max": round(float(arr.max()), 3),
        }

    def summaries(self) -> dict[str, dict[str, float]]:
        return {name: s for name in self._metrics if (s := self.summary(name)) is not None}
