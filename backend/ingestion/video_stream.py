"""Video ingestion: bounded latest-frame-wins queue -> JPEG decode (OpenCV).

Video is lossy by design: if decoding falls behind, the oldest undecoded frame
is dropped, because for a live assistant only the newest view of the scene
matters. Decoding runs in a worker thread.

Phase 2 plugs scene-change detection / visual buffering in via `on_frame`.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Awaitable, Callable

import cv2
import numpy as np

from backend.config import VideoConfig
from backend.evaluation.latency import LatencyStats, mono_ms, now_ms

log = logging.getLogger(__name__)


@dataclass(slots=True)
class VideoFrame:
    seq: int
    client_ts: float  # client capture time, epoch ms
    recv_mono: float  # server monotonic ms at arrival
    image: np.ndarray  # BGR uint8, HxWx3

    @property
    def shape(self) -> tuple[int, int]:
        return self.image.shape[1], self.image.shape[0]  # (width, height)


FrameCallback = Callable[[VideoFrame], Awaitable[None]]


@dataclass
class VideoCounters:
    received: int = 0
    bytes: int = 0
    decoded: int = 0
    dropped: int = 0
    decode_errors: int = 0
    oversized: int = 0
    width: int = 0
    height: int = 0
    last_frame_wall_ms: float = 0.0


class VideoStream:
    def __init__(self, cfg: VideoConfig, stats: LatencyStats, on_frame: FrameCallback | None = None) -> None:
        self.cfg = cfg
        self.stats = stats
        self.on_frame = on_frame
        self.counters = VideoCounters()
        self.latest: VideoFrame | None = None
        self._queue: asyncio.Queue[tuple[int, float, float, bytes]] = asyncio.Queue(maxsize=cfg.queue_max_frames)

    def push(self, payload: bytes, seq: int, client_ts: float) -> None:
        c = self.counters
        c.received += 1
        c.bytes += len(payload)
        if len(payload) > self.cfg.max_frame_bytes:
            c.oversized += 1
            return
        if self._queue.full():
            self._queue.get_nowait()
            c.dropped += 1
        self._queue.put_nowait((seq, client_ts, mono_ms(), payload))

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            seq, client_ts, recv, payload = await self._queue.get()
            start = mono_ms()
            image = await loop.run_in_executor(None, _decode_jpeg, payload)
            self.stats.record("frame_decode_ms", mono_ms() - start)
            if image is None:
                self.counters.decode_errors += 1
                continue
            frame = VideoFrame(seq, client_ts, recv, image)
            self.latest = frame
            c = self.counters
            c.decoded += 1
            c.width, c.height = frame.shape
            c.last_frame_wall_ms = now_ms()
            # Arrival -> decoded, including time spent waiting in the queue.
            self.stats.record("frame_ingest_ms", mono_ms() - recv)
            if self.on_frame is not None:
                try:
                    await self.on_frame(frame)
                except Exception:
                    log.exception("frame listener failed")

    def seconds_since_last_frame(self) -> float | None:
        if not self.counters.last_frame_wall_ms:
            return None
        return (now_ms() - self.counters.last_frame_wall_ms) / 1000.0


def _decode_jpeg(payload: bytes) -> np.ndarray | None:
    buf = np.frombuffer(payload, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)
