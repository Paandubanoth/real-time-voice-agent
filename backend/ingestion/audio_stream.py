"""Audio ingestion: bounded queue -> re-chunking -> Silero VAD -> speech segments.

Producer side (`push`) is called by the WebSocket receive loop and never blocks:
if the consumer falls behind, the oldest chunk is dropped and counted.
Consumer side (`run`) is an asyncio task. Silero inference costs ~0.09 ms per
32 ms chunk on a laptop CPU, which is *less* than the overhead of handing the
work to a thread pool (~0.13 ms measured), so it runs inline. To guarantee the
event loop is never held for long, a backlog is processed in batches of at most
`_MAX_BATCH` chunks (~1.5 ms of CPU) with a yield between batches.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Protocol

import numpy as np

from backend.config import AudioConfig, VADConfig
from backend.evaluation.latency import LatencyStats, mono_ms
from backend.ingestion.vad import SileroModel, VADEvent, VADEventType, VADSegmenter

log = logging.getLogger(__name__)

# Keep this much audio after the detected end so ASR gets the final phoneme tail.
_TAIL_MS = 160
# Max chunks processed before yielding to the event loop.
_MAX_BATCH = 16


@dataclass(slots=True)
class AudioChunk:
    index: int
    pcm: np.ndarray  # int16, exactly chunk_samples long
    client_ts: float  # client capture time (epoch ms) of the packet that completed this chunk
    recv_mono: float  # server monotonic ms when that packet arrived


@dataclass(slots=True)
class SpeechSegment:
    start_ms: float
    end_ms: float
    pcm: np.ndarray  # int16 mono 16 kHz, includes pre-roll and a short tail
    forced: bool = False

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms


@dataclass(slots=True)
class VADNotification:
    """Everything a listener needs about a VAD event, including timing for latency analysis."""

    event: VADEvent
    trigger: AudioChunk
    # Server time from receiving the triggering packet to emitting the event (queue wait + inference).
    server_lag_ms: float
    segment: SpeechSegment | None = None  # only on SPEECH_END


EventCallback = Callable[[VADNotification], Awaitable[None]]


class SpeechListener(Protocol):
    """Receives the user's speech audio as it happens (used by streaming ASR, Phase 3).

    All methods are called from the audio task and must return quickly.
    """

    def speech_started(self, pre_roll: list[np.ndarray], trigger: "AudioChunk | None" = None) -> None: ...
    def speech_chunk(self, pcm: np.ndarray) -> None: ...
    def speech_paused(self, trigger: "AudioChunk") -> None: ...  # silence >= pause_ms, end not yet confirmed
    def speech_resumed(self) -> None: ...  # the user kept talking after a pause


@dataclass
class AudioCounters:
    packets: int = 0
    bytes: int = 0
    chunks_in: int = 0
    chunks_processed: int = 0
    chunks_dropped: int = 0
    segments: int = 0
    seq_gaps: int = 0
    last_prob: float = 0.0
    last_rms: float = 0.0
    speech_chunks: int = field(default=0)


class AudioStream:
    def __init__(
        self,
        model: SileroModel,
        audio_cfg: AudioConfig,
        vad_cfg: VADConfig,
        on_event: EventCallback,
        stats: LatencyStats,
        listener: SpeechListener | None = None,
        pause_ms: float = 160,
    ) -> None:
        self.cfg = audio_cfg
        self.vad = model.new_stream(audio_cfg.sample_rate)
        self.segmenter = VADSegmenter(vad_cfg, audio_cfg.chunk_ms)
        self.on_event = on_event
        self.stats = stats
        self.counters = AudioCounters()
        self.listener = listener
        self.pause_ms = pause_ms
        self._paused = False

        self._queue: asyncio.Queue[AudioChunk] = asyncio.Queue(maxsize=audio_cfg.queue_max_chunks)
        self._remainder = np.zeros(0, dtype=np.int16)
        self._odd_byte = b""
        self._next_index = 0
        self._last_seq: int | None = None

        pre_roll_chunks = round((vad_cfg.pre_roll_ms + vad_cfg.min_speech_ms) / audio_cfg.chunk_ms)
        self._ring: deque[AudioChunk] = deque(maxlen=max(1, pre_roll_chunks))
        self._segment: list[AudioChunk] | None = None

    # ------------------------------------------------------------------ producer
    def push(self, payload: bytes, seq: int, client_ts: float) -> None:
        """Called from the WebSocket receive loop. Never blocks."""
        recv = mono_ms()
        c = self.counters
        c.packets += 1
        c.bytes += len(payload)
        if self._last_seq is not None and seq != (self._last_seq + 1) & 0xFFFFFFFF:
            c.seq_gaps += 1
        self._last_seq = seq

        data = self._odd_byte + payload
        if len(data) % 2:
            self._odd_byte, data = data[-1:], data[:-1]
        else:
            self._odd_byte = b""
        samples = np.frombuffer(data, dtype="<i2")
        if self._remainder.size:
            samples = np.concatenate([self._remainder, samples])

        n = self.cfg.chunk_samples
        full = samples.size // n
        for k in range(full):
            chunk = AudioChunk(self._next_index, samples[k * n : (k + 1) * n].copy(), client_ts, recv)
            self._next_index += 1
            self._enqueue(chunk)
        self._remainder = samples[full * n :].copy()

    def _enqueue(self, chunk: AudioChunk) -> None:
        self.counters.chunks_in += 1
        if self._queue.full():
            # Drop the oldest so latency stays bounded; the VAD sees a small gap.
            self._queue.get_nowait()
            self.counters.chunks_dropped += 1
        self._queue.put_nowait(chunk)

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    # ------------------------------------------------------------------ consumer
    async def run(self) -> None:
        while True:
            chunk = await self._queue.get()
            processed = 0
            while True:
                start = mono_ms()
                prob = self.vad(chunk.pcm.astype(np.float32) / 32768.0)
                self.stats.record("vad_infer_ms", mono_ms() - start)
                await self._handle(chunk, prob)
                processed += 1
                if self._queue.empty():
                    break
                if processed % _MAX_BATCH == 0:
                    await asyncio.sleep(0)  # let networking run during a catch-up burst
                chunk = self._queue.get_nowait()

    async def _handle(self, chunk: AudioChunk, prob: float) -> None:
        c = self.counters
        c.chunks_processed += 1
        c.last_prob = prob
        c.last_rms = float(np.sqrt(np.mean((chunk.pcm.astype(np.float32) / 32768.0) ** 2)))
        if self.segmenter.in_speech:
            c.speech_chunks += 1

        self._ring.append(chunk)
        in_segment = self._segment is not None
        if in_segment:
            self._segment.append(chunk)

        event = self.segmenter.process(prob)
        if in_segment and self.listener is not None:
            self._notify(self.listener.speech_chunk, chunk.pcm)
        if event is not None:
            await self._emit(event, chunk)
        self._track_pause(chunk)

    def _track_pause(self, chunk: AudioChunk) -> None:
        if self.listener is None:
            return
        if not self.segmenter.in_speech:
            self._paused = False
            return
        silent = self.segmenter.silence_ms
        if not self._paused and silent >= self.pause_ms:
            self._paused = True
            self._notify(self.listener.speech_paused, chunk)
        elif self._paused and silent == 0:
            self._paused = False
            self._notify(self.listener.speech_resumed)

    @staticmethod
    def _notify(fn, *args) -> None:
        try:
            fn(*args)
        except Exception:  # a listener bug must not kill audio ingestion
            log.exception("speech listener failed")

    async def _emit(self, event: VADEvent, trigger: AudioChunk) -> None:
        segment = None
        if event.type is VADEventType.SPEECH_START:
            first = round(event.boundary_ms / self.cfg.chunk_ms)
            pre_roll = round(self.segmenter.cfg.pre_roll_ms / self.cfg.chunk_ms)
            self._segment = [ch for ch in self._ring if ch.index >= first - pre_roll]
            if self.listener is not None:
                self._notify(self.listener.speech_started, [ch.pcm for ch in self._segment], trigger)
        else:
            segment = self._close_segment(event)
        lag = mono_ms() - trigger.recv_mono
        self.stats.record(f"vad_{event.type.value}_server_lag_ms", lag)
        try:
            await self.on_event(VADNotification(event, trigger, lag, segment))
        except Exception:  # a listener bug must not kill audio ingestion
            log.exception("VAD event listener failed")

    def _close_segment(self, event: VADEvent) -> SpeechSegment:
        chunks = self._segment or []
        self._segment = None
        last = (event.boundary_ms + _TAIL_MS) / self.cfg.chunk_ms
        kept = [ch.pcm for ch in chunks if ch.index < last]
        pcm = np.concatenate(kept) if kept else np.zeros(0, dtype=np.int16)
        self.counters.segments += 1
        return SpeechSegment(event.start_ms or 0.0, event.boundary_ms, pcm, event.forced)

    async def flush(self) -> None:
        """Close an open segment, e.g. on disconnect."""
        event = self.segmenter.flush()
        if event is not None and self._ring:
            await self._emit(event, self._ring[-1])
