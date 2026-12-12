"""Voice Activity Detection.

Two parts, kept separate so the decision logic is testable without the model:

* `SileroVAD`    – runs the Silero VAD v5 ONNX model on 512-sample chunks and
                   returns a speech probability. One ONNX session is shared by
                   all connections; each connection owns its own recurrent state.
* `VADSegmenter` – a hysteresis state machine that turns the per-chunk
                   probability stream into SPEECH_START / SPEECH_END events.

Timing convention: all times are "stream ms" = sample_index / 16 kHz, i.e. the
position inside the audio the client sent. They do not depend on network jitter.
"""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import onnxruntime as ort

from backend.config import VADConfig

log = logging.getLogger(__name__)

SILERO_ONNX_URL = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
_CONTEXT_SAMPLES = 64  # Silero v5 prepends the last 64 samples of the previous chunk at 16 kHz.


def ensure_model(path: Path) -> Path:
    """Download the Silero ONNX model on first run if it is missing."""
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading Silero VAD model to %s", path)
    tmp = path.with_suffix(".part")
    # Use certifi's CA bundle: python.org builds on macOS ship without trusted certificates.
    import ssl

    import certifi

    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(SILERO_ONNX_URL, context=ctx, timeout=60) as r, open(tmp, "wb") as f:
        f.write(r.read())
    tmp.replace(path)
    return path


class SileroModel:
    """Process-wide ONNX session (thread-safe for concurrent `run` calls)."""

    def __init__(self, model_path: Path) -> None:
        opts = ort.SessionOptions()
        # Each call is tiny; extra intra-op threads only add scheduling overhead.
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(ensure_model(model_path)), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def new_stream(self, sample_rate: int = 16_000) -> "SileroVAD":
        return SileroVAD(self.session, sample_rate)


class SileroVAD:
    """Per-connection streaming VAD (holds the recurrent state and audio context)."""

    def __init__(self, session: ort.InferenceSession, sample_rate: int = 16_000) -> None:
        if sample_rate != 16_000:
            raise ValueError("Only 16 kHz is supported")
        self._session = session
        self._sr = np.array(sample_rate, dtype=np.int64)
        self.chunk_samples = 512
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT_SAMPLES), dtype=np.float32)

    def __call__(self, chunk: np.ndarray) -> float:
        """chunk: float32 mono in [-1, 1], exactly 512 samples. Returns P(speech)."""
        if chunk.shape[-1] != self.chunk_samples:
            raise ValueError(f"expected {self.chunk_samples} samples, got {chunk.shape[-1]}")
        x = np.concatenate([self._context, chunk.reshape(1, -1).astype(np.float32, copy=False)], axis=1)
        out, self._state = self._session.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = x[:, -_CONTEXT_SAMPLES:]
        return float(out[0, 0])


class VADEventType(str, Enum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"


@dataclass(slots=True)
class VADEvent:
    type: VADEventType
    # Stream-time of the speech boundary itself (when the user actually started/stopped).
    boundary_ms: float
    # Stream-time at which the boundary was *confirmed* (end of the chunk that triggered it).
    # confirmed_ms - boundary_ms is the algorithmic delay (min_speech / min_silence hangover).
    confirmed_ms: float
    # Index of the chunk that triggered the event.
    chunk_index: int
    # For SPEECH_END: start of the segment and why it ended.
    start_ms: float | None = None
    forced: bool = False

    @property
    def detection_delay_ms(self) -> float:
        return self.confirmed_ms - self.boundary_ms


class VADSegmenter:
    """Hysteresis state machine over per-chunk speech probabilities.

    SILENCE -> SPEECH  when `min_speech_ms` of consecutive chunks have p >= threshold.
    SPEECH  -> SILENCE when `min_silence_ms` of consecutive chunks have p < neg_threshold,
                       or when the segment exceeds `max_speech_s` (forced split).
    Chunks with neg_threshold <= p < threshold while in SPEECH neither extend nor
    break the silence run (standard Silero-style hysteresis).
    """

    def __init__(self, cfg: VADConfig, chunk_ms: float) -> None:
        self.cfg = cfg
        self.chunk_ms = chunk_ms
        self._min_speech_chunks = max(1, round(cfg.min_speech_ms / chunk_ms))
        self._min_silence_chunks = max(1, round(cfg.min_silence_ms / chunk_ms))
        self._max_speech_chunks = max(1, int(cfg.max_speech_s * 1000 / chunk_ms))
        self.reset()

    def reset(self) -> None:
        self.in_speech = False
        self._speech_run = 0
        self._silence_run = 0
        self._start_chunk = 0
        self._chunk_index = -1

    def process(self, prob: float) -> VADEvent | None:
        self._chunk_index += 1
        i = self._chunk_index
        chunk_end_ms = (i + 1) * self.chunk_ms

        if not self.in_speech:
            if prob >= self.cfg.threshold:
                self._speech_run += 1
                if self._speech_run >= self._min_speech_chunks:
                    self.in_speech = True
                    self._silence_run = 0
                    self._start_chunk = i - self._speech_run + 1
                    self._speech_run = 0
                    return VADEvent(
                        VADEventType.SPEECH_START,
                        boundary_ms=self._start_chunk * self.chunk_ms,
                        confirmed_ms=chunk_end_ms,
                        chunk_index=i,
                    )
            else:
                self._speech_run = 0
            return None

        # In speech.
        if prob < self.cfg.neg_threshold:
            self._silence_run += 1
        elif prob >= self.cfg.threshold:
            self._silence_run = 0

        if self._silence_run >= self._min_silence_chunks:
            end_chunk = i - self._silence_run + 1  # first silent chunk
            return self._end(end_chunk * self.chunk_ms, chunk_end_ms, i, forced=False)
        if i - self._start_chunk + 1 >= self._max_speech_chunks:
            return self._end(chunk_end_ms, chunk_end_ms, i, forced=True)
        return None

    def flush(self) -> VADEvent | None:
        """Close an open segment (e.g. client disconnected mid-utterance)."""
        if not self.in_speech:
            return None
        end_ms = (self._chunk_index + 1) * self.chunk_ms
        return self._end(end_ms, end_ms, self._chunk_index, forced=True)

    def _end(self, boundary_ms: float, confirmed_ms: float, i: int, forced: bool) -> VADEvent:
        event = VADEvent(
            VADEventType.SPEECH_END,
            boundary_ms=boundary_ms,
            confirmed_ms=confirmed_ms,
            chunk_index=i,
            start_ms=self._start_chunk * self.chunk_ms,
            forced=forced,
        )
        self.in_speech = False
        self._silence_run = 0
        self._speech_run = 0
        return event
