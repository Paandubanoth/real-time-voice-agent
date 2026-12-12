"""Speech recognition (ASR): local, streaming, no API key.

Model: a streaming Zipformer transducer (sherpa-onnx, int8, ~73 MB, English, trained on
LibriSpeech). We tried a smaller 20M-parameter model first: it lost the first words of
many questions ("What device am I holding" -> "I holding"), so it was replaced.
It turns audio into words *while* the user is still speaking, so when the
utterance ends only a few milliseconds of work remain.

    ASRModel      – loaded once per server; owns one worker thread, so decoding
                    never blocks the asyncio event loop.
    Transcriber   – one per utterance:
                      feed(pcm)      every 32 ms chunk during speech (non-blocking)
                      partial()      words so far (live captions)
                      snapshot()     full transcript of everything heard so far, using a
                                     fresh decoder pass – used for the speculative early answer
                      finish()       final transcript once the end of speech is confirmed
"""

from __future__ import annotations

import asyncio
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from backend.config import IntelligenceConfig
from backend.downloads import download

log = logging.getLogger(__name__)

_HF = "https://huggingface.co/csukuangfj/{model}/resolve/main/{file}"
# Some model repos name their files with an extra suffix.
_SUFFIX = {"sherpa-onnx-streaming-zipformer-en-2023-06-26": "-chunk-16-left-128"}
# Silence appended at the end so the model emits the last word. 0.4 s cut the last
# syllable off ("holding" -> "hold"); 0.8 s fixed it in our benchmark questions.
_TAIL_PADDING_S = 0.8
_QUESTION_WORDS = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how", "is", "are", "am", "was", "were",
    "do", "does", "did", "can", "could", "will", "would", "should", "shall", "may", "might", "have", "has",
}


def ensure_asr_model(models_dir: Path, name: str) -> dict[str, Path]:
    d = models_dir / name
    suffix = _SUFFIX.get(name, "")
    files = {k: f"{k}-epoch-99-avg-1{suffix}.int8.onnx" for k in ("encoder", "decoder", "joiner")}
    files["tokens"] = "tokens.txt"
    return {k: download(_HF.format(model=name, file=f), d / f) for k, f in files.items()}


def normalize(text: str) -> str:
    """'WHAT AM I HOLDING' -> 'What am I holding?' (the model outputs upper case, no punctuation)."""
    words = text.strip().lower().split()
    if not words:
        return ""
    words = ["I" if w == "i" else re.sub(r"^i'", "I'", w) for w in words]
    out = " ".join(words)
    out = out[0].upper() + out[1:]
    if words[0] in _QUESTION_WORDS and not out.endswith("?"):
        out += "?"
    return out


class ASRModel:
    def __init__(self, cfg: IntelligenceConfig, models_dir: Path, sample_rate: int = 16_000) -> None:
        import sherpa_onnx

        files = ensure_asr_model(models_dir, cfg.asr_model)
        self.name = cfg.asr_model
        self.sample_rate = sample_rate
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(files["tokens"]),
            encoder=str(files["encoder"]),
            decoder=str(files["decoder"]),
            joiner=str(files["joiner"]),
            num_threads=cfg.asr_threads,
            sample_rate=sample_rate,
            feature_dim=80,
            decoding_method="greedy_search",
        )
        # One thread: decoding calls are serialised in arrival order, and never run on the event loop.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")
        self._padding = np.zeros(int(_TAIL_PADDING_S * sample_rate), dtype=np.float32)

    def transcriber(self) -> "Transcriber":
        return Transcriber(self)

    # --- blocking helpers, only called on the ASR thread ---
    def _decode(self, stream) -> None:
        while self.recognizer.is_ready(stream):
            self.recognizer.decode_stream(stream)

    def transcribe_blocking(self, pcm: np.ndarray) -> str:
        """Whole-utterance transcription (used by tests and the speculative snapshot)."""
        s = self.recognizer.create_stream()
        s.accept_waveform(self.sample_rate, _to_float(pcm))
        s.accept_waveform(self.sample_rate, self._padding)
        s.input_finished()
        self._decode(s)
        return normalize(self.recognizer.get_result(s))


def _to_float(pcm: np.ndarray) -> np.ndarray:
    return pcm.astype(np.float32) / 32768.0 if pcm.dtype == np.int16 else pcm.astype(np.float32)


class Transcriber:
    def __init__(self, model: ASRModel) -> None:
        self.m = model
        self.stream = model.recognizer.create_stream()
        self._audio: list[np.ndarray] = []
        self._finished = False

    def _run(self, fn, *args):
        return asyncio.get_running_loop().run_in_executor(self.m.executor, fn, *args)

    def feed(self, pcm: np.ndarray) -> None:
        """Queue a chunk for decoding. Returns immediately; work happens on the ASR thread in order."""
        if self._finished:
            return
        self._audio.append(pcm)
        fut = self._run(self._accept, _to_float(pcm))
        fut.add_done_callback(_log_failure)

    def _accept(self, x: np.ndarray) -> None:
        self.stream.accept_waveform(self.m.sample_rate, x)
        self.m._decode(self.stream)

    async def partial(self) -> str:
        return await self._run(lambda: normalize(self.m.recognizer.get_result(self.stream)))

    async def snapshot(self) -> str:
        """Transcript of everything heard so far, without ending the live stream."""
        audio = np.concatenate(self._audio) if self._audio else np.zeros(0, np.int16)
        return await self._run(self.m.transcribe_blocking, audio)

    async def finish(self) -> str:
        self._finished = True

        def done() -> str:
            self.stream.accept_waveform(self.m.sample_rate, self.m._padding)
            self.stream.input_finished()
            self.m._decode(self.stream)
            return normalize(self.m.recognizer.get_result(self.stream))

        return await self._run(done)


def _log_failure(fut) -> None:
    if not fut.cancelled() and fut.exception() is not None:
        log.error("ASR decode failed", exc_info=fut.exception())
