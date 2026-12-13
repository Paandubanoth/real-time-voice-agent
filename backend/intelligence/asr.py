"""Speech recognition (ASR): local, streaming, no API key.

Two models work together:

  * LIVE CAPTIONS – a streaming Zipformer transducer turns audio into words while you
    speak (cheap, but weak on accents: "Sri Lanka" -> "she lanca").
  * FINAL TRANSCRIPT – a more accurate non-streaming model (default: NVIDIA Parakeet
    TDT 0.6B v2, int8) transcribes the whole utterance in ~85 ms when you pause. This is
    the text the answer model receives. Measured on 42 Indian-English test questions with
    noise: word error rate 15.3 % (Zipformer) -> ~6 % (Parakeet / Whisper base).

Streaming model details: a Zipformer transducer (sherpa-onnx, int8, ~73 MB, English, trained on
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


# Accurate non-streaming models for the final transcript (sherpa-onnx, int8).
FINAL_MODELS: dict[str, dict] = {
    "parakeet": {"repo": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8", "kind": "transducer",
                 "files": {"encoder": "encoder.int8.onnx", "decoder": "decoder.int8.onnx",
                           "joiner": "joiner.int8.onnx", "tokens": "tokens.txt"}},
    "whisper-base": {"repo": "sherpa-onnx-whisper-base.en", "kind": "whisper",
                     "files": {"encoder": "base.en-encoder.int8.onnx", "decoder": "base.en-decoder.int8.onnx",
                               "tokens": "base.en-tokens.txt"}},
    "moonshine-base": {"repo": "sherpa-onnx-moonshine-base-en-int8", "kind": "moonshine",
                       "files": {"preprocessor": "preprocess.onnx", "encoder": "encode.int8.onnx",
                                 "uncached_decoder": "uncached_decode.int8.onnx",
                                 "cached_decoder": "cached_decode.int8.onnx", "tokens": "tokens.txt"}},
}
_EDGE_PAD_S = 0.3  # silence around the utterance for the final model


def load_final_recognizer(models_dir: Path, name: str, threads: int = 4):
    """Download (first run) and load the accurate final-transcript model; None if disabled."""
    import sherpa_onnx

    spec = FINAL_MODELS.get(name)
    if spec is None:
        return None
    d = models_dir / spec["repo"]
    f = {k: str(download(_HF.format(model=spec["repo"], file=v), d / v)) for k, v in spec["files"].items()}
    if spec["kind"] == "transducer":
        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=f["encoder"], decoder=f["decoder"], joiner=f["joiner"], tokens=f["tokens"],
            model_type="nemo_transducer", num_threads=threads)
    if spec["kind"] == "whisper":
        return sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=f["encoder"], decoder=f["decoder"], tokens=f["tokens"], language="en", task="transcribe",
            num_threads=threads)
    return sherpa_onnx.OfflineRecognizer.from_moonshine(
        preprocessor=f["preprocessor"], encoder=f["encoder"], uncached_decoder=f["uncached_decoder"],
        cached_decoder=f["cached_decoder"], tokens=f["tokens"], num_threads=threads)


def tidy(text: str) -> str:
    """Clean a transcript: upper-case model output is normalised; cased text keeps its capitals."""
    text = " ".join(text.split())
    if not text:
        return ""
    if text.upper() == text:
        return normalize(text)
    return text[0].upper() + text[1:]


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
        self.sample_rate = sample_rate
        self.final = load_final_recognizer(models_dir, cfg.asr_final_model) if cfg.asr_final_model != "none" else None
        self.final_name = cfg.asr_final_model if self.final is not None else None
        self.name = f"{cfg.asr_model} (captions) + {self.final_name} (final)" if self.final else cfg.asr_model
        self._edge = np.zeros(int(_EDGE_PAD_S * sample_rate), dtype=np.float32)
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

    def transcribe_final_blocking(self, pcm: np.ndarray) -> str:
        """The accurate transcript of a whole utterance (falls back to the streaming model)."""
        if self.final is None:
            return self.transcribe_blocking(pcm)
        s = self.final.create_stream()
        s.accept_waveform(self.sample_rate, np.concatenate([self._edge, _to_float(pcm), self._edge]))
        self.final.decode_stream(s)
        return tidy(s.result.text)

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
        """Accurate transcript of everything heard so far (used for the early answer)."""
        audio = np.concatenate(self._audio) if self._audio else np.zeros(0, np.int16)
        return await self._run(self.m.transcribe_final_blocking, audio)

    async def finish(self) -> str:
        self._finished = True
        if self.m.final is not None:
            audio = np.concatenate(self._audio) if self._audio else np.zeros(0, np.int16)
            return await self._run(self.m.transcribe_final_blocking, audio)

        def done() -> str:
            self.stream.accept_waveform(self.m.sample_rate, self.m._padding)
            self.stream.input_finished()
            self.m._decode(self.stream)
            return normalize(self.m.recognizer.get_result(self.stream))

        return await self._run(done)


def _log_failure(fut) -> None:
    if not fut.cancelled() and fut.exception() is not None:
        log.error("ASR decode failed", exc_info=fut.exception())
