"""Speech synthesis (TTS): local Piper voice (ONNX), no API key.

The answer arrives from the LLM piece by piece. Each piece (a sentence, or for
the very first piece a clause) is synthesised as soon as it is complete, cut
into short audio chunks (~200 ms) and streamed to the browser, while the LLM
keeps generating the next piece.

Measured on an M-series MacBook (lessac-medium voice, 22.05 kHz):
a 29-character sentence takes ~40 ms to synthesise into ~1.4 s of audio.
"""

from __future__ import annotations

import asyncio
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import AsyncIterator

import numpy as np

from backend.config import IntelligenceConfig
from backend.downloads import download

log = logging.getLogger(__name__)

_HF = "https://huggingface.co/rhasspy/piper-voices/resolve/main/{lang}/{locale}/{speaker}/{quality}/{voice}{ext}"


def ensure_voice(models_dir: Path, voice: str) -> Path:
    """voice = '<locale>-<speaker>-<quality>', e.g. en_US-lessac-medium."""
    locale, speaker, quality = voice.split("-", 2)
    d = models_dir / "piper"
    for ext in (".onnx", ".onnx.json"):
        url = _HF.format(lang=locale.split("_")[0], locale=locale, speaker=speaker, quality=quality, voice=voice, ext=ext)
        download(url, d / f"{voice}{ext}")
    return d / f"{voice}.onnx"


def clean_for_speech(text: str) -> str:
    """Remove markdown and symbols that a voice would read out literally."""
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)  # [label](url) -> label
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    return re.sub(r"\s+", " ", text).strip()


class TTSEngine:
    def __init__(self, cfg: IntelligenceConfig, models_dir: Path) -> None:
        from piper_tts import PiperVoice

        path = ensure_voice(models_dir, cfg.tts_voice)
        self.voice = PiperVoice.load(path)
        self.name = f"piper:{cfg.tts_voice}"
        self.sample_rate = int(self.voice.config.sample_rate)
        self.chunk_samples = int(self.sample_rate * cfg.tts_chunk_ms / 1000)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
        self._synth_blocking("Ready.")  # warm-up: the first call is ~10x slower

    def _synth_blocking(self, text: str) -> np.ndarray:
        parts = [c.audio_int16_array for c in self.voice.synthesize(text)]
        return np.concatenate(parts) if parts else np.zeros(0, np.int16)

    async def synthesize(self, text: str) -> np.ndarray:
        """int16 mono PCM at `sample_rate` for one piece of text (runs on the TTS thread)."""
        text = clean_for_speech(text)
        if not text:
            return np.zeros(0, np.int16)
        return await asyncio.get_running_loop().run_in_executor(self.executor, self._synth_blocking, text)

    async def stream(self, text: str) -> AsyncIterator[np.ndarray]:
        """Synthesise one piece and yield it as short chunks (first chunk smallest = earliest playback)."""
        pcm = await self.synthesize(text)
        n = self.chunk_samples
        for i in range(0, len(pcm), n):
            yield pcm[i : i + n]
