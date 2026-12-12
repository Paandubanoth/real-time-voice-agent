"""Generate a reproducible speech fixture for VAD tests.

Builds:  1 s silence | utterance 1 | 1.2 s silence | utterance 2 | 1 s silence
as 16 kHz mono 16-bit WAV, so a correct VAD must find exactly 2 segments.

Speech is synthesised with macOS `say` (or `espeak-ng` on Linux), so no
audio files need to be committed.

    python tools/make_test_audio.py            # -> tests/fixtures/speech_sample.wav
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

SR = 16_000
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "speech_sample.wav"
UTTERANCES = ["What device am I holding right now?", "Tell me what you can see on the table."]


def synth(text: str, tmp: Path) -> np.ndarray:
    wav = tmp / "u.wav"
    if shutil.which("say"):
        subprocess.run(["say", "-o", str(wav), "--data-format=LEI16@16000", text], check=True)
    elif shutil.which("espeak-ng"):
        raw = tmp / "raw.wav"
        subprocess.run(["espeak-ng", "-w", str(raw), text], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-ac", "1", "-ar", str(SR), str(wav)],
                       check=True)
    else:
        sys.exit("Need macOS `say` or `espeak-ng` + `ffmpeg` to synthesise speech.")
    with wave.open(str(wav), "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


def build(out: Path = OUT) -> Path:
    silence = lambda s: np.zeros(int(s * SR), np.int16)  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
        parts = [silence(1.0), synth(UTTERANCES[0], Path(d)), silence(1.2), synth(UTTERANCES[1], Path(d)), silence(1.0)]
    pcm = np.concatenate(parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return out


if __name__ == "__main__":
    path = build()
    print(f"wrote {path} ({wave.open(str(path)).getnframes() / SR:.2f} s)")
