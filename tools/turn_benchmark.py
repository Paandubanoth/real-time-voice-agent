"""Phase 3 benchmark: ask the running server N spoken questions and measure TTFAB.

A "robot user" streams each question as real-time microphone audio (32 ms chunks,
generated with macOS `say` / espeak-ng), while sending webcam frames of a person
holding a phone (synthetic video). For every answer it measures, on its own clock:

    TTFAB = arrival of the first answer audio byte  -  capture time of the audio chunk
            that confirmed the end of the question (exactly what the browser measures)

Server-side milestones (ASR final, first LLM text, first TTS chunk) come from the
turn.done message. Results go to reports/phase3_benchmark.md.

    python run.py --no-browser --keep-alive          # terminal 1 (needs GEMINI_API_KEY)
    python tools/turn_benchmark.py                   # terminal 2: 25 questions
    python tools/turn_benchmark.py --n 30 --gap 4

First audible playback is NOT measured here (no speaker); it is measured in the
browser and summarised with `python -m backend.evaluation.benchmark`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import websockets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.evaluation.benchmark import describe  # noqa: E402
from backend.evaluation.synthetic_video import default_script, render  # noqa: E402
from backend.streaming.protocol import MediaKind, pack_media, unpack_media  # noqa: E402
from tools.make_test_audio import synth  # noqa: E402

QUESTIONS = [
    "What device am I holding?",
    "What is its purpose?",
    "What can you see right now?",
    "What colour is it?",
    "Is there anything else in the picture?",
    "Can you describe the scene in detail?",
    "Where am I?",
    "What am I doing?",
    "How many objects can you see?",
    "Is the phone turned on?",
    "What was the first thing you saw?",
    "Tell me a fun fact about phones.",
    "Give me a short answer. What am I holding?",
    "What is behind me?",
    "Can you read any text?",
    "Is my hand visible?",
    "What should I use this device for?",
    "Explain how a touchscreen works.",
    "What is the main object?",
    "Has anything changed?",
    "Is it a laptop or a phone?",
    "What shape is it?",
    "Summarise what you have seen so far.",
    "What would you call this object?",
    "Thank you, what did I ask first?",
    "Is the room bright or dark?",
    "Describe my phone in one sentence.",
    "What do people use phones for?",
    "Can you see a bottle?",
    "What am I holding now?",
]
CHUNK = 512
SR = 16_000


def make_audio(questions: list[str]) -> list[np.ndarray]:
    cache = ROOT / "reports" / ".bench_audio"
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    with tempfile.TemporaryDirectory() as d:
        for i, q in enumerate(questions):
            f = cache / f"q{i:02d}.npy"
            if f.is_file() and (cache / f"q{i:02d}.txt").read_text() == q:
                out.append(np.load(f))
                continue
            pcm = synth(q, Path(d))
            np.save(f, pcm)
            (cache / f"q{i:02d}.txt").write_text(q)
            out.append(pcm)
    return out


async def run(url: str, questions: list[str], gap_s: float) -> list[dict]:
    audio = make_audio(questions)
    frames = [cv2.imencode(".jpg", f.image, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
              for f in render(default_script(), fps=4) if f.truth.segment == "hold_tremor"]
    results: list[dict] = []
    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "audio": {"sample_rate": SR}}))
        await ws.send(json.dumps({"type": "chat", "chat_id": f"benchmark-{int(time.time())}"}))
        state: dict = {"end": None, "turns": {}, "done": asyncio.Event()}

        async def receiver():
            async for m in ws:
                now = time.time() * 1000
                if isinstance(m, bytes):
                    p = unpack_media(m)
                    t = state["turns"].setdefault(p.seq, {})
                    if "first_voice" not in t:
                        t["first_voice"] = now
                    t["audio_bytes"] = t.get("audio_bytes", 0) + len(p.payload)
                    continue
                e = json.loads(m)
                kind = e["type"]
                if kind == "vad.speech_end":
                    state["end"] = e
                elif kind == "turn.start":
                    t = state["turns"].setdefault(e["turn"], {})
                    t.update(question=e["question"], end=state["end"], speculative=e["speculative"],
                             image=e["image_attached"], rate=e["sample_rate"])
                elif kind in ("turn.done", "turn.error", "turn.empty", "turn.cancelled"):
                    t = state["turns"].setdefault(e["turn"], {})
                    t["final"] = e
                    t.setdefault("end", state["end"])
                    if kind == "turn.done" and "first_voice" in t and t.get("end"):
                        t["ttfab"] = t["first_voice"] - t["end"]["trigger_client_ts"]
                        await ws.send(json.dumps({
                            "type": "turn.client", "turn": e["turn"], "ttfab_ms": t["ttfab"],
                            "ttfab_from_speech_ms": t["ttfab"] + t["end"]["detection_delay_ms"]}))
                    state["last"] = t
                    state["done"].set()

        rx = asyncio.create_task(receiver())
        seq = vseq = 0
        t0 = time.perf_counter()

        async def stream(pcm: np.ndarray, until_done: bool = False, max_s: float = 30):
            nonlocal seq, vseq
            i = 0
            start = time.perf_counter()
            while True:
                if i < len(pcm):
                    chunk = pcm[i : i + CHUNK]
                    i += CHUNK
                elif until_done and not state["done"].is_set() and time.perf_counter() - start < max_s:
                    chunk = np.zeros(CHUNK, np.int16)
                else:
                    return
                ts = time.time() * 1000
                await ws.send(pack_media(MediaKind.AUDIO, seq, ts, chunk.tobytes()))
                if seq % 8 == 0:  # ~4 fps webcam
                    await ws.send(pack_media(MediaKind.VIDEO, vseq, ts, frames[vseq % len(frames)]))
                    vseq += 1
                seq += 1
                # Real-time pacing against the wall clock (no drift).
                target = t0 + seq * CHUNK / SR
                await asyncio.sleep(max(0.0, target - time.perf_counter()))

        await stream(np.zeros(int(2 * SR), np.int16))  # camera warm-up: first scene description
        for n, (q, pcm) in enumerate(zip(questions, audio), 1):
            state["done"].clear()
            await stream(np.concatenate([pcm, np.zeros(int(0.2 * SR), np.int16)]))
            await stream(np.zeros(0, np.int16), until_done=True)
            last = state.get("last", {})
            fin = last.get("final", {})
            # Let the answer "play" (its audio length) plus a gap before the next question,
            # like a person listening to the reply.
            play_s = last.get("audio_bytes", 0) / 2 / (last.get("rate") or 22050)
            await stream(np.zeros(int((play_s + gap_s) * SR), np.int16))
            rec = {
                "n": n, "asked": q, "heard": last.get("question"), "type": fin.get("type"),
                "ttfab_ms": last.get("ttfab"), "speculative": last.get("speculative"),
                "image": last.get("image"), "answer": fin.get("answer") or fin.get("message"),
                "marks": fin.get("marks", {}), "answer_audio_s": round(play_s, 2),
            }
            results.append(rec)
            tt = f"{rec['ttfab_ms']:.0f} ms" if rec["ttfab_ms"] is not None else "–"
            print(f"[{n:2d}/{len(questions)}] TTFAB {tt:>7}  heard={rec['heard']!r}  -> {str(rec['answer'])[:70]!r}")
        rx.cancel()
        await ws.send(json.dumps({"type": "stop"}))
    return results


def report(results: list[dict], args, health: dict) -> str:
    ok = [r for r in results if r["ttfab_ms"] is not None]
    tt = describe(r["ttfab_ms"] for r in ok)
    mk = lambda k: describe(r["marks"].get(k) for r in ok if r["marks"].get(k) is not None)  # noqa: E731
    exact = sum(1 for r in results if (r["heard"] or "").rstrip("?.").lower() == r["asked"].rstrip("?.").lower())
    under = sum(1 for r in ok if r["ttfab_ms"] < 500)

    def row(name, d):
        if not d:
            return f"| {name} | – | – | – | – | – | – |"
        return f"| {name} | {d['n']} | {d['mean']:.0f} | {d['median']:.0f} | {d['p95']:.0f} | {d['min']:.0f} | {d['max']:.0f} |"

    lines = [
        "# Phase 3 benchmark – time to first audio byte (TTFAB)",
        "",
        f"Generated by `tools/turn_benchmark.py` on {time.strftime('%Y-%m-%d %H:%M')}. All numbers are measured; none are estimated.",
        "",
        "## Conditions",
        "",
        f"* Machine: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}",
        "* Client and server on the same machine (localhost WebSocket); Gemini is reached over the internet.",
        f"* Answer model: `{health.get('llm')}` · speech recognition: `{health.get('asr')}` (local) · voice: `{health.get('tts')}` (local) · vision: `{health.get('vision_model')}`",
        "* Questions: synthetic speech (macOS `say`) streamed in real time as 32 ms microphone chunks, with webcam frames (synthetic person holding a phone) at ~4 fps.",
        f"* {len(results)} questions in one continuous conversation; {args.gap} s pause after each answer finished playing.",
        "* **TTFAB** = first answer audio byte received by the client − capture time of the audio chunk that confirmed the end of the question (both on the client clock). The end of speech is confirmed after 400 ms of silence (`VAD_MIN_SILENCE_MS`); that hangover is *not* included, by convention. The row \"from when the user actually stopped\" includes it.",
        "",
        "## Results",
        "",
        "| Metric (ms) | n | mean | median | p95 | min | max |",
        "|---|---|---|---|---|---|---|",
        row("**TTFAB**", tt),
        row("TTFAB from when the user actually stopped talking (+ ~384 ms hangover)",
            describe(r["ttfab_ms"] + 384 for r in ok)),
        row("Server: final transcript ready (rel. to confirmed end)", mk("asr_final")),
        row("Server: first LLM text", mk("llm_first_token")),
        row("Server: first speakable piece", mk("first_piece")),
        row("Server: first TTS audio chunk", mk("tts_first_chunk")),
        row("Server: first audio sent", mk("first_audio_sent")),
        "",
        "Negative server times = the step finished *before* the end of speech was confirmed (speculative early start).",
        "",
        f"* **TTFAB under 500 ms: {under}/{len(ok)} ({100 * under / max(1, len(ok)):.0f} %)**",
        f"* Answers received: {len(ok)}/{len(results)} · speculative early start used: {sum(1 for r in ok if r['speculative'])}/{len(ok)} · camera image attached: {sum(1 for r in ok if r['image'])}/{len(ok)}",
        f"* Speech recognition: {exact}/{len(results)} questions transcribed exactly (ignoring final punctuation)",
        "",
        "## Every run",
        "",
        "| # | Asked | Heard (ASR) | TTFAB ms | LLM first text ms | Answer |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        t = f"{r['ttfab_ms']:.0f}" if r["ttfab_ms"] is not None else "–"
        lf = r["marks"].get("llm_first_token")
        lines.append(f"| {r['n']} | {r['asked']} | {r['heard'] or '–'} | {t} | {lf if lf is not None else '–'} | "
                     f"{str(r['answer'] or '–').replace('|', '/')[:120]} |")
    lines += [
        "",
        "## Notes",
        "",
        "* The slowest step is the cloud answer model's time to first text (network + model queue); it varies from run to run.",
        "* First audible playback is measured in the browser (not here): see the *First sound* tile and `python -m backend.evaluation.benchmark`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--gap", type=float, default=2.0, help="seconds of silence after each answer finished")
    ap.add_argument("--out", default=str(ROOT / "reports" / "phase3_benchmark.md"))
    args = ap.parse_args()
    import urllib.request

    health = json.load(urllib.request.urlopen(args.url.replace("ws://", "http://").replace("/ws", "/health")))
    if not health.get("llm"):
        sys.exit("The server has no answer model – set GEMINI_API_KEY in .env and restart it.")
    results = asyncio.run(run(args.url, QUESTIONS[: args.n], args.gap))
    text = report(results, args, health)
    Path(args.out).write_text(text)
    ok = [r["ttfab_ms"] for r in results if r["ttfab_ms"] is not None]
    if ok:
        print(f"\nTTFAB median {statistics.median(ok):.0f} ms · p95 {sorted(ok)[round(0.95 * (len(ok) - 1))]:.0f} ms "
              f"· under 500 ms: {sum(v < 500 for v in ok)}/{len(ok)}")
    print(f"Report written to {args.out}")


if __name__ == "__main__":
    main()
