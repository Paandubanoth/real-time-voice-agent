"""Phase 4 benchmark: interrupt the assistant N times and measure cancellation.

A "robot user" (real-time 32 ms microphone chunks, synthetic speech from macOS
`say` / espeak-ng, webcam frames of a person holding a phone) repeats:

    1. asks a question that needs a LONG answer
    2. waits until the answer audio is arriving, listens ~1.2 s
    3. talks over it: "Stop. Give me only the short answer."
    4. measures, on its own clock (like the browser does):
         stop_ms   = "barge_in" message received (the robot stops its audio at that moment)
                     - capture time of the audio chunk that confirmed the interruption speech
         stale     = voice chunks of the interrupted answer received AFTER the barge_in message
       and from the server: generation_cancel_ms (LLM + TTS tasks finished cancelling)
    5. waits for the short answer and lets it "play"

Results go to reports/phase4_bargein_benchmark.md.

    python run.py --no-browser --keep-alive        # terminal 1 (needs GEMINI_API_KEY)
    python tools/bargein_benchmark.py              # terminal 2: 20 interruptions
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import sys
import tempfile
import time
import urllib.request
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

SR, CHUNK = 16_000, 512
LONG_QUESTIONS = [
    "Tell me a long story about the history of mobile phones.",
    "Explain in detail how a smartphone camera works.",
    "Describe everything you can see in as much detail as possible.",
    "Give me a long list of the things people use phones for, and explain each one.",
]
INTERRUPTION = "Stop. Give me only the short answer."


def clip(text: str) -> np.ndarray:
    cache = ROOT / "reports" / ".bench_audio"
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"{hashlib.sha1(text.encode()).hexdigest()[:12]}.npy"
    if f.is_file():
        return np.load(f)
    with tempfile.TemporaryDirectory() as d:
        pcm = synth(text, Path(d))
    np.save(f, pcm)
    return pcm


async def run(url: str, n: int, listen_s: float) -> list[dict]:
    longs = [clip(q) for q in LONG_QUESTIONS]
    stop_clip = clip(INTERRUPTION)
    frames = [cv2.imencode(".jpg", f.image, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
              for f in render(default_script(), fps=4) if f.truth.segment == "hold_tremor"]
    results = []
    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "audio": {"sample_rate": SR}}))
        await ws.send(json.dumps({"type": "chat", "chat_id": f"bargein-benchmark-{int(time.time())}"}))
        st: dict = {"turns": {}, "barges": {}, "starts": [], "done": [], "speech_start": None, "end": None}

        async def receiver():
            async for m in ws:
                now = time.time() * 1000
                if isinstance(m, bytes):
                    p = unpack_media(m)
                    t = st["turns"].setdefault(p.seq, {"voice": 0, "after_barge": 0})
                    t["voice"] += 1
                    t.setdefault("first_voice", now)
                    t["bytes"] = t.get("bytes", 0) + len(p.payload)
                    if p.seq in st["barges"]:
                        t["after_barge"] += 1  # stale audio – must stay 0
                    continue
                e = json.loads(m)
                k = e["type"]
                if k == "vad.speech_start":
                    st["speech_start"] = e
                elif k == "vad.speech_end":
                    st["end"] = e
                elif k == "turn.start":
                    st["turns"].setdefault(e["turn"], {"voice": 0, "after_barge": 0}).update(
                        question=e["question"], end=st["end"], rate=e["sample_rate"])
                    st["starts"].append(e["turn"])
                elif k == "barge_in":
                    b = {"arrived": now, "msg": e}
                    if e.get("trigger_client_ts"):
                        b["stop_ms"] = now - e["trigger_client_ts"]
                        await ws.send(json.dumps({"type": "barge_in.client", "turn": e["turn"],
                                                  "stop_ms": b["stop_ms"], "stale_chunks_ignored": 0}))
                    st["barges"][e["turn"]] = b
                elif k == "barge_in.done":
                    st["barges"].setdefault(e["turn"], {})["cancel_ms"] = e["generation_cancel_ms"]
                    st["barges"][e["turn"]]["purged"] = e.get("purged_chunks")
                elif k in ("turn.done", "turn.error", "turn.cancelled", "turn.empty"):
                    t = st["turns"].setdefault(e["turn"], {"voice": 0, "after_barge": 0})
                    t["final"] = e
                    if k == "turn.done":
                        st["done"].append(e["turn"])
                        if "first_voice" in t and t.get("end"):
                            ttfab = t["first_voice"] - t["end"]["trigger_client_ts"]
                            t["ttfab"] = ttfab
                            await ws.send(json.dumps({"type": "turn.client", "turn": e["turn"], "ttfab_ms": ttfab}))

        rx = asyncio.create_task(receiver())
        seq = vseq = 0
        t0 = time.perf_counter()

        async def send_chunk(chunk: np.ndarray):
            nonlocal seq, vseq
            ts = time.time() * 1000
            await ws.send(pack_media(MediaKind.AUDIO, seq, ts, chunk.tobytes()))
            if seq % 8 == 0:
                await ws.send(pack_media(MediaKind.VIDEO, vseq, ts, frames[vseq % len(frames)]))
                vseq += 1
            seq += 1
            await asyncio.sleep(max(0.0, t0 + seq * CHUNK / SR - time.perf_counter()))

        async def stream(pcm: np.ndarray):
            for i in range(0, len(pcm), CHUNK):
                c = pcm[i : i + CHUNK]
                await send_chunk(np.pad(c, (0, CHUNK - len(c))))

        async def silence_until(cond, max_s: float):
            end = time.perf_counter() + max_s
            while not cond() and time.perf_counter() < end:
                await send_chunk(np.zeros(CHUNK, np.int16))

        await silence_until(lambda: False, 2.0)  # camera warm-up
        for i in range(n):
            n_starts = len(st["starts"])
            await stream(longs[i % len(longs)])
            await silence_until(lambda: len(st["starts"]) > n_starts, 8)
            if len(st["starts"]) == n_starts:
                results.append({"n": i + 1, "error": "no answer to the long question"})
                continue
            long_turn = st["starts"][-1]
            await silence_until(lambda: "first_voice" in st["turns"].get(long_turn, {}), 8)
            await silence_until(lambda: False, listen_s)  # listen to the answer for a moment
            await stream(stop_clip)  # talk over it
            await silence_until(lambda: len(st["starts"]) > n_starts + 1 and st["starts"][-1] in st["done"], 12)
            short_turn = st["starts"][-1] if len(st["starts"]) > n_starts + 1 else None
            b = st["barges"].get(long_turn, {})
            lt, sh = st["turns"].get(long_turn, {}), st["turns"].get(short_turn, {}) if short_turn else {}
            rec = {
                "n": i + 1,
                "long_q": LONG_QUESTIONS[i % len(LONG_QUESTIONS)],
                "barged": bool(b.get("msg")),
                "while": b.get("msg", {}).get("while"),
                "stop_ms": b.get("stop_ms"),
                "onset_stop_ms": (b["stop_ms"] + st["speech_start"]["detection_delay_ms"])
                if b.get("stop_ms") is not None and st["speech_start"] else None,
                "cancel_ms": b.get("cancel_ms"),
                "purged": b.get("purged"),
                "stale": lt.get("after_barge", 0),
                "heard": sh.get("question"),
                "short_answer": (sh.get("final") or {}).get("answer"),
                "short_ttfab": sh.get("ttfab"),
            }
            results.append(rec)
            print(f"[{i + 1:2d}/{n}] stop {rec['stop_ms'] or 0:6.1f} ms · cancel {rec['cancel_ms'] or 0:5.1f} ms · "
                  f"stale {rec['stale']} · heard={rec['heard']!r} -> {str(rec['short_answer'])[:60]!r}")
            # let the short answer "play", then a pause before the next round
            play_s = sh.get("bytes", 0) / 2 / (sh.get("rate") or 22050)
            await silence_until(lambda: False, play_s + 1.5)
        rx.cancel()
        await ws.send(json.dumps({"type": "stop"}))
    return results


def report(results: list[dict], health: dict, listen_s: float) -> str:
    ok = [r for r in results if r.get("barged")]
    stop = describe(r["stop_ms"] for r in ok if r["stop_ms"] is not None)
    onset = describe(r["onset_stop_ms"] for r in ok if r["onset_stop_ms"] is not None)
    cancel = describe(r["cancel_ms"] for r in ok if r["cancel_ms"] is not None)
    under = sum(1 for r in ok if r["stop_ms"] is not None and r["stop_ms"] < 150)
    stale = sum(r.get("stale", 0) for r in results)

    def row(name, d):
        if not d:
            return f"| {name} | – | – | – | – | – |"
        return f"| {name} | {d['median']:.1f} | {d['mean']:.1f} | {d['p95']:.1f} | {d['min']:.1f} | {d['max']:.1f} |"

    lines = [
        "# Phase 4 Benchmark: How Fast Does the Assistant Stop When Interrupted?",
        "",
        f"Created on {time.strftime('%Y-%m-%d %H:%M')} with `python tools/bargein_benchmark.py`.",
        f"Computer: {platform.machine()}, {platform.system()}, Python {platform.python_version()}.",
        "",
        "## What was tested",
        "",
        "When the user starts talking while the assistant is answering, the assistant must stop **within 150 ms**.",
        "",
        "## How it was tested",
        "",
        f'1. A test program (a "robot user") asked a question that needs a long answer, for example "{LONG_QUESTIONS[0]}"',
        f"2. It waited until the answer audio arrived, and listened for {listen_s:.1f} s.",
        f'3. Then it spoke over the answer: "{INTERRUPTION}"',
        "4. It measured how long it took until the stop message arrived. At that moment the browser stops the sound.",
        "5. It checked that no audio from the interrupted answer arrived after the stop (must be 0).",
        f"6. This was repeated **{len(results)} times** in one conversation.",
        "",
        "**Stop time** = time the stop message arrived − time the interrupting speech was confirmed (both on the robot's clock).",
        "Speech is confirmed after 160 ms, so that a cough or a click does not interrupt the assistant.",
        "",
        "## Results",
        "",
        "| Measurement (ms) | Median | Average | 95 % | Best | Worst |",
        "|---|---|---|---|---|---|",
        row("**Stop time** (speech confirmed → audio stopped)", stop),
        row("From the very start of the user's speech (+ the 160 ms check)", onset),
        row("Gemini and the voice task cancelled on the server", cancel),
        "",
        f"* Interruptions under 150 ms: **{under} of {len(ok)}**",
        f"* Interruptions detected: {len(ok)} of {len(results)}",
        f"* Audio from an interrupted answer received after the stop: **{stale}** (must be 0)",
        "",
        "## Every interruption",
        "",
        '| # | Long question | Stop (ms) | Cancelled (ms) | Old audio after stop | Short answer after "Stop" |',
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        if r.get("error"):
            lines.append(f"| {r['n']} | – | – | – | – | {r['error']} |")
            continue
        lines.append(f"| {r['n']} | {r['long_q']} | {r['stop_ms'] or 0:.1f} | {r['cancel_ms'] or 0:.1f} | {r['stale']} | "
                     f"{str(r['short_answer'] or '–').replace('|', '/')[:110]} |")
    lines += [
        "",
        "## Notes",
        "",
        "* Client and server ran on the same computer. Over Wi-Fi, add a few milliseconds of network time.",
        "* In a browser, the sound also needs the speaker's own delay (about 50 ms on a Mac) to go silent.",
        "  See `reports/benchmark_report.md` for the numbers measured in Chrome.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--listen", type=float, default=1.2, help="seconds of answer audio before interrupting")
    ap.add_argument("--out", default=str(ROOT / "reports" / "phase4_bargein_benchmark.md"))
    args = ap.parse_args()
    health = json.load(urllib.request.urlopen(args.url.replace("ws://", "http://").replace("/ws", "/health")))
    if not health.get("llm"):
        sys.exit("The server has no answer model – set GEMINI_API_KEY in .env and restart it.")
    results = asyncio.run(run(args.url, args.n, args.listen))
    Path(args.out).write_text(report(results, health, args.listen))
    ok = [r["stop_ms"] for r in results if r.get("stop_ms") is not None]
    if ok:
        ok.sort()
        print(f"\nCancellation median {ok[len(ok) // 2]:.1f} ms · max {ok[-1]:.1f} ms · under 150 ms: "
              f"{sum(v < 150 for v in ok)}/{len(ok)} · stale chunks: {sum(r.get('stale', 0) for r in results)}")
    print(f"Report written to {args.out}")


if __name__ == "__main__":
    main()
