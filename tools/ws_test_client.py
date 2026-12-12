"""Headless Phase 1 test client.

Streams a 16 kHz mono WAV file (and synthetic webcam frames) to the running
server exactly like the browser does, then prints every VAD event and the
final server statistics. Lets you verify ingestion + VAD reproducibly,
without a microphone.

    python tools/ws_test_client.py tests/fixtures/speech_sample.wav
    python tools/ws_test_client.py my.wav --url ws://127.0.0.1:8000/ws --fps 5
    python tools/ws_test_client.py my.wav --fast      # send faster than real time

Exit code is 0 if at least --expect segments were detected.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import wave
from pathlib import Path

import cv2
import numpy as np
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.streaming.protocol import MediaKind, pack_media  # noqa: E402

CHUNK = 512
SR = 16_000


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SR or w.getnchannels() != 1 or w.getsampwidth() != 2:
            sys.exit(f"{path}: need 16 kHz mono 16-bit WAV (got {w.getframerate()} Hz, "
                     f"{w.getnchannels()} ch, {8 * w.getsampwidth()} bit)")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


def synthetic_frame(i: int) -> bytes:
    img = np.full((360, 640, 3), 40, np.uint8)
    cv2.circle(img, (60 + (i * 12) % 520, 180), 40, (0, 200, 255), -1)
    cv2.putText(img, f"frame {i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return buf.tobytes()


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", type=Path)
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--fast", action="store_true", help="do not pace audio in real time")
    ap.add_argument("--tail-silence", type=float, default=1.0, help="seconds of silence appended")
    ap.add_argument("--expect", type=int, default=1, help="minimum segments for success")
    args = ap.parse_args()

    pcm = load_wav(args.wav)
    pcm = np.concatenate([pcm, np.zeros(int(args.tail_silence * SR), np.int16)])
    n_chunks = len(pcm) // CHUNK
    print(f"Streaming {args.wav} ({n_chunks * CHUNK / SR:.1f} s, {n_chunks} chunks) to {args.url}")

    events: list[dict] = []
    final_stats: dict = {}
    vad_lat: list[float] = []

    async with websockets.connect(args.url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "audio": {"sample_rate": SR, "chunk_samples": CHUNK},
                                  "client": "ws_test_client"}))

        async def reader() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                t = msg["type"]
                if t == "ready":
                    print(f"  ready: session {msg['session_id']}, vad {msg['vad']}")
                elif t.startswith("vad."):
                    lat = time.time() * 1000 - msg["trigger_client_ts"]
                    vad_lat.append(lat)
                    events.append(msg)
                    extra = f" duration={msg['duration_ms']:.0f}ms" if "duration_ms" in msg else ""
                    print(f"  {t:17s} boundary={msg['boundary_ms']:7.0f}ms "
                          f"delay={msg['detection_delay_ms']:4.0f}ms server_lag={msg['server_lag_ms']:.2f}ms "
                          f"event_latency={lat:.1f}ms{extra}")
                elif t == "stats":
                    final_stats.update(msg)

        read_task = asyncio.create_task(reader())
        t0 = time.perf_counter()
        frame_every = SR / CHUNK / args.fps if args.fps > 0 else float("inf")
        next_frame, vseq = 0.0, 0
        for i in range(n_chunks):
            chunk = pcm[i * CHUNK : (i + 1) * CHUNK].tobytes()
            await ws.send(pack_media(MediaKind.AUDIO, i, time.time() * 1000, chunk))
            if i >= next_frame:
                await ws.send(pack_media(MediaKind.VIDEO, vseq, time.time() * 1000, synthetic_frame(vseq)))
                vseq += 1
                next_frame += frame_every
            if not args.fast:
                # Pace against the absolute schedule so drift does not accumulate.
                delay = t0 + (i + 1) * CHUNK / SR - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
        await asyncio.sleep(1.5)  # let the final stats message arrive
        await ws.send(json.dumps({"type": "stop"}))
        await asyncio.wait_for(read_task, timeout=5)

    segs = [e for e in events if e["type"] == "vad.speech_end"]
    print(f"\nDetected {len(segs)} speech segment(s), {vseq} video frames sent.")
    if vad_lat:
        print(f"VAD event latency (chunk sent -> event received): "
              f"mean {np.mean(vad_lat):.1f} ms, max {np.max(vad_lat):.1f} ms")
    if final_stats:
        print("Server stats:", json.dumps({k: final_stats[k] for k in ("audio", "video")}, indent=2))
        print("Server timings:", json.dumps(final_stats.get("timings", {}), indent=2))
    return 0 if len(segs) >= args.expect else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
