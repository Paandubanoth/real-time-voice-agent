"""Phase 4 tests: barge-in (interrupting the assistant).

Fake answer model (no API calls), fake or real local speech models.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from backend.config import settings
from backend.evaluation.latency import LatencyStats
from backend.intelligence.context_manager import ConversationStore
from backend.streaming.outbox import Outbox
from backend.streaming.pipeline import TurnPipeline
from backend.streaming.protocol import MediaKind, pack_media, unpack_media
from backend.vision.vision_pipeline import VisionPipeline
from tests.test_phase3 import FakeASR, FakeLLM, FakeTTS, load_fixture


# ------------------------------------------------------------------ helpers
class Recorder:
    """Collects everything the pipeline sends, in order, like the browser would receive it."""

    def __init__(self) -> None:
        self.log: list[tuple[str, object]] = []  # ("json"|"urgent"|"voice", payload)
        self.purged: list[int] = []

    def emit(self, m):
        self.log.append(("json", m))

    def urgent(self, m):
        self.log.append(("urgent", m))

    def voice(self, b):
        self.log.append(("voice", unpack_media(b).seq))

    def purge(self, turn):
        self.purged.append(turn)
        return 3

    def types(self):
        return [p["type"] if k != "voice" else f"voice:{p}" for k, p in self.log]

    def first(self, kind):
        return next(p for k, p in self.log if k != "voice" and p["type"] == kind)

    def index(self, kind):
        return next(i for i, (k, p) in enumerate(self.log) if k != "voice" and p["type"] == kind)


def make(asr, llm, barge_in=True):
    rec = Recorder()
    cfg = replace(settings.intelligence, barge_in=barge_in, speculative=True)
    stats = LatencyStats()
    vision = VisionPipeline(settings.vision, stats, None, lambda m: None)
    p = TurnPipeline(cfg, asr, llm, FakeTTS(), vision, ConversationStore(), stats, rec.emit, rec.voice,
                     lambda: "chat", None, "t", emit_urgent=rec.urgent, purge_voice=rec.purge)
    return p, rec, stats


TRIGGER = SimpleNamespace(client_ts=123.0)


async def ask(p: TurnPipeline, chunks: int = 5):
    p.speech_started([np.zeros(512, np.int16)], TRIGGER)
    for _ in range(chunks):
        p.speech_chunk(np.zeros(512, np.int16))
    p.speech_paused(None)
    await asyncio.sleep(0.03)
    await p.on_speech_end()


async def until(cond, timeout=3.0):
    t = time.time()
    while not cond():
        if time.time() - t > timeout:
            raise AssertionError("timeout")
        await asyncio.sleep(0.005)


# ------------------------------------------------------------------ outbox
def test_outbox_urgent_overtakes_and_cancelled_audio_is_purged():
    async def run():
        ob = Outbox(maxsize=4)
        ob.put(b"\x03voice-1a", turn=1)
        ob.put("event")
        ob.put(b"\x03voice-1b", turn=1)
        ob.put_urgent("BARGE")
        assert ob.purge_turn(1) == 2
        ob.put("stat", droppable=True)
        got = [await ob.get() for _ in range(3)]
        for i in range(6):
            ob.put(f"m{i}")
        ob.put("meter", droppable=True)  # full: refused
        rest = [await ob.get() for _ in range(4)]
        return got, rest, ob

    got, rest, ob = asyncio.run(run())
    assert got == ["BARGE", "event", "stat"]  # urgent first; no stale audio
    assert rest == ["m2", "m3", "m4", "m5"] and ob.dropped == 3 and ob.purged == 2


# ------------------------------------------------------------------ pipeline
def test_barge_in_while_speaking_stops_everything_fast():
    async def run():
        llm = FakeLLM(answer="This is a long answer sentence. " * 30, delay=0.02)
        p, rec, stats = make(FakeASR(["Tell me a long story", "Stop. Give me only the short answer."]), llm)
        await ask(p)
        await until(lambda: any(k == "voice" for k, _ in rec.log))  # assistant is speaking
        t0 = time.perf_counter()
        p.speech_started([np.zeros(512, np.int16)], TRIGGER)  # user interrupts
        urgent_ms = (time.perf_counter() - t0) * 1000
        n_at_barge = len(rec.log)
        await until(lambda: "barge_in.done" in rec.types())
        for _ in range(5):
            p.speech_chunk(np.zeros(512, np.int16))
        p.speech_paused(None)
        await asyncio.sleep(0.03)
        await p.on_speech_end()
        await until(lambda: "turn.done" in rec.types())
        await p.close()
        return p, rec, llm, urgent_ms, n_at_barge

    p, rec, llm, urgent_ms, n_at_barge = asyncio.run(run())
    barge = rec.first("barge_in")
    assert barge["turn"] == 1 and barge["while"] == "speaking" and barge["trigger_client_ts"] == 123.0
    assert ("urgent", barge) in rec.log  # sent on the urgent lane
    assert urgent_ms < 20  # the stop message is queued synchronously
    assert rec.purged == [1]  # queued audio of the old answer deleted
    assert llm.cancelled >= 1  # LLM stream cancelled
    done = rec.first("barge_in.done")
    assert done["generation_cancel_ms"] < 150
    # No audio of turn 1 after the interruption; the new turn answers normally.
    assert not [x for k, x in rec.log[n_at_barge:] if k == "voice" and x == 1]
    starts = [x for k, x in rec.log if k != "voice" and x["type"] == "turn.start"]
    assert [s["question"] for s in starts] == ["Tell me a long story", "Stop. Give me only the short answer."]
    cancelled = rec.first("turn.cancelled")
    assert cancelled["reason"] == "interrupted"
    # Conversation memory: the cut answer is remembered as interrupted, so "short answer" makes sense.
    history = [m.text for m in llm.calls[-1]]
    assert history[0] == "Tell me a long story" and "interrupted" in history[1]
    assert p.counters["barge_ins"] == 1


def test_barge_in_while_thinking():
    async def run():
        class Slow(FakeLLM):
            async def stream(self, system, messages, image_jpeg=None):
                self.calls.append(messages)
                try:
                    await asyncio.sleep(2)  # no text yet
                    yield "late"
                except asyncio.CancelledError:
                    self.cancelled += 1
                    raise

        llm = Slow()
        p, rec, _ = make(FakeASR(["Question one", "Question two"]), llm)
        await ask(p)
        await asyncio.sleep(0.05)
        p.speech_started([], TRIGGER)
        await until(lambda: "barge_in.done" in rec.types())
        await p.close()
        return rec, llm

    rec, llm = asyncio.run(run())
    assert rec.first("barge_in")["while"] == "thinking"
    assert llm.cancelled == 1 and rec.first("barge_in.done")["generation_cancel_ms"] < 150


def test_no_barge_in_after_the_answer_finished_playing():
    async def run():
        p, rec, _ = make(FakeASR(["Hi there", "Next question"]), FakeLLM(answer="Hello."))
        await ask(p)
        await until(lambda: "turn.done" in rec.types())
        p.on_playback({"turn": 1, "state": "playing"})
        assert p._busy_turn() is not None  # still audible in the browser
        p.on_playback({"turn": 1, "state": "ended"})
        p.speech_started([], TRIGGER)  # a normal new question, not an interruption
        await p.close()
        return p, rec

    p, rec = asyncio.run(run())
    assert "barge_in" not in rec.types() and p.counters["barge_ins"] == 0


def test_playback_estimate_when_browser_does_not_report():
    async def run():
        p, rec, _ = make(FakeASR(["Hi there"]), FakeLLM(answer="Hello there, friend."))
        await ask(p)
        await until(lambda: "turn.done" in rec.types())
        busy_now = p._busy_turn() is not None  # audio just sent, still "playing"
        p._turns  # noqa: B018
        t = p._active
        t.marks["first_audio_sent"] -= 10_000  # long ago -> finished
        busy_later = p._busy_turn() is not None
        await p.close()
        return busy_now, busy_later

    assert asyncio.run(run()) == (True, False)


def test_repeated_interruptions_never_mix_answers():
    async def run():
        llm = FakeLLM(answer="Word after word after word. " * 40, delay=0.01)
        qs = [f"Question {i}" for i in range(5)]
        p, rec, _ = make(FakeASR(qs), llm)
        await ask(p)
        for i in range(4):
            await until(lambda: rec.types().count("turn.start") == i + 1)
            tid = [x for k, x in rec.log if k != "voice" and x["type"] == "turn.start"][-1]["turn"]
            await until(lambda: any(k == "voice" and x == tid for k, x in rec.log))
            await ask(p)  # interrupt and ask the next question
        await until(lambda: rec.types().count("turn.done") == 1, timeout=10)
        await p.close()
        return p, rec

    p, rec = asyncio.run(run())
    assert p.counters["barge_ins"] == 4
    starts = [x["turn"] for k, x in rec.log if k != "voice" and x["type"] == "turn.start"]
    assert len(starts) == 5 and len(set(starts)) == 5
    # After the barge-in of a turn, no voice of that turn ever appears.
    for tid in starts[:4]:
        i = next(j for j, (kind, x) in enumerate(rec.log) if kind == "urgent" and x["turn"] == tid)
        assert not [x for kind, x in rec.log[i:] if kind == "voice" and x == tid]
    done = [x for kind, x in rec.log if kind != "voice" and x["type"] == "turn.done"]
    assert [d["turn"] for d in done] == [starts[-1]]  # only the last answer completed


def test_barge_in_can_be_switched_off():
    async def run():
        p, rec, _ = make(FakeASR(["One", "Two"]), FakeLLM(answer="x " * 200, delay=0.02), barge_in=False)
        await ask(p)
        await until(lambda: any(k == "voice" for k, _ in rec.log))
        p.speech_started([], TRIGGER)
        await asyncio.sleep(0.05)
        await p.close()
        return rec

    assert "barge_in" not in asyncio.run(run()).types()


# ------------------------------------------------------------------ full WebSocket path
def test_websocket_barge_in_end_to_end():
    from backend.main import app

    pcm = load_fixture()
    q1, q2 = pcm[: 4 * 16000], np.concatenate([pcm[4 * 16000 :], np.zeros(16000, np.int16)])
    with TestClient(app) as client:
        class TwoAnswers(FakeLLM):  # long first answer (to interrupt), short second one
            async def stream(self, system, messages, image_jpeg=None):
                self.answer = "Phones are amazing devices. " * 60 if not self.calls else "It is a phone."
                async for piece in super().stream(system, messages, image_jpeg):
                    yield piece

        llm = TwoAnswers(delay=0.03)
        app.state.intelligence.llm = llm
        try:
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"type": "hello", "audio": {"sample_rate": 16000}}))
                seq = 0

                def send_audio(x):
                    nonlocal seq
                    raw = x.tobytes()
                    for off in range(0, len(raw), 1024):
                        ws.send_bytes(pack_media(MediaKind.AUDIO, seq, time.time() * 1000, raw[off : off + 1024]))
                        seq += 1

                send_audio(q1)
                log = []
                while True:  # wait until turn 1 is speaking
                    m = ws.receive()
                    if m.get("bytes") is not None:
                        log.append(("voice", unpack_media(m["bytes"]).seq))
                        break
                    e = json.loads(m["text"])
                    log.append(("json", e))
                send_audio(q2)  # the user talks over the answer
                deadline = time.time() + 20
                while time.time() < deadline:
                    m = ws.receive()
                    if m.get("bytes") is not None:
                        log.append(("voice", unpack_media(m["bytes"]).seq))
                        continue
                    e = json.loads(m["text"])
                    log.append(("json", e))
                    if e["type"] == "turn.done" and e["turn"] > 1:
                        break
                ws.send_text(json.dumps({"type": "stop"}))
        finally:
            app.state.intelligence.llm = None

    types = [x["type"] if k == "json" else f"voice:{x}" for k, x in log]
    i = types.index("barge_in")
    barge = log[i][1]
    assert barge["turn"] == 1 and barge["while"] == "speaking"
    assert "voice:1" not in types[i:]  # nothing of the interrupted answer after the stop message
    start2 = [x for k, x in log if k == "json" and x["type"] == "turn.start" and x["turn"] > 1][0]
    assert start2["question"].rstrip(".") == "Tell me what you can see on the table"


def test_interrupting_playback_after_generation_finished_is_remembered():
    """The answer text was complete but still being played: memory must still say 'interrupted'."""
    async def run():
        llm = FakeLLM(answer="A short story about phones.")
        p, rec, _ = make(FakeASR(["Tell me a long story", "Stop. Give me only the short answer."]), llm)
        await ask(p)
        await until(lambda: "turn.done" in rec.types())
        p.on_playback({"turn": rec.first("turn.start")["turn"], "state": "playing"})
        p.speech_started([], TRIGGER)  # interrupt while the finished answer is still audible
        await until(lambda: "barge_in.done" in rec.types())
        for _ in range(3):
            p.speech_chunk(np.zeros(512, np.int16))
        p.speech_paused(None)
        await asyncio.sleep(0.03)
        await p.on_speech_end()
        await until(lambda: rec.types().count("turn.done") == 2)
        await p.close()
        return rec, llm

    rec, llm = asyncio.run(run())
    assert rec.first("barge_in")["while"] == "speaking"
    assert rec.first("turn.cancelled")["reason"] == "interrupted"
    last = [m.text for m in llm.calls[-1]]
    assert "interrupted" in last[1]  # the history marks the cut-off answer
    assert 'NOTE: the user just interrupted your answer to "Tell me a long story"' in last[-1]
