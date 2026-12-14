"""Phase 3 tests: speech recognition, answer pipeline, speech synthesis, conversation memory.

The answer model is always a fake here (no paid API calls); ASR and TTS are the real
local models (downloaded on first run).
"""

from __future__ import annotations

import asyncio
import json
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import settings
from backend.evaluation.latency import LatencyStats
from backend.intelligence.asr import ASRModel, normalize
from backend.intelligence.context_manager import Conversation, ConversationStore
from backend.intelligence.llm import LLMError, Message
from backend.intelligence.tts import TTSEngine, clean_for_speech
from backend.streaming.pipeline import TextChunker, TurnPipeline, looks_like_echo
from backend.streaming.protocol import MediaKind, pack_media, unpack_media
from backend.vision.vision_pipeline import VisionPipeline

FIXTURE = Path(__file__).parent / "fixtures" / "speech_sample.wav"


def load_fixture() -> np.ndarray:
    with wave.open(str(FIXTURE)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


# ------------------------------------------------------------------ fakes
class FakeLLM:
    """Streams a fixed answer in small pieces; records what it was asked."""

    name = "fake:llm"

    def __init__(self, answer: str = "You are holding a smartphone, which is a phone. It makes calls.",
                 delay: float = 0.01, fail: bool = False) -> None:
        self.answer, self.delay, self.fail = answer, delay, fail
        self.calls: list[list[Message]] = []
        self.cancelled = 0

    async def stream(self, system, messages, image_jpeg=None):
        self.calls.append(messages)
        if self.fail:
            raise LLMError("rate limit reached")
        try:
            for i in range(0, len(self.answer), 12):
                await asyncio.sleep(self.delay)
                yield self.answer[i : i + 12]
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


class FakeTranscriber:
    def __init__(self, text: str) -> None:
        self.text = text
        self.fed = 0

    def feed(self, pcm) -> None:
        self.fed += 1

    async def partial(self) -> str:
        return self.text[: self.fed]

    async def snapshot(self) -> str:
        return self.text

    async def finish(self) -> str:
        return self.text


class FakeASR:
    name = "fake:asr"

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)

    def transcriber(self):
        return FakeTranscriber(self.texts.pop(0) if self.texts else "")


class FakeTTS:
    name = "fake:tts"
    sample_rate = 16000

    async def stream(self, text):
        yield np.zeros(1600, np.int16)  # 100 ms per piece


def make_pipeline(asr, llm, tts=None, speculative=True, barge_in=True, **kw):
    from dataclasses import replace

    cfg = replace(settings.intelligence, speculative=speculative, barge_in=barge_in)
    events: list[dict] = []
    voice: list[bytes] = []
    stats = LatencyStats()
    vision = VisionPipeline(settings.vision, stats, None, lambda m: None)
    p = TurnPipeline(cfg, asr, llm, tts or FakeTTS(), vision, ConversationStore(), stats,
                     events.append, voice.append, lambda: "chat-1", None, "test", **kw)
    return p, events, voice


def types(events):
    return [e["type"] for e in events]


async def speak(p: TurnPipeline, chunks: int = 10, pause: bool = True, resume: bool = False, end: bool = True):
    p.speech_started([np.zeros(512, np.int16)])
    for _ in range(chunks):
        p.speech_chunk(np.zeros(512, np.int16))
    if pause:
        p.speech_paused(None)
        await asyncio.sleep(0.05)
    if resume:
        p.speech_resumed()
        for _ in range(chunks):
            p.speech_chunk(np.zeros(512, np.int16))
    if end:
        await p.on_speech_end()


async def wait_for(events, kind, timeout=3.0):
    t = time.time()
    while time.time() - t < timeout:
        if kind in types(events):
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"no {kind}: {types(events)}")


# ------------------------------------------------------------------ small pieces
def test_text_chunker_first_piece_is_short_and_sentences_follow():
    c = TextChunker(first_min_chars=24)
    out = []
    for d in ["You are holding a smart", "phone, which is a mobile device. It can make", " calls, texts. Also"]:
        out += c.push(d)
    assert out == ["You are holding a smartphone,", "which is a mobile device.", "It can make calls, texts."]
    assert c.flush() == ["Also"]
    # A short first clause ("Yes,") is not cut off on its own.
    assert TextChunker(24).push("Yes, it is. That is a phone. ") == ["Yes, it is.", "That is a phone."]


def test_echo_detection():
    answer = "You're holding a smartphone. It is used for calls."
    assert looks_like_echo("holding a smartphone it is used", answer)
    assert not looks_like_echo("what is its purpose", answer)
    assert not looks_like_echo("a phone", answer)  # too short to judge


def test_asr_text_normalisation():
    assert normalize("WHAT DEVICE AM I HOLDING") == "What device am I holding?"
    assert normalize("TELL ME WHAT I'M DOING") == "Tell me what I'm doing"
    assert normalize("  ") == ""


def test_conversation_memory_and_prompt():
    conv = Conversation(max_turns=2)
    conv.add("What am I holding?", "A phone.")
    conv.add("What colour is it?", "Black.", interrupted=True)
    conv.add("Is it new?", "It looks new.")
    msgs = conv.build("What is its purpose?", "CURRENT VIEW: a phone", ["appeared: phone"], image_attached=True)
    texts = [m.text for m in msgs]
    assert len(msgs) == 5  # 2 kept turns x 2 + the new question
    assert texts[0] == "What colour is it?" and "interrupted" in texts[1]
    last = texts[-1]
    assert "CURRENT VIEW: a phone" in last and "CHANGED SINCE" in last and "attached image" in last
    assert last.endswith("USER SAID: What is its purpose?")
    store = ConversationStore(max_chats=2)
    a = store.get("a")
    store.get("b")
    store.get("c")
    assert store.get("a") is not a  # oldest chat evicted


def test_clean_for_speech():
    assert clean_for_speech("**Yes** – see [docs](http://x) `now`") == "Yes – see docs now"


# ------------------------------------------------------------------ real local models
@pytest.fixture(scope="module")
def asr():
    return ASRModel(settings.intelligence, settings.models_dir)


def test_real_asr_transcribes_fixture(asr):
    pcm = load_fixture()
    q1 = asr.transcribe_blocking(pcm[int(0.6 * 16000) : int(3.6 * 16000)])
    q2 = asr.transcribe_blocking(pcm[int(4.4 * 16000) : int(7.3 * 16000)])
    assert q1 == "What device am I holding right now?"
    assert q2 == "Tell me what you can see on the table"


def test_real_asr_streaming_matches_and_finishes_fast(asr):
    async def run():
        pcm = load_fixture()[int(0.6 * 16000) : int(3.6 * 16000)]
        tx = asr.transcriber()
        for i in range(0, len(pcm), 512):
            tx.feed(pcm[i : i + 512])
        snap = await tx.snapshot()
        t = time.perf_counter()
        final = await tx.finish()
        return snap, final, (time.perf_counter() - t) * 1000

    snap, final, finish_ms = asyncio.run(run())
    assert final == snap == "What device am I holding right now?"
    assert finish_ms < 250  # most decoding already happened while "speaking"


def test_real_tts_produces_audio():
    tts = TTSEngine(settings.intelligence, settings.models_dir)

    async def run():
        t = time.perf_counter()
        chunks = [c async for c in tts.stream("You're holding a smartphone.")]
        return chunks, (time.perf_counter() - t) * 1000

    chunks, ms = asyncio.run(run())
    audio = np.concatenate(chunks)
    assert tts.sample_rate == 22050
    assert 0.8 < len(audio) / tts.sample_rate < 3.0
    assert np.abs(audio).max() > 1000  # not silence
    assert all(len(c) <= tts.chunk_samples for c in chunks)
    assert ms < 1000


# ------------------------------------------------------------------ pipeline behaviour
def test_speculative_answer_is_held_then_released():
    async def run():
        llm = FakeLLM()
        p, events, voice = make_pipeline(FakeASR(["What am I holding?"]), llm)
        await speak(p, end=False)
        await asyncio.sleep(0.4)  # the early answer is fully generated meanwhile...
        # ...but nothing except live captions is sent before the end is confirmed.
        assert [e for e in events if e["type"] != "asr.partial"] == [] and voice == []
        await p.on_speech_end()
        await wait_for(events, "turn.done")
        return p, events, voice

    p, events, voice = asyncio.run(run())
    t = [x for x in types(events) if x != "asr.partial"]
    assert t[0] == "turn.start" and t[-1] == "turn.done" and "turn.text" in t
    start = next(e for e in events if e["type"] == "turn.start")
    assert start["speculative"] is True and start["question"] == "What am I holding?"
    assert len(voice) >= 2 and unpack_media(voice[0]).kind is MediaKind.VOICE
    assert p.counters["speculative_used"] == 1
    marks = events[-1]["marks"]
    assert marks["llm_first_token"] < 0  # generation started before the end of speech was confirmed


def test_speculation_discarded_when_user_keeps_talking():
    async def run():
        llm = FakeLLM(delay=0.05)
        p, events, voice = make_pipeline(FakeASR(["What am I", "What am I holding?"]), llm)
        p.speech_started([])
        p._tx.text = "What am I holding?"  # the full utterance
        p.speech_paused(None)
        await asyncio.sleep(0.02)
        p.speech_resumed()  # user continues -> early answer must be dropped
        await p.on_speech_end()
        await wait_for(events, "turn.done")
        return p, events

    p, events = asyncio.run(run())
    starts = [e for e in events if e["type"] == "turn.start"]
    assert len(starts) == 1 and starts[0]["speculative"] is False
    assert p.counters["speculative_discarded"] == 1


def test_follow_up_question_gets_conversation_history_and_repeat_questions_are_answered():
    async def run():
        llm = FakeLLM()
        p, events, voice = make_pipeline(FakeASR(["What am I holding?", "What is its purpose?", "What is its purpose?"]), llm)
        for _ in range(3):
            await speak(p)
            await wait_for(events, "turn.done")
            events.clear()
        return llm

    llm = asyncio.run(run())
    assert len(llm.calls) == 3  # the same question asked twice is answered twice
    second = [m.text for m in llm.calls[1]]
    assert second[0] == "What am I holding?" and second[1].startswith("You are holding")
    assert "USER SAID: What is its purpose?" in second[-1]


def test_new_question_replaces_unfinished_answer_when_barge_in_is_off():
    async def run():
        llm = FakeLLM(answer="word " * 200, delay=0.02)
        p, events, voice = make_pipeline(FakeASR(["Tell me a long story", "Stop, short answer"]), llm, barge_in=False)
        await speak(p)
        await wait_for(events, "turn.text")
        await speak(p)
        await asyncio.sleep(0.1)
        await p.close()
        return p, events, llm

    p, events, llm = asyncio.run(run())
    cancelled = [e for e in events if e["type"] == "turn.cancelled"]
    assert cancelled and cancelled[0]["turn"] == 1 and cancelled[0]["reason"] == "superseded"
    assert llm.cancelled >= 1
    assert p.counters["superseded"] == 1


def test_echo_of_own_answer_is_ignored_and_errors_are_reported():
    async def run():
        llm = FakeLLM(answer="You are holding a black smartphone in your hand.")
        p, events, voice = make_pipeline(
            FakeASR(["What am I holding?", "holding a black smartphone in your hand"]), llm)
        await speak(p)
        await wait_for(events, "turn.done")
        events.clear()
        await speak(p)
        await wait_for(events, "turn.empty")
        echo = next(e for e in events if e["type"] == "turn.empty")

        p2, ev2, _ = make_pipeline(FakeASR(["Hello there"]), FakeLLM(fail=True))
        await speak(p2)
        await wait_for(ev2, "turn.error")
        return p, echo, ev2

    p, echo, ev2 = asyncio.run(run())
    assert echo["reason"] == "echo" and p.counters["echo_ignored"] == 1
    assert "rate limit" in [e for e in ev2 if e["type"] == "turn.error"][0]["message"]


# ------------------------------------------------------------------ full WebSocket path
def test_websocket_question_to_spoken_answer():
    from backend.main import app

    pcm = load_fixture()
    with TestClient(app) as client:
        llm = FakeLLM(answer="That is a smartphone. Phones are used to call people.")
        app.state.intelligence.llm = llm
        try:
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"type": "hello", "audio": {"sample_rate": 16000}}))
                ws.send_text(json.dumps({"type": "chat", "chat_id": "test-chat"}))
                starts, done, voice_turns, partials, seq = [], [], set(), 0, 0
                # Ask the two questions one after the other, like a person waiting for each answer.
                for part in (pcm[: 4 * 16000], np.concatenate([pcm[4 * 16000 :], np.zeros(16000, np.int16)])):
                    raw = part.tobytes()
                    for off in range(0, len(raw), 1024):
                        ws.send_bytes(pack_media(MediaKind.AUDIO, seq, time.time() * 1000, raw[off : off + 1024]))
                        seq += 1
                    want = len(done) + 1
                    deadline = time.time() + 20
                    while time.time() < deadline and len(done) < want:
                        m = ws.receive()
                        if m.get("bytes") is not None:
                            voice_turns.add(unpack_media(m["bytes"]).seq)
                            continue
                        e = json.loads(m["text"])
                        if e["type"] == "turn.start":
                            starts.append(e)
                        elif e["type"] == "turn.done":
                            done.append(e)
                        elif e["type"] == "asr.partial":
                            partials += 1
                ws.send_text(json.dumps({"type": "stop"}))
        finally:
            app.state.intelligence.llm = None

    assert [s["question"].rstrip(".?") for s in starts] == ["What device am I holding right now",
                                                            "Tell me what you can see on the table"]
    assert all(d["answer"] == llm.answer for d in done)
    assert voice_turns == {s["turn"] for s in starts}
    assert "What device am I holding right now?" in [m.text for m in llm.calls[1]]  # memory of turn 1


# ------------------------------------------------------------------ optimisations (early start checks, hedging)
class ChangingTranscriber(FakeTranscriber):
    """Early snapshot hears one thing, the final transcript another."""

    def __init__(self, early: str, final: str) -> None:
        super().__init__(final)
        self.early = early

    async def snapshot(self) -> str:
        return self.early


class ChangingASR:
    name = "fake:asr"

    def __init__(self, early: str, final: str) -> None:
        self.early, self.final = early, final

    def transcriber(self):
        return ChangingTranscriber(self.early, self.final)


def test_early_answer_is_never_spoken_when_final_transcript_differs():
    async def run():
        llm = FakeLLM()
        p, events, voice = make_pipeline(ChangingASR("What am I holding?", "What am I holding in my left hand?"), llm)
        await speak(p, end=False)
        await asyncio.sleep(0.3)  # the early answer is ready (held)
        await p.on_speech_end()
        await wait_for(events, "turn.done")
        return p, events, llm

    p, events, llm = asyncio.run(run())
    starts = [e for e in events if e["type"] == "turn.start"]
    assert [s["question"] for s in starts] == ["What am I holding in my left hand?"]  # only the final one
    assert starts[0]["speculative"] is False
    assert p.counters["speculative_mismatch"] == 1
    assert "USER SAID: What am I holding in my left hand?" in llm.calls[-1][-1].text


def test_early_start_skipped_when_question_looks_unfinished():
    async def run():
        llm = FakeLLM()
        p, events, voice = make_pipeline(ChangingASR("Tell me about the", "Tell me about the phone"), llm)
        await speak(p)
        await wait_for(events, "turn.done")
        return p, llm

    p, llm = asyncio.run(run())
    assert p.counters["speculative_skipped_incomplete"] == 1
    assert len(llm.calls) == 1  # no wasted Gemini call for the unfinished words


def test_hedged_request_uses_the_faster_stream_and_retries_errors():
    from backend.intelligence.llm import HedgedLLM

    class Flaky:
        name = "fake"

        def __init__(self, plan):
            self.plan = list(plan)  # per attempt: ("slow"|"fast"|"fail")

        async def stream(self, system, messages, image_jpeg=None):
            kind = self.plan.pop(0)
            if kind == "fail":
                raise LLMError("503 high demand")
            await asyncio.sleep(0.5 if kind == "slow" else 0.01)
            for w in (f"{kind} ", "answer."):
                yield w

    async def collect(llm):
        t = time.perf_counter()
        out = "".join([x async for x in llm.stream("s", [Message("user", "q")])])
        return out, time.perf_counter() - t

    hedged = HedgedLLM(Flaky(["slow", "fast"]), hedge_after_ms=100)
    out, took = asyncio.run(collect(hedged))
    assert out == "fast answer." and took < 0.4  # second request won, no mixing
    assert hedged.counters["hedges"] == 1 and hedged.counters["hedge_wins"] == 1

    retry = HedgedLLM(Flaky(["fail", "fast"]), hedge_after_ms=1000)
    out, _ = asyncio.run(collect(retry))
    assert out == "fast answer." and retry.counters["retries"] == 1

    both_fail = HedgedLLM(Flaky(["fail", "fail"]), hedge_after_ms=1000)
    with pytest.raises(LLMError):
        asyncio.run(collect(both_fail))


def test_long_first_sentence_is_cut_at_a_word():
    c = TextChunker(24, first_max_chars=80)
    out = c.push("Did you know the first mobile phone call was made in nineteen seventy-three by a guy standing")
    assert len(out) == 1 and len(out[0]) <= 80 and not out[0].endswith(" ")


def test_first_words_are_spoken_when_the_answer_stream_stalls():
    class Stalling:
        name = "fake"

        async def stream(self, system, messages, image_jpeg=None):
            yield "You've been"
            await asyncio.sleep(0.8)  # the cloud model pauses after its first words
            yield " holding a phone the whole time."

    async def run():
        p, events, voice = make_pipeline(FakeASR(["Summarise what you saw"]), Stalling())
        t = time.perf_counter()
        await speak(p, pause=False)
        while not voice:
            await asyncio.sleep(0.01)
        first_audio = time.perf_counter() - t
        await wait_for(events, "turn.done")
        return p, first_audio, events

    p, first_audio, events = asyncio.run(run())
    assert first_audio < 0.6  # did not wait for the stalled rest of the sentence
    assert p.counters["first_piece_stall_flush"] == 1
    assert [e for e in events if e["type"] == "turn.done"][0]["answer"] == "You've been holding a phone the whole time."


def test_final_transcript_model_handles_indian_english(asr):
    """The accurate final model (Parakeet) must get names like 'Sri Lanka' right, which the
    streaming caption model gets wrong. Uses the macOS Indian-English voice when available."""
    import shutil
    import subprocess
    import tempfile

    if asr.final is None or not shutil.which("say"):
        pytest.skip("needs the final ASR model and macOS `say`")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "q.wav"
        q = "Can you tell me about the India vs Sri Lanka match today?"
        if subprocess.run(["say", "-v", "Rishi", "-o", str(f), "--data-format=LEI16@16000", q]).returncode:
            pytest.skip("Indian-English voice not installed")
        with wave.open(str(f)) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    assert asr.transcribe_final_blocking(pcm) == q


def test_transcript_check_allows_only_tiny_differences():
    from backend.streaming.pipeline import same_words

    assert same_words("Hey, what am holding?", "Hey, what am I holding?")  # small word dropped
    assert same_words("Is the phone switched on?", "Is the phone switch on?")  # word ending
    assert not same_words("What am I holding", "What am I holding now")  # real extra word
    assert not same_words("Tell me about the phone", "Tell me about the laptop")  # different word
    assert not same_words("What am I", "What am I holding")


def test_live_camera_frame_is_sent_while_the_scene_is_changing():
    """If the user lifts an object and asks at once, the memory is behind: the live frame must go along."""
    from backend.ingestion.video_stream import VideoFrame
    from backend.vision.frame_processor import SelectorState

    async def run():
        p, events, voice = make_pipeline(FakeASR(["What am I holding?"]), FakeLLM())
        img = np.full((480, 640, 3), 120, np.uint8)
        p.vision._latest = VideoFrame(1, 0.0, 0.0, img)
        p.vision.selector.state = SelectorState.CHANGING
        changing = await p._image_for_question()
        p.vision.selector.state = SelectorState.STABLE
        stable = await p._image_for_question()
        return changing, stable

    changing, stable = asyncio.run(run())
    assert changing is not None and changing[:2] == b"\xff\xd8"  # a JPEG of the live frame
    assert stable is None  # nothing to add when the view is stable and no keyframe exists yet
