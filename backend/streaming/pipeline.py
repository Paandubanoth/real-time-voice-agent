"""Phase 3: turn pipeline – from the user's speech to the assistant's voice.

One `TurnPipeline` per session. It listens to the user's speech audio (it is the
AudioStream's SpeechListener) and to VAD speech_end events, and for every
question runs:

    speech audio ──► streaming ASR (while the user speaks; live captions)
                       │ end of speech
                       ▼
    question + conversation memory + visual context ──► LLM (streaming text)
                                                          │ pieces (sentence / first clause)
                                                          ▼  asyncio.Queue
                                                       TTS (one piece at a time)
                                                          │ ~200 ms PCM chunks
                                                          ▼
                                                    browser (plays while the rest is generated)

The LLM reader and the TTS speaker are two concurrent tasks joined by a queue,
so the LLM keeps generating while earlier pieces are being synthesised and played.

Speculative early start (the main latency trick)
------------------------------------------------
The end of speech is only *confirmed* after VAD_MIN_SILENCE_MS (400 ms) of
silence. After PAUSE_MS (160 ms) of silence we already take a transcript
snapshot and start the LLM + TTS, but hold every message back. If the user
keeps talking, the early answer is cancelled and thrown away. If the end is
confirmed, the final transcript is compared with the early one: only if they
match are the held messages released (the LLM has had a ~150–250 ms head start);
if they differ, the early answer is cancelled and the question is answered again
from the final transcript. An answer is never spoken for a question that changed.

Early starts are only made when the words so far look like a finished question
(not ending in "the", "and", "of", …), at most a few times per utterance, so
Gemini is not called for every short pause.

Barge-in (Phase 4)
------------------
If the user starts speaking (VAD speech_start) while an answer is being generated
or played, the answer is interrupted at once:
  1. an URGENT "barge_in" message overtakes everything queued -> the browser stops
     the sound immediately and ignores any later audio of that turn,
  2. that answer's voice chunks still queued on the server are deleted,
  3. the LLM stream and the TTS task are cancelled,
  4. the new utterance is already being transcribed and becomes the next turn.
The interrupted answer stays in the conversation memory, marked as interrupted,
so "Stop. Give me only the short answer." is understood.

Timing marks (server monotonic ms) are recorded for every turn; the browser
reports first-byte and first-audible times, and each finished turn is appended
to reports/turns.jsonl for the benchmark.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from backend.config import IntelligenceConfig
from backend.evaluation.latency import LatencyStats, mono_ms, now_ms
from backend.intelligence.asr import ASRModel, Transcriber
from backend.intelligence.context_manager import SYSTEM_PROMPT, ConversationStore
from backend.intelligence.llm import LLM, LLMError
from backend.intelligence.tts import TTSEngine
from backend.streaming.protocol import MediaKind, pack_media
from backend.vision.vision_pipeline import VisionPipeline

log = logging.getLogger(__name__)

EmitJSON = Callable[[dict[str, Any]], None]
EmitBytes = Callable[[bytes], None]


# --------------------------------------------------------------------------- text chunking
class TextChunker:
    """Cuts streamed LLM text into speakable pieces.

    Normally a piece is a full sentence. The *first* piece may end at a comma /
    semicolon / colon once it is long enough, so the first audio starts sooner.
    """

    _SENTENCE = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
    _CLAUSE = re.compile(r"(?<=[,;:])\s+")

    def __init__(self, first_min_chars: int = 24, max_chars: int = 240, first_max_chars: int = 80) -> None:
        self.first_min_chars = first_min_chars
        self.first_max_chars = first_max_chars
        self.max_chars = max_chars
        self.buf = ""
        self.emitted = 0

    def push(self, delta: str) -> list[str]:
        self.buf += delta
        out: list[str] = []
        while True:
            piece = self._next_piece()
            if piece is None:
                return out
            out.append(piece)

    def _next_piece(self) -> str | None:
        ends = []
        if m := self._SENTENCE.search(self.buf):
            ends.append(m.end())
        if self.emitted == 0:  # first piece: a long-enough clause is fine too – whichever ends first
            for m in self._CLAUSE.finditer(self.buf):
                if m.start() >= self.first_min_chars:
                    ends.append(m.end())
                    break
        if ends:
            return self._take(min(ends))
        limit = self.first_max_chars if self.emitted == 0 else self.max_chars
        if len(self.buf) > limit:  # no punctuation for a long time: cut at a space
            cut = self.buf.rfind(" ", 0, limit)
            return self._take(cut + 1 if cut > 0 else limit)
        return None

    def _take(self, end: int) -> str | None:
        piece, self.buf = self.buf[:end].strip(), self.buf[end:]
        if not piece:
            return None
        self.emitted += 1
        return piece

    def flush(self) -> list[str]:
        piece, self.buf = self.buf.strip(), ""
        return [piece] if piece else []


# --------------------------------------------------------------------------- echo guard
_WORD = re.compile(r"[a-z']+")


def looks_like_echo(question: str, answer: str, threshold: float = 0.6) -> bool:
    """True when most words of the 'question' come from the answer being played.

    With laptop speakers, the microphone can pick up the assistant's own voice; without
    this check it would be answered as a new question (a feedback loop).
    """
    q = _WORD.findall(question.lower())
    a = set(_WORD.findall(answer.lower()))
    if len(q) < 3 or not a:
        return False
    return sum(w in a for w in q) / len(q) >= threshold


# --------------------------------------------------------------------------- early-start helpers
# A question rarely ends with these words; if the partial transcript does, the user is
# probably still talking, so an early answer would be wasted.
_CONTINUATION = {
    "a", "an", "the", "and", "or", "but", "so", "because", "if", "of", "to", "in", "on", "at", "with",
    "for", "from", "about", "into", "is", "are", "was", "were", "am", "my", "your", "this", "that",
    "these", "those", "what", "which", "who", "how", "where", "when", "why", "can", "could", "would",
    "should", "do", "does", "did", "it's", "i'm", "um", "uh", "like", "than", "very",
}
MAX_EARLY_STARTS = 3  # per utterance


def looks_complete(text: str) -> bool:
    """Does the partial transcript look like a finished question/instruction?"""
    words = _WORD.findall(text.lower())
    return len(words) >= 2 and words[-1] not in _CONTINUATION


# Small words that speech-to-text often adds or drops without changing the meaning of a question.
_MINOR_WORDS = {"a", "an", "the", "i", "um", "uh", "hey", "so", "okay", "oh", "and", "is", "to", "do", "my", "just"}


def same_words(a: str, b: str) -> bool:
    """Same question? Ignores case and punctuation, and allows ONE tiny difference:
    a small word added/dropped ("what am holding" / "what am I holding") or a word ending
    ("switch" / "switched"). Any other difference counts as a different question."""
    x, y = _WORD.findall(a.lower()), _WORD.findall(b.lower())
    if x == y:
        return True
    if abs(len(x) - len(y)) == 1:  # one word added or dropped
        longer, shorter = (x, y) if len(x) > len(y) else (y, x)
        for i, w in enumerate(longer):
            if longer[:i] + longer[i + 1:] == shorter:
                return w in _MINOR_WORDS
        return False
    if len(x) == len(y):  # one word changed
        diff = [(p, q) for p, q in zip(x, y) if p != q]
        if len(diff) == 1:
            p, q = diff[0]
            short, long_ = sorted((p, q), key=len)
            return len(short) >= 3 and long_.startswith(short) and len(long_) - len(short) <= 3
    return False


# --------------------------------------------------------------------------- one answer
@dataclass
class Turn:
    id: int
    utterance_id: str | None
    speculative: bool
    question: str = ""
    answer: str = ""
    image_attached: bool = False
    changes: list[str] = field(default_factory=list)
    marks: dict[str, float] = field(default_factory=dict)  # name -> server monotonic ms
    released: bool = False
    done: bool = False
    cancelled: bool = False
    error: str | None = None
    held: list[dict[str, Any] | bytes] = field(default_factory=list)
    task: asyncio.Task | None = None
    client: dict[str, Any] = field(default_factory=dict)
    logged: bool = False
    pieces: int = 0
    audio_ms: float = 0.0
    transcribed: asyncio.Event = field(default_factory=asyncio.Event)
    barged: bool = False  # interrupted by the user (Phase 4)
    barge: dict[str, Any] = field(default_factory=dict)

    def mark(self, name: str) -> None:
        self.marks.setdefault(name, mono_ms())

    def since_end(self, name: str) -> float | None:
        if name not in self.marks or "speech_end" not in self.marks:
            return None
        return round(self.marks[name] - self.marks["speech_end"], 1)


# --------------------------------------------------------------------------- pipeline
class TurnPipeline:
    def __init__(
        self,
        cfg: IntelligenceConfig,
        asr: ASRModel | None,
        llm: LLM | None,
        tts: TTSEngine | None,
        vision: VisionPipeline,
        conversations: ConversationStore,
        stats: LatencyStats,
        emit: EmitJSON,
        emit_bytes: EmitBytes,
        chat_id: Callable[[], str | None],
        turn_log: Path | None = None,
        session_id: str = "",
        emit_urgent: EmitJSON | None = None,
        purge_voice: Callable[[int], int] | None = None,
    ) -> None:
        self.cfg = cfg
        self.asr, self.llm, self.tts = asr, llm, tts
        self.vision = vision
        self.conversations = conversations
        self.stats = stats
        self.emit = emit
        self.emit_bytes = emit_bytes
        self.chat_id = chat_id
        self.turn_log = turn_log
        self.session_id = session_id
        self.emit_urgent = emit_urgent or emit
        self.purge_voice = purge_voice
        self._playback: dict[int, str] = {}  # turn id -> "playing" / "ended", reported by the browser
        self._tx: Transcriber | None = None
        self._utterance_id: str | None = None
        self._chunks_since_partial = 0
        self._last_partial = ""
        self._spec: Turn | None = None
        self._early_starts = 0  # in the current utterance
        self._active: Turn | None = None
        self._turns: dict[int, Turn] = {}
        self._next_turn = 1
        self._last_answer = ""
        self._last_answer_until = 0.0  # server mono ms until which its audio may still be playing
        self._tasks: set[asyncio.Task] = set()
        self.counters = {"questions": 0, "answered": 0, "empty": 0, "errors": 0,
                         "speculative_started": 0, "speculative_used": 0, "speculative_discarded": 0,
                         "speculative_skipped_incomplete": 0, "speculative_mismatch": 0,
                         "superseded": 0, "echo_ignored": 0, "barge_ins": 0}

    @property
    def enabled(self) -> bool:
        return self.asr is not None

    # ------------------------------------------------------------------ speech listener (audio task)
    def speech_started(self, pre_roll: list[np.ndarray], trigger=None) -> None:
        if self.asr is None:
            return
        if self.cfg.barge_in and (busy := self._busy_turn()) is not None:
            self._barge_in(busy, trigger)
        self._tx = self.asr.transcriber()
        self._chunks_since_partial = 0
        self._last_partial = ""
        self._early_starts = 0
        self._discard_spec()
        for pcm in pre_roll:
            self._tx.feed(pcm)

    def bind_utterance(self, utterance_id: str | None) -> None:
        self._utterance_id = utterance_id

    def speech_chunk(self, pcm: np.ndarray) -> None:
        if self._tx is None:
            return
        self._tx.feed(pcm)
        self._chunks_since_partial += 1
        if self._chunks_since_partial * 32 >= self.cfg.asr_partial_interval_ms:
            self._chunks_since_partial = 0
            self._spawn(self._send_partial(self._tx, self._utterance_id))

    def speech_paused(self, trigger) -> None:
        if not (self.cfg.speculative and self._tx is not None and self.llm is not None):
            return
        if self._spec is not None or self._early_starts >= MAX_EARLY_STARTS:
            return
        self._early_starts += 1
        turn = self._new_turn(speculative=True)
        turn.mark("pause")
        self._spec = turn
        self.counters["speculative_started"] += 1
        turn.task = self._spawn(self._run_turn(turn, self._tx.snapshot))

    def speech_resumed(self) -> None:
        self._discard_spec()

    # ------------------------------------------------------------------ barge-in (Phase 4)
    def _busy_turn(self) -> Turn | None:
        """The answer the user would be interrupting: still being generated, or still playing."""
        t = self._active
        if t is None or t.cancelled:
            return None
        if not t.done:
            return t  # thinking or speaking while text/audio is still being produced
        state = self._playback.get(t.id)
        if state == "playing":
            return t
        if state == "ended":
            return None
        # No report from the browser (e.g. headless client): estimate from the audio length.
        sent = t.marks.get("first_audio_sent")
        if sent is not None and mono_ms() < sent + t.audio_ms + self.cfg.playback_margin_ms:
            return t
        return None

    def _barge_in(self, turn: Turn, trigger) -> None:
        start = mono_ms()
        speaking = "first_audio_sent" in turn.marks
        turn.barged = True
        turn.mark("barge_in")
        self.counters["barge_ins"] += 1
        # 1. Tell the browser first, ahead of anything already queued.
        self.emit_urgent({
            "type": "barge_in",
            "turn": turn.id,
            "while": "speaking" if speaking else "thinking",
            "trigger_client_ts": getattr(trigger, "client_ts", None),
            "server_ts": now_ms(),
        })
        # 2. Delete this answer's audio that has not left the server yet.
        purged = self.purge_voice(turn.id) if self.purge_voice else 0
        turn.held.clear()
        # 3. Cancel generation (LLM stream + TTS task). If generation had already finished and only
        #    the playback was cut, still record in the conversation that this answer was interrupted.
        if turn.done:
            if turn.question:
                self.conversations.get(self.chat_id()).mark_interrupted(turn.question)
            self.emit({"type": "turn.cancelled", "turn": turn.id, "reason": "interrupted"})
            if turn.answer:
                self._last_answer = turn.answer
                self._last_answer_until = mono_ms() + 1500
        self._cancel(turn, "interrupted")
        turn.barge.update({"while": turn.barge.get("while") or ("speaking" if speaking else "thinking"),
                           "purged_chunks": purged})
        log.info("[%s] barge-in: interrupted turn %d while %s (%d queued chunks deleted)",
                 self.session_id, turn.id, "speaking" if speaking else "thinking", purged)
        self._spawn(self._measure_cancel(turn, start))

    async def _measure_cancel(self, turn: Turn, start: float) -> None:
        if turn.task is not None:
            await asyncio.gather(turn.task, return_exceptions=True)
        ms = round(mono_ms() - start, 2)
        turn.barge["generation_cancel_ms"] = ms
        self.stats.record("barge_in_generation_cancel_ms", ms)
        self.emit({"type": "barge_in.done", "turn": turn.id, "generation_cancel_ms": ms,
                   "purged_chunks": turn.barge.get("purged_chunks", 0)})

    def on_playback(self, msg: dict[str, Any]) -> None:
        try:
            turn = int(msg.get("turn"))
        except (TypeError, ValueError):
            return
        if msg.get("state") in ("playing", "ended"):
            self._playback[turn] = msg["state"]
            while len(self._playback) > 50:  # bounded
                self._playback.pop(next(iter(self._playback)))

    def on_barge_in_metrics(self, msg: dict[str, Any]) -> None:
        turn = self._turns.get(int(msg.get("turn", -1)))
        if turn is None:
            return
        for k in ("stop_ms", "audible_stop_ms", "stale_chunks_ignored"):
            v = msg.get(k)
            if isinstance(v, (int, float)):
                turn.barge[k] = round(float(v), 1)
        if "stop_ms" in turn.barge:
            self.stats.record("barge_in_stop_ms", turn.barge["stop_ms"])
        if turn.logged:  # the answer was already logged (it finished generating before the interruption)
            self._append_log({"type": "barge_in", "session": self.session_id, "turn": turn.id,
                              "question": turn.question, "barge_in": turn.barge})
        else:
            self._log_turn(turn)
        self._turns.pop(turn.id, None)

    # ------------------------------------------------------------------ VAD end (session)
    async def on_speech_end(self, forced: bool = False) -> None:
        tx, self._tx = self._tx, None
        if tx is None:
            return
        end = mono_ms()
        spec, self._spec = self._spec, None
        if spec is not None and not spec.cancelled and not forced:
            # Keep generating, but only release once the final transcript confirms the question.
            spec.marks["speech_end"] = end
            self._spawn(self._verify_and_release(spec, tx, end))
            return
        if spec is not None:
            self._discard(spec)
        turn = self._new_turn(speculative=False)
        turn.task = self._spawn(self._run_turn(turn, tx.finish))
        turn.marks["speech_end"] = end
        self._release(turn)

    async def _verify_and_release(self, spec: Turn, tx: Transcriber, end: float) -> None:
        final = await tx.finish()
        spec.mark("asr_verified")
        await spec.transcribed.wait()  # the early transcript (normally ready long before)
        if not spec.cancelled and same_words(final, spec.question):
            self.counters["speculative_used"] += 1
            self._release(spec)
            return
        # The question changed (or the early start gave up): answer the final transcript instead.
        if not spec.cancelled:
            self.counters["speculative_mismatch"] += 1
            log.info("[%s] early transcript %r != final %r – restarting", self.session_id, spec.question, final)
            self._discard(spec)
        turn = self._new_turn(speculative=False)
        turn.marks["speech_end"] = end
        turn.mark("asr_verified")

        async def known() -> str:
            return final

        turn.task = self._spawn(self._run_turn(turn, known))
        self._release(turn)

    # ------------------------------------------------------------------ turn lifecycle
    def _new_turn(self, speculative: bool) -> Turn:
        turn = Turn(self._next_turn, self._utterance_id, speculative)
        self._next_turn += 1
        self._turns[turn.id] = turn
        return turn

    def _release(self, turn: Turn) -> None:
        """The end of speech is confirmed: this turn becomes the answer the user hears."""
        old = self._active
        if old is not None and old is not turn and not old.done:
            self._cancel(old, "superseded")  # a new question replaces an unfinished answer
            self.counters["superseded"] += 1
        self._active = turn
        turn.released = True
        held, turn.held = turn.held, []
        for item in held:
            self._out(turn, item)

    def _discard_spec(self) -> None:
        spec, self._spec = self._spec, None
        if spec is not None:
            self._discard(spec)

    def _discard(self, spec: Turn) -> None:
        if not spec.cancelled:
            self.counters["speculative_discarded"] += 1
        self._cancel(spec, "discarded")

    def _cancel(self, turn: Turn, reason: str) -> None:
        if turn.done or turn.cancelled:
            return
        turn.cancelled = True
        if turn.task is not None:
            turn.task.cancel()
        if turn.released:
            self.emit({"type": "turn.cancelled", "turn": turn.id, "reason": reason})
            self._remember(turn, interrupted=True)
            if turn.answer:  # its voice may still echo for a moment
                self._last_answer = turn.answer
                self._last_answer_until = mono_ms() + 1500
            if not turn.barged:  # barged turns are logged once the browser reports its timings
                self._log_turn(turn)
        else:
            self._turns.pop(turn.id, None)

    def _send(self, turn: Turn, item: dict[str, Any] | bytes) -> None:
        if turn.cancelled:
            return
        if turn.released:
            self._out(turn, item)
        else:
            turn.held.append(item)

    def _out(self, turn: Turn, item: dict[str, Any] | bytes) -> None:
        if isinstance(item, bytes):  # raw PCM: packed here so the timestamp is the real send time
            turn.mark("first_audio_sent")
            self.emit_bytes(pack_media(MediaKind.VOICE, turn.id, now_ms(), item))
        elif item.get("type") == "_finish":
            self._finish(turn)
        else:
            self.emit(item)

    async def _run_turn(self, turn: Turn, transcribe) -> None:
        try:
            await self._turn_body(turn, transcribe)
        except asyncio.CancelledError:
            raise
        except LLMError as exc:
            turn.error = str(exc)
            self.counters["errors"] += 1
            log.warning("[%s] turn %d: %s", self.session_id, turn.id, exc)
            self._send(turn, {"type": "turn.error", "turn": turn.id, "message": str(exc)})
        except Exception as exc:  # keep the session alive whatever happens in one turn
            turn.error = repr(exc)
            self.counters["errors"] += 1
            log.exception("[%s] turn %d crashed", self.session_id, turn.id)
            self._send(turn, {"type": "turn.error", "turn": turn.id, "message": "internal error while answering"})
        finally:
            turn.transcribed.set()
            if not turn.cancelled:
                turn.done = True
                turn.mark("done")
                if turn.released:
                    self._finish(turn)
                else:
                    # Finished before the end was confirmed: release() will flush it, then finish.
                    turn.held.append({"type": "_finish"})

    def _finish(self, turn: Turn) -> None:
        if turn.answer:
            self._last_answer = turn.answer
            start = turn.marks.get("first_audio_sent", mono_ms())
            self._last_answer_until = start + turn.audio_ms + 2000
        self.emit({"type": "turn.done", "turn": turn.id, "marks": self._public_marks(turn),
                   "answer": turn.answer, "audio_ms": round(turn.audio_ms)})
        self._remember(turn, interrupted=False)
        for name in ("asr_final", "llm_first_token", "first_piece", "tts_first_chunk", "first_audio_sent"):
            v = turn.since_end(name)
            if v is not None:
                self.stats.record(f"turn_{name}_ms", v)
        if turn.audio_ms == 0:  # nothing to play, so no browser timings will come
            self._log_turn(turn)

    async def _turn_body(self, turn: Turn, transcribe) -> None:
        question = await transcribe()
        turn.mark("asr_final")
        turn.question = question
        turn.transcribed.set()
        if turn.speculative and not turn.released and not looks_complete(question):
            # Probably mid-sentence: don't spend a Gemini call; the normal path answers at the end.
            self.counters["speculative_skipped_incomplete"] += 1
            turn.cancelled = True
            self._turns.pop(turn.id, None)
            return
        if not question:
            self.counters["empty"] += 1
            self._send(turn, {"type": "turn.empty", "turn": turn.id, "utterance_id": turn.utterance_id})
            return
        if mono_ms() < self._last_answer_until and looks_like_echo(question, self._last_answer):
            self.counters["echo_ignored"] += 1
            log.info("[%s] ignored echo of the assistant's own voice: %r", self.session_id, question)
            self._send(turn, {"type": "turn.empty", "turn": turn.id, "utterance_id": turn.utterance_id,
                              "reason": "echo"})
            return
        self.counters["questions"] += 1
        if self.llm is None:
            self._send(turn, self._start_msg(turn))
            raise LLMError("answers need a Gemini key – add GEMINI_API_KEY to .env and restart")

        conv = self.conversations.get(self.chat_id())
        memory = self.vision.memory
        since = conv.last_question_ts or 0.0
        turn.changes = [c for ts, c in memory.changes if ts > since] if conv.last_question_ts else []
        image = await self._image_for_question()
        turn.image_attached = image is not None
        messages = conv.build(question, memory.context_text(now_ms()), turn.changes, turn.image_attached)
        self._send(turn, self._start_msg(turn))

        pieces: asyncio.Queue[str | None] = asyncio.Queue()
        speaker = asyncio.create_task(self._speak(turn, pieces))
        # The LLM stream is read by its own task into a queue, so we can stop waiting for the
        # first full clause if the stream stalls (cancelling a read of the stream itself would break it).
        deltas: asyncio.Queue = asyncio.Queue()
        reader = asyncio.create_task(self._read_llm(self.llm.stream(SYSTEM_PROMPT, messages, image), deltas))
        stall = self.cfg.first_piece_stall_ms / 1000
        try:
            chunker = TextChunker(self.cfg.first_chunk_min_chars, first_max_chars=self.cfg.first_chunk_max_chars)
            turn.mark("llm_request")
            while True:
                waiting_first = stall > 0 and chunker.emitted == 0 and chunker.buf.strip() != ""
                try:
                    delta = await asyncio.wait_for(deltas.get(), stall if waiting_first else None)
                except TimeoutError:
                    for piece in chunker.flush():  # stream stalled: speak the words we have
                        chunker.emitted += 1
                        self.counters["first_piece_stall_flush"] = self.counters.get("first_piece_stall_flush", 0) + 1
                        turn.mark("first_piece")
                        pieces.put_nowait(piece)
                    continue
                if delta is None:
                    break
                if isinstance(delta, BaseException):
                    raise delta
                turn.mark("llm_first_token")
                turn.answer += delta
                self._send(turn, {"type": "turn.text", "turn": turn.id, "delta": delta})
                for piece in chunker.push(delta):
                    turn.mark("first_piece")
                    pieces.put_nowait(piece)
            turn.mark("llm_done")
            for piece in chunker.flush():
                turn.mark("first_piece")
                pieces.put_nowait(piece)
        finally:
            reader.cancel()
            pieces.put_nowait(None)
            if turn.cancelled:
                speaker.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            await asyncio.gather(speaker, return_exceptions=turn.cancelled)
        self.counters["answered"] += 1

    @staticmethod
    async def _read_llm(stream, out: asyncio.Queue) -> None:
        try:
            async for delta in stream:
                out.put_nowait(delta)
            out.put_nowait(None)
        except asyncio.CancelledError:
            await stream.aclose()
            raise
        except Exception as exc:  # handed to the turn, which reports it
            out.put_nowait(exc)

    def _start_msg(self, turn: Turn) -> dict[str, Any]:
        return {
            "type": "turn.start",
            "turn": turn.id,
            "utterance_id": turn.utterance_id,
            "question": turn.question,
            "changes_since_last": turn.changes,
            "image_attached": turn.image_attached,
            "speculative": turn.speculative,
            "sample_rate": self.tts.sample_rate if self.tts else None,
            "voice": self.tts.name if self.tts else None,
        }

    async def _speak(self, turn: Turn, pieces: asyncio.Queue[str | None]) -> None:
        """TTS consumer: synthesise each piece as soon as it arrives and stream it out."""
        if self.tts is None:
            while await pieces.get() is not None:
                pass
            return
        while (piece := await pieces.get()) is not None:
            turn.pieces += 1
            start = mono_ms()
            first = True
            async for pcm in self.tts.stream(piece):
                if first:
                    self.stats.record("tts_piece_ms", mono_ms() - start)  # text in -> first audio out
                    first = False
                turn.mark("tts_first_chunk")
                turn.audio_ms += 1000 * len(pcm) / self.tts.sample_rate
                self._send(turn, pcm.astype("<i2").tobytes())

    _REAL_CHANGES = ("initial", "scene_change", "timeout")

    async def _image_for_question(self) -> bytes | None:
        """Attach the newest camera frame only when the scene really changed and is not described yet.

        The image costs ~450 ms of extra model time, so it is skipped when the text is still valid:
        the newest keyframe is already described, or it only exists because of the small
        re-check made when the user started speaking (head movement etc.).
        """
        mem = self.vision.memory
        # The view is changing right now (e.g. the user is lifting a phone): the memory is behind,
        # so show the model the live camera frame.
        if self.vision.scene_changing:
            return await self.vision.latest_frame_jpeg()
        latest = mem.latest()
        if latest is None:
            return None
        if mem.current is None or mem.current.description is None:
            return await self.vision.latest_frame_jpeg() or latest.jpeg  # nothing described yet
        if latest.id == mem.current.id:
            return None
        newest_real = next((k for k in reversed(mem.keyframes) if k.reason in self._REAL_CHANGES), None)
        if newest_real is not None and newest_real.ts > mem.current.ts and newest_real.status != "described":
            # A real change happened after the current description (not described yet, or Gemini failed).
            return await self.vision.latest_frame_jpeg() or latest.jpeg
        return None

    def _remember(self, turn: Turn, interrupted: bool) -> None:
        if not turn.question or turn.speculative and not turn.released:
            return
        conv = self.conversations.get(self.chat_id())
        conv.add(turn.question, turn.answer.strip(), interrupted)
        conv.last_question_ts = now_ms()

    # ------------------------------------------------------------------ helpers
    async def _send_partial(self, tx: Transcriber, utterance_id: str | None) -> None:
        text = await tx.partial()
        if text and text != self._last_partial and tx is self._tx:
            self._last_partial = text
            self.emit({"type": "asr.partial", "utterance_id": utterance_id, "text": text})

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _public_marks(self, turn: Turn) -> dict[str, float | None]:
        names = ("pause", "asr_final", "asr_verified", "llm_request", "llm_first_token", "first_piece",
                 "tts_first_chunk", "first_audio_sent", "llm_done", "done", "barge_in")
        return {n: turn.since_end(n) for n in names}

    # ------------------------------------------------------------------ browser timings
    def on_client_metrics(self, msg: dict[str, Any]) -> None:
        turn = self._turns.get(int(msg.get("turn", -1)))
        if turn is None:
            return
        for k in ("ttfab_ms", "first_audible_ms", "ttfab_from_speech_ms", "playback_ms", "output_latency_ms"):
            v = msg.get(k)
            if isinstance(v, (int, float)):
                turn.client[k] = round(float(v), 1)
                if k in ("ttfab_ms", "first_audible_ms"):
                    self.stats.record(k, float(v))
        self._log_turn(turn)

    def _log_turn(self, turn: Turn) -> None:
        if turn.logged or self.turn_log is None or not turn.released:
            return
        turn.logged = True
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "session": self.session_id,
            "turn": turn.id,
            "question": turn.question,
            "answer": turn.answer.strip(),
            "speculative": turn.speculative,
            "image_attached": turn.image_attached,
            "cancelled": turn.cancelled,
            "error": turn.error,
            "llm": getattr(self.llm, "name", None),
            "server_ms": self._public_marks(turn),
            "client_ms": turn.client,
            "pieces": turn.pieces,
            "audio_ms": round(turn.audio_ms),
            "barge_in": turn.barge or None,
        }
        self._append_log(rec)
        if not turn.barged:
            self._turns.pop(turn.id, None)  # barged turns stay until the browser reports its timings

    def _append_log(self, rec: dict[str, Any]) -> None:
        if self.turn_log is None:
            return
        try:
            self.turn_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.turn_log, "a") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            log.exception("could not write %s", self.turn_log)

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "asr": self.asr.name if self.asr else None,
            "llm": getattr(self.llm, "name", None),
            "tts": self.tts.name if self.tts else None,
            "speculative": self.cfg.speculative,
            **self.counters,
            "llm_requests": getattr(self.llm, "counters", {}),
        }

    async def close(self) -> None:
        self._discard_spec()
        for t in list(self._turns.values()):
            if not t.done:
                self._cancel(t, "session_closed")
        for t in list(self._tasks):
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        for t in list(self._turns.values()):
            self._log_turn(t)
