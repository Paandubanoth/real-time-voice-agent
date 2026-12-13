"""One `Session` per WebSocket connection.

Tasks per session (all independent, all cancelled together on disconnect):

    receive loop  -> demux binary media / JSON control
    audio.run     -> VAD over the audio queue
    video.run     -> JPEG decode over the video queue -> vision pipeline (analysis, keyframes)
    vision.run    -> vision-model worker (describes keyframes, one request at a time)
    turns         -> Phase 3 TurnPipeline: ASR while you speak, then LLM -> TTS per question
                     (its tasks are spawned per turn, see streaming/pipeline.py)
    sender        -> the only coroutine that writes to the socket
    stats loop    -> periodic metrics snapshot to the UI
    level loop    -> ~10 Hz VAD probability / mic level for the meter

Outbound messages (JSON text and binary assistant voice) go through a bounded priority queue
(streaming/outbox.py: urgent barge-in messages overtake everything; a cancelled answer's queued
audio is deleted) so a slow client can never make
the pipeline block or grow memory without bound.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
import wave
from pathlib import Path
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from backend.config import Settings
from backend.evaluation.latency import LatencyStats, now_ms
from backend.ingestion.audio_stream import AudioStream, SpeechSegment, VADNotification
from backend.ingestion.vad import SileroModel, VADEventType
from backend.ingestion.video_stream import VideoStream
from backend.intelligence.context_manager import ConversationStore
from backend.intelligence import Intelligence
from backend.streaming.outbox import Outbox
from backend.streaming.pipeline import TurnPipeline
from backend.vision.describer import VisionDescriber
from backend.vision.vision_pipeline import VisionPipeline
from backend.streaming.protocol import MediaKind, ProtocolError, unpack_media

log = logging.getLogger(__name__)

_LEVEL_INTERVAL_S = 0.1


class Session:
    def __init__(
        self,
        ws: WebSocket,
        model: SileroModel,
        settings: Settings,
        describer: VisionDescriber | None = None,
        intelligence: Intelligence | None = None,
    ) -> None:
        self.ws = ws
        self.settings = settings
        self.id = uuid.uuid4().hex[:8]
        self.stats = LatencyStats()
        self.started_wall = time.time()
        self._outbox = Outbox(settings.outbound_queue_max)
        self.vision = VisionPipeline(settings.vision, self.stats, describer, self.send)
        self.chat_id: str | None = None
        ai = intelligence
        self.turns = TurnPipeline(
            settings.intelligence,
            ai.asr if ai else None,
            ai.llm if ai else None,
            ai.tts if ai else None,
            self.vision,
            ai.conversations if ai else ConversationStore(),
            self.stats,
            self.send,
            self.send_bytes,
            lambda: self.chat_id,
            settings.turn_log,
            self.id,
            emit_urgent=self.send_urgent,
            purge_voice=self._outbox.purge_turn,
        )
        self.audio = AudioStream(model, settings.audio, settings.vad, self._on_vad, self.stats,
                                 listener=self.turns, pause_ms=settings.intelligence.pause_ms)
        self.video = VideoStream(settings.video, self.stats, on_frame=self.vision.on_frame)
        self._utterance = 0
        self._current_utterance: str | None = None
        self._client_stats: dict[str, Any] = {}
        self._protocol_errors = 0
        self._background: set[asyncio.Task] = set()
        self._voice_bytes = 0

    # ------------------------------------------------------------------ lifecycle
    async def run(self) -> None:
        await self.ws.accept()
        log.info("[%s] connected from %s", self.id, self.ws.client)
        tasks = [
            asyncio.create_task(self.audio.run(), name=f"{self.id}-audio"),
            asyncio.create_task(self.video.run(), name=f"{self.id}-video"),
            asyncio.create_task(self._sender(), name=f"{self.id}-sender"),
            asyncio.create_task(self._stats_loop(), name=f"{self.id}-stats"),
            asyncio.create_task(self._level_loop(), name=f"{self.id}-level"),
            asyncio.create_task(self.vision.run(), name=f"{self.id}-vision"),
        ]
        receiver = asyncio.create_task(self._receive_loop(), name=f"{self.id}-recv")
        try:
            # Runs until the client leaves. A worker that finishes normally (e.g. the vision
            # worker when no model is configured) is fine; one that crashes ends the session
            # instead of leaving it half-broken.
            pending = {receiver, *tasks}
            while receiver in pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                crashed = [t for t in done if t is not receiver and not t.cancelled() and t.exception()]
                for t in crashed:
                    log.error("[%s] task %s crashed", self.id, t.get_name(), exc_info=t.exception())
                if crashed:
                    break
        finally:
            for t in [receiver, *tasks]:
                t.cancel()
            await asyncio.gather(receiver, *tasks, return_exceptions=True)
            # Workers are stopped, so closing an open segment cannot race with VAD.
            await self.audio.flush()
            await self.turns.close()
            await asyncio.gather(*self._background, return_exceptions=True)
            if self.ws.client_state is WebSocketState.CONNECTED:
                try:
                    await self.ws.close(code=1000)
                except Exception:  # peer already gone
                    pass
            self._log_summary()

    async def _receive_loop(self) -> None:
        try:
            while True:
                msg = await self.ws.receive()
                if msg["type"] == "websocket.disconnect":
                    return
                if (data := msg.get("bytes")) is not None:
                    self._on_binary(data)
                    # Yield so the VAD consumer can drain a burst (e.g. after a network
                    # stall) instead of the bounded queue dropping the oldest audio.
                    await asyncio.sleep(0)
                elif (text := msg.get("text")) is not None:
                    if not await self._on_text(text):
                        return
        except WebSocketDisconnect:
            return

    # ------------------------------------------------------------------ inbound
    def _on_binary(self, data: bytes) -> None:
        try:
            pkt = unpack_media(data)
        except ProtocolError as exc:
            self._protocol_errors += 1
            log.warning("[%s] bad media frame: %s", self.id, exc)
            return
        if pkt.kind is MediaKind.AUDIO:
            self.audio.push(pkt.payload, pkt.seq, pkt.client_ts)
        elif pkt.kind is MediaKind.VIDEO:
            self.video.push(pkt.payload, pkt.seq, pkt.client_ts)
        else:
            self._protocol_errors += 1  # voice frames only go server -> browser

    async def _on_text(self, text: str) -> bool:
        """Returns False when the client asked to end the session."""
        try:
            msg = json.loads(text)
            kind = msg["type"]
        except (ValueError, KeyError, TypeError):
            self._protocol_errors += 1
            self.send({"type": "error", "message": "invalid JSON control message"})
            return True

        if kind == "hello":
            client_audio = msg.get("audio", {})
            if client_audio.get("sample_rate", 16_000) != self.settings.audio.sample_rate:
                self.send({"type": "error", "message": "audio must be 16 kHz mono int16"})
            log.info("[%s] hello: %s", self.id, {k: v for k, v in msg.items() if k != "type"})
            self.send(self._ready_message())
        elif kind == "ping":
            self.send({"type": "pong", "client_ts": msg.get("client_ts"), "server_ts": now_ms()})
        elif kind == "client_stats":
            self._client_stats = msg.get("stats", {})
        elif kind == "chat":
            # The UI switched to (or created) a conversation. Phase 3 resets / restores
            # conversation memory here; for now the session just records which chat is active.
            self.chat_id = str(msg.get("chat_id") or "")[:64] or None
            log.info("[%s] active chat: %s", self.id, self.chat_id)
            self.send({"type": "chat.ack", "chat_id": self.chat_id})
        elif kind == "playback":
            # Browser: the answer audio of a turn started / finished playing (Phase 4 needs to know).
            self.turns.on_playback(msg)
        elif kind == "barge_in.client":
            # Browser timings for one interruption (audio stopped how fast).
            self.turns.on_barge_in_metrics(msg)
        elif kind == "turn.client":
            # Browser timings for one answer: first audio byte received, first audible sound.
            self.turns.on_client_metrics(msg)
        elif kind == "vision.context":
            # What the LLM would be told about the camera right now (Phase 3 uses the same text).
            text = self.vision.memory.context_text(now_ms())
            self.send({"type": "vision.context", "text": text, "memory": self.vision.memory.snapshot()})
        elif kind == "stop":
            log.info("[%s] client requested stop", self.id)
            return False
        else:
            self.send({"type": "error", "message": f"unknown message type {kind!r}"})
        return True

    def _ready_message(self) -> dict[str, Any]:
        a, v = self.settings.audio, self.settings.vad
        return {
            "type": "ready",
            "session_id": self.id,
            "audio": {"sample_rate": a.sample_rate, "chunk_samples": a.chunk_samples},
            "vision": {
                "model": self.vision.describer.name if self.vision.describer else None,
                "fps": self.settings.vision.fps_active,
            },
            "assistant": self.turns.snapshot(),
            "vad": {
                "threshold": v.threshold,
                "neg_threshold": v.neg_threshold,
                "min_speech_ms": v.min_speech_ms,
                "min_silence_ms": v.min_silence_ms,
                "pre_roll_ms": v.pre_roll_ms,
            },
        }

    # ------------------------------------------------------------------ events
    async def _on_vad(self, n: VADNotification) -> None:
        ev = n.event
        if ev.type is VADEventType.SPEECH_START:
            self._utterance += 1
            self._current_utterance = f"{self.id}-u{self._utterance}"
            # The user started talking: make sure the visual context is fresh by the time
            # they finish (re-check the newest frame against the keyframe with low thresholds).
            self.vision.request_fresh("speech_start")
            self.turns.bind_utterance(self._current_utterance)
        msg: dict[str, Any] = {
            "type": f"vad.{ev.type.value}",
            "utterance_id": self._current_utterance,
            "chat_id": self.chat_id,
            "boundary_ms": round(ev.boundary_ms, 1),
            "confirmed_ms": round(ev.confirmed_ms, 1),
            "detection_delay_ms": round(ev.detection_delay_ms, 1),
            "trigger_client_ts": n.trigger.client_ts,
            "server_lag_ms": round(n.server_lag_ms, 3),
            "server_ts": now_ms(),
        }
        if n.segment is not None:
            msg["duration_ms"] = round(n.segment.duration_ms, 1)
            msg["audio_ms"] = round(1000 * n.segment.pcm.size / self.settings.audio.sample_rate, 1)
            msg["forced"] = n.segment.forced
            if self.settings.save_segments:
                name = f"{self._current_utterance}.wav"
                task = asyncio.create_task(asyncio.to_thread(self._save_wav, n.segment, name))
                self._background.add(task)
                task.add_done_callback(self._background.discard)
                msg["saved_as"] = f"recordings/{name}"
        log.info(
            "[%s] %s at %.0f ms (delay %.0f ms, server lag %.2f ms)%s",
            self.id,
            ev.type.value,
            ev.boundary_ms,
            ev.detection_delay_ms,
            n.server_lag_ms,
            f" duration {n.segment.duration_ms:.0f} ms" if n.segment else "",
        )
        self.send(msg)
        if ev.type is VADEventType.SPEECH_END:
            # Phase 3: answer the question (or release the answer that was started early).
            await self.turns.on_speech_end(forced=n.segment.forced if n.segment else False)

    def _save_wav(self, seg: SpeechSegment, name: str) -> None:
        d: Path = self.settings.recordings_dir
        d.mkdir(parents=True, exist_ok=True)
        with wave.open(str(d / name), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.settings.audio.sample_rate)
            w.writeframes(seg.pcm.tobytes())

    # ------------------------------------------------------------------ outbound
    def send(self, msg: dict[str, Any], droppable: bool = False) -> None:
        """Queue a JSON message. Never blocks. Droppable messages (meters) are shed first."""
        self._outbox.put(json.dumps(msg), droppable=droppable)

    def send_urgent(self, msg: dict[str, Any]) -> None:
        """Queue a JSON message ahead of everything already waiting (barge-in)."""
        self._outbox.put_urgent(json.dumps(msg))

    def send_bytes(self, data: bytes) -> None:
        """Queue a binary frame (assistant voice), tagged with its turn so it can be purged."""
        turn = int.from_bytes(data[1:5], "little") if data[:1] == bytes([MediaKind.VOICE]) else None
        self._voice_bytes += len(data)
        self._outbox.put(data, turn=turn)

    async def _sender(self) -> None:
        while True:
            item = await self._outbox.get()
            if isinstance(item, bytes):
                await self.ws.send_bytes(item)
            else:
                await self.ws.send_text(item)

    async def _level_loop(self) -> None:
        while True:
            await asyncio.sleep(_LEVEL_INTERVAL_S)
            c = self.audio.counters
            self.send(
                {
                    "type": "level",
                    "vad_prob": round(c.last_prob, 3),
                    "rms": round(c.last_rms, 4),
                    "in_speech": self.audio.segmenter.in_speech,
                },
                droppable=True,
            )

    async def _stats_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.stats_interval_s)
            self.send({"type": "stats", **self.snapshot()}, droppable=True)

    def snapshot(self) -> dict[str, Any]:
        a, v = self.audio.counters, self.video.counters
        chunk_s = self.settings.audio.chunk_ms / 1000
        return {
            "uptime_s": round(time.time() - self.started_wall, 1),
            "audio": {
                "packets": a.packets,
                "chunks_in": a.chunks_in,
                "chunks_processed": a.chunks_processed,
                "chunks_dropped": a.chunks_dropped,
                "seq_gaps": a.seq_gaps,
                "seconds_received": round(a.chunks_in * chunk_s, 1),
                "speech_seconds": round(a.speech_chunks * chunk_s, 1),
                "segments": a.segments,
                "queue_depth": self.audio.queue_depth,
            },
            "video": {
                "received": v.received,
                "decoded": v.decoded,
                "dropped": v.dropped,
                "decode_errors": v.decode_errors,
                "resolution": f"{v.width}x{v.height}" if v.width else None,
                "kbytes": round(v.bytes / 1024, 1),
                "seconds_since_last_frame": self.video.seconds_since_last_frame(),
            },
            "vision": self.vision.snapshot(),
            "assistant": {**self.turns.snapshot(), "voice_kbytes": round(self._voice_bytes / 1024, 1)},
            "outbox_dropped": self._outbox.dropped,
            "outbox_purged": self._outbox.purged,
            "protocol_errors": self._protocol_errors,
            "timings": self.stats.summaries(),
        }

    def _log_summary(self) -> None:
        snap = self.snapshot()
        log.info("[%s] session ended: %s", self.id, json.dumps(snap))
        if self._client_stats:
            log.info("[%s] client stats: %s", self.id, json.dumps(self._client_stats))
