"""Phase 1 tests: wire protocol, VAD state machine, Silero model, and the full WebSocket path."""

from __future__ import annotations

import json
import time
import wave
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import settings
from backend.ingestion.vad import SileroModel, VADEventType, VADSegmenter
from backend.streaming.protocol import HEADER_SIZE, MediaKind, ProtocolError, pack_media, unpack_media

FIXTURE = Path(__file__).parent / "fixtures" / "speech_sample.wav"


def load_fixture() -> np.ndarray:
    if not FIXTURE.is_file():
        pytest.skip("run `python tools/make_test_audio.py` to create the speech fixture")
    with wave.open(str(FIXTURE)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


# --------------------------------------------------------------------------- protocol
def test_protocol_roundtrip():
    data = pack_media(MediaKind.VIDEO, 42, 1_700_000_000_123.5, b"jpegbytes")
    assert len(data) == HEADER_SIZE + 9
    pkt = unpack_media(data)
    assert (pkt.kind, pkt.seq, pkt.client_ts, pkt.payload) == (MediaKind.VIDEO, 42, 1_700_000_000_123.5, b"jpegbytes")


@pytest.mark.parametrize("bad", [b"", b"\x01\x00", b"\x09" + b"\x00" * 12])
def test_protocol_rejects_bad_frames(bad):
    with pytest.raises(ProtocolError):
        unpack_media(bad)


# --------------------------------------------------------------------------- segmenter
CFG = replace(settings.vad, threshold=0.5, neg_threshold=0.35, min_speech_ms=160, min_silence_ms=400, max_speech_s=30)


def run_probs(probs, cfg=CFG):
    seg = VADSegmenter(cfg, 32.0)
    return [e for p in probs if (e := seg.process(p))]


def test_segmenter_basic_start_end():
    probs = [0.0] * 10 + [0.9] * 30 + [0.0] * 20
    events = run_probs(probs)
    assert [e.type for e in events] == [VADEventType.SPEECH_START, VADEventType.SPEECH_END]
    start, end = events
    assert start.boundary_ms == 10 * 32  # actual start, not confirmation time
    assert start.detection_delay_ms == 5 * 32  # 160 ms / 32 ms = 5 chunks
    assert end.boundary_ms == 40 * 32
    assert end.detection_delay_ms == round(400 / 32) * 32
    assert end.start_ms == 320


def test_segmenter_ignores_short_blips():
    probs = [0.0] * 5 + [0.9] * 3 + [0.0] * 5 + [0.9] * 4 + [0.0] * 20  # never 5 consecutive
    assert run_probs(probs) == []


def test_segmenter_short_pause_does_not_split():
    probs = [0.9] * 20 + [0.1] * 8 + [0.9] * 20 + [0.0] * 20  # 256 ms pause < 400 ms
    events = run_probs(probs)
    assert [e.type for e in events] == [VADEventType.SPEECH_START, VADEventType.SPEECH_END]


def test_segmenter_hysteresis_band_keeps_speech():
    probs = [0.9] * 10 + [0.4] * 50  # between neg_threshold and threshold: still speech
    events = run_probs(probs)
    assert [e.type for e in events] == [VADEventType.SPEECH_START]


def test_segmenter_forced_split_on_max_length():
    cfg = replace(CFG, max_speech_s=1.0)
    events = run_probs([0.9] * 100, cfg)
    ends = [e for e in events if e.type is VADEventType.SPEECH_END]
    assert ends and all(e.forced for e in ends)


def test_segmenter_flush_closes_open_segment():
    seg = VADSegmenter(CFG, 32.0)
    for p in [0.9] * 10:
        seg.process(p)
    ev = seg.flush()
    assert ev is not None and ev.type is VADEventType.SPEECH_END and ev.forced
    assert seg.flush() is None


# --------------------------------------------------------------------------- silero model
@pytest.fixture(scope="module")
def model():
    return SileroModel(settings.vad.model_path)


def test_silero_silence_is_not_speech(model):
    vad = model.new_stream()
    probs = [vad(np.zeros(512, np.float32)) for _ in range(30)]
    assert max(probs) < 0.2


def test_silero_finds_both_utterances(model):
    pcm = load_fixture().astype(np.float32) / 32768.0
    vad, seg = model.new_stream(), VADSegmenter(settings.vad, 32.0)
    events = [e for i in range(len(pcm) // 512) if (e := seg.process(vad(pcm[i * 512 : (i + 1) * 512])))]
    starts = [e for e in events if e.type is VADEventType.SPEECH_START]
    ends = [e for e in events if e.type is VADEventType.SPEECH_END]
    assert len(starts) == 2 and len(ends) == 2
    # Fixture has 1.0 s of leading silence; allow one chunk of tolerance either way.
    assert abs(starts[0].boundary_ms - 1000) <= 64


def test_silero_stream_state_is_per_connection(model):
    """Two interleaved streams over one shared ONNX session must not affect each other."""
    pcm = load_fixture().astype(np.float32) / 32768.0
    a, b, ref = model.new_stream(), model.new_stream(), model.new_stream()
    for i in range(100):
        chunk = pcm[i * 512 : (i + 1) * 512]
        pa = a(chunk)
        b(np.random.default_rng(i).normal(0, 0.1, 512).astype(np.float32))
        assert pa == pytest.approx(ref(chunk), abs=1e-6)


# --------------------------------------------------------------------------- websocket end-to-end
def _jpeg() -> bytes:
    img = np.full((240, 320, 3), 128, np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_websocket_end_to_end():
    from backend.main import app

    pcm = load_fixture()
    jpeg = _jpeg()
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "hello", "audio": {"sample_rate": 16000}}))
        # Other messages (e.g. vision.status) may arrive first; wait for "ready".
        for _ in range(10):
            if json.loads(ws.receive_text())["type"] == "ready":
                break
        else:
            pytest.fail("no ready message")

        # Deliberately odd packet sizes (not multiples of 512 samples or even bytes) to exercise re-chunking.
        raw = pcm.tobytes()
        step, seq = 1500 * 2 + 1, 0
        for off in range(0, len(raw), step):
            ws.send_bytes(pack_media(MediaKind.AUDIO, seq, time.time() * 1000, raw[off : off + step]))
            seq += 1
            if seq % 10 == 0:
                ws.send_bytes(pack_media(MediaKind.VIDEO, seq // 10, time.time() * 1000, jpeg))
        ws.send_bytes(b"\x07garbage")  # must be rejected without killing the session
        ws.send_text(json.dumps({"type": "ping", "client_ts": 1.0}))

        events, stats, got_pong = [], None, False
        deadline = time.time() + 10
        while time.time() < deadline and not (len(events) >= 4 and stats and got_pong):
            raw_msg = ws.receive()
            if raw_msg.get("text") is None:
                continue  # binary assistant voice (Phase 3) – not part of this test
            msg = json.loads(raw_msg["text"])
            if msg["type"].startswith("vad."):
                events.append(msg)
            elif msg["type"] == "stats" and msg["audio"]["chunks_processed"] >= len(pcm) // 512:
                stats = msg
            elif msg["type"] == "pong":
                got_pong = True
        ws.send_text(json.dumps({"type": "stop"}))

    assert [e["type"] for e in events] == ["vad.speech_start", "vad.speech_end"] * 2
    assert all(e["utterance_id"] for e in events)
    assert got_pong
    assert stats is not None
    assert stats["audio"]["chunks_in"] == len(pcm) // 512
    assert stats["audio"]["chunks_dropped"] == 0
    assert stats["audio"]["segments"] == 2
    assert stats["video"]["decoded"] >= 1 and stats["video"]["decode_errors"] == 0
    assert stats["protocol_errors"] == 1
