"""Phase 2 tests: frame analysis, keyframe selection, dynamic sampling, visual memory, VLM worker."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import settings
from backend.evaluation.latency import LatencyStats
from backend.evaluation.synthetic_video import default_script, render
from backend.ingestion.video_stream import VideoFrame
from backend.streaming.protocol import MediaKind, pack_media
from backend.vision.describer import DescriberError
from backend.vision.frame_processor import Action, FrameAnalyzer, KeyframeSelector
from backend.vision.vision_pipeline import VisionPipeline
from backend.vision.visual_buffer import Keyframe, SceneDescription, VisualMemory

CFG = settings.vision


def frames(fps: float = 8.0, seed: int = 1):
    return list(render(default_script(), fps=fps, seed=seed))


# --------------------------------------------------------------------------- analysis
def test_analyzer_noise_is_not_change_but_swap_is():
    fs = frames()
    an = FrameAnalyzer(CFG)
    a, b = an.analyze(fs[8].image), an.analyze(fs[16].image)  # both: static bottle, different noise
    same = an.compare(a, b)
    assert not same.exceeds(CFG.change_pixel_frac, CFG.change_hist)
    laptop = an.analyze(fs[int(6 * 8)].image)  # 6 s: static laptop
    diff = an.compare(a, laptop)
    assert diff.exceeds(CFG.change_pixel_frac, CFG.change_hist)


def test_analyzer_ignores_global_brightness_change():
    img = frames()[10].image
    an = FrameAnalyzer(CFG)
    brighter = np.clip(img.astype(np.float32) * 1.2, 0, 255).astype(np.uint8)
    ch = an.compare(an.analyze(img), an.analyze(brighter))
    assert not ch.exceeds(CFG.change_pixel_frac, CFG.change_hist)


# --------------------------------------------------------------------------- selector
def run_selector(fs, cfg=CFG):
    an = FrameAnalyzer(cfg)
    sel = KeyframeSelector(cfg, an)
    out = []
    for f in fs:
        d = sel.process(f.ts_ms, an.analyze(f.image), f)
        if d.action is Action.KEYFRAME:
            out.append((f.ts_ms / 1000, d))
    return sel, out


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_selector_one_clean_keyframe_per_real_change(seed):
    script = default_script()
    sel, kfs = run_selector(frames(seed=seed))
    assert len(kfs) == len(script.scene_changes_s)
    expected_objects = [("water bottle",), ("laptop",), ("phone",), ()]
    for (commit_s, d), gt, objs in zip(kfs, script.scene_changes_s, expected_objects):
        assert gt <= commit_s <= gt + 2.5
        assert d.chosen.payload.truth.objects == objs
        assert d.chosen.payload.truth.segment not in ("swap", "pass_through", "dark")
    assert sel.counters.skipped.get("dark", 0) > 0


def test_refresh_verifies_unchanged_scene_and_catches_small_change():
    fs = frames()
    an = FrameAnalyzer(CFG)
    sel = KeyframeSelector(CFG, an)
    for f in fs[:24]:  # 3 s of static bottle -> initial keyframe
        sel.process(f.ts_ms, an.analyze(f.image), f)
    assert sel.counters.keyframes == 1

    sel.request_refresh("speech_start")
    d = sel.process(fs[24].ts_ms, an.analyze(fs[24].image), fs[24])
    assert d.action is Action.SKIP and d.reason == "verified"

    # A small change (below the normal threshold) is caught when a refresh is pending.
    img = fs[25].image.copy()
    cv2.rectangle(img, (500, 300), (560, 360), (0, 0, 255), -1)
    feat = an.analyze(img)
    ch = an.compare(feat, sel.keyframe.features)
    assert not ch.exceeds(CFG.change_pixel_frac, CFG.change_hist)
    assert ch.exceeds(CFG.refresh_pixel_frac, CFG.refresh_hist)
    sel.request_refresh("speech_start")
    d = sel.process(fs[25].ts_ms, feat, None)
    assert d.action is Action.KEYFRAME and d.reason == "speech_start"


def test_dynamic_fps_goes_idle_when_scene_is_static():
    fs = frames()
    an = FrameAnalyzer(CFG)
    sel = KeyframeSelector(CFG, an)
    assert sel.desired_fps(0) == CFG.fps_active  # no keyframe yet
    for f in fs[:16]:  # 2 s of static bottle -> keyframe committed at ~0.6 s
        sel.process(f.ts_ms, an.analyze(f.image), f)
    assert sel.desired_fps(fs[16].ts_ms) == CFG.fps_normal  # recently changed
    still = fs[20].image
    t = fs[16].ts_ms
    while t < 0.6e3 + CFG.idle_after_s * 1000 + 500:  # keep the same scene for > idle_after_s
        sel.process(t, an.analyze(still), None)
        t += 125
    assert sel.desired_fps(t) == CFG.fps_idle


# --------------------------------------------------------------------------- memory
def kf(i: int, ts: float) -> Keyframe:
    return Keyframe(i, ts, "scene_change", 512, 384, b"", "", 0.5, 0.5, 100.0)


def test_memory_tracks_changes_and_earlier_objects():
    m = VisualMemory()
    k1, k2 = kf(1, 1_000), kf(2, 9_000)
    m.add_keyframe(k1)
    m.set_description(k1, SceneDescription("A bottle on a desk.", ["water bottle", "desk"], "water bottle"))
    m.add_keyframe(k2)
    changes = m.set_description(k2, SceneDescription("A laptop on a desk.", ["laptop", "desk"], "laptop"))
    assert "appeared: laptop" in changes and "disappeared: water bottle" in changes
    text = m.context_text(now_ms=11_000)
    assert "CURRENT VIEW" in text and "laptop" in text
    assert "SEEN EARLIER" in text and "water bottle" in text  # resolves "the object I showed earlier"
    assert m.objects["desk"].times_seen == 2


def test_memory_late_old_description_does_not_replace_current():
    m = VisualMemory()
    old, new = kf(1, 1_000), kf(2, 2_000)
    m.add_keyframe(old)
    m.add_keyframe(new)
    m.set_description(new, SceneDescription("laptop", ["laptop"]))
    assert m.set_description(old, SceneDescription("bottle", ["water bottle"])) == []
    assert m.current is new
    assert "water bottle" in m.objects


def test_context_text_stays_bounded():
    m = VisualMemory(keyframes_kept=6, changes_kept=20)
    for i in range(200):
        k = kf(i, i * 1000.0)
        m.add_keyframe(k)
        m.set_description(k, SceneDescription(f"scene {i}", [f"object {i}", f"thing {i}"]))
    assert len(m.keyframes) == 6 and len(m.changes) == 20
    assert len(m.context_text(now_ms=200_000)) < 1200


def test_scene_description_normalises_names():
    d = SceneDescription.from_dict({"summary": " x ", "objects": ["Laptop", "laptop.", " Water  Bottle "],
                                    "main_object": "Laptop", "activity": "", "visible_text": ""})
    assert d.objects == ["laptop", "water bottle"] and d.main_object == "laptop"


# --------------------------------------------------------------------------- pipeline + VLM worker
class FakeDescriber:
    name = "fake"

    def __init__(self, delay: float = 0.0, fail: bool = False) -> None:
        self.delay, self.fail, self.calls = delay, fail, 0

    async def describe(self, jpeg, previous):
        self.calls += 1
        await asyncio.sleep(self.delay)
        if self.fail:
            raise DescriberError("boom")
        return SceneDescription(f"scene {self.calls}", [f"object {self.calls}"], f"object {self.calls}")


def video_frames(fs):
    return [VideoFrame(i, f.ts_ms, 0.0, f.image) for i, f in enumerate(fs)]


async def drive(pipeline: VisionPipeline, fs, settle: float = 0.3):
    worker = asyncio.create_task(pipeline.run())
    for vf in video_frames(fs):
        await pipeline.on_frame(vf)
    await asyncio.sleep(settle)
    worker.cancel()
    await asyncio.gather(worker, return_exceptions=True)


def test_pipeline_describes_keyframes_and_sends_fps_hints():
    msgs = []
    cfg = replace(CFG, vlm_min_interval_s=0.0)
    p = VisionPipeline(cfg, LatencyStats(), FakeDescriber(), msgs.append)
    asyncio.run(drive(p, frames()))
    types = [m["type"] for m in msgs]
    assert types.count("vision.keyframe") == 4
    assert types.count("vision.scene") == 4
    fps_values = {m["fps"] for m in msgs if m["type"] == "video.config"}
    assert CFG.fps_active in fps_values and CFG.fps_idle in fps_values
    snap = p.snapshot()
    assert snap["keyframes"] == 4 and snap["vlm_calls"] == 4 and snap["filter_rate"] > 0.9
    assert snap["vlm_image_tokens"] < snap["raw_image_tokens"] / 20
    scene = [m for m in msgs if m["type"] == "vision.scene"][-1]
    assert "CURRENT VIEW" in scene["context"]


def test_pipeline_busy_model_describes_only_newest_keyframe():
    msgs = []
    slow = FakeDescriber(delay=0.2)
    cfg = replace(CFG, vlm_min_interval_s=0.0)
    p = VisionPipeline(cfg, LatencyStats(), slow, msgs.append)

    async def scenario():
        worker = asyncio.create_task(p.run())
        await asyncio.sleep(0)
        for i in range(3):  # three keyframes in quick succession while the model is busy
            k = kf(i + 1, i * 100.0)
            p.memory.add_keyframe(k)
            if p._pending is not None:
                p._pending.status = "skipped"
                p.vlm_skipped_superseded += 1
            p._pending = k
            p._wake.set()
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.6)
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)

    asyncio.run(scenario())
    assert slow.calls == 2  # the first (already in flight) and the newest; the middle one was superseded
    assert p.vlm_skipped_superseded == 1
    assert p.memory.current.id == 3


def test_pipeline_survives_model_failure_and_works_without_model():
    msgs = []
    p = VisionPipeline(replace(CFG, vlm_min_interval_s=0.0), LatencyStats(), FakeDescriber(fail=True), msgs.append)
    asyncio.run(drive(p, frames()[:40]))
    assert any(m["type"] == "vision.error" for m in msgs)
    assert p.snapshot()["vlm_failures"] >= 1

    msgs = []
    p = VisionPipeline(CFG, LatencyStats(), None, msgs.append)
    asyncio.run(drive(p, frames()[:40]))
    assert msgs[0]["type"] == "vision.status" and msgs[0]["model"] is None
    kfs = [m for m in msgs if m["type"] == "vision.keyframe"]
    assert kfs and kfs[0]["keyframe"]["status"] == "no_model"


# --------------------------------------------------------------------------- websocket end-to-end
def test_websocket_vision_end_to_end():
    from backend.main import app

    fs = frames()[: 8 * 8]  # first 8 s: bottle -> swap -> laptop
    with TestClient(app) as client:
        app.state.describer = FakeDescriber()
        try:
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"type": "hello"}))
                for i, f in enumerate(fs):
                    jpeg = cv2.imencode(".jpg", f.image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                    ws.send_bytes(pack_media(MediaKind.VIDEO, i, f.ts_ms, jpeg))
                    time.sleep(0.005)  # let the server keep up (video queue keeps only the newest 2)
                got: dict[str, list] = {}
                deadline = time.time() + 10
                while time.time() < deadline and len(got.get("vision.scene", [])) < 2:
                    m = json.loads(ws.receive_text())
                    got.setdefault(m["type"], []).append(m)
                ws.send_text(json.dumps({"type": "vision.context"}))
                while True:
                    m = json.loads(ws.receive_text())
                    if m["type"] == "vision.context":
                        break
                ws.send_text(json.dumps({"type": "stop"}))
        finally:
            app.state.describer = None
    assert len(got.get("vision.keyframe", [])) >= 2
    assert len(got.get("vision.scene", [])) >= 2
    assert got.get("video.config")
    assert got["vision.keyframe"][0]["keyframe"]["thumb"].startswith("data:image/jpeg;base64,")
    assert "CURRENT VIEW" in m["text"]
