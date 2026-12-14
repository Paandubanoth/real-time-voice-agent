"""Per-session vision pipeline.

    decoded frame ─► FrameAnalyzer (thread) ─► KeyframeSelector ─┬─ skip (counted by reason)
                                                                  └─ keyframe ─► VisualMemory
                                                                                   └─► describe worker ─► VLM
    selector state ─► desired capture fps ─► "video.config" to the browser (dynamic sampling)

The describe worker keeps at most one VLM request in flight. If several
keyframes arrive while it is busy, only the newest is described (older ones
are marked "skipped"), and calls are spaced by at least `vlm_min_interval_s`.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any, Callable

import cv2
import numpy as np

from backend.config import VisionConfig
from backend.evaluation.latency import LatencyStats, mono_ms, now_ms
from backend.ingestion.video_stream import VideoFrame
from backend.vision.describer import DescriberError, VisionDescriber
from backend.vision.frame_processor import Action, Decision, FrameAnalyzer, KeyframeSelector
from backend.vision.visual_buffer import Keyframe, VisualMemory

log = logging.getLogger(__name__)

Emit = Callable[[dict[str, Any]], None]


def image_tokens(width: int, height: int) -> int:
    """Approximate vision-token cost of one image (Anthropic guidance: width*height/750)."""
    return max(1, round(width * height / 750))


def estimate_text_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))  # rough English average; used only for relative comparison


class VisionPipeline:
    def __init__(self, cfg: VisionConfig, stats: LatencyStats, describer: VisionDescriber | None, emit: Emit) -> None:
        self.cfg = cfg
        self.stats = stats
        self.describer = describer
        self.emit = emit
        self.analyzer = FrameAnalyzer(cfg)
        self.selector = KeyframeSelector(cfg, self.analyzer)
        self.memory = VisualMemory(cfg.keyframes_kept, cfg.changes_kept)
        self._fps: float | None = None
        self._latest: VideoFrame | None = None  # newest decoded camera frame (for questions about "now")
        self._pending: Keyframe | None = None
        self._wake = asyncio.Event()
        self._last_call_mono = 0.0
        self.vlm_calls = 0
        self.vlm_failures = 0
        self.vlm_skipped_superseded = 0
        self.vlm_image_tokens = 0
        self.raw_image_tokens = 0  # what sending every analyzed frame would have cost
        self.last_error: str | None = None

    # ------------------------------------------------------------------ frames
    async def on_frame(self, frame: VideoFrame) -> None:
        self._latest = frame
        loop = asyncio.get_running_loop()
        start = mono_ms()
        features = await loop.run_in_executor(None, self.analyzer.analyze, frame.image)
        self.stats.record("frame_analyze_ms", mono_ms() - start)
        w, h = frame.shape
        self.raw_image_tokens += image_tokens(w, h)

        decision = self.selector.process(frame.client_ts, features, frame)
        if decision.action is Action.KEYFRAME:
            await self._on_keyframe(decision)
        elif decision.reason == "verified" and self.memory.current is not None:
            self.memory.current.verified_ts = frame.client_ts
        # Arrival on the server -> decision made (queueing + decode + analysis).
        self.stats.record("frame_pipeline_ms", mono_ms() - frame.recv_mono)
        self._update_fps(frame.client_ts)

    @property
    def scene_changing(self) -> bool:
        """True while the camera view is changing and no new keyframe has been chosen yet."""
        return self.selector.state.value == "changing"

    async def latest_frame_jpeg(self) -> bytes | None:
        """The newest camera frame as a 512 px JPEG (used when the memory is not up to date)."""
        frame = self._latest
        if frame is None:
            return None
        loop = asyncio.get_running_loop()
        jpeg, _thumb, _size = await loop.run_in_executor(None, self._encode, frame.image)
        return jpeg

    def request_fresh(self, reason: str) -> None:
        """Make sure the next frame is checked against the keyframe with low thresholds."""
        self.selector.request_refresh(reason)

    def _update_fps(self, ts: float) -> None:
        fps = self.selector.desired_fps(ts)
        if fps != self._fps:
            self._fps = fps
            self.emit({"type": "video.config", "fps": fps, "state": self.selector.state.value})

    async def _on_keyframe(self, decision: Decision) -> None:
        frame: VideoFrame = decision.chosen.payload  # type: ignore[assignment]
        loop = asyncio.get_running_loop()
        jpeg, thumb, (w, h) = await loop.run_in_executor(None, self._encode, frame.image)
        ch = decision.change
        kf = Keyframe(
            id=self.memory.new_id(),
            ts=frame.client_ts,
            reason=decision.reason,
            width=w,
            height=h,
            jpeg=jpeg,
            thumb_b64=thumb,
            pixel_change=ch.pixel_frac if ch else 1.0,
            hist_change=ch.hist if ch else 1.0,
            sharpness=decision.chosen.features.sharpness,
        )
        self.memory.add_keyframe(kf)
        log.info("keyframe #%d (%s) pixel=%.3f hist=%.3f", kf.id, kf.reason, kf.pixel_change, kf.hist_change)
        if self.describer is None:
            kf.status = "no_model"
        else:
            if self._pending is not None:
                self._pending.status = "skipped"
                self.vlm_skipped_superseded += 1
            self._pending = kf
            self._wake.set()
        self.emit({"type": "vision.keyframe", "keyframe": kf.public()})

    def _encode(self, image: np.ndarray) -> tuple[bytes, str, tuple[int, int]]:
        h, w = image.shape[:2]
        tw = min(w, self.cfg.vlm_image_width)
        th = round(h * tw / w)
        resized = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA) if tw != w else image
        ok, jpeg = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 80])
        sw = self.cfg.thumb_width
        thumb = cv2.resize(image, (sw, round(h * sw / w)), interpolation=cv2.INTER_AREA)
        ok2, tjpg = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 60])
        return jpeg.tobytes(), "data:image/jpeg;base64," + base64.b64encode(tjpg.tobytes()).decode(), (tw, th)

    # ------------------------------------------------------------------ VLM worker
    async def run(self) -> None:
        if self.describer is None:
            self.emit({"type": "vision.status", "model": None,
                       "message": "Vision model not configured – add GEMINI_API_KEY to .env to get scene descriptions."})
            return
        self.emit({"type": "vision.status", "model": self.describer.name, "message": "ready"})
        while True:
            await self._wake.wait()
            self._wake.clear()
            # Space calls out; a newer keyframe arriving during the wait replaces the pending one.
            wait = self.cfg.vlm_min_interval_s - (mono_ms() - self._last_call_mono) / 1000
            if wait > 0:
                await asyncio.sleep(wait)
            kf, self._pending = self._pending, None
            if kf is None:
                continue
            await self._describe(kf)

    async def _describe(self, kf: Keyframe) -> None:
        previous = self.memory.current.description if self.memory.current else None
        self._last_call_mono = mono_ms()
        self.vlm_calls += 1
        self.vlm_image_tokens += image_tokens(kf.width, kf.height)
        start = mono_ms()
        try:
            desc = await self.describer.describe(kf.jpeg, previous)  # type: ignore[union-attr]
        except DescriberError as exc:
            kf.status, kf.error = "failed", str(exc)
            self.vlm_failures += 1
            self.last_error = str(exc)
            log.warning("vision model failed for keyframe #%d: %s", kf.id, exc)
            self.emit({"type": "vision.error", "keyframe_id": kf.id, "message": str(exc)})
            return
        except Exception as exc:  # unexpected – keep the pipeline alive
            kf.status, kf.error = "failed", repr(exc)
            self.vlm_failures += 1
            self.last_error = repr(exc)
            log.exception("vision model crashed for keyframe #%d", kf.id)
            self.emit({"type": "vision.error", "keyframe_id": kf.id, "message": "vision model error"})
            return
        kf.vlm_ms = mono_ms() - start
        self.stats.record("vlm_describe_ms", kf.vlm_ms)
        changes = self.memory.set_description(kf, desc)
        context = self.memory.context_text(now_ms())
        self.emit({
            "type": "vision.scene",
            "keyframe": kf.public(),
            "changes": changes,
            "context": context,
            "context_tokens": estimate_text_tokens(context),
        })

    # ------------------------------------------------------------------ metrics
    def snapshot(self) -> dict[str, Any]:
        c = self.selector.counters
        analyzed = c.analyzed
        return {
            "state": self.selector.state.value,
            "fps": self._fps,
            "analyzed": analyzed,
            "keyframes": c.keyframes,
            "keyframe_reasons": c.keyframe_reasons,
            "skipped": c.skipped,
            "filter_rate": round(1 - c.keyframes / analyzed, 4) if analyzed else None,
            "model": self.describer.name if self.describer else None,
            "vlm_calls": self.vlm_calls,
            "vlm_failures": self.vlm_failures,
            "vlm_superseded": self.vlm_skipped_superseded,
            "vlm_image_tokens": self.vlm_image_tokens,
            "raw_image_tokens": self.raw_image_tokens,
            "objects_known": len(self.memory.objects),
            "last_error": self.last_error,
        }
