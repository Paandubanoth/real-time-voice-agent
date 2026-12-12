"""Frame analysis and keyframe selection (pure OpenCV / NumPy, no I/O).

FrameAnalyzer   – turns a BGR frame into a few cheap features:
                  a small blurred grayscale image, an H-S colour histogram,
                  sharpness (Laplacian variance) and mean brightness.
compare()       – change between two feature sets:
                  * pixel_frac: fraction of pixels whose brightness-normalised
                    intensity changed by > pixel_delta (structure change)
                  * hist: Bhattacharyya distance of the H-S histograms
                    (colour/content change; ignores brightness, so auto-exposure
                    flicker does not count)
KeyframeSelector – decides which frames are worth sending to the vision model:

    STABLE ──(change vs keyframe > threshold)──► CHANGING
    CHANGING: wait until frame-to-frame motion stays low for `settle_ms`,
              then commit the sharpest settled frame as the new keyframe.
              If the scene returns to the old keyframe → back to STABLE, no call.
              If motion never stops → commit the sharpest frame after max wait.
    request_refresh(): at the next frame, commit a keyframe if *anything*
              changed (lower thresholds), else just mark the keyframe verified.

All timestamps are client capture times (ms), so decisions follow the real
frame cadence regardless of network jitter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

from backend.config import VisionConfig


@dataclass(slots=True)
class FrameFeatures:
    gray: np.ndarray  # small, blurred, int16, mean-subtracted
    hist: np.ndarray  # normalised H-S histogram (float32)
    sharpness: float
    brightness: float


@dataclass(slots=True)
class Change:
    pixel_frac: float
    hist: float

    def exceeds(self, pixel_frac: float, hist: float) -> bool:
        return self.pixel_frac > pixel_frac or self.hist > hist


class FrameAnalyzer:
    def __init__(self, cfg: VisionConfig) -> None:
        self.cfg = cfg

    def analyze(self, image: np.ndarray) -> FrameFeatures:
        h, w = image.shape[:2]
        aw = self.cfg.analysis_width
        ah = max(1, round(h * aw / w))
        small = cv2.resize(image, (aw, ah), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        brightness = float(blurred.mean())
        # Subtract the mean so a global exposure change does not look like a scene change.
        norm = blurred.astype(np.int16) - int(round(brightness))

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)

        # Sharpness at 2x analysis width: enough detail to tell motion blur from a crisp frame.
        sw = min(w, aw * 2)
        sharp_src = cv2.cvtColor(cv2.resize(image, (sw, max(1, round(h * sw / w))), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(sharp_src, cv2.CV_64F).var())
        return FrameFeatures(norm, hist, sharpness, brightness)

    def compare(self, a: FrameFeatures, b: FrameFeatures) -> Change:
        if a.gray.shape != b.gray.shape:
            return Change(1.0, 1.0)  # resolution changed: treat as a new scene
        diff = np.abs(a.gray - b.gray)
        pixel_frac = float(np.count_nonzero(diff > self.cfg.pixel_delta)) / diff.size
        hist = float(cv2.compareHist(a.hist, b.hist, cv2.HISTCMP_BHATTACHARYYA))
        return Change(pixel_frac, hist)


class SelectorState(str, Enum):
    STABLE = "stable"
    CHANGING = "changing"


class Action(str, Enum):
    KEYFRAME = "keyframe"
    SKIP = "skip"


@dataclass(slots=True)
class Candidate:
    ts: float
    features: FrameFeatures
    payload: object  # whatever the caller wants back (e.g. the decoded frame)


@dataclass(slots=True)
class Decision:
    action: Action
    reason: str  # keyframe: initial|scene_change|timeout|<refresh reason> ; skip: redundant|motion|settling|dark|reverted|verified
    change: Change | None = None
    motion: float | None = None
    chosen: Candidate | None = None  # the frame to keep (may be an earlier, sharper frame)


@dataclass
class SelectorCounters:
    analyzed: int = 0
    keyframes: int = 0
    skipped: dict[str, int] = field(default_factory=dict)
    keyframe_reasons: dict[str, int] = field(default_factory=dict)
    refresh_verified: int = 0


class KeyframeSelector:
    def __init__(self, cfg: VisionConfig, analyzer: FrameAnalyzer) -> None:
        self.cfg = cfg
        self.analyzer = analyzer
        self.state = SelectorState.STABLE
        self.counters = SelectorCounters()
        self.keyframe: Candidate | None = None
        self._prev: FrameFeatures | None = None
        self._change_start: float | None = None
        self._settled_since: float | None = None
        self._candidates: list[Candidate] = []
        self._refresh_reason: str | None = None
        self._last_change_ts: float = 0.0

    def request_refresh(self, reason: str = "refresh") -> None:
        self._refresh_reason = reason

    def desired_fps(self, now_ts: float) -> float:
        if self.state is SelectorState.CHANGING or self.keyframe is None:
            return self.cfg.fps_active
        if now_ts - self._last_change_ts > self.cfg.idle_after_s * 1000:
            return self.cfg.fps_idle
        return self.cfg.fps_normal

    def process(self, ts: float, features: FrameFeatures, payload: object = None) -> Decision:
        self.counters.analyzed += 1
        motion = self.analyzer.compare(features, self._prev).pixel_frac if self._prev is not None else 1.0
        self._prev = features
        cand = Candidate(ts, features, payload)

        if features.brightness < self.cfg.dark_mean:
            self._reset_settling()
            return self._skip("dark", motion=motion)

        if self.keyframe is None:
            change = Change(1.0, 1.0)
        else:
            change = self.analyzer.compare(features, self.keyframe.features)

        if self.state is SelectorState.STABLE:
            if change.exceeds(self.cfg.change_pixel_frac, self.cfg.change_hist):
                self.state = SelectorState.CHANGING
                self._change_start = ts
                self._last_change_ts = ts
                self._reset_settling()
            elif self._refresh_reason is not None:
                reason, self._refresh_reason = self._refresh_reason, None
                if change.exceeds(self.cfg.refresh_pixel_frac, self.cfg.refresh_hist):
                    return self._commit(cand, reason, change, motion)
                self.counters.refresh_verified += 1
                return self._skip("verified", change, motion)  # scene confirmed unchanged
            else:
                return self._skip("redundant", change, motion)

        # CHANGING
        self._last_change_ts = ts
        if self.keyframe is not None and not change.exceeds(self.cfg.change_pixel_frac, self.cfg.change_hist) \
                and motion < self.cfg.settle_motion_frac:
            # Scene went back to what we already have (e.g. a hand passed through).
            self.state = SelectorState.STABLE
            self._reset_settling()
            return self._skip("reverted", change, motion)

        if motion < self.cfg.settle_motion_frac:
            if self._settled_since is None:
                self._settled_since = ts
            self._candidates.append(cand)
            if ts - self._settled_since >= self.cfg.settle_ms:
                best = max(self._candidates, key=lambda c: c.features.sharpness)
                reason = "initial" if self.keyframe is None else "scene_change"
                return self._commit(best, reason, change, motion)
        else:
            self._reset_settling()

        if self._change_start is not None and ts - self._change_start >= self.cfg.max_settle_wait_ms:
            pool = self._candidates or [cand]
            best = max(pool, key=lambda c: c.features.sharpness)
            return self._commit(best, "timeout" if self.keyframe is not None else "initial", change, motion)

        return self._skip("settling" if self._settled_since is not None else "motion", change, motion)

    # ------------------------------------------------------------------ helpers
    def _commit(self, cand: Candidate, reason: str, change: Change, motion: float) -> Decision:
        self.keyframe = cand
        self.state = SelectorState.STABLE
        self._change_start = None
        self._refresh_reason = None
        self._reset_settling()
        self.counters.keyframes += 1
        self.counters.keyframe_reasons[reason] = self.counters.keyframe_reasons.get(reason, 0) + 1
        return Decision(Action.KEYFRAME, reason, change, motion, cand)

    def _skip(self, reason: str, change: Change | None = None, motion: float | None = None) -> Decision:
        self.counters.skipped[reason] = self.counters.skipped.get(reason, 0) + 1
        return Decision(Action.SKIP, reason, change, motion)

    def _reset_settling(self) -> None:
        self._settled_since = None
        self._candidates = []
