"""Synthetic webcam footage with ground truth, for testing and benchmarking the vision filter.

Simulates the nuisances a real webcam produces – sensor noise, 1 px camera jitter,
auto-exposure drift, lighting flicker, a hand moving through the frame, objects
being swapped, the lens being covered – on a fixed timeline where we know
exactly when the scene *really* changed and what is visible in every frame.

    from backend.evaluation.synthetic_video import default_script, render
    for frame in render(default_script(), fps=8):
        frame.ts_ms, frame.image, frame.truth
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import cv2
import numpy as np

W, H = 640, 480


@dataclass(slots=True)
class Segment:
    start_s: float
    end_s: float
    kind: str  # static | swap | flicker | pass_through | dark | hold_tremor
    obj: str | None = None  # object on the desk / in hand at the END of the segment
    note: str = ""


@dataclass(slots=True)
class Truth:
    objects: tuple[str, ...]
    hand_visible: bool
    dark: bool
    segment: str


@dataclass(slots=True)
class SynthFrame:
    ts_ms: float
    image: np.ndarray
    truth: Truth


@dataclass
class Script:
    segments: list[Segment]
    # Ground-truth moments when a new stable scene begins (seconds).
    scene_changes_s: list[float] = field(default_factory=list)
    duration_s: float = 0.0


def default_script() -> Script:
    seg = [
        Segment(0, 4, "static", "water bottle", "bottle on desk"),
        Segment(4, 5, "swap", "laptop", "hand takes bottle away, puts laptop down"),
        Segment(5, 8, "static", "laptop"),
        Segment(8, 10, "flicker", "laptop", "lighting flicker ±15 %"),
        Segment(10, 11, "pass_through", "laptop", "hand passes in front and leaves"),
        Segment(11, 12, "swap", "phone", "laptop removed, hand brings a phone"),
        Segment(12, 16, "hold_tremor", "phone", "user holds the phone up, small tremor"),
        Segment(16, 18, "dark", "phone", "lens covered"),
        Segment(18, 20, "hold_tremor", "phone", "uncovered: same phone scene again"),
        Segment(20, 21, "swap", None, "phone taken away"),
        Segment(21, 24, "static", None, "empty desk"),
    ]
    return Script(seg, scene_changes_s=[0.0, 5.0, 12.0, 21.0], duration_s=24.0)


# ---------------------------------------------------------------------- drawing
_rng_bg = np.random.default_rng(7)
_BACKGROUND: np.ndarray | None = None


def _background() -> np.ndarray:
    global _BACKGROUND
    if _BACKGROUND is None:
        img = np.zeros((H, W, 3), np.uint8)
        img[: H // 2] = (150, 160, 170)  # wall
        for y in range(H // 2, H):  # wooden desk gradient
            t = (y - H // 2) / (H // 2)
            img[y] = (60 + 30 * t, 100 + 40 * t, 140 + 50 * t)
        texture = _rng_bg.normal(0, 6, (H, W, 1))
        img = np.clip(img + texture, 0, 255).astype(np.uint8)
        cv2.rectangle(img, (40, 40), (180, 150), (90, 120, 80), -1)  # a picture on the wall
        _BACKGROUND = img
    return _BACKGROUND.copy()


def _draw_object(img: np.ndarray, name: str, cx: int, cy: int, scale: float = 1.0) -> None:
    s = scale
    if name == "water bottle":
        cv2.rectangle(img, (int(cx - 25 * s), int(cy - 90 * s)), (int(cx + 25 * s), int(cy + 60 * s)), (200, 120, 40), -1)
        cv2.rectangle(img, (int(cx - 12 * s), int(cy - 115 * s)), (int(cx + 12 * s), int(cy - 90 * s)), (240, 240, 240), -1)
        cv2.rectangle(img, (int(cx - 25 * s), int(cy - 20 * s)), (int(cx + 25 * s), int(cy + 10 * s)), (255, 255, 255), -1)
    elif name == "laptop":
        cv2.rectangle(img, (int(cx - 130 * s), int(cy - 110 * s)), (int(cx + 130 * s), int(cy + 40 * s)), (50, 50, 55), -1)
        cv2.rectangle(img, (int(cx - 118 * s), int(cy - 98 * s)), (int(cx + 118 * s), int(cy + 28 * s)), (180, 130, 90), -1)
        cv2.rectangle(img, (int(cx - 150 * s), int(cy + 40 * s)), (int(cx + 150 * s), int(cy + 60 * s)), (120, 120, 125), -1)
    elif name == "phone":
        cv2.rectangle(img, (int(cx - 45 * s), int(cy - 85 * s)), (int(cx + 45 * s), int(cy + 85 * s)), (20, 20, 20), -1)
        cv2.rectangle(img, (int(cx - 38 * s), int(cy - 72 * s)), (int(cx + 38 * s), int(cy + 70 * s)), (230, 170, 60), -1)


def _draw_hand(img: np.ndarray, cx: int, cy: int) -> None:
    cv2.ellipse(img, (cx, cy), (55, 70), 0, 0, 360, (120, 150, 200), -1)  # palm (skin tone, BGR)
    cv2.rectangle(img, (cx - 35, cy + 50), (cx + 35, H + 10), (100, 130, 180), -1)  # arm


def _segment_at(script: Script, t: float) -> tuple[Segment, Segment | None]:
    prev = None
    for s in script.segments:
        if s.start_s <= t < s.end_s:
            return s, prev
        prev = s
    return script.segments[-1], prev


def render(script: Script, fps: float = 8.0, seed: int = 1) -> Iterator[SynthFrame]:
    rng = np.random.default_rng(seed)
    gain = 1.0
    n = int(script.duration_s * fps)
    desk = (W // 2, int(H * 0.68))
    held = (W // 2, int(H * 0.45))
    for i in range(n):
        t = i / fps
        seg, prev = _segment_at(script, t)
        p = (t - seg.start_s) / (seg.end_s - seg.start_s)  # progress within segment 0..1
        img = _background()
        objects: tuple[str, ...] = ()
        hand = False

        if seg.kind in ("static", "flicker") and seg.obj:
            _draw_object(img, seg.obj, *desk)
            objects = (seg.obj,)
        elif seg.kind == "hold_tremor" and seg.obj:
            dx, dy = rng.integers(-2, 3, 2)
            _draw_object(img, seg.obj, held[0] + dx, held[1] + dy, 1.4)
            _draw_hand(img, held[0] + dx + 20, held[1] + dy + 90)
            objects, hand = (seg.obj,), True
        elif seg.kind == "swap":
            old = prev.obj if prev else None
            # first half: hand comes in and carries the old object out to the right
            # second half: hand brings the new object in from the right and leaves
            if p < 0.5:
                q = p / 0.5
                x = int(desk[0] + q * (W * 0.8))
                if old:
                    _draw_object(img, old, x, desk[1] - int(q * 40))
                    objects = (old,)
                _draw_hand(img, x + 10, desk[1] + 40)
            else:
                q = (p - 0.5) / 0.5
                target = held if seg.obj == "phone" else desk
                x = int(W * 1.1 - q * (W * 1.1 - target[0]))
                if seg.obj:
                    _draw_object(img, seg.obj, x, target[1], 1.4 if seg.obj == "phone" else 1.0)
                    objects = (seg.obj,)
                if q < 0.85 or seg.obj == "phone":
                    _draw_hand(img, x + 20, target[1] + 90)
            hand = True
        elif seg.kind == "pass_through":
            if seg.obj:
                _draw_object(img, seg.obj, *desk)
                objects = (seg.obj,)
            x = int(-80 + p * (W + 160))
            _draw_hand(img, x, int(H * 0.5))
            hand = True
        elif seg.kind == "dark":
            img[:] = (6, 6, 6)
            objects = ()

        # --- camera nuisances ---
        gain = float(np.clip(gain + rng.normal(0, 0.004), 0.95, 1.05))  # auto-exposure drift
        g = gain
        if seg.kind == "flicker":
            g *= 1 + 0.15 * np.sin(2 * np.pi * 3 * t)
        img = img.astype(np.float32) * g
        if seg.kind != "dark":
            sx, sy = rng.integers(-1, 2, 2)  # 1 px jitter
            img = np.roll(img, (int(sy), int(sx)), axis=(0, 1))
        if hand and seg.kind in ("swap", "pass_through"):
            img = cv2.blur(img, (9, 1))  # motion blur
        img += rng.normal(0, 3, img.shape)  # sensor noise
        frame = np.clip(img, 0, 255).astype(np.uint8)
        yield SynthFrame(t * 1000.0, frame, Truth(objects, hand, seg.kind == "dark", seg.kind))
