"""Compact visual memory.

Instead of keeping (and later sending) every frame, the assistant remembers:

* a few recent **keyframes** – JPEG for the vision model + a tiny thumbnail for the UI
* the **current scene** – the newest described keyframe (summary, objects, main object)
* an **object registry** – every object ever seen with first/last-seen times, so
  "the object I showed earlier" can be resolved after it has left the view
* a **change log** – "laptop appeared", "water bottle disappeared", with timestamps

`context_text()` renders all of that as a few hundred characters of text for the
LLM (Phase 3), bounded in size no matter how long the session runs.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

# The user themself is not an object they are "holding".
_PEOPLE = {"person", "man", "woman", "boy", "girl", "people", "face", "user", "hand"}


@dataclass(slots=True)
class SceneDescription:
    summary: str
    objects: list[str]
    main_object: str = ""
    activity: str = ""
    visible_text: str = ""

    @staticmethod
    def normalise(name: str) -> str:
        return " ".join(name.lower().strip().strip(".").split())

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SceneDescription":
        objects, seen = [], set()
        for o in d.get("objects") or []:
            n = cls.normalise(str(o))
            if n and n not in seen:
                seen.add(n)
                objects.append(n)
        return cls(
            summary=str(d.get("summary", "")).strip(),
            objects=objects[:15],
            main_object=cls.normalise(str(d.get("main_object", ""))),
            activity=str(d.get("activity", "")).strip(),
            visible_text=str(d.get("visible_text", "")).strip()[:200],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "objects": self.objects,
            "main_object": self.main_object,
            "activity": self.activity,
            "visible_text": self.visible_text,
        }


@dataclass(slots=True)
class Keyframe:
    id: int
    ts: float  # client capture time, epoch ms
    reason: str
    width: int
    height: int
    jpeg: bytes  # resized for the vision model
    thumb_b64: str  # small JPEG for the UI
    pixel_change: float
    hist_change: float
    sharpness: float
    status: str = "pending"  # pending | described | failed | skipped | no_model
    description: SceneDescription | None = None
    vlm_ms: float | None = None
    error: str | None = None
    verified_ts: float = 0.0  # last time a refresh confirmed the scene still looks like this

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "ts": self.ts,
            "reason": self.reason,
            "status": self.status,
            "size": f"{self.width}x{self.height}",
            "pixel_change": round(self.pixel_change, 3),
            "hist_change": round(self.hist_change, 3),
            "thumb": self.thumb_b64,
            "description": self.description.to_dict() if self.description else None,
            "vlm_ms": round(self.vlm_ms, 1) if self.vlm_ms is not None else None,
            "error": self.error,
        }


@dataclass(slots=True)
class SeenObject:
    name: str
    first_seen: float
    last_seen: float
    times_seen: int = 1


class VisualMemory:
    def __init__(self, keyframes_kept: int = 6, changes_kept: int = 20) -> None:
        self.keyframes: deque[Keyframe] = deque(maxlen=keyframes_kept)
        self.objects: dict[str, SeenObject] = {}
        self.changes: deque[tuple[float, str]] = deque(maxlen=changes_kept)
        self.current: Keyframe | None = None  # newest *described* keyframe
        self._next_id = 1

    def new_id(self) -> int:
        i, self._next_id = self._next_id, self._next_id + 1
        return i

    def add_keyframe(self, kf: Keyframe) -> None:
        self.keyframes.append(kf)

    def latest(self) -> Keyframe | None:
        return self.keyframes[-1] if self.keyframes else None

    def get(self, kf_id: int) -> Keyframe | None:
        return next((k for k in self.keyframes if k.id == kf_id), None)

    def set_description(self, kf: Keyframe, desc: SceneDescription) -> list[str]:
        """Store a description; returns the human-readable changes it caused."""
        kf.description = desc
        kf.status = "described"
        previous = self.current
        if previous is not None and previous.ts > kf.ts:
            # An older keyframe finished after a newer one: keep it in history only.
            self._register(desc.objects, kf.ts)
            return []
        self.current = kf
        changes: list[str] = []
        if previous is None or previous.description is None:
            changes.append(f"first view: {desc.summary}")
        else:
            before, after = set(previous.description.objects), set(desc.objects)
            appeared = [o for o in desc.objects if o not in before]
            gone = [o for o in previous.description.objects if o not in after]
            if appeared:
                changes.append("appeared: " + ", ".join(appeared))
            if gone:
                changes.append("disappeared: " + ", ".join(gone))
            if desc.main_object and desc.main_object not in _PEOPLE \
                    and desc.main_object != previous.description.main_object:
                changes.append(f"now holding/centred: {desc.main_object}")
        for c in changes:
            self.changes.append((kf.ts, c))
        self._register(desc.objects, kf.ts)
        return changes

    def _register(self, objects: list[str], ts: float) -> None:
        for name in objects:
            seen = self.objects.get(name)
            if seen is None:
                self.objects[name] = SeenObject(name, ts, ts)
            else:
                seen.last_seen = max(seen.last_seen, ts)
                seen.times_seen += 1

    # ------------------------------------------------------------------ context for the LLM
    def context_text(self, now_ms: float, max_changes: int = 5, max_earlier: int = 8) -> str:
        """Compact, bounded text summary of what the camera has seen."""
        lines: list[str] = []
        latest = self.latest()
        cur = self.current
        if cur is None or cur.description is None:
            if latest is None:
                return "VISUAL CONTEXT: no camera frames received yet."
            return "VISUAL CONTEXT: camera is on, scene not described yet."
        d = cur.description
        age = (now_ms - max(cur.ts, cur.verified_ts)) / 1000
        lines.append(f"CURRENT VIEW (checked {age:.0f}s ago): {d.summary}")
        if d.main_object:
            lines.append(f"Main object (held/centred): {d.main_object}")
        if d.objects:
            lines.append("Visible objects: " + ", ".join(d.objects))
        if d.activity:
            lines.append(f"Activity: {d.activity}")
        if d.visible_text:
            lines.append(f"Visible text: {d.visible_text}")
        if latest is not None and latest.id != cur.id and latest.status == "pending":
            lines.append("Note: the scene just changed; a newer description is being prepared.")

        recent = list(self.changes)[-max_changes:]
        if recent:
            lines.append("RECENT CHANGES: " + "; ".join(f"[{(now_ms - t) / 1000:.0f}s ago] {c}" for t, c in recent))
        earlier = sorted(
            (o for o in self.objects.values() if o.name not in set(d.objects)),
            key=lambda o: o.last_seen,
            reverse=True,
        )[:max_earlier]
        if earlier:
            lines.append("SEEN EARLIER (no longer visible): " + ", ".join(
                f"{o.name} ({(now_ms - o.last_seen) / 1000:.0f}s ago)" for o in earlier))
        return "\n".join(lines)

    def snapshot(self) -> dict[str, Any]:
        cur = self.current
        return {
            "current": cur.public() if cur else None,
            "keyframes": [k.public() for k in self.keyframes],
            "objects": [
                {"name": o.name, "first_seen": o.first_seen, "last_seen": o.last_seen, "times_seen": o.times_seen}
                for o in sorted(self.objects.values(), key=lambda o: o.last_seen, reverse=True)
            ],
            "changes": [{"ts": t, "text": c} for t, c in self.changes],
        }
