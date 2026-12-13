"""Outgoing message queue for one WebSocket (server -> browser), with priorities.

Three kinds of items share one connection:

    urgent   – e.g. "barge_in": must overtake everything already queued (Phase 4)
    normal   – events and assistant voice chunks, in order
    droppable– meters / stats: shed first when the queue is full

Voice chunks are tagged with their turn id, so when an answer is cancelled its
not-yet-sent audio can be removed (`purge_turn`) – stale audio never leaves the server.

Bounded: when full, a droppable item is refused, otherwise the oldest normal item
is dropped (and counted), so memory and delay can never grow without limit.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass


@dataclass(slots=True)
class _Item:
    data: str | bytes
    turn: int | None = None  # set for assistant voice chunks


class Outbox:
    def __init__(self, maxsize: int) -> None:
        self.maxsize = maxsize
        self._urgent: deque[_Item] = deque()
        self._normal: deque[_Item] = deque()
        self._ready = asyncio.Event()
        self.dropped = 0
        self.purged = 0

    def __len__(self) -> int:
        return len(self._urgent) + len(self._normal)

    def put(self, data: str | bytes, droppable: bool = False, turn: int | None = None) -> None:
        if len(self._normal) >= self.maxsize:
            if droppable:
                self.dropped += 1
                return
            self._normal.popleft()
            self.dropped += 1
        self._normal.append(_Item(data, turn))
        self._ready.set()

    def put_urgent(self, data: str | bytes) -> None:
        self._urgent.append(_Item(data))
        self._ready.set()

    def purge_turn(self, turn: int) -> int:
        """Remove queued voice chunks of a cancelled answer. Returns how many were removed."""
        before = len(self._normal)
        self._normal = deque(i for i in self._normal if i.turn != turn)
        removed = before - len(self._normal)
        self.purged += removed
        return removed

    async def get(self) -> str | bytes:
        while not (self._urgent or self._normal):
            self._ready.clear()
            await self._ready.wait()
        return (self._urgent or self._normal).popleft().data
