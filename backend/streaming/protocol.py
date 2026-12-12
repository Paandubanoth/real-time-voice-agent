"""Wire protocol shared by the browser and the backend.

Binary WebSocket frames carry media:

    offset  size  type      field
    0       1     uint8     kind       (1 = audio, 2 = video)
    1       4     uint32 LE seq        (per-kind sequence number, starts at 0)
    5       8     float64 LE client_ts (client epoch ms when the media was captured)
    13      ...   bytes     payload

    audio payload: mono 16 kHz PCM, int16 little-endian
    video payload: one JPEG image

Text frames carry JSON control messages / events: {"type": "...", ...}.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

HEADER = struct.Struct("<BId")
HEADER_SIZE = HEADER.size  # 13


class MediaKind(IntEnum):
    AUDIO = 1
    VIDEO = 2


class ProtocolError(ValueError):
    pass


@dataclass(slots=True)
class MediaPacket:
    kind: MediaKind
    seq: int
    client_ts: float
    payload: bytes


def pack_media(kind: MediaKind, seq: int, client_ts: float, payload: bytes) -> bytes:
    return HEADER.pack(int(kind), seq & 0xFFFFFFFF, client_ts) + payload


def unpack_media(data: bytes) -> MediaPacket:
    if len(data) < HEADER_SIZE:
        raise ProtocolError(f"binary frame too short ({len(data)} bytes)")
    kind_raw, seq, client_ts = HEADER.unpack_from(data, 0)
    try:
        kind = MediaKind(kind_raw)
    except ValueError as exc:
        raise ProtocolError(f"unknown media kind {kind_raw}") from exc
    return MediaPacket(kind, seq, client_ts, data[HEADER_SIZE:])
