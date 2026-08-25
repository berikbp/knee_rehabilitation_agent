"""Pure-Python stand-in for uuid_utils.compat.

The compiled extension shipped with uuid_utils is blocked by an Application
Control policy on some Windows machines. This shim provides only what
langchain_core needs (uuid7) so imports keep working.
"""

import os
import time
import uuid


def uuid7():
    timestamp_ms = time.time_ns() // 1_000_000

    raw = bytearray(os.urandom(16))
    raw[0] = (timestamp_ms >> 40) & 0xFF
    raw[1] = (timestamp_ms >> 32) & 0xFF
    raw[2] = (timestamp_ms >> 24) & 0xFF
    raw[3] = (timestamp_ms >> 16) & 0xFF
    raw[4] = (timestamp_ms >> 8) & 0xFF
    raw[5] = timestamp_ms & 0xFF
    raw[6] = 0x70 | (raw[6] & 0x0F)
    raw[8] = 0x80 | (raw[8] & 0x3F)

    return uuid.UUID(bytes=bytes(raw))
