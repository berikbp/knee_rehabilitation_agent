"""Session-scoped data cache.

Tools write authoritative numeric results here so that graph nodes can read
ground-truth values directly instead of trusting LLM-generated text.
"""

import threading

_lock = threading.Lock()
_store: dict = {}


def put(session_id: str, key: str, value):
    with _lock:
        _store.setdefault(session_id, {})[key] = value


def get(session_id: str, key: str, default=None):
    with _lock:
        return _store.get(session_id, {}).get(key, default)


def has(session_id: str, key: str) -> bool:
    return get(session_id, key) is not None


def clear(session_id: str | None = None):
    with _lock:
        if session_id is None:
            _store.clear()
        else:
            _store.pop(session_id, None)
