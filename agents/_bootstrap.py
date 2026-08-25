import sys
from pathlib import Path

_COMPAT_DIR = Path(__file__).resolve().parent.parent / "compat_libs"


def ensure_runtime_compat():
    try:
        import uuid_utils  # noqa: F401
    except Exception:
        if str(_COMPAT_DIR) not in sys.path:
            sys.path.insert(0, str(_COMPAT_DIR))


ensure_runtime_compat()
