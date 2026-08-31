"""Serve the local Knee Rehab Assessment platform.

The server intentionally uses only the Python standard library so it can be
started immediately after installing the project's existing requirements.
It serves the small frontend in ``platform/`` and exposes two JSON endpoints:
``/api/sessions`` and ``/api/assess``.
"""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from agents import build_graph


PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "platform"
SESSIONS_PATH = PROJECT_ROOT / "data" / "sessions.json"
HOST = "127.0.0.1"
PORT = 8000
MAX_BODY_BYTES = 1_000_000

_graph = None
_graph_lock = threading.Lock()
_assessment_lock = threading.Lock()


def _sessions() -> dict[str, dict[str, Any]]:
    return json.loads(SESSIONS_PATH.read_text(encoding="utf-8-sig"))


def _get_graph():
    global _graph
    if _graph is None:
        with _graph_lock:
            if _graph is None:
                _graph = build_graph()
    return _graph


def _json_safe_state(state: dict[str, Any]) -> dict[str, Any]:
    """Expose useful structured evidence without returning raw sensor arrays."""
    keys = (
        "plan",
        "sensor_status",
        "signal_quality",
        "emg_metrics",
        "imu_metrics",
        "asymmetry_metrics",
        "model_prediction",
        "retrieved_evidence",
        "rehab_assessment",
        "safety_result",
        "final_report",
        "tool_calls",
        "errors",
    )
    return {key: state.get(key) for key in keys if key in state}


class PlatformHandler(BaseHTTPRequestHandler):
    server_version = "KneeRehabPlatform/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}")

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def _send_file(self, filename: str) -> None:
        allowed = {
            "": ("index.html", "text/html; charset=utf-8"),
            "index.html": ("index.html", "text/html; charset=utf-8"),
            "styles.css": ("styles.css", "text/css; charset=utf-8"),
            "app.js": ("app.js", "text/javascript; charset=utf-8"),
        }
        file_info = allowed.get(filename)
        if file_info is None:
            self._send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)
            return
        path = FRONTEND_DIR / file_info[0]
        try:
            content = path.read_bytes()
        except OSError:
            self._send_json({"error": "Frontend file is unavailable."}, HTTPStatus.NOT_FOUND)
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", file_info[1])
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        route = urlparse(self.path).path
        if route == "/api/health":
            self._send_json({"ok": True, "service": "knee-rehab-platform"})
            return
        if route == "/api/sessions":
            sessions = _sessions()
            items = [
                {
                    "session_id": session_id,
                    "patient_id": details.get("patient_id"),
                    "subject_id": details.get("subject_id"),
                    "label": details.get("label"),
                    "description": details.get("description", "Recorded session"),
                }
                for session_id, details in sorted(sessions.items())
            ]
            self._send_json({"sessions": items})
            return
        if route.startswith("/api/"):
            self._send_json({"error": "API route not found."}, HTTPStatus.NOT_FOUND)
            return
        if route.startswith("/"):
            self._send_file(route.lstrip("/"))
            return
        self._send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        if urlparse(self.path).path != "/api/assess":
            self._send_json({"error": "API route not found."}, HTTPStatus.NOT_FOUND)
            return

        try:
            body_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            body_length = 0
        if body_length <= 0 or body_length > MAX_BODY_BYTES:
            self._send_json(
                {"error": "Request body must be a non-empty JSON object under 1 MB."},
                HTTPStatus.BAD_REQUEST,
            )
            return

        try:
            payload = json.loads(self.rfile.read(body_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json({"error": "Request body must be valid JSON."}, HTTPStatus.BAD_REQUEST)
            return
        if not isinstance(payload, dict):
            self._send_json({"error": "Request body must be a JSON object."}, HTTPStatus.BAD_REQUEST)
            return

        session_id = payload.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            self._send_json({"error": "Choose a recorded session."}, HTTPStatus.BAD_REQUEST)
            return
        sessions = _sessions()
        session = sessions.get(session_id)
        if session is None:
            self._send_json({"error": f"Unknown session '{session_id}'."}, HTTPStatus.NOT_FOUND)
            return

        patient_id = payload.get("patient_id") or session.get("patient_id")
        if patient_id != session.get("patient_id"):
            self._send_json(
                {"error": "The selected session and patient do not match."},
                HTTPStatus.BAD_REQUEST,
            )
            return
        request = payload.get("request")
        if request is None or not isinstance(request, str) or not request.strip():
            request = (
                f"Assess the latest {session.get('description', 'recorded exercise')} "
                f"for patient {patient_id} and generate rehabilitation feedback."
            )
        if len(request) > 4_000:
            self._send_json({"error": "Request text must be 4,000 characters or fewer."}, HTTPStatus.BAD_REQUEST)
            return

        try:
            with _assessment_lock:
                state = _get_graph().invoke(
                    {
                        "session_id": session_id,
                        "patient_id": patient_id,
                        "request": request.strip(),
                    }
                )
        except Exception as exc:  # keep implementation details out of the client response
            self._send_json(
                {"error": "Assessment could not be completed.", "detail": str(exc)},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

        result = _json_safe_state(state)
        result["ok"] = bool(result.get("final_report"))
        self._send_json(result)


def serve(host: str = HOST, port: int = PORT) -> None:
    server = ThreadingHTTPServer((host, port), PlatformHandler)
    print(f"Knee Rehab Assessment platform: http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping platform.")
    finally:
        server.server_close()


if __name__ == "__main__":
    serve()
