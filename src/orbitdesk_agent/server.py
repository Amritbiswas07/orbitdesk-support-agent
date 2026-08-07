"""A tiny HTTP server for the demo chat UI.

Standard library only — no FastAPI, no uvicorn. The web demo therefore adds
**zero dependencies** and inherits the project's offline guarantee: it binds to
localhost, serves one self-contained HTML file, and calls the same
`SupportAgent` the CLI uses.

Endpoints:
    GET  /                  the chat page
    GET  /api/health        agent status, device, model pins
    POST /api/chat          {"message": "..."} -> the full run record
    POST /api/chat/stream   the same run, as Server-Sent Events

The streaming endpoint exists because a question takes 10-40 s on this hardware.
Showing the graph walking through triage -> retrieve -> generate -> verify is
both better UX than an indefinite spinner and an honest view of what is
happening.
"""

from __future__ import annotations

import errno
import json
import logging
import socket
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .config import REPO_ROOT
from .graph import SupportAgent

log = logging.getLogger("orbitdesk.server")

WEB_DIR = REPO_ROOT / "web"
MAX_QUESTION_CHARS = 2000


class ChatHandler(BaseHTTPRequestHandler):
    """Request handler. The agent and its lock are injected as class attributes
    by `serve()` so the models are loaded exactly once, at startup."""

    agent: SupportAgent
    lock: threading.Lock
    server_version = "OrbitDeskDemo/1.0"

    # -- plumbing ----------------------------------------------------------- #

    def log_message(self, fmt: str, *args: Any) -> None:
        log.info("%s - %s", self.address_string(), fmt % args)

    def _send(self, status: int, body: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        # This is a localhost demo, but there is no reason to let a page from
        # anywhere else drive it.
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        self._send(status, json.dumps(payload, default=str).encode(), "application/json; charset=utf-8")

    def _read_question(self) -> str | None:
        """Parse and validate the request body. Returns None after replying with
        an error."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 64_000:
            self._send_json(400, {"error": "empty or oversized request body"})
            return None
        try:
            payload = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(400, {"error": "body must be JSON"})
            return None

        message = str(payload.get("message", "")).strip()
        if not message:
            self._send_json(400, {"error": "message is required"})
            return None
        if len(message) > MAX_QUESTION_CHARS:
            self._send_json(400, {"error": f"message exceeds {MAX_QUESTION_CHARS} characters"})
            return None
        return message

    # -- routes ------------------------------------------------------------- #

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        path = self.path.split("?", 1)[0]

        if path in ("/", "/index.html"):
            page = WEB_DIR / "index.html"
            if not page.exists():
                self._send(500, b"web/index.html is missing", "text/plain; charset=utf-8")
                return
            self._send(200, page.read_bytes(), "text/html; charset=utf-8", {"Cache-Control": "no-store"})
            return

        if path == "/api/health":
            described = self.agent.runtime.describe()
            self._send_json(200, {
                "status": "ready",
                "device": described.get("device"),
                "generator": described.get("generator_model", {}).get("repo_id"),
                "startup_ms": round(self.agent.startup_ms, 1),
            })
            return

        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        path = self.path.split("?", 1)[0]
        if path == "/api/chat":
            self._handle_chat()
        elif path == "/api/chat/stream":
            self._handle_chat_stream()
        else:
            self._send_json(404, {"error": "not found"})

    def _handle_chat(self) -> None:
        message = self._read_question()
        if message is None:
            return
        # One generator, one GPU: serialise runs rather than letting two
        # requests interleave inside the model.
        with self.lock:
            result = self.agent.answer(message, question_id="web")
        self._send_json(200, result)

    def _handle_chat_stream(self) -> None:
        message = self._read_question()
        if message is None:
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        # `close`, NOT `keep-alive`. This response has no Content-Length and this
        # server does not chunk, so closing the socket is the *only* signal the
        # browser gets that the stream ended. With keep-alive the fetch reader
        # never reports `done`, the page's `busy` flag never clears, and the UI
        # locks up after exactly one message.
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        def emit(event: dict[str, Any]) -> None:
            self.wfile.write(f"data: {json.dumps(event, default=str)}\n\n".encode())
            self.wfile.flush()

        try:
            with self.lock:
                for event in self.agent.answer_stream(message, question_id="web"):
                    emit(event)
        except (BrokenPipeError, ConnectionResetError):
            log.info("client disconnected mid-stream")
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("run failed")
            try:
                emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            except OSError:
                pass


def check_port_free(host: str, port: int) -> None:
    """Exit with an actionable message if the port is taken.

    Called *before* the models load, because otherwise a busy port costs five
    seconds of loading before failing. EADDRINUSE is the one predictable failure
    of this command — almost always an earlier `serve` still running — and a
    stack trace tells the user nothing they can act on.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            print(
                f"\n  Port {port} is already in use — most likely an earlier `serve` still running.\n\n"
                f"    Stop it:          pkill -f 'orbitdesk_agent.*serve'\n"
                f"    Or pick another:  python -m orbitdesk_agent serve --port {port + 1}\n",
                file=sys.stderr,
            )
            raise SystemExit(1) from None


def serve(
    agent: SupportAgent | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
    **agent_kwargs: Any,
) -> None:
    """Load the models once, then serve until interrupted."""
    if agent is None:
        print("Loading local models…", flush=True)
        agent = SupportAgent(**agent_kwargs)
        device = agent.runtime.describe().get("device")
        print(f"Agent ready on device '{device}' in {agent.startup_ms / 1000:.1f}s", flush=True)

    ChatHandler.agent = agent
    ChatHandler.lock = threading.Lock()

    check_port_free(host, port)
    httpd = ThreadingHTTPServer((host, port), ChatHandler)
    url = f"http://{host}:{port}"
    print(f"\n  OrbitDesk Support demo → {url}\n  Press Ctrl+C to stop.\n", flush=True)

    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        httpd.server_close()


def web_dir() -> Path:
    return WEB_DIR
