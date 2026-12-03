"""Zero-dependency HTTP + SSE server for shelf-agent-3d."""

from __future__ import annotations

import argparse
import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .planner import execute_instruction_stream, planner_mode
from .scene import LibraryScene

DEFAULT_DOCS_DIR = Path(__file__).resolve().parents[2] / "docs"


class ShelfAgentServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        docs_dir: Path | None = None,
    ) -> None:
        self.scene = LibraryScene()
        self.scene_lock = threading.Lock()
        self.docs_dir = docs_dir or DEFAULT_DOCS_DIR
        super().__init__(server_address, ShelfAgentHandler)


class ShelfAgentHandler(BaseHTTPRequestHandler):
    server: ShelfAgentServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep stdout clean in tests and server logs
        pass

    def _send_cors_headers(self) -> None:
        allowed_origin = os.environ.get("ALLOWED_ORIGIN", "").strip()
        if allowed_origin:
            self.send_header("Access-Control-Allow-Origin", allowed_origin)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return {}, None
        try:
            length = int(raw_len)
        except ValueError:
            return None, "Invalid Content-Length header."
        if length < 0:
            return None, "Invalid Content-Length header."
        if length == 0:
            return {}, None
        if length > 1_048_576:
            return None, "Request body too large."
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, "Request body must be valid JSON."
        if not isinstance(data, dict):
            return None, "JSON body must be an object."
        return data, None

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            index_file = self.server.docs_dir / "index.html"
            if not index_file.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "docs/index.html not found"})
                return
            data = index_file.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/health":
            with self.server.scene_lock:
                estop = self.server.scene.robot.estop
            self._send_json(
                HTTPStatus.OK,
                {"status": "ok", "mode": planner_mode(), "estop": estop},
            )
            return

        if path == "/api/scene":
            with self.server.scene_lock:
                snapshot = self.server.scene.to_dict()
            self._send_json(HTTPStatus.OK, snapshot)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]

        if path == "/api/reset":
            with self.server.scene_lock:
                snapshot = self.server.scene.reset()
            self._send_json(HTTPStatus.OK, {"status": "reset", "scene": snapshot})
            return

        if path == "/api/estop":
            body, err = self._read_json_body()
            if err is not None:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": err})
                return
            assert body is not None
            with self.server.scene_lock:
                if "active" in body:
                    if not isinstance(body["active"], bool):
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "'active' must be a boolean."},
                        )
                        return
                    snapshot = self.server.scene.set_estop(body["active"])
                else:
                    snapshot = self.server.scene.toggle_estop()
                estop = self.server.scene.robot.estop
                state = self.server.scene.robot.state
            self._send_json(
                HTTPStatus.OK,
                {"estop": estop, "state": state, "scene": snapshot},
            )
            return

        if path == "/api/plan":
            body, err = self._read_json_body()
            if err is not None:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": err})
                return
            assert body is not None
            instruction = body.get("instruction")
            if not isinstance(instruction, str) or not instruction.strip():
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "'instruction' must be a non-empty string."},
                )
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._send_cors_headers()
            self.end_headers()

            try:
                for event_name, payload in execute_instruction_stream(
                    self.server.scene,
                    instruction.strip(),
                    scene_lock=self.server.scene_lock,
                ):
                    chunk = f"event: {event_name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                # Client disconnected mid-stream
                return
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8090,
    docs_dir: Path | None = None,
) -> ShelfAgentServer:
    return ShelfAgentServer((host, port), docs_dir=docs_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the shelf-agent-3d HTTP + SSE server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8090, help="Port number (default: 8090)")
    args = parser.parse_args(argv)

    server = create_server(host=args.host, port=args.port)
    print(f"shelf-agent-3d server listening on http://{args.host}:{args.port} (mode: {planner_mode()})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down shelf-agent-3d server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
