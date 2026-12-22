"""Plays the timeline's video files inside the app's own window.

A tiny web server on this computer only (127.0.0.1). It serves nothing but the files registered here,
each under a random address, so the preview can use the system's own smooth video player.
"""

from __future__ import annotations

import mimetypes
import os
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHUNK = 256 * 1024


def byte_range(header: str, size: int):
    """(first, last) byte wanted by a Range header, the whole file without one, None if impossible."""
    if not header or not header.startswith("bytes="):
        return 0, size - 1
    first, _, last = header[6:].split(",")[0].partition("-")
    try:
        if first:
            a, b = int(first), min(int(last), size - 1) if last else size - 1
        else:
            a, b = max(0, size - int(last)), size - 1
    except ValueError:
        return 0, size - 1
    return (a, b) if 0 <= a <= b else None


class MediaServer:
    def __init__(self):
        self._lock = threading.Lock()
        self._server = None
        self._paths: dict = {}          # token -> path
        self._tokens: dict = {}         # path -> token

    def url(self, path: str) -> str:
        with self._lock:
            if self._server is None:
                self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
                self._server.daemon_threads = True
                threading.Thread(target=self._server.serve_forever, name="kd-preview", daemon=True).start()
            token = self._tokens.get(path)
            if token is None:
                token = self._tokens[path] = secrets.token_urlsafe(18)
                self._paths[token] = path
            return f"http://127.0.0.1:{self._server.server_address[1]}/{token}"

    def close(self) -> None:
        with self._lock:
            if self._server is not None:
                self._server.shutdown()
                self._server.server_close()
                self._server = None

    def _handler(self):
        paths = self._paths

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                path = paths.get(self.path.lstrip("/"))
                if not path or not os.path.isfile(path):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                size = os.path.getsize(path)
                wanted = byte_range(self.headers.get("Range", ""), size)
                if wanted is None:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                a, b = wanted
                self.send_response(206 if self.headers.get("Range") else 200)
                kind = mimetypes.guess_type(path)[0] or "video/mp4"
                if path.lower().endswith((".mov", ".m4v")):
                    kind = "video/mp4" if path.lower().endswith(".m4v") else "video/quicktime"
                self.send_header("Content-Type", kind)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(b - a + 1))
                if self.headers.get("Range"):
                    self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
                self.end_headers()
                try:
                    with open(path, "rb") as handle:
                        handle.seek(a)
                        left = b - a + 1
                        while left > 0:
                            data = handle.read(min(CHUNK, left))
                            if not data:
                                break
                            self.wfile.write(data)
                            left -= len(data)
                except (BrokenPipeError, ConnectionError, OSError):
                    self.close_connection = True

        return Handler
