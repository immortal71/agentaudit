import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class _CountingHandler(BaseHTTPRequestHandler):
    call_count = {}
    lock = threading.Lock()

    def _handle(self):
        with self.lock:
            key = self.path
            self.call_count[key] = self.call_count.get(key, 0) + 1
            n = self.call_count[key]
        body = json.dumps({"path": self.path, "call_number": n}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._handle()

    def do_POST(self):
        self._handle()

    def log_message(self, fmt, *args):
        pass  # silence


@pytest.fixture
def counting_http_server():
    """A tiny local HTTP server whose response body includes a call counter,
    so tests can tell a real network hit from a replayed cassette response."""
    _CountingHandler.call_count = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CountingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        yield base_url, _CountingHandler.call_count
    finally:
        server.shutdown()
        thread.join(timeout=5)
