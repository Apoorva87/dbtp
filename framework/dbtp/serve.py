# SPDX-License-Identifier: MIT
"""Serve one profiling run or bundle on the local machine."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

LOOPBACK_V4 = ".".join(str(part) for part in (127, 0, 0, 1))
LOOPBACK_V6 = ":" * 2 + "1"


from .report import run_guide
from .theme import THEME


def serve(root, port):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Expected a run or bundle directory: {root}")

    ui = os.environ.get("DBTP_PERFETTO_URL", "https://ui.perfetto.dev")
    parsed = urlsplit(ui)
    if ui and not (
        (parsed.scheme == "https" and parsed.hostname)
        or (parsed.scheme == "http" and parsed.hostname in {LOOPBACK_V4, "localhost", LOOPBACK_V6})
        or (not parsed.scheme and not parsed.netloc and ui.startswith("/") and not ui.startswith("//"))
    ):
        raise ValueError("DBTP_PERFETTO_URL must be HTTPS, loopback HTTP, or a local URL path")
    if parsed.username or parsed.password:
        raise ValueError("DBTP_PERFETTO_URL cannot contain credentials")
    config = json.dumps({"perfettoUrl": ui}, sort_keys=True).encode()
    guide = run_guide()
    guide_url = "/" + guide.relative_to(Path(__file__).resolve().parents[2]).as_posix()
    # The guide links the shared theme stylesheet by its place in the checkout.
    theme_url = "/" + THEME.relative_to(Path(__file__).resolve().parents[2]).as_posix()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=root, **kwargs)

        def send_head(self):
            expected = f"{LOOPBACK_V4}:{self.server.server_port}"
            if self.headers.get("Host") != expected:
                self.send_error(421, "Use the printed loopback URL")
                return None
            path = urlsplit(self.path).path
            if path == "/dbtp-config.json":
                from io import BytesIO
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(config)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return BytesIO(config)
            served = {guide_url: guide, theme_url: THEME}.get(path)
            if served is not None and served.is_file():
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8" if served is guide else "text/css; charset=utf-8")
                self.send_header("Content-Length", str(served.stat().st_size))
                self.end_headers()
                return served.open("rb")
            destination = Path(self.translate_path(self.path))
            if not destination.resolve().is_relative_to(root):
                self.send_error(404)
                return None
            if destination.is_dir():
                index = destination / "index.html"
                if index.exists() and not index.resolve().is_relative_to(root):
                    self.send_error(404)
                    return None
            return super().send_head()

    with ThreadingHTTPServer((LOOPBACK_V4, port), Handler) as server:
        entry = "report/index.html" if (root / "report/index.html").is_file() else ""
        print(f"http://{LOOPBACK_V4}:{server.server_port}/{entry}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
