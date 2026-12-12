"""Zero-dependency local HTTP server for the AdaptGuard interactive demo."""

from __future__ import annotations

import functools
import http.server
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def serve(port: int = 8765, open_browser: bool = True) -> None:
    """Serve the repository root and open the AdaptGuard interactive demo."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        url = f"http://127.0.0.1:{port}/assets/demo.html"
        print(f"AdaptGuard Interactive Demo running at {url} (Ctrl+C to stop)")
        if open_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down demo server.")


if __name__ == "__main__":
    serve()
