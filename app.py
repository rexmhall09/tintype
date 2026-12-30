"""One-command local launcher for the Tintype web interface.

Serves `docs/` with clean headers for in-browser ONNX Web inference.
Zero cloud, zero API keys, works on any machine.

Usage:
    python app.py
    python app.py --port 7860
"""

from __future__ import annotations

import argparse
import functools
import http.server
import socketserver
import webbrowser
from pathlib import Path


class _TintypeHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Tintype web playground locally.")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--dir", type=str, default=None, help="Static directory to serve (default: docs/).")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    serve_dir = Path(args.dir).resolve() if args.dir else (root / "docs")

    handler = functools.partial(_TintypeHandler, directory=str(serve_dir))
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", args.port), handler) as httpd:
        url = f"http://127.0.0.1:{args.port}"
        print(f"Tintype running at {url} (serving {serve_dir})")
        print("Press Ctrl+C to stop.")
        if not args.no_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
