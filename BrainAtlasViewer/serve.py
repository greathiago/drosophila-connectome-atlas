"""
Zero-dependency local HTTP server for the NeuroAtlas 3D Brain Explorer.

Serves `BrainAtlasViewer/` on `http://127.0.0.1:<port>/` (default 8765,
auto-fallback if busy) and automatically opens the user's default browser.
"""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import sys
import threading
import webbrowser


class AtlasRequestHandler(SimpleHTTPRequestHandler):
    """Static handler with clean ESM/binary MIME types and no-cache headers."""

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".bin": "application/octet-stream",
        ".svg": "image/svg+xml",
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:
        # Keep console output clean and readable
        sys.stdout.write(f"[NeuroAtlas] {self.address_string()} - {format % args}\n")
        sys.stdout.flush()


def find_available_port(host: str, preferred_port: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, preferred_port))
            return preferred_port
        except OSError:
            s.bind((host, 0))
            return int(s.getsockname()[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroAtlas 3D Brain Explorer Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Preferred port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser")
    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parent
    port = find_available_port(args.host, args.port)
    url = f"http://{args.host}:{port}/"

    handler = partial(AtlasRequestHandler, directory=str(root_dir))
    server = ThreadingHTTPServer((args.host, port), handler)

    print("=" * 62)
    print("  NeuroAtlas 3D — Explorador Cerebral Volumetrico")
    print(f"  Servidor ativo em: {url}")
    print(f"  Pasta servida:     {root_dir}")
    print("  Pressione Ctrl+C para encerrar.")
    print("=" * 62)
    sys.stdout.flush()

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[NeuroAtlas] Encerrando servidor...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
