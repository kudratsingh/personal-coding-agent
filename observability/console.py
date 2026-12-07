"""Serve the read-only Personal Coding Agent project console on loopback."""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .console_data import build_snapshot
from .dashboard import TEMPLATE_PATH, load_runs

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
WEB_ROOT = Path(__file__).with_name("console_web")
HTML = "text/html; charset=utf-8"
CSS = "text/css; charset=utf-8"
JAVASCRIPT = "text/javascript; charset=utf-8"
STATIC_ROUTES = {
    "/": ("index.html", HTML),
    "/assets/styles.css": ("styles.css", CSS),
    "/assets/app.js": ("app.js", JAVASCRIPT),
    "/assets/architecture.css": ("architecture.css", CSS),
    "/assets/architecture.js": ("architecture.js", JAVASCRIPT),
    "/assets/visuals.js": ("visuals.js", JAVASCRIPT),
    "/assets/research.js": ("research.js", JAVASCRIPT),
    "/assets/research.css": ("research.css", CSS),
    "/assets/favicon.svg": ("favicon.svg", "image/svg+xml"),
}


def _legacy_dashboard(project_root: Path) -> bytes:
    runs_root = project_root / "runs"
    records = [] if runs_root.is_symlink() else load_runs(runs_root)
    known = {record["id"] for record in records}
    # The original chart uses training steps. Add same-axis SFT update logs only.
    for run in build_snapshot(project_root)["runs"]:
        if (
            run.get("metric_step_unit") == "updates"
            and run.get("metrics")
            and run["id"] not in known
        ):
            records.append(
                {
                    "id": run["id"],
                    "status": run["status"],
                    "cost_usd": run.get("cost_usd"),
                    "commit": run.get("commit"),
                    "series": run["metrics"],
                }
            )
    payload = json.dumps(records, separators=(",", ":"), allow_nan=False)
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return TEMPLATE_PATH.read_text(encoding="utf-8").replace("__PAYLOAD__", payload).encode()


class _ConsoleHandler(BaseHTTPRequestHandler):
    server: ConsoleServer
    timeout = 10

    def do_GET(self) -> None:
        port = self.server.server_port
        local_hosts = {HOST, "localhost", f"{HOST}:{port}", f"localhost:{port}"}
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].lower() not in local_hosts:
            self.send_error(HTTPStatus.FORBIDDEN)
            return

        asset = STATIC_ROUTES.get(self.path)
        if asset is None and self.path not in {"/api/snapshot", "/legacy"}:
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        try:
            if asset is not None:
                filename, content_type = asset
                body = (WEB_ROOT / filename).read_bytes()
            elif self.path == "/api/snapshot":
                content_type = "application/json; charset=utf-8"
                snapshot = build_snapshot(self.server.project_root)
                body = json.dumps(snapshot, separators=(",", ":"), allow_nan=False).encode()
            else:
                content_type = HTML
                body = _legacy_dashboard(self.server.project_root)
        except FileNotFoundError:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        except (OSError, OverflowError, RecursionError, TypeError, ValueError):
            self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        self._send(HTTPStatus.OK, content_type, body, legacy=self.path == "/legacy")

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        status = HTTPStatus(code)
        self._send(status, "text/plain; charset=utf-8", f"{status.phrase}\n".encode())

    def _send(
        self, status: HTTPStatus, content_type: str, body: bytes, *, legacy: bool = False
    ) -> None:
        script_sources = "'self' 'unsafe-inline'" if legacy else "'self'"
        self.send_response_only(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            (
                "default-src 'none'; base-uri 'none'; form-action 'none'; "
                "frame-ancestors 'self'; frame-src 'self'; connect-src 'self'; "
                "font-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                f"script-src {script_sources}"
            ),
        )
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Connection", "close")
        self.end_headers()
        if getattr(self, "command", None) != "HEAD":
            self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        """Keep request paths and error details out of the terminal log."""


class ConsoleServer(ThreadingHTTPServer):
    def __init__(self, project_root: Path, port: int = DEFAULT_PORT) -> None:
        self.project_root = project_root.expanduser().resolve(strict=True)
        if not self.project_root.is_dir():
            raise NotADirectoryError(self.project_root)
        super().__init__((HOST, port), _ConsoleHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="defaults to cwd")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="defaults to %(default)s")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    try:
        with ConsoleServer(args.project_root, args.port) as server:
            print(f"Project console available at http://{HOST}:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except OSError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
