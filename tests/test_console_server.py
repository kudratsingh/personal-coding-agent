"""Exercise the console's loopback routes with authored local fixtures."""

import json
import os
import signal
import subprocess
import sys
from collections.abc import Iterator
from http import HTTPStatus
from http.client import HTTPConnection, HTTPMessage
from pathlib import Path
from select import select
from threading import Thread
from urllib.parse import urlsplit

import pytest

from observability import console


@pytest.fixture
def serve_console(tmp_path: Path) -> Iterator[console.ConsoleServer]:
    with console.ConsoleServer(tmp_path, port=0) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def _request(
    port: int, path: str, *, headers: dict[str, str] | None = None, method: str = "GET"
) -> tuple[int, HTTPMessage, bytes]:
    connection = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request(method, path, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.headers, response.read()
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("route", "filename", "content_type"),
    [
        ("/", "index.html", "text/html; charset=utf-8"),
        ("/assets/styles.css", "styles.css", "text/css; charset=utf-8"),
        ("/assets/app.js", "app.js", "text/javascript; charset=utf-8"),
        ("/assets/architecture.css", "architecture.css", "text/css; charset=utf-8"),
        ("/assets/architecture.js", "architecture.js", "text/javascript; charset=utf-8"),
        ("/assets/visuals.js", "visuals.js", "text/javascript; charset=utf-8"),
        ("/assets/research.js", "research.js", "text/javascript; charset=utf-8"),
        ("/assets/research.css", "research.css", "text/css; charset=utf-8"),
        ("/assets/favicon.svg", "favicon.svg", "image/svg+xml"),
    ],
)
def test_serves_only_bundled_console_assets(
    serve_console: console.ConsoleServer,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    route: str,
    filename: str,
    content_type: str,
) -> None:
    assets = tmp_path / "frontend"
    assets.mkdir()
    (assets / filename).write_text("test asset")
    monkeypatch.setattr(console, "WEB_ROOT", assets)

    status, headers, body = _request(serve_console.server_port, route)

    assert status == HTTPStatus.OK
    assert headers.get("Content-Type") == content_type
    assert headers.get("Cache-Control") == "no-store"
    assert headers.get("X-Content-Type-Options") == "nosniff"
    assert body == b"test asset"


def test_snapshot_reads_explicit_project_root_each_request(
    serve_console: console.ConsoleServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[Path] = []

    def snapshot(project_root: Path) -> dict[str, int]:
        requests.append(project_root)
        return {"request": len(requests)}

    monkeypatch.setattr(console, "build_snapshot", snapshot)
    port = serve_console.server_port

    status, headers, body = _request(port, "/api/snapshot", headers={"Host": f"localhost:{port}"})
    assert status == HTTPStatus.OK
    assert headers.get("Content-Type") == "application/json; charset=utf-8"
    assert json.loads(body) == {"request": 1}
    assert json.loads(_request(port, "/api/snapshot")[2]) == {"request": 2}
    assert requests == [tmp_path.resolve(), tmp_path.resolve()]


def test_snapshot_serves_empty_checkout(serve_console: console.ConsoleServer) -> None:
    status, _, body = _request(serve_console.server_port, "/api/snapshot")

    assert status == HTTPStatus.OK
    snapshot = json.loads(body)
    assert snapshot["runs"] == []
    assert snapshot["summary"]["runs"] == 0


def test_cli_serves_bundled_ui_and_refreshes_explicit_checkout(tmp_path: Path) -> None:
    project_root = tmp_path / "local evidence"
    project_root.mkdir()
    console_checkout = Path(__file__).resolve().parents[1]
    with subprocess.Popen(
        [
            sys.executable,
            "-m",
            "observability.console",
            "--project-root",
            str(project_root),
            "--port",
            "0",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(console_checkout)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            assert process.stdout is not None
            assert select([process.stdout], [], [], 5)[0], "console did not report its address"
            prefix = "Project console available at "
            announcement = process.stdout.readline().strip()
            assert announcement.startswith(prefix), announcement
            address = urlsplit(announcement.removeprefix(prefix))
            port = address.port
            assert (address.scheme, address.hostname, address.path) == ("http", "127.0.0.1", "/")
            assert port is not None and port > 0

            status, _, html = _request(port, "/")
            assert status == HTTPStatus.OK
            assert b"/assets/app.js" in html
            status, headers, script = _request(port, "/assets/app.js")
            assert status == HTTPStatus.OK
            assert headers.get("Content-Type") == "text/javascript; charset=utf-8"
            assert script == (console.WEB_ROOT / "app.js").read_bytes()

            status, _, body = _request(port, "/api/snapshot")
            assert status == HTTPStatus.OK
            assert json.loads(body)["runs"] == []

            run = project_root / "runs/train-fixture"
            run.mkdir(parents=True)
            (run / "record.json").write_text('{"status":"running","config":"PRIVATE FIXTURE"}')
            (run / "events-rank0.jsonl").write_text(
                '{"event":"metrics","fields":{"step":2,"metrics":{"loss":1.5}}}\n'
            )
            status, _, body = _request(port, "/api/snapshot")
            assert status == HTTPStatus.OK
            (entry,) = json.loads(body)["runs"]
            assert entry["id"] == "event/train-fixture"
            assert entry["metrics"] == {"loss": [[2, 1.5]]}
            assert b"PRIVATE FIXTURE" not in body

            process.send_signal(signal.SIGINT)
            _, errors = process.communicate(timeout=5)
            assert process.returncode == 0, errors
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=5)


def test_rejects_disallowed_hosts_paths_and_writes(
    serve_console: console.ConsoleServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_request(project_root: Path) -> None:
        pytest.fail("This request must not reach the snapshot reader")

    (tmp_path / ".env").write_text("PRIVATE FIXTURE")
    monkeypatch.setattr(console, "build_snapshot", unexpected_request)
    monkeypatch.setattr(console, "WEB_ROOT", tmp_path)
    port = serve_console.server_port

    assert serve_console.server_address == ("127.0.0.1", port)
    for host in ("other.example", "localhost:0"):
        assert _request(port, "/api/snapshot", headers={"Host": host})[0] == HTTPStatus.FORBIDDEN
    for path in (
        "/.env",
        "/assets/.env",
        "/assets/../.env",
        "/assets/%2e%2e/.env",
        "/docs/status.md",
    ):
        status, _, body = _request(port, path)
        assert status == HTTPStatus.NOT_FOUND
        assert b"PRIVATE FIXTURE" not in body
    assert _request(port, "/api/snapshot", method="POST")[0] == HTTPStatus.NOT_IMPLEMENTED
    assert (tmp_path / ".env").read_text() == "PRIVATE FIXTURE"


def test_snapshot_errors_do_not_expose_source_details(
    serve_console: console.ConsoleServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(project_root: Path) -> None:
        raise PermissionError("PRIVATE FIXTURE")

    monkeypatch.setattr(console, "build_snapshot", unavailable)

    status, headers, body = _request(serve_console.server_port, "/api/snapshot")
    assert status == HTTPStatus.INTERNAL_SERVER_ERROR
    assert headers.get("Content-Type") == "text/plain; charset=utf-8"
    assert body == b"Internal Server Error\n"


def test_legacy_uses_existing_dashboard_without_writing_output(
    serve_console: console.ConsoleServer, tmp_path: Path
) -> None:
    run = tmp_path / "runs/demo"
    run.mkdir(parents=True)
    record = run / "record.json"
    original = '{"status":"completed","config":{"password":"PRIVATE FIXTURE"}}'
    record.write_text(original)

    status, headers, body = _request(
        serve_console.server_port, "/legacy", headers={"Origin": "https://other.example"}
    )

    assert status == HTTPStatus.OK
    assert b"Coding Agent Observatory" in body
    assert b'"id":"demo","status":"completed"' in body
    assert b"PRIVATE FIXTURE" not in body
    assert b"__PAYLOAD__" not in body
    assert record.read_text() == original
    assert set((tmp_path / "runs").iterdir()) == {run}
    assert "Access-Control-Allow-Origin" not in headers
    assert headers.get("X-Frame-Options") == "SAMEORIGIN"
    assert headers.get("Cross-Origin-Resource-Policy") == "same-origin"
    policy = headers.get("Content-Security-Policy", "")
    assert "frame-ancestors 'self'" in policy
    assert "script-src 'self' 'unsafe-inline'" in policy


def test_legacy_does_not_follow_symlinked_runs_root(
    serve_console: console.ConsoleServer, tmp_path: Path
) -> None:
    run = tmp_path / "archive/unrelated-run"
    run.mkdir(parents=True)
    (run / "record.json").write_text('{"status":"completed"}')
    (tmp_path / "runs").symlink_to(run.parent, target_is_directory=True)

    status, _, body = _request(serve_console.server_port, "/legacy")
    assert status == HTTPStatus.OK
    assert b"unrelated-run" not in body


def test_legacy_includes_compatible_native_update_series(
    serve_console: console.ConsoleServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def snapshot(root: Path) -> dict[str, object]:
        return {
            "runs": [
                {
                    "id": "update-run",
                    "status": "completed",
                    "metric_step_unit": "updates",
                    "metrics": {"loss": [[1, 2]]},
                },
                {
                    "id": "token-run",
                    "status": "completed",
                    "metric_step_unit": "tokens",
                    "metrics": {"loss": [[20, 3]]},
                },
            ]
        }

    monkeypatch.setattr(console, "build_snapshot", snapshot)
    status, _, body = _request(serve_console.server_port, "/legacy")
    assert status == HTTPStatus.OK
    assert b'"id":"update-run"' in body
    assert b'"series":{"loss":[[1,2]]}' in body
    assert b"token-run" not in body
