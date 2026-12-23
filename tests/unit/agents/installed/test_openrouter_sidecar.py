"""The OpenRouter sidecar's HTTP behavior and process lifecycle."""

import http.server
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

from harbor.agents.installed import openrouter_sidecar
from harbor.agents.installed.openrouter_sidecar import SidecarServer, rewrite_request

PIN = {"only": ["google-vertex/global", "azure"], "allow_fallbacks": False}
SURFACES = ["/responses", "/chat/completions", "/messages"]
SSE = {
    "/responses": [
        {"type": "response.created", "response": {"id": "r1", "usage": None}},
        {
            "type": "response.completed",
            "response": {
                "id": "r1",
                "model": "m",
                "status": "completed",
                "usage": {
                    "input_tokens": 100,
                    "input_tokens_details": {"cached_tokens": 60},
                    "output_tokens": 7,
                    "cost": 0.5,
                },
            },
        },
    ],
    "/chat/completions": [
        {"id": "r1", "model": "m", "provider": "Azure", "choices": []},
        {
            "id": "r1",
            "model": "m",
            "provider": "Azure",
            "choices": [],
            "usage": {
                "prompt_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 60},
                "completion_tokens": 7,
                "cost": 0.5,
            },
        },
    ],
    "/messages": [
        {
            "type": "message_start",
            "message": {
                "id": "r1",
                "model": "m",
                "provider": "Google",
                "usage": {
                    "input_tokens": 30,
                    "cache_read_input_tokens": 60,
                    "cache_creation_input_tokens": 10,
                    "output_tokens": 1,
                },
            },
        },
        {"type": "message_delta", "usage": {"output_tokens": 7, "cost": 0.5}},
    ],
}


class _Upstream(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict, dict | None]] = []
        self.release = threading.Event()
        self.release.set()
        self.status = 200
        super().__init__(("127.0.0.1", 0), _UpstreamHandler)


class _UpstreamHandler(http.server.BaseHTTPRequestHandler):
    server: _Upstream

    def _record(self, body: dict | None) -> None:
        headers = {name.lower(): value for name, value in self.headers.items()}
        self.server.requests.append((self.path, headers, body))

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._record(None)
        self._json(200, {"data": [{"id": "m", "context_length": 5}]})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._record(body)
        surface = self.path.partition("?")[0].removeprefix("/api/v1")
        if self.server.status != 200:
            self._json(self.server.status, {"error": {"message": "refused"}})
            return
        if not body.get("stream"):
            self._json(200, {"id": "r1", "model": "m", "usage": {"cost": 0.25}})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        first, last = SSE[surface]
        self.wfile.write(f"data: {json.dumps(first)}\n\n".encode())
        self.wfile.flush()
        self.server.release.wait(10)
        self.wfile.write(f"data: {json.dumps(last)}\n\n".encode())

    def log_message(self, format, *args) -> None:
        return


@contextmanager
def _serving(server):
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def upstream():
    server = _Upstream()
    with _serving(server):
        yield server


@pytest.fixture
def usage_log(tmp_path) -> Path:
    return tmp_path / "logs" / "openrouter-sidecar-usage.jsonl"


@pytest.fixture
def sidecar(upstream, usage_log):
    server = SidecarServer(
        ("127.0.0.1", 0),
        api_key="upstream-key",
        provider_only=PIN["only"],
        upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}/api/v1",
        session_id="run-session",
        local_token="local-token",
        usage_log_path=usage_log,
    )
    with _serving(server) as origin:
        yield origin
        server.drain(5)


def _open(url, body=None, headers=None):
    return urllib.request.urlopen(
        urllib.request.Request(
            url,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": "Bearer local-token", **(headers or {})},
        ),
        timeout=10,
    )


def _usage_rows(path: Path) -> list[dict]:
    deadline = time.monotonic() + 5
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("prefix", ["", "/v1", "/api/v1", "/api/v1/v1"])
@pytest.mark.parametrize("surface", SURFACES)
def test_every_inference_surface_is_pinned(sidecar, upstream, surface, prefix):
    body = {
        "model": "caller/model",
        "provider": {"order": ["other"], "allow_fallbacks": True},
    }
    with _open(f"{sidecar}{prefix}{surface}?beta=true", body) as response:
        assert response.status == 200
    ((path, headers, sent),) = upstream.requests
    assert path == f"/api/v1{surface}?beta=true"
    assert headers["authorization"] == "Bearer upstream-key"
    assert sent == {
        "model": "caller/model",
        "session_id": "run-session",
        "provider": PIN,
    }


@pytest.mark.parametrize("surface", SURFACES)
def test_sse_is_streamed_unbuffered_and_usage_is_recorded(
    sidecar, upstream, usage_log, surface
):
    upstream.release.clear()
    with _open(f"{sidecar}/v1{surface}", {"model": "m", "stream": True}) as response:
        assert response.headers["Content-Type"] == "text/event-stream"
        first = response.readline()
        assert json.loads(first.removeprefix(b"data: ")) == SSE[surface][0]
        # The upstream is still holding the last event back.
        assert not usage_log.exists()
        upstream.release.set()
        assert json.dumps(SSE[surface][1]).encode() in response.read()
    (row,) = _usage_rows(usage_log)
    assert row["response_id"] == "r1"
    assert row["model"] == "m"
    assert row["provider_only"] == PIN["only"]
    assert row["input_tokens"] == 100
    assert row["cached_tokens"] == 60
    assert row["output_tokens"] == 7
    assert row["cost_usd"] == 0.5
    assert 0 <= row["ttft_ms"] <= row["total_ms"]


@pytest.mark.parametrize(
    "headers,accepted",
    [
        ({"Authorization": "Bearer local-token"}, True),
        ({"Authorization": "", "x-api-key": "local-token"}, True),
        ({"Authorization": "Bearer wrong"}, False),
        ({"Authorization": "", "x-api-key": "wrong"}, False),
        ({"Authorization": ""}, False),
    ],
)
def test_local_credentials(sidecar, upstream, headers, accepted):
    if accepted:
        _open(f"{sidecar}/v1/messages", {"model": "m"}, headers).close()
        ((_, sent, _),) = upstream.requests
        assert sent["authorization"] == "Bearer upstream-key"
        assert "x-api-key" not in sent
        return
    with pytest.raises(urllib.error.HTTPError) as error:
        _open(f"{sidecar}/v1/messages", {"model": "m"}, headers)
    assert error.value.code == 401
    assert upstream.requests == []


@pytest.mark.parametrize(
    "path,headers,status",
    [
        ("/v1/messages", {"Authorization": "Bearer wrong"}, 401),
        ("/v1/embeddings", {}, 404),
        ("/v1/messages", {"Content-Encoding": "gzip"}, 415),
    ],
)
def test_refusals_reach_clients_that_send_large_bodies(sidecar, path, headers, status):
    with pytest.raises(urllib.error.HTTPError) as error:
        _open(f"{sidecar}{path}", {"input": "x" * 8_000_000}, headers)
    assert error.value.code == status
    assert "message" in json.loads(error.value.read())["error"]


def test_client_headers_reach_the_upstream(sidecar, upstream):
    headers = {"anthropic-version": "2023-06-01", "anthropic-beta": "feature"}
    _open(f"{sidecar}/v1/messages", {"model": "m"}, headers).close()
    ((_, sent, _),) = upstream.requests
    assert sent["anthropic-version"] == "2023-06-01"
    assert sent["anthropic-beta"] == "feature"


def test_upstream_errors_are_returned_unchanged(sidecar, upstream, usage_log):
    upstream.status = 404
    with pytest.raises(urllib.error.HTTPError) as error:
        _open(f"{sidecar}/v1/responses", {"model": "m"})
    assert error.value.code == 404
    assert json.loads(error.value.read()) == {"error": {"message": "refused"}}
    assert not usage_log.exists()


@pytest.mark.parametrize("path", ["/models", "/v1/models", "/api/v1/models/m"])
def test_model_listing_passes_through(sidecar, upstream, path):
    with _open(f"{sidecar}{path}") as response:
        assert json.loads(response.read())["data"][0]["id"] == "m"
    ((sent_path, _, _),) = upstream.requests
    assert sent_path == f"/api/v1{path.removeprefix('/api').removeprefix('/v1')}"


@pytest.mark.parametrize(
    "path,body,status",
    [
        ("/v1/embeddings", {"model": "m"}, 404),
        ("/v1/completions", {"model": "m"}, 404),
        ("/v1/responses", None, 426),
        ("/v1/credits", None, 404),
        ("/muse-code/models", None, 404),
        ("/v1/responses", ["not", "an", "object"], 400),
    ],
)
def test_requests_that_cannot_be_pinned_are_refused(
    sidecar, upstream, path, body, status
):
    with pytest.raises(urllib.error.HTTPError) as error:
        _open(f"{sidecar}{path}", body)
    assert error.value.code == status
    assert upstream.requests == []


@pytest.mark.parametrize(
    "payload,expected",
    [
        ({}, "run-session"),
        ({"prompt_cache_key": "thread"}, "thread"),
        ({"prompt_cache_key": "thread", "session_id": "mine"}, "mine"),
        ({"session_id": "mine"}, "mine"),
    ],
)
def test_session_id_is_sticky(payload, expected):
    rewritten = rewrite_request(
        payload, provider_only=["openai"], session_id="run-session"
    )
    assert rewritten["session_id"] == expected
    assert rewritten.get("prompt_cache_key") == payload.get("prompt_cache_key")


def test_long_cache_keys_fit_the_session_id_limit():
    sessions = {
        rewrite_request({"prompt_cache_key": key}, provider_only=["openai"])[
            "session_id"
        ]
        for key in ("x" * 300, "x" * 300, "x" * 299 + "y")
    }
    assert len(sessions) == 2
    assert all(len(session) <= 256 for session in sessions)


def test_model_is_rewritten_only_when_configured():
    payload = {"model": "short"}
    assert rewrite_request(payload, provider_only=["a"])["model"] == "short"
    assert (
        rewrite_request(payload, provider_only=["a"], model_id="org/full")["model"]
        == "org/full"
    )


@pytest.mark.parametrize("raw", [None, "", "[]", '[""]', '"openai"', "[1]"])
def test_process_refuses_to_start_without_a_pin(raw):
    with pytest.raises(ValueError):
        openrouter_sidecar.parse_provider_only(raw)


def _run_script(*args, **env):
    return subprocess.run(
        [sys.executable, openrouter_sidecar.__file__, *map(str, args)],
        env={"PATH": os.environ["PATH"], **env},
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.skipif(sys.platform != "linux", reason="the sidecar runs on Linux")
def test_process_serves_after_start_returns_and_leaves_nothing_behind(
    tmp_path, upstream
):
    pid_path, log = tmp_path / "pid", tmp_path / "logs" / "stderr.log"
    env = {
        "OPENROUTER_SIDECAR_API_KEY": "upstream-key",
        "OPENROUTER_SIDECAR_PROVIDER_ONLY": json.dumps(PIN["only"]),
        "OPENROUTER_SIDECAR_LOCAL_TOKEN": "local-token",
        "OPENROUTER_SIDECAR_UPSTREAM_BASE_URL": (
            f"http://127.0.0.1:{upstream.server_address[1]}/api/v1"
        ),
    }
    started = _run_script("start", pid_path, log, **env)
    assert started.returncode == 0, started.stderr
    origin, pid = started.stdout.strip(), int(pid_path.read_text())
    try:
        _open(f"{origin}/v1/responses", {"model": "m"}).close()
        assert upstream.requests[0][2]["provider"] == PIN
        assert _run_script("start", pid_path, log, **env).returncode == 1
    finally:
        stopped = _run_script("stop", pid_path)
    assert stopped.returncode == 0, stopped.stderr
    assert not pid_path.exists()
    assert not openrouter_sidecar._is_running(pid)
    with pytest.raises(urllib.error.URLError):
        _open(f"{origin}/v1/models")
    assert _run_script("stop", pid_path).returncode == 0


def test_process_reports_a_missing_pin(tmp_path):
    failed = _run_script("start", tmp_path / "pid", tmp_path / "log")
    assert failed.returncode == 1
    assert "OPENROUTER_SIDECAR_PROVIDER_ONLY" in failed.stderr
    assert not (tmp_path / "pid").exists()
