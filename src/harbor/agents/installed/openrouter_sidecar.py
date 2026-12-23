"""Localhost OpenRouter proxy that pins every request to chosen upstream providers.

Runs inside the agent environment with only the Python standard library. It serves
the OpenAI Responses, OpenAI Chat Completions and Anthropic Messages APIs, adds
``provider.only`` without fallbacks to each request, and streams replies unbuffered.
"""

from __future__ import annotations

import hashlib
import http.client
import http.server
import json
import os
import re
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing import override
else:
    try:
        from typing import override
    except ImportError:

        def override(fn: Any) -> Any:
            return fn


DEFAULT_UPSTREAM_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_CONTEXT_LIMIT = 1_007_997
DEFAULT_OUTPUT_LIMIT = 128_000
EFFORT_VARIANTS = ("minimal", "low", "medium", "high", "xhigh", "max")
INFERENCE_SURFACES = ("/responses", "/chat/completions", "/messages")
MAX_SESSION_ID_LENGTH = 256
UPSTREAM_TIMEOUT_SEC = 600
DRAIN_TIMEOUT_SEC = 2.0
STOP_TIMEOUT_SEC = 5.0

_REQUEST_HEADERS_NOT_FORWARDED = {
    "accept-encoding",
    "authorization",
    "connection",
    "content-encoding",
    "content-length",
    "cookie",
    "expect",
    "host",
    "keep-alive",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "x-api-key",
}
_RESPONSE_HEADERS_NOT_FORWARDED = {
    "connection",
    "content-length",
    "date",
    "keep-alive",
    "server",
    "set-cookie",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def parse_provider_only(raw: str | None) -> list[str]:
    parsed = json.loads(raw) if raw else None
    if (
        not isinstance(parsed, list)
        or not parsed
        or not all(isinstance(item, str) and item.strip() for item in parsed)
    ):
        raise ValueError(
            "OPENROUTER_SIDECAR_PROVIDER_ONLY must be a non-empty JSON string list"
        )
    return [item.strip() for item in parsed]


def _fetch_model_limits(
    upstream_base_url: str, model_id: str, api_key: str
) -> tuple[int, int]:
    req = urllib.request.Request(
        f"{upstream_base_url}/models",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read())
        for entry in payload.get("data", []):
            if entry.get("id") == model_id:
                ctx = entry.get("context_length")
                top = entry.get("top_provider") or {}
                out = top.get("max_completion_tokens")
                return (
                    int(ctx)
                    if isinstance(ctx, int) and ctx > 0
                    else DEFAULT_CONTEXT_LIMIT,
                    int(out)
                    if isinstance(out, int) and out > 0
                    else DEFAULT_OUTPUT_LIMIT,
                )
    except (http.client.HTTPException, OSError, ValueError) as exc:
        print(
            f"OpenRouter catalog lookup fallback for {model_id}: {exc}", file=sys.stderr
        )
    return DEFAULT_CONTEXT_LIMIT, DEFAULT_OUTPUT_LIMIT


def build_catalog_payload(
    model_id: str, context_limit: int, output_limit: int
) -> dict[str, Any]:
    owner = model_id.partition("/")[0] if "/" in model_id else "openrouter"
    return {
        "data": [
            {
                "id": model_id,
                "object": "model",
                "owned_by": owner,
                "metadata": {
                    "muse-code": {
                        "name": model_id,
                        "is_hidden": False,
                        "attachment": True,
                        "reasoning": True,
                        "temperature": False,
                        "tool_call": True,
                        "modalities": {
                            "input": ["text", "image", "video"],
                            "output": ["text"],
                        },
                        "limit": {
                            "context": context_limit,
                            "output": output_limit,
                        },
                        "options": {
                            "reasoningEffort": "high",
                            "forceReasoning": True,
                            "include": ["reasoning.encrypted_content"],
                        },
                        "variants": {
                            tier: {"reasoningEffort": tier} for tier in EFFORT_VARIANTS
                        },
                    }
                },
            }
        ]
    }


def rewrite_request(
    payload: dict[str, Any],
    *,
    provider_only: list[str],
    model_id: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    rewritten = dict(payload)
    if model_id:
        rewritten["model"] = model_id
    if not rewritten.get("session_id"):
        cache_key = rewritten.get("prompt_cache_key")
        sticky = cache_key if isinstance(cache_key, str) and cache_key else session_id
        if sticky:
            if len(sticky) > MAX_SESSION_ID_LENGTH:
                sticky = hashlib.sha256(sticky.encode("utf-8")).hexdigest()
            rewritten["session_id"] = sticky
    rewritten["provider"] = {"only": list(provider_only), "allow_fallbacks": False}
    return rewritten


class UsageCollector:
    """Accumulates the usage each API reports, whole or spread over SSE events."""

    def __init__(self) -> None:
        self._started = time.monotonic()
        self._pending = b""
        self._response: dict[str, Any] = {}
        self._usage: dict[str, Any] = {}
        self._ttft_ms: int | None = None

    def _elapsed_ms(self) -> int:
        return int((time.monotonic() - self._started) * 1000)

    def feed_stream(self, chunk: bytes) -> None:
        lines = (self._pending + chunk).split(b"\n")
        self._pending = lines.pop()
        for line in lines:
            if not line.startswith(b"data:"):
                continue
            if self._ttft_ms is None:
                self._ttft_ms = self._elapsed_ms()
            if b'"usage"' not in line:
                continue
            self._add(line[5:])

    def feed_body(self, body: bytes) -> None:
        self._ttft_ms = self._elapsed_ms()
        self._add(body)

    def _add(self, raw: bytes) -> None:
        try:
            event = json.loads(raw)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        # Responses events nest the object in "response", Messages in "message".
        nested = event.get("response") or event.get("message")
        response = nested if isinstance(nested, dict) else event
        for name in ("id", "status", "model", "provider"):
            if isinstance(response.get(name), str):
                self._response[name] = response[name]
        usage = response.get("usage")
        if isinstance(usage, dict):
            self._usage.update(
                {name: value for name, value in usage.items() if value is not None}
            )

    def record(
        self, *, provider_only: list[str], generation_id: str | None
    ) -> dict[str, Any] | None:
        usage = self._usage
        if not usage:
            return None
        details = (
            usage.get("input_tokens_details")
            or usage.get("prompt_tokens_details")
            or {}
        )
        input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
        cached_tokens = details.get("cached_tokens")
        if "cache_read_input_tokens" in usage:
            # Anthropic's input_tokens leaves out cache reads and writes.
            cached_tokens = usage["cache_read_input_tokens"]
            input_tokens = (
                (input_tokens or 0)
                + cached_tokens
                + usage.get("cache_creation_input_tokens", 0)
            )
        cost = usage.get("cost")
        return {
            "response_id": self._response.get("id"),
            "generation_id": generation_id,
            "status": self._response.get("status"),
            "model": self._response.get("model"),
            "provider": self._response.get("provider"),
            "provider_only": provider_only,
            "input_tokens": input_tokens,
            "cached_tokens": cached_tokens,
            "output_tokens": usage.get("output_tokens", usage.get("completion_tokens")),
            "cost_usd": float(cost) if isinstance(cost, (int, float)) else None,
            "ttft_ms": self._ttft_ms,
            "total_ms": self._elapsed_ms(),
        }


class SidecarServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        api_key: str,
        provider_only: list[str],
        upstream_base_url: str = DEFAULT_UPSTREAM_BASE_URL,
        model_id: str | None = None,
        session_id: str | None = None,
        local_token: str | None = None,
        usage_log_path: Path | None = None,
        fetch_limits: bool = True,
    ) -> None:
        if not provider_only:
            raise ValueError("provider_only must not be empty")
        self.api_key = api_key
        self.provider_only = provider_only
        self.upstream_base_url = upstream_base_url.rstrip("/")
        self.model_id = model_id
        self.session_id = session_id
        self.local_token = local_token
        self.usage_log_path = usage_log_path
        self._fetch_limits = fetch_limits
        self._usage_lock = threading.Lock()
        self._catalog_lock = threading.Lock()
        self._catalog_payload: bytes | None = None
        self._idle = threading.Condition()
        self._active_requests = 0
        super().__init__(server_address, SidecarHandler)

    def catalog_bytes(self, model_id: str) -> bytes:
        with self._catalog_lock:
            if self._catalog_payload is None:
                limits = (
                    _fetch_model_limits(self.upstream_base_url, model_id, self.api_key)
                    if self._fetch_limits
                    else (DEFAULT_CONTEXT_LIMIT, DEFAULT_OUTPUT_LIMIT)
                )
                self._catalog_payload = json.dumps(
                    build_catalog_payload(model_id, *limits)
                ).encode("utf-8")
            return self._catalog_payload

    def record_usage(self, record: dict[str, Any] | None) -> None:
        if record is None or self.usage_log_path is None:
            return
        line = json.dumps(record) + "\n"
        with self._usage_lock:
            self.usage_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.usage_log_path.open("a", encoding="utf-8") as handle:
                handle.write(line)

    def request_started(self) -> None:
        with self._idle:
            self._active_requests += 1

    def request_finished(self) -> None:
        with self._idle:
            self._active_requests -= 1
            self._idle.notify_all()

    def drain(self, timeout: float) -> None:
        """Let replies that are finishing write their usage before exit."""
        with self._idle:
            self._idle.wait_for(lambda: self._active_requests == 0, timeout)


class SidecarHandler(http.server.BaseHTTPRequestHandler):
    server: SidecarServer
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def _authorized(self) -> bool:
        expected = self.server.local_token
        return (
            not expected
            or self.headers.get("Authorization") == f"Bearer {expected}"
            or self.headers.get("x-api-key") == expected
        )

    def _send_body(
        self,
        status: int,
        body: bytes,
        headers: list[tuple[str, str]] | None = None,
    ) -> None:
        self.send_response(status)
        for name, value in headers or [("Content-Type", "application/json")]:
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: int, message: str) -> None:
        self._send_body(status, json.dumps({"error": {"message": message}}).encode())

    def _read_body(self) -> bytes:
        if "chunked" not in self.headers.get("Transfer-Encoding", "").lower():
            return self.rfile.read(int(self.headers.get("Content-Length", "0")))
        body = b""
        while size := int(self.rfile.readline().split(b";", 1)[0], 16):
            body += self.rfile.read(size)
            self.rfile.readline()
        while self.rfile.readline().strip():
            pass
        return body

    def _split_path(self) -> tuple[str, str]:
        path, separator, query = self.path.partition("?")
        return path.rstrip("/"), separator + query

    def _upstream_request(
        self, path: str, data: bytes | None = None
    ) -> urllib.request.Request:
        headers = {
            name: value
            for name, value in self.headers.items()
            if name.lower() not in _REQUEST_HEADERS_NOT_FORWARDED
        }
        if self.server.api_key:
            headers["Authorization"] = f"Bearer {self.server.api_key}"
        if data is not None:
            headers["Content-Type"] = "application/json"
        return urllib.request.Request(
            f"{self.server.upstream_base_url}{path}",
            data=data,
            headers=headers,
            method=self.command,
        )

    def do_GET(self) -> None:
        if not self._authorized():
            self._send_error(401, "Unauthorized")
            return
        path, query = self._split_path()
        if path.endswith(INFERENCE_SURFACES):
            # Clients that try a WebSocket first fall back to HTTP on this status.
            self._send_error(426, "Only HTTP POST is supported")
            return
        models = re.search(r"/models(/.*)?$", path)
        if models is None:
            self._send_error(404, "Not found")
        elif self.server.model_id:
            self._send_body(200, self.server.catalog_bytes(self.server.model_id))
        elif path.endswith("/muse-code/models"):
            self._send_error(404, "Not found")
        else:
            self._forward(self._upstream_request(models.group(0) + query))

    def do_POST(self) -> None:
        # Closing with unread data resets the connection, which can lose the reply.
        try:
            body = self._read_body()
        except ValueError as exc:
            self._send_error(400, f"Invalid request body: {exc}")
            return
        if not self._authorized():
            self._send_error(401, "Unauthorized")
            return
        path, query = self._split_path()
        surface = next((s for s in INFERENCE_SURFACES if path.endswith(s)), None)
        if surface is None:
            self._send_error(404, "Not found")
            return
        if self.headers.get("Content-Encoding", "identity").lower() != "identity":
            self._send_error(415, "Compressed request bodies are not supported")
            return
        try:
            payload = json.loads(body)
        except ValueError as exc:
            self._send_error(400, f"Invalid JSON: {exc}")
            return
        if not isinstance(payload, dict):
            self._send_error(400, "The request body must be a JSON object")
            return
        rewritten = rewrite_request(
            payload,
            provider_only=self.server.provider_only,
            model_id=self.server.model_id,
            session_id=self.server.session_id,
        )
        self.server.request_started()
        try:
            self._forward(
                self._upstream_request(
                    surface + query, json.dumps(rewritten).encode("utf-8")
                ),
                usage=UsageCollector(),
            )
        finally:
            self.server.request_finished()

    def _forward(
        self, request: urllib.request.Request, usage: UsageCollector | None = None
    ) -> None:
        try:
            response = urllib.request.urlopen(request, timeout=UPSTREAM_TIMEOUT_SEC)
            status = response.status
        except urllib.error.HTTPError as exc:
            response = exc
            status = exc.code
        except (http.client.HTTPException, OSError) as exc:
            self._send_error(502, f"Sidecar upstream error: {exc}")
            return
        with response:
            headers = [
                (name, value)
                for name, value in response.headers.items()
                if name.lower() not in _RESPONSE_HEADERS_NOT_FORWARDED
            ]
            try:
                if (
                    "text/event-stream"
                    in response.headers.get("Content-Type", "").lower()
                ):
                    self._stream(status, headers, response, usage)
                    return
                try:
                    body = response.read()
                except (http.client.HTTPException, OSError) as exc:
                    self._send_error(502, f"Sidecar upstream error: {exc}")
                    return
                if usage is not None:
                    usage.feed_body(body)
                self._send_body(status, body, headers)
            finally:
                if usage is not None:
                    self.server.record_usage(
                        usage.record(
                            provider_only=self.server.provider_only,
                            generation_id=response.headers.get("X-Generation-Id"),
                        )
                    )

    def _stream(
        self,
        status: int,
        headers: list[tuple[str, str]],
        response: Any,
        usage: UsageCollector | None,
    ) -> None:
        self.close_connection = True
        self.send_response(status)
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for chunk in iter(lambda: response.read1(65536), b""):
                if usage is not None:
                    usage.feed_stream(chunk)
                self.wfile.write(b"%x\r\n%b\r\n" % (len(chunk), chunk))
            self.wfile.write(b"0\r\n\r\n")
        except (http.client.HTTPException, OSError) as exc:
            # Without the final chunk the client sees a truncated reply, not a full one.
            print(f"Stream interrupted: {exc!r}", file=sys.stderr, flush=True)

    @override
    def log_message(self, format: str, *args: Any) -> None:
        return


def _is_running(pid: int) -> bool:
    """Whether a process is alive; an unreaped zombie counts as stopped."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return Path("/proc/self").exists() is False
    return stat.rpartition(")")[2].split()[0] not in ("Z", "X")


def _wait_until_stopped(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while _is_running(pid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return True


def stop(pid_path: Path) -> int:
    try:
        pid = int(pid_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return 0
    for signum in (signal.SIGTERM, signal.SIGKILL):
        if not _is_running(pid):
            break
        os.kill(pid, signum)
        if _wait_until_stopped(pid, STOP_TIMEOUT_SEC):
            break
    else:
        print(f"OpenRouter sidecar process {pid} did not stop", file=sys.stderr)
        return 1
    pid_path.unlink()
    return 0


def _server_from_env() -> SidecarServer:
    env = os.environ
    usage_log = env.get("OPENROUTER_SIDECAR_USAGE_LOG")
    return SidecarServer(
        ("127.0.0.1", 0),
        api_key=env.get("OPENROUTER_SIDECAR_API_KEY", "").strip(),
        provider_only=parse_provider_only(env.get("OPENROUTER_SIDECAR_PROVIDER_ONLY")),
        upstream_base_url=env.get("OPENROUTER_SIDECAR_UPSTREAM_BASE_URL")
        or DEFAULT_UPSTREAM_BASE_URL,
        model_id=env.get("OPENROUTER_SIDECAR_MODEL") or None,
        session_id=env.get("OPENROUTER_SIDECAR_SESSION_ID") or None,
        local_token=env.get("OPENROUTER_SIDECAR_LOCAL_TOKEN") or None,
        usage_log_path=Path(usage_log) if usage_log else None,
    )


def start(pid_path: Path, log_path: Path) -> int:
    """Detach a listening sidecar, then print its origin."""
    if pid_path.exists():
        print(f"An OpenRouter sidecar already owns {pid_path}", file=sys.stderr)
        return 1
    try:
        server = _server_from_env()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    # The sidecar's threads inherit this mask, which leaves both to sigwait().
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
    # The socket already listens here, so the origin is usable once printed.
    pid = os.fork()
    if pid:
        pid_path.write_text(str(pid), encoding="utf-8")
        print(f"http://127.0.0.1:{server.server_address[1]}", flush=True)
        return 0

    os.setsid()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(os.devnull, "r+b") as devnull, log_path.open("ab") as log:
        os.dup2(devnull.fileno(), 0)
        os.dup2(devnull.fileno(), 1)
        os.dup2(log.fileno(), 2)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    signal.sigwait({signal.SIGTERM, signal.SIGINT})
    server.shutdown()
    server.drain(DRAIN_TIMEOUT_SEC)
    os._exit(0)


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "start":
        return start(Path(argv[1]), Path(argv[2]))
    if len(argv) == 2 and argv[0] == "stop":
        return stop(Path(argv[1]))
    print("usage: openrouter_sidecar.py start PID LOG | stop PID", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
