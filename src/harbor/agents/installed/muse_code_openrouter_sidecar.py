"""Localhost OpenRouter Responses API sidecar for Muse Code.

Translates Muse Code's Meta-native endpoint calls (/muse-code/models and
/v1/responses) into OpenRouter /api/v1/responses requests with optional
provider pinning and sticky session routing for prompt cache reuse.
"""

from __future__ import annotations

import http.server
import json
import os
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


def _parse_provider_only(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    parsed = json.loads(raw)
    if (
        not isinstance(parsed, list)
        or not parsed
        or not all(isinstance(item, str) and item.strip() for item in parsed)
    ):
        raise ValueError(
            "MUSE_OPENROUTER_PROVIDER_ONLY must be a non-empty JSON string list"
        )
    return [item.strip() for item in parsed]


def _fetch_model_limits(
    upstream_base_url: str, model_id: str, api_key: str
) -> tuple[int, int]:
    url = f"{upstream_base_url.rstrip('/')}/models"
    req = urllib.request.Request(
        url,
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
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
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


def rewrite_responses_request(
    payload: dict[str, Any],
    *,
    model_id: str,
    provider_only: list[str] | None,
) -> dict[str, Any]:
    rewritten = dict(payload)
    rewritten["model"] = model_id
    cache_key = rewritten.get("prompt_cache_key")
    if isinstance(cache_key, str) and cache_key and not rewritten.get("session_id"):
        rewritten["session_id"] = cache_key
    if provider_only:
        rewritten["provider"] = {
            "only": list(provider_only),
            "allow_fallbacks": False,
        }
    return rewritten


def _extract_usage_record(
    response_obj: dict[str, Any],
    *,
    provider_only: list[str] | None,
    ttft_ms: int | None,
    total_ms: int,
) -> dict[str, Any] | None:
    usage = response_obj.get("usage")
    if not isinstance(usage, dict):
        return None
    input_details = usage.get("input_tokens_details") or {}
    cost = usage.get("cost")
    return {
        "response_id": response_obj.get("id"),
        "status": response_obj.get("status"),
        "model": response_obj.get("model"),
        "provider_only": provider_only,
        "input_tokens": usage.get("input_tokens"),
        "cached_tokens": input_details.get("cached_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "cost_usd": float(cost) if isinstance(cost, (int, float)) else None,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
    }


class SidecarServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        api_key: str,
        upstream_base_url: str,
        model_id: str,
        provider_only: list[str] | None = None,
        local_token: str | None = None,
        usage_log_path: Path | None = None,
        fetch_limits: bool = True,
    ) -> None:
        self.api_key = api_key
        self.upstream_base_url = upstream_base_url.rstrip("/")
        self.model_id = model_id
        self.provider_only = provider_only
        self.local_token = local_token
        self.usage_log_path = usage_log_path
        self._usage_lock = threading.Lock()
        self._catalog_lock = threading.Lock()
        self._catalog_payload: bytes | None = None
        self._fetch_limits = fetch_limits
        super().__init__(server_address, SidecarHandler)

    def catalog_bytes(self) -> bytes:
        with self._catalog_lock:
            if self._catalog_payload is None:
                if self._fetch_limits:
                    ctx, out = _fetch_model_limits(
                        self.upstream_base_url, self.model_id, self.api_key
                    )
                else:
                    ctx, out = DEFAULT_CONTEXT_LIMIT, DEFAULT_OUTPUT_LIMIT
                self._catalog_payload = json.dumps(
                    build_catalog_payload(self.model_id, ctx, out)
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


class SidecarHandler(http.server.BaseHTTPRequestHandler):
    server: SidecarServer
    protocol_version = "HTTP/1.1"

    def _authorized(self) -> bool:
        expected = self.server.local_token
        if not expected:
            return True
        return self.headers.get("Authorization") == f"Bearer {expected}"

    def _send_json(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self._authorized():
            self._send_json(401, b'{"error":{"message":"Unauthorized"}}')
            return
        path = self.path.split("?", 1)[0]
        if path in ("/muse-code/models", "/v1/models", "/models"):
            self._send_json(200, self.server.catalog_bytes())
            return
        self._send_json(404, b'{"error":{"message":"Not found"}}')

    def do_POST(self) -> None:
        if not self._authorized():
            self._send_json(401, b'{"error":{"message":"Unauthorized"}}')
            return
        path = self.path.split("?", 1)[0]
        if not path.endswith("/responses"):
            self._send_json(404, b'{"error":{"message":"Not found"}}')
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body)
        except ValueError as exc:
            msg = json.dumps({"error": {"message": f"Invalid JSON: {exc}"}}).encode(
                "utf-8"
            )
            self._send_json(400, msg)
            return

        rewritten = rewrite_responses_request(
            payload,
            model_id=self.server.model_id,
            provider_only=self.server.provider_only,
        )
        upstream_url = f"{self.server.upstream_base_url}/responses"
        req = urllib.request.Request(
            upstream_url,
            data=json.dumps(rewritten).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.server.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        started = time.monotonic()
        ttft_ms: int | None = None
        usage_record: dict[str, Any] | None = None
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                content_type = resp.headers.get("Content-Type", "application/json")
                is_sse = "text/event-stream" in content_type.lower()
                if is_sse:
                    self.send_response(resp.status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.readline()
                        if not chunk:
                            break
                        if ttft_ms is None and chunk.strip():
                            ttft_ms = int((time.monotonic() - started) * 1000)
                        if chunk.startswith(b"data: ") and (
                            b'"response.completed"' in chunk
                            or b'"response.incomplete"' in chunk
                        ):
                            try:
                                event = json.loads(
                                    chunk[6:].decode("utf-8", "replace").strip()
                                )
                                response_obj = event.get("response")
                                if isinstance(response_obj, dict):
                                    usage_record = _extract_usage_record(
                                        response_obj,
                                        provider_only=self.server.provider_only,
                                        ttft_ms=ttft_ms,
                                        total_ms=int(
                                            (time.monotonic() - started) * 1000
                                        ),
                                    )
                            except ValueError:
                                pass
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    body = resp.read()
                    ttft_ms = int((time.monotonic() - started) * 1000)
                    try:
                        parsed = json.loads(body)
                        if isinstance(parsed, dict):
                            usage_record = _extract_usage_record(
                                parsed,
                                provider_only=self.server.provider_only,
                                ttft_ms=ttft_ms,
                                total_ms=ttft_ms,
                            )
                    except ValueError:
                        pass
                    self._send_json(resp.status, body)
        except urllib.error.HTTPError as exc:
            err_body = exc.read()
            self._send_json(exc.code, err_body)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            err = json.dumps(
                {"error": {"message": f"Sidecar upstream error: {exc}"}}
            ).encode()
            self._send_json(502, err)
        finally:
            self.server.record_usage(usage_record)

    @override
    def log_message(self, format: str, *args: Any) -> None:
        return


def _update_settings(settings_path: Path, base_url: str) -> None:
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    settings["endpoint_transport"] = {
        "base_url": base_url,
        "auth": "bearer",
    }
    tmp_path = settings_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(settings), encoding="utf-8")
    tmp_path.replace(settings_path)


def main() -> int:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    model_id = os.environ.get("MUSE_OPENROUTER_MODEL", "").strip()
    if not api_key:
        print("OPENROUTER_API_KEY is required", file=sys.stderr)
        return 1
    if not model_id:
        print("MUSE_OPENROUTER_MODEL is required", file=sys.stderr)
        return 1

    upstream_base_url = (
        os.environ.get(
            "MUSE_OPENROUTER_UPSTREAM_BASE_URL", DEFAULT_UPSTREAM_BASE_URL
        ).strip()
        or DEFAULT_UPSTREAM_BASE_URL
    )
    provider_only = _parse_provider_only(
        os.environ.get("MUSE_OPENROUTER_PROVIDER_ONLY")
    )
    local_token = os.environ.get("MUSE_OPENROUTER_LOCAL_TOKEN") or None
    usage_log_raw = os.environ.get("MUSE_OPENROUTER_USAGE_LOG")
    usage_log = Path(usage_log_raw) if usage_log_raw else None

    server = SidecarServer(
        ("127.0.0.1", 0),
        api_key=api_key,
        upstream_base_url=upstream_base_url,
        model_id=model_id,
        provider_only=provider_only,
        local_token=local_token,
        usage_log_path=usage_log,
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}/v1"

    settings_raw = os.environ.get("MUSE_OPENROUTER_SETTINGS_PATH")
    if settings_raw:
        _update_settings(Path(settings_raw), base_url)

    ready_raw = os.environ.get("MUSE_OPENROUTER_READY_PATH")
    if ready_raw:
        ready_path = Path(ready_raw)
        tmp_ready = ready_path.with_suffix(".tmp")
        tmp_ready.write_text(base_url, encoding="utf-8")
        tmp_ready.replace(ready_path)

    def _handle_stop(_signum: int, _frame: Any) -> None:
        os._exit(0)

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
