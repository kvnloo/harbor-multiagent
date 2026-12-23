"""Host-side LiteLLM requests carry the OpenRouter provider pin on every API."""

import http.server
import json
import threading
from unittest.mock import AsyncMock, patch

import dspy
import litellm
import pytest

from harbor.agents.computer_1.computer_1 import Computer1, Computer1Chat
from harbor.agents.dspy_rlm import DspyRlmAgent
from harbor.agents.terminus_2 import Terminus2
from harbor.llms.lite_llm import LiteLLM
from harbor.models.agent.context import AgentContext

GPT = "openrouter/openai/gpt-6"
CLAUDE = "openrouter/anthropic/claude-sonnet-5-5"
PIN = {"only": ["azure"], "allow_fallbacks": False}


@pytest.fixture
def endpoint():
    requests = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, json.loads(body)))
            reply = b'{"error":{"message":"stop","type":"invalid_request_error"}}'
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, format, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", requests
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    ("model", "options", "base_path", "request_path"),
    [
        (GPT, {}, "/api/v1", "/api/v1/chat/completions"),
        (
            GPT,
            {"model_api_format": "openai_chat_completions"},
            "/api/v1",
            "/api/v1/chat/completions",
        ),
        (
            GPT,
            {"model_api_format": "openai_responses"},
            "/api/v1",
            "/api/v1/responses",
        ),
        (GPT, {"use_responses_api": True}, "/api/v1", "/api/v1/responses"),
        (
            CLAUDE,
            {"model_api_format": "anthropic_messages"},
            "/api",
            "/api/v1/messages",
        ),
        ("openai/gpt-6", {}, "/api/v1", "/api/v1/chat/completions"),
    ],
)
async def test_every_api_format_sends_the_pin(
    endpoint, model, options, base_path, request_path
):
    origin, requests = endpoint
    llm = LiteLLM(
        model,
        api_base=origin + base_path,
        api_key="key",
        model_provider=["azure"],
        **options,
    )

    with pytest.raises(litellm.BadRequestError):
        await llm.call("hi", extra_body={"provider": {"order": ["other"]}})

    path, body = requests[0]
    assert path == request_path
    assert body["provider"] == PIN


async def test_unpinned_requests_are_unchanged(endpoint):
    origin, requests = endpoint
    llm = LiteLLM("openai/gpt-6", api_base=f"{origin}/v1", api_key="key")

    with pytest.raises(litellm.BadRequestError):
        await llm.call("hi")

    assert "provider" not in requests[0][1]


@pytest.mark.parametrize(
    ("model", "api_format", "base_path"),
    [(GPT, None, "/api/v1"), (CLAUDE, "anthropic_messages", "/api")],
)
async def test_terminus_sends_the_pin(endpoint, tmp_path, model, api_format, base_path):
    origin, requests = endpoint
    agent = Terminus2(
        logs_dir=tmp_path,
        model_name=model,
        model_provider="azure",
        model_api_format=api_format,
        base_url=origin + base_path,
        extra_env={"OPENROUTER_API_KEY": "key"},
    )

    with pytest.raises(litellm.BadRequestError):
        await agent._llm.call("hi")

    assert requests[0][1]["provider"] == PIN


@pytest.mark.parametrize(
    ("model", "api_format", "base_path"),
    [(GPT, None, "/api/v1"), (CLAUDE, "anthropic_messages", "/api")],
)
async def test_computer_1_sends_the_pin(
    endpoint, tmp_path, model, api_format, base_path
):
    origin, requests = endpoint
    agent = Computer1(
        logs_dir=tmp_path,
        model_name=model,
        model_provider=["azure"],
        model_api_format=api_format,
        base_url=origin + base_path,
        extra_env={"OPENROUTER_API_KEY": "key"},
        enable_episode_logging=False,
        enable_images=True,
    )

    with pytest.raises(litellm.BadRequestError):
        await Computer1Chat(agent._llm).chat("hi")

    assert requests[0][1]["provider"] == PIN


def test_computer_1_refuses_a_pin_for_native_providers(tmp_path):
    with pytest.raises(ValueError, match="'computer-1' does not support OpenRouter"):
        Computer1(
            logs_dir=tmp_path,
            model_name="anthropic/claude-opus-4-7",
            model_provider=["anthropic"],
            base_url="https://openrouter.ai/api/v1",
            extra_env={"ANTHROPIC_API_KEY": "key"},
        )


async def _dspy_language_models(tmp_path, **options):
    """Run the agent up to the RLM call and return its two language models."""
    environment = AsyncMock()
    environment.exec.return_value.stdout = ""
    agent = DspyRlmAgent(tmp_path, extra_env={"OPENROUTER_API_KEY": "key"}, **options)
    captured = []

    def capture(dspy_module, rlm, lm, input_kwargs):
        captured.extend((lm, rlm.sub_lm))
        raise InterruptedError

    with patch.object(agent, "_execute_rlm", capture):
        with pytest.raises(InterruptedError):
            await agent.run("task", environment, AgentContext())
    return captured


@pytest.mark.parametrize(
    ("model", "api_format", "base_path"),
    [
        ("openrouter/openai/gpt-4o-mini", None, "/api/v1"),
        (CLAUDE, "anthropic_messages", "/api"),
    ],
)
async def test_dspy_sends_the_pin(endpoint, tmp_path, model, api_format, base_path):
    origin, requests = endpoint
    lm, _ = await _dspy_language_models(
        tmp_path,
        model_name=model,
        model_provider=["azure"],
        model_api_format=api_format,
        base_url=origin + base_path,
    )

    with pytest.raises(litellm.BadRequestError):
        lm("hi")

    assert requests[0][1]["provider"] == PIN


async def test_dspy_pins_only_an_openrouter_sub_model(tmp_path):
    options = {"model_name": "openrouter/openai/gpt-4o-mini", "model_provider": "azure"}

    _, routed = await _dspy_language_models(
        tmp_path, sub_model_name="openrouter/openai/gpt-4o", **options
    )
    _, direct = await _dspy_language_models(
        tmp_path, sub_model_name="openai/gpt-4o", **options
    )

    assert isinstance(routed, dspy.LM) and isinstance(direct, dspy.LM)
    assert routed.kwargs["extra_body"] == {"provider": PIN}
    assert "extra_body" not in direct.kwargs


async def test_dspy_refuses_an_unpinned_openrouter_sub_model(tmp_path):
    agent = DspyRlmAgent(
        tmp_path,
        model_name="openai/gpt-4o",
        sub_model_name="openrouter/openai/gpt-4o",
    )

    with pytest.raises(ValueError, match="cannot pin the OpenRouter sub_model_name"):
        await agent.run("task", AsyncMock(), AgentContext())
