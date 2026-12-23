"""Every agent either enforces an OpenRouter provider pin or refuses it by name."""

import asyncio
import base64
import json
import os
import re

import pytest

from harbor.agents.agent_auth_resolution import (
    is_openrouter_url,
    resolve_agent_model_connection,
)
from harbor.agents.factory import AgentFactory
from harbor.agents.installed.base import BaseInstalledAgent
from harbor.models.agent.context import AgentContext
from harbor.models.agent.name import AgentName
from harbor.models.bridge import BridgeKind
from harbor.models.task.config import TaskOS
from harbor.models.trial.config import AgentConfig
from tests.unit.agents.installed.openrouter_environment import (
    SIDECAR_ORIGIN,
    RecordingEnvironment,
)

KEY = "sk-real-credential"
MODEL = "openrouter/openai/gpt-6"
UNPINNED = "require explicit upstream provider pinning"
DIRECT = "only supported with OpenRouter endpoints"

# The path each agent's client expects before the part it appends itself.
ROUTED = {
    "aider": "/api/v1",
    "claude-code": "/api",
    "code-puppy": "/api/v1",
    "codex": "/api/v1",
    "copilot-cli": "/api/v1",
    "deerflow": "/api/v1",
    "fx": "/api/v1",
    "fx-dev": "/api/v1",
    "goose": "",
    "grok-build": "/api/v1",
    "hermes": "/api/v1",
    "kimi-cli": "/api/v1",
    "kimi-code": "/api/v1",
    "langgraph": "/api/v1",
    "mcode": "/api/v1",
    "mimo": "/api/v1",
    "mini-swe-agent": "/api/v1",
    "muse-code": "/api/v1",
    "nemo-agent": "/api/v1",
    "openclaw": "/api/v1",
    "opencode": "/api/v1",
    "opencode-v2": "/api/v1",
    "openhands": "/api/v1",
    "openhands-sdk": "/api/v1",
    "pi": "/api/v1",
    "qwen-coder": "/api/v1",
    "strands": "/api/v1",
    "swe-agent": "/api/v1",
    "trae-agent": "/api/v1",
    "vibe": "/api/v1",
}
REFUSED = {
    "acp",
    "antigravity-cli",
    "antigravity-sdk",
    "cline-cli",
    "cortex-code",
    "cursor-cli",
    "devin",
    "eve",
    "fabric",
    "gemini-cli",
    "junie",
    "rovodev-cli",
}
HOST_SIDE = {"computer-1", "dspy-rlm", "terminus-2"}
NON_MODEL = {"nop", "oracle"}


@pytest.fixture(autouse=True)
def _no_ambient_connection(monkeypatch):
    for name in os.environ:
        if re.search(r"_KEY|_TOKEN|_BASE|_URL|_HOST", name):
            monkeypatch.delenv(name)


def _config(name: str, tmp_path, **options) -> AgentConfig:
    kwargs = {}
    if name == "langgraph":
        project = tmp_path / "graph"
        project.mkdir(exist_ok=True)
        (project / "graph.py").write_text("graph = None\n")
        (project / "langgraph.json").write_text(
            json.dumps({"dependencies": ["."], "graphs": {"a": "./graph.py:graph"}})
        )
        kwargs = {"project_path": str(project)}
    return AgentConfig(
        **{
            "name": name,
            "model_name": MODEL,
            "model_provider": ["azure"],
            "env": {"OPENROUTER_API_KEY": KEY},
            "kwargs": kwargs,
            **options,
        }
    )


def _agent(config: AgentConfig, tmp_path) -> BaseInstalledAgent:
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    agent = AgentFactory.create_agent_from_config(config, logs_dir=logs)
    assert isinstance(agent, BaseInstalledAgent)
    return agent


async def _run(agent: BaseInstalledAgent) -> RecordingEnvironment:
    if config_context := getattr(agent, "_resolve_runtime_context", None):
        await config_context(RecordingEnvironment())
    environment = RecordingEnvironment()
    with environment.scoped_exec_env(agent.extra_env):
        await agent.run("Solve it", environment, AgentContext())
    return environment


def _delivered(environment: RecordingEnvironment, tmp_path) -> str:
    """Everything the harness could read: commands, env, uploads and mounted logs."""
    parts = [e.command + json.dumps(e.env) for e in environment.harness_execs]
    parts += [
        text for path, text in environment.uploads.items() if "sidecar" not in path
    ]
    parts += [
        path.read_text() for path in (tmp_path / "logs").rglob("*") if path.is_file()
    ]
    text = "\n".join(parts)
    for encoded in re.findall(r"([A-Za-z0-9+/=]{40,})'? \| base64 -d", text):
        text += base64.b64decode(encoded).decode()
    return text


def test_every_registered_agent_is_classified():
    assert set(ROUTED) | REFUSED | HOST_SIDE | NON_MODEL == set(
        AgentFactory.registered_names()
    )


@pytest.mark.parametrize("name", ROUTED)
async def test_agent_reaches_openrouter_only_through_the_sidecar(name, tmp_path):
    config = _config(name, tmp_path)
    AgentFactory.run_preflight(config)
    agent = _agent(config, tmp_path)
    environment = await _run(agent)

    start = environment.sidecar_start.env
    assert start["OPENROUTER_SIDECAR_API_KEY"] == KEY
    assert json.loads(start["OPENROUTER_SIDECAR_PROVIDER_ONLY"]) == ["azure"]
    assert (
        start["OPENROUTER_SIDECAR_UPSTREAM_BASE_URL"] == "https://openrouter.ai/api/v1"
    )
    assert start["OPENROUTER_SIDECAR_SESSION_ID"]
    token = start["OPENROUTER_SIDECAR_LOCAL_TOKEN"]

    delivered = _delivered(environment, tmp_path)
    urls = set(re.findall(rf"{re.escape(SIDECAR_ORIGIN)}([\w/.-]*)", delivered))
    assert urls == {ROUTED[name]}
    assert token in delivered
    assert KEY not in delivered
    assert "openrouter.ai" not in delivered

    # Nothing about the local address survives the run.
    assert "openrouter_sidecar.py stop" in environment.execs[-1].command
    assert agent.model_connection.api_key == KEY
    assert SIDECAR_ORIGIN not in str(agent.model_connection)


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_agent_that_cannot_enforce_a_pin_refuses_it_by_name(name, tmp_path):
    for pin in (["azure"], None):
        config = _config(name, tmp_path, model_provider=pin)
        with pytest.raises(ValueError) as error:
            AgentFactory.run_preflight(config, skip_credential_checks=True)
        assert name in str(error.value).lower().replace(" ", "-") or (
            pin is None and UNPINNED in str(error.value)
        )


@pytest.mark.parametrize("name", sorted(REFUSED))
async def test_agent_that_cannot_enforce_a_pin_never_launches(name, tmp_path):
    try:
        agent = _agent(_config(name, tmp_path, model_provider=None), tmp_path)
    except ValueError:
        return
    environment = RecordingEnvironment()
    with pytest.raises(ValueError):
        await agent.run("Solve it", environment, AgentContext())
    assert environment.execs == []


@pytest.mark.parametrize("name", [*ROUTED, *sorted(HOST_SIDE)])
def test_openrouter_requires_a_pin(name, tmp_path):
    with pytest.raises(ValueError, match=UNPINNED):
        resolve_agent_model_connection(_config(name, tmp_path, model_provider=None))


@pytest.mark.parametrize(
    "base_url",
    ["https://openrouter.ai/api/v1", "https://eu.openrouter.ai/api/v1"],
)
async def test_openrouter_base_url_is_pinned_for_other_model_names(base_url, tmp_path):
    options = {
        "model_name": "openai/gpt-6",
        "base_url": base_url,
        "env": {"OPENAI_API_KEY": KEY, "OPENAI_BASE_URL": base_url},
    }
    with pytest.raises(ValueError, match=UNPINNED):
        resolve_agent_model_connection(
            _config("codex", tmp_path, model_provider=None, **options)
        )
    environment = await _run(_agent(_config("codex", tmp_path, **options), tmp_path))
    assert environment.sidecar_start.env["OPENROUTER_SIDECAR_UPSTREAM_BASE_URL"] == (
        base_url
    )
    delivered = _delivered(environment, tmp_path)
    assert f"{SIDECAR_ORIGIN}/api/v1" in delivered
    assert KEY not in delivered
    assert "openrouter.ai" not in delivered


@pytest.mark.parametrize("name", ["codex", "terminus-2", "claude-code"])
def test_direct_endpoints_reject_a_pin(name, tmp_path):
    config = _config(
        name,
        tmp_path,
        model_name="openai/gpt-6",
        base_url="https://api.example.com/v1",
        env={"OPENAI_API_KEY": KEY},
    )
    with pytest.raises(ValueError, match=DIRECT):
        resolve_agent_model_connection(config)


async def test_direct_endpoints_run_without_a_sidecar(tmp_path):
    config = _config(
        "codex",
        tmp_path,
        model_name="openai/gpt-6",
        model_provider=None,
        env={"OPENAI_API_KEY": KEY},
    )
    environment = await _run(_agent(config, tmp_path))
    assert not any("sidecar" in e.command for e in environment.execs)


@pytest.mark.parametrize("name", sorted(NON_MODEL))
def test_non_model_agents_are_unaffected(name, tmp_path):
    AgentFactory.run_preflight(_config(name, tmp_path, model_provider=None))


def test_bridge_refuses_a_pin(tmp_path):
    with pytest.raises(ValueError, match="'codex'.*over the acp bridge"):
        resolve_agent_model_connection(
            _config("codex", tmp_path), bridge=BridgeKind.ACP
        )


async def test_selected_key_name_reaches_only_the_sidecar(tmp_path):
    config = _config(
        "codex",
        tmp_path,
        model_api_key_name="TEAM_KEY",
        env={"TEAM_KEY": KEY, "OPENROUTER_API_KEY": "unrelated"},
    )
    environment = await _run(_agent(config, tmp_path))
    start = environment.sidecar_start.env
    assert start["OPENROUTER_SIDECAR_API_KEY"] == KEY
    launch = next(e for e in environment.harness_execs if "codex exec" in e.command)
    assert launch.env["OPENAI_API_KEY"] == start["OPENROUTER_SIDECAR_LOCAL_TOKEN"]
    assert KEY not in _delivered(environment, tmp_path)


@pytest.mark.parametrize(
    ("name", "option"), [("opencode", "opencode_config"), ("mimo", "mimo_config")]
)
@pytest.mark.parametrize("chosen", [None, "openrouter/openai/gpt-6-luna"])
async def test_title_model_can_be_served_by_the_pinned_provider(
    name, option, chosen, tmp_path
):
    kwargs = {option: {"small_model": chosen}} if chosen else {}
    environment = await _run(_agent(_config(name, tmp_path, kwargs=kwargs), tmp_path))
    delivered = _delivered(environment, tmp_path)
    (small_model,) = re.findall(r'"small_model": "([^"]+)"', delivered)
    assert small_model == (chosen or MODEL)


async def test_resume_starts_a_new_sidecar_in_the_same_session(tmp_path):
    agent = _agent(_config("claude-code", tmp_path), tmp_path)
    first = await _run(agent)
    second = RecordingEnvironment()
    await agent.resume("Continue", second, AgentContext())
    started = [e.sidecar_start.env for e in (first, second)]
    assert len({env["OPENROUTER_SIDECAR_SESSION_ID"] for env in started}) == 1
    assert len({env["OPENROUTER_SIDECAR_LOCAL_TOKEN"] for env in started}) == 2
    launch = next(e for e in second.harness_execs if "--continue" in e.command)
    assert launch.env["ANTHROPIC_BASE_URL"] == f"{SIDECAR_ORIGIN}/api"
    assert "openrouter_sidecar.py stop" in second.execs[-1].command


@pytest.mark.parametrize("cancel", [False, True])
async def test_sidecar_stops_when_the_agent_fails_or_is_cancelled(tmp_path, cancel):
    agent = _agent(_config("codex", tmp_path), tmp_path)
    environment = RecordingEnvironment()
    record = environment.exec

    async def execute(command, **kwargs):
        if "codex exec" in command:
            if cancel:
                await asyncio.Event().wait()
            raise RuntimeError("agent crashed")
        return await record(command, **kwargs)

    environment.exec = execute  # ty: ignore[invalid-assignment]
    with pytest.raises(TimeoutError if cancel else RuntimeError):
        async with asyncio.timeout(0.5 if cancel else None):
            await agent.run("Solve it", environment, AgentContext())
    assert "openrouter_sidecar.py stop" in environment.execs[-1].command
    assert agent.model_connection.api_key == KEY


async def test_agent_does_not_run_when_the_sidecar_does_not_start(tmp_path):
    agent = _agent(_config("codex", tmp_path), tmp_path)
    environment = RecordingEnvironment()
    record = environment.exec

    async def execute(command, **kwargs):
        result = await record(command, **kwargs)
        if "openrouter_sidecar.py start" in command:
            result.stdout = ""
        return result

    environment.exec = execute  # ty: ignore[invalid-assignment]
    with pytest.raises(RuntimeError, match="sidecar did not start"):
        await agent.run("Solve it", environment, AgentContext())
    assert not any("codex exec" in e.command for e in environment.execs)


async def test_windows_environments_are_refused(tmp_path):
    environment = RecordingEnvironment()
    environment.os = TaskOS.WINDOWS
    agent = _agent(_config("codex", tmp_path), tmp_path)
    with pytest.raises(ValueError, match="'codex'.*Windows"):
        await agent.run("Solve it", environment, AgentContext())
    assert environment.execs == []


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://openrouter.ai/api/v1", True),
        ("https://eu.openrouter.ai", True),
        ("https://OpenRouter.ai/api", True),
        ("https://notopenrouter.ai/api/v1", False),
        ("https://openrouter.ai.example.com/v1", False),
        ("https://proxy.example/openrouter.ai", False),
        ("", False),
        (None, False),
    ],
)
def test_openrouter_hosts(url, expected):
    assert is_openrouter_url(url) is expected


def test_registry_names_match_the_enum():
    assert {*ROUTED, *REFUSED, *HOST_SIDE, *NON_MODEL} <= set(AgentName.values())
