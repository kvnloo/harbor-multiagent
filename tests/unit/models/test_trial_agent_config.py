import pytest
from pydantic import ValidationError

from harbor.models.job.config import JobConfig
from harbor.models.trial.config import AgentConfig, TrialConfig


@pytest.mark.parametrize("in_kwargs", [False, True])
def test_base_url_round_trips_in_job_configuration(in_kwargs):
    endpoint = "https://inference.example/v1"
    agent = {"name": "codex", "model_name": "openai/test"}
    if in_kwargs:
        agent["kwargs"] = {"base_url": endpoint}
    else:
        agent["base_url"] = endpoint
    config = JobConfig.model_validate({"agents": [agent]})
    saved = config.model_dump(mode="json")
    saved_agent = saved["agents"][0]
    assert "model_base_url" not in saved_agent
    assert (saved_agent["kwargs"] if in_kwargs else saved_agent)["base_url"] == endpoint
    assert JobConfig.model_validate(saved) == config
    assert "base_url" in AgentConfig.model_json_schema()["properties"]
    assert "model_base_url" not in AgentConfig.model_json_schema()["properties"]


def test_resume_trajectory_defaults_to_false():
    config = TrialConfig.model_validate(
        {"task": {"path": "examples/tasks/hello-world"}}
    )
    assert config.agent.resume_trajectory is False
    assert config.agent.load_trajectory is None


def test_resume_trajectory_round_trips():
    config = AgentConfig(resume_trajectory=True)
    assert AgentConfig.model_validate(config.model_dump()).resume_trajectory is True


def test_load_trajectory_round_trips():
    path = "agent/sessions/projects/-app/d7d4e19e.jsonl"
    config = AgentConfig(load_trajectory=path)
    assert AgentConfig.model_validate(config.model_dump()).load_trajectory == path


async def test_typed_agent_kwargs_survive_job_save_and_resume(tmp_path):
    from pydantic import BaseModel, Field

    from harbor.job import Job

    class ModelOptions(BaseModel):
        provider: str
        model: str
        temperature: float | None = None
        settings: dict[str, str] = Field(default_factory=dict)

    typed = ModelOptions(provider="openai", model="test")
    kwargs = {"custom_model": typed, "plain": {"empty": []}, "enabled": False}
    config = JobConfig(
        jobs_dir=tmp_path,
        job_name="typed-options",
        quiet=True,
        agents=[AgentConfig(name="nop", kwargs=kwargs)],
    )
    job = Job(config, _task_configs=[], _metrics={}, _task_download_results={})
    await job.run()
    assert JobConfig.model_validate_json(job._job_config_path.read_text()) == config
    job._maybe_init_existing_job()
    assert job._existing_trial_configs == []
    assert config.agents[0].kwargs["custom_model"] is typed
    assert config.agents[0].model_dump()["kwargs"]["custom_model"] == typed.model_dump()
    assert config.agents[0].kwargs["plain"] == {"empty": []}
    assert config.agents[0].kwargs["enabled"] is False
    assert kwargs["custom_model"] is typed


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("openai", ["openai"]),
        (" google-vertex/global , azure ", ["google-vertex/global", "azure"]),
        ([" openai "], ["openai"]),
    ],
)
def test_model_provider_normalizes_and_round_trips(value, expected):
    config = AgentConfig(model_provider=value)
    assert config.model_provider == expected
    assert AgentConfig.model_validate_json(config.model_dump_json()) == config


@pytest.mark.parametrize("value", ["", " ", "openai,", [], [""], [1], 1, {"a": "b"}])
def test_model_provider_rejects_empty_or_malformed_pins(value):
    with pytest.raises(ValidationError, match="model_provider"):
        AgentConfig(model_provider=value)


def test_trial_schema_describes_model_provider_for_every_agent_config():
    definitions = TrialConfig.model_json_schema()["$defs"]
    for name in ("AgentConfig", "Participant", "UserAgentConfig"):
        assert definitions[name]["properties"]["model_provider"]["anyOf"] == [
            {"items": {"type": "string"}, "minItems": 1, "type": "array"},
            {"type": "null"},
        ]


def test_participants_inherit_model_provider():
    config = TrialConfig.model_validate(
        {
            "task": {"path": "task"},
            "participants": [
                {
                    "seat": "p1",
                    "name": "codex",
                    "model_name": "openrouter/openai/gpt-6",
                    "model_provider": "openai,azure",
                }
            ],
        }
    )
    assert config.participants[0].model_provider == ["openai", "azure"]
