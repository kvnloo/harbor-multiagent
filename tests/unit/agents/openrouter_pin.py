"""Pin OpenRouter models in tests that are parametrized over several providers."""


def openrouter_pin(model_name: str | None, *, skip: bool = False) -> list[str] | None:
    """The ``model_provider`` a valid configuration needs for ``model_name``."""
    if skip or not model_name or not model_name.startswith("openrouter/"):
        return None
    return ["openai"]
