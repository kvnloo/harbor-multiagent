from collections.abc import Sequence


def normalize_model_provider(value: object) -> list[str] | None:
    """Parse OpenRouter upstream provider slugs from a list or comma-separated string."""
    if value is None:
        return None
    if isinstance(value, str):
        items: list[object] = list(value.split(","))
    elif isinstance(value, Sequence):
        items = list(value)
    else:
        raise ValueError("model_provider must be a string or list of strings")
    slugs = [item.strip() if isinstance(item, str) else "" for item in items]
    if not slugs or not all(slugs):
        raise ValueError("model_provider must contain only non-empty provider slugs")
    return slugs
