from contextlib import asynccontextmanager

import pytest

from harbor.agents.installed.base import BaseInstalledAgent


@pytest.fixture
def without_openrouter_sidecar(monkeypatch):
    """Run agents against the configured endpoint itself.

    For tests of how an agent renders the endpoint and credential it is given.
    test_openrouter_provider_pinning.py covers how the sidecar replaces both.
    """

    @asynccontextmanager
    async def direct(self, environment):
        yield

    monkeypatch.setattr(BaseInstalledAgent, "_openrouter_sidecar", direct)
