"""A recording environment that answers the OpenRouter sidecar's start command."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from harbor.models.task.config import TaskOS

SIDECAR_ORIGIN = "http://127.0.0.1:43210"


class RecordingEnvironment:
    """Records what reaches the sandbox, with Harbor's exec-env precedence."""

    os = TaskOS.LINUX
    default_user = None
    session_id = "test-session"
    task_env_config = SimpleNamespace(workdir="/workspace")

    def __init__(self) -> None:
        self.execs: list[SimpleNamespace] = []
        self.uploads: dict[str, str] = {}
        self._overlays: list[dict[str, str]] = []

    @contextmanager
    def scoped_exec_env(self, env):
        self._overlays.append(dict(env))
        try:
            yield
        finally:
            self._overlays.pop()

    async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
        merged = dict(env or {})
        for overlay in self._overlays:
            merged.update(overlay)
        self.execs.append(SimpleNamespace(command=command, env=merged))
        stdout = ""
        if "openrouter_sidecar.py start" in command:
            stdout = f"{SIDECAR_ORIGIN}\n"
        elif "CODEX_RUNTIME_ID" in command:
            stdout = "CODEX_RUNTIME_ID 0 0\n"
        elif "fx status --json" in command:
            stdout = '{"build_channel": "dev", "build_revision": "abc"}'
        elif command.endswith("pwd -P && id -u && id -g"):
            stdout = "/workspace\n0\n0\n"
        elif command.endswith("pwd -P"):
            stdout = "/workspace\n"
        return SimpleNamespace(return_code=0, stdout=stdout, stderr="")

    async def upload_file(self, source_path, target_path):
        self.uploads[str(target_path)] = Path(source_path).read_text()

    async def upload_dir(self, source_dir, target_dir):
        for path in Path(source_dir).rglob("*"):
            if path.is_file():
                target = f"{target_dir}/{path.relative_to(source_dir)}"
                self.uploads[target] = path.read_text(errors="replace")

    async def download_file(self, source_path, target_path):
        raise FileNotFoundError(source_path)

    async def download_dir(self, source_dir, target_dir):
        return None

    @property
    def sidecar_start(self) -> SimpleNamespace:
        (start,) = [e for e in self.execs if "openrouter_sidecar.py start" in e.command]
        return start

    @property
    def harness_execs(self) -> list[SimpleNamespace]:
        """Commands run while the sidecar serves the harness."""
        commands = [e.command for e in self.execs]
        first = next(i for i, c in enumerate(commands) if "sidecar.py start" in c)
        last = next(i for i, c in enumerate(commands) if "sidecar.py stop" in c)
        return self.execs[first + 1 : last]
