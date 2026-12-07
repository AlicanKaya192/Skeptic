"""An agent that is a command line, such as a coding agent's headless mode.

The template is split with shell rules first and the placeholders are filled in after, so
a path never needs quoting. No shell runs the command:

    $prompt_file   file holding the prompt for this step, outside the workspace
    $workspace     the workspace folder, which is also the working directory

Write ``$$`` for a literal ``$``. Skeptic itself opens no connection here; the agent the
command starts may use the network, as the user chose it.
"""

import os
import shlex
import shutil
import tempfile
from pathlib import Path
from string import Template

from skeptic.agents.base import AgentError, AgentResult
from skeptic.runner.base import Limits
from skeptic.runner.process import run_process

PLACEHOLDERS = frozenset({"prompt_file", "workspace"})
PROMPT_FILE = "prompt.md"
TAIL_CHARS = 4000


class CommandAgent:
    def __init__(self, template: str) -> None:
        self._argv = [Template(argument) for argument in _split(template)]
        for argument in self._argv:
            _check_placeholders(argument)

    def step(self, prompt: str, workspace: Path, timeout_s: float) -> AgentResult:
        # Outside the workspace, so the prompt does not become one of the agent's files.
        with tempfile.TemporaryDirectory(
            prefix="skeptic-agent-", ignore_cleanup_errors=True
        ) as folder:
            prompt_file = Path(folder) / PROMPT_FILE
            prompt_file.write_text(prompt, encoding="utf-8", newline="\n")
            values = {"prompt_file": str(prompt_file), "workspace": str(workspace)}
            argv = [argument.substitute(values) for argument in self._argv]
            argv[0] = _resolve_program(argv[0], workspace)
            result = run_process(argv, workspace, os.environ, Limits(timeout_s=timeout_s))
        return AgentResult(
            exit_code=result.exit_code,
            stdout_tail=result.stdout[-TAIL_CHARS:],
            stderr_tail=result.stderr[-TAIL_CHARS:],
            timed_out=result.status == "timeout",
            seconds=result.duration_s,
        )


def _split(template: str) -> list[str]:
    try:
        argv = shlex.split(template)
    except ValueError as error:
        raise AgentError(f"--agent cannot be split: {error}; check its quotes") from None
    if not argv:
        raise AgentError("--agent is empty")
    return argv


def _check_placeholders(argument: Template) -> None:
    if not argument.is_valid():
        raise AgentError(
            f"--agent has a $ that is not a placeholder in {argument.template!r}; "
            "write $$ for a literal $"
        )
    unknown = sorted(set(argument.get_identifiers()) - PLACEHOLDERS)
    if unknown:
        known = ", ".join(f"${name}" for name in sorted(PLACEHOLDERS))
        raise AgentError(f"--agent uses unknown placeholder ${unknown[0]}; known: {known}")


def _resolve_program(program: str, workspace: Path) -> str:
    path = Path(program)
    candidate = path if path.is_absolute() or path.parent == Path() else workspace / path
    found = shutil.which(str(candidate))
    if found is None:
        raise AgentError(f"agent program '{program}' was not found")
    return found
