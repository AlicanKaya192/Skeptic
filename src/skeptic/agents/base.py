"""What every agent adapter shares: one step of work and its result."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from skeptic.errors import SkepticError


class AgentError(SkepticError):
    pass


@dataclass(frozen=True)
class AgentResult:
    # None when the agent was stopped at the time limit.
    exit_code: int | None
    stdout_tail: str
    stderr_tail: str
    timed_out: bool
    seconds: float

    @property
    def succeeded(self) -> bool:
        return not self.timed_out and self.exit_code == 0


class AgentAdapter(Protocol):
    def step(self, prompt: str, workspace: Path, timeout_s: float) -> AgentResult: ...
