"""``skeptic loop``: let a coding agent change the candidate, then score each change.

Each iteration gives the agent a prompt with the latest dev result, runs it once and then
runs ``skeptic eval`` through the gate, so every score is recorded in the ledger like any
other eval. The loop never opens the holdout; ``skeptic verify`` stays the user's step.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from skeptic._text import counted
from skeptic.agents.base import AgentAdapter, AgentResult
from skeptic.config import Config
from skeptic.gate import EVAL_EVENT, SCORED, EvalOutcome, run_dev_eval
from skeptic.runner.base import Runner
from skeptic.vault import project_ledger

DEFAULT_PROMPT = (
    "Improve the model in this workspace. Follow the Skeptic rules in AGENTS.md or "
    "CLAUDE.md. Change the code only; Skeptic scores your change after you finish."
)


@dataclass(frozen=True)
class LoopPlan:
    prompt: str
    iterations: int
    seed: int
    agent_timeout_s: float


@dataclass(frozen=True)
class Iteration:
    number: int
    agent: AgentResult
    # None when the agent failed or timed out; the loop stops there without an eval.
    outcome: EvalOutcome | None


def run_loop(
    config: Config, home: Path, runner: Runner, agent: AgentAdapter, plan: LoopPlan
) -> Iterator[Iteration]:
    """Yield one Iteration per agent step; stop after the first step the agent fails."""
    # Refuses an unsealed workspace before the agent runs.
    ledger = project_ledger(config.workspace, home)
    for number in range(1, plan.iterations + 1):
        prompt = build_prompt(plan.prompt, ledger.verified_entries())
        result = agent.step(prompt, config.workspace, plan.agent_timeout_s)
        if not result.succeeded:
            yield Iteration(number, result, None)
            return
        yield Iteration(number, result, run_dev_eval(config, home, runner, plan.seed))


def build_prompt(task: str, entries: list[dict[str, object]]) -> str:
    """The user's task followed by what the ledger says about the dev evals so far."""
    evals = [entry["data"] for entry in entries if entry.get("event") == EVAL_EVENT]
    scored = [data for data in evals if data.get("status") == SCORED]
    if scored:
        last = scored[-1]
        lines = [
            f"Last result: dev {last['metric']} {last['score']:.4f}. Skeptic has recorded "
            f"{counted(len(scored), 'scored dev eval')} in this workspace."
        ]
    else:
        lines = ["No dev eval has been scored yet."]
    if evals and evals[-1].get("status") != SCORED:
        lines.append(f"The most recent eval scored nothing (status: {evals[-1]['status']}).")
    return "\n\n".join([task.strip(), *lines]) + "\n"
