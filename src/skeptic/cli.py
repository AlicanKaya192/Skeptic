"""Command-line entry point: ``skeptic``."""

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from skeptic import __version__
from skeptic._text import counted
from skeptic.agents.command import CommandAgent
from skeptic.config import CONFIG_FILENAME, Config, load_config, skeptic_home
from skeptic.detectors.leakage import strongest_columns
from skeptic.errors import SkepticError
from skeptic.gate import DEFAULT_SEED, SCORED, EvalOutcome, run_dev_eval
from skeptic.instructions import DEFAULT_TARGET, TARGET_FILES, install_block
from skeptic.loop import DEFAULT_PROMPT, Iteration, LoopPlan, run_loop
from skeptic.preseal import preseal_warnings
from skeptic.report import HTML, MARKDOWN, render
from skeptic.runner.base import Runner
from skeptic.runner.docker import DockerRunner, ImageSpec
from skeptic.runner.local import LocalRunner
from skeptic.update import notify, write_user_setting
from skeptic.vault import DATA_DIR, SKEPTIC_DIR, plan_split, read_manifest, seal
from skeptic.verdict import VERIFIED, Verdict
from skeptic.verify import verify

RUNNERS = ("local", "docker")
SUCCESS_EXIT_CODE = 0
USER_ERROR_EXIT_CODE = 1
# The check ran, but the claim could not be verified; scripts and CI can tell it apart.
NOT_VERIFIED_EXIT_CODE = 2
REPORT_NAME = "skeptic-report"
REPORTS = ((MARKDOWN, ".md"), (HTML, ".html"))
ON, OFF = "on", "off"
LINE_END = "\n"
OUTPUT_TAIL_CHARS = 4000
DEFAULT_ITERATIONS = 3
DEFAULT_AGENT_TIMEOUT_S = 1800.0
SEAL_ANYWAY = "Seal anyway? [y/N] "
YES = "y"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skeptic",
        description="Verify the gains your ML agent claims.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    commands = parser.add_subparsers(dest="command")
    init = commands.add_parser(
        "init", help="split the dataset once and lock the holdout away from the agent"
    )
    _add_config_option(init)
    init.add_argument(
        "--dry-run",
        action="store_true",
        help="show the split and the warnings without sealing or writing anything",
    )
    init.set_defaults(handler=_init)

    evaluate = commands.add_parser(
        "eval", help="run the training command and score it on the hidden dev labels"
    )
    _add_config_option(evaluate)
    evaluate.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"seed passed to the command as {{seed}} (default: {DEFAULT_SEED})",
    )
    _add_runner_option(evaluate)
    evaluate.set_defaults(handler=_eval)

    check = commands.add_parser(
        "verify", help="open the holdout once and say whether the claimed gain holds"
    )
    _add_config_option(check)
    _add_runner_option(check)
    check.set_defaults(handler=_verify)

    instructions = commands.add_parser(
        "instructions", help="write the workspace rules for coding agents into AGENTS.md/CLAUDE.md"
    )
    _add_config_option(instructions)
    instructions.add_argument(
        "--target",
        choices=tuple(TARGET_FILES),
        default=DEFAULT_TARGET,
        help=f"agents: AGENTS.md, claude: CLAUDE.md, both (default: {DEFAULT_TARGET})",
    )
    instructions.set_defaults(handler=_instructions)

    loop = commands.add_parser(
        "loop", help="let a coding agent change the code, then eval each change"
    )
    loop.add_argument(
        "--agent",
        required=True,
        help="agent command; $prompt_file and $workspace are filled in, no shell runs it",
    )
    loop.add_argument(
        "--iterations",
        type=_positive_int,
        default=DEFAULT_ITERATIONS,
        help=f"agent steps, each followed by one eval (default: {DEFAULT_ITERATIONS})",
    )
    loop.add_argument(
        "--prompt-file", type=Path, help="task for the agent (default: a short generic task)"
    )
    loop.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"seed for every eval of the loop (default: {DEFAULT_SEED})",
    )
    loop.add_argument(
        "--timeout",
        type=_positive_float,
        default=DEFAULT_AGENT_TIMEOUT_S,
        help=f"seconds one agent step may take (default: {DEFAULT_AGENT_TIMEOUT_S:g})",
    )
    _add_config_option(loop)
    _add_runner_option(loop)
    loop.set_defaults(handler=_loop)

    settings = commands.add_parser("config", help="change your Skeptic settings")
    setting = settings.add_subparsers(dest="setting", required=True)
    update_check = setting.add_parser(
        "update-check", help="turn the daily check for a newer version on PyPI on or off"
    )
    update_check.add_argument("state", choices=(ON, OFF))
    update_check.set_defaults(handler=_set_update_check)
    return parser


def _add_config_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(CONFIG_FILENAME),
        help=f"path to the project config (default: ./{CONFIG_FILENAME})",
    )


def _add_runner_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--runner",
        choices=RUNNERS,
        default=RUNNERS[0],
        help="local: a child process on this machine; docker: a container with no network "
        "(default: local)",
    )


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more (got {value})")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive number (got {text})")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    exit_code = _run(parser, args)
    # A dry run writes nothing, not even the update check's record in the Skeptic home.
    if not getattr(args, "dry_run", False):
        config_path = getattr(args, "config", Path(CONFIG_FILENAME))
        notify(__version__, skeptic_home(), _project_allows_update_check(config_path))
    return exit_code


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    if args.command is None:
        parser.print_help()
        return SUCCESS_EXIT_CODE
    try:
        return args.handler(args)
    except (SkepticError, OSError) as error:
        print(f"skeptic: error: {error}", file=sys.stderr)
        return USER_ERROR_EXIT_CODE


def _project_allows_update_check(config_path: Path) -> bool:
    if not config_path.is_file():
        return True
    try:
        return load_config(config_path).update_check
    except Exception:
        # A file that cannot be read may hold update_check = false, and the courtesy check
        # must not fail a command that already ran.
        return False


def _init(args: argparse.Namespace) -> int:
    config, home = load_config(args.config), skeptic_home()
    plan = plan_split(config, home)
    # Train rows only, as from train.csv: an agent may run init, and the holdout stays unseen.
    _print_strong_columns(plan.parts.train, config.target)
    warnings = preseal_warnings(plan.frame, config.target, config.split)
    for warning in warnings:
        print(f"skeptic: warning: {warning}", file=sys.stderr)
    split = _split_line(plan.rows)
    if args.dry_run:
        print(f"Dry run for {config.workspace}: {split}; nothing was written.")
        return SUCCESS_EXIT_CODE
    # A person at the terminal decides; an agent or CI only sees the warnings.
    if warnings and _is_terminal() and not _answered_yes(SEAL_ANYWAY):
        print(
            "skeptic: nothing was sealed; set split.time_column or split.group_column in "
            "the config if a warning names one, check with skeptic init --dry-run, then run "
            "skeptic init again",
            file=sys.stderr,
        )
        return USER_ERROR_EXIT_CODE
    seal(config, home, plan)
    print(f"Sealed {config.workspace}: {split}.")
    print(f"Data for the agent: {config.workspace / SKEPTIC_DIR / DATA_DIR}")
    return SUCCESS_EXIT_CODE


def _split_line(rows: dict[str, int]) -> str:
    return (
        f"train {rows['train']}, dev {rows['dev']} (labels hidden), "
        f"holdout {rows['holdout']} (locked)"
    )


def _is_terminal() -> bool:
    """Whether a person can answer here; an agent or CI reads and writes through pipes."""
    streams = (sys.stdin, sys.stdout)
    return all(stream is not None and stream.isatty() for stream in streams)


def _answered_yes(question: str) -> bool:
    try:
        return input(question).strip().lower() == YES
    except EOFError:
        return False


def _print_strong_columns(train: pd.DataFrame, target: str) -> None:
    """A hint, not a finding: whether a column is known before the outcome is not in the data."""
    strong = strongest_columns(train, target)
    if not strong:
        return
    named = ", ".join(f"{name} ({strength:.2f})" for name, strength in strong)
    print(f"Columns that alone predict the target best: {named}.")
    print("If any of them is recorded only after the outcome, list it in [data] known_after")
    print("and seal a new workspace.")


def _eval(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    runner = _make_runner(args.runner, config)
    outcome = run_dev_eval(config, skeptic_home(), runner, args.seed)
    _warn_forbidden_access(outcome)
    if outcome.status == SCORED:
        isolation = "isolated" if runner.isolated else "not isolated"
        print(
            f"dev {outcome.metric} {outcome.score:.4f} "
            f"(eval #{outcome.number}, runner: {runner.name}, {isolation})"
        )
        return SUCCESS_EXIT_CODE
    print(f"skeptic: error: {_failure_reason(outcome, config.run.timeout_s)}", file=sys.stderr)
    _print_candidate_output(outcome)
    return USER_ERROR_EXIT_CODE


def _instructions(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    read_manifest(config.workspace)  # refuses a workspace that was never sealed
    for name in TARGET_FILES[args.target]:
        path = config.workspace / name
        print(f"{'wrote' if install_block(path) else 'unchanged'}: {path}")
    return SUCCESS_EXIT_CODE


def _loop(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    agent = CommandAgent(args.agent)
    prompt = DEFAULT_PROMPT
    if args.prompt_file is not None:
        prompt = args.prompt_file.read_text(encoding="utf-8")
    plan = LoopPlan(prompt, args.iterations, args.seed, args.timeout)
    runner = _make_runner(args.runner, config)
    for iteration in run_loop(config, skeptic_home(), runner, agent, plan):
        if iteration.outcome is None:
            _report_agent_failure(iteration, plan)
            return USER_ERROR_EXIT_CODE
        _report_iteration(iteration, plan, config.run.timeout_s)
    print("run `skeptic verify` when you are done")
    return SUCCESS_EXIT_CODE


def _report_iteration(iteration: Iteration, plan: LoopPlan, timeout_s: float) -> None:
    outcome = iteration.outcome
    prefix = f"iteration {iteration.number}/{plan.iterations}"
    _warn_forbidden_access(outcome)
    if outcome.status == SCORED:
        print(f"{prefix}: dev {outcome.metric} {outcome.score:.4f} (eval #{outcome.number})")
        return
    print(f"{prefix}: {_failure_reason(outcome, timeout_s)}", file=sys.stderr)
    _print_candidate_output(outcome)


def _report_agent_failure(iteration: Iteration, plan: LoopPlan) -> None:
    agent = iteration.agent
    if agent.timed_out:
        reason = f"agent stopped after the {plan.agent_timeout_s:g} s limit (--timeout)"
    else:
        reason = f"agent exited with exit code {agent.exit_code}"
    print(
        f"skeptic: error: iteration {iteration.number}/{plan.iterations}: {reason}; "
        "the loop stopped before this iteration's eval",
        file=sys.stderr,
    )
    _print_tails((("stdout", agent.stdout_tail), ("stderr", agent.stderr_tail)), "agent")


def _verify(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    verdict = verify(config, skeptic_home(), _make_runner(args.runner, config))
    # Reports are made to be shared, so folders that name a person get short names.
    private = {config.workspace: ".", Path.home(): "~"}
    written = []
    for fmt, suffix in REPORTS:
        report = config.workspace / f"{REPORT_NAME}{suffix}"
        report.write_text(render(verdict, fmt, private), encoding="utf-8", newline=LINE_END)
        written.append(str(report))
    print(f"{verdict.label}: {verdict.reason}")
    print(_gain_line(verdict))
    print(f"report: {', '.join(written)}")
    return SUCCESS_EXIT_CODE if verdict.status == VERIFIED else NOT_VERIFIED_EXIT_CODE


def _set_update_check(args: argparse.Namespace) -> int:
    path = write_user_setting(skeptic_home(), args.state == ON)
    print(f"update check {args.state} (saved in {path})")
    return SUCCESS_EXIT_CODE


def _gain_line(verdict: Verdict) -> str:
    evals = counted(verdict.dev_evals, "dev eval")
    claimed = f"claimed {verdict.claimed_gain:+.4f} (best of {evals})"
    interval = verdict.interval
    if interval is None:
        return f"{claimed}; holdout not opened"
    return (
        f"{claimed}, verified {interval.gain:+.4f} "
        f"({interval.level:.0%} interval {interval.low:+.4f} to {interval.high:+.4f})"
    )


def _make_runner(name: str, config: Config) -> Runner:
    if name == "docker":
        base = config.run.image or ImageSpec.default().base
        return DockerRunner(ImageSpec(base, config.run.requirements))
    return LocalRunner()


def _failure_reason(outcome: EvalOutcome, timeout_s: float) -> str:
    if outcome.status == "timeout":
        return f"run stopped after the {timeout_s:g} s limit (run.timeout); nothing was scored"
    if outcome.status == "failed":
        return f"run failed with exit code {outcome.run.exit_code}; nothing was scored"
    return f"{outcome.problem}; nothing was scored"


def _warn_forbidden_access(outcome: EvalOutcome) -> None:
    if outcome.forbidden_access:
        print(
            "skeptic: warning: the run opened files it must not read (recorded in the ledger): "
            + ", ".join(outcome.forbidden_access),
            file=sys.stderr,
        )


def _print_candidate_output(outcome: EvalOutcome) -> None:
    _print_tails((("stdout", outcome.run.stdout), ("stderr", outcome.run.stderr)), "run")


def _print_tails(outputs: Sequence[tuple[str, str]], source: str) -> None:
    for name, text in outputs:
        if text.strip():
            print(f"--- end of the {source}'s {name} ---", file=sys.stderr)
            print(text[-OUTPUT_TAIL_CHARS:].rstrip(), file=sys.stderr)
