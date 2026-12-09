"""Command-line entry point: ``skeptic``."""

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

import pandas as pd

from skeptic import __version__
from skeptic._text import counted
from skeptic.agents.command import CommandAgent
from skeptic.config import CONFIG_FILENAME, Config, load_config, skeptic_home
from skeptic.demo import DEFAULT_DIR, run_demo
from skeptic.detectors.fixes import FIXES
from skeptic.detectors.leakage import strongest_columns
from skeptic.errors import SkepticError
from skeptic.gate import DEFAULT_SEED, SCORED, EvalOutcome, noise_floor, run_dev_eval
from skeptic.instructions import DEFAULT_TARGET, TARGET_FILES, install_block
from skeptic.loop import DEFAULT_PROMPT, Iteration, LoopPlan, run_loop
from skeptic.preseal import preseal_warnings, split_warnings
from skeptic.report import SEVERITY_ORDER, gain_line, write_reports
from skeptic.runner.base import Runner
from skeptic.runner.docker import DockerRunner, ImageSpec
from skeptic.runner.local import LocalRunner
from skeptic.static_check import static_check
from skeptic.update import notify, write_user_setting
from skeptic.vault import (
    DATA_DIR,
    SKEPTIC_DIR,
    SealOfSameData,
    plan_split,
    read_manifest,
    seal,
    seals_of_same_data,
)
from skeptic.verdict import VERIFIED
from skeptic.verify import verify

RUNNERS = ("local", "docker")
SUCCESS_EXIT_CODE = 0
USER_ERROR_EXIT_CODE = 1
# The check ran, but the claim could not be verified; scripts and CI can tell it apart.
NOT_VERIFIED_EXIT_CODE = 2
ON, OFF = "on", "off"
OUTPUT_TAIL_CHARS = 4000
DEFAULT_ITERATIONS = 3
DEFAULT_AGENT_TIMEOUT_S = 1800.0
SEAL_ANYWAY = "Seal anyway? [y/N] "
YES = ("y", "yes")


class _Parser(argparse.ArgumentParser):
    """Exits 1 on a usage error, as on any user error: 2 says a claim was not verified."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(USER_ERROR_EXIT_CODE, f"{self.prog}: error: {message}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="skeptic",
        description="Verify the gains your ML agent claims.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    commands = parser.add_subparsers(dest="command")
    init = _add_command(
        commands, "init", "split the dataset once and lock the holdout away from the agent"
    )
    _add_config_option(init)
    init.add_argument(
        "--dry-run",
        action="store_true",
        help="show the split and the warnings without sealing or writing anything",
    )
    init.set_defaults(handler=_init)

    evaluate = _add_command(
        commands, "eval", "run the training command and score it on the hidden dev labels"
    )
    _add_config_option(evaluate)
    evaluate.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"seed passed to the command as {{seed}} (default: {DEFAULT_SEED})",
    )
    evaluate.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="runs under seeds SEED, SEED+1, ...; still one eval, scored by the first run, "
        "with the spread of the runs shown as the noise floor (default: 1)",
    )
    _add_runner_option(evaluate)
    evaluate.set_defaults(handler=_eval)

    check = _add_command(
        commands, "verify", "open the holdout once and say whether the claimed gain holds"
    )
    _add_config_option(check)
    _add_runner_option(check)
    check.set_defaults(handler=_verify)

    static = _add_command(
        commands,
        "check",
        "read the code the config's command names for shortcuts; no key, data or run "
        "needed, for pre-commit and CI",
    )
    _add_config_option(static)
    # Reads only the config and the code: no Skeptic home, so no update check either.
    static.set_defaults(handler=_check, uses_home=False)

    instructions = _add_command(
        commands,
        "instructions",
        "write the workspace rules for coding agents into AGENTS.md/CLAUDE.md",
    )
    _add_config_option(instructions)
    instructions.add_argument(
        "--target",
        choices=tuple(TARGET_FILES),
        default=DEFAULT_TARGET,
        help=f"agents: AGENTS.md, claude: CLAUDE.md, both (default: {DEFAULT_TARGET})",
    )
    instructions.set_defaults(handler=_instructions)

    loop = _add_command(
        commands, "loop", "let a coding agent change the code, then eval each change"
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

    settings = _add_command(commands, "config", "change your Skeptic settings")
    setting = settings.add_subparsers(dest="setting", required=True)
    update_check = _add_command(
        setting, "update-check", "turn the daily check for a newer version on PyPI on or off"
    )
    update_check.add_argument("state", choices=(ON, OFF))
    update_check.set_defaults(handler=_set_update_check)

    demo = _add_command(
        commands, "demo", "seal and verify a leaky and an honest churn model in a new folder"
    )
    demo.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_DIR,
        help=f"empty or new folder for the demo (default: ./{DEFAULT_DIR})",
    )
    # The demo keeps its keys in its own folder and leaves the user's Skeptic home alone.
    demo.set_defaults(handler=_demo, uses_home=False)
    return parser


def _add_command(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]", name: str, summary: str
) -> argparse.ArgumentParser:
    """A subcommand whose summary is both its line in the list and its own --help text."""
    description = f"{summary[0].upper()}{summary[1:]}."
    return commands.add_parser(name, help=summary, description=description)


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
    try:
        return _main(argv)
    except KeyboardInterrupt:
        # Ctrl-C is the person's choice, not a crash: one line, no traceback, no update check.
        print("skeptic: interrupted", file=sys.stderr)
        return USER_ERROR_EXIT_CODE


def _main(argv: Sequence[str] | None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    exit_code = _run(parser, args)
    # A dry run and skeptic check write nothing and the demo has a home of its own, so none
    # of them leaves the update check's record in the user's Skeptic home.
    if not getattr(args, "dry_run", False) and getattr(args, "uses_home", True):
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
    earlier = _earlier_seals_warning(seals_of_same_data(home, plan.fingerprint))
    for warning in preseal_warnings(plan.frame, config.target, config.split) + earlier:
        print(f"skeptic: warning: {warning}", file=sys.stderr)
    split = _split_line(plan.rows)
    if args.dry_run:
        print(f"Dry run for {config.workspace}: {split}; nothing was written.")
        return SUCCESS_EXIT_CODE
    # A person at the terminal decides what a [split] setting can fix; an agent or CI only
    # sees the warnings. No setting keeps repeated rows apart, so they are not asked about.
    asks = split_warnings(plan.frame, config.target, config.split) + earlier
    if asks and _is_terminal() and not _answered_yes(SEAL_ANYWAY):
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


def _earlier_seals_warning(seals: list[SealOfSameData]) -> list[str]:
    """A copy of sealed data gets a new split, and its holdout shares rows with the old one."""
    if not seals:
        return []
    sealed = f"this data was sealed before in {counted(len(seals), 'project')} in this Skeptic home"
    opened = sum(1 for seal in seals if seal.holdout_opened)
    if not opened:
        return [
            f"{sealed}; once one of these holdouts is opened, skeptic verify of the others "
            "stops at a blocking finding"
        ]
    if len(seals) == 1:
        looked = "its holdout was opened"
    else:
        looked = f"{opened} of their holdouts {'was' if opened == 1 else 'were'} opened"
    return [
        f"{sealed}, and {looked}; a new split puts some of those holdout rows in this "
        "holdout, so skeptic verify here stops at a blocking finding"
    ]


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
        return input(question).strip().lower() in YES
    except (EOFError, KeyboardInterrupt):
        print()  # the cursor is still on the question's line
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
    if args.repeat < 1:
        print(f"skeptic: error: --repeat must be 1 or more (got {args.repeat})", file=sys.stderr)
        return USER_ERROR_EXIT_CODE
    config = load_config(args.config)
    runner = _make_runner(args.runner, config)
    outcome = run_dev_eval(config, skeptic_home(), runner, args.seed, args.repeat)
    _warn_forbidden_access(outcome)
    if outcome.status == SCORED:
        isolation = "isolated" if runner.isolated else "not isolated"
        print(
            f"dev {outcome.metric} {outcome.score:.4f} "
            f"(eval #{outcome.number}, runner: {runner.name}, {isolation})"
        )
        _print_noise_floor(outcome, args.seed)
        return SUCCESS_EXIT_CODE
    print(f"skeptic: error: {_failure_reason(outcome, config.run.timeout_s)}", file=sys.stderr)
    _print_candidate_output(outcome)
    return USER_ERROR_EXIT_CODE


def _print_noise_floor(outcome: EvalOutcome, seed: int) -> None:
    floor = noise_floor(outcome.repeat_scores)
    if floor is None:
        return
    runs = len(outcome.repeat_scores)
    print(f"noise floor ±{floor:.4f} (sd of {runs} runs, seeds {seed} to {seed + runs - 1})")
    if outcome.previous_best is None:
        return
    change = outcome.score - outcome.previous_best
    within = ", within noise" if abs(change) <= floor else ""
    print(f"previous best dev {outcome.metric} {outcome.previous_best:.4f}: {change:+.4f}{within}")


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
    written = write_reports(verdict, config.workspace)
    print(f"{verdict.label}: {verdict.reason}")
    print(gain_line(verdict))
    print(f"report: {', '.join(str(path) for path in written)}")
    return SUCCESS_EXIT_CODE if verdict.status == VERIFIED else NOT_VERIFIED_EXIT_CODE


def _check(args: argparse.Namespace) -> int:
    result = static_check(load_config(args.config))
    print(f"skeptic check: read {', '.join(result.files) or 'no file'}; no code was run")
    findings = sorted(result.findings, key=lambda finding: SEVERITY_ORDER[finding.severity])
    for finding in findings:
        where = f" at {finding.location}" if finding.location else ""
        print(f"{finding.severity} {finding.code}{where}")
        print(f"  {finding.evidence}")
        if finding.code in FIXES:
            print(f"  what to do: {FIXES[finding.code]}")
    counts = {
        severity: sum(1 for finding in findings if finding.severity == severity)
        for severity in SEVERITY_ORDER
    }
    print(
        f"{counts['blocking']} blocking, {counted(counts['warning'], 'warning')}, "
        f"{counted(counts['info'], 'note')}. A clean check is not a verified gain; "
        "skeptic verify measures that."
    )
    return NOT_VERIFIED_EXIT_CODE if result.blocking else SUCCESS_EXIT_CODE


def _set_update_check(args: argparse.Namespace) -> int:
    path = write_user_setting(skeptic_home(), args.state == ON)
    print(f"update check {args.state} (saved in {path})")
    return SUCCESS_EXIT_CODE


def _demo(args: argparse.Namespace) -> int:
    return run_demo(args.dir, sys.stdout)


def _make_runner(name: str, config: Config) -> Runner:
    if name == "docker":
        base = config.run.image or ImageSpec.default().base
        return DockerRunner(ImageSpec(base, config.run.requirements))
    return LocalRunner()


def _failure_reason(outcome: EvalOutcome, timeout_s: float) -> str:
    if outcome.status == "timeout":
        reason = f"run stopped after the {timeout_s:g} s limit (run.timeout)"
    elif outcome.status == "failed":
        reason = f"run failed with exit code {outcome.run.exit_code}"
    else:
        reason = str(outcome.problem)
    if outcome.failed_seed is not None:
        reason += f" (the --repeat run under seed {outcome.failed_seed})"
    return f"{reason}; nothing was scored"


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
