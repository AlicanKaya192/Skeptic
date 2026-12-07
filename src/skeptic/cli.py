"""Command-line entry point: ``skeptic``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from skeptic import __version__
from skeptic._text import counted
from skeptic.config import CONFIG_FILENAME, Config, load_config, skeptic_home
from skeptic.errors import SkepticError
from skeptic.gate import DEFAULT_SEED, SCORED, EvalOutcome, run_dev_eval
from skeptic.report import HTML, MARKDOWN, render
from skeptic.runner.base import Runner
from skeptic.runner.docker import DockerRunner, ImageSpec
from skeptic.runner.local import LocalRunner
from skeptic.update import notify, write_user_setting
from skeptic.vault import DATA_DIR, SKEPTIC_DIR, seal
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    exit_code = _run(parser, args)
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
    config = load_config(args.config)
    rows = seal(config, skeptic_home()).rows
    print(
        f"Sealed {config.workspace}: train {rows['train']}, "
        f"dev {rows['dev']} (labels hidden), holdout {rows['holdout']} (locked)."
    )
    print(f"Data for the agent: {config.workspace / SKEPTIC_DIR / DATA_DIR}")
    return SUCCESS_EXIT_CODE


def _eval(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    runner = _make_runner(args.runner, config)
    outcome = run_dev_eval(config, skeptic_home(), runner, args.seed)
    if outcome.forbidden_access:
        print(
            "skeptic: warning: the run opened files it must not read (recorded in the ledger): "
            + ", ".join(outcome.forbidden_access),
            file=sys.stderr,
        )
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


def _print_candidate_output(outcome: EvalOutcome) -> None:
    for name, text in (("stdout", outcome.run.stdout), ("stderr", outcome.run.stderr)):
        if text.strip():
            print(f"--- end of the run's {name} ---", file=sys.stderr)
            print(text[-OUTPUT_TAIL_CHARS:].rstrip(), file=sys.stderr)
