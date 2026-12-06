"""Command-line entry point: ``skeptic``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from skeptic import __version__
from skeptic.config import CONFIG_FILENAME, load_config, skeptic_home
from skeptic.errors import SkepticError
from skeptic.vault import DATA_DIR, SKEPTIC_DIR, seal

USER_ERROR_EXIT_CODE = 1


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
    init.add_argument(
        "--config",
        type=Path,
        default=Path(CONFIG_FILENAME),
        help=f"path to the project config (default: ./{CONFIG_FILENAME})",
    )
    init.set_defaults(handler=_init)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        args.handler(args)
    except (SkepticError, OSError) as error:
        print(f"skeptic: error: {error}", file=sys.stderr)
        return USER_ERROR_EXIT_CODE
    return 0


def _init(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    rows = seal(config, skeptic_home()).rows
    print(
        f"Sealed {config.workspace}: train {rows['train']}, "
        f"dev {rows['dev']} (labels hidden), holdout {rows['holdout']} (locked)."
    )
    print(f"Data for the agent: {config.workspace / SKEPTIC_DIR / DATA_DIR}")
