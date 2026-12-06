"""Command-line entry point: ``skeptic``."""

import argparse
from collections.abc import Sequence
from importlib.metadata import version

DISTRIBUTION_NAME = "skeptic-ml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skeptic",
        description="Verify the gains your ML agent claims.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {version(DISTRIBUTION_NAME)}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0
