"""Check that a release tag matches the project before anything is published.

Usage: python scripts/check_release.py vX.Y.Z [--root DIR]

Exits 0 when the tag names a final release version, pyproject.toml holds the same version
and docs/releases/X.Y.Z.md exists. Exits 1 with the reason otherwise. release.yml runs it
first, so a bad tag stops the pipeline before a package is built.
"""

import argparse
import re
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

FAILURE_EXIT_CODE = 1
TAG_PREFIX = "v"
# Only X.Y.Z is published: dev and pre-release versions have no notes file and no GitHub release.
FINAL_VERSION = re.compile(r"\d+\.\d+\.\d+")


class ReleaseCheckError(Exception):
    """The tag cannot be released from this project."""


def tag_version(tag: str) -> str:
    version = tag.removeprefix(TAG_PREFIX)
    if not FINAL_VERSION.fullmatch(version):
        raise ReleaseCheckError(
            f"tag {tag!r} is not a final release version; expected {TAG_PREFIX}X.Y.Z "
            "(development and pre-release versions are not published)"
        )
    return version


def project_version(root: Path) -> str:
    path = root / "pyproject.toml"
    try:
        with path.open("rb") as file:
            return tomllib.load(file)["project"]["version"]
    except OSError as error:
        raise ReleaseCheckError(f"cannot read {path}: {error}") from error
    except tomllib.TOMLDecodeError as error:
        raise ReleaseCheckError(f"{path} is not valid TOML: {error}") from error
    except KeyError as error:
        raise ReleaseCheckError(f"{path} has no project.version") from error


def check_release(tag: str, root: Path) -> str:
    """Return the version to release, or raise ReleaseCheckError saying why not."""
    version = tag_version(tag)
    declared = project_version(root)
    if declared != version:
        raise ReleaseCheckError(
            f"tag {tag!r} names version {version}, but pyproject.toml says {declared}"
        )
    notes = Path("docs") / "releases" / f"{version}.md"
    if not (root / notes).is_file():
        raise ReleaseCheckError(f"release notes are missing: {notes.as_posix()}")
    return version


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a release tag against the project.")
    parser.add_argument("tag", help="the pushed tag, for example v0.1.0")
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="project folder (default: current folder)"
    )
    args = parser.parse_args(argv)
    try:
        version = check_release(args.tag, args.root)
    except ReleaseCheckError as error:
        print(f"check_release: error: {error}", file=sys.stderr)
        return FAILURE_EXIT_CODE
    print(f"check_release: ok: {args.tag} is version {version} with release notes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
