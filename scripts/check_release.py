"""Check that a release tag matches the project before anything is published.

Usage: python scripts/check_release.py vX.Y.Z [--root DIR]

Exits 0 when the tag names a final release version, pyproject.toml holds the same version
and docs/releases/X.Y.Z.md exists, has a release date and holds no placeholder. Exits 1
with the reason otherwise. release.yml runs it first, so a bad tag stops the pipeline
before a package is built.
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
# The notes become the GitHub release text, so a left-over placeholder would be published.
# Links and prompts such as [y/N] are fine; only these open a placeholder.
PLACEHOLDER = re.compile(r"\[(?:KANIT GEREK|TODO|TBD|\.\.\.\]|…\])", re.IGNORECASE)
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
RELEASE_DATE = re.compile(
    rf"^Release date: (?:\d{{1,2}} (?:{MONTHS}) \d{{4}}|\d{{4}}-\d{{2}}-\d{{2}})\b",
    re.MULTILINE,
)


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
    check_notes(notes.as_posix(), (root / notes).read_text(encoding="utf-8"))
    return version


def check_notes(name: str, text: str) -> None:
    """Raise ReleaseCheckError if the notes still hold a placeholder or have no release date."""
    placeholder = PLACEHOLDER.search(text)
    if placeholder:
        line = text.count("\n", 0, placeholder.start()) + 1
        raise ReleaseCheckError(
            f"{name} line {line} still holds a placeholder: {placeholder.group()!r}"
        )
    if not RELEASE_DATE.search(text):
        raise ReleaseCheckError(
            f"{name} has no 'Release date:' line with a date such as 7 December 2026"
        )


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
