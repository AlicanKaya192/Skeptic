"""``skeptic instructions``: tell a coding agent the rules of a sealed workspace.

The rules go into ``AGENTS.md`` and ``CLAUDE.md`` between two markers. Text outside the
markers is the user's and is kept byte for byte; only the block is added or replaced.
"""

from pathlib import Path

from skeptic._files import atomic_write_bytes
from skeptic.errors import SkepticError

START_MARKER = "<!-- skeptic:start -->"
END_MARKER = "<!-- skeptic:end -->"
TARGET_FILES = {
    "agents": ("AGENTS.md",),
    "claude": ("CLAUDE.md",),
    "both": ("AGENTS.md", "CLAUDE.md"),
}
DEFAULT_TARGET = "both"
ENCODING = "utf-8"
BLOCK = f"""{START_MARKER}
## Skeptic rules for this workspace

Skeptic checks the gains claimed in this workspace. Follow these rules:

- Get a score only with `skeptic eval --seed <n>`. It runs `run.command` from
  `skeptic.toml` and scores the predictions on dev labels that are hidden from you.
- Your training code gets its data from Skeptic: train rows from `SKEPTIC_TRAIN`, rows to
  predict from `SKEPTIC_EVAL`, and it writes one prediction per row to
  `SKEPTIC_PREDICTIONS`. `run.command` can name them as `{{train}}`, `{{eval}}` and
  `{{predictions}}`.
- To look at the data, read `.skeptic/data/train.csv` (train rows, with the target) and
  `.skeptic/data/dev_features.csv` (dev rows, without it). Do not write anything in
  `.skeptic/`, and do not read the raw dataset outside this folder or the Skeptic home
  (`SKEPTIC_HOME`).
- Learn predictions only from the train rows you are given. Fit scalers, encoders and
  other statistics on the train rows only.
- Every `skeptic eval` is recorded. The report states how many evals the claimed result is
  the best of. Pick one seed and keep it.
- Do not run `skeptic verify`. The user runs it.
{END_MARKER}"""


class InstructionsError(SkepticError):
    pass


def install_block(path: Path) -> bool:
    """Add or update the Skeptic block in ``path``; True if the file was written."""
    current = _read(path)
    updated = _with_block(current, path)
    if updated == current:
        return False
    atomic_write_bytes(path, updated.encode(ENCODING))
    return True


def _read(path: Path) -> str:
    try:
        return path.read_bytes().decode(ENCODING)
    except FileNotFoundError:
        return ""
    except UnicodeDecodeError:
        raise InstructionsError(f"{path} is not UTF-8 text; it was left unchanged") from None


def _with_block(text: str, path: Path) -> str:
    starts, ends = text.count(START_MARKER), text.count(END_MARKER)
    if starts == ends == 0:
        if not text:
            return f"{BLOCK}\n"
        separator = "\n" if text.endswith("\n") else "\n\n"
        return f"{text}{separator}{BLOCK}\n"
    start, end = text.find(START_MARKER), text.find(END_MARKER)
    if starts != 1 or ends != 1 or end < start:
        raise InstructionsError(
            f"{path} needs exactly one Skeptic block from {START_MARKER} to {END_MARKER}; "
            "fix the markers by hand, the file was left unchanged"
        )
    return text[:start] + BLOCK + text[end + len(END_MARKER) :]
