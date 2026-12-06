"""Recording which files a Python candidate opens, however it builds the path.

Before each local run a ``sitecustomize.py`` is written to a fresh folder that goes first
on PYTHONPATH. Python imports it at start-up, before any candidate code, and it installs
an audit hook (PEP 578) that appends every opened file and every started process to a
log. Hooks cannot be removed once installed, and child Python processes inherit the
environment, so they are recorded too. A run that never loads the hook, such as a
program that is not Python or ``python -S``, is reported as not monitored.
"""

from dataclasses import dataclass
from pathlib import Path

LOG_ENV = "SKEPTIC_ACCESS_LOG"
HOOK_MODULE = "sitecustomize.py"
LOG_FILE = "access.log"
STARTED = "start"
OPENED = "open"
EXECUTED = "exec"
SEPARATOR = "\t"

HOOK_SOURCE = """\
import os
import sys

_folder = os.path.dirname(os.path.abspath(__file__))
_log_path = os.environ.get("SKEPTIC_ACCESS_LOG")
_SKIPPED = (".py", ".pyc", ".pyd", ".so", ".dll")

if _log_path:
    _log = open(_log_path, "a", encoding="utf-8")

    def _write(kind, value):
        _log.write(kind + "\\t" + value.replace("\\n", " ") + "\\n")
        _log.flush()

    def _record(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.fsdecode(args[0])
            if not path.endswith(_SKIPPED):
                _write("open", os.path.abspath(path))
        elif event == "subprocess.Popen" and len(args) > 1:
            _write("exec", repr(args[1]))

    _write("start", str(os.getpid()))
    sys.addaudithook(_record)

# Let a sitecustomize the user installed run as well.
sys.modules.pop("sitecustomize", None)
_path, sys.path[:] = list(sys.path), [entry for entry in sys.path if entry != _folder]
try:
    import sitecustomize  # noqa: F401
except ImportError:
    pass
finally:
    sys.path[:] = _path
"""


@dataclass(frozen=True)
class AccessLog:
    monitored: bool
    opened: tuple[str, ...]
    executed: tuple[str, ...]


def install_hook(folder: Path) -> Path:
    """Write the hook into ``folder`` and return the log path it will write to."""
    (folder / HOOK_MODULE).write_text(HOOK_SOURCE, encoding="utf-8")
    return folder / LOG_FILE


def read_log(path: Path) -> AccessLog:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return AccessLog(monitored=False, opened=(), executed=())
    entries = [line.split(SEPARATOR, 1) for line in lines if SEPARATOR in line]
    return AccessLog(
        monitored=any(kind == STARTED for kind, _ in entries),
        opened=tuple(dict.fromkeys(value for kind, value in entries if kind == OPENED)),
        executed=tuple(value for kind, value in entries if kind == EXECUTED),
    )


def forbidden_access(access: AccessLog | None, forbidden: list[Path]) -> list[str]:
    """Opened files that are, or lie inside, one of the forbidden paths."""
    if access is None:
        return []
    places = [place.resolve() for place in forbidden]
    found = []
    for opened in access.opened:
        path = Path(opened).resolve()
        if any(path == place or path.is_relative_to(place) for place in places):
            found.append(str(path))
    return found
