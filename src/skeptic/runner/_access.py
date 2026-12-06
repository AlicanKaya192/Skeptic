"""Recording which files a Python candidate opens, however it builds the path.

Before each local run a ``sitecustomize.py`` is written to a fresh folder that goes first
on PYTHONPATH. Python imports it at start-up, before any candidate code, and it installs
an audit hook (PEP 578) that appends every opened file and every started program to a
log. Hooks cannot be removed once installed, and child Python processes inherit the
environment, so they are recorded too.

A run is monitored only when every program it started can be trusted to record itself.
The hook checks each child where it is started: it must be the same Python interpreter
(by resolved path, not by name), without a flag that skips the hook (``-S``, ``-I``,
``-E``), and with an environment that still carries the hook. A shell or any other
program would read files that nothing records. ``_winapi.CreateProcess`` does not show
its command line: right after a checked ``subprocess.Popen`` it is the same child; called
on its own (multiprocessing) only its program can be checked, not its flags. Code that
calls the operating system directly (ctypes, or ``_winapi`` with a Python program and
hook-skipping flags) or rewrites the log is not covered: a local verdict stays "not
isolated", and Docker is the isolated way to verify.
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
# Statuses the hook gives a started child that still records itself.
TRUSTED = {"ok", "paired", "version query"}

HOOK_SOURCE = r"""import os
import shlex
import shutil
import sys

_folder = os.path.dirname(os.path.abspath(__file__))
_log_path = os.environ.get("SKEPTIC_ACCESS_LOG")
_SKIPPED = (".py", ".pyc", ".pyd", ".so", ".dll")
# Events that start a program: positions of the program, its arguments and environment.
_STARTS = {
    "subprocess.Popen": (0, 1, 3),
    "os.exec": (0, 1, 2),
    "os.spawn": (1, 2, 3),
    "os.posix_spawn": (0, 1, 2),
}
# Through a shell or the desktop: whatever runs there is not recorded.
_SHELLS = ("os.system", "os.startfile")
# Popen's lower-level twin on Windows, also called directly by multiprocessing. Its
# command line is not reported; only the program (when given) can be checked.
_CREATE = "_winapi.CreateProcess"
# Popens checked but not yet followed by their CreateProcess event.
_popens = [0]
# Python flags that skip site (and so this hook) or ignore PYTHONPATH.
_NO_HOOK_FLAGS = "SIE"
# Windows' own version query, which Python's platform module runs through the shell
# (always on 3.11, later only when WMI fails). It prints a version and reads no file.
_VERSION_QUERIES = ("ver", "command /c ver", "cmd /c ver")


def _real(path):
    return os.path.normcase(os.path.realpath(path))


_PYTHONS = {_real(p) for p in (sys.executable, getattr(sys, "_base_executable", None)) if p}


def _text(value):
    return os.fsdecode(value) if isinstance(value, (str, bytes, os.PathLike)) else None


def _arguments(value):
    if isinstance(value, (list, tuple)):
        return [_text(item) or "" for item in value]
    text = _text(value)
    if not text:
        return []
    return [part.strip('"') for part in shlex.split(text, posix=os.name != "nt")]


def _program(value, argv):
    program = _text(value) or (argv[0] if argv else "")
    if program and not os.path.dirname(program):
        program = shutil.which(program) or program
    return program


def _skips_hook(argv):
    tokens = iter(argv[1:])
    for token in tokens:
        if not token.startswith("-") or token == "-" or token.startswith("--"):
            return False
        letters = token[1:]
        if letters[0] in "XW":
            if len(letters) == 1:
                next(tokens, None)
            continue
        for letter in letters:
            if letter in "cm":
                return False
            if letter in _NO_HOOK_FLAGS:
                return True
    return False


def _carries_hook(env):
    if env is None:
        env = os.environ
    values = {(_text(key) or "").upper(): _text(value) for key, value in env.items()}
    paths = [path for path in (values.get("PYTHONPATH") or "").split(os.pathsep) if path]
    return values.get(
        "SKEPTIC_ACCESS_LOG"
    ) == _log_path and any(_real(path) == _real(_folder) for path in paths)


def _system_shell():
    # From Windows itself, not COMSPEC, which the candidate can point anywhere.
    import ctypes

    folder = ctypes.create_unicode_buffer(260)
    ctypes.windll.kernel32.GetSystemDirectoryW(folder, len(folder))
    return os.path.join(folder.value, "cmd.exe")


def _is_version_query(program, argv):
    if os.name != "nt" or not program or len(argv) != 3:
        return False
    if argv[1].lower() != "/c" or argv[2] not in _VERSION_QUERIES:
        return False
    return _real(program) == _real(_system_shell())


def _check_created(args):
    if _popens[0] > 0:
        _popens[0] -= 1
        return "", "paired"
    program = _text(args[0]) if args else None
    if program and _real(program) in _PYTHONS:
        return program, "ok"
    return program or "", "another program"


def _check(event, args):
    if event in _SHELLS:
        return "", "shell"
    if event == _CREATE:
        return _check_created(args)
    if event == "subprocess.Popen" and os.name == "nt":
        _popens[0] += 1
    program_at, argv_at, env_at = _STARTS[event]
    argv = _arguments(args[argv_at]) if len(args) > argv_at else []
    program = _program(args[program_at] if len(args) > program_at else None, argv)
    if _is_version_query(program, argv):
        return program, "version query"
    if not program or _real(program) not in _PYTHONS:
        return program, "another program"
    if _skips_hook(argv):
        return program, "python without site"
    if not _carries_hook(args[env_at] if len(args) > env_at else None):
        return program, "environment without the hook"
    return program, "ok"


if _log_path:
    _log = open(_log_path, "a", encoding="utf-8")

    def _write(*values):
        clean = [value.replace("\t", " ").replace("\n", " ") for value in values]
        _log.write("\t".join(clean) + "\n")
        _log.flush()

    def _record(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.fsdecode(args[0])
            if not path.endswith(_SKIPPED):
                _write("open", os.path.abspath(path))
        elif event in _STARTS or event in _SHELLS or event == _CREATE:
            try:
                program, status = _check(event, args)
            except Exception:
                program, status = "", "unchecked"
            _write("exec", event, program, status)

    _write("start", str(os.getpid()))
    sys.addaudithook(_record)

# Let a sitecustomize the user installed run as well. This module stays registered
# under its name, as the import that loads it expects.
_self = sys.modules.pop("sitecustomize", None)
_path, sys.path[:] = list(sys.path), [entry for entry in sys.path if entry != _folder]
try:
    import sitecustomize  # noqa: F401
except ImportError:
    pass
finally:
    sys.path[:] = _path
    sys.modules.setdefault("sitecustomize", _self)
"""


@dataclass(frozen=True)
class AccessLog:
    monitored: bool
    opened: tuple[str, ...]
    # (event, program, status) for every program the run started.
    executed: tuple[tuple[str, str, str], ...]


def install_hook(folder: Path) -> Path:
    """Write the hook into ``folder`` and return the log path it will write to."""
    (folder / HOOK_MODULE).write_text(HOOK_SOURCE, encoding="utf-8")
    return folder / LOG_FILE


def read_log(path: Path) -> AccessLog:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return AccessLog(monitored=False, opened=(), executed=())
    entries = [line.split(SEPARATOR) for line in lines if SEPARATOR in line]
    executed = tuple(
        (entry[1], _field(entry, 2), _field(entry, 3))
        for entry in entries
        if entry[0] == EXECUTED and len(entry) > 1
    )
    # Children are judged where they were started, not by counting start lines: a child
    # killed before Python finished starting (a pool shutting down) writes none.
    started = any(entry[0] == STARTED for entry in entries)
    return AccessLog(
        monitored=started and all(status in TRUSTED for _, _, status in executed),
        opened=tuple(dict.fromkeys(entry[1] for entry in entries if entry[0] == OPENED)),
        executed=executed,
    )


def _field(entry: list[str], index: int) -> str:
    return entry[index] if len(entry) > index else ""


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
