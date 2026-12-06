"""Running the candidate as a child process on this machine, without isolation.

The child gets a time limit, capped output and an environment without anything that looks
like a credential. It still runs as the same user with network access, so a verdict
reached this way is at most "verified (not isolated)".
"""

import dataclasses
import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path

from skeptic.config import HOME_ENV
from skeptic.runner._access import LOG_ENV, install_hook, read_log
from skeptic.runner.base import (
    CommandSpec,
    Limits,
    RunnerError,
    RunResult,
    SplitView,
    build_argv,
    environment_for,
    run_values,
)
from skeptic.runner.process import run_process

PYTHON_IO_ENCODING = "PYTHONIOENCODING"
PYTHON_PATH = "PYTHONPATH"
SECRET_NAME = re.compile(
    r"KEY|TOKEN|SECRET|PASS|CREDENTIAL|AUTH|COOKIE|JWT|DSN|CONNECTION_STRING|_PWD$",
    re.IGNORECASE,
)
# user:password@ in a URL, as in DATABASE_URL or a proxy with a login.
URL_WITH_PASSWORD = re.compile(r"://[^/\s@]*:[^/\s@]*@")


class LocalRunner:
    name = "local"
    isolated = False

    def run(self, spec: CommandSpec, data: SplitView, seed: int, limits: Limits) -> RunResult:
        values = run_values(str(data.train), str(data.features), str(spec.predictions), seed)
        env = child_environment(os.environ, environment_for(values))
        argv = build_argv(spec.command, values)
        argv[0] = _resolve_program(argv[0], spec.workdir, env.get("PATH", ""))
        # On Windows a killed job's processes let go of the log a moment after the kill, so
        # the folder may outlive the run; a leftover in the temp folder beats a crashed eval.
        with tempfile.TemporaryDirectory(
            prefix="skeptic-hook-", ignore_cleanup_errors=True
        ) as folder:
            log = install_hook(Path(folder))
            paths = [folder, env.get(PYTHON_PATH, "")]
            env[PYTHON_PATH] = os.pathsep.join(part for part in paths if part)
            env[LOG_ENV] = str(log)
            result = run_process(argv, spec.workdir, env, limits)
            return dataclasses.replace(result, access=read_log(log))


def child_environment(parent: Mapping[str, str], extra: Mapping[str, str]) -> dict[str, str]:
    """The parent's environment minus credentials and Skeptic's own home, plus ``extra``."""
    kept = {
        name: value
        for name, value in parent.items()
        if not _looks_secret(name, value) and name.upper() != HOME_ENV
    }
    # Piped output falls back to the Windows ANSI code page, where a script that prints
    # fine in a terminal can crash on one character; the user's own choice still wins.
    kept.setdefault(PYTHON_IO_ENCODING, "utf-8")
    return {**kept, **extra}


def _looks_secret(name: str, value: str) -> bool:
    return bool(SECRET_NAME.search(name) or URL_WITH_PASSWORD.search(value))


def _resolve_program(program: str, workdir: Path, search_path: str) -> str:
    path = Path(program)
    if path.parent != Path():
        found = shutil.which(str(path if path.is_absolute() else workdir / path))
    else:
        found = shutil.which(program, path=search_path)
    if found is None:
        raise RunnerError(f"program '{program}' from run.command was not found")
    return found
