"""Running the candidate as a child process on this machine, without isolation.

The child gets a time limit, capped output and an environment without anything that looks
like a credential. It still runs as the same user with network access, so a verdict
reached this way is at most "verified (not isolated)".
"""

import contextlib
import locale
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import IO

from skeptic.config import HOME_ENV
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

SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|COOKIE", re.IGNORECASE)
READ_CHUNK_BYTES = 65536
READER_JOIN_S = 5.0
STOP_WAIT_S = 10.0


class LocalRunner:
    name = "local"
    isolated = False

    def run(self, spec: CommandSpec, data: SplitView, seed: int, limits: Limits) -> RunResult:
        values = run_values(str(data.train), str(data.features), str(spec.predictions), seed)
        env = child_environment(os.environ, environment_for(values))
        argv = build_argv(spec.command, values)
        argv[0] = _resolve_program(argv[0], spec.workdir, env.get("PATH", ""))
        started = time.monotonic()
        process = subprocess.Popen(
            argv,
            cwd=spec.workdir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=os.name == "posix",
        )
        stdout = _CappedReader(process.stdout, limits.output_bytes)
        stderr = _CappedReader(process.stderr, limits.output_bytes)
        try:
            exit_code = process.wait(timeout=limits.timeout_s)
            status = "ok" if exit_code == 0 else "failed"
        except subprocess.TimeoutExpired:
            _stop_tree(process)
            exit_code, status = None, "timeout"
        # A process the candidate detached can keep the pipes open; do not wait for it.
        stdout.join(READER_JOIN_S)
        stderr.join(READER_JOIN_S)
        return RunResult(
            status=status,
            exit_code=exit_code,
            duration_s=time.monotonic() - started,
            stdout=stdout.text(),
            stderr=stderr.text(),
            output_truncated=stdout.truncated or stderr.truncated,
        )


def child_environment(parent: Mapping[str, str], extra: Mapping[str, str]) -> dict[str, str]:
    """The parent's environment minus credentials and Skeptic's own home, plus ``extra``."""
    kept = {
        name: value
        for name, value in parent.items()
        if not SECRET_NAME.search(name) and name.upper() != HOME_ENV
    }
    return {**kept, **extra}


def _resolve_program(program: str, workdir: Path, search_path: str) -> str:
    path = Path(program)
    if path.parent != Path():
        found = shutil.which(str(path if path.is_absolute() else workdir / path))
    else:
        found = shutil.which(program, path=search_path)
    if found is None:
        raise RunnerError(f"program '{program}' from run.command was not found")
    return found


def _stop_tree(process: subprocess.Popen) -> None:
    """Kill the candidate and every process it started."""
    if os.name == "nt":
        taskkill = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "taskkill.exe"
        subprocess.run(
            [str(taskkill), "/F", "/T", "/PID", str(process.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=STOP_WAIT_S,
            check=False,
        )
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    process.kill()
    process.wait(timeout=STOP_WAIT_S)


class _CappedReader:
    """Drain a pipe on a thread, keeping at most ``limit`` bytes so the child never blocks."""

    def __init__(self, stream: IO[bytes] | None, limit: int) -> None:
        self._stream = stream
        self._limit = limit
        self._data = bytearray()
        self.truncated = False
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        if self._stream is None:
            return
        while chunk := self._stream.read1(READ_CHUNK_BYTES):
            room = self._limit - len(self._data)
            self._data += chunk[: max(room, 0)]
            if len(chunk) > room:
                self.truncated = True

    def join(self, timeout_s: float) -> None:
        self._thread.join(timeout_s)

    def text(self) -> str:
        data = bytes(self._data)
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            # Windows programs write to pipes in the ANSI code page unless told otherwise.
            return data.decode(locale.getpreferredencoding(False), errors="replace")
