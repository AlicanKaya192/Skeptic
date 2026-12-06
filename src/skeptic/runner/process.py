"""Running one child process with a time limit and capped output, for every runner."""

import contextlib
import locale
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import IO

from skeptic.runner.base import Limits, RunResult

READ_CHUNK_BYTES = 65536
READER_JOIN_S = 5.0
STOP_WAIT_S = 10.0


def run_process(
    argv: Sequence[str],
    cwd: Path,
    env: Mapping[str, str],
    limits: Limits,
    on_timeout: Callable[[], None] = lambda: None,
) -> RunResult:
    """Run ``argv``; at the time limit call ``on_timeout`` and kill the whole process tree."""
    started = time.monotonic()
    process = subprocess.Popen(
        argv,
        cwd=cwd,
        env=dict(env),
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
        on_timeout()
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


def _stop_tree(process: subprocess.Popen) -> None:
    """Kill the child and every process it started."""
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
