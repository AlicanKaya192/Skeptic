"""Running the candidate in a Docker container with no network.

The image is the user's Python plus their ``requirements`` file; the network is open only
while that image is built. A run gets no network, no capabilities, a read-only root file
system, a non-root user and only the SKEPTIC_* variables, so neither host secrets nor
files outside the mounted workspace reach it. Rows to predict that live outside the
workspace (the holdout at verify time) are mounted read-only on their own.
"""

import contextlib
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from skeptic.runner.base import (
    CommandSpec,
    Limits,
    RunnerError,
    RunResult,
    SplitView,
    build_argv,
    environment_for,
    parse_posix_command,
    run_values,
)
from skeptic.runner.process import STOP_WAIT_S, run_process
from skeptic.vault import SKEPTIC_DIR

CONTAINER_WORKSPACE = "/workspace"
CONTAINER_INPUT = "/skeptic/input"
CONTAINER_USER_ID = 10001
IMAGE_REPOSITORY = "skeptic-runner"
IMAGE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:@-]*")
PIDS_LIMIT = 512
ENGINE_CHECK_S = 20.0
BUILD_TIMEOUT_S = 1800.0
BUILD_LOG_TAIL_CHARS = 3000
# Changing this text changes every image tag, so old images are never reused by mistake.
DOCKERFILE = """\
FROM {base}
{install}
RUN useradd --uid {uid} --no-create-home --shell /usr/sbin/nologin skeptic
USER {uid}
WORKDIR {workdir}
"""
INSTALL_STEP = """\
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir --disable-pip-version-check -r /tmp/requirements.txt"""


@dataclass(frozen=True)
class ImageSpec:
    base: str
    requirements: Path | None

    @classmethod
    def default(cls, requirements: Path | None = None) -> "ImageSpec":
        return cls(f"python:{sys.version_info.major}.{sys.version_info.minor}-slim", requirements)


class DockerRunner:
    name = "docker"
    isolated = True

    def __init__(self, image: ImageSpec) -> None:
        self._image = image

    def run(self, spec: CommandSpec, data: SplitView, seed: int, limits: Limits) -> RunResult:
        docker = _docker_cli()
        if not engine_ready(docker):
            raise RunnerError("the Docker engine is not running; start it or use --runner local")
        tag = _ensure_image(docker, self._image)
        container = f"skeptic-run-{uuid.uuid4().hex[:12]}"
        argv = [docker, *docker_run_argv(container, tag, spec, data, seed)]
        return run_process(
            argv, spec.workdir, os.environ, limits, on_timeout=lambda: _kill(docker, container)
        )


def docker_run_argv(
    container: str, image: str, spec: CommandSpec, data: SplitView, seed: int
) -> list[str]:
    """Arguments after ``docker`` for one isolated run of the candidate's command."""
    mounts = [_bind(spec.workdir, CONTAINER_WORKSPACE)]
    skeptic_dir = spec.workdir / SKEPTIC_DIR
    if skeptic_dir.is_dir():
        # An empty folder over Skeptic's own: the ledger and the sealed splits stay out of
        # sight, so the candidate cannot compare the rows it gets with the sealed ones.
        mounts.append(f"type=tmpfs,destination={CONTAINER_WORKSPACE}/{SKEPTIC_DIR}")
    train = _container_path(data.train, spec.workdir, "train.csv", mounts)
    features = _container_path(data.features, spec.workdir, "eval.csv", mounts)
    predictions = _workspace_path(spec.predictions, spec.workdir)
    if predictions is None:
        raise RunnerError(
            f"run.predictions {spec.predictions} must be inside the workspace for Docker runs"
        )
    values = run_values(train, features, predictions, seed)
    env = {"HOME": "/tmp", **environment_for(values)}
    return [
        "run",
        "--rm",
        "--name",
        container,
        "--network",
        "none",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp",
        "--pids-limit",
        str(PIDS_LIMIT),
        *_user_arguments(),
        "--workdir",
        CONTAINER_WORKSPACE,
        *[argument for mount in mounts for argument in ("--mount", mount)],
        *[argument for item in env.items() for argument in ("--env", "=".join(item))],
        image,
        *build_argv(spec.command, values, split=parse_posix_command),
    ]


def image_tag(image: ImageSpec) -> str:
    if not IMAGE_NAME.fullmatch(image.base):
        raise RunnerError(f"run.image {image.base!r} is not a valid image name")
    digest = hashlib.sha256(_dockerfile(image).encode("utf-8"))
    digest.update(_requirements_bytes(image))
    return f"{IMAGE_REPOSITORY}:{digest.hexdigest()[:16]}"


def engine_ready(docker: str | None = None) -> bool:
    """True when a Docker engine that runs Linux containers answers."""
    docker = docker or shutil.which("docker")
    if docker is None:
        return False
    try:
        answer = subprocess.run(
            [docker, "info", "--format", "{{.OSType}}"],
            capture_output=True,
            text=True,
            timeout=ENGINE_CHECK_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return answer.returncode == 0 and answer.stdout.strip() == "linux"


def _docker_cli() -> str:
    docker = shutil.which("docker")
    if docker is None:
        raise RunnerError(
            "the Docker CLI was not found on PATH; install Docker or use --runner local"
        )
    return docker


def _container_path(path: Path, workspace: Path, name: str, mounts: list[str]) -> str:
    inside = _workspace_path(path, workspace)
    if inside is not None:
        return inside
    target = f"{CONTAINER_INPUT}/{name}"
    mounts.append(_bind(path, target) + ",readonly")
    return target


def _workspace_path(path: Path, workspace: Path) -> str | None:
    resolved, root = path.resolve(), workspace.resolve()
    if not resolved.is_relative_to(root):
        return None
    return str(PurePosixPath(CONTAINER_WORKSPACE, *resolved.relative_to(root).parts))


def _bind(source: Path, target: str) -> str:
    # --mount is parsed as CSV; quoting keeps commas and spaces in host paths intact.
    quoted = str(source.resolve()).replace('"', '""')
    return f'type=bind,"source={quoted}",target={target}'


def _user_arguments() -> list[str]:
    # On Linux hosts, run as the host user so files written to the workspace stay theirs.
    # Docker Desktop on Windows and macOS maps ownership itself; the image's user is kept.
    if sys.platform.startswith("linux"):
        return ["--user", f"{os.getuid()}:{os.getgid()}"]
    return []


def _dockerfile(image: ImageSpec) -> str:
    return DOCKERFILE.format(
        base=image.base,
        install=INSTALL_STEP if image.requirements else "",
        uid=CONTAINER_USER_ID,
        workdir=CONTAINER_WORKSPACE,
    )


def _requirements_bytes(image: ImageSpec) -> bytes:
    if image.requirements is None:
        return b""
    try:
        return image.requirements.read_bytes()
    except FileNotFoundError:
        raise RunnerError(f"run.requirements {image.requirements} was not found") from None


def _ensure_image(docker: str, image: ImageSpec) -> str:
    """Build the runner image unless one for this base and requirements exists."""
    tag = image_tag(image)
    try:
        return _build_if_missing(docker, image, tag)
    except subprocess.TimeoutExpired as error:
        raise RunnerError(
            f"Docker did not finish '{' '.join(map(str, error.cmd[1:3]))}' "
            f"within {error.timeout:g} s"
        ) from None


def _build_if_missing(docker: str, image: ImageSpec, tag: str) -> str:
    present = subprocess.run(
        [docker, "image", "inspect", tag], capture_output=True, timeout=ENGINE_CHECK_S, check=False
    )
    if present.returncode == 0:
        return tag
    with tempfile.TemporaryDirectory(prefix="skeptic-image-") as context:
        Path(context, "Dockerfile").write_text(_dockerfile(image), encoding="utf-8")
        Path(context, "requirements.txt").write_bytes(_requirements_bytes(image))
        build = subprocess.run(
            [docker, "build", "--tag", tag, context],
            capture_output=True,
            timeout=BUILD_TIMEOUT_S,
            check=False,
        )
    if build.returncode != 0:
        log = (build.stdout + build.stderr).decode("utf-8", errors="replace")
        raise RunnerError(f"building the runner image failed:\n{log[-BUILD_LOG_TAIL_CHARS:]}")
    return tag


def _kill(docker: str, container: str) -> None:
    # Killing the docker CLI does not stop the container, so this call is what ends the run.
    # If the engine itself hangs there is nothing more to do here; the CLI is stopped next.
    with contextlib.suppress(subprocess.TimeoutExpired):
        subprocess.run(
            [docker, "kill", container], capture_output=True, timeout=STOP_WAIT_S, check=False
        )
