import socket
import subprocess
import sys
import time

import pytest

from skeptic.runner.base import CommandSpec, Limits, RunnerError, SplitView
from skeptic.runner.docker import (
    CONTAINER_WORKSPACE,
    DockerRunner,
    ImageSpec,
    docker_run_argv,
    engine_ready,
    image_tag,
)

needs_engine = pytest.mark.skipif(
    not engine_ready(), reason="no Docker engine with Linux containers"
)
QUICK = Limits(timeout_s=120)
REMOVAL_WAIT_S = 10


@pytest.fixture
def workspace(tmp_path):
    folder = tmp_path / "çalışma alanı"
    (folder / ".skeptic" / "data").mkdir(parents=True)
    return folder


@pytest.fixture
def data(workspace):
    # Inside the workspace but outside .skeptic, which a container never sees.
    data_dir = workspace / "inputs"
    data_dir.mkdir()
    (data_dir / "train.csv").write_text("x,y\n1,0\n", encoding="utf-8")
    (data_dir / "dev_features.csv").write_text("x\n2\n3\n", encoding="utf-8")
    return SplitView(train=data_dir / "train.csv", features=data_dir / "dev_features.csv")


def spec_for(workspace, command="python candidate.py"):
    return CommandSpec(command=command, workdir=workspace, predictions=workspace / "pred.csv")


def run_argv(workspace, data, command="python candidate.py {train} {eval} {predictions} {seed}"):
    return docker_run_argv("skeptic-run-test", "img:tag", spec_for(workspace, command), data, 5)


def test_container_has_no_network_no_capabilities_and_a_read_only_root(workspace, data):
    argv = run_argv(workspace, data)

    assert argv[argv.index("--network") + 1] == "none"
    assert argv[argv.index("--cap-drop") + 1] == "ALL"
    assert "--read-only" in argv
    assert "no-new-privileges" in argv


def test_paths_inside_the_workspace_are_given_as_container_paths(workspace, data):
    argv = run_argv(workspace, data)

    command = argv[argv.index("img:tag") + 1 :]
    assert command == [
        "python",
        "candidate.py",
        f"{CONTAINER_WORKSPACE}/inputs/train.csv",
        f"{CONTAINER_WORKSPACE}/inputs/dev_features.csv",
        f"{CONTAINER_WORKSPACE}/pred.csv",
        "5",
    ]
    assert f"SKEPTIC_PREDICTIONS={CONTAINER_WORKSPACE}/pred.csv" in argv


def test_only_skeptic_variables_enter_the_container(workspace, data):
    argv = run_argv(workspace, data)

    passed = [argv[index + 1] for index, item in enumerate(argv) if item == "--env"]
    assert sorted(name.split("=")[0] for name in passed) == [
        "HOME",
        "SKEPTIC_EVAL",
        "SKEPTIC_PREDICTIONS",
        "SKEPTIC_SEED",
        "SKEPTIC_TRAIN",
    ]


def test_eval_rows_outside_the_workspace_are_mounted_read_only(tmp_path, workspace, data):
    outside = tmp_path / "locked" / "holdout_features.csv"
    outside.parent.mkdir()
    outside.write_text("x\n9\n", encoding="utf-8")

    argv = run_argv(workspace, SplitView(train=data.train, features=outside))

    mounts = [argv[index + 1] for index, item in enumerate(argv) if item == "--mount"]
    assert any(str(outside) in mount and mount.endswith(",readonly") for mount in mounts)
    assert "/skeptic/input/eval.csv" in argv[argv.index("img:tag") + 1 :]


def test_predictions_outside_the_workspace_are_refused(tmp_path, workspace, data):
    spec = CommandSpec("python c.py", workspace, predictions=tmp_path / "elsewhere.csv")

    with pytest.raises(RunnerError, match="inside the workspace"):
        docker_run_argv("n", "img:tag", spec, data, 0)


@pytest.mark.parametrize("image", ["python:3.14-slim\nRUN curl x", "py thon", ""])
def test_image_names_that_could_inject_build_steps_are_refused(image):
    with pytest.raises(RunnerError, match=r"run\.image"):
        image_tag(ImageSpec(base=image, requirements=None))


def test_image_tag_changes_with_the_requirements(tmp_path):
    first, second = tmp_path / "a.txt", tmp_path / "b.txt"
    first.write_text("pandas==2.2.3\n", encoding="utf-8")
    second.write_text("pandas==2.3.0\n", encoding="utf-8")

    assert image_tag(ImageSpec("python:3.14-slim", first)) != image_tag(
        ImageSpec("python:3.14-slim", second)
    )


def run_in_docker(workspace, data, body, limits=QUICK):
    (workspace / "candidate.py").write_text(body, encoding="utf-8")
    return DockerRunner(ImageSpec.default()).run(spec_for(workspace), data, seed=5, limits=limits)


@needs_engine
def test_candidate_runs_in_the_container_and_writes_predictions(workspace, data):
    body = (
        "import os\n"
        "rows = open(os.environ['SKEPTIC_EVAL']).read().splitlines()[1:]\n"
        "open(os.environ['SKEPTIC_PREDICTIONS'], 'w').write('prediction\\n' + '\\n'.join(rows))\n"
    )

    result = run_in_docker(workspace, data, body)

    assert result.status == "ok", result.stderr
    assert (workspace / "pred.csv").read_text().splitlines() == ["prediction", "2", "3"]


@needs_engine
def test_candidate_cannot_open_any_network_connection(workspace, data):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        body = (
            "import os, socket\n"
            "print(sorted(os.listdir('/sys/class/net')))\n"
            "try:\n"
            f"    socket.create_connection(('host.docker.internal', {port}), timeout=5)\n"
            "    print('connected')\n"
            "except OSError:\n"
            "    print('blocked')\n"
        )

        result = run_in_docker(workspace, data, body)

    assert result.stdout.split() == ["['lo']", "blocked"], result.stderr


@needs_engine
def test_candidate_runs_as_a_user_other_than_root(workspace, data):
    result = run_in_docker(workspace, data, "import os\nprint(os.getuid())")

    assert result.status == "ok", result.stderr
    assert int(result.stdout) != 0


@needs_engine
def test_host_secrets_do_not_enter_the_container(workspace, data, monkeypatch):
    monkeypatch.setenv("FAKE_API_KEY", "sk-should-never-leak")

    result = run_in_docker(workspace, data, "import os\nprint(dict(os.environ))")

    assert result.status == "ok", result.stderr
    assert "should-never-leak" not in result.stdout


@needs_engine
def test_endless_candidate_is_stopped_and_its_container_removed(workspace, data):
    image = image_tag(ImageSpec.default())

    result = run_in_docker(workspace, data, "while True:\n    pass\n", limits=Limits(timeout_s=5))

    assert result.status == "timeout"
    # The engine removes a --rm container shortly after the kill, not at once.
    deadline = time.monotonic() + REMOVAL_WAIT_S
    while True:
        left = subprocess.run(
            ["docker", "ps", "--all", "--quiet", "--filter", f"ancestor={image}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if not left or time.monotonic() > deadline:
            break
        time.sleep(0.5)
    assert left == ""


def test_missing_engine_is_a_user_error(workspace, data, monkeypatch):
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("DOCKER_HOST", "tcp://127.0.0.1:9")

    with pytest.raises(RunnerError, match="Docker"):
        DockerRunner(ImageSpec.default()).run(spec_for(workspace), data, seed=0, limits=QUICK)


def test_default_image_matches_the_running_python():
    version = f"{sys.version_info.major}.{sys.version_info.minor}"

    assert ImageSpec.default().base == f"python:{version}-slim"


def test_skeptic_folder_is_hidden_from_the_container(workspace, data):
    argv = run_argv(workspace, data)

    mounts = [argv[index + 1] for index, item in enumerate(argv) if item == "--mount"]
    assert f"type=tmpfs,destination={CONTAINER_WORKSPACE}/.skeptic" in mounts
    assert not any(".skeptic" in mount and "type=bind" in mount for mount in mounts)


def test_container_command_is_split_with_posix_rules(workspace, data):
    argv = run_argv(workspace, data, command="python -c 'import sys; print(1)'")

    assert argv[argv.index("img:tag") + 1 :] == ["python", "-c", "import sys; print(1)"]


@needs_engine
def test_candidate_in_docker_cannot_see_or_change_the_ledger(workspace, data):
    ledger = workspace / ".skeptic" / "ledger.jsonl"
    ledger.write_text("original\n", encoding="utf-8")
    body = (
        "import os\n"
        "path = '/workspace/.skeptic/ledger.jsonl'\n"
        "print('visible' if os.path.exists(path) else 'hidden')\n"
        "open(path, 'w').write('forged')\n"
    )

    result = run_in_docker(workspace, data, body)

    assert result.stdout.strip() == "hidden", result.stderr
    assert ledger.read_text(encoding="utf-8") == "original\n"
