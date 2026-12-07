import json
import os
import socket
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from skeptic import update
from skeptic.cli import main
from skeptic.config import ConfigError, load_config
from skeptic.update import (
    PYPI_URL,
    UpdateCache,
    UpdateNotice,
    check_for_update,
    how_to_update,
    http_get,
    read_user_setting,
)

SRC = Path(__file__).resolve().parents[1] / "src"
NOW = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
CURRENT = "0.1.0"
NO_ENV: dict[str, str] = {}
SUBPROCESS_TIMEOUT_S = 30
CONFIG_TABLES = """
[data]
path = "../raw/data.csv"
target = "churned"

[run]
command = "python train.py"
predictions = "predictions.csv"

[eval]
metric = "accuracy"
"""


class NetworkBlocked(AssertionError):
    pass


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Every test runs offline: opening a connection fails the test instead of reaching out."""

    def refuse(*_args, **_kwargs):
        raise NetworkBlocked("a test tried to reach the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def pypi_payload(releases: dict[str, list[dict]]) -> bytes:
    latest = max(releases, default=CURRENT)
    return json.dumps({"info": {"version": latest, "yanked": False}, "releases": releases}).encode()


def release_file(yanked: bool = False) -> dict:
    return {"filename": "skeptic_ml.whl", "yanked": yanked, "yanked_reason": None}


class FakePyPI:
    """Stands in for the HTTP GET: counts calls and answers with a fixed body or error."""

    def __init__(self, body: bytes = b"", error: Exception | None = None) -> None:
        self.body = body
        self.error = error
        self.urls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        if self.error is not None:
            raise self.error
        return self.body


def newer_stable() -> FakePyPI:
    return FakePyPI(pypi_payload({CURRENT: [release_file()], "0.2.0": [release_file()]}))


@pytest.fixture
def cache(tmp_path) -> UpdateCache:
    return UpdateCache(tmp_path / "update.json")


# check_for_update: the pure rule


def test_ci_variable_skips_the_fetch(cache):
    pypi = newer_stable()

    assert check_for_update(CURRENT, NOW, cache, pypi, {"CI": "true"}) is None
    assert pypi.urls == []


def test_opt_out_variable_skips_the_fetch(cache):
    pypi = newer_stable()

    notice = check_for_update(CURRENT, NOW, cache, pypi, {"SKEPTIC_NO_UPDATE_CHECK": "1"})

    assert notice is None
    assert pypi.urls == []


def test_development_version_skips_the_fetch(cache):
    pypi = newer_stable()

    assert check_for_update("0.1.0.dev0", NOW, cache, pypi, NO_ENV) is None
    assert pypi.urls == []


def test_check_three_hours_ago_skips_the_fetch(cache):
    cache.record_check(NOW - timedelta(hours=3))
    pypi = newer_stable()

    assert check_for_update(CURRENT, NOW, cache, pypi, NO_ENV) is None
    assert pypi.urls == []


def test_check_a_day_ago_asks_pypi_again(cache):
    cache.record_check(NOW - timedelta(hours=25))
    pypi = newer_stable()

    notice = check_for_update(CURRENT, NOW, cache, pypi, NO_ENV)

    assert pypi.urls == [PYPI_URL]
    assert notice == UpdateNotice(current=CURRENT, latest="0.2.0", yanked=False)


def test_check_dated_in_the_future_does_not_block_checks_forever(cache):
    cache.record_check(NOW + timedelta(days=30))
    pypi = newer_stable()

    check_for_update(CURRENT, NOW, cache, pypi, NO_ENV)

    assert pypi.urls == [PYPI_URL]


def test_timeout_returns_nothing_and_waits_a_day_before_retrying(cache):
    pypi = FakePyPI(error=TimeoutError("timed out"))

    assert check_for_update(CURRENT, NOW, cache, pypi, NO_ENV) is None
    assert check_for_update(CURRENT, NOW + timedelta(hours=1), cache, pypi, NO_ENV) is None
    assert len(pypi.urls) == 1


def test_only_a_newer_pre_release_gives_no_notice(cache):
    releases = {CURRENT: [release_file()], "0.2.0rc1": [release_file()], "0.3.0a1": []}

    notice = check_for_update(CURRENT, NOW, cache, FakePyPI(pypi_payload(releases)), NO_ENV)

    assert notice is None


def test_newest_stable_release_is_named(cache):
    releases = {
        CURRENT: [release_file()],
        "0.2.0": [release_file()],
        "0.10.0": [release_file()],
        "0.11.0": [release_file(yanked=True)],
        "0.12.0b1": [release_file()],
    }

    notice = check_for_update(CURRENT, NOW, cache, FakePyPI(pypi_payload(releases)), NO_ENV)

    assert notice == UpdateNotice(current=CURRENT, latest="0.10.0", yanked=False)


def test_same_version_gives_no_notice(cache):
    releases = {CURRENT: [release_file()]}

    notice = check_for_update(CURRENT, NOW, cache, FakePyPI(pypi_payload(releases)), NO_ENV)

    assert notice is None


def test_installed_pre_release_hears_about_its_final_release(cache):
    releases = {"0.2.0rc1": [release_file()], "0.2.0": [release_file()]}

    notice = check_for_update("0.2.0rc1", NOW, cache, FakePyPI(pypi_payload(releases)), NO_ENV)

    assert notice == UpdateNotice(current="0.2.0rc1", latest="0.2.0", yanked=False)


def test_yanked_installed_version_is_reported(cache):
    releases = {CURRENT: [release_file(yanked=True)]}

    notice = check_for_update(CURRENT, NOW, cache, FakePyPI(pypi_payload(releases)), NO_ENV)

    assert notice == UpdateNotice(current=CURRENT, latest=None, yanked=True)


@pytest.mark.parametrize(
    "body",
    [b"<html>not json</html>", b"[]", b'{"releases": []}', b'{"releases": {"1.0": "x"}}'],
)
def test_unexpected_answer_gives_no_notice(cache, body):
    assert check_for_update(CURRENT, NOW, cache, FakePyPI(body), NO_ENV) is None


def test_broken_cache_file_is_ignored_and_rewritten(tmp_path):
    path = tmp_path / "update.json"
    path.write_text("{not json", encoding="utf-8")
    pypi = newer_stable()

    notice = check_for_update(CURRENT, NOW, UpdateCache(path), pypi, NO_ENV)

    assert notice is not None
    assert pypi.urls == [PYPI_URL]
    assert UpdateCache(path).last_check() == NOW


# The notice line


def test_notice_line_names_the_release_and_how_to_update():
    notice = UpdateNotice(current=CURRENT, latest="0.2.0", yanked=False)

    assert notice.line("pip install -U skeptic-ml") == (
        "skeptic-ml 0.2.0 is out: pip install -U skeptic-ml"
    )


def test_notice_line_warns_about_a_yanked_version():
    notice = UpdateNotice(current=CURRENT, latest="0.2.0", yanked=True)

    line = notice.line("pip install -U skeptic-ml")

    assert "0.1.0 was yanked" in line
    assert "0.2.0 is out" in line
    assert "\n" not in line


def test_update_advice_follows_the_installer(tmp_path):
    (tmp_path / "pipx_metadata.json").write_text("{}", encoding="utf-8")

    assert how_to_update(tmp_path, "pip") == "pipx upgrade skeptic-ml"
    assert how_to_update(tmp_path / "venv", "pip") == "pip install -U skeptic-ml"
    assert how_to_update(tmp_path / "venv", "uv") == "update it with your package manager"
    assert how_to_update(tmp_path / "venv", None) == "update it with your package manager"


# The real HTTP GET, with the opener swapped out


def test_http_get_sends_a_bare_get_with_only_the_user_agent():
    sent = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read(self, size):
            return b"{}"

    def opener(request, timeout):
        sent["request"], sent["timeout"] = request, timeout
        return Response()

    assert http_get(PYPI_URL, "skeptic-ml/0.1.0", opener) == b"{}"

    request = sent["request"]
    assert request.get_method() == "GET"
    assert request.full_url == "https://pypi.org/pypi/skeptic-ml/json"
    assert request.data is None
    assert request.header_items() == [("User-agent", "skeptic-ml/0.1.0")]
    assert sent["timeout"] == 2


def test_pypi_request_names_only_the_installed_version(monkeypatch):
    calls = []
    monkeypatch.setattr(update, "http_get", lambda url, agent: calls.append((url, agent)) or b"")

    update._pypi_fetch(CURRENT)(PYPI_URL)

    assert calls == [(PYPI_URL, "skeptic-ml/0.1.0")]


# Through the command line


@pytest.fixture
def user(tmp_path, monkeypatch):
    """A released Skeptic outside CI with a fresh home; returns the fake PyPI it talks to."""
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("SKEPTIC_NO_UPDATE_CHECK", raising=False)
    monkeypatch.setenv("SKEPTIC_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("skeptic.cli.__version__", CURRENT)
    monkeypatch.setattr(update, "update_advice", lambda: "pip install -U skeptic-ml")
    pypi = newer_stable()
    monkeypatch.setattr(update, "http_get", lambda url, _agent: pypi(url))
    return pypi


@pytest.fixture
def terminal(user, monkeypatch):
    # pytest swaps sys.stdout between setup and the test, so the check itself is replaced.
    monkeypatch.setattr(update, "_stdout_is_terminal", lambda: True)
    return user


def mark_intro_shown(home: Path) -> None:
    UpdateCache(home / "update.json").record_intro()


def test_cli_prints_the_notice_on_stderr(tmp_path, terminal, capsys):
    mark_intro_shown(tmp_path / "home")

    assert main([]) == 0

    captured = capsys.readouterr()
    assert captured.err == "skeptic-ml 0.2.0 is out: pip install -U skeptic-ml\n"
    assert "0.2.0" not in captured.out


def test_first_run_line_is_shown_once(terminal, capsys):
    main([])
    first = capsys.readouterr().err
    main([])
    second = capsys.readouterr().err

    assert first.count("Skeptic checks PyPI for a newer version once a day") == 1
    assert "skeptic config update-check off" in first
    assert "Skeptic checks PyPI" not in second


def test_cli_timeout_keeps_the_exit_code_and_leaves_no_trace(tmp_path, terminal, capsys):
    mark_intro_shown(tmp_path / "home")
    terminal.error = TimeoutError("timed out")
    missing = str(tmp_path / "missing.toml")

    assert main(["init", "--config", missing]) == 1

    assert capsys.readouterr().err == f"skeptic: error: {missing}: config file not found\n"
    assert terminal.urls == [PYPI_URL]


def test_cli_timeout_on_a_successful_command_stays_silent(tmp_path, terminal, capsys):
    mark_intro_shown(tmp_path / "home")
    terminal.error = TimeoutError("timed out")

    assert main([]) == 0

    assert capsys.readouterr().err == ""
    assert terminal.urls == [PYPI_URL]


def test_no_notice_when_stdout_is_not_a_terminal(user, monkeypatch, capsys):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)

    assert main([]) == 0

    assert capsys.readouterr().err == ""
    assert user.urls == []


def test_ci_variable_keeps_the_cli_offline(terminal, monkeypatch, capsys):
    monkeypatch.setenv("CI", "true")

    main([])

    assert capsys.readouterr().err == ""
    assert terminal.urls == []


def test_config_command_turns_the_check_off_and_on(tmp_path, terminal, capsys):
    home = tmp_path / "home"

    assert main(["config", "update-check", "off"]) == 0
    assert read_user_setting(home) is False
    main([])
    assert terminal.urls == []

    assert main(["config", "update-check", "on"]) == 0
    assert read_user_setting(home) is True
    capsys.readouterr()
    main([])
    assert terminal.urls == [PYPI_URL]


def test_broken_user_setting_counts_as_off(tmp_path, terminal):
    home = tmp_path / "home"
    home.mkdir()
    (home / "settings.json").write_text("{oops", encoding="utf-8")

    main([])

    assert terminal.urls == []


def test_project_file_turns_the_check_off(tmp_path, terminal, capsys):
    (tmp_path / "skeptic.toml").write_text("update_check = false\n" + CONFIG_TABLES, "utf-8")

    main([])

    assert capsys.readouterr().err == ""
    assert terminal.urls == []


def test_unreadable_project_file_keeps_the_check_off(tmp_path, terminal):
    (tmp_path / "skeptic.toml").write_text("update_check = false\n[data\n", "utf-8")

    main([])

    assert terminal.urls == []


# skeptic.toml


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "skeptic.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_config_turns_the_update_check_off_with_a_top_level_key(tmp_path):
    config = load_config(write_config(tmp_path, "update_check = false\n" + CONFIG_TABLES))

    assert config.update_check is False


def test_config_leaves_the_update_check_on_by_default(tmp_path):
    assert load_config(write_config(tmp_path, CONFIG_TABLES)).update_check is True


def test_config_rejects_a_non_boolean_update_check(tmp_path):
    with pytest.raises(ConfigError, match="update_check must be a bool"):
        load_config(write_config(tmp_path, 'update_check = "no"\n' + CONFIG_TABLES))


# Importing the package


def test_import_does_not_touch_the_network():
    probe = (
        "import socket\n"
        "def refuse(*a, **k):\n"
        "    raise SystemExit('network used during import')\n"
        "socket.socket.__init__ = refuse\n"
        "socket.create_connection = refuse\n"
        "socket.getaddrinfo = refuse\n"
        "import skeptic, skeptic.cli, skeptic.update\n"
        "print('offline')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    env.pop("CI", None)
    env.pop("SKEPTIC_NO_UPDATE_CHECK", None)

    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=SUBPROCESS_TIMEOUT_S,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "offline"


def test_the_test_session_never_checks_for_updates():
    assert os.environ.get("SKEPTIC_NO_UPDATE_CHECK") == "1"
