"""Daily check for a newer Skeptic on PyPI, made by the command line only.

The request is a bare GET whose only header of ours is ``User-Agent: skeptic-ml/<version>``;
nothing about the user, the project or the machine is sent. Every failure is silent.
"""

import json
import os
import re
import sys
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from skeptic import DISTRIBUTION_NAME
from skeptic._files import atomic_write_bytes

PYPI_URL = f"https://pypi.org/pypi/{DISTRIBUTION_NAME}/json"
PROJECT_URL = f"https://pypi.org/project/{DISTRIBUTION_NAME}/"
TIMEOUT_S = 2.0
CHECK_INTERVAL = timedelta(hours=24)
# Far above today's answer; it stops a broken proxy from feeding the CLI without end.
MAX_RESPONSE_BYTES = 1 << 20
CACHE_FILENAME = "update.json"
SETTINGS_FILENAME = "settings.json"
UPDATE_CHECK_SETTING = "update_check"
OPT_OUT_ENV = "SKEPTIC_NO_UPDATE_CHECK"
CI_ENV = "CI"
INTRO = (
    "Skeptic checks PyPI for a newer version once a day; turn it off with "
    f"`skeptic config update-check off` or {OPT_OUT_ENV}=1."
)
PIP_ADVICE = f"pip install -U {DISTRIBUTION_NAME}"
PIPX_ADVICE = f"pipx upgrade {DISTRIBUTION_NAME}"
NEUTRAL_ADVICE = "update it with your package manager"
# pipx keeps this file at the root of each environment it manages.
PIPX_MARKER = "pipx_metadata.json"

_LAST_CHECK = "last_check"
_INTRO_SHOWN = "intro_shown"
# A final release, or one tagged a/b/rc. Dev, post and local versions are never offered.
_VERSION = re.compile(r"(\d+(?:\.\d+)*)((?:a|b|rc)\d+)?")

Fetch = Callable[[str], bytes]


@dataclass(frozen=True)
class UpdateNotice:
    current: str
    # Newest final release above the installed one, if there is one.
    latest: str | None
    # The installed version was pulled from PyPI.
    yanked: bool

    def line(self, advice: str) -> str:
        news = f"{self.latest} is out: {advice}" if self.latest else f"see {PROJECT_URL}"
        if self.yanked:
            return f"{DISTRIBUTION_NAME} {self.current} was yanked from PyPI; {news}"
        return f"{DISTRIBUTION_NAME} {news}"


class UpdateCache:
    """``update.json``: when PyPI was last asked and whether the first-run line was shown.

    A missing or broken file reads as empty, and a failed write is ignored: the cost is one
    more check or one more first-run line.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data = _load_json_object(path) or {}

    def last_check(self) -> datetime | None:
        value = self._data.get(_LAST_CHECK)
        if not isinstance(value, str):
            return None
        try:
            when = datetime.fromisoformat(value)
        except ValueError:
            return None
        return when if when.tzinfo is not None else None

    def record_check(self, when: datetime) -> None:
        self._data[_LAST_CHECK] = when.isoformat()
        self._save()

    def intro_shown(self) -> bool:
        return self._data.get(_INTRO_SHOWN) is True

    def record_intro(self) -> None:
        self._data[_INTRO_SHOWN] = True
        self._save()

    def _save(self) -> None:
        try:
            _write_json(self.path, self._data)
        except OSError:
            return


def check_for_update(
    current: str, now: datetime, cache: UpdateCache, fetch: Fetch, env: Mapping[str, str]
) -> UpdateNotice | None:
    """Ask PyPI, at most once a day, whether ``current`` is outdated or yanked.

    None when the check is turned off, not due, fails in any way or finds nothing to say.
    """
    if _turned_off(current, env) or not _due(cache.last_check(), now):
        return None
    # Recorded before asking, so an offline machine waits a day instead of a timeout per run.
    cache.record_check(now)
    try:
        body = fetch(PYPI_URL)
    except Exception:  # any failure of the request: the check must never break a command
        return None
    return _notice(current, _releases(body))


def notify(current: str, home: Path, project_allows: bool) -> None:
    """Print the first-run line and any update notice on stderr; never raises."""
    try:
        _notify(current, home, project_allows, os.environ)
    except Exception:  # a courtesy check must not change a command's output or exit code
        return


def read_user_setting(home: Path) -> bool:
    """Whether ``skeptic config update-check`` left the check on (the default)."""
    path = home / SETTINGS_FILENAME
    if not path.exists():
        return True
    settings = _load_json_object(path)
    # A broken file may have held "off", so it keeps the check off.
    return settings is not None and settings.get(UPDATE_CHECK_SETTING, True) is True


def write_user_setting(home: Path, enabled: bool) -> Path:
    path = home / SETTINGS_FILENAME
    settings = _load_json_object(path) or {}
    settings[UPDATE_CHECK_SETTING] = enabled
    _write_json(path, settings)
    return path


def http_get(url: str, user_agent: str, opener=urllib.request.urlopen) -> bytes:
    """GET ``url`` with no body, cookies or credentials, and a 2-second timeout."""
    request = urllib.request.Request(url, headers={"User-Agent": user_agent}, method="GET")
    with opener(request, timeout=TIMEOUT_S) as response:
        body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise ValueError(f"{url} answered with more than {MAX_RESPONSE_BYTES} bytes")
    return body


def update_advice() -> str:
    return how_to_update(Path(sys.prefix), _installer())


def how_to_update(prefix: Path, installer: str | None) -> str:
    """The upgrade command for this environment, or neutral advice when it cannot be told."""
    if (prefix / PIPX_MARKER).is_file():
        return PIPX_ADVICE
    if installer == "pip":
        return PIP_ADVICE
    return NEUTRAL_ADVICE


def _notify(current: str, home: Path, project_allows: bool, env: Mapping[str, str]) -> None:
    if not (project_allows and _stdout_is_terminal() and read_user_setting(home)):
        return
    if _turned_off(current, env):
        return
    cache = UpdateCache(home / CACHE_FILENAME)
    if not cache.intro_shown():
        print(INTRO, file=sys.stderr)
        cache.record_intro()
    notice = check_for_update(current, datetime.now(UTC), cache, _pypi_fetch(current), env)
    if notice is not None:
        print(notice.line(update_advice()), file=sys.stderr)


def _pypi_fetch(current: str) -> Fetch:
    user_agent = f"{DISTRIBUTION_NAME}/{current}"
    return lambda url: http_get(url, user_agent)


def _stdout_is_terminal() -> bool:
    return sys.stdout is not None and sys.stdout.isatty()


def _turned_off(current: str, env: Mapping[str, str]) -> bool:
    # A dev version is a source checkout; PyPI's releases say nothing useful about it.
    return CI_ENV in env or bool(env.get(OPT_OUT_ENV)) or "dev" in current


def _due(last_check: datetime | None, now: datetime) -> bool:
    # A check dated in the future (a clock set back) does not block checks until then.
    return last_check is None or not timedelta(0) <= now - last_check < CHECK_INTERVAL


def _releases(body: bytes) -> dict[str, object]:
    try:
        payload = json.loads(body)
    except ValueError:
        return {}
    releases = payload.get("releases") if isinstance(payload, dict) else None
    return releases if isinstance(releases, dict) else {}


def _notice(current: str, releases: dict[str, object]) -> UpdateNotice | None:
    latest = _newest_final(releases)
    newer = latest if latest is not None and _is_newer(latest, current) else None
    yanked = _all_yanked(releases.get(current))
    if newer is None and not yanked:
        return None
    return UpdateNotice(current=current, latest=newer, yanked=yanked)


def _newest_final(releases: dict[str, object]) -> str | None:
    finals = {}
    for version, files in releases.items():
        parsed = _parse(version)
        if parsed is not None and not parsed[1] and _downloadable(files):
            finals[version] = parsed[0]
    return max(finals, key=finals.__getitem__, default=None)


def _is_newer(latest: str, current: str) -> bool:
    installed = _parse(current)
    candidate = _parse(latest)
    if installed is None or candidate is None:
        return False
    release, pre_release = installed
    return candidate[0] > release or (pre_release and candidate[0] == release)


def _parse(version: str) -> tuple[tuple[int, ...], bool] | None:
    """Release numbers without trailing zeros, and whether it is a pre-release."""
    match = _VERSION.fullmatch(version)
    if match is None:
        return None
    numbers = [int(part) for part in match[1].split(".")]
    while len(numbers) > 1 and numbers[-1] == 0:
        numbers.pop()
    return tuple(numbers), match[2] is not None


def _downloadable(files: object) -> bool:
    return isinstance(files, list) and any(
        isinstance(file, dict) and not file.get("yanked", False) for file in files
    )


def _all_yanked(files: object) -> bool:
    return (
        isinstance(files, list)
        and bool(files)
        and all(isinstance(file, dict) and file.get("yanked") is True for file in files)
    )


def _installer() -> str | None:
    try:
        text = distribution(DISTRIBUTION_NAME).read_text("INSTALLER")
    except PackageNotFoundError:
        return None
    return text.strip() if text else None


def _load_json_object(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, data: dict) -> None:
    atomic_write_bytes(path, (json.dumps(data, indent=2) + "\n").encode("utf-8"))
