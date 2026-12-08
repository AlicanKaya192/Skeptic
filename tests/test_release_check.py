"""The release check that gates ``release.yml``, and the guarantees the workflow file keeps."""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_release.py"
WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
VERSION = "0.1.0"
FAILURE_EXIT_CODE = 1
NOTES = "# Notes\n\nRelease date: 7 December 2026.\n"


def load_script():
    spec = importlib.util.spec_from_file_location("check_release", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_release = load_script()


def make_project(root: Path, version: str = VERSION, notes: tuple[str, ...] = (VERSION,)) -> Path:
    """A project folder with a pyproject version and one release-notes file per entry."""
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "demo"\nversion = "{version}"\n', encoding="utf-8"
    )
    (root / "docs" / "releases").mkdir(parents=True)
    for name in notes:
        (root / "docs" / "releases" / f"{name}.md").write_text(NOTES, encoding="utf-8")
    return root


def write_notes(root: Path, text: str) -> None:
    (root / "docs" / "releases" / f"{VERSION}.md").write_text(text, encoding="utf-8")


def run_check(root: Path, tag: str) -> int:
    return check_release.main([tag, "--root", str(root)])


def test_matching_tag_passes(tmp_path, capsys):
    make_project(tmp_path)

    assert run_check(tmp_path, f"v{VERSION}") == 0
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("tag", [f"v{VERSION}", VERSION])
def test_the_v_prefix_is_optional(tmp_path, tag):
    make_project(tmp_path)

    assert run_check(tmp_path, tag) == 0


def test_tag_that_differs_from_the_pyproject_version_fails(tmp_path, capsys):
    make_project(tmp_path, version="0.1.0", notes=("0.1.0", "0.2.0"))

    assert run_check(tmp_path, "v0.2.0") == FAILURE_EXIT_CODE
    message = capsys.readouterr().err
    assert "0.2.0" in message
    assert "pyproject.toml says 0.1.0" in message


def test_missing_release_notes_fail(tmp_path, capsys):
    make_project(tmp_path, notes=())

    assert run_check(tmp_path, f"v{VERSION}") == FAILURE_EXIT_CODE
    assert f"docs/releases/{VERSION}.md" in capsys.readouterr().err


@pytest.mark.parametrize(
    "line",
    [
        "Release date: [KANIT GEREK: yayın tarihi].",
        "Release date: 7 December 2026. Fixed [...] in the report.",
        "Release date: 7 December 2026. Fixed […] in the report.",
        "Release date: 7 December 2026. [TODO: list the fixes]",
    ],
)
def test_notes_with_a_placeholder_fail(tmp_path, capsys, line):
    make_project(tmp_path)
    write_notes(tmp_path, f"# Notes\n\n{line}\n")

    assert run_check(tmp_path, f"v{VERSION}") == FAILURE_EXIT_CODE
    assert "placeholder" in capsys.readouterr().err


@pytest.mark.parametrize(
    "notes",
    ["# Notes\n\nThe first release.\n", "# Notes\n\nRelease date: soon.\n"],
)
def test_notes_without_a_release_date_fail(tmp_path, capsys, notes):
    make_project(tmp_path)
    write_notes(tmp_path, notes)

    assert run_check(tmp_path, f"v{VERSION}") == FAILURE_EXIT_CODE
    assert "Release date:" in capsys.readouterr().err


def test_notes_with_links_and_a_prompt_in_brackets_pass(tmp_path):
    make_project(tmp_path)
    write_notes(
        tmp_path,
        "# Notes\n\nRelease date: 7 December 2026.\n\n"
        "`skeptic init` asks `Seal anyway? [y/N]`; see [SECURITY.md](../../SECURITY.md).\n",
    )

    assert run_check(tmp_path, f"v{VERSION}") == 0


@pytest.mark.parametrize("version", ["0.1.0.dev0", "0.1.0rc1", "0.1"])
def test_only_final_release_versions_are_accepted(tmp_path, capsys, version):
    # Tag, pyproject and notes all agree, so only the version form can fail.
    make_project(tmp_path, version=version, notes=(version,))

    assert run_check(tmp_path, f"v{version}") == FAILURE_EXIT_CODE
    assert "not a final release version" in capsys.readouterr().err


def test_pyproject_without_a_version_fails(tmp_path, capsys):
    make_project(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")

    assert run_check(tmp_path, f"v{VERSION}") == FAILURE_EXIT_CODE
    assert "project.version" in capsys.readouterr().err


def test_missing_pyproject_fails(tmp_path, capsys):
    assert run_check(tmp_path, f"v{VERSION}") == FAILURE_EXIT_CODE
    assert "pyproject.toml" in capsys.readouterr().err


def test_the_script_runs_the_way_the_workflow_runs_it(tmp_path):
    make_project(tmp_path)

    result = subprocess.run(
        [sys.executable, str(SCRIPT), f"v{VERSION}", "--root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert (result.returncode, result.stderr) == (0, "")
    assert VERSION in result.stdout


def jobs_of_workflow() -> dict[str, str]:
    """The text of each job in release.yml, by job name."""
    jobs_block = WORKFLOW.read_text(encoding="utf-8").split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([\w-]+):\n", jobs_block, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def test_the_workflow_is_triggered_only_by_version_tags():
    text = WORKFLOW.read_text(encoding="utf-8")

    on_block = text.split("\npermissions:", 1)[0]
    assert re.search(r'tags:\s*\["v\*"\]', on_block)
    assert "branches" not in on_block
    assert "pull_request" not in on_block


def test_the_workflow_reads_only_unless_a_job_asks_for_more():
    text = WORKFLOW.read_text(encoding="utf-8")

    top_level = text.split("\njobs:\n", 1)[0]
    assert re.search(r"^permissions:\n  contents: read\n", top_level, flags=re.MULTILINE)


def test_only_the_publish_jobs_may_mint_an_id_token():
    with_token = {name for name, body in jobs_of_workflow().items() if "id-token: write" in body}

    assert with_token == {"publish-testpypi", "publish-pypi"}


def test_only_the_github_release_job_may_write_contents():
    with_write = {name for name, body in jobs_of_workflow().items() if "contents: write" in body}

    assert with_write == {"github-release"}


def test_every_checkout_drops_the_git_credentials():
    text = WORKFLOW.read_text(encoding="utf-8")

    checkouts = text.count("actions/checkout@")
    assert checkouts >= 1
    assert text.count("persist-credentials: false") == checkouts


def test_the_workflow_uses_no_stored_secret():
    secrets = re.findall(r"secrets\.(\w+)", WORKFLOW.read_text(encoding="utf-8"))

    assert set(secrets) <= {"GITHUB_TOKEN"}


def test_the_tag_reaches_the_check_through_the_environment_not_the_shell_line():
    text = WORKFLOW.read_text(encoding="utf-8")

    # An expression may only be the value of a key (env, with, name), never part of a command.
    expression_lines = [line for line in text.splitlines() if "${{" in line]
    assert expression_lines
    assert all(re.match(r"\s+(?!run:)[\w-]+: ", line) for line in expression_lines)
    assert 'python scripts/check_release.py "$TAG"' in text


def test_the_first_publish_goes_to_testpypi_and_the_second_waits_for_it():
    jobs = jobs_of_workflow()

    assert "https://test.pypi.org/legacy/" in jobs["publish-testpypi"]
    assert "needs: publish-testpypi" in jobs["publish-pypi"]
    assert "environment:" in jobs["publish-pypi"]
    assert "name: pypi" in jobs["publish-pypi"]
    assert "needs: publish-pypi" in jobs["github-release"]
    # Published at once with the full notes, never left as a draft.
    assert "--draft" not in jobs["github-release"]
    assert "--notes-file" in jobs["github-release"]


def test_nothing_is_built_before_the_tests_pass():
    jobs = jobs_of_workflow()

    assert "python -m pytest" in jobs["test"]
    assert "needs: [check, test]" in jobs["build"]


def test_the_release_tests_install_the_parquet_extra_so_none_are_skipped():
    assert 'pip install -e ".[dev,parquet]"' in jobs_of_workflow()["test"]
