import pytest

from project_files import write_config_file, write_dataset
from skeptic.cli import main
from skeptic.instructions import END_MARKER, START_MARKER, InstructionsError, install_block

USER_TEXT = "# My project\r\n\r\nUse tabs.\tKeep CRLF and ünicode.\r\n"


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SKEPTIC_HOME", str(home))
    return home


@pytest.fixture
def sealed(tmp_path, home):
    workspace = tmp_path / "project"
    config_path = write_config_file(workspace, write_dataset(tmp_path / "raw" / "data.csv"))
    assert main(["init", "--config", str(config_path)]) == 0
    return workspace, config_path


def test_instructions_create_both_files_and_list_them(sealed, capsys):
    workspace, config_path = sealed
    capsys.readouterr()

    exit_code = main(["instructions", "--config", str(config_path)])

    assert exit_code == 0
    output = capsys.readouterr().out
    for name in ("AGENTS.md", "CLAUDE.md"):
        text = (workspace / name).read_bytes().decode("utf-8")
        assert text.startswith(START_MARKER)
        assert text.endswith(END_MARKER + "\n")
        assert "\r" not in text
        assert str(workspace / name) in output


def test_block_tells_the_agent_the_rules_without_the_dataset_path(sealed, tmp_path):
    workspace, config_path = sealed

    main(["instructions", "--config", str(config_path), "--target", "agents"])

    text = (workspace / "AGENTS.md").read_text(encoding="utf-8")
    assert "skeptic eval --seed" in text
    assert "skeptic verify" in text
    assert ".skeptic/" in text
    assert "raw dataset outside this folder" in text
    assert "data.csv" not in text
    assert str(tmp_path) not in text
    assert not (workspace / "CLAUDE.md").exists()


def test_target_claude_writes_only_claude_md(sealed):
    workspace, config_path = sealed

    assert main(["instructions", "--config", str(config_path), "--target", "claude"]) == 0

    assert (workspace / "CLAUDE.md").exists()
    assert not (workspace / "AGENTS.md").exists()


def test_user_text_is_kept_byte_for_byte_and_a_second_run_changes_nothing(sealed, capsys):
    workspace, config_path = sealed
    agents = workspace / "AGENTS.md"
    agents.write_bytes(USER_TEXT.encode("utf-8"))
    command = ["instructions", "--config", str(config_path), "--target", "agents"]

    assert main(command) == 0
    first = agents.read_bytes()
    first_state = agents.stat().st_mtime_ns
    capsys.readouterr()
    assert main(command) == 0

    assert first.startswith(USER_TEXT.encode("utf-8"))
    assert first.count(START_MARKER.encode()) == 1
    assert first.count(END_MARKER.encode()) == 1
    assert agents.read_bytes() == first
    assert agents.stat().st_mtime_ns == first_state
    assert "unchanged" in capsys.readouterr().out


def test_only_the_block_is_replaced_when_it_is_out_of_date(tmp_path):
    path = tmp_path / "AGENTS.md"
    before, after = "intro\n\n", "\n## Later notes\nkeep me\n"
    path.write_text(
        f"{before}{START_MARKER}\nold rules\n{END_MARKER}{after}", encoding="utf-8", newline=""
    )

    assert install_block(path) is True

    text = path.read_text(encoding="utf-8", newline="")
    assert text.startswith(before + START_MARKER)
    assert text.endswith(END_MARKER + after)
    assert "old rules" not in text
    assert install_block(path) is False


def test_text_without_a_final_newline_gets_one_before_the_block(tmp_path):
    path = tmp_path / "AGENTS.md"
    path.write_bytes(b"no newline at the end")

    install_block(path)

    assert path.read_bytes().startswith(b"no newline at the end\n\n" + START_MARKER.encode())


@pytest.mark.parametrize(
    "text",
    [f"{START_MARKER}\nno end\n", f"{END_MARKER}\n{START_MARKER}\n", f"{START_MARKER}\n" * 2],
)
def test_damaged_or_repeated_blocks_are_refused_and_left_alone(tmp_path, text):
    path = tmp_path / "AGENTS.md"
    path.write_text(text, encoding="utf-8", newline="")

    with pytest.raises(InstructionsError, match="Skeptic block"):
        install_block(path)

    assert path.read_text(encoding="utf-8", newline="") == text


def test_unsealed_workspace_is_refused(tmp_path, home, capsys):
    workspace = tmp_path / "project"
    config_path = write_config_file(workspace, write_dataset(tmp_path / "raw" / "data.csv"))

    exit_code = main(["instructions", "--config", str(config_path)])

    assert exit_code == 1
    assert "not sealed" in capsys.readouterr().err
    assert not (workspace / "AGENTS.md").exists()
    assert not (workspace / "CLAUDE.md").exists()
