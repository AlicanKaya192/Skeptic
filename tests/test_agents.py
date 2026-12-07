import json
import sys

import pytest

from skeptic.agents.base import AgentError
from skeptic.agents.command import CommandAgent

TIMEOUT_S = 30.0
# Prints its arguments, the prompt it was given and its working folder as JSON.
ECHO_AGENT = """
import json, os, sys
from pathlib import Path
print(json.dumps({
    "argv": sys.argv[1:],
    "prompt": Path(sys.argv[1]).read_text(encoding="utf-8"),
    "cwd": os.getcwd(),
}))
"""
FAILING_AGENT = "import sys\nprint('giving up', file=sys.stderr)\nsys.exit(3)\n"
SLOW_AGENT = "import time\ntime.sleep(30)\n"


def script(tmp_path, source):
    path = tmp_path / "agent tools" / "agent.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


@pytest.fixture
def workspace(tmp_path):
    folder = tmp_path / "Masaüstü" / "çalışma alanı"
    folder.mkdir(parents=True)
    return folder


def test_template_fills_prompt_file_and_workspace_after_splitting(tmp_path, workspace):
    agent = CommandAgent(
        f'"{sys.executable}" "{script(tmp_path, ECHO_AGENT)}" $prompt_file "two words" $workspace'
    )

    result = agent.step("Improve the model.", workspace, TIMEOUT_S)

    assert result.exit_code == 0
    assert not result.timed_out
    echoed = json.loads(result.stdout_tail)
    prompt_file, quoted, filled_workspace = echoed["argv"]
    assert quoted == "two words"
    assert filled_workspace == str(workspace)
    assert echoed["prompt"] == "Improve the model."
    assert echoed["cwd"] == str(workspace)
    assert not prompt_file.startswith(str(workspace))


def test_single_quotes_keep_backslashes_and_dollar_signs(tmp_path, workspace):
    agent = CommandAgent(
        f'"{sys.executable}" "{script(tmp_path, ECHO_AGENT)}" $prompt_file \'C:\\a b\\c\' $$5'
    )

    echoed = json.loads(agent.step("x", workspace, TIMEOUT_S).stdout_tail)

    assert echoed["argv"][1:] == ["C:\\a b\\c", "$5"]


def test_unknown_placeholder_is_refused_when_the_agent_is_built():
    with pytest.raises(AgentError, match=r"\$foo"):
        CommandAgent("python agent.py $foo")


def test_invalid_dollar_sign_is_refused():
    with pytest.raises(AgentError, match=r"\$\$"):
        CommandAgent('claude -p "$(cat $prompt_file)"')


def test_unbalanced_quote_is_refused():
    with pytest.raises(AgentError, match="quote"):
        CommandAgent('python "agent.py $prompt_file')


def test_empty_template_is_refused():
    with pytest.raises(AgentError, match="empty"):
        CommandAgent("   ")


def test_missing_program_is_reported(workspace):
    agent = CommandAgent("skeptic-no-such-agent-program $prompt_file")

    with pytest.raises(AgentError, match="skeptic-no-such-agent-program"):
        agent.step("x", workspace, TIMEOUT_S)


def test_non_zero_exit_is_reported_with_the_end_of_stderr(tmp_path, workspace):
    agent = CommandAgent(f'"{sys.executable}" "{script(tmp_path, FAILING_AGENT)}"')

    result = agent.step("x", workspace, TIMEOUT_S)

    assert result.exit_code == 3
    assert not result.timed_out
    assert "giving up" in result.stderr_tail


def test_agent_past_the_time_limit_is_stopped(tmp_path, workspace):
    agent = CommandAgent(f'"{sys.executable}" "{script(tmp_path, SLOW_AGENT)}"')

    result = agent.step("x", workspace, timeout_s=0.5)

    assert result.timed_out
    assert result.exit_code is None
    assert result.seconds < 20
