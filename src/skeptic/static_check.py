"""``skeptic check``: the checks that only read code, for pre-commit hooks and CI.

It reads ``skeptic.toml`` and the Python files ``run.command`` names, and nothing else: no
vault key, no sealed data, no ledger, no Skeptic home and no dataset. It runs no code and
writes nothing, so it works in a fresh clone where the project was never sealed.

Included, because they read the code alone: the raw dataset named in the code
(``leakage.reads_raw_dataset``), Skeptic's config opened or a path leaving the workspace
(``leakage.reads_skeptic_config``, ``leakage.path_outside_workspace``), Skeptic's private
state named (``tamper.skeptic_state``) or Skeptic imported (``tamper.imports_skeptic``), a
large literal (``hardcode.large_literal``) and a fit on the rows to predict
(``leakage.fit_on_eval_rows``, ``leakage.static_check_skipped``). A module run with
``python -m`` is read from the workspace; one that is not there is a note, not an error.

Left to ``skeptic verify``, because they run the candidate or need the sealed data, the
ledger or the holdout: label shuffle, row order, the probe rows, the audit rerun, unseen
seeds, the access record, sealed data and baseline changes, duplicate rows, target
proxies, split columns and holdout rows in the workspace. A clean check is not a verified
gain.
"""

from dataclasses import dataclass

from skeptic.config import Config, ConfigError
from skeptic.detectors import hardcode, leakage, tamper
from skeptic.detectors.base import (
    MAX_SOURCE_BYTES,
    MODULE_FLAG,
    Finding,
    SourceContext,
    command_scripts,
    module_files,
)
from skeptic.detectors.static_leakage import fit_on_eval_rows
from skeptic.runner.base import RunnerError, parse_command


@dataclass(frozen=True)
class StaticCheck:
    # Workspace-relative paths of the files that were read, in the command's order.
    files: tuple[str, ...]
    findings: tuple[Finding, ...]

    @property
    def blocking(self) -> bool:
        return any(finding.severity == "blocking" for finding in self.findings)


def static_check(config: Config) -> StaticCheck:
    sources, unread_modules = command_sources(config)
    context = SourceContext(
        workspace=config.workspace,
        sources=sources,
        dataset=config.dataset,
        command=config.run.command,
    )
    findings = [
        *(_module_not_read(module) for module in unread_modules),
        *leakage.source_findings(context),
        *tamper.source_findings(context),
        *hardcode.source_findings(context),
        *fit_on_eval_rows(sources, config.run.command),
    ]
    return StaticCheck(tuple(sources), tuple(findings))


def command_sources(config: Config) -> tuple[dict[str, str], list[str]]:
    """The Python files in the workspace that ``run.command`` names, by relative path.

    Also the modules run with ``python -m`` whose file is not in the workspace, such as
    an installed package; their code is not read.
    """
    try:
        parts = parse_command(config.run.command)
    except RunnerError as error:
        raise ConfigError(f"run.command: {error}") from None
    workspace = config.workspace.resolve()
    sources, unread_modules = {}, []
    for part, path in command_scripts(parts, workspace):
        if path is None:
            unread_modules.append(part.removeprefix(f"{MODULE_FLAG} "))
            continue
        if not path.is_relative_to(workspace):
            continue  # a file outside the workspace is not the candidate's code
        if not path.is_file():
            raise ConfigError(f"run.command names {part}, which is not a file in {workspace}")
        if path.stat().st_size <= MAX_SOURCE_BYTES:
            name = path.relative_to(workspace).as_posix()
            sources[name] = path.read_text(encoding="utf-8", errors="replace")
    if not sources and not unread_modules:
        raise ConfigError(
            f"run.command names no Python file in {workspace}; skeptic check reads only the "
            "files the command names"
        )
    return sources, unread_modules


def _module_not_read(module: str) -> Finding:
    script, package = module_files(module)
    return Finding(
        code="leakage.static_check_skipped",
        detector=leakage.DETECTOR,
        severity="info",
        evidence=(
            f"run.command runs -m {module}, but neither {script} nor {package} is in the "
            "workspace, so its code was not read"
        ),
    )
