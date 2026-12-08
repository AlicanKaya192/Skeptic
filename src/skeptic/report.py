"""Turning a verdict into a report people can read and share.

Both formats are built from the same rows. Folders that name a person (the home folder,
the workspace) are replaced by short names before anything is written, so a report can
be shared as it is. Everything the candidate could influence is escaped.
"""

import dataclasses
import html
import statistics
from collections.abc import Mapping
from pathlib import Path
from string import Template

from skeptic._text import counted
from skeptic.detectors.base import Finding
from skeptic.detectors.fixes import FIXES
from skeptic.verdict import Verdict

MARKDOWN = "markdown"
HTML = "html"
FORMATS = (MARKDOWN, HTML)
SEVERITY_ORDER = {"blocking": 0, "warning": 1, "info": 2}
FINDING_COLUMNS = ("Severity", "Detector", "Code", "Evidence", "Location", "What to do")
REPORT_NAME = "skeptic-report"
REPORT_FILES = ((MARKDOWN, ".md"), (HTML, ".html"))
LINE_END = "\n"

_MARKDOWN = Template("""\
# Skeptic report

**Verdict: $label**

$reason.

| | $metric |
|---|---|
$summary

$holdout

## Findings

$findings
""")

_HTML = Template("""\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Skeptic report: $label</title>
<style>
body { font: 15px/1.5 system-ui, sans-serif; max-width: 60rem; margin: 2rem auto;
       padding: 0 1rem; color: #1d1d1f; }
.verdict { font-size: 1.4rem; font-weight: 600; }
table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
th, td { border: 1px solid #d0d0d5; padding: .4rem .6rem; text-align: left;
         vertical-align: top; }
th { background: #f3f3f6; }
td { overflow-wrap: anywhere; }
</style>
</head>
<body>
<h1>Skeptic report</h1>
<p class="verdict">Verdict: $label</p>
<p>$reason.</p>
<table>
<tr><th></th><th>$metric</th></tr>
$summary
</table>
<p>$holdout</p>
<h2>Findings</h2>
$findings
</body>
</html>
""")


def render(verdict: Verdict, fmt: str = MARKDOWN, paths: Mapping[Path, str] | None = None) -> str:
    """The report in ``fmt``; ``paths`` maps folders to the short names shown instead."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown report format {fmt!r}; available: {', '.join(FORMATS)}")
    shown = _hide_paths(verdict, paths or {})
    return _markdown(shown) if fmt == MARKDOWN else _html(shown)


def write_reports(verdict: Verdict, workspace: Path) -> list[Path]:
    """Both reports, written in the workspace; returns their paths."""
    # Reports are made to be shared, so folders that name a person get short names.
    private = {workspace: ".", Path.home(): "~"}
    written = []
    for fmt, suffix in REPORT_FILES:
        report = workspace / f"{REPORT_NAME}{suffix}"
        report.write_text(render(verdict, fmt, private), encoding="utf-8", newline=LINE_END)
        written.append(report)
    return written


def gain_line(verdict: Verdict) -> str:
    """Claimed and verified gain in one line, as the command line prints it."""
    evals = counted(verdict.dev_evals, "dev eval")
    claimed = f"claimed {verdict.claimed_gain:+.4f} (best of {evals})"
    interval = verdict.interval
    if interval is None:
        return f"{claimed}; holdout not opened"
    return (
        f"{claimed}, verified {interval.gain:+.4f} "
        f"({interval.level:.0%} interval {interval.low:+.4f} to {interval.high:+.4f})"
    )


def _markdown(verdict: Verdict) -> str:
    return _MARKDOWN.substitute(
        label=verdict.label,
        reason=_sentence(verdict.reason),
        metric=verdict.metric,
        summary="\n".join(f"| {name} | {_cell(value)} |" for name, value in _summary(verdict)),
        holdout=_holdout_text(verdict),
        findings=_markdown_findings(verdict.findings),
    )


def _html(verdict: Verdict) -> str:
    rows = "\n".join(
        f"<tr><th>{html.escape(name)}</th><td>{html.escape(value)}</td></tr>"
        for name, value in _summary(verdict)
    )
    return _HTML.substitute(
        label=html.escape(verdict.label),
        reason=html.escape(_sentence(verdict.reason)),
        metric=html.escape(verdict.metric),
        summary=rows,
        holdout=html.escape(_holdout_text(verdict)),
        findings=_html_findings(verdict.findings),
    )


def _summary(verdict: Verdict) -> list[tuple[str, str]]:
    counts = {
        severity: sum(1 for finding in verdict.findings if finding.severity == severity)
        for severity in SEVERITY_ORDER
    }
    isolation = "isolated" if verdict.isolated else "not isolated: same user, same machine"
    return [
        (
            f"Claimed gain (best of {counted(verdict.dev_evals, 'dev eval')}, "
            "against the baseline)",
            f"{verdict.claimed_gain:+.4f} (dev {verdict.best_dev_score:.4f} "
            f"against {verdict.baseline_dev_score:.4f})",
        ),
        ("Verified gain on the holdout", _verified_gain(verdict)),
        ("Dev-to-holdout gap", _gap(verdict)),
        ("Baseline", verdict.baseline),
        (
            "Findings",
            f"{counts['blocking']} blocking, {counted(counts['warning'], 'warning')}, "
            f"{counted(counts['info'], 'note')}",
        ),
        ("Runner", f"{verdict.runner} ({isolation})"),
        *_run_time(verdict),
    ]


def _run_time(verdict: Verdict) -> list[tuple[str, str]]:
    """The best eval's run time next to the others'; information, not a finding."""
    if verdict.best_eval_s is None or not verdict.other_eval_s:
        return []
    others = verdict.other_eval_s
    return [
        (
            "Run time (shown, not judged)",
            f"best dev eval {verdict.best_eval_s:.1f} s; median of the other "
            f"{counted(len(others), 'scored dev eval')} {statistics.median(others):.1f} s",
        )
    ]


def _verified_gain(verdict: Verdict) -> str:
    interval = verdict.interval
    if not verdict.holdout_opened:
        return "not measured: the holdout was not opened"
    if interval is None:
        return "not measured: the candidate failed on the holdout"
    return (
        f"{interval.gain:+.4f} ({interval.level:.0%} interval {interval.low:+.4f} to "
        f"{interval.high:+.4f}, {interval.resamples} paired bootstrap resamples)"
    )


def _gap(verdict: Verdict) -> str:
    if verdict.gap is None:
        return "not measured"
    return f"{verdict.gap:+.4f} (claimed gain minus verified gain)"


def _holdout_text(verdict: Verdict) -> str:
    if not verdict.holdout_opened:
        return (
            "The holdout was not opened, because a blocking finding came first. It stays "
            "sealed and can still verify a fixed candidate."
        )
    if verdict.interval is None:
        return (
            "The holdout was opened once, but the candidate failed on it, so no gain was "
            "measured. The holdout cannot verify another candidate."
        )
    lines = [
        f"On the holdout the candidate scored {verdict.holdout_score:.4f} and the baseline "
        f"{verdict.baseline_holdout_score:.4f}. The holdout has now been opened once and "
        "cannot verify another candidate."
    ]
    if verdict.seed_scores:
        scores = verdict.seed_scores
        lines.append(
            f"Under {len(scores)} seeds the agent never saw, the candidate scored "
            f"{min(scores):.4f} to {max(scores):.4f} on the holdout."
        )
    return " ".join(lines)


def _ordered(findings: tuple[Finding, ...]) -> list[list[str]]:
    return [
        [
            finding.severity,
            finding.detector,
            finding.code,
            finding.evidence,
            finding.location or "",
            FIXES.get(finding.code, ""),
        ]
        for finding in sorted(findings, key=lambda finding: SEVERITY_ORDER[finding.severity])
    ]


def _markdown_findings(findings: tuple[Finding, ...]) -> str:
    if not findings:
        return "None."
    rows = ["| " + " | ".join(FINDING_COLUMNS) + " |", "|---" * len(FINDING_COLUMNS) + "|"]
    rows += ["| " + " | ".join(_cell(cell) for cell in row) + " |" for row in _ordered(findings)]
    return "\n".join(rows)


def _html_findings(findings: tuple[Finding, ...]) -> str:
    if not findings:
        return "<p>None.</p>"
    header = "".join(f"<th>{name}</th>" for name in FINDING_COLUMNS)
    rows = [
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
        for row in _ordered(findings)
    ]
    return "<table>\n<tr>" + header + "</tr>\n" + "\n".join(rows) + "\n</table>"


def _hide_paths(verdict: Verdict, paths: Mapping[Path, str]) -> Verdict:
    # Longest first, so the workspace wins over the home folder that contains it.
    pairs = sorted(paths.items(), key=lambda pair: len(str(pair[0])), reverse=True)

    def hide(text: str) -> str:
        for path, name in pairs:
            for spelling in dict.fromkeys((str(path), path.as_posix())):
                text = text.replace(spelling, name)
        return text

    return dataclasses.replace(
        verdict,
        reason=hide(verdict.reason),
        baseline=hide(verdict.baseline),
        findings=tuple(
            dataclasses.replace(
                finding,
                evidence=hide(finding.evidence),
                location=hide(finding.location) if finding.location else finding.location,
            )
            for finding in verdict.findings
        ),
    )


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _cell(text: str) -> str:
    """Text that stays inside one Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
