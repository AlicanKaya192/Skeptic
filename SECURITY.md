# Security policy

## Reporting a vulnerability

Please report it privately, through GitHub's private vulnerability reporting (Security
Advisories): open the repository's **Security** tab and choose **Report a vulnerability**, or
go straight to
<https://github.com/AlicanKaya192/Skeptic/security/advisories/new>.

Please do not open a public issue or pull request for a vulnerability. Say which version you
tested, what you did, what you expected and what happened. A short script that shows it is the
most useful thing you can attach.

Reports are handled by one maintainer on a best-effort basis; no response time is promised.

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | yes |
| older | no |

## What Skeptic protects, and what it does not

Skeptic is a verifier, not a sandbox. In short (the full text is in the README, under
[Threat model and limits](README.md#threat-model-and-limits)):

- It keeps the dev labels and the holdout encrypted in a per-user folder outside the workspace
  and chains every event in a ledger, so edits to the stored files and the ledger show.
- The local runner runs the candidate as you, on your machine. Whoever can read the keys,
  an agent running as you included, can decrypt the holdout and forge the chain. That runner
  reaches at most `verified (not isolated)`.
- Only `skeptic verify --runner docker` runs the candidate where it cannot reach the raw data,
  the keys or the sealed files.
- The detectors catch common shortcuts. An agent that targets Skeptic on purpose cannot be
  fully stopped, and a clean report is not proof of honesty.

Behaviour the README already lists as a limit is not a vulnerability. These are in scope:

- a way for the candidate to read the holdout, the dev labels or the keys when it runs under
  the Docker runner;
- a way to open the holdout twice, or to change the sealed data, the baseline or the ledger
  without Skeptic noticing;
- a verdict that says `verified` when a blocking finding exists;
- a path-handling flaw that writes outside the workspace or the Skeptic home.
