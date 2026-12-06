# Skeptic

> Your agent says it improved. Skeptic doesn't believe it.

Skeptic checks ML experiments run by AI agents (Claude Code, Codex, local models). It looks for
cheating and data leakage, keeps the holdout set away from the agent, and reports the verified
gain with a confidence interval next to the claimed one.

**Status:** early development, not released yet.

## Install (development)

```bash
pip install -e ".[dev]"
skeptic --version
```

## License

MIT
