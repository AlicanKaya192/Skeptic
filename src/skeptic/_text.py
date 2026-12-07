"""Small helpers for the English that Skeptic prints."""


def counted(count: int, noun: str) -> str:
    """``1 file``, ``2 files``: the count with the noun in the matching number."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"
