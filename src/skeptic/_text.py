"""Small helpers for the English that Skeptic prints."""


def counted(count: int, noun: str) -> str:
    """``1 file``, ``2 files``: the count with the noun in the matching number."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def share(part: float) -> str:
    """``12%``; a share above zero but below 1% reads ``under 1%``, never ``0%``."""
    return "under 1%" if 0 < part < 0.01 else f"{part:.0%}"
