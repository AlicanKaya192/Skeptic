import pytest

from skeptic._text import share


@pytest.mark.parametrize(
    ("part", "text"),
    [
        (0.0, "0%"),
        (0.001, "under 1%"),
        (0.0099, "under 1%"),
        (0.01, "1%"),
        (0.125, "12%"),
        (1.0, "100%"),
    ],
)
def test_a_share_above_zero_never_reads_as_zero(part, text):
    assert share(part) == text
