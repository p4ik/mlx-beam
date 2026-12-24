"""Text of a checkpoint on its way to a log."""

import pytest

from mlx_beam.foreign_text import one_line


@pytest.mark.parametrize(
    "text, line",
    [
        ("plain — text, 8 €", "plain — text, 8 €"),
        ("two\nlines\r\n and\ta tab", "two lines and a tab"),
        ("\x1b[31mred\x07 \u202eback\u2028end", "[31mred back end"),
        ("", ""),
        (7, "7"),
    ],
)
def test_one_line_of_what_can_be_printed(text, line):
    assert one_line(text) == line


def test_a_long_text_loses_its_middle():
    cut = one_line("start " + "x" * 5000 + " end", limit=100)
    assert cut.startswith("start x") and cut.endswith("x end")
    assert " … " in cut and len(cut) <= 103
