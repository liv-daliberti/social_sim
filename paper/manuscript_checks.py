"""Read the active manuscript and check table values without depending on prose."""

from __future__ import annotations

import re
from pathlib import Path


def without_comments(source: str) -> str:
    lines = []
    for line in source.splitlines():
        for i, char in enumerate(line):
            if char != "%":
                continue
            slashes = len(line[:i]) - len(line[:i].rstrip("\\"))
            if slashes % 2 == 0:
                line = line[:i]
                break
        lines.append(line)
    return "\n".join(lines)


def active_source(path: Path, stack: tuple[Path, ...] = ()) -> str:
    path = path.resolve()
    if path in stack:
        raise ValueError(f"Recursive LaTeX input: {path.name}")
    source = without_comments(path.read_text(encoding="utf-8"))

    def include(match):
        child = path.parent / match.group(1)
        if not child.suffix:
            child = child.with_suffix(".tex")
        return active_source(child, (*stack, path))

    return re.sub(r"\\(?:input|include)\{([^{}]+)\}", include, source)


def compact(source: str) -> str:
    source = without_comments(source)
    source = source.replace("–", "--").replace("−", "-").replace("~", " ")
    return " ".join(source.split())


def table_source(source: str, label: str) -> str:
    source = without_comments(source)
    anchor = source.index(r"\label{" + label + "}")
    start = source.index(r"\begin{tabular", anchor)
    end = source.index(r"\end{tabular", start)
    return source[start:end]


def row_values(table: str, label: str) -> list[float]:
    rows = [
        line for line in table.splitlines() if line.strip().startswith(label + " &")
    ]
    if len(rows) != 1:
        raise AssertionError(f"Expected one row for {label}, found {len(rows)}")
    cells = rows[0].split("&")[1:]
    return [
        float(value) for value in re.findall(r"[-+]?(?:\d*\.\d+|\d+)", " ".join(cells))
    ]


def assert_rounded_values(
    observed: list[float], expected: list[float], digits: int
) -> None:
    assert len(observed) == len(expected), (observed, expected)
    for actual, value in zip(observed, expected):
        assert abs(actual - round(value, digits)) < 10 ** (-digits - 2), (actual, value)
