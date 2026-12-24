#!/usr/bin/env python3
"""Show what the text transforms say in a language, for a native speaker to review.

Usage::

    uv run python scripts/show-language-readings.py it
    uv run python scripts/show-language-readings.py it --expected first_it.py more_it.py

Prints Markdown tables from ``tests/test_text_transform_language_<code>.py``: each
sentence as written and as the transforms say it now, run as the tables are made. What is
said wrong comes first, then a short set to read aloud: a sentence of each situation in
each region, and the everyday ones. The rest is an appendix.

``--expected`` names files of ``READINGS`` kept from before the language was written, or
before it was run on them. Every expected reading that was changed or removed since is
listed, so a test changed to match the code is seen.
"""

import argparse
import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.text_transform_language_helpers import (  # noqa: E402
    DEFAULT_FORMATTER,
    FULL_FORMATTER,
    SITUATIONS,
    TRANSFORMS,
    Gap,
)

# One reading: (where it is from, transform, language, written, expected, known gap or None).
Row = tuple[str, object, str, str, str, str | None]


def load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None or not path.exists():
        sys.exit(f"{path} isn't a Python file")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(module: ModuleType, code: str) -> list[Row]:
    found: list[Row] = []
    for situation, entries in getattr(module, "READINGS", {}).items():
        for entry in entries if isinstance(entries, list) else []:
            if isinstance(entry, Gap):
                language, written, spoken = entry.language, entry.written, entry.spoken
                reason = entry.reason
            else:
                (language, written, spoken), reason = entry, None
            found.append((situation, FULL_FORMATTER, language, written, spoken, reason))
    for written, by_default, in_full in getattr(module, "EVERYDAY", []):
        found.append(("everyday, by default", DEFAULT_FORMATTER, code, written, by_default, None))
        found.append(("everyday, every option", FULL_FORMATTER, code, written, in_full, None))
    for transform, cases in getattr(module, "CASES", {}).items():
        for language, written, spoken in cases:
            found.append((transform, TRANSFORMS[transform], language, written, spoken, None))
    return found


def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", "<br>")


def table(title: str, header: list[str], lines: list[list[str]]) -> None:
    if not lines:
        return
    print(f"\n## {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for line in lines:
        print("| " + " | ".join(cell(c) for c in line) + " |")


def changed(before: list[Row], after: list[Row]) -> list[list[str]]:
    now = {(place, language, written): spoken for place, _, language, written, spoken, _ in after}
    lines = []
    for place, _, language, written, spoken, _ in before:
        current = now.get((place, language, written))
        if current != spoken:
            lines.append([str(language), written, spoken, current or "(removed)", place])
    return lines


def count(lines: list[list[str]], what: str) -> None:
    print(f"- {len(lines)} {what}")


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Show what the text transforms say in a language, for review."
    )
    parser.add_argument("code", help="the language's code, such as it")
    parser.add_argument(
        "--expected", type=Path, nargs="+", default=[], help="readings from before the code"
    )
    args = parser.parse_args()
    logger.remove()

    module = load(ROOT / "tests" / f"test_text_transform_language_{args.code}.py")
    found = rows(module, args.code)
    failing, fixed, wrong, left, review, appendix = [], [], [], [], [], []
    reviewed: set[tuple[str, str]] = set()
    for place, transform, language, written, expected, reason in found:
        said = await transform(written, "*", language)  # type: ignore[operator]
        shown = said if said != written else f"{said} *(left as written)*"
        line = [str(language), written, shown]
        if reason and said == expected:
            fixed.append([*line, reason])
        elif reason:
            (left if said == written else wrong).append([*line, expected, reason])
        elif said != expected:
            failing.append([*line, expected, place])
        elif place == "everyday, every option":
            review.append([*line, "everyday", ""])
        elif place in SITUATIONS and (place, language) not in reviewed:
            reviewed.add((place, language))
            review.append([*line, place, ""])
        else:
            appendix.append([*line, place])
    before = [row for path in args.expected for row in rows(load(path), args.code)]
    changes = changed(before, found)
    skipped = [
        [situation, entries]
        for situation, entries in getattr(module, "READINGS", {}).items()
        if isinstance(entries, str)
    ]

    print(f"# What the text transforms say in `{args.code}`\n")
    count(failing, "aren't what the test expects")
    count(fixed, "are gaps that are now said right")
    count(wrong, "are known to be said wrong")
    count(left, "are left as written, and could be said")
    if args.expected:
        count(changes, "expected readings changed since they were first written")
    count(review, "to read aloud")
    header = ["Region", "Written", "Said", "Should be"]
    table("Not what the test expects", [*header, "From"], failing)
    table(
        "Said right now, so no longer a Gap", ["Region", "Written", "Said", "Gap's reason"], fixed
    )
    table("Known to be said wrong", [*header, "Why"], wrong)
    table(
        "Expected readings that changed",
        ["Region", "Written", "Expected first", "Expected now", "From"],
        changes,
    )
    table("Read these aloud", ["Region", "Written", "Said", "Situation", "OK?"], review)
    table("Left as written, and could be said", [*header, "Why"], left)
    table("Situations the language doesn't have", ["Situation", "Why"], skipped)
    table("Appendix: other readings", ["Region", "Written", "Said", "From"], appendix)


if __name__ == "__main__":
    asyncio.run(main())
