#!/usr/bin/env python3
"""Check that the tests reach Pipecat only through its public API.

Usage::

    python scripts/check-test-private-access.py           # check
    python scripts/check-test-private-access.py --update  # shrink the baseline

A test that reads private state or patches private methods checks how the code
works rather than what it does, and breaks when the internals change. So a test
reads and sets state through public classes, methods, events and frames. This
flags, in every file under ``tests/``:

- an attribute with a single leading underscore read or set on anything but
  ``self``, ``cls`` or ``super()``, such as ``service._client``;
- the same name given as a string to ``patch.object()``, ``setattr()``,
  ``getattr()``, ``hasattr()`` or ``delattr()``;
- a ``patch()`` target under ``pipecat`` with a private part, such as
  ``"pipecat.services.foo.FooService._connect"``;
- a private name or module imported from ``pipecat``.

A name the test file defines itself, as a function, class, variable or an
attribute it sets on ``self`` or ``cls``, belongs to the test and isn't flagged.

Existing accesses are listed in ``scripts/test-private-access-baseline.txt``, as
a count per file and name. The check fails when a file uses a private name more
often than the baseline allows, and when the baseline allows more than the file
uses, so it shrinks as tests are fixed. ``--update`` lowers the baseline to the
current counts, and never raises it or adds to it, so a renamed test file needs
its baseline lines renamed by hand. Exits 1 and lists what to fix.
"""

import argparse
import ast
import sys
import warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
BASELINE = ROOT / "scripts" / "test-private-access-baseline.txt"

NAMED_ATTRIBUTE_CALLS = {"object", "setattr", "getattr", "hasattr", "delattr"}


def is_private(name: str) -> bool:
    """Whether a name has a single leading underscore (a dunder name is public)."""
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def local_names(tree: ast.Module) -> set[str]:
    """The names a test file defines itself."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Store)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("self", "cls")
        ):
            names.add(node.attr)
    return names


def is_own(node: ast.expr) -> bool:
    """Whether an attribute is read on the test's own object: self, cls or super()."""
    if isinstance(node, ast.Name):
        return node.id in ("self", "cls")
    return (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "super"
    )


def string_argument(call: ast.Call, index: int) -> str | None:
    """The call's positional argument at index, if it is a string literal."""
    if len(call.args) > index:
        arg = call.args[index]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return arg.value
    return None


def call_name(call: ast.Call) -> str | None:
    """The called function's name: ``patch`` for both ``patch()`` and ``mock.patch()``."""
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def private_accesses(tree: ast.Module) -> list[tuple[int, str]]:
    """The line and private name of every access the rule flags in a test file."""
    own = local_names(tree)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if is_private(node.attr) and not is_own(node.value) and node.attr not in own:
                found.append((node.lineno, node.attr))
        elif isinstance(node, ast.Call):
            name = call_name(node)
            if name in NAMED_ATTRIBUTE_CALLS:
                attr = string_argument(node, 1)
                if attr and is_private(attr) and attr not in own:
                    found.append((node.lineno, attr))
            elif name == "patch":
                target = string_argument(node, 0)
                if target and target.split(".")[0] == "pipecat":
                    found.extend((node.lineno, p) for p in target.split(".") if is_private(p))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "pipecat":
                    found.extend((node.lineno, p) for p in parts if is_private(p))
        elif isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            if parts[0] == "pipecat":
                found.extend((node.lineno, p) for p in parts if is_private(p))
                found.extend((node.lineno, a.name) for a in node.names if is_private(a.name))
    return found


def scan() -> dict[str, list[tuple[int, str]]]:
    """Every test file's flagged accesses, keyed by its path from the repo root."""
    result = {}
    for path in sorted(TESTS.rglob("*.py")):
        with warnings.catch_warnings():
            # A test's own invalid escape sequence isn't this check's concern.
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        accesses = private_accesses(tree)
        if accesses:
            result[path.relative_to(ROOT).as_posix()] = accesses
    return result


def counts(accesses: dict[str, list[tuple[int, str]]]) -> Counter[tuple[str, str]]:
    """How often each file uses each private name."""
    return Counter((path, name) for path, found in accesses.items() for _, name in found)


def read_baseline() -> Counter[tuple[str, str]]:
    """The baseline's allowed count per file and private name."""
    baseline = Counter()
    for line in BASELINE.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            path, name, count = line.split()
            baseline[(path, name)] = int(count)
    return baseline


def write_baseline(baseline: Counter[tuple[str, str]]):
    """Write the baseline, one ``path name count`` line per entry, sorted."""
    lines = [
        "# Private accesses the tests still make; see scripts/check-test-private-access.py.",
        "# Only shrinks: fix tests, then run the script with --update.",
    ]
    lines += [f"{path} {name} {count}" for (path, name), count in sorted(baseline.items())]
    BASELINE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    """Check the tests against the baseline, or shrink it, and return the exit code."""
    parser = argparse.ArgumentParser(
        description="Check that the tests reach Pipecat only through its public API."
    )
    parser.add_argument(
        "--update", action="store_true", help="lower the baseline to the current counts"
    )
    args = parser.parse_args()

    accesses = scan()
    current = counts(accesses)
    baseline = read_baseline()

    if args.update:
        lowered = {key: min(n, current[key]) for key, n in baseline.items()}
        write_baseline(Counter({key: n for key, n in lowered.items() if n}))
        baseline = read_baseline()

    new = {key for key, n in current.items() if n > baseline[key]}
    stale = {key for key, n in baseline.items() if n > current[key]}

    for path, found in accesses.items():
        for line, name in found:
            if (path, name) in new:
                print(
                    f"{path}:{line}: `{name}` is private ({current[(path, name)]} uses, the "
                    f"baseline allows {baseline[(path, name)]}); test through the public API"
                )
    for path, name in sorted(stale):
        print(
            f"{path}: `{name}` is used {current[(path, name)]} times but the baseline "
            f"allows {baseline[(path, name)]}; run {Path(__file__).relative_to(ROOT)} --update"
        )
    return 1 if new or stale else 0


if __name__ == "__main__":
    sys.exit(main())
