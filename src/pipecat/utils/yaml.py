#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""YAML loading helpers shared across Pipecat's YAML-based configuration.

The main helper is :func:`include_loader`, which builds a loader class that
understands an ``!include <relative-path>`` tag so a document can pull in
other files::

    judge: !include judge_audio.yaml
    task_messages: !include prompts/greeting.yaml

A path resolves relative to the file that names it, so an included file's own
includes resolve against its directory. A loader may also be given a search
path: directories tried in order when the path does not exist beside the file,
so documents kept in different places can include the same shared files. Paths
are not confined to any of these directories; ``..`` and absolute paths reach
anywhere the process can read. Use these loaders only on trusted documents.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml


def add_include_constructor(
    loader_class: type[yaml.SafeLoader], base_dir: Path, search_path: Sequence[Path] = ()
) -> None:
    """Register an ``!include <relative-path>`` constructor on ``loader_class``.

    Paths resolve against ``base_dir`` and may reach outside it; a path that
    does not exist there resolves against each directory of ``search_path`` in
    turn, the first that has it winning. An included
    file loads with a subclass of the loading class whose own includes resolve
    against that file's directory, so a fragment's includes work wherever the
    fragment is included from, and scalars and constructors get the same
    treatment as in the top-level document. A file that includes itself,
    directly or through the files it includes, is an error.

    This mutates ``loader_class``. Register on a private subclass rather than
    on ``yaml.SafeLoader`` itself so the constructor has no global side
    effects; :func:`include_loader` does that for you.

    Args:
        loader_class: The loader class to register the constructor on.
        base_dir: Directory that ``!include`` paths resolve against.
        search_path: Directories tried in order when a path does not exist
            under ``base_dir``. Included files search the same directories.

    Raises:
        FileNotFoundError: When loading, if an included path exists neither
            under ``base_dir`` nor under any ``search_path`` directory.
    """

    def _include(loader: yaml.SafeLoader, node: yaml.Node) -> Any:
        if not isinstance(node, yaml.ScalarNode):
            raise yaml.constructor.ConstructorError(
                None, None, "!include expects a file path", node.start_mark
            )
        include_path = _find_include(str(loader.construct_scalar(node)), base_dir, search_path)
        # The files being loaded on the way to this one. A file among them
        # that is included again would include itself without end.
        including: tuple[Path, ...] = getattr(loader, "_including", ())
        resolved = include_path.resolve()
        if resolved in including:
            chain = " -> ".join(str(p) for p in (*including, resolved))
            raise yaml.constructor.ConstructorError(
                None, None, f"!include cycle: {chain}", node.start_mark
            )
        included_loader = include_loader(
            include_path.parent, base=type(loader), search_path=search_path
        )
        included_loader._including = (*including, resolved)  # type: ignore[attr-defined]
        with include_path.open(encoding="utf-8") as f:
            return yaml.load(f, included_loader)

    loader_class.add_constructor("!include", _include)


def _find_include(name: str, base_dir: Path, search_path: Sequence[Path]) -> Path:
    """The file an ``!include`` names: beside the including file, else on the search path."""
    candidates = [base_dir / name, *(Path(d) / name for d in search_path)]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    if not search_path:
        return candidates[0]  # opening it raises the usual FileNotFoundError
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"!include {name}: not found (tried {tried})")


def include_loader(
    base_dir: Path,
    base: type[yaml.SafeLoader] = yaml.SafeLoader,
    search_path: Sequence[Path] = (),
) -> type[yaml.SafeLoader]:
    """Build a loader class that resolves ``!include`` relative to ``base_dir``.

    Returns a fresh subclass of ``base`` with the include constructor
    registered, so ``base`` itself is left untouched.

    Args:
        base_dir: Directory that the document's ``!include`` paths resolve
            against, typically the directory of the document being loaded. An
            included file's own includes resolve against its directory.
        base: Loader class to subclass. Defaults to ``yaml.SafeLoader``; pass a
            custom SafeLoader subclass to keep its resolvers and constructors.
        search_path: Directories an ``!include`` path is tried against, in
            order, when it does not exist under ``base_dir``.

    Returns:
        A loader class to pass as the ``Loader`` argument of ``yaml.load``.

    Example::

        with path.open() as f:
            data = yaml.load(f, include_loader(path.parent))
    """

    class _IncludeLoader(base):  # type: ignore[valid-type,misc]
        pass

    add_include_constructor(_IncludeLoader, base_dir, tuple(search_path))
    return _IncludeLoader
