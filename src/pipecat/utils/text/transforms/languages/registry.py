#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The languages the transforms that write words can write."""

from collections.abc import Callable

from loguru import logger

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages.base import SpokenLanguage, TransformCategory
from pipecat.utils.text.transforms.text_transform import language_entry, to_language

_registered: dict[Language, type[SpokenLanguage]] = {}
# The classes each registration replaced, so unregistering one restores them.
_replaced: dict[Language, list[type[SpokenLanguage]]] = {}
_instances: dict[Language, SpokenLanguage] = {}
_warned: set[tuple[TransformCategory, str]] = set()


def register_language(language_class: type[SpokenLanguage]) -> type[SpokenLanguage]:
    """Make a language available to the transforms that write words.

    The class writes its :attr:`~SpokenLanguage.language` and that language's
    regions, unless a region is registered on its own. Registering a class for a
    language already registered replaces it until it is unregistered.

    Each region is checked for what the categories the class claims need (see
    :meth:`SpokenLanguage.problems`), so a missing piece fails here rather than
    when text reaches it.

    Args:
        language_class: The language.

    Returns:
        The language, so this can decorate its class.

    Raises:
        ValueError: If a region lacks something a category it claims needs.
    """
    regions = _regions(language_class.language)
    problems: dict[str, list[str]] = {}
    for region in regions:
        for problem in language_class(region).problems():
            problems.setdefault(problem, []).append(region.value)
    if problems:
        # A problem is said once, with the regions it is in unless it is in all.
        lines = [
            p if len(r) == len(regions) else f"{p} (in {', '.join(r)})" for p, r in problems.items()
        ]
        raise ValueError(f"Can't register {language_class.__name__}: {'; '.join(lines)}")
    if (current := _registered.get(language_class.language)) is not None:
        _replaced.setdefault(language_class.language, []).append(current)
    _registered[language_class.language] = language_class
    _instances.clear()
    return language_class


def _regions(language: Language) -> list[Language]:
    """A language and its regional variants (``Language.ES`` and ``Language.ES_MX``)."""
    return [r for r in Language if r is language or r.value.split("-")[0] == language.value]


def unregister_language(language_class: type[SpokenLanguage]) -> None:
    """Stop the transforms from writing a language registered with :func:`register_language`.

    The class it replaced, if any, writes the language again.

    Args:
        language_class: The language. Nothing changes if it isn't registered.
    """
    language = language_class.language
    if _registered.get(language) is not language_class:
        return
    if replaced := _replaced.get(language):
        _registered[language] = replaced.pop()
    else:
        del _registered[language]
    _instances.clear()


def registered_languages() -> tuple[type[SpokenLanguage], ...]:
    """The languages registered, in the order they were registered."""
    return tuple(_registered.values())


def spoken_language(language: Language) -> SpokenLanguage | None:
    """The language that writes text in *language*, for its region.

    A region registered on its own is written by its own class; any other region by
    its base language's.

    Args:
        language: The language of the text.

    Returns:
        The language, or ``None`` when none is registered for it.
    """
    if language in _instances:
        return _instances[language]
    language_class = language_entry(_registered, language)
    if language_class is None:
        return None
    _instances[language] = spoken = language_class(language)
    return spoken


def language_for(
    category: TransformCategory, language: Language | str | None
) -> SpokenLanguage | None:
    """Find the language to write a category of text in.

    Text whose language is unknown (``None``) is written in English. The first time
    a category is asked for in a language that doesn't write it, a warning naming
    the transform is logged.

    Args:
        category: The category the transform writes.
        language: The language of the text, or ``None`` when unknown. A language
            code is read as the :class:`Language` it names.

    Returns:
        The language, or ``None`` to leave the text unchanged.
    """
    found = to_language(language) if language is not None else Language.EN
    spoken = spoken_language(found) if found is not None else None
    if spoken is not None and category in spoken.categories:
        return spoken
    code = language.value if isinstance(language, Language) else str(language)
    if (category, code) not in _warned:
        _warned.add((category, code))
        logger.warning(f"{category.value} doesn't support {code}; leaving the text unchanged")
    return None


async def write_in_language(
    category: TransformCategory,
    text: str,
    language: Language | str | None,
    write: Callable[[SpokenLanguage, str], str],
) -> str:
    """Write a category of text in its language, the way a transform does.

    Args:
        category: The category the transform writes.
        text: The text to rewrite.
        language: The language of the text, or ``None`` when unknown.
        write: The transform's own rewrite, used unless the language rewrites the
            category with :meth:`SpokenLanguage.rewrite`.

    Returns:
        The rewritten text, or *text* unchanged when the language doesn't write the
        category.
    """
    spoken = language_for(category, language)
    if spoken is None:
        return text
    rewritten = await spoken.rewrite(category, text)
    return rewritten if rewritten is not None else write(spoken, text)
