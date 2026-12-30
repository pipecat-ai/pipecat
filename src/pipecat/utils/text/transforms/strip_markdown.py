#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Strip Markdown formatting symbols before TTS synthesis."""

import re

from pipecat.frames.frames import TextType

# Stand in for asterisks and intra-word underscores that are content rather
# than emphasis while the emphasis rules run. Private-use characters, so they
# cannot occur in the text.
_STAR = ""
_UNDER = "\ue003"
# Bracket the index of an inline code span held aside while the other rules
# run, so Markdown-like text inside backticks (``__init__``) is kept verbatim.
_CODE_OPEN = "\ue001"
_CODE_CLOSE = "\ue002"
# ASCII word boundaries for multi-underscore emphasis so intra-word ASCII
# identifiers stay intact while scripts without spaces (CJK, Korean, Thai)
# still strip __bold__ and ___bold italic___.
_ASCII_WORD_START = r"(?<![A-Za-z0-9_])"
_ASCII_WORD_END = r"(?![A-Za-z0-9_])"


class StripMarkdown:
    r"""Transform that removes Markdown formatting symbols with no spoken equivalent.

    Strips bold/italic markers, backtick code spans, fenced code blocks, ATX
    headers, list bullets, blockquote markers and horizontal rules. Struck-through
    text (``~~like this~~``) is removed along with its markers, since it is text
    the reply takes back. A link or image is reduced to its label or alt text, so
    the URL is not read out, unless ``strip_urls`` is off.

    An asterisk that is content stays: one between digits (``2*3``), one escaped
    as ``\*``, or one standing alone between spaces (``Press * then #``). Any
    backslash-escaped character (``\_``, ``\#``, ``\[``) is likewise kept as text,
    without its backslash.

    Outside of fenced code, struck-through text and link URLs, this transformer
    is alphanumeric-preserving: the normalized alnum sequence of the output is
    identical to the input, so the :class:`WordCompletionTracker` requires no
    segment-map overhead.

    :data:`strip_markdown` is an instance with the default options, for registering
    directly.

    Example::

        tts = CartesiaTTSService(
            text_transforms=[("*", StripMarkdown(strip_urls=False))],
        )
    """

    def __init__(self, *, strip_urls: bool = True):
        """Initialize the transform.

        Args:
            strip_urls: Reduce ``[label](url)`` and ``![alt](url)`` to the label or
                alt text. Enabled by default.
        """
        self._strip_urls = strip_urls

    async def __call__(self, text: str, text_type: str | TextType) -> str:
        """Remove Markdown formatting symbols from the text.

        Args:
            text: Input text, potentially containing Markdown formatting.
            text_type: Text type of the text frame (unused).

        Returns:
            Text with Markdown formatting symbols removed.
        """
        # Fenced code blocks (``` or ~~~)
        text = re.sub(r"```[\s\S]*?```", "", text)
        text = re.sub(r"~~~[\s\S]*?~~~", "", text)
        # Inline code: hold the payload aside so later rules can't rewrite it
        codes: list[str] = []

        def _hold(m: re.Match) -> str:
            codes.append(m.group(2))
            return f"{_CODE_OPEN}{len(codes) - 1}{_CODE_CLOSE}"

        # Match whole runs of one or two backticks, with an equally long closer.
        # A different-length run inside the span is literal code content.
        text = re.sub(r"(?<!`)(`{1,2})(?!`)(.+?)(?<!`)\1(?!`)", _hold, text, flags=re.DOTALL)
        # Backslash escapes (\_, \#, \[): the character is text, not markup, so hold
        # it aside like code and drop the backslash
        text = re.sub(r"(\\)([!-/:-@\[-`{-~])", _hold, text)
        # Blockquote markers, nested ones included, before the line-start rules
        # below so a bullet, header or rule inside a quote is still recognized
        text = re.sub(r"^(?:>[ \t]?)+", "", text, flags=re.MULTILINE)
        # ATX headers (# ## ### etc.) with any closing run of hashes, before the rules
        # that rewrite the heading text so a closing run is still at the end of the line
        text = re.sub(
            r"^#{1,6}(?:[ \t]+(.*?))??(?:[ \t]+#+)?[ \t]*(?=\r?$)",
            r"\1",
            text,
            flags=re.MULTILINE,
        )
        # Images and links, keeping the alt text or label. The label may hold one
        # level of brackets and the URL one of parentheses (``wiki/Python_(language)``);
        # a URL with an unbalanced parenthesis ends at the first ``)``.
        if self._strip_urls:
            text = re.sub(
                r"!?\[((?:[^\[\]]|\[[^\[\]]*\])*)\](?:\((?:[^()]|\([^()]*\))*\)|\([^)]*\))",
                r"\1",
                text,
            )
        # Strikethrough, with the space before it so the words around it still join
        text = re.sub(r"[ \t]?~~(?=\S).+?(?<=\S)~~", "", text)
        # Horizontal rules (---, ***, * * *), before list bullets so a spaced one
        # isn't taken for an item
        text = re.sub(
            r"^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*(?:\r?\n|\Z)", "", text, flags=re.MULTILINE
        )
        # List bullets (-, +, *) at any indent, since nested items are indented
        text = re.sub(r"^([ \t]*)[-+*][ \t]+(?=\S)", r"\1", text, flags=re.MULTILINE)
        # Content asterisks between digits (2*3, 2**3) and ASCII intra-word underscores
        text = re.sub(r"(?<=\d)\*+(?=\d)", lambda m: _STAR * len(m[0]), text)
        text = re.sub(r"(?<=[A-Za-z0-9])_+(?=[A-Za-z0-9])", lambda m: _UNDER * len(m[0]), text)
        # Bold+italic ***text*** or ___text___ (including longer matched runs)
        text = re.sub(r"(?<!\*)(\*{3,})(?![\s*])(.+?)(?<![\s*])\1(?!\*)", r"\2", text)
        text = re.sub(
            rf"{_ASCII_WORD_START}(_{{3,}})(?![\s_])(.+?)(?<![\s_])\1{_ASCII_WORD_END}",
            r"\2",
            text,
        )
        # Bold **text** or __text__
        text = re.sub(r"\*{2}(?![\s*])(.+?)(?<![\s*])\*{2}", r"\1", text)
        text = re.sub(
            rf"(?:{_ASCII_WORD_START}|(?<={_ASCII_WORD_START}_))_{{2}}"
            rf"(?![\s_])(.+?)(?<![\s_])_{{2}}"
            rf"(?:{_ASCII_WORD_END}|(?=_{_ASCII_WORD_END}))",
            r"\1",
            text,
        )
        # Italic *text* or _text_. The markers hug non-marker text, so standalone
        # markers ("Press * then #") and runs ("****", "____") stay intact.
        text = re.sub(r"\*(?![\s*])(.+?)(?<![\s*])\*", r"\1", text)
        text = re.sub(r"\b_(?![\s_])(.+?)(?<![\s_])_\b", r"\1", text)
        text = text.replace(_STAR, "*").replace(_UNDER, "_")
        return re.sub(rf"{_CODE_OPEN}(\d+){_CODE_CLOSE}", lambda m: codes[int(m.group(1))], text)


strip_markdown = StripMarkdown()
"""A :class:`StripMarkdown` with the default options.

Example::

    result = await strip_markdown("**Hello** and _world_", "*")
    # "Hello and world"

    tts = CartesiaTTSService(
        text_transforms=[("*", strip_markdown)],
    )
"""
